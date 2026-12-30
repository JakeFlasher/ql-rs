use ql_ad::Real;
use ql_math::{inv_norm_cdf, sample_moments::OrderedRiskSum};

#[derive(Clone, Debug, PartialEq)]
pub enum GreenSaCcrLifetimeKvaMvaError {
    NonFiniteInput(String),
    InvalidProbability,
    InvalidTimeGrid,
    InvalidParameter(String),
}

impl std::fmt::Display for GreenSaCcrLifetimeKvaMvaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonFiniteInput(name) => write!(f, "non-finite input: {name}"),
            Self::InvalidProbability => f.write_str("counterparty PD must lie in (0,1)"),
            Self::InvalidTimeGrid => {
                f.write_str("time grid must be finite and strictly increasing")
            }
            Self::InvalidParameter(name) => write!(f, "invalid parameter: {name}"),
        }
    }
}

impl std::error::Error for GreenSaCcrLifetimeKvaMvaError {}

/// Single unmargined rate swap with a Gaussian bridge for future marks.
/// The threshold offsets the projected mark. PFE uses that mean net mark.
/// Apply any applicable regulatory PD and LGD floors before calling.
#[derive(Clone, Debug, PartialEq)]
pub struct GreenSaCcrLifetimeKvaMvaSpec<T: Real = f64> {
    pub time_grid: Vec<f64>,
    pub trade_notional: T,
    pub trade_maturity: f64,
    pub initial_mtm: T,
    pub mtm_volatility: T,
    pub collateral_threshold: T,
    pub initial_margin_ratio: T,
    pub counterparty_pd: T,
    pub counterparty_lgd: T,
    pub cva_risk_weight: T,
    pub capital_ratio_requirement: T,
    pub hurdle_rate_gamma_k: T,
    pub funding_spread_sf: T,
    pub mva_spread_sm: T,
    pub risk_free_rate: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct GreenSaCcrLifetimeKvaMvaReport<T: Real = f64> {
    pub ead_profile: Vec<T>,
    pub k_ccr_profile: Vec<T>,
    pub k_cva_profile: Vec<T>,
    pub total_capital_profile: Vec<T>,
    pub lifetime_kva: T,
    pub capital_fva_offset: T,
    pub net_kva_after_funding_benefit: T,
    pub lifetime_mva: T,
}

/// Checked service-boundary sibling of [`compute_green_saccr_lifetime_kva_mva`].
///
/// In particular, this function validates the open PD interval before calling
/// the inverse-normal routine.  The legacy function remains available for
/// trusted callers and retains its historical signature.
pub fn try_compute_green_saccr_lifetime_kva_mva<T: Real>(
    s: &GreenSaCcrLifetimeKvaMvaSpec<T>,
) -> Result<GreenSaCcrLifetimeKvaMvaReport<T>, GreenSaCcrLifetimeKvaMvaError> {
    ql_ad::TapeScope::rollback_on_err(|| try_compute_green_saccr_lifetime_kva_mva_inner(s))
}

fn try_compute_green_saccr_lifetime_kva_mva_inner<T: Real>(
    s: &GreenSaCcrLifetimeKvaMvaSpec<T>,
) -> Result<GreenSaCcrLifetimeKvaMvaReport<T>, GreenSaCcrLifetimeKvaMvaError> {
    let scalar_inputs = [
        ("trade_notional", s.trade_notional),
        ("initial_mtm", s.initial_mtm),
        ("mtm_volatility", s.mtm_volatility),
        ("collateral_threshold", s.collateral_threshold),
        ("initial_margin_ratio", s.initial_margin_ratio),
        ("counterparty_pd", s.counterparty_pd),
        ("counterparty_lgd", s.counterparty_lgd),
        ("cva_risk_weight", s.cva_risk_weight),
        ("capital_ratio_requirement", s.capital_ratio_requirement),
        ("hurdle_rate_gamma_k", s.hurdle_rate_gamma_k),
        ("funding_spread_sf", s.funding_spread_sf),
        ("mva_spread_sm", s.mva_spread_sm),
        ("risk_free_rate", s.risk_free_rate),
    ];
    for (name, value) in scalar_inputs {
        if !value.all_lanes_finite() {
            return Err(GreenSaCcrLifetimeKvaMvaError::NonFiniteInput(name.into()));
        }
    }
    if !s.trade_maturity.is_finite() || s.trade_maturity <= 0.0 {
        return Err(GreenSaCcrLifetimeKvaMvaError::InvalidParameter(
            "trade maturity".into(),
        ));
    }
    if s.time_grid.iter().any(|t| !t.is_finite() || *t < 0.0)
        || s.time_grid.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(GreenSaCcrLifetimeKvaMvaError::InvalidTimeGrid);
    }
    let pd = s.counterparty_pd.val();
    if !pd.is_finite() || pd <= 0.0 || pd >= 1.0 {
        return Err(GreenSaCcrLifetimeKvaMvaError::InvalidProbability);
    }
    if !(0.0..=1.0).contains(&s.counterparty_lgd.val())
        || s.trade_notional.val() < 0.0
        || s.mtm_volatility.val() < 0.0
        || s.initial_margin_ratio.val() < 0.0
        || s.cva_risk_weight.val() < 0.0
        || s.capital_ratio_requirement.val() < 0.0
    {
        return Err(GreenSaCcrLifetimeKvaMvaError::InvalidParameter(
            "negative notional/volatility/risk parameter".into(),
        ));
    }
    let report = compute_green_saccr_lifetime_kva_mva(s);
    let finite_profiles = report
        .ead_profile
        .iter()
        .chain(&report.k_ccr_profile)
        .chain(&report.k_cva_profile)
        .chain(&report.total_capital_profile)
        .all(|x| x.all_lanes_finite());
    if !finite_profiles
        || ![
            report.lifetime_kva,
            report.capital_fva_offset,
            report.net_kva_after_funding_benefit,
            report.lifetime_mva,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
    {
        return Err(GreenSaCcrLifetimeKvaMvaError::NonFiniteInput(
            "SA-CCR lifetime output".into(),
        ));
    }
    Ok(report)
}

/// CRE31.5 corporate/sovereign/bank risk weight (12.5 K) as a function
/// of effective maturity. PD and LGD are already resolved by the caller.
pub(crate) fn cre31_risk_weight<T: Real>(pd: T, lgd: T) -> impl Fn(f64) -> Option<T> {
    let w = (-pd * 50.).exp_m1() / (-50_f64).exp_m1();
    let rho = T::from_f64(0.24) - w * 0.12;
    // The quantile of exactly 99.9%, rounded once to binary64.
    let z = (inv_norm_cdf(pd) + rho.sqrt() * 3.090_232_306_167_813_6) / (T::one() - rho).sqrt();
    let excess = if pd.val() > 0.5 {
        (T::one() - pd) - (-z).norm_cdf()
    } else {
        z.norm_cdf() - pd
    };
    let one_year = lgd * excess * 12.5;
    let root = T::from_f64(0.11852) - pd.ln() * 0.05478;
    let b = root * root;
    let denom = T::one() - b * 1.5;
    move |maturity| {
        let years = maturity.clamp(1., 5.) - 1.;
        if excess.val() < 0. || (years > 0. && denom.val() <= 0.) {
            return None;
        }
        // At M=1 the numerator and denominator cancel identically.
        Some(if years == 0. {
            one_year
        } else {
            one_year * (T::one() + b * years / denom)
        })
    }
}

/// Expected exposure and left-endpoint capital integrals. Use the checked
/// sibling for PD, maturity adjustment and output validation.
pub fn compute_green_saccr_lifetime_kva_mva<T: Real>(
    s: &GreenSaCcrLifetimeKvaMvaSpec<T>,
) -> GreenSaCcrLifetimeKvaMvaReport<T> {
    let capacity = s.time_grid.len();
    let mut ead = Vec::with_capacity(capacity);
    let mut kccr = Vec::with_capacity(capacity);
    let mut kcva = Vec::with_capacity(capacity);
    let mut kt = Vec::with_capacity(capacity);
    let mut kva = T::zero();
    let mut off = T::zero();
    let mut mva = T::zero();
    let kv_factor = s.capital_ratio_requirement * s.cva_risk_weight * (0.65 * 12.5 / 1.4);
    // Keep the unchecked adapter total at the endpoints without clipping valid PDs.
    let pd = s.counterparty_pd;
    let pd = if pd.val() <= 0. {
        T::from_f64(f64::MIN_POSITIVE)
    } else if pd.val() >= 1. {
        T::from_f64(1_f64.next_down())
    } else {
        pd
    };
    let lambda = -(-pd).ln_1p();
    let risk_weight = cre31_risk_weight(pd, s.counterparty_lgd);
    for (idx, &t) in s.time_grid.iter().enumerate() {
        if t >= s.trade_maturity {
            ead.push(T::zero());
            kccr.push(T::zero());
            kcva.push(T::zero());
            kt.push(T::zero());
            continue;
        }
        let tau = s.trade_maturity - t;
        let remaining = tau / s.trade_maturity;
        let sd = supervisory_duration(0., tau);
        let mf = tau.clamp(10. / 250., 1.).sqrt();
        let addon = s.trade_notional * (0.005 * sd * mf);
        let sig = s.mtm_volatility * (t * remaining).sqrt();
        let net = s.initial_mtm * remaining - s.collateral_threshold;
        let rc = crate::bachelier_pos_mean(net, sig);
        let e = (rc + pfe_multiplier(net, addon) * addon) * 1.4;
        let rw = risk_weight(tau).unwrap_or_else(|| T::from_f64(f64::NAN));
        let kc = s.capital_ratio_requirement * rw * e;
        let kv = kv_factor * sd * e;
        let total = kc + kv;
        ead.push(e);
        kccr.push(kc);
        kcva.push(kv);
        kt.push(total);
        let next_t = s
            .time_grid
            .get(idx + 1)
            .copied()
            .unwrap_or(s.trade_maturity)
            .min(s.trade_maturity);
        let dt = (next_t - t).max(0.0);
        let disc = (-(s.risk_free_rate + lambda) * t).exp() * dt;
        kva += disc * s.hurdle_rate_gamma_k * total;
        off -= disc * s.funding_spread_sf * total;
        mva += disc * s.mva_spread_sm * s.initial_margin_ratio * addon;
    }
    GreenSaCcrLifetimeKvaMvaReport {
        ead_profile: ead,
        k_ccr_profile: kccr,
        k_cva_profile: kcva,
        total_capital_profile: kt,
        lifetime_kva: kva,
        capital_fva_offset: off,
        net_kva_after_funding_benefit: kva + off,
        lifetime_mva: mva,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum SaCcrAssetClass {
    InterestRate {
        /// Currency hedging set, or `INF_<ccy>` for same-currency inflation derivatives.
        ccy: String,
        start_time: f64,
        end_time: f64,
    },
    Fx {
        pair: String,
    },
    Credit {
        entity: String,
        is_index: bool,
        supervisory_factor: f64,
    },
    Equity {
        entity: String,
        is_index: bool,
    },
    Commodity {
        hedging_set: String,
        sub_class: String,
        supervisory_factor: f64,
    },
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SaCcrOptionSpec<T: Real> {
    pub underlying_price: T,
    pub strike: T,
    pub expiry: f64,
    pub supervisory_vol: f64,
    pub shift: f64,
    pub is_call: bool,
    pub is_bought: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SaCcrTrade<T: Real> {
    pub mtm: T,
    pub notional: T,
    pub maturity: f64,
    pub asset_class: SaCcrAssetClass,
    pub is_long_primary: bool,
    pub option_spec: Option<SaCcrOptionSpec<T>>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SaCcrNettingSet<T: Real> {
    pub trades: Vec<SaCcrTrade<T>>,
    /// Net collateral held, including VM on a margined set.
    pub collateral: T,
    pub is_margined: bool,
    pub threshold: T,
    pub mta: T,
    /// Signed independent cash collateral used without VM in the CRE52.2 cap.
    pub nica: T,
    pub mpor_years: f64,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaCcrReport<T: Real> {
    pub rc: T,
    pub add_on_ir: T,
    pub add_on_fx: T,
    pub add_on_credit: T,
    pub add_on_equity: T,
    pub add_on_commodity: T,
    pub add_on_aggregate: T,
    pub multiplier: T,
    pub pfe: T,
    pub ead: T,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SaCcrEadError {
    NonFiniteInput(String),
    InvalidParameter(String),
}

impl std::fmt::Display for SaCcrEadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonFiniteInput(name) => write!(f, "non-finite SA-CCR input: {name}"),
            Self::InvalidParameter(name) => write!(f, "invalid SA-CCR parameter: {name}"),
        }
    }
}

impl std::error::Error for SaCcrEadError {}

fn validate_sa_ccr_trade<T: Real>(trade: &SaCcrTrade<T>) -> Result<(), SaCcrEadError> {
    if !trade.mtm.all_lanes_finite() || !trade.notional.all_lanes_finite() {
        return Err(SaCcrEadError::NonFiniteInput("trade value".into()));
    }
    if trade.notional.val() < 0.0 || !trade.maturity.is_finite() || trade.maturity < 0.0 {
        return Err(SaCcrEadError::InvalidParameter("notional/maturity".into()));
    }
    match &trade.asset_class {
        SaCcrAssetClass::InterestRate {
            ccy,
            start_time,
            end_time,
        } => {
            if ccy.trim().is_empty()
                || !start_time.is_finite()
                || !end_time.is_finite()
                || *start_time < 0.0
                || *end_time < *start_time
            {
                return Err(SaCcrEadError::InvalidParameter(
                    "interest-rate schedule".into(),
                ));
            }
        }
        SaCcrAssetClass::Fx { pair } => {
            if pair.trim().is_empty() {
                return Err(SaCcrEadError::InvalidParameter("FX pair".into()));
            }
        }
        SaCcrAssetClass::Credit {
            entity,
            supervisory_factor,
            ..
        } => {
            if entity.trim().is_empty()
                || !supervisory_factor.is_finite()
                || *supervisory_factor < 0.0
            {
                return Err(SaCcrEadError::InvalidParameter(
                    "credit entity/supervisory factor".into(),
                ));
            }
        }
        SaCcrAssetClass::Equity { entity, .. } => {
            if entity.trim().is_empty() {
                return Err(SaCcrEadError::InvalidParameter("equity entity".into()));
            }
        }
        SaCcrAssetClass::Commodity {
            hedging_set,
            sub_class,
            supervisory_factor,
        } => {
            if hedging_set.trim().is_empty()
                || sub_class.trim().is_empty()
                || !supervisory_factor.is_finite()
                || *supervisory_factor < 0.0
            {
                return Err(SaCcrEadError::InvalidParameter(
                    "commodity hedging set/supervisory factor".into(),
                ));
            }
        }
    }
    if let Some(o) = trade.option_spec
        && (!o.underlying_price.all_lanes_finite()
            || !o.strike.all_lanes_finite()
            || !o.expiry.is_finite()
            || !o.supervisory_vol.is_finite()
            || !o.shift.is_finite()
            || !(o.underlying_price + o.shift).all_lanes_finite()
            || (o.underlying_price + o.shift).val() <= 0.0
            || !(o.strike + o.shift).all_lanes_finite()
            || (o.strike + o.shift).val() <= 0.0
            || o.expiry < 0.0
            || o.supervisory_vol < 0.0)
    {
        return Err(SaCcrEadError::InvalidParameter(
            "option specification".into(),
        ));
    }
    Ok(())
}

/// Checked SA-CCR sibling.  The historical `compute_sa_ccr_ead` function is
/// intentionally left as an unchecked compatibility adapter.
pub fn try_compute_sa_ccr_ead<T: Real>(
    ns: &SaCcrNettingSet<T>,
) -> Result<SaCcrReport<T>, SaCcrEadError> {
    checked_sa_ccr_ead(ns).map(|(report, _)| *report)
}

fn checked_sa_ccr_ead<T: Real>(
    ns: &SaCcrNettingSet<T>,
) -> Result<(Box<SaCcrReport<T>>, bool), SaCcrEadError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        for value in [ns.collateral, ns.threshold, ns.mta, ns.nica] {
            if !value.all_lanes_finite() {
                return Err(SaCcrEadError::NonFiniteInput("CSA value".into()));
            }
        }
        if ns.collateral.val().is_nan()
            || ns.threshold.val() < 0.0
            || ns.mta.val() < 0.0
            || !ns.mpor_years.is_finite()
            || ns.mpor_years < 0.0
        {
            return Err(SaCcrEadError::InvalidParameter("CSA terms".into()));
        }
        if ns.is_margined && ns.mpor_years < 10.0 / 250.0 {
            return Err(SaCcrEadError::InvalidParameter("MPOR floor".into()));
        }
        let mut credit_meta: Vec<(&str, bool, f64)> = Vec::new();
        let mut equity_meta: Vec<(&str, bool)> = Vec::new();
        let mut commodity_meta = Vec::new();
        for trade in &ns.trades {
            validate_sa_ccr_trade(trade)?;
            match &trade.asset_class {
                SaCcrAssetClass::Credit {
                    entity,
                    is_index,
                    supervisory_factor,
                } => {
                    if let Some((_, prev_is_index, prev_sf)) = credit_meta
                        .iter()
                        .find(|(key, _, _)| *key == entity.as_str())
                    {
                        if *prev_is_index != *is_index || *prev_sf != *supervisory_factor {
                            return Err(SaCcrEadError::InvalidParameter(format!(
                                "inconsistent Credit entity metadata for '{entity}'"
                            )));
                        }
                    } else {
                        credit_meta.push((entity.as_str(), *is_index, *supervisory_factor));
                    }
                }
                SaCcrAssetClass::Equity { entity, is_index } => {
                    if let Some((_, prev_is_index)) =
                        equity_meta.iter().find(|(key, _)| *key == entity.as_str())
                    {
                        if *prev_is_index != *is_index {
                            return Err(SaCcrEadError::InvalidParameter(format!(
                                "inconsistent Equity entity metadata for '{entity}'"
                            )));
                        }
                    } else {
                        equity_meta.push((entity.as_str(), *is_index));
                    }
                }
                SaCcrAssetClass::Commodity {
                    hedging_set,
                    sub_class,
                    supervisory_factor,
                } => {
                    let key = (hedging_set, sub_class);
                    let factor = bucket(&mut commodity_meta, key, || *supervisory_factor);
                    if *factor != *supervisory_factor {
                        return Err(SaCcrEadError::InvalidParameter(format!(
                            "inconsistent commodity factor for '{hedging_set}/{sub_class}'"
                        )));
                    }
                }
                _ => {}
            }
        }
        let v = net_mtm(ns);
        if !v.all_lanes_finite() {
            return Err(SaCcrEadError::NonFiniteInput("net MTM".into()));
        }
        let (report, kink) = netting_set_exposure(ns, v);
        if ![
            &report.rc,
            &report.add_on_ir,
            &report.add_on_fx,
            &report.add_on_credit,
            &report.add_on_equity,
            &report.add_on_commodity,
            &report.add_on_aggregate,
            &report.multiplier,
            &report.pfe,
            &report.ead,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
        {
            return Err(SaCcrEadError::NonFiniteInput("SA-CCR output".into()));
        }
        Ok((report, kink))
    })
}

// CRE52.34 floors the discounted duration separately from the maturity factor.
pub(crate) fn supervisory_duration<T: Real>(start: T, end: T) -> T {
    let duration = end - start;
    ((-start * 0.05).exp() * duration * crate::sa_cva::phi1_decay_v16(duration * 0.05))
        .max_val(T::from_f64(10. / 250.))
}

/// CRE52.23 exponential for a positive add-on. Callers handle the upper
/// clamp because they use different derivatives at its boundary.
#[inline]
pub(crate) fn collateral_decay<T: Real>(net: T, addon: T) -> T {
    // At this ratio even second derivatives with maximal finite seeds
    // underflow. Avoid forming an infinite ratio on the tape.
    if net.val() < -8192. * addon.val() {
        return T::zero();
    }
    if (f64::MIN_POSITIVE..f64::MAX / 1.9).contains(&addon.val()) {
        (net / (addon * 1.9)).exp()
    } else {
        ((net / addon) / 1.9).exp()
    }
}

/// CRE52.23 with the overcollateralised derivative at equality.
fn pfe_multiplier<T: Real>(net: T, addon: T) -> T {
    if addon.val() <= 0. {
        return if net.val() < 0. {
            T::from_f64(0.05)
        } else {
            T::one()
        };
    }
    if net.val() > 0. {
        return T::one();
    }
    (T::from_f64(0.05) + collateral_decay(net, addon) * 0.95).min_val(T::one())
}

/// PFE and its derivatives with respect to net MTM and the add-on for
/// the static add-on paths. The cap binds at equality.
#[inline]
pub(crate) fn static_pfe<T: Real>(net: T, addon: T) -> (T, T, T) {
    if addon.val() <= 0. {
        return (T::zero(), T::zero(), T::zero());
    }
    if net.val() >= 0. {
        return (addon, T::zero(), T::one());
    }
    let em = collateral_decay(net, addon);
    let multiplier = T::from_f64(0.05) + T::from_f64(0.95) * em;
    let d_net = T::from_f64(0.5) * em;
    let d_addon = if em.val() == 0. && !em.has_nonzero_derivative_lanes() {
        multiplier
    } else {
        multiplier - (net / addon) * d_net
    };
    (multiplier * addon, d_net, d_addon)
}

/// CRE52.2 compares complete netting sets. Keep the margined branch on ties
/// and leave only the selected calculation on a reverse tape.
pub(crate) fn capped_exposure<R, E>(
    evaluate: impl Fn(bool) -> Result<R, E>,
    ead: impl Fn(&R) -> f64,
    retain_actual: Option<fn(&mut R, R)>,
) -> Result<(R, bool), E> {
    if ql_ad::TapeScope::try_with_active(|_| ()).is_some() {
        let (m, u) = ql_ad::TapeScope::probe(|| {
            Ok::<_, E>((ead(&evaluate(false)?), ead(&evaluate(true)?)))
        })?;
        let mut row = evaluate(u < m)?;
        if u < m
            && let Some(retain) = retain_actual
        {
            retain(&mut row, evaluate(false)?);
        }
        return Ok((row, u == m));
    }
    let margined = evaluate(false)?;
    let mut cap = evaluate(true)?;
    let (m, u) = (ead(&margined), ead(&cap));
    if u < m {
        if let Some(retain) = retain_actual {
            retain(&mut cap, margined);
        }
        Ok((cap, false))
    } else {
        Ok((margined, u == m))
    }
}

pub(crate) fn shifted_log_ratio<T: Real>(forward: T, strike: T, shift: f64) -> T {
    let f = forward + shift;
    let k = strike + shift;
    if (0.5..=2.).contains(&(f.val() / k.val())) {
        ((forward - strike) / k).ln_1p()
    } else {
        f.ln() - k.ln()
    }
}

/// CRE52.40 signed delta and, on the smooth branch, signed d1 for the
/// pathwise pullback. Keep the unshifted price difference near the money.
pub(crate) fn supervisory_option_delta<T: Real>(
    forward: T,
    strike: T,
    shift: f64,
    width: T,
    call: bool,
    bought: bool,
) -> (T, Option<T>) {
    if width.val() == 0. {
        let (delta, _) =
            crate::sa_ccr_capital::zero_vol_option_delta_v15(forward, strike.val(), call, bought);
        return (delta, None);
    }
    let phi = if call { 1. } else { -1. };
    let sign = if bought { phi } else { -phi };
    let log_ratio = shifted_log_ratio(forward, strike, shift);
    let d1 = if (1e-150..=1e150).contains(&width.val()) {
        (log_ratio + width * 0.5 * width) / width
    } else {
        log_ratio / width + width * 0.5
    };
    let signed = d1 * phi;
    (signed.norm_cdf() * sign, Some(signed))
}

fn signed_delta<T: Real>(trade: &SaCcrTrade<T>) -> T {
    if let Some(o) = trade.option_spec {
        supervisory_option_delta(
            o.underlying_price,
            o.strike,
            o.shift,
            T::from_f64(o.supervisory_vol * o.expiry.sqrt()),
            o.is_call,
            o.is_bought,
        )
        .0
    } else if trade.is_long_primary {
        T::one()
    } else {
        -T::one()
    }
}
#[inline]
fn safe_nonnegative_sqrt<T: Real>(q: T) -> T {
    if q.val() < 0.0 || (q.val() == 0.0 && !q.has_nonzero_derivative_lanes()) {
        T::zero()
    } else {
        q.sqrt()
    }
}

fn canonicalize_fx_pair(pair: &str) -> (String, bool) {
    let trimmed = pair.trim().to_ascii_uppercase();
    let split = if let Some((a, b)) = trimmed.split_once('/') {
        let (a, b) = (a.trim(), b.trim());
        (!a.is_empty() && !b.is_empty() && !b.contains('/')).then_some((a, b))
    } else if trimmed.len() == 6 && trimmed.bytes().all(|b| b.is_ascii_alphabetic()) {
        Some((&trimmed[..3], &trimmed[3..]))
    } else {
        ['-', '_', ' '].into_iter().find_map(|sep| {
            let (a, b) = trimmed.split_once(sep)?;
            let (a, b) = (a.trim(), b.trim());
            (a.len() == 3
                && b.len() == 3
                && a.bytes().all(|c| c.is_ascii_alphabetic())
                && b.bytes().all(|c| c.is_ascii_alphabetic()))
            .then_some((a, b))
        })
    };
    if let Some((base, quote)) = split {
        if base <= quote {
            (format!("{base}/{quote}"), false)
        } else {
            (format!("{quote}/{base}"), true)
        }
    } else {
        (trimmed, false)
    }
}

// Keep the usual reduction order when squaring and differentiating the
// weights is safe. Outside this range use the scaled quadratic norm.
pub(crate) fn wide_weights(weights: impl Iterator<Item = f64>) -> bool {
    let peak = weights.map(f64::abs).fold(0., f64::max);
    peak > 0. && !crate::sa_ccr_capital::DIRECT_SQUARE_RANGE_V15.contains(&peak)
}

pub(crate) fn ir_bucket_quadratic<T: Real>(b: &[T; 3]) -> T {
    b[0] * b[0]
        + b[1] * b[1]
        + b[2] * b[2]
        + T::from_f64(1.4) * b[0] * b[1]
        + T::from_f64(1.4) * b[1] * b[2]
        + T::from_f64(0.6) * b[0] * b[2]
}

/// CRE52.57 correlation matrix, plus an optional orthogonal smoothing term.
pub(crate) fn scaled_ir_norm<T: Real>(b: &[T; 3], smooth: f64) -> T {
    crate::sa_cva::quadratic_norm_v16(
        3 + usize::from(smooth != 0.),
        |i| if i == 3 { T::from_f64(smooth) } else { b[i] },
        |i, j| {
            T::from_f64(if i == j {
                1.
            } else if i == 3 || j == 3 {
                0.
            } else if i.abs_diff(j) == 1 {
                0.7
            } else {
                0.3
            })
        },
    )
    .unwrap_or_else(|_| T::from_f64(f64::NAN))
}

pub(crate) fn scaled_hypot<T: Real>(a: T, b: T) -> T {
    crate::sa_cva::quadratic_norm_v16(
        2,
        |i| if i == 0 { a } else { b },
        |i, j| if i == j { T::one() } else { T::zero() },
    )
    .unwrap_or_else(|_| T::from_f64(f64::NAN))
}

/// Rank-one correlation plus independent residuals. Pairwise norms keep the
/// fallback linear in the number of entities and expose the common factor for Euler risk.
pub(crate) fn scaled_one_factor<T: Real>(
    items: impl Iterator<Item = (T, f64)> + Clone,
    smooth: f64,
) -> (T, T) {
    let common = items.clone().fold(T::zero(), |s, (x, rho)| s + x * rho);
    let mut norm = if smooth == 0. {
        common
    } else {
        scaled_hypot(common, T::from_f64(smooth))
    };
    for (x, rho) in items {
        norm = scaled_hypot(norm, x * (1. - rho * rho).sqrt());
    }
    (norm, common)
}

fn one_factor<T: Real>(items: impl Iterator<Item = (T, f64, f64)> + Clone) -> T {
    if wide_weights(items.clone().map(|(x, sf, _)| x.val() * sf)) {
        return scaled_one_factor(items.map(|(x, sf, rho)| (x * sf, rho)), 0.).0;
    }
    safe_nonnegative_sqrt(one_factor_quadratic(
        items.map(|(x, sf, rho)| (x * sf, rho)),
    ))
}

pub(crate) fn one_factor_quadratic<T: Real>(terms: impl Iterator<Item = (T, f64)>) -> T {
    let (common, idio) = factor_sums(terms.map(|(x, rho)| (x * rho, x * x * (1. - rho * rho))));
    common * common + idio
}

// Preserve each profile's order of applying the correlation weights.
pub(crate) fn factor_sums<T: Real>(terms: impl Iterator<Item = (T, T)>) -> (T, T) {
    let mut sum = OrderedRiskSum::default();
    let mut squares = OrderedRiskSum::default();
    for (x, sq) in terms {
        sum.add(x);
        squares.add(sq);
    }
    (sum.uncompensated_value(), squares.uncompensated_value())
}

/// Reports all components of the binding CRE52.2 calculation. The hypothetical
/// unmargined set retains cash NICA and excludes variation margin.
pub fn compute_sa_ccr_ead<T: Real>(ns: &SaCcrNettingSet<T>) -> SaCcrReport<T> {
    *netting_set_exposure(ns, net_mtm(ns)).0
}

pub(crate) fn signed_sum<T: Real>(terms: impl Iterator<Item = T>) -> T {
    let mut total = OrderedRiskSum::default();
    for x in terms {
        total.add(x);
    }
    total.value()
}

// Subtract collateral inside the same reduction as the marks. A standalone
// rounded MTM may have lost the remaining exposure or its sensitivity.
pub(crate) fn net_of_collateral<T: Real>(
    mtm: T,
    collateral: T,
    marks: impl Iterator<Item = T>,
) -> T {
    if collateral.same_value_and_risk(&T::zero()) {
        return mtm;
    }
    let net = signed_sum(marks.chain([-collateral]));
    if collateral.val() == 0. {
        net + (mtm.val() - net.val())
    } else {
        net
    }
}

fn net_mtm<T: Real>(ns: &SaCcrNettingSet<T>) -> T {
    signed_sum(ns.trades.iter().map(|x| x.mtm))
}

// A duration can approach 20. Reserve room for all effective notionals
// before netting and applying the supervisory factor. Change units only
// when a prefix could overflow and then by an exact power of two.
pub(crate) fn addon_unit(
    mut notionals: impl ExactSizeIterator<Item = f64>,
    margined_mf: f64,
) -> f64 {
    let bound = 32. * notionals.len().max(1) as f64 * margined_mf.max(1.);
    let limit = f64::MAX / bound;
    if notionals.any(|x| x.abs() > limit) {
        bound.log2().ceil().exp2()
    } else {
        1.
    }
}

// A single Dual2<24> report is over 50 KiB. Keep the two competing reports
// off the caller's stack during collateral-grid replay.
fn netting_set_exposure<T: Real>(ns: &SaCcrNettingSet<T>, v: T) -> (Box<SaCcrReport<T>>, bool) {
    if !ns.is_margined {
        return exposure_on_basis(ns, v, false);
    }
    let Ok(((report, kink), tie)) = capped_exposure(
        |cap| Ok::<_, std::convert::Infallible>(exposure_on_basis(ns, v, cap)),
        |(r, _)| r.ead.val(),
        None,
    );
    (report, kink || tie)
}

// Keep hedging sets in first-seen order and avoid a hash table on small books.
fn bucket<K: PartialEq, V>(sets: &mut Vec<(K, V)>, key: K, new: impl FnOnce() -> V) -> &mut V {
    let i = sets.iter().position(|(k, _)| *k == key).unwrap_or_else(|| {
        sets.push((key, new()));
        sets.len() - 1
    });
    &mut sets[i].1
}

fn exposure_on_basis<T: Real>(
    ns: &SaCcrNettingSet<T>,
    v: T,
    cap: bool,
) -> (Box<SaCcrReport<T>>, bool) {
    let margined = ns.is_margined && !cap;
    let collateral = if cap { ns.nica } else { ns.collateral };
    let net_vm = net_of_collateral(v, collateral, ns.trades.iter().map(|t| t.mtm));
    // A tie below the RC floor is inactive. A zero net mark also
    // touches the PFE multiplier cap even if RC is strictly positive.
    let mut kink = net_vm.val() == 0.;
    let rc = if margined {
        let floor = crate::sa_ccr_capital::margin_floor_v15(ns.threshold, ns.mta, ns.nica);
        let base = net_vm.max_val(floor);
        kink |= base.val() == 0. || (base.val() > 0. && net_vm.val() == floor.val());
        base.max_val(T::zero())
    } else {
        net_vm.max_val(T::zero())
    };
    let mut ir = Vec::new();
    let mut fx = Vec::new();
    let mut cr = Vec::new();
    let mut eq = Vec::new();
    let mut com = Vec::new();
    let margined_mf = if margined {
        1.5 * ns.mpor_years.max(10. / 250.).sqrt()
    } else {
        1.
    };
    let unit = addon_unit(ns.trades.iter().map(|tr| tr.notional.val()), margined_mf);
    for tr in &ns.trades {
        let mf = if margined {
            margined_mf
        } else {
            tr.maturity.clamp(10. / 250., 1.).sqrt()
        };
        let d = signed_delta(tr) * tr.notional * T::from_f64(mf / unit);
        match &tr.asset_class {
            SaCcrAssetClass::InterestRate {
                ccy,
                start_time,
                end_time,
            } => {
                let tenor = if *end_time < 1.0 {
                    0
                } else if *end_time <= 5.0 {
                    1
                } else {
                    2
                };
                let amount = d * supervisory_duration(*start_time, *end_time);
                bucket(&mut ir, ccy, <[OrderedRiskSum<T>; 3]>::default)[tenor].add(amount);
            }
            SaCcrAssetClass::Fx { pair } => {
                let (canonical_pair, inverted) = canonicalize_fx_pair(pair);
                bucket(&mut fx, canonical_pair, OrderedRiskSum::default).add(if inverted {
                    -d
                } else {
                    d
                });
            }
            SaCcrAssetClass::Credit {
                entity,
                is_index,
                supervisory_factor,
            } => {
                let rho = if *is_index { 0.8 } else { 0.5 };
                let amount = d * supervisory_duration(0.0, tr.maturity);
                bucket(&mut cr, entity, || {
                    (OrderedRiskSum::default(), *supervisory_factor, rho)
                })
                .0
                .add(amount);
            }
            SaCcrAssetClass::Equity { entity, is_index } => {
                let (sf, rho) = if *is_index { (0.20, 0.8) } else { (0.32, 0.5) };
                bucket(&mut eq, entity, || (OrderedRiskSum::default(), sf, rho))
                    .0
                    .add(d);
            }
            SaCcrAssetClass::Commodity {
                hedging_set,
                sub_class,
                supervisory_factor,
            } => {
                bucket(&mut com, (hedging_set, sub_class), || {
                    (OrderedRiskSum::default(), *supervisory_factor)
                })
                .0
                .add(d);
            }
        }
    }
    let mut add_ir = OrderedRiskSum::default();
    for (_, sums) in ir {
        let b = sums.map(|sum| sum.value());
        let norm = if wide_weights(b.iter().map(|x| x.val())) {
            scaled_ir_norm(&b, 0.)
        } else {
            safe_nonnegative_sqrt(ir_bucket_quadratic(&b))
        };
        add_ir.add(norm * 0.005);
    }
    let mut add_fx = OrderedRiskSum::default();
    for (_, x) in fx {
        add_fx.add(x.value().abs() * 0.04);
    }
    let add_cr = one_factor(cr.iter().map(|(_, (x, s, r))| (x.value(), *s, *r)));
    let add_eq = one_factor(eq.iter().map(|(_, (x, s, r))| (x.value(), *s, *r)));
    let mut by_set = Vec::new();
    for ((hedge, _), (x, factor)) in com {
        bucket(&mut by_set, hedge, Vec::new).push(x.weighted_value(factor));
    }
    let mut add_com = OrderedRiskSum::default();
    for (_, items) in by_set {
        if wide_weights(items.iter().map(|x| x.val())) {
            add_com.add(scaled_one_factor(items.into_iter().map(|x| (x, 0.4)), 0.).0);
        } else {
            let (sum, sum_sq) = factor_sums(items.into_iter().map(|x| (x, x * x * 0.84)));
            add_com.add(safe_nonnegative_sqrt(sum * 0.4 * sum * 0.4 + sum_sq));
        }
    }
    // Each charge is nonnegative. Their gradients can offset across sets.
    let charges = [
        add_ir.uncompensated_value(),
        add_fx.uncompensated_value(),
        add_cr,
        add_eq,
        add_com.uncompensated_value(),
    ]
    .map(|x| if unit == 1. { x } else { x * unit });
    let agg = crate::sa_cva::net_sensitivities(charges.iter().copied());
    let [add_ir, add_fx, add_cr, add_eq, add_com] = charges;
    let multiplier = pfe_multiplier(net_vm, agg);
    let pfe = multiplier * agg;
    let ead = T::from_f64(1.4) * (rc + pfe);
    let report = SaCcrReport {
        rc,
        add_on_ir: add_ir,
        add_on_fx: add_fx,
        add_on_credit: add_cr,
        add_on_equity: add_eq,
        add_on_commodity: add_com,
        add_on_aggregate: agg,
        multiplier,
        pfe,
        ead,
    };
    (Box::new(report), kink)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaCvaSingleNameHedge<T: Real = f64> {
    pub notional: T,
    pub maturity: T,
    pub hedge_correlation: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BaCvaCounterpartySpec<T: Real = f64> {
    pub risk_weight: T,
    pub effective_maturity: T,
    pub ead: T,
    pub single_name_hedges: Vec<BaCvaSingleNameHedge<T>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaCvaIndexHedge<T: Real = f64> {
    pub risk_weight: T,
    pub maturity: T,
    pub notional: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BaCvaPortfolioSpec<T: Real = f64> {
    pub counterparties: Vec<BaCvaCounterpartySpec<T>>,
    pub index_hedges: Vec<BaCvaIndexHedge<T>>,
    pub hurdle_rate: T,
    pub risk_free_rate: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BaCvaReport<T: Real> {
    pub scva_by_counterparty: Vec<T>,
    pub k_reduced: T,
    pub k_hedged: T,
    pub k_full: T,
    pub capital_charge: T,
    pub kva_charge: T,
}

// Discounting can make an otherwise overflowing undiscounted product finite.
// Preserve the original factor order in the ordinary range.
fn ba_discounted_product<T: Real>([a, b, c]: [T; 3], maturity: T, scale: f64) -> T {
    let df = crate::sa_cva::phi1_decay_v16(maturity * 0.05);
    let ab = a.val() * b.val();
    if !(ab * c.val()).is_finite()
        || (ab.abs() < f64::MIN_POSITIVE && a.val() != 0. && b.val() != 0.)
    {
        return T::sum_products(&[(ql_ad::ScaledJetCoeff::from_f64(scale), [a, b, c, df])]);
    }
    let amount = a * b * c * df;
    if scale == 1. { amount } else { amount * scale }
}

// MAR50.15. Put EAD into the same notional units as a matching hedge
// before applying identical discounting. Defer scaling for subnormal EAD.
fn standalone_ba<T: Real>(rw: T, m: T, ead: T) -> T {
    if ead.val().abs() < 1.4 * f64::MIN_POSITIVE {
        ba_discounted_product([rw, m, ead], m, 1. / 1.4)
    } else {
        ba_discounted_product([rw, m, ead / 1.4], m, 1.)
    }
}

fn net_ba<T: Real>(scva: T) -> OrderedRiskSum<T> {
    let mut net = OrderedRiskSum::default();
    net.add(scva);
    net
}

pub fn compute_ba_cva_capital<T: Real>(spec: &BaCvaPortfolioSpec<T>) -> BaCvaReport<T> {
    ba_cva_report(
        &spec.counterparties,
        &spec.index_hedges,
        spec.hurdle_rate,
        spec.risk_free_rate,
    )
}

#[derive(Clone, Debug, PartialEq)]
pub struct GreenFrtbCvaHedgeCapitalSpec<T: Real = f64> {
    pub counterparty_sacr_eads: Vec<T>,
    pub counterparty_effective_maturities: Vec<T>,
    pub counterparty_risk_weights: Vec<T>,
    pub single_name_hedge_notionals: Vec<T>,
    pub single_name_hedge_maturities: Vec<T>,
    pub hedge_reference_correlations_rhc: Vec<T>,
    pub index_hedge_notional: T,
    pub index_hedge_maturity: T,
    /// Index risk weight including the MAR50.24 diversification adjustment.
    pub index_risk_weight: T,
    pub sa_cva_spread_deltas: Vec<T>,
    pub sa_cva_vega_sensitivities: Vec<T>,
    pub hurdle_rate_gamma_k: T,
    pub hedge_margin_funding_spread: T,
    pub discount_rate: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GreenFrtbCvaHedgeCapitalReport<T: Real = f64> {
    pub ba_cva_k_reduced_unhedged: T,
    pub ba_cva_k_hedged: T,
    pub ba_cva_misalignment_basis_charge: T,
    pub ba_cva_total_capital_charge: T,
    pub sa_cva_delta_capital: T,
    pub sa_cva_vega_capital: T,
    pub sa_cva_total_capital_charge: T,
    /// Perpetual hurdle cost on 0.65 × K_reduced, at a positive discount rate.
    pub unhedged_lifetime_kva: T,
    /// Same convention on the full MAR50.20 charge, including the 25% floor.
    pub hedged_lifetime_kva: T,
    /// Signed KVA saving less the one-period funding proxy on misalignment and index hedges.
    pub net_kva_savings_after_hedge_mva: T,
}
/// Legacy adapter. Single-name hedge i is eligible against counterparty i and
/// uses its risk weight. For other links or proxy weights, use the checked
/// [mapped version](try_evaluate_green_frtb_cva_hedge_relief_and_kva).
/// SA fields are Euclidean sensitivity proxies.
#[inline]
pub fn evaluate_green_frtb_cva_hedge_relief_and_kva<T: Real>(
    s: &GreenFrtbCvaHedgeCapitalSpec<T>,
) -> GreenFrtbCvaHedgeCapitalReport<T> {
    green_cva_report(s, None).report
}

/// Bought, physically settled payer swaption in an unmargined set.
/// Exercise coincides with swap start. Maturity is the final swap settlement.
/// Supply positive forward and strike after any common currency shift.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregorySaCcrRegulatoryEadSpec<T: Real = f64> {
    pub trade_notional_d: T,
    pub current_mtm_value_v: T,
    /// Net collateral held, positive for receipts and negative for postings.
    pub posted_collateral_c: T,
    pub swap_start_years_s: T,
    pub swap_end_years_e: T,
    pub forward_rate_p: T,
    pub option_strike_k: T,
    pub supervisory_option_vol: T,
    pub supervisory_factor_sf: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregorySaCcrRegulatoryEadReport<T: Real = f64> {
    pub supervisory_duration_sd: T,
    pub supervisory_option_delta: T,
    pub aggregate_addon: T,
    pub replacement_cost_rc: T,
    pub pfe_overcollateralization_multiplier: T,
    pub potential_future_exposure_pfe: T,
    pub sa_ccr_exposure_at_default_ead: T,
}

#[inline]
pub fn evaluate_gregory_sa_ccr_regulatory_ead<T: Real>(
    spec: &GregorySaCcrRegulatoryEadSpec<T>,
) -> GregorySaCcrRegulatoryEadReport<T> {
    let s = spec.swap_start_years_s.max_val(T::zero());
    let e = spec.swap_end_years_e.max_val(s);
    let sd = supervisory_duration(s, e);
    let mf = e.max_val(T::from_f64(10. / 250.)).min_val(T::one()).sqrt();
    let width = if s.val() == 0. {
        T::zero()
    } else {
        spec.supervisory_option_vol * s.sqrt()
    };
    let (delta_sup, _) = supervisory_option_delta(
        spec.forward_rate_p,
        spec.option_strike_k,
        0.,
        width,
        true,
        true,
    );
    let addon = if spec.trade_notional_d.val().abs() > f64::MAX / 20. {
        T::sum_products(&[(
            ql_ad::ScaledJetCoeff::from_f64(1.),
            [
                delta_sup,
                spec.trade_notional_d,
                mf,
                sd,
                spec.supervisory_factor_sf,
            ],
        )])
    } else {
        delta_sup * spec.trade_notional_d * mf * sd * spec.supervisory_factor_sf
    };
    let net = spec.current_mtm_value_v - spec.posted_collateral_c;
    let rc = net.max_val(T::zero());
    let mult = pfe_multiplier(net, addon);
    let pfe = mult * addon;
    let ead = (rc + pfe) * 1.4;

    GregorySaCcrRegulatoryEadReport {
        supervisory_duration_sd: sd,
        supervisory_option_delta: delta_sup,
        aggregate_addon: addon,
        replacement_cost_rc: rc,
        pfe_overcollateralization_multiplier: mult,
        potential_future_exposure_pfe: pfe,
        sa_ccr_exposure_at_default_ead: ead,
    }
}

/// Deterministic regulatory capital profile with exponential EAD amortisation.
/// Supply nonnegative EAD, weights, capital and hurdle rates, decay and horizon.
/// The risk-free discount rate is signed. Inputs are decimal rates and years.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregorySaccrKvaRegulatoryCapitalSpec<T: Real = f64> {
    pub initial_sa_ccr_ead0: T,
    pub counterparty_risk_weight_rw: T,
    pub pillar_1_capital_ratio_k: T,
    pub cva_capital_add_on_multiplier: T,
    pub shareholder_hurdle_rate_hk: T,
    pub risk_free_discount_rate_r: T,
    pub exposure_amortization_decay_mu: T,
    pub portfolio_maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregorySaccrKvaRegulatoryCapitalReport<T: Real = f64> {
    pub initial_risk_weighted_assets_rwa0: T,
    pub initial_required_regulatory_capital_k0: T,
    pub default_risk_capital_charge_k_ccr: T,
    pub cva_risk_capital_charge_k_cva: T,
    pub effective_capital_annuity_factor: T,
    pub lifetime_capital_valuation_adjustment_kva: T,
    /// Annual charge in basis points on the same amortising EAD stream.
    /// Defined as zero when initial EAD or the horizon is zero.
    pub kva_running_spread_equivalent_bps: T,
}

/// Positive cost of capital with no funding offset or additional default haircut.
/// The fee annuity is EAD(0) times the integral of exp(−(r + μ)t).
#[inline]
pub fn evaluate_gregory_saccr_kva_regulatory_capital<T: Real>(
    spec: &GregorySaccrKvaRegulatoryCapitalSpec<T>,
) -> GregorySaccrKvaRegulatoryCapitalReport<T> {
    // Preserve the unchecked adapter's fallbacks for invalid negative inputs.
    let nonnegative = |x: T, fallback| {
        if x.val() < 0. {
            T::from_f64(fallback)
        } else {
            x
        }
    };
    let ead0 = nonnegative(spec.initial_sa_ccr_ead0, 1e-4);
    let rw = nonnegative(spec.counterparty_risk_weight_rw, 0.01);
    let cap_ratio = nonnegative(spec.pillar_1_capital_ratio_k, 0.08);
    let cva_mult = nonnegative(spec.cva_capital_add_on_multiplier, 0.);
    let hk = nonnegative(spec.shareholder_hurdle_rate_hk, 0.01);
    let mu = nonnegative(spec.exposure_amortization_decay_mu, 1e-3);
    let t = nonnegative(spec.portfolio_maturity_years_t, 0.25);

    let rwa0 = ead0 * rw * (T::one() + cva_mult);
    let k_ccr = ead0 * rw * cap_ratio;
    let k_cva = k_ccr * cva_mult;
    let k0 = k_ccr + k_cva;
    let eff_annuity = crate::sa_cva::scaled_annuity(spec.risk_free_discount_rate_r, mu, t);
    let kva = T::sum_products(&[(ql_ad::ScaledJetCoeff::from_f64(1.), [hk, k0, eff_annuity])]);
    let kva_bps = if ead0.val() == 0. || t.val() == 0. {
        T::zero()
    } else {
        // Cancel the exposure annuity before evaluation, even at very small EAD.
        hk * rw * cap_ratio * (T::one() + cva_mult) * 1e4
    };

    GregorySaccrKvaRegulatoryCapitalReport {
        initial_risk_weighted_assets_rwa0: rwa0,
        initial_required_regulatory_capital_k0: k0,
        default_risk_capital_charge_k_ccr: k_ccr,
        cva_risk_capital_charge_k_cva: k_cva,
        effective_capital_annuity_factor: eff_annuity,
        lifetime_capital_valuation_adjustment_kva: kva,
        kva_running_spread_equivalent_bps: kva_bps,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BaCvaDiagnosticsV16<T: Real> {
    pub report: BaCvaReport<T>,
    pub non_differentiable: bool,
}

/// Checked compatibility BA convention: single-name hedges use the counterparty
/// weight, as the legacy input has no reference-name weight or eligibility facts.
/// For regulatory reduced BA supply no hedges; full BA requires those extra facts.
#[inline]
pub fn try_compute_ba_cva_capital<T: Real>(
    spec: &BaCvaPortfolioSpec<T>,
) -> Result<BaCvaDiagnosticsV16<T>, SaCcrEadError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        checked_ba_cva_report(
            &spec.counterparties,
            &spec.index_hedges,
            spec.hurdle_rate,
            spec.risk_free_rate,
        )
    })
}

/// Single-name BA-CVA hedge with explicit reference-entity supervisory risk weight
/// $RW_h$ and Basel MAR50.23 eligibility flag.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaCvaSingleNameHedgeWithRw<T: Real = f64> {
    pub notional: T,
    pub maturity: T,
    pub hedge_correlation: f64,
    /// Supervisory risk weight $RW_h$ of the hedge reference name (Basel MAR50.23).
    pub reference_risk_weight: T,
    /// Eligibility under Basel MAR50.17--MAR50.19; ineligible hedges contribute zero relief.
    pub eligible: bool,
}

impl<T: Real> BaCvaSingleNameHedgeWithRw<T> {
    /// Constructs an eligible single-name hedge from a legacy [`BaCvaSingleNameHedge`]
    /// and an explicit reference-entity risk weight $RW_h$.
    pub fn from_legacy(hedge: BaCvaSingleNameHedge<T>, reference_risk_weight: T) -> Self {
        Self {
            notional: hedge.notional,
            maturity: hedge.maturity,
            hedge_correlation: hedge.hedge_correlation,
            reference_risk_weight,
            eligible: true,
        }
    }
}

/// Counterparty BA-CVA specification supporting distinct single-name proxy-hedge
/// risk weights $RW_h$ (Basel MAR50.23).
#[derive(Clone, Debug, PartialEq)]
pub struct BaCvaCounterpartySpecWithHedgeRw<T: Real = f64> {
    pub risk_weight: T,
    pub effective_maturity: T,
    pub ead: T,
    pub single_name_hedges: Vec<BaCvaSingleNameHedgeWithRw<T>>,
}

/// Full BA-CVA portfolio specification supporting distinct single-name proxy-hedge
/// risk weights $RW_h$ and eligibility flags (Basel MAR50.23).
#[derive(Clone, Debug, PartialEq)]
pub struct BaCvaPortfolioSpecWithHedgeRw<T: Real = f64> {
    pub counterparties: Vec<BaCvaCounterpartySpecWithHedgeRw<T>>,
    pub index_hedges: Vec<BaCvaIndexHedge<T>>,
    pub hurdle_rate: T,
    pub risk_free_rate: T,
}

impl<T: Real> From<&BaCvaPortfolioSpec<T>> for BaCvaPortfolioSpecWithHedgeRw<T> {
    fn from(spec: &BaCvaPortfolioSpec<T>) -> Self {
        Self {
            counterparties: spec
                .counterparties
                .iter()
                .map(|c| BaCvaCounterpartySpecWithHedgeRw {
                    risk_weight: c.risk_weight,
                    effective_maturity: c.effective_maturity,
                    ead: c.ead,
                    single_name_hedges: c
                        .single_name_hedges
                        .iter()
                        .map(|&h| BaCvaSingleNameHedgeWithRw::from_legacy(h, c.risk_weight))
                        .collect(),
                })
                .collect(),
            index_hedges: spec.index_hedges.clone(),
            hurdle_rate: spec.hurdle_rate,
            risk_free_rate: spec.risk_free_rate,
        }
    }
}

/// Evaluates full BA-CVA capital using distinct per-hedge reference risk weights $RW_h$
/// and MAR50.23 eligibility filtering.
pub fn compute_ba_cva_capital_with_hedge_rw<T: Real>(
    spec: &BaCvaPortfolioSpecWithHedgeRw<T>,
) -> BaCvaReport<T> {
    ba_cva_report(
        &spec.counterparties,
        &spec.index_hedges,
        spec.hurdle_rate,
        spec.risk_free_rate,
    )
}

// Adapt both public inputs without copying portfolios in grid replay.
trait BaName<T: Real> {
    fn exposure(&self) -> [T; 3];
    fn hedges(&self) -> impl Iterator<Item = BaCvaSingleNameHedgeWithRw<T>>;
}

impl<T: Real> BaName<T> for BaCvaCounterpartySpec<T> {
    fn exposure(&self) -> [T; 3] {
        [self.risk_weight, self.effective_maturity, self.ead]
    }
    fn hedges(&self) -> impl Iterator<Item = BaCvaSingleNameHedgeWithRw<T>> {
        self.single_name_hedges
            .iter()
            .map(|&h| BaCvaSingleNameHedgeWithRw::from_legacy(h, self.risk_weight))
    }
}

impl<T: Real> BaName<T> for BaCvaCounterpartySpecWithHedgeRw<T> {
    fn exposure(&self) -> [T; 3] {
        [self.risk_weight, self.effective_maturity, self.ead]
    }
    fn hedges(&self) -> impl Iterator<Item = BaCvaSingleNameHedgeWithRw<T>> {
        self.single_name_hedges.iter().copied()
    }
}

/// MAR50.14 reduced norm for already grouped counterparty SCVAs.
#[doc(hidden)]
pub fn ba_cva_reduced_v16<T: Real>(terms: impl Iterator<Item = T> + Clone) -> T {
    reduced_ba_norm(terms, safe_nonnegative_sqrt)
}

pub(crate) fn reduced_ba_norm<T: Real>(
    terms: impl Iterator<Item = T> + Clone,
    root: impl FnOnce(T) -> T,
) -> T {
    if wide_weights(terms.clone().map(|x| x.val())) {
        return scaled_one_factor(terms.map(|x| (x, 0.5)), 0.).0;
    }
    let (sum, squares) = factor_sums(terms.map(|x| (x, x * x)));
    let common = sum * 0.5;
    root(common * common + squares * 0.75)
}

/// Remove an extreme component from the ordinary sum of squares and
/// accumulate its weighted magnitude in an orthogonal norm.
pub(crate) fn split_ba_residual<T: Real>(x: T, variance: f64, wide: &mut T) -> T {
    if !wide_weights(std::iter::once(x.val())) {
        return x;
    }
    if variance != 0. {
        *wide = scaled_hypot(*wide, x * variance.sqrt());
    }
    T::zero()
}

fn ba_cva_report<T: Real>(
    names: &[impl BaName<T>],
    indices: &[BaCvaIndexHedge<T>],
    hurdle: T,
    risk_free: T,
) -> BaCvaReport<T> {
    if names.is_empty() {
        return BaCvaReport {
            scva_by_counterparty: Vec::new(),
            k_reduced: T::zero(),
            k_hedged: T::zero(),
            k_full: T::zero(),
            capital_charge: T::zero(),
            kva_charge: T::zero(),
        };
    }
    let mut scvas = Vec::with_capacity(names.len());
    let mut avg_m = crate::metrics::ExposureSum::new();
    for c in names {
        let [rw, m, ead] = c.exposure();
        scvas.push(standalone_ba(rw, m, ead));
        avg_m.push(m);
    }
    let avg_m = avg_m.mean();
    let k_reduced = ba_cva_reduced_v16(scvas.iter().copied());
    let k_hedged = if indices.is_empty() && names.iter().all(|c| !c.hedges().any(|h| h.eligible)) {
        k_reduced
    } else {
        let mut common = OrderedRiskSum::default();
        let mut sum_net2 = OrderedRiskSum::default();
        let mut sum_hma = OrderedRiskSum::default();
        let mut wide = T::zero();
        for (c, &scva) in names.iter().zip(&scvas) {
            let mut net = net_ba(scva);
            let mut hma = OrderedRiskSum::default();
            for h in c.hedges().filter(|h| h.eligible) {
                let exposure = ba_discounted_product(
                    [h.reference_risk_weight, h.maturity, h.notional],
                    h.maturity,
                    1.,
                );
                let rho = h.hedge_correlation.clamp(0., 1.);
                net.add(-exposure * rho);
                let variance = 1. - rho * rho;
                let ordinary = split_ba_residual(exposure, variance, &mut wide);
                hma.add(ordinary * ordinary * variance);
            }
            let residual = net.value();
            common.add(residual * 0.5);
            let ordinary = split_ba_residual(residual, 0.75, &mut wide);
            sum_net2.add(ordinary * ordinary);
            sum_hma.add(hma.uncompensated_value());
        }
        for h in indices {
            common.add(-ba_discounted_product(
                [h.risk_weight, h.maturity, h.notional],
                h.maturity,
                1.,
            ));
        }
        let sys = split_ba_residual(common.value(), 1., &mut wide);
        let norm = safe_nonnegative_sqrt(
            sys * sys + sum_net2.uncompensated_value() * 0.75 + sum_hma.uncompensated_value(),
        );
        if wide.val() == 0. {
            norm
        } else {
            scaled_hypot(norm, wide)
        }
    };

    let k_full = k_reduced * 0.25 + k_hedged * 0.75;
    let capital_charge = k_full * 0.65;
    let spread_cost = (hurdle - risk_free).max_val(T::zero());
    let kva_charge = ba_discounted_product([capital_charge, spread_cost, avg_m], avg_m, 1.);
    BaCvaReport {
        scva_by_counterparty: scvas,
        k_reduced,
        k_hedged,
        k_full,
        capital_charge,
        kva_charge,
    }
}

/// Checked full BA-CVA capital engine supporting distinct eligible proxy-hedge
/// risk weights $RW_h$ (Basel MAR50.23), wrapped in [`ql_ad::TapeScope::rollback_on_err`].
#[inline]
pub fn try_compute_ba_cva_capital_with_hedge_rw<T: Real>(
    spec: &BaCvaPortfolioSpecWithHedgeRw<T>,
) -> Result<BaCvaDiagnosticsV16<T>, SaCcrEadError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        checked_ba_cva_report(
            &spec.counterparties,
            &spec.index_hedges,
            spec.hurdle_rate,
            spec.risk_free_rate,
        )
    })
}

fn checked_ba_cva_report<T: Real>(
    names: &[impl BaName<T>],
    indices: &[BaCvaIndexHedge<T>],
    hurdle: T,
    risk_free: T,
) -> Result<BaCvaDiagnosticsV16<T>, SaCcrEadError> {
    let check = |x: T, nonnegative: bool| {
        if !x.all_lanes_finite() {
            Err(SaCcrEadError::NonFiniteInput("BA-CVA".into()))
        } else if nonnegative && x.val() < 0.0 {
            Err(SaCcrEadError::InvalidParameter(
                "negative BA-CVA input".into(),
            ))
        } else {
            Ok(())
        }
    };
    check(hurdle, true)?;
    check(risk_free, false)?;
    for c in names {
        for x in c.exposure() {
            check(x, true)?;
        }
        for h in c.hedges() {
            check(h.notional, true)?;
            check(h.maturity, true)?;
            check(h.reference_risk_weight, true)?;
            if !h.hedge_correlation.is_finite() || !(0.0..=1.0).contains(&h.hedge_correlation) {
                return Err(SaCcrEadError::InvalidParameter("hedge correlation".into()));
            }
        }
    }
    for h in indices {
        for x in [h.risk_weight, h.maturity, h.notional] {
            check(x, true)?;
        }
    }
    if names.is_empty() && !indices.is_empty() {
        return Err(SaCcrEadError::InvalidParameter(
            "BA hedges without counterparties".into(),
        ));
    }
    let report = ba_cva_report(names, indices, hurdle, risk_free);
    for x in [
        report.k_reduced,
        report.k_hedged,
        report.k_full,
        report.capital_charge,
        report.kva_charge,
    ] {
        check(x, true)?;
    }
    for &x in &report.scva_by_counterparty {
        check(x, true)?;
    }
    let non_differentiable = (!names.is_empty()
        && (report.k_reduced.val() == 0.0 || report.k_hedged.val() == 0.0))
        || hurdle.val() == risk_free.val();
    Ok(BaCvaDiagnosticsV16 {
        report,
        non_differentiable,
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GreenCvaHedgeMappingV16<T: Real> {
    pub counterparty_index: usize,
    pub reference_risk_weight: T,
    pub eligible: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GreenCvaDiagnosticsV16<T: Real> {
    pub report: GreenFrtbCvaHedgeCapitalReport<T>,
    pub non_differentiable: bool,
}

/// Explicit hedge-to-counterparty mapping and reference weights. SA fields remain
/// labelled Euclidean proxies; use [`crate::sa_cva`] for MAR50. All horizons are years.
#[inline]
pub fn try_evaluate_green_frtb_cva_hedge_relief_and_kva<T: Real>(
    s: &GreenFrtbCvaHedgeCapitalSpec<T>,
    mapping: &[GreenCvaHedgeMappingV16<T>],
) -> Result<GreenCvaDiagnosticsV16<T>, SaCcrEadError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        try_evaluate_green_frtb_cva_hedge_relief_and_kva_inner(s, mapping)
    })
}

fn try_evaluate_green_frtb_cva_hedge_relief_and_kva_inner<T: Real>(
    s: &GreenFrtbCvaHedgeCapitalSpec<T>,
    mapping: &[GreenCvaHedgeMappingV16<T>],
) -> Result<GreenCvaDiagnosticsV16<T>, SaCcrEadError> {
    let n = s.counterparty_sacr_eads.len();
    let h = s.single_name_hedge_notionals.len();
    if s.counterparty_effective_maturities.len() != n
        || s.counterparty_risk_weights.len() != n
        || s.single_name_hedge_maturities.len() != h
        || s.hedge_reference_correlations_rhc.len() != h
        || mapping.len() != h
    {
        return Err(SaCcrEadError::InvalidParameter("CVA dimensions".into()));
    }
    let check = |x: T, nonnegative: bool| {
        if !x.all_lanes_finite() {
            Err(SaCcrEadError::NonFiniteInput("CVA input".into()))
        } else if nonnegative && x.val() < 0.0 {
            Err(SaCcrEadError::InvalidParameter("CVA domain".into()))
        } else {
            Ok(())
        }
    };
    for xs in [
        &s.counterparty_sacr_eads,
        &s.counterparty_effective_maturities,
        &s.counterparty_risk_weights,
        &s.single_name_hedge_notionals,
        &s.single_name_hedge_maturities,
        &s.hedge_reference_correlations_rhc,
    ] {
        for &x in xs {
            check(x, true)?;
        }
    }
    for &x in s
        .sa_cva_spread_deltas
        .iter()
        .chain(&s.sa_cva_vega_sensitivities)
    {
        check(x, false)?;
    }
    for x in [
        s.index_hedge_notional,
        s.index_hedge_maturity,
        s.index_risk_weight,
        s.hurdle_rate_gamma_k,
        s.hedge_margin_funding_spread,
        s.discount_rate,
    ] {
        check(x, true)?;
    }
    if s.discount_rate.val() == 0.0 {
        return Err(SaCcrEadError::InvalidParameter(
            "perpetual KVA discount rate".into(),
        ));
    }
    for (i, map) in mapping.iter().enumerate() {
        check(map.reference_risk_weight, true)?;
        if map.counterparty_index >= n || s.hedge_reference_correlations_rhc[i].val() > 1. {
            return Err(SaCcrEadError::InvalidParameter(
                "hedge mapping/correlation".into(),
            ));
        }
    }
    let diagnostics = green_cva_report(s, Some(mapping));
    let report = &diagnostics.report;
    for x in [
        report.ba_cva_k_reduced_unhedged,
        report.ba_cva_k_hedged,
        report.ba_cva_misalignment_basis_charge,
        report.ba_cva_total_capital_charge,
        report.sa_cva_delta_capital,
        report.sa_cva_vega_capital,
        report.sa_cva_total_capital_charge,
        report.unhedged_lifetime_kva,
        report.hedged_lifetime_kva,
        report.net_kva_savings_after_hedge_mva,
    ] {
        check(x, false)?;
    }
    Ok(diagnostics)
}

fn green_cva_report<T: Real>(
    s: &GreenFrtbCvaHedgeCapitalSpec<T>,
    mapping: Option<&[GreenCvaHedgeMappingV16<T>]>,
) -> GreenCvaDiagnosticsV16<T> {
    use ql_math::scaled_math::mul_ratio;
    let maturity = |m: T| if m.val() < 0. { T::from_f64(1e-8) } else { m };
    let sc: Vec<_> = s
        .counterparty_sacr_eads
        .iter()
        .zip(&s.counterparty_effective_maturities)
        .zip(&s.counterparty_risk_weights)
        .map(|((&ead, &m), &rw)| {
            let m = maturity(m);
            standalone_ba(rw, m, ead)
        })
        .collect();
    let mut net: Vec<_> = sc.iter().copied().map(net_ba).collect();
    let mut basis = Vec::new();
    for (i, &notional) in s.single_name_hedge_notionals.iter().enumerate() {
        let (c, rw, rho, m, n) = if let Some(mapping) = mapping {
            let h = mapping[i];
            if !h.eligible {
                continue;
            }
            (
                h.counterparty_index,
                h.reference_risk_weight,
                s.hedge_reference_correlations_rhc[i],
                s.single_name_hedge_maturities[i],
                notional,
            )
        } else {
            // Keep the unchecked defaults. Surplus hedges carry risk against
            // zero exposure, rather than offsetting an unrelated name.
            if i >= net.len() {
                net.push(OrderedRiskSum::default());
            }
            let rw = s
                .counterparty_risk_weights
                .get(i)
                .copied()
                .unwrap_or_else(|| T::from_f64(0.02));
            let rho = s
                .hedge_reference_correlations_rhc
                .get(i)
                .copied()
                .unwrap_or_else(T::zero)
                .abs()
                .min_val(T::one());
            let m = s
                .single_name_hedge_maturities
                .get(i)
                .copied()
                .unwrap_or_else(T::one);
            (i, rw, rho, maturity(m), notional.abs())
        };
        let amount = ba_discounted_product([rw, m, n], m, 1.);
        net[c].add(-rho * amount);
        let residual = T::one() - rho * rho;
        basis.push(if residual.val() == 0. {
            T::zero()
        } else {
            amount * residual.sqrt()
        });
    }

    let mi = maturity(s.index_hedge_maturity);
    let ih = ba_discounted_product(
        [s.index_risk_weight.abs(), mi, s.index_hedge_notional.abs()],
        mi,
        1.,
    );
    let norm = |x: &[T]| {
        crate::sa_cva::norm_v16(x, |i, j| T::from_f64(if i == j { 1. } else { 0. }))
            .unwrap_or_else(|_| (T::from_f64(f64::NAN), false))
    };
    // MAR50.21 nets each single-name hedge before combining the systematic
    // and idiosyncratic components. The index offsets only the common factor.
    let ba = |names: &[T], index: T, basis: &[T]| {
        let common = signed_sum(
            names
                .iter()
                .map(|&x| x * 0.5)
                .chain(std::iter::once(-index)),
        );
        let terms: Vec<_> = std::iter::once(common)
            .chain(names.iter().map(|&x| x * 0.75_f64.sqrt()))
            .chain(basis.iter().copied())
            .collect();
        norm(&terms)
    };
    let (kr, kr_kink) = ba(&sc, T::zero(), &[]);
    let residuals: Vec<_> = net.iter().map(OrderedRiskSum::value).collect();
    let (kh, kh_kink) = ba(&residuals, ih, &basis);
    let (mis, mis_kink) = norm(&basis);
    let (sd, sd_kink) = norm(&s.sa_cva_spread_deltas);
    let (sv, sv_kink) = norm(&s.sa_cva_vega_sensitivities);
    let discount = if s.discount_rate.val() <= 0. {
        T::from_f64(1e-8)
    } else {
        s.discount_rate
    };
    let kva = |capital| mul_ratio(capital, s.hurdle_rate_gamma_k.max_val(T::zero()), discount);
    let full = (kr * 0.25 + kh * 0.75) * 0.65;
    let mva = (mis + ih) * s.hedge_margin_funding_spread.max_val(T::zero());
    let report = GreenFrtbCvaHedgeCapitalReport {
        ba_cva_k_reduced_unhedged: kr,
        ba_cva_k_hedged: kh,
        ba_cva_misalignment_basis_charge: mis,
        ba_cva_total_capital_charge: full,
        sa_cva_delta_capital: sd,
        sa_cva_vega_capital: sv,
        sa_cva_total_capital_charge: sd + sv,
        unhedged_lifetime_kva: kva(kr * 0.65),
        hedged_lifetime_kva: kva(full),
        net_kva_savings_after_hedge_mva: kva((kr - kh) * (0.65 * 0.75)) - mva,
    };
    GreenCvaDiagnosticsV16 {
        report,
        non_differentiable: kr_kink || kh_kink || mis_kink || sd_kink || sv_kink,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaCcrEadDiagnosticsV16<T: Real> {
    pub report: SaCcrReport<T>,
    /// Flags RC and multiplier contacts on the selected basis, an EAD cap
    /// tie, a degenerate option at strike or a zero aggregate on a live book.
    pub non_differentiable: bool,
}

pub fn try_compute_sa_ccr_ead_v16<T: Real>(
    ns: &SaCcrNettingSet<T>,
) -> Result<SaCcrEadDiagnosticsV16<T>, SaCcrEadError> {
    let (report, kink) = checked_sa_ccr_ead(ns)?;
    let non_differentiable =
        kink || ns.trades.iter().any(|t| {
            t.option_spec.is_some_and(|o| {
                (o.expiry == 0.0 || o.supervisory_vol == 0.0)
                    && o.underlying_price.val() == o.strike.val()
            })
        }) || (!ns.trades.is_empty() && report.add_on_aggregate.val() == 0.0);
    Ok(SaCcrEadDiagnosticsV16 {
        report: *report,
        non_differentiable,
    })
}
