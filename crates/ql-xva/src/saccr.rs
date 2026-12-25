use ql_ad::Real;
use ql_math::{inv_norm_cdf, norm_cdf};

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
/// Basel CRE31/32 Vasicek ASRF IRB correlation and maturity-adjustment parameters `(q_cdf - pd, b, denom_b)`.
pub(crate) fn cre31_vasicek_params<T: Real>(pd: T) -> (T, T, T) {
    let pd_c = pd
        .max_val(T::from_f64(1e-10))
        .min_val(T::from_f64(1.0 - 1e-10));
    let zpd = inv_norm_cdf(pd_c);
    let w_rho = (T::one() - (-pd_c * 50.0).exp()) / T::from_f64(1.0 - (-50.0f64).exp());
    let rho = T::from_f64(0.12) * w_rho + T::from_f64(0.24) * (T::one() - w_rho);
    let b_root = T::from_f64(0.11852) - pd_c.ln() * 0.05478;
    let b = b_root * b_root;
    let q_cdf_minus_pd = ((zpd + rho.sqrt() * T::from_f64(3.090232306))
        / ((T::one() - rho).max_val(T::from_f64(1e-8)).sqrt()))
    .norm_cdf()
        - pd_c;
    let denom_b = (T::one() - b * 1.5).max_val(T::from_f64(1e-8));
    (q_cdf_minus_pd, b, denom_b)
}

/// Basel CRE31/32 Vasicek ASRF IRB capital requirement `K_IRB(pd, lgd, m_eff)`.
#[inline]
pub(crate) fn cre31_vasicek_k_irb<T: Real>(pd: T, lgd: T, m_eff: f64) -> T {
    let (q_cdf_minus_pd, b, denom_b) = cre31_vasicek_params(pd);
    let mm = T::from_f64(m_eff.clamp(1.0, 5.0));
    lgd * q_cdf_minus_pd * (T::one() + (mm - 2.5) * b) / denom_b * 1.06
}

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
    let inv_mat = 1.0 / s.trade_maturity.max(1e-8);
    let kv_factor = s.capital_ratio_requirement * s.cva_risk_weight * (0.65 * 12.5 / 1.4);
    // Keep the legacy non-fallible adapter total at the inverse-normal
    // boundary.  The checked sibling rejects these values; this clamp merely
    // prevents a trusted legacy call from panicking.
    let pd = s
        .counterparty_pd
        .max_val(T::from_f64(1e-10))
        .min_val(T::from_f64(1.0 - 1e-10));
    let lgd = s.counterparty_lgd.max_val(T::from_f64(1e-8));
    let lambda = -(T::one() - pd.min_val(T::from_f64(0.999))).ln();
    let (q_cdf_minus_pd, b, denom_b) = cre31_vasicek_params(pd);
    let w_pd = lgd * q_cdf_minus_pd;
    for (idx, &t) in s.time_grid.iter().enumerate() {
        if t >= s.trade_maturity {
            ead.push(T::zero());
            kccr.push(T::zero());
            kcva.push(T::zero());
            kt.push(T::zero());
            continue;
        }
        let tau = (s.trade_maturity - t).max(1e-4);
        let sd = T::from_f64((1.0 - (-0.05 * tau).exp()) / 0.05);
        let addon = s.trade_notional * sd * 0.005;
        let sig =
            s.mtm_volatility * T::from_f64((t * tau * inv_mat).max(0.0).sqrt()) + T::from_f64(1e-6);
        let mu = s.initial_mtm * T::from_f64(tau * inv_mat);
        let rc = crate::bachelier_pos_mean(mu - s.collateral_threshold, sig);
        let mult = (T::from_f64(0.05)
            + T::from_f64(0.95)
                * ((mu - s.collateral_threshold).min_val(T::zero())
                    / (addon.abs().max_val(T::from_f64(1e-8)) * 1.9))
                    .exp())
        .min_val(T::one());
        let e = (rc + mult * addon) * 1.4;
        let mm = T::from_f64(tau.clamp(1.0, 5.0));
        let w = w_pd * (T::one() + (mm - 2.5) * b) / denom_b * 1.06;
        let kc = s.capital_ratio_requirement * w * e * 12.5;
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
    pub collateral: T,
    pub is_margined: bool,
    pub threshold: T,
    pub mta: T,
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
                _ => {}
            }
        }
        let report = compute_sa_ccr_ead(ns);
        if ![
            report.rc,
            report.add_on_ir,
            report.add_on_fx,
            report.add_on_credit,
            report.add_on_equity,
            report.add_on_commodity,
            report.add_on_aggregate,
            report.multiplier,
            report.pfe,
            report.ead,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
        {
            return Err(SaCcrEadError::NonFiniteInput("SA-CCR output".into()));
        }
        Ok(report)
    })
}

fn sd(start: f64, end: f64) -> f64 {
    let duration = end - start;
    (-0.05 * start).exp() * duration * crate::sa_cva::phi1_decay_v16(0.05 * duration)
}

fn signed_delta<T: Real>(trade: &SaCcrTrade<T>) -> T {
    if let Some(o) = trade.option_spec {
        let phi = if o.is_call { 1.0 } else { -1.0 };
        let omega = if o.is_bought { 1.0 } else { -1.0 };
        let t = o.expiry;
        let st = o.supervisory_vol * t.sqrt();
        let f = o.underlying_price + o.shift;
        let k = o.strike + o.shift;
        if st == 0.0 {
            let p = if f.val() == k.val() {
                0.5
            } else if (f.val() > k.val()) == o.is_call {
                1.0
            } else {
                0.0
            };
            return T::from_f64(omega * phi * p);
        }
        let ratio = f.val() / k.val();
        let log_ratio = if (0.5..=2.0).contains(&ratio) {
            ((f - k) / k).ln_1p()
        } else {
            f.ln() - k.ln()
        };
        let d = (log_ratio + 0.5 * st * st) / st;
        T::from_f64(omega * phi) * (T::from_f64(phi) * d).norm_cdf()
    } else if trade.is_long_primary {
        T::one()
    } else {
        -T::one()
    }
}
fn mf<T: Real>(trade: &SaCcrTrade<T>, ns: &SaCcrNettingSet<T>) -> T {
    if ns.is_margined {
        T::from_f64(1.5 * ns.mpor_years.max(10.0 / 250.0).sqrt())
    } else {
        T::from_f64(trade.maturity.clamp(10.0 / 250.0, 1.0).sqrt())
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

fn one_factor<T: Real>(items: impl IntoIterator<Item = (T, f64, f64)>) -> T {
    let mut common = T::zero();
    let mut idio = T::zero();
    for (x, sf, rho) in items {
        let a = x * sf;
        common += a * rho;
        idio += a * a * (1.0 - rho * rho);
    }
    let q = common * common + idio;
    safe_nonnegative_sqrt(q)
}

pub fn compute_sa_ccr_ead<T: Real>(ns: &SaCcrNettingSet<T>) -> SaCcrReport<T> {
    let v = ns.trades.iter().fold(T::zero(), |a, x| a + x.mtm);
    let collateral = ns.collateral;
    let rc = if ns.is_margined {
        (v - collateral)
            .max_val(ns.threshold + ns.mta - ns.nica)
            .max_val(T::zero())
    } else {
        (v - collateral).max_val(T::zero())
    };
    // These groups are deliberately kept in insertion-order vectors.  The
    // SACCR book is typically small, and a linear walk avoids hashing,
    // randomized iteration, and per-entry hash-table overhead on this hot
    // aggregation path.
    let mut ir: Vec<(&str, [T; 3])> = Vec::new();
    let mut fx: Vec<(String, T)> = Vec::new();
    let mut cr: Vec<(&str, (T, f64, f64))> = Vec::new();
    let mut eq: Vec<(&str, (T, f64, f64))> = Vec::new();
    let mut com: Vec<(&str, &str, T)> = Vec::new();
    for tr in &ns.trades {
        let d = signed_delta(tr) * tr.notional * mf(tr, ns);
        match &tr.asset_class {
            SaCcrAssetClass::InterestRate {
                ccy,
                start_time,
                end_time,
            } => {
                let bucket = if *end_time < 1.0 {
                    0
                } else if *end_time <= 5.0 {
                    1
                } else {
                    2
                };
                let amount = d * sd(*start_time, *end_time);
                if let Some((_, values)) = ir.iter_mut().find(|(key, _)| key == ccy) {
                    values[bucket] += amount;
                } else {
                    let mut values = [T::zero(); 3];
                    values[bucket] = amount;
                    ir.push((ccy, values));
                }
            }
            SaCcrAssetClass::Fx { pair } => {
                let (canonical_pair, inverted) = canonicalize_fx_pair(pair);
                let signed_d = if inverted { -d } else { d };
                if let Some((_, value)) = fx.iter_mut().find(|(key, _)| *key == canonical_pair) {
                    *value += signed_d;
                } else {
                    fx.push((canonical_pair, signed_d));
                }
            }
            SaCcrAssetClass::Credit {
                entity,
                is_index,
                supervisory_factor,
            } => {
                let rho = if *is_index { 0.8 } else { 0.5 };
                let amount = d * sd(0.0, tr.maturity);
                if let Some((_, (value, _, _))) = cr.iter_mut().find(|(key, _)| key == entity) {
                    *value += amount;
                } else {
                    cr.push((entity, (amount, *supervisory_factor, rho)));
                }
            }
            SaCcrAssetClass::Equity { entity, is_index } => {
                let (sf, rho) = if *is_index { (0.20, 0.8) } else { (0.32, 0.5) };
                if let Some((_, (value, _, _))) = eq.iter_mut().find(|(key, _)| key == entity) {
                    *value += d;
                } else {
                    eq.push((entity, (d, sf, rho)));
                }
            }
            SaCcrAssetClass::Commodity {
                hedging_set,
                sub_class,
                supervisory_factor,
            } => {
                let amount = d * *supervisory_factor;
                if let Some((_, _, value)) = com
                    .iter_mut()
                    .find(|(hedge, subclass, _)| hedge == hedging_set && subclass == sub_class)
                {
                    *value += amount;
                } else {
                    com.push((hedging_set, sub_class, amount));
                }
            }
        }
    }
    let mut add_ir = T::zero();
    for (_, b) in &ir {
        let q = b[0] * b[0]
            + b[1] * b[1]
            + b[2] * b[2]
            + T::from_f64(1.4) * b[0] * b[1]
            + T::from_f64(1.4) * b[1] * b[2]
            + T::from_f64(0.6) * b[0] * b[2];
        if q.val() > 0.0 || (q.val() == 0.0 && q.has_nonzero_derivative_lanes()) {
            add_ir += q.sqrt() * 0.005;
        }
    }
    let add_fx = fx.iter().fold(T::zero(), |a, (_, x)| a + x.abs() * 0.04);
    let add_cr = one_factor(cr.iter().map(|(_, (x, s, r))| (*x, *s, *r)));
    let add_eq = one_factor(eq.iter().map(|(_, (x, s, r))| (*x, *s, *r)));
    let mut by_set: Vec<(&str, T, T)> = Vec::new();
    for (hedging_set, _, x) in com {
        if let Some((_, sum, sum_sq)) = by_set.iter_mut().find(|(key, _, _)| key == &hedging_set) {
            *sum += x;
            *sum_sq += x * x * 0.84;
        } else {
            by_set.push((hedging_set, x, x * x * 0.84));
        }
    }
    let add_com = by_set
        .iter()
        .map(|(_, sum, sum_sq)| {
            let q = *sum * 0.4 * *sum * 0.4 + *sum_sq;
            safe_nonnegative_sqrt(q)
        })
        .fold(T::zero(), |a, x| a + x);
    let agg = add_ir + add_fx + add_cr + add_eq + add_com;
    let net_vm = v - collateral;
    let multiplier = if agg.val() <= 0.0 {
        if net_vm.val() < 0.0 {
            T::from_f64(0.05)
        } else {
            T::one()
        }
    } else {
        let arg = net_vm / (agg * 1.9);
        if arg.val() > 50.0 {
            T::one()
        } else {
            (T::from_f64(0.05) + T::from_f64(0.95) * arg.exp()).min_val(T::one())
        }
    };
    let pfe = multiplier * agg;
    let ead = T::from_f64(1.4) * (rc + pfe);
    SaCcrReport {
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
    }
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

fn ba_cva_supervisory_df<T: Real>(maturity: T) -> T {
    crate::sa_cva::phi1_decay_v16(maturity * 0.05)
}

pub fn compute_ba_cva_capital<T: Real>(spec: &BaCvaPortfolioSpec<T>) -> BaCvaReport<T> {
    if spec.counterparties.is_empty() {
        return BaCvaReport {
            scva_by_counterparty: Vec::new(),
            k_reduced: T::zero(),
            k_hedged: T::zero(),
            k_full: T::zero(),
            capital_charge: T::zero(),
            kva_charge: T::zero(),
        };
    }
    let rho = 0.50;
    let one_minus_rho2 = 1.0 - rho * rho;
    let inv_alpha = 1.0 / 1.4;
    let mut scvas = Vec::with_capacity(spec.counterparties.len());
    let mut sum_scva = T::zero();
    let mut sum_scva2 = T::zero();
    let mut sum_net = T::zero();
    let mut sum_net2 = T::zero();
    let mut sum_hma = T::zero();
    let mut avg_m = T::zero();

    for cpty in &spec.counterparties {
        let df_c = ba_cva_supervisory_df(cpty.effective_maturity);
        let scva = cpty.risk_weight * cpty.effective_maturity * cpty.ead * df_c * inv_alpha;
        scvas.push(scva);
        sum_scva += scva;
        sum_scva2 += scva * scva;
        avg_m += cpty.effective_maturity;

        let mut snh = T::zero();
        let mut hma = T::zero();
        for h in &cpty.single_name_hedges {
            let df_h = ba_cva_supervisory_df(h.maturity);
            let h_term = cpty.risk_weight * h.maturity * h.notional * df_h;
            let r_hc = h.hedge_correlation.clamp(0.0, 1.0);
            snh += h_term * r_hc;
            hma += h_term * h_term * (1.0 - r_hc * r_hc);
        }
        let net_c = scva - snh;
        sum_net += net_c;
        sum_net2 += net_c * net_c;
        sum_hma += hma;
    }
    avg_m /= T::from_f64(spec.counterparties.len() as f64);

    let mut ih = T::zero();
    for ind in &spec.index_hedges {
        let df_i = ba_cva_supervisory_df(ind.maturity);
        ih += ind.risk_weight * ind.maturity * ind.notional * df_i;
    }

    let sys_red = sum_scva * rho;
    let reduced2 = sys_red * sys_red + sum_scva2 * one_minus_rho2;
    let k_reduced = safe_nonnegative_sqrt(reduced2);

    let sys_hedged = sum_net * rho - ih;
    let hedged2 = sys_hedged * sys_hedged + sum_net2 * one_minus_rho2 + sum_hma;
    let k_hedged = safe_nonnegative_sqrt(hedged2);

    let k_full = k_reduced * 0.25 + k_hedged * 0.75;
    let capital_charge = k_full * 0.65;
    let spread_cost = (spec.hurdle_rate - spec.risk_free_rate).max_val(T::zero());
    let kva_df = ba_cva_supervisory_df(avg_m);
    let kva_charge = capital_charge * spread_cost * avg_m * kva_df;

    BaCvaReport {
        scva_by_counterparty: scvas,
        k_reduced,
        k_hedged,
        k_full,
        capital_charge,
        kva_charge,
    }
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
    pub unhedged_lifetime_kva: T,
    pub hedged_lifetime_kva: T,
    pub net_kva_savings_after_hedge_mva: T,
}
#[inline]
/// Legacy educational Euclidean SA proxy, not MAR50 sensitivities-based SA-CVA.
pub fn evaluate_green_frtb_cva_hedge_relief_and_kva<T: Real>(
    s: &GreenFrtbCvaHedgeCapitalSpec<T>,
) -> GreenFrtbCvaHedgeCapitalReport<T> {
    let n = s
        .counterparty_sacr_eads
        .len()
        .min(s.counterparty_effective_maturities.len())
        .min(s.counterparty_risk_weights.len());
    let rho = T::from_f64(0.5);
    let mut sum_scva = T::zero();
    let mut sum_scva_sq = T::zero();
    for i in 0..n {
        let m = s.counterparty_effective_maturities[i].max_val(T::from_f64(1e-8));
        let df_m = (T::one() - (-T::from_f64(0.05) * m).exp()) / (T::from_f64(0.05) * m);
        let scva = s.counterparty_risk_weights[i] * m * s.counterparty_sacr_eads[i] * df_m;
        sum_scva += scva;
        sum_scva_sq += scva * scva;
    }
    let kr = (rho * rho * sum_scva * sum_scva + (T::one() - rho * rho) * sum_scva_sq).sqrt();
    let mut sum_snh = T::zero();
    let mut sum_snh_sq = T::zero();
    let mut hma = T::zero();
    for i in 0..s.single_name_hedge_notionals.len() {
        let rhc = s
            .hedge_reference_correlations_rhc
            .get(i)
            .copied()
            .unwrap_or_else(T::zero)
            .abs()
            .min_val(T::one());
        let mh = s
            .single_name_hedge_maturities
            .get(i)
            .copied()
            .unwrap_or_else(T::one)
            .max_val(T::from_f64(1e-8));
        let rw = s
            .counterparty_risk_weights
            .get(i)
            .copied()
            .unwrap_or_else(|| T::from_f64(0.02));
        let df_h = (T::one() - (-T::from_f64(0.05) * mh).exp()) / (T::from_f64(0.05) * mh);
        let snh = rw * mh * s.single_name_hedge_notionals[i].abs() * df_h;
        sum_snh += rhc * snh;
        sum_snh_sq += rhc * rhc * snh * snh;
        hma += (T::one() - rhc * rhc) * snh * snh;
    }
    let mi = s.index_hedge_maturity.max_val(T::from_f64(1e-8));
    let df_i = (T::one() - (-T::from_f64(0.05) * mi).exp()) / (T::from_f64(0.05) * mi);
    let ih = s.index_risk_weight.abs() * mi * s.index_hedge_notional.abs() * df_i;
    let sys_diff = rho * (sum_scva - sum_snh) - ih;
    let idio_sq = (T::one() - rho * rho) * (sum_scva_sq - sum_snh_sq).max_val(T::zero());
    let kh = (sys_diff * sys_diff + idio_sq + hma).sqrt();
    let mis = hma.sqrt();
    let beta = T::from_f64(0.25);
    let total = T::from_f64(0.65) * (beta * kr + (T::one() - beta) * kh);
    let mut sd = T::zero();
    for x in &s.sa_cva_spread_deltas {
        sd += *x * *x;
    }
    let mut sv = T::zero();
    for x in &s.sa_cva_vega_sensitivities {
        sv += *x * *x;
    }
    let sd = sd.sqrt();
    let sv = sv.sqrt();
    let sa = sd + sv;
    let kva_mult =
        s.hurdle_rate_gamma_k.max_val(T::zero()) / s.discount_rate.max_val(T::from_f64(1e-8));
    let un = kr * kva_mult;
    let hed = kh * kva_mult;
    let mva = (mis + ih) * s.hedge_margin_funding_spread.max_val(T::zero());
    GreenFrtbCvaHedgeCapitalReport {
        ba_cva_k_reduced_unhedged: kr,
        ba_cva_k_hedged: kh,
        ba_cva_misalignment_basis_charge: mis,
        ba_cva_total_capital_charge: total,
        sa_cva_delta_capital: sd,
        sa_cva_vega_capital: sv,
        sa_cva_total_capital_charge: sa,
        unhedged_lifetime_kva: un,
        hedged_lifetime_kva: hed,
        net_kva_savings_after_hedge_mva: (un - hed - mva).max_val(T::zero()),
    }
}
// Gregory (2020) & Basel III/IV `SA-CCR` Replacement Cost (`RC`),
// Exponential PFE Multiplier & Supervisory Delta-Adjusted `EAD` Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GregorySaCcrRegulatoryEadSpec<T: Real = f64> {
    pub trade_notional_d: T,
    pub current_mtm_value_v: T,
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
    let s = spec.swap_start_years_s.max_val(T::from_f64(0.05));
    let e = spec.swap_end_years_e.max_val(s + T::from_f64(0.25));

    // BCBS 279 supervisory duration SD = (exp(-0.05 * S) - exp(-0.05 * E)) / 0.05
    let r05 = T::from_f64(0.05);
    let sd = ((-r05 * s).exp() - (-r05 * e).exp()) / r05;

    // Supervisory Black-76 option delta for payer swaption:
    let std = spec.supervisory_option_vol.max_val(T::from_f64(1e-4)) * s.sqrt();
    let d1 = ((spec.forward_rate_p.max_val(T::from_f64(1e-4))
        / spec.option_strike_k.max_val(T::from_f64(1e-4)))
    .ln()
        + T::from_f64(0.5) * std * std)
        / std;
    let delta_sup = norm_cdf(d1);

    let addon = spec.trade_notional_d * sd * delta_sup * spec.supervisory_factor_sf;

    // Smooth Replacement Cost RC = max(V - C, 0):
    let net_vm = spec.current_mtm_value_v - spec.posted_collateral_c;
    let rc = T::from_f64(0.5) * (net_vm + (net_vm * net_vm + T::from_f64(1e-8)).sqrt());

    // BCBS 279 exponential PFE multiplier with 5% floor:
    // mult = min(1, 0.05 + 0.95 * exp((V - C) / (2 * 0.95 * AddOn)))
    let floor = T::from_f64(0.05);
    let one_m_floor = T::from_f64(0.95);
    let exp_arg = (net_vm / (T::from_f64(2.0) * one_m_floor * addon.max_val(T::from_f64(1e-8))))
        .min_val(T::zero());
    let mult = floor + one_m_floor * exp_arg.exp();
    let pfe = mult * addon;

    // SA-CCR Regulatory EAD = alpha * (RC + PFE), alpha = 1.4:
    let ead = T::from_f64(1.4) * (rc + pfe);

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
// Gregory (2020) & Green (2015) Capital Valuation Adjustment (`KVA`) under SA-CCR
// & Hurdle-Rate Regulatory Capital Profile Engine.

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
    pub kva_running_spread_equivalent_bps: T,
}

#[inline]
pub fn evaluate_gregory_saccr_kva_regulatory_capital<T: Real>(
    spec: &GregorySaccrKvaRegulatoryCapitalSpec<T>,
) -> GregorySaccrKvaRegulatoryCapitalReport<T> {
    let ead0 = spec.initial_sa_ccr_ead0.max_val(T::from_f64(1e-4));
    let rw = spec.counterparty_risk_weight_rw.max_val(T::from_f64(0.01));
    let cap_ratio = spec.pillar_1_capital_ratio_k.max_val(T::from_f64(0.08));
    let cva_mult = spec.cva_capital_add_on_multiplier.max_val(T::zero());
    let hk = spec.shareholder_hurdle_rate_hk.max_val(T::from_f64(0.01));
    let r = spec.risk_free_discount_rate_r.max_val(T::zero());
    let mu = spec
        .exposure_amortization_decay_mu
        .max_val(T::from_f64(1e-3));
    let t = spec.portfolio_maturity_years_t.max_val(T::from_f64(0.25));

    // Basel RWA = 12.5 * K_CCR = EAD * RW * (1 + CVA_multiplier):
    let rwa0 = ead0 * rw * (T::one() + cva_mult);
    let k_ccr = ead0 * rw * cap_ratio;
    let k_cva = k_ccr * cva_mult;
    let k0 = k_ccr + k_cva;

    // Integrated discounted capital profile over [0, T] under decay rate (r + mu):
    let tot_decay = r + mu;
    let eff_annuity = (T::one() - (-tot_decay * t).exp()) / tot_decay;
    let kva = hk * k0 * eff_annuity;
    let kva_bps = (kva / (ead0 * eff_annuity)) * T::from_f64(1e4);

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
    ql_ad::TapeScope::rollback_on_err(|| try_compute_ba_cva_capital_inner(spec))
}

fn try_compute_ba_cva_capital_inner<T: Real>(
    spec: &BaCvaPortfolioSpec<T>,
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
    check(spec.hurdle_rate, true)?;
    check(spec.risk_free_rate, false)?;
    for c in &spec.counterparties {
        for x in [c.risk_weight, c.effective_maturity, c.ead] {
            check(x, true)?;
        }
        for h in &c.single_name_hedges {
            check(h.notional, true)?;
            check(h.maturity, true)?;
            if !h.hedge_correlation.is_finite() || !(0.0..=1.0).contains(&h.hedge_correlation) {
                return Err(SaCcrEadError::InvalidParameter("hedge correlation".into()));
            }
        }
    }
    for h in &spec.index_hedges {
        for x in [h.risk_weight, h.maturity, h.notional] {
            check(x, true)?;
        }
    }
    if spec.counterparties.is_empty() && !spec.index_hedges.is_empty() {
        return Err(SaCcrEadError::InvalidParameter(
            "BA hedges without counterparties".into(),
        ));
    }
    let report = compute_ba_cva_capital(spec);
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
    let non_differentiable = (!spec.counterparties.is_empty()
        && (report.k_reduced.val() == 0.0 || report.k_hedged.val() == 0.0))
        || spec.hurdle_rate.val() == spec.risk_free_rate.val();
    Ok(BaCvaDiagnosticsV16 {
        report,
        non_differentiable,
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
    if spec.counterparties.is_empty() {
        return BaCvaReport {
            scva_by_counterparty: Vec::new(),
            k_reduced: T::zero(),
            k_hedged: T::zero(),
            k_full: T::zero(),
            capital_charge: T::zero(),
            kva_charge: T::zero(),
        };
    }
    let rho = 0.50;
    let one_minus_rho2 = 1.0 - rho * rho;
    let inv_alpha = 1.0 / 1.4;
    let mut scvas = Vec::with_capacity(spec.counterparties.len());
    let mut sum_scva = T::zero();
    let mut sum_scva2 = T::zero();
    let mut sum_net = T::zero();
    let mut sum_net2 = T::zero();
    let mut sum_hma = T::zero();
    let mut avg_m = T::zero();

    for cpty in &spec.counterparties {
        let df_c = ba_cva_supervisory_df(cpty.effective_maturity);
        let scva = cpty.risk_weight * cpty.effective_maturity * cpty.ead * df_c * inv_alpha;
        scvas.push(scva);
        sum_scva += scva;
        sum_scva2 += scva * scva;
        avg_m += cpty.effective_maturity;

        let mut snh = T::zero();
        let mut hma = T::zero();
        for h in &cpty.single_name_hedges {
            if !h.eligible {
                continue;
            }
            let df_h = ba_cva_supervisory_df(h.maturity);
            let h_term = h.reference_risk_weight * h.maturity * h.notional * df_h;
            let r_hc = h.hedge_correlation.clamp(0.0, 1.0);
            snh += h_term * r_hc;
            hma += h_term * h_term * (1.0 - r_hc * r_hc);
        }
        let net_c = scva - snh;
        sum_net += net_c;
        sum_net2 += net_c * net_c;
        sum_hma += hma;
    }
    avg_m /= T::from_f64(spec.counterparties.len() as f64);

    let mut ih = T::zero();
    for ind in &spec.index_hedges {
        let df_i = ba_cva_supervisory_df(ind.maturity);
        ih += ind.risk_weight * ind.maturity * ind.notional * df_i;
    }

    let sys_red = sum_scva * rho;
    let reduced2 = sys_red * sys_red + sum_scva2 * one_minus_rho2;
    let k_reduced = safe_nonnegative_sqrt(reduced2);

    let sys_hedged = sum_net * rho - ih;
    let hedged2 = sys_hedged * sys_hedged + sum_net2 * one_minus_rho2 + sum_hma;
    let k_hedged = safe_nonnegative_sqrt(hedged2);

    let k_full = k_reduced * 0.25 + k_hedged * 0.75;
    let capital_charge = k_full * 0.65;
    let spread_cost = (spec.hurdle_rate - spec.risk_free_rate).max_val(T::zero());
    let kva_df = ba_cva_supervisory_df(avg_m);
    let kva_charge = capital_charge * spread_cost * avg_m * kva_df;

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
    ql_ad::TapeScope::rollback_on_err(|| try_compute_ba_cva_capital_with_hedge_rw_inner(spec))
}

fn try_compute_ba_cva_capital_with_hedge_rw_inner<T: Real>(
    spec: &BaCvaPortfolioSpecWithHedgeRw<T>,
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
    check(spec.hurdle_rate, true)?;
    check(spec.risk_free_rate, false)?;
    for c in &spec.counterparties {
        for x in [c.risk_weight, c.effective_maturity, c.ead] {
            check(x, true)?;
        }
        for h in &c.single_name_hedges {
            check(h.notional, true)?;
            check(h.maturity, true)?;
            check(h.reference_risk_weight, true)?;
            if !h.hedge_correlation.is_finite() || !(0.0..=1.0).contains(&h.hedge_correlation) {
                return Err(SaCcrEadError::InvalidParameter("hedge correlation".into()));
            }
        }
    }
    for h in &spec.index_hedges {
        for x in [h.risk_weight, h.maturity, h.notional] {
            check(x, true)?;
        }
    }
    if spec.counterparties.is_empty() && !spec.index_hedges.is_empty() {
        return Err(SaCcrEadError::InvalidParameter(
            "BA hedges without counterparties".into(),
        ));
    }
    let report = compute_ba_cva_capital_with_hedge_rw(spec);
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
    let non_differentiable = (!spec.counterparties.is_empty()
        && (report.k_reduced.val() == 0.0 || report.k_hedged.val() == 0.0))
        || spec.hurdle_rate.val() == spec.risk_free_rate.val();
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
    let mut sc = Vec::with_capacity(n);
    for i in 0..n {
        let m = s.counterparty_effective_maturities[i];
        sc.push(
            s.counterparty_risk_weights[i]
                * m
                * (s.counterparty_sacr_eads[i] / 1.4)
                * ba_cva_supervisory_df(m),
        );
    }
    let mut net = sc.clone();
    let mut basis = Vec::new();
    for (i, mapping) in mapping.iter().enumerate() {
        check(mapping.reference_risk_weight, true)?;
        let rho = s.hedge_reference_correlations_rhc[i];
        if mapping.counterparty_index >= n || rho.val() > 1.0 {
            return Err(SaCcrEadError::InvalidParameter(
                "hedge mapping/correlation".into(),
            ));
        }
        if !mapping.eligible {
            continue;
        }
        let m = s.single_name_hedge_maturities[i];
        let amount = mapping.reference_risk_weight
            * m
            * s.single_name_hedge_notionals[i]
            * ba_cva_supervisory_df(m);
        net[mapping.counterparty_index] -= rho * amount;
        // Preserve endpoint jets by treating sqrt(1-rho^2) only on its interior.
        let residual = T::one() - rho * rho;
        basis.push(if residual.val() == 0.0 {
            T::zero()
        } else {
            amount * residual.sqrt()
        });
    }
    let norm = |x: &[T]| {
        crate::sa_cva::norm_v16(x, |i, j| T::from_f64(if i == j { 1.0 } else { 0.0 }))
            .map_err(|e| SaCcrEadError::NonFiniteInput(e.to_string()))
    };
    let reduced: Vec<_> = std::iter::once(sc.iter().copied().fold(T::zero(), |a, x| a + x) * 0.5)
        .chain(sc.iter().map(|&x| x * 0.75_f64.sqrt()))
        .collect();
    let ih = s.index_risk_weight
        * s.index_hedge_maturity
        * s.index_hedge_notional
        * ba_cva_supervisory_df(s.index_hedge_maturity);
    let hedged: Vec<_> =
        std::iter::once(net.iter().copied().fold(T::zero(), |a, x| a + x) * 0.5 - ih)
            .chain(net.iter().map(|&x| x * 0.75_f64.sqrt()))
            .chain(basis.iter().copied())
            .collect();
    let (kr, kr_kink) = norm(&reduced)?;
    let (kh, kh_kink) = norm(&hedged)?;
    let (mis, mis_kink) = norm(&basis)?;
    let (sd, sd_kink) = norm(&s.sa_cva_spread_deltas)?;
    let (sv, sv_kink) = norm(&s.sa_cva_vega_sensitivities)?;
    let kva = s.hurdle_rate_gamma_k / s.discount_rate;
    let report = GreenFrtbCvaHedgeCapitalReport {
        ba_cva_k_reduced_unhedged: kr,
        ba_cva_k_hedged: kh,
        ba_cva_misalignment_basis_charge: mis,
        ba_cva_total_capital_charge: (kr * 0.25 + kh * 0.75) * 0.65,
        sa_cva_delta_capital: sd,
        sa_cva_vega_capital: sv,
        sa_cva_total_capital_charge: sd + sv,
        unhedged_lifetime_kva: kr * kva,
        hedged_lifetime_kva: kh * kva,
        net_kva_savings_after_hedge_mva: (kr - kh) * kva
            - (mis + ih) * s.hedge_margin_funding_spread,
    };
    for x in [
        report.ba_cva_total_capital_charge,
        report.sa_cva_total_capital_charge,
        report.unhedged_lifetime_kva,
        report.hedged_lifetime_kva,
        report.net_kva_savings_after_hedge_mva,
    ] {
        check(x, false)?;
    }
    Ok(GreenCvaDiagnosticsV16 {
        report,
        non_differentiable: kr_kink || kh_kink || mis_kink || sd_kink || sv_kink,
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaCcrEadDiagnosticsV16<T: Real> {
    pub report: SaCcrReport<T>,
    pub non_differentiable: bool,
}

pub fn try_compute_sa_ccr_ead_v16<T: Real>(
    ns: &SaCcrNettingSet<T>,
) -> Result<SaCcrEadDiagnosticsV16<T>, SaCcrEadError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let report = try_compute_sa_ccr_ead(ns)?;
        let non_differentiable = ns.trades.iter().any(|t| {
            t.option_spec.is_some_and(|o| {
                (o.expiry == 0.0 || o.supervisory_vol == 0.0)
                    && o.underlying_price.val() == o.strike.val()
            })
        }) || (!ns.trades.is_empty()
            && report.add_on_aggregate.val() == 0.0);
        Ok(SaCcrEadDiagnosticsV16 {
            report,
            non_differentiable,
        })
    })
}
