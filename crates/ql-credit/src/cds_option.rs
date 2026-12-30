//! Black's option on a forward CDS spread, including front-end protection.
//!
//! Invalid inputs to the time-only spread reports produce NaN in affected
//! amounts. Misaligned profile arrays give empty projected vectors. Signed
//! notionals scale the cash marks. Discount rates may have either sign
//! unless a stochastic rate model explicitly requires a nonnegative state.
use crate::{
    SurvivalProbabilityCurve, discounted_annuity, structural_and_migration::discounted_fraction,
};
use ql_ad::{Real, ScaledJetCoeff, sum_products};
use ql_curves::YieldTermStructure;

// Compact reports have no error channel. Keep valid zero boundaries and
// propagate unavailable quantities instead of inventing a market quote.
fn within<T: Real>(x: T, low: f64, high: f64) -> bool {
    x.all_lanes_finite() && (low..=high).contains(&x.val())
}

fn bounded<T: Real>(x: T, low: f64, high: f64) -> T {
    if within(x, low, high) {
        x
    } else {
        T::from_f64(f64::NAN)
    }
}

fn positive<T: Real>(x: T) -> T {
    if x.val() > 0. && x.all_lanes_finite() {
        x
    } else {
        T::from_f64(f64::NAN)
    }
}

fn finite<T: Real>(x: T) -> T {
    bounded(x, f64::MIN, f64::MAX)
}

fn nonnegative<T: Real>(x: T) -> T {
    bounded(x, 0., f64::MAX)
}

fn fraction<T: Real>(x: T) -> T {
    bounded(x, 0., 1.)
}

fn ordered_times<T: Real>(times: &[T]) -> bool {
    !times.is_empty()
        && times.iter().all(Real::all_lanes_finite)
        && times.windows(2).all(|w| w[0].val() <= w[1].val())
}

fn aligned_profile<T: Real>(times: &[T], profiles: &[&[T]]) -> bool {
    ordered_times(times)
        && times[0].val() >= 0.
        && profiles.iter().all(|values| {
            values.len() == times.len()
                && values.iter().all(|x| x.all_lanes_finite() && x.val() >= 0.)
        })
}

fn compatible_curve<T: Real>(
    discount: &impl YieldTermStructure<T>,
    credit: &SurvivalProbabilityCurve<T>,
) -> bool {
    discount.reference_date() == credit.reference_date && credit.validate_nodes().is_ok()
}

/// Black (1976) CDS option.  `risky_annuity` is the PV of one unit of
/// running spread, `default_prob_to_expiry` is the cumulative default
/// probability to option expiry, and `discount_to_expiry` is its discount
/// factor.  A payer option is a call on the spread; a receiver is a put.
#[allow(clippy::too_many_arguments)]
pub fn black_cds_option_price<T: Real>(
    forward_spread: T,
    strike_spread: T,
    risky_annuity: T,
    vol: T,
    expiry: T,
    default_prob_to_expiry: T,
    discount_to_expiry: T,
    recovery: T,
    notional: T,
    is_payer: bool,
    knocks_out: bool,
) -> T {
    let add_protection = !knocks_out && is_payer;
    if !notional.all_lanes_finite()
        || (add_protection
            && (!within(recovery, 0., 1.)
                || !within(default_prob_to_expiry, 0., 1.)
                || !within(discount_to_expiry, 0., f64::MAX)))
        || [risky_annuity, forward_spread, strike_spread, vol, expiry]
            .into_iter()
            .any(|x| !within(x, 0., f64::MAX))
    {
        return T::from_f64(f64::NAN);
    }
    let option = cash_spread_payoff(
        forward_spread,
        strike_spread,
        risky_annuity,
        vol,
        expiry,
        is_payer,
        notional,
    );
    let fep = if add_protection {
        exercise_protection(
            notional,
            recovery,
            default_prob_to_expiry,
            discount_to_expiry,
        )
    } else {
        T::zero()
    };
    option + fep
}

pub(super) fn exercise_protection<T: Real>(notional: T, recovery: T, pd: T, df: T) -> T {
    sum_products(&[(
        ScaledJetCoeff::from_f64(1.),
        [notional, T::one() - recovery, pd, df],
    )])
}

// Supply the cash annuity to Black so a small tail can survive in currency.
// Keep the unit calculation if the cash annuity itself is out of range.
pub(super) fn cash_spread_payoff<T: Real>(
    forward: T,
    strike: T,
    annuity: T,
    vol: T,
    expiry: T,
    payer: bool,
    notional: T,
) -> T {
    if (annuity.val() * notional.val()).is_normal() {
        black_spread_payoff(forward, strike, annuity * notional, vol, expiry, payer)
    } else {
        black_spread_payoff(forward, strike, annuity, vol, expiry, payer) * notional
    }
}

pub(super) fn black_spread_payoff<T: Real>(
    forward_spread: T,
    strike_spread: T,
    risky_annuity: T,
    vol: T,
    expiry: T,
    is_payer: bool,
) -> T {
    black_spread_with_gap(
        forward_spread,
        strike_spread,
        forward_spread - strike_spread,
        risky_annuity,
        vol,
        expiry,
        is_payer,
    )
}

fn black_spread_with_gap<T: Real>(
    forward_spread: T,
    strike_spread: T,
    gap: T,
    risky_annuity: T,
    vol: T,
    expiry: T,
    is_payer: bool,
) -> T {
    if vol.val() == 0.
        && expiry.val() > 0.
        && gap.val() == 0.
        && (forward_spread.val() <= 0. || !forward_spread.same_value_and_risk(&strike_spread))
    {
        return risky_annuity * (if is_payer { gap } else { -gap }).max_val(T::zero());
    }
    ql_vol::black76_price_with_difference(
        forward_spread,
        strike_spread,
        gap,
        if vol.val() < 0. { -vol } else { vol },
        expiry,
        risky_annuity,
        is_payer,
    )
}

// At par the loss and surviving-notional adjustment can both be smaller
// than one ulp of spread. Net all four amounts before rounding to cash.
pub(super) fn index_exercise_cash<T: Real>(
    protection: T,
    fep: T,
    annuity: T,
    strike: T,
    adjustment: T,
) -> T {
    let one = ScaledJetCoeff::from_f64(1.);
    sum_products(&[
        (one, [protection, T::one()]),
        (one, [fep, T::one()]),
        (-one, [strike, annuity]),
        (-one, [adjustment, annuity]),
    ])
}

#[derive(Clone, Debug, PartialEq)]
pub struct CdsSwaptionSpec<T: Real = f64> {
    pub notional: T,
    pub strike_spread: T,
    pub option_expiry: f64,
    pub maturity: f64,
    pub recovery: T,
    /// Underlying coupon for identification. This running-spread option
    /// uses the contractual strike directly in the payoff.
    pub running_spread: T,
    pub vol: T,
    /// Nondecreasing absolute curve times. Only payments strictly after exercise
    /// through maturity enter the forward. A duplicate date adds no accrual.
    pub payment_times: Vec<f64>,
    pub knocks_out_on_default: bool,
    pub is_payer: bool,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CdsSwaptionValuation<T: Real> {
    pub npv: T,
    /// Includes the loss adjustment for a non-knockout payer. The option
    /// itself uses the unadjusted spread plus a separate default payment.
    pub forward_spread: T,
    pub risky_annuity: T,
    pub protection_pv: T,
    /// Discounted front-end protection per unit notional, zero for a receiver.
    pub fep: T,
}

fn forward_payments<'a, T: Real>(
    times: &'a [f64],
    expiry: f64,
    maturity: f64,
    discount: &'a impl YieldTermStructure<T>,
) -> impl Iterator<Item = (f64, T)> + 'a {
    times
        .iter()
        .copied()
        .filter(move |&t| t > expiry && t <= maturity)
        .map(move |t| (t, discount.discount_factor(t)))
}

fn swaption_legs<T: Real>(
    expiry: f64,
    recovery: T,
    credit: &SurvivalProbabilityCurve<T>,
    payments: impl Iterator<Item = (f64, T)>,
) -> (T, T, T) {
    let survival = credit.survival_probability(expiry);
    let (mut prev_t, mut prev_surv) = (expiry, survival);
    let (mut prot, mut ann) = (T::zero(), T::zero());
    for (t, df) in payments {
        let surv = credit.survival_probability(t);
        prot += (T::one() - recovery) * df * credit.default_probability(prev_t, t);
        ann += df * (t - prev_t) * (prev_surv + surv) * 0.5;
        (prev_t, prev_surv) = (t, surv);
    }
    (prot, ann, survival)
}

pub(crate) fn unit_spread<T: Real>(cash: T, annuity: T) -> T {
    if annuity.val() > 0.0 {
        cash / annuity
    } else {
        T::zero()
    }
}

pub fn price_cds_swaption_from_curves<T: Real>(
    s: &CdsSwaptionSpec<T>,
    discount: &impl ql_curves::YieldTermStructure<T>,
    credit: &crate::SurvivalProbabilityCurve<T>,
) -> CdsSwaptionValuation<T> {
    let te = s.option_expiry;
    if !te.is_finite()
        || te < 0.
        || !s.maturity.is_finite()
        || s.maturity <= te
        || !ordered_times(&s.payment_times)
        || !compatible_curve(discount, credit)
        || !within(s.recovery, 0., 1.)
    {
        let nan = T::from_f64(f64::NAN);
        return CdsSwaptionValuation {
            npv: nan,
            forward_spread: nan,
            risky_annuity: nan,
            protection_pv: nan,
            fep: nan,
        };
    }
    let payments = forward_payments(&s.payment_times, te, s.maturity, discount);
    let (prot, ann, _) = swaption_legs(te, s.recovery, credit, payments);
    let pd = credit.default_probability(0.0, te);
    let df_te = discount.discount_factor(te);
    let fep = if s.knocks_out_on_default || !s.is_payer {
        T::zero()
    } else {
        exercise_protection(T::one(), s.recovery, pd, df_te)
    };

    // Black is written on the survival-conditional spread.  Front-end
    // protection is an additive payoff for a non-knockout payer; putting it
    // into the forward and then also treating the option as knockout would
    // incorrectly truncate that payoff at the strike.
    let npv = black_cds_option_price(
        unit_spread(prot, ann),
        s.strike_spread,
        ann,
        s.vol,
        T::from_f64(te),
        pd,
        df_te,
        s.recovery,
        s.notional,
        s.is_payer,
        s.knocks_out_on_default,
    );
    CdsSwaptionValuation {
        npv,
        forward_spread: unit_spread(prot + fep, ann),
        risky_annuity: ann,
        protection_pv: prot,
        fep,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct IndexCdsSwaptionSpec<T: Real = f64> {
    pub notional: T,
    pub index_coupon: T,
    pub strike_spread: T,
    pub option_expiry: f64,
    pub maturity: f64,
    /// Absolute curve times, as in [`CdsSwaptionSpec`].
    pub payment_times: Vec<f64>,
    /// One strictly positive weight and one recovery for each survival curve.
    pub constituent_weights: Vec<f64>,
    pub constituent_recoveries: Vec<T>,
    pub vol: T,
    pub is_payer: bool,
    pub include_fep: bool,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct IndexCdsSwaptionValuation<T: Real> {
    pub npv: T,
    /// Zero if the annuity vanishes. The cash valuation still includes any loss at exercise.
    pub fep_adjusted_forward_spread: T,
    pub adjusted_strike_spread: T,
    pub pool_risky_annuity: T,
    pub pool_protection_pv: T,
    pub pool_fep_pv: T,
    pub expected_surviving_factor: T,
}
/// Market Black approximation on the loss-adjusted index spread. Front-end
/// protection enters the exercise decision for both payer and receiver.
/// For a separate all-name default event use [`price_morini_brigo_credit_index_option`].
pub fn price_index_cds_swaption<T: Real>(
    s: &IndexCdsSwaptionSpec<T>,
    discount: &impl ql_curves::YieldTermStructure<T>,
    curves: &[crate::SurvivalProbabilityCurve<T>],
) -> IndexCdsSwaptionValuation<T> {
    let weights = &s.constituent_weights;
    if curves.len() != weights.len()
        || curves.len() != s.constituent_recoveries.len()
        || curves.is_empty()
        || !ordered_times(&s.payment_times)
        || !s.option_expiry.is_finite()
        || s.option_expiry < 0.
        || !s.maturity.is_finite()
        || s.maturity <= s.option_expiry
        || weights.iter().any(|w| !w.is_finite() || *w <= 0.)
        || s.constituent_recoveries.iter().any(|&r| !within(r, 0., 1.))
        || curves
            .iter()
            .any(|curve| !compatible_curve(discount, curve))
    {
        let nan = T::from_f64(f64::NAN);
        return IndexCdsSwaptionValuation {
            npv: nan,
            fep_adjusted_forward_spread: nan,
            adjusted_strike_spread: nan,
            pool_risky_annuity: nan,
            pool_protection_pv: nan,
            pool_fep_pv: nan,
            expected_surviving_factor: nan,
        };
    }
    let mut wsum = weights.iter().sum::<f64>();
    let mut scale = 1.0;
    if wsum.is_infinite() {
        scale = weights.iter().copied().fold(0.0, f64::max);
        wsum = weights.iter().map(|w| w / scale).sum();
    }
    let mut ann = T::zero();
    let mut prot = T::zero();
    let mut fep = T::zero();
    let mut surv = T::zero();
    let mut defaults = T::zero();
    let te = s.option_expiry;
    let df_te = discount.discount_factor(te);
    let payment_data: Vec<_> =
        forward_payments(&s.payment_times, te, s.maturity, discount).collect();
    for ((curve, &weight), &rec) in curves.iter().zip(weights).zip(&s.constituent_recoveries) {
        let w = T::from_f64(weight / scale / wsum);
        let (c_prot, c_ann, q_te) = swaption_legs(te, rec, curve, payment_data.iter().copied());
        ann += w * c_ann;
        prot += w * c_prot;
        surv += w * q_te;
        let pd = curve.default_probability(0.0, te);
        defaults += w * pd;
        if s.include_fep {
            fep += w * (T::one() - rec) * df_te * pd;
        }
    }
    let k = finite(s.strike_spread);
    let c = nonnegative(s.index_coupon);
    let (base, adjustment) = if defaults.val() <= 0.5 {
        (k, (c - k) * defaults)
    } else {
        (c, (k - c) * surv)
    };
    let kadj = base + adjustment;
    let npv = black_spread_with_gap(
        prot + fep,
        kadj * ann,
        index_exercise_cash(prot, fep, ann, base, adjustment),
        finite(s.notional),
        nonnegative(s.vol),
        T::from_f64(s.option_expiry),
        s.is_payer,
    );
    IndexCdsSwaptionValuation {
        npv,
        fep_adjusted_forward_spread: unit_spread(prot + fep, ann),
        adjusted_strike_spread: kadj,
        pool_risky_annuity: ann,
        pool_protection_pv: prot,
        pool_fep_pv: fep,
        expected_surviving_factor: surv,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CmCdsMarketModelSpec<T: Real = f64> {
    pub notional: T,
    /// Strictly increasing through every reset and its projected payments.
    pub grid_times: Vec<f64>,
    pub start_idx: usize,
    pub end_idx: usize,
    pub cm_tenor_periods: usize,
    pub participation_rate: T,
    pub lgd: T,
    /// Indexed by the starting grid point of each projected interval.
    pub forward_cds_vols: Vec<T>,
    pub forward_cds_corr: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CmCdsValuation<T: Real> {
    pub seller_npv: T,
    pub cmcds_premium_leg_pv: T,
    pub protection_leg_pv: T,
    pub fair_participation_rate: T,
    pub convexity_adjustment_pv: T,
    pub projected_cm_rates: Vec<T>,
}

/// Brigo's frozen-drift approximation (Proposition 2.4). The reset at
/// grid point j−1 references payments j through j + cm_tenor_periods.
pub fn price_cmcds_market_model<T: Real>(
    spec: &CmCdsMarketModelSpec<T>,
    discount: &impl ql_curves::YieldTermStructure<T>,
    credit: &crate::SurvivalProbabilityCurve<T>,
) -> CmCdsValuation<T> {
    let a = spec.start_idx;
    let b = spec.end_idx;
    let c = spec.cm_tenor_periods;
    let max_idx = b.saturating_add(c);
    if b <= a
        || spec.grid_times.len() <= max_idx
        || spec.forward_cds_vols.len() < max_idx
        || !compatible_curve(discount, credit)
        || !within(spec.lgd, 0., 1.)
        || !within(spec.forward_cds_corr, -1., 1.)
        || spec.grid_times[a..=max_idx]
            .iter()
            .any(|&t| !t.is_finite() || t < 0.)
        || spec.grid_times[a..=max_idx]
            .windows(2)
            .any(|w| w[1] <= w[0])
        || spec.forward_cds_vols[a..max_idx]
            .iter()
            .any(|&v| !within(v, 0., f64::MAX))
    {
        let nan = T::from_f64(f64::NAN);
        return CmCdsValuation {
            seller_npv: nan,
            cmcds_premium_leg_pv: nan,
            protection_leg_pv: nan,
            fair_participation_rate: nan,
            convexity_adjustment_pv: nan,
            projected_cm_rates: Vec::new(),
        };
    }

    // Conditional on survival at the previous reset, the one-period
    // spread times its annuity is the discounted loss. The drift ratio
    // R / (R + LGD / alpha) equals the conditional default probability.
    let periods: Vec<_> = (a..max_idx)
        .map(|k| {
            let from = spec.grid_times[k];
            let to = spec.grid_times[k + 1];
            let df = discount.discount_factor(to);
            let log_survival = -credit.integrated_hazard(from, to);
            let pd = -log_survival.exp_m1();
            let annuity = df * (to - from);
            (
                annuity,
                df * spec.lgd * pd,
                log_survival.exp(),
                pd,
                spec.forward_cds_vols[k],
            )
        })
        .collect();

    let mut prem_unscaled = T::zero();
    let mut prot_pv = T::zero();
    let mut convexity = T::zero();
    let mut cm_rates = Vec::with_capacity(b - a);
    let mut survival = credit.survival_probability(spec.grid_times[a]);

    for j in 0..b - a {
        let t_reset = spec.grid_times[a + j];
        let (ann_j, loss_j, q_j, _, _) = periods[j];
        // Factor survival to the first payment out of the annuity
        // weights, so projection still works on a distressed name.
        let mut annuity = ann_j;
        let mut adjusted_loss = loss_j;
        let mut uplift = T::zero();
        let mut drift_sum = T::zero();
        let mut relative = T::one();
        for &(ann, loss, q, pd, sigma) in &periods[j + 1..=j + c] {
            drift_sum += spec.forward_cds_corr * sigma * pd;
            let drift = sigma * drift_sum * t_reset;
            let cash = q_j * relative * loss;
            adjusted_loss += cash * drift.exp();
            uplift += cash * drift.exp_m1();
            relative *= q;
            annuity += relative * ann;
        }
        let weight = survival * unit_spread(ann_j, annuity);
        cm_rates.push(unit_spread(adjusted_loss, q_j * annuity));
        prem_unscaled += weight * adjusted_loss;
        convexity += weight * uplift;
        prot_pv += survival * loss_j;
        survival *= q_j;
    }

    let fair_phi = unit_spread(prot_pv, prem_unscaled);
    let notional = finite(spec.notional);
    let prem_pv = notional * finite(spec.participation_rate) * prem_unscaled;
    let prot_total = notional * prot_pv;
    let conv_adj = notional * convexity;

    CmCdsValuation {
        seller_npv: prem_pv - prot_total,
        cmcds_premium_leg_pv: prem_pv,
        protection_leg_pv: prot_total,
        fair_participation_rate: fair_phi,
        convexity_adjustment_pv: conv_adj,
        projected_cm_rates: cm_rates,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SchonbucherDefaultableRangeAccrualCapSpec<T: Real = f64> {
    pub notional: T,
    /// Nondecreasing payment times in years from valuation. Repeated
    /// dates have zero accrual and zero incremental default mass.
    pub payment_times: Vec<T>,
    pub risk_free_rate: T,
    /// Forward hazard over each interval ending at the corresponding payment.
    pub initial_hazard_rates: Vec<T>,
    pub base_recovery_rate: T,
    /// One volatility per payment. Use explicit zeros for deterministic spreads.
    pub spread_volatilities: Vec<T>,
    pub spread_cap_strike: T,
    /// Equal barriers define an empty range. Reversed barriers invalidate
    /// the in-range probability and range coupon only.
    pub accrual_spread_lower: T,
    pub accrual_spread_upper: T,
    pub range_accrual_coupon_rate: T,
    pub recovery_spread_correlation: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SchonbucherDefaultableRangeAccrualCapReport<T: Real = f64> {
    pub forward_credit_spreads: Vec<T>,
    pub survival_discount_factors: Vec<T>,
    pub credit_spread_cap_npv: T,
    pub credit_spread_floor_npv: T,
    pub survival_range_accrual_probabilities: Vec<T>,
    pub defaultable_range_accrual_note_npv: T,
    /// Scenario charge on losses paid at each bucket end, scaled by
    /// 1% times the absolute recovery/spread stress multiplier.
    pub stochastic_recovery_markdown_pv: T,
}
fn spread_range_probability<T: Real>(f: T, lo: T, hi: T, std_dev: T) -> T {
    use ql_math::scaled_math::log_ratio;
    if !lo.all_lanes_finite() || !hi.all_lanes_finite() || hi.val() < lo.val() {
        return T::from_f64(f64::NAN);
    }
    if hi.val() <= 0. || hi.val() == lo.val() {
        return T::zero();
    }
    let below = |k| ql_vol::black76_digital_with_difference(f, k, f - k, std_dev, T::one(), false);
    if lo.val() <= 0. {
        return below(hi);
    }
    if f.val() <= 0. || std_dev.val() == 0. {
        return below(hi) - below(lo);
    }
    let z = |k| log_ratio(k, f) / std_dev + std_dev * 0.5;
    let left = z(lo);
    let width = log_ratio(hi, lo) / std_dev;
    if width.val() * (1. + left.val().abs()) < 0.01 {
        ql_math::normal_cdf_increment(left, width)
    } else if left.val() > 0. {
        (-left).norm_cdf() - (-z(hi)).norm_cdf()
    } else {
        z(hi).norm_cdf() - left.norm_cdf()
    }
}

pub fn evaluate_schonbucher_defaultable_range_accrual_and_spread_cap<T: Real>(
    s: &SchonbucherDefaultableRangeAccrualCapSpec<T>,
) -> SchonbucherDefaultableRangeAccrualCapReport<T> {
    if !aligned_profile(
        &s.payment_times,
        &[&s.initial_hazard_rates, &s.spread_volatilities],
    ) || !within(s.base_recovery_rate, 0., 1.)
        || !s.risk_free_rate.all_lanes_finite()
    {
        let nan = T::from_f64(f64::NAN);
        return SchonbucherDefaultableRangeAccrualCapReport {
            forward_credit_spreads: Vec::new(),
            survival_discount_factors: Vec::new(),
            credit_spread_cap_npv: nan,
            credit_spread_floor_npv: nan,
            survival_range_accrual_probabilities: Vec::new(),
            defaultable_range_accrual_note_npv: nan,
            stochastic_recovery_markdown_pv: nan,
        };
    }
    let n = s.payment_times.len();
    let mut spreads = Vec::with_capacity(n);
    let mut dfs = Vec::with_capacity(n);
    let mut probs = Vec::with_capacity(n);
    let mut cap = T::zero();
    let mut floor = T::zero();
    let mut note = T::zero();
    let mut markdown = T::zero();
    let mut prev = T::zero();
    let mut hazard = T::zero();
    let lgd = T::one() - s.base_recovery_rate;
    let notional = finite(s.notional);
    let coupon = finite(s.range_accrual_coupon_rate);
    let strike = nonnegative(s.spread_cap_strike);
    let corr = bounded(s.recovery_spread_correlation, -1., 1.);
    for ((&t, &hz), &vol) in s
        .payment_times
        .iter()
        .zip(&s.initial_hazard_rates)
        .zip(&s.spread_volatilities)
    {
        let dt = t - prev;
        prev = t;
        let sp = hz * lgd;
        let step = hz * dt;
        let log_df = -s.risk_free_rate * t - hazard;
        let survival_discount = (log_df - step).exp();
        hazard += step;
        let ann = notional * survival_discount * dt;
        let option = |call| black_spread_payoff(sp, strike, ann, vol, t, call);
        cap += option(true);
        floor += option(false);
        let std_dev = if t.val() == 0. {
            T::zero()
        } else {
            vol * t.sqrt()
        };
        let pr =
            spread_range_probability(sp, s.accrual_spread_lower, s.accrual_spread_upper, std_dev);
        spreads.push(sp);
        dfs.push(survival_discount);
        probs.push(pr);
        note += ann * coupon * pr;
        let loss = discounted_fraction(log_df, notional, -(-step).exp_m1());
        markdown += loss * lgd * (T::one() + corr * vol).abs() * 0.01;
    }
    SchonbucherDefaultableRangeAccrualCapReport {
        forward_credit_spreads: spreads,
        survival_discount_factors: dfs,
        credit_spread_cap_npv: cap,
        credit_spread_floor_npv: floor,
        survival_range_accrual_probabilities: probs,
        defaultable_range_accrual_note_npv: note,
        stochastic_recovery_markdown_pv: markdown,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MoriniBrigoIndexOptionSpec<T: Real = f64> {
    pub notional: T,
    pub strike_spread: T,
    pub option_expiry: f64,
    /// Nondecreasing absolute times. Payments on or before expiry are excluded.
    pub payment_times: Vec<f64>,
    pub recovery_rate: T,
    pub spread_vol: T,
    pub num_constituents: usize,
    pub systemic_copula_corr: T,
    pub is_payer: bool,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MoriniBrigoIndexOptionValuation<T: Real = f64> {
    pub npv: T,
    pub standard_market_npv: T,
    pub armageddon_probability: T,
    pub armageddon_pv_term_o2: T,
    pub loss_adjusted_forward_spread: T,
    pub no_armageddon_forward_spread: T,
    pub risky_annuity: T,
}

fn integer_power<T: Real>(mut x: T, mut n: usize) -> T {
    let mut out = T::one();
    while n != 0 {
        if n & 1 == 1 {
            out *= x;
        }
        n >>= 1;
        if n != 0 {
            x *= x;
        }
    }
    out
}

fn integrate_normal(n: usize, mut add: impl FnMut(f64, f64)) {
    let rule = ql_math::quadrature::gauss_legendre(24);
    // The width of the maximum of n normals shrinks as 1 / sqrt(2 log n).
    let panels = ((2.0 * (n as f64).ln()).sqrt() / 4.0).ceil() as i32;
    let central = (-12 * panels..=12 * panels).map(|i| f64::from(i) / f64::from(panels));
    let mut left = -39.0;
    for right in [-34., -29., -24., -19., -14.]
        .into_iter()
        .chain(central)
        .chain([14., 19., 24., 29., 34., 39.])
    {
        let half = 0.5 * (right - left);
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let z = node.mul_add(half, left + half);
            add(z, weight * half);
        }
        left = right;
    }
}

// n(1−p) − (1−p^n), the expected excess over the first survivor.
// The linear terms of the two exponentials cancel analytically.
fn survivor_overlap<T: Real>(log_p: T, n: usize) -> T {
    use ql_math::ou_moments::decay_moment2;
    let r = -log_p;
    let nr = r * n as f64;
    if nr.val() < 0.5 {
        nr * (nr * decay_moment2(nr) - r * decay_moment2(r))
    } else {
        (-nr).exp_m1() - log_p.exp_m1() * n as f64
    }
}

// For X normal and F(x) = Phi(x)^n, Price's theorem gives
// d_mean^i d_variance^j E[F(X)] = 2^(-j) E[F^(i+2j)(X)].
// This also gives the right derivatives at independence without sqrt(0) risk.
fn normal_max_expectation<T: Real>(n: usize, p: T, survival: Option<T>, mean: T, variance: T) -> T {
    let order = T::derivative_order();
    let mut moments = vec![0.; 2 * order + 1];
    let mut terms = vec![(0., 0.); moments.len()];
    let sigma = variance.val().sqrt();
    let mut add = |z: f64, weight: f64| {
        let x = mean.val() - sigma * z;
        let log_p = ql_math::normal_log_cdf(x);
        let phi = x.norm_pdf();
        // u_k = (n falling k) Phi^(n-k) phi^k. Differentiate
        // u'_k = u_(k+1) - k x u_k, retaining just two successive orders.
        let mut scale = 1.;
        for (k, pair) in terms.iter_mut().enumerate() {
            let remaining = n.saturating_sub(k) as f64;
            let log_power = remaining * log_p;
            // In the upper tail evaluate the overlap and its derivatives.
            // The omitted first moment nQ is independent of correlation.
            let power = match (survival, k) {
                (Some(_), 0) => survivor_overlap(log_p, n),
                (Some(_), 1) => log_power.exp_m1(),
                _ => log_power.exp(),
            };
            *pair = (scale * power, 0.);
            scale *= remaining * phi;
        }
        for (m, moment) in moments.iter_mut().enumerate() {
            *moment += weight * terms[0].0;
            for k in 0..terms.len() - m - 1 {
                let (current, previous) = terms[k];
                let next = terms[k + 1].0 - k as f64 * (x * current + m as f64 * previous);
                terms[k] = (next, current);
            }
        }
    };
    if sigma == 0. {
        add(0., 1.);
        moments[0] = match survival {
            Some(q) => survivor_overlap((-q.val()).ln_1p(), n),
            None => integer_power(p.val(), n),
        };
    } else {
        integrate_normal(n, |z, w| add(z, w * z.norm_pdf()));
    }

    let dm = mean - mean.val();
    let dv = (variance - variance.val()) * 0.5;
    let mut sum = T::zero();
    let mut mean_weight = T::one();
    for i in 0..=order {
        if i != 0 {
            mean_weight *= dm / i as f64;
        }
        let mut weight = mean_weight;
        sum += weight * moments[i];
        for j in 1..=order - i {
            weight *= dv / j as f64;
            sum += weight * moments[i + 2 * j];
        }
    }
    sum
}

// Return Pr(all default) and the remaining front-end loss probability
// per unit of single-name survival. Both cash legs use that same unit.
fn index_default_probabilities<T: Real>(p: T, log_q: T, rho: T, n: usize) -> (T, T) {
    use ql_math::normal_mills_ratio_ad;
    if n == 1 || rho.val() == 1.0 {
        return (p, T::zero());
    }
    let q = log_q.exp();
    let count = n as f64;
    let tail = q.val() * count < 0.5;
    let rare = q.val() < f64::MIN_POSITIVE;
    if rare && (rho.val() <= 0.5 || log_q.val() == f64::NEG_INFINITY) {
        // With barrier a > 37, each pair's survival is bounded by
        // Φ(−a√(4/3)). Even all pairs among usize::MAX names cannot affect nQ.
        let any = discounted_fraction(log_q, T::from_f64(count), T::one());
        return (T::one() - any, T::from_f64(count - 1.));
    }
    if rho.val() == 0. && (!rho.has_nonzero_derivative_lanes() || p.val() == 0.) {
        if tail {
            let log_p = (-q).ln_1p();
            let partial = T::from_f64(count - 1.) - survivor_overlap(log_p, n) / q;
            return ((log_p * count).exp(), partial);
        }
        let all = integer_power(p, n);
        return (all, (p - all) / q);
    }
    if p.val() == 0. {
        return (T::zero(), p);
    }
    let barrier = if rare {
        // Solve log Φ(−a) = log Q without rounding Q to a probability grid.
        let mut a = (-log_q).sqrt() * std::f64::consts::SQRT_2;
        for _ in 0..4 {
            let m = normal_mills_ratio_ad(a);
            a -= (a * 0.5 * a + log_q + 0.5 * std::f64::consts::TAU.ln() - m.ln()) * m;
        }
        a
    } else if p.val() > 0.5 {
        -ql_math::inv_norm_cdf(q)
    } else {
        ql_math::inv_norm_cdf(p)
    };
    let individual = (T::one() - rho).sqrt();
    // All defaults require sqrt(rho) Z + sqrt(1-rho) max_i X_i <= barrier.
    // Integrate over the smaller factor so the conditional CDF stays smooth.
    let mut sum = T::zero();
    if rho.val() > 0.5 {
        let common = rho.sqrt();
        let u = barrier * individual;
        // When simultaneous survivors are rare, separate their overlap
        // from nQ before differentiation to keep small correlation risk.
        let overlap = tail && (-u.val() / (1. + rho.val()).sqrt()).norm_cdf() * count < 0.5;
        let mills = if tail {
            normal_mills_ratio_ad(barrier)
        } else {
            T::one()
        };
        integrate_normal(n, |z, weight| {
            let log_p = ql_math::normal_log_cdf(z);
            let log_rest = (count - 1.) * log_p;
            let x = (barrier - individual * z) / common;
            if overlap {
                // φ(z) Φ(−x) / Q = φ((z−u)/√ρ) M(x) / M(a).
                let density = ((u - z) / common).norm_pdf() * normal_mills_ratio_ad(x) / mills;
                sum += density * (weight * count * -log_rest.exp_m1());
            } else if tail {
                // Integrate Φ(z) (1 − Φ(z)^(n−1)) against φ(x) / Q.
                let exponent = (u * z - (u * u + (T::one() - rho) * (z * z)) * 0.5) / rho;
                sum += exponent.exp() * (weight * log_p.exp() * -log_rest.exp_m1());
            } else {
                sum += x.norm_cdf() * (weight * z.norm_pdf() * count * log_rest.exp());
            }
        });
        if tail {
            let partial = if overlap {
                T::from_f64(count - 1.) - sum
            } else {
                sum * individual / (common * mills)
            };
            let any = discounted_fraction(log_q, T::one() + partial, T::one());
            return (T::one() - any, partial);
        }
    } else {
        let mean = barrier / individual;
        let variance = rho / (T::one() - rho);
        sum = normal_max_expectation(n, p, tail.then_some(q), mean, variance);
        if tail {
            return (
                T::one() - (q * count - sum),
                T::from_f64(count - 1.) - sum / q,
            );
        }
    }
    let all = sum.min_val(p).max_val(T::zero());
    (all, (p - all) / q)
}

/// Morini & Brigo (2008 / 2011) Arbitrage-Free "No-Armageddon" Credit Index Option engine
/// (Eqs. 3-4, 8, 21, 22, 25).
pub fn price_morini_brigo_credit_index_option<T: Real>(
    spec: &MoriniBrigoIndexOptionSpec<T>,
    discount_curve: &impl YieldTermStructure<T>,
    survival_curve: &SurvivalProbabilityCurve<T>,
) -> MoriniBrigoIndexOptionValuation<T> {
    let ta = spec.option_expiry;
    if !ta.is_finite()
        || ta < 0.
        || !ordered_times(&spec.payment_times)
        || spec.num_constituents == 0
        || !within(spec.systemic_copula_corr, 0., 1.)
        || !within(spec.recovery_rate, 0., 1.)
        || !compatible_curve(discount_curve, survival_curve)
    {
        let nan = T::from_f64(f64::NAN);
        return MoriniBrigoIndexOptionValuation {
            npv: nan,
            standard_market_npv: nan,
            armageddon_probability: nan,
            armageddon_pv_term_o2: nan,
            loss_adjusted_forward_spread: nan,
            no_armageddon_forward_spread: nan,
            risky_annuity: nan,
        };
    }
    let lgd = T::one() - spec.recovery_rate;
    // Accumulate both forward legs conditional on survival to exercise.
    let mut annuity = T::zero();
    let mut protection = T::zero();
    let mut prev_t = ta;
    let mut prev_q = T::one();
    for (tj, df) in forward_payments(&spec.payment_times, ta, f64::INFINITY, discount_curve) {
        let step = -survival_curve.integrated_hazard(prev_t, tj);
        protection += df * lgd * prev_q * -step.exp_m1();
        prev_q *= step.exp();
        annuity += df * prev_q * (tj - prev_t);
        prev_t = tj;
    }
    let df_ta = discount_curve.discount_factor(ta);
    let log_survival = -survival_curve.integrated_hazard(0.0, ta);
    let def_prob_ta = -log_survival.exp_m1();
    let fep_pv = lgd * df_ta * def_prob_ta;
    let (p_arm, partial) = index_default_probabilities(
        def_prob_ta,
        log_survival,
        spec.systemic_copula_corr,
        spec.num_constituents,
    );
    let o2_arm = lgd * df_ta * p_arm;
    let protected_fep = lgd * df_ta * partial;
    let protected_cash = protection + protected_fep;
    let s_hat = unit_spread(protected_cash, annuity);
    let strike = finite(spec.strike_spread);
    let notional = finite(spec.notional);
    let vol = nonnegative(spec.spread_vol);
    let option = |prot: T, fep: T, annuity, face| {
        black_spread_with_gap(
            prot + fep,
            strike * annuity,
            index_exercise_cash(prot, fep, annuity, strike, T::zero()),
            face,
            vol,
            T::from_f64(ta),
            spec.is_payer,
        )
    };
    let surviving = |x| discounted_fraction(log_survival, x, T::one());
    let npv = option(protection, protected_fep, annuity, surviving(notional))
        + if spec.is_payer {
            notional * o2_arm
        } else {
            T::zero()
        };
    let risky_annuity = surviving(annuity);
    let standard_prot = surviving(protection);
    MoriniBrigoIndexOptionValuation {
        npv,
        standard_market_npv: option(standard_prot, fep_pv, risky_annuity, notional),
        armageddon_probability: p_arm,
        armageddon_pv_term_o2: o2_arm,
        loss_adjusted_forward_spread: unit_spread(standard_prot + fep_pv, risky_annuity),
        no_armageddon_forward_spread: s_hat,
        risky_annuity,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BrigoMoriniCmcdsCreditOptionSpec<T: Real = f64> {
    /// Nondecreasing end times of the illustrative reset intervals. Each interval
    /// requires one nonnegative forward spread.
    pub reset_times: Vec<T>,
    pub forward_cds_spreads: Vec<T>,
    pub spread_volatility: T,
    pub annuity_convexity_gamma: T,
    pub flat_par_cds_spread: T,
    pub option_expiry: T,
    pub option_strike_spread: T,
    /// Present value per unit of running spread on the forward CDS.
    pub risky_pv01_annuity: T,
    pub hazard_rate: T,
    pub recovery_rate: T,
    pub risk_free_rate: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrigoMoriniCmcdsCreditOptionReport<T: Real = f64> {
    /// Convexity change in the annuity-weighted spread, in basis points.
    pub cmcds_convexity_uplift_bps: T,
    pub cmcds_equilibrium_participation_rate: T,
    pub front_end_protection_pv: T,
    pub fep_adjusted_forward_spread: T,
    pub fep_adjusted_strike_spread: T,
    pub morini_brigo_payer_swaption_pv: T,
    pub naive_unadjusted_swaption_pv: T,
}
/// Illustrative convexity adjustment and a common shift of forward and strike.
/// Missing reset spreads invalidate only the CMCDS results. The supplied
/// option annuity must be positive. The shift leaves intrinsic value unchanged.
/// For exercise with index losses and a separate all-default event use
/// [`price_morini_brigo_credit_index_option`].
pub fn evaluate_brigo_morini_cmcds_and_credit_index_option<T: Real>(
    s: &BrigoMoriniCmcdsCreditOptionSpec<T>,
) -> BrigoMoriniCmcdsCreditOptionReport<T> {
    let hazard = nonnegative(s.hazard_rate);
    let vol = nonnegative(s.spread_volatility);
    let flat = nonnegative(s.flat_par_cds_spread);
    let r = finite(s.risk_free_rate);
    let (uplift, part) = if aligned_profile(&s.reset_times, &[&s.forward_cds_spreads]) {
        let mut den = T::zero();
        let mut annuity = T::zero();
        let mut up = T::zero();
        let mut prev = T::zero();
        let conv_rate = finite(s.annuity_convexity_gamma) * vol * vol;
        for (&t, &forward) in s.reset_times.iter().zip(&s.forward_cds_spreads) {
            let w = (t - prev) * (-r * t).exp() * (-hazard * t).exp();
            prev = t;
            let unit = w * forward;
            let adjustment = conv_rate * t;
            den += unit * adjustment.exp();
            annuity += w;
            up += unit * adjustment.exp_m1();
        }
        (up / positive(annuity) * 1e4, annuity * flat / positive(den))
    } else {
        (T::from_f64(f64::NAN), T::from_f64(f64::NAN))
    };
    let expiry = nonnegative(s.option_expiry);
    let df = (-r * expiry).exp();
    let pd = -(-hazard * expiry).exp_m1();
    let fep = (T::one() - fraction(s.recovery_rate)) * pd * df;
    let pv01 = positive(s.risky_pv01_annuity);
    let adjustment = fep / pv01;
    let strike = nonnegative(s.option_strike_spread);
    let adjf = flat + adjustment;
    let adjk = strike + adjustment;
    let gap = flat - strike;
    let payer = |f, k| ql_vol::black76_price_with_difference(f, k, gap, vol, expiry, pv01, true);
    BrigoMoriniCmcdsCreditOptionReport {
        cmcds_convexity_uplift_bps: uplift,
        cmcds_equilibrium_participation_rate: part,
        front_end_protection_pv: fep,
        fep_adjusted_forward_spread: adjf,
        fep_adjusted_strike_spread: adjk,
        morini_brigo_payer_swaption_pv: payer(adjf, adjk),
        naive_unadjusted_swaption_pv: payer(flat, strike),
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct CrepeyBurgardKjaerBilateralFvaSpec<T: Real = f64> {
    /// Nondecreasing interval end times. EPE and ENE are undiscounted nonnegative magnitudes
    /// held constant over each interval, starting at time zero.
    pub time_grid: Vec<T>,
    pub epe_profile: Vec<T>,
    pub ene_profile: Vec<T>,
    pub cpty_hazard_rate: T,
    pub bank_hazard_rate: T,
    pub cpty_recovery_rate: T,
    pub bank_recovery_rate: T,
    pub risk_free_rate: T,
    pub liquidity_funding_spread: T,
    pub burgard_kjaer_alpha: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrepeyBurgardKjaerBilateralFvaReport<T: Real = f64> {
    pub bilateral_cva: T,
    pub bilateral_dva: T,
    pub burgard_kjaer_effective_funding_spread: T,
    pub funding_cost_adjustment_fca: T,
    pub funding_benefit_adjustment_fba: T,
    pub dva_fca_double_counting_overlap: T,
    pub total_burgard_kjaer_xva_charge: T,
}
/// Independent constant default intensities. Both exposure and funding
/// contributions stop at the first default.
pub fn evaluate_crepey_burgard_kjaer_bilateral_xva_and_fva<T: Real>(
    s: &CrepeyBurgardKjaerBilateralFvaSpec<T>,
) -> CrepeyBurgardKjaerBilateralFvaReport<T> {
    let mut c = T::zero();
    let mut d = T::zero();
    let mut f = T::zero();
    let mut b = T::zero();
    let bank = nonnegative(s.bank_hazard_rate);
    let lgd_bank_h = (T::one() - fraction(s.bank_recovery_rate)) * bank;
    let alpha = fraction(s.burgard_kjaer_alpha);
    let funding = finite(s.liquidity_funding_spread);
    let eff = funding + alpha * lgd_bank_h;
    if !aligned_profile(&s.time_grid, &[&s.epe_profile, &s.ene_profile])
        || !s.risk_free_rate.all_lanes_finite()
        || !within(s.cpty_hazard_rate, 0., f64::MAX)
        || bank.val().is_nan()
    {
        let nan = T::from_f64(f64::NAN);
        return CrepeyBurgardKjaerBilateralFvaReport {
            bilateral_cva: nan,
            bilateral_dva: nan,
            burgard_kjaer_effective_funding_spread: eff,
            funding_cost_adjustment_fca: nan,
            funding_benefit_adjustment_fba: nan,
            dva_fca_double_counting_overlap: nan,
            total_burgard_kjaer_xva_charge: nan,
        };
    }
    let lgd_cpty_h = (T::one() - fraction(s.cpty_recovery_rate)) * s.cpty_hazard_rate;
    let tot_rate = s.risk_free_rate + bank + s.cpty_hazard_rate;
    let mut prev = T::zero();
    for ((&t, &epe), &ene) in s.time_grid.iter().zip(&s.epe_profile).zip(&s.ene_profile) {
        let w = (-tot_rate * prev).exp() * discounted_annuity(tot_rate, t - prev);
        prev = t;
        c += w * lgd_cpty_h * epe;
        d += w * lgd_bank_h * ene;
        f += w * eff * epe;
        b += w * funding * ene;
    }
    CrepeyBurgardKjaerBilateralFvaReport {
        bilateral_cva: c,
        bilateral_dva: d,
        burgard_kjaer_effective_funding_spread: eff,
        funding_cost_adjustment_fca: f,
        funding_benefit_adjustment_fba: b,
        dva_fca_double_counting_overlap: alpha * d,
        total_burgard_kjaer_xva_charge: c - d + f - b,
    }
}
// Schönbucher (2003) & Lando (2004) Credit-Default Swaption (`Payer`/`Receiver`)
// Risky-Annuity Numéraire & Front-End Protection (`FEP`) Black-76 Engine.

use ql_math::norm_cdf;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchonbucherCdsSwaptionFepSpec<T: Real = f64> {
    pub hazard_rate_lambda: T,
    pub recovery_rate: T,
    pub risk_free_rate: T,
    pub option_expiry_te: T,
    pub swap_tenor_tm: T,
    pub strike_spread_k: T,
    pub spread_lognormal_vol_sigma: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchonbucherCdsSwaptionFepReport<T: Real = f64> {
    pub forward_risky_annuity_rpv01: T,
    pub knockout_forward_cds_spread: T,
    pub front_end_protection_pv: T,
    pub fep_adjusted_forward_spread: T,
    pub knockout_payer_swaption_bps: T,
    pub non_knockout_payer_swaption_bps: T,
    pub receiver_swaption_bps: T,
    pub risky_put_call_parity_error: T,
}

pub fn evaluate_schonbucher_cds_swaption_and_fep<T: Real>(
    spec: &SchonbucherCdsSwaptionFepSpec<T>,
) -> SchonbucherCdsSwaptionFepReport<T> {
    let lam = nonnegative(spec.hazard_rate_lambda);
    let r = finite(spec.risk_free_rate);
    let lgd = T::one() - fraction(spec.recovery_rate);
    let te = nonnegative(spec.option_expiry_te);
    let tm = positive(spec.swap_tenor_tm);
    let k = nonnegative(spec.strike_spread_k);
    let sig = nonnegative(spec.spread_lognormal_vol_sigma);
    let u = r + lam;
    let fwd_rpv01 = (-u * te).exp() * discounted_annuity(u, tm);
    let s_fwd = lgd * lam;
    let fep_pv = s_fwd * discounted_annuity(u, te);
    let s_fep = if fwd_rpv01.val() == 0. {
        s_fwd
    } else {
        s_fwd + fep_pv / fwd_rpv01
    };

    let payer_ko = black_spread_payoff(s_fwd, k, fwd_rpv01, sig, te, true);
    // At zero strike a positive spread can only increase the payer.
    let receiver_ko = if k.same_value_and_risk(&T::zero()) && payer_ko.all_lanes_finite() {
        T::zero()
    } else {
        black_spread_payoff(s_fwd, k, fwd_rpv01, sig, te, false)
    };
    // Here exercise includes accrued front-end losses. If all the future
    // annuity has vanished, those losses still have a cash value.
    let payer_fep = black_spread_with_gap(
        s_fwd.mul_add(fwd_rpv01, fep_pv),
        k * fwd_rpv01,
        (s_fwd - k).mul_add(fwd_rpv01, fep_pv),
        T::one(),
        sig,
        te,
        true,
    );

    // Risky-annuity Put-Call Parity: Payer_KO - Receiver_KO == A(0; T_e, T_M) * (S_fwd - K)
    let pcp_err = ((payer_ko - receiver_ko) - fwd_rpv01 * (s_fwd - k)).abs();

    SchonbucherCdsSwaptionFepReport {
        forward_risky_annuity_rpv01: fwd_rpv01,
        knockout_forward_cds_spread: s_fwd,
        front_end_protection_pv: fep_pv,
        fep_adjusted_forward_spread: s_fep,
        knockout_payer_swaption_bps: payer_ko * T::from_f64(1e4),
        non_knockout_payer_swaption_bps: payer_fep * T::from_f64(1e4),
        receiver_swaption_bps: receiver_ko * T::from_f64(1e4),
        risky_put_call_parity_error: pcp_err,
    }
}
// O'Kane (2008) & Brigo–Mercurio (2006) ISDA Standard CDS Upfront,
// Dirty RPV01 & CS01/IR01/JTD Triangle Hedge Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OKaneIsdaStandardCdsUpfrontSpec<T: Real = f64> {
    pub notional_amount: T,
    pub market_par_spread_s: T,
    pub standard_running_coupon_c: T,
    pub recovery_rate_r: T,
    pub ois_zero_rate_r: T,
    pub maturity_years_t: T,
    /// Elapsed fraction of the current quarter, between zero and one.
    pub accrued_fraction_alpha: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OKaneIsdaStandardCdsUpfrontReport<T: Real = f64> {
    pub credit_triangle_hazard_lambda: T,
    pub clean_risky_pv01: T,
    pub dirty_risky_pv01: T,
    pub clean_upfront_fraction: T,
    pub cash_settlement_upfront_amount: T,
    pub credit_cs01_per_bp: T,
    pub interest_rate_ir01_per_bp: T,
    pub jump_to_default_jtd_exposure: T,
}

/// Continuous-premium credit triangle with a quarterly settlement rebate.
/// The positive annuities are per unit running spread and notional.
pub fn evaluate_okane_isda_standard_cds_upfront_triangle<T: Real>(
    spec: &OKaneIsdaStandardCdsUpfrontSpec<T>,
) -> OKaneIsdaStandardCdsUpfrontReport<T> {
    let lgd = positive(T::one() - fraction(spec.recovery_rate_r));
    let s = nonnegative(spec.market_par_spread_s);
    let c = nonnegative(spec.standard_running_coupon_c);
    let r = finite(spec.ois_zero_rate_r);
    let t = nonnegative(spec.maturity_years_t);
    let alpha = fraction(spec.accrued_fraction_alpha);

    // Credit triangle hazard rate lambda = S / (1 - R):
    let lam = s / lgd;
    let rpv01_clean = discounted_annuity(r + lam, t);
    let accrued = alpha * 0.25;
    let rpv01_dirty = rpv01_clean + accrued;

    let clean_upfront_frac = (s - c) * rpv01_clean;
    let accrued_coupon = c * accrued;
    let notional = finite(spec.notional_amount);
    let cash_upfront = notional * (clean_upfront_frac - accrued_coupon);

    // A(u)−A(u+δ) is the transform of (1−exp(−δt))/δ times δ.
    // Avoid subtracting equal rounded annuities for a one-basis-point bump.
    let x = (r + lam) * t;
    let q = (-x).exp();
    let bp = T::from_f64(1e-4);
    let shift = bp / lgd;
    let annuity_drop = |du: T| {
        let y = du * t;
        if (x.val() + y.val()).abs() > 0.125 {
            (du * rpv01_clean + q * (-y).exp_m1()) / (r + lam + du)
        } else {
            t * y * ql_math::ou_moments::exponential_b(x, y, 1.)
        }
    };
    let ir01 = -notional * (s - c) * annuity_drop(bp);
    // Write upfront as LGD(1−q) − (LGD r + c) A. The residual stays
    // representable long after the upfront has rounded to the full LGD.
    let carry = lgd * r + c;
    let cs01 = notional * (carry * annuity_drop(shift) + q * bp * discounted_annuity(shift, t));
    let jtd = notional
        * if x.val() > 0. && clean_upfront_frac.val() > 0.5 * lgd.val() {
            lgd * q + carry * rpv01_clean
        } else {
            lgd - clean_upfront_frac
        };

    OKaneIsdaStandardCdsUpfrontReport {
        credit_triangle_hazard_lambda: lam,
        clean_risky_pv01: rpv01_clean,
        dirty_risky_pv01: rpv01_dirty,
        clean_upfront_fraction: clean_upfront_frac,
        cash_settlement_upfront_amount: cash_upfront,
        credit_cs01_per_bp: cs01,
        interest_rate_ir01_per_bp: ir01,
        jump_to_default_jtd_exposure: jtd,
    }
}
// O'Kane (2008) & Brigo–Morini (2008) Credit Index Intrinsic vs. Market Skew (`CDX`/`iTraxx`),
// Constituent Dispersion Convexity & Index Arbitrage Basis Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OKaneCdsIndexIntrinsicSkewSpec<T: Real = f64> {
    pub constituent_spreads_s: [T; 3],
    pub market_quoted_index_spread: T,
    pub standard_index_coupon_c: T,
    pub recovery_rate_r: T,
    pub ois_discount_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OKaneCdsIndexIntrinsicSkewReport<T: Real = f64> {
    pub equal_weight_average_spread: T,
    pub rpv01_weighted_intrinsic_spread: T,
    pub constituent_dispersion_wedge_bps: T,
    pub market_minus_intrinsic_skew_bps: T,
    pub intrinsic_portfolio_upfront_pct: T,
    pub flat_curve_index_upfront_pct: T,
    pub index_vs_constituents_basis_pv_bps: T,
}

pub fn evaluate_okane_cds_index_intrinsic_skew_basis<T: Real>(
    spec: &OKaneCdsIndexIntrinsicSkewSpec<T>,
) -> OKaneCdsIndexIntrinsicSkewReport<T> {
    let lgd = positive(T::one() - fraction(spec.recovery_rate_r));
    let r = finite(spec.ois_discount_rate_r);
    let t = nonnegative(spec.maturity_years_t);
    let c = nonnegative(spec.standard_index_coupon_c);
    let third = T::from_f64(1.0 / 3.0);

    let mut avg_s = T::zero();
    let mut num_s = T::zero();
    let mut den_rpv = T::zero();
    let mut intr_upfront = T::zero();

    for spread in spec.constituent_spreads_s {
        let si = nonnegative(spread);
        let lami = si / lgd;
        // Cancel the common maturity in the spread ratio before evaluating
        // the zero-tenor limit. Monetary upfront still uses the full annuity.
        let weight = ql_math::ou_moments::decay_ratio((r + lami) * t);
        avg_s += third * si;
        num_s += third * si * weight;
        den_rpv += third * weight;
        intr_upfront += third * (si - c) * (t * weight);
    }

    let s_intr = num_s / den_rpv;
    let disp_wedge_bps = (avg_s - s_intr) * T::from_f64(1e4);
    let market = nonnegative(spec.market_quoted_index_spread);
    let mkt_skew_bps = (market - s_intr) * T::from_f64(1e4);

    let lam_mkt = market / lgd;
    let rpv_mkt = discounted_annuity(r + lam_mkt, t);
    let mkt_upfront = (market - c) * rpv_mkt;
    let basis_pv_bps = (mkt_upfront - intr_upfront) * T::from_f64(1e4);

    OKaneCdsIndexIntrinsicSkewReport {
        equal_weight_average_spread: avg_s,
        rpv01_weighted_intrinsic_spread: s_intr,
        constituent_dispersion_wedge_bps: disp_wedge_bps,
        market_minus_intrinsic_skew_bps: mkt_skew_bps,
        intrinsic_portfolio_upfront_pct: intr_upfront * T::from_f64(100.0),
        flat_curve_index_upfront_pct: mkt_upfront * T::from_f64(100.0),
        index_vs_constituents_basis_pv_bps: basis_pv_bps,
    }
}
// Merton (1974, J. Finance) & Crosbie-Bohn (Moody's KMV, 2003, Modeling Default Risk)
// Structural Distance-to-Default (DD), Expected Default Frequency (EDF) & Credit-Equity Hedge Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MertonKmvDistanceToDefaultHedgeSpec<T: Real = f64> {
    pub asset_value_v_a: T,
    pub short_term_debt_std: T,
    pub long_term_debt_ltd: T,
    pub physical_asset_drift_mu_a: T,
    pub risk_free_rate_r: T,
    pub asset_volatility_sigma_a: T,
    pub horizon_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MertonKmvDistanceToDefaultHedgeReport<T: Real = f64> {
    pub kmv_default_point_dp: T,
    pub physical_distance_to_default_dd: T,
    pub physical_expected_default_freq_edf: T,
    pub merton_equity_value: T,
    pub merton_risky_debt_value: T,
    pub structural_credit_spread_bps: T,
    pub implied_equity_volatility_sigma_e: T,
    pub debt_to_equity_hedge_ratio_delta: T,
}

// Zero-coupon debt is a riskless bond minus the corresponding equity put.
// A small loss is measured from the put, a large one from the two positive
// cash contributions to min(asset, face) at maturity.
struct StructuralDebt<T> {
    discounted_face: T,
    put: T,
    debt: T,
    spread_bps: T,
    d1: T,
}

fn structural_debt<T: Real>(asset: T, face: T, r: T, sigma: T, t: T) -> StructuralDebt<T> {
    use ql_math::scaled_math::{log_ratio, mul_ratio};
    let discounted_face = discounted_fraction(-finite(r) * t, face, T::one());
    let width = sigma * t.sqrt();
    let d1 = if width.val().is_nan() || asset.val().is_nan() || discounted_face.val().is_nan() {
        T::from_f64(f64::NAN)
    } else if width.val() > 0. {
        log_ratio(asset, discounted_face) / width + width * 0.5
    } else if asset.val() == discounted_face.val() {
        T::zero()
    } else {
        T::from_f64(f64::INFINITY.copysign(asset.val() - discounted_face.val()))
    };
    let put = ql_vol::black76_undiscounted(asset, discounted_face, sigma, t, false);
    let (debt, log_price) = if put.val() <= 0.5 * discounted_face.val() {
        let loss = mul_ratio(T::one(), put, discounted_face);
        (discounted_face - put, (-loss).ln_1p())
    } else {
        let d2 = d1 - width;
        if d1.val() > 8. && d2.val() < -8. {
            // The common normal density can vanish before the log price.
            let mills = ql_math::normal_mills_ratio_ad(d1) + ql_math::normal_mills_ratio_ad(-d2);
            let log = mills.ln() - d2 * d2 * 0.5 - std::f64::consts::TAU.ln() * 0.5;
            (discounted_fraction(log, discounted_face, T::one()), log)
        } else {
            let debt = asset * (-d1).norm_cdf() + discounted_face * d2.norm_cdf();
            (debt, log_ratio(debt, discounted_face))
        }
    };
    StructuralDebt {
        discounted_face,
        put,
        debt,
        spread_bps: -log_price * 1e4 / t,
        d1,
    }
}

/// Lognormal physical default probability at the supplied debt point and
/// risk-neutral zero-coupon Merton claims. The EDF is a model probability,
/// without the empirical KMV mapping. The hedge is d(debt)/d(equity).
pub fn evaluate_merton_kmv_distance_to_default_credit_equity_hedge<T: Real>(
    spec: &MertonKmvDistanceToDefaultHedgeSpec<T>,
) -> MertonKmvDistanceToDefaultHedgeReport<T> {
    use ql_math::scaled_math::{log_ratio, mul_ratio};
    let va = positive(spec.asset_value_v_a);
    let dp = nonnegative(spec.short_term_debt_std) + nonnegative(spec.long_term_debt_ltd) * 0.5;
    let sigma = nonnegative(spec.asset_volatility_sigma_a);
    let t = positive(spec.horizon_years_t);
    if dp.val() == 0. {
        return MertonKmvDistanceToDefaultHedgeReport {
            kmv_default_point_dp: dp,
            physical_distance_to_default_dd: T::from_f64(f64::INFINITY),
            physical_expected_default_freq_edf: T::zero(),
            merton_equity_value: va,
            merton_risky_debt_value: T::zero(),
            structural_credit_spread_bps: T::zero(),
            implied_equity_volatility_sigma_e: sigma,
            debt_to_equity_hedge_ratio_delta: T::zero(),
        };
    }

    let asset_drift = finite(spec.physical_asset_drift_mu_a) - sigma * sigma * 0.5;
    let distance = log_ratio(va, dp) + asset_drift * t;
    let dd = if distance.val().is_nan() {
        T::from_f64(f64::NAN)
    } else if sigma.val() > 0. {
        distance / (sigma * t.sqrt())
    } else if distance.val() == 0. {
        T::zero()
    } else {
        T::from_f64(f64::INFINITY.copysign(distance.val()))
    };

    let claim = structural_debt(va, dp, spec.risk_free_rate_r, sigma, t);
    let equity = if va.val() > claim.discounted_face.val() {
        (va - claim.discounted_face) + claim.put
    } else {
        ql_vol::black76_undiscounted(va, claim.discounted_face, sigma, t, true)
    };
    let d1 = claim.d1;
    let delta = d1.norm_cdf();
    let sig_e = if sigma.val() == 0. && !d1.val().is_nan() {
        T::zero()
    } else if d1.val() < -4. {
        // Factor the common density out of delta and the tiny call price.
        let slope = ql_math::normal_mills_tail_slope(-d1, sigma * t.sqrt() - d1);
        ql_math::normal_mills_ratio_ad(-d1) / (t.sqrt() * slope)
    } else {
        mul_ratio(sigma * delta, va, equity)
    };
    MertonKmvDistanceToDefaultHedgeReport {
        kmv_default_point_dp: dp,
        physical_distance_to_default_dd: dd,
        physical_expected_default_freq_edf: (-dd).norm_cdf(),
        merton_equity_value: equity,
        merton_risky_debt_value: claim.debt,
        structural_credit_spread_bps: claim.spread_bps,
        implied_equity_volatility_sigma_e: sig_e,
        debt_to_equity_hedge_ratio_delta: (-d1).norm_cdf() / delta,
    }
}
// Duffie & Singleton (1999, Review of Financial Studies 12(4), "Modeling Term Structures
// of Defaultable Bonds"), Jarrow & Turnbull (1995), Lando (2004, Ch. 4-5),
// & O'Kane (2008, Modelling Single-name and Multi-name Credit Derivatives, Ch. 6)
// RMV vs. RT vs. RFV Credit Triangle & Restructuring Cheapest-to-Deliver Basis Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieSingletonRmvRfvBasisSpec<T: Real = f64> {
    pub risk_free_rate_r: T,
    pub hazard_rate_lambda: T,
    pub recovery_rate_rec: T,
    pub bond_coupon_rate_c: T,
    pub deliverable_recovery_dispersion_sigma_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieSingletonRmvRfvBasisReport<T: Real = f64> {
    pub rmv_credit_spread: T,
    pub rt_zero_coupon_credit_spread: T,
    pub rmv_risky_coupon_bond_price: T,
    pub rfv_risky_coupon_bond_price: T,
    pub rfv_minus_rmv_bond_price_basis_pts: T,
    pub expected_ctd_restructuring_recovery: T,
    pub mod_r_restructuring_cds_basis_bps: T,
}

pub fn evaluate_duffie_singleton_rmv_rfv_credit_triangle_basis<T: Real>(
    spec: &DuffieSingletonRmvRfvBasisSpec<T>,
) -> DuffieSingletonRmvRfvBasisReport<T> {
    use ql_math::ou_moments::{decay_ratio, exponential_b, log_ratio};
    let r = finite(spec.risk_free_rate_r);
    let lam = nonnegative(spec.hazard_rate_lambda);
    let rec = fraction(spec.recovery_rate_rec);
    let c = finite(spec.bond_coupon_rate_c);
    let t = nonnegative(spec.maturity_years_t);
    let lgd = T::one() - rec;
    let s_rmv = lam * lgd;
    let y_rmv = r + s_rmv;
    let y_rfv = r + lam;
    let a_rmv = discounted_annuity(y_rmv, t);
    let a_rfv = discounted_annuity(y_rfv, t);
    let b_rmv = (-y_rmv * t).exp() + c * a_rmv;
    let b_rfv = (-y_rfv * t).exp() + (c + lam * rec) * a_rfv;

    // Both prices are 1 + (coupon − RMV yield) times their own annuity.
    // Use the divided difference of the annuities even at zero hazard.
    let x = lam * t;
    let gap = if (a_rmv.val() - a_rfv.val()).abs() < 0.001 * a_rmv.val() || t.val() == 0. {
        t * (rec * x) * exponential_b(y_rmv * t, rec * x, 1.)
    } else {
        a_rmv - a_rfv
    };
    let rfv_rmv_basis_pts = (y_rmv - c) * gap * 100.;
    let loss = lgd * decay_ratio(x);
    let s_rt = if (x * loss).val() <= 0.5 {
        lam * loss * log_ratio(-x * loss)
    } else if rec.val() == 0. && !rec.has_nonzero_derivative_lanes() {
        lam
    } else {
        -((-x).exp() + rec * -(-x).exp_m1()).ln() / t
    };

    // Mean minimum of two independent Gaussian deliverables, floored at zero.
    let dispersion = nonnegative(spec.deliverable_recovery_dispersion_sigma_r);
    let markdown = if dispersion.val().is_nan() || rec.val().is_nan() {
        T::from_f64(f64::NAN)
    } else {
        (dispersion / std::f64::consts::PI.sqrt()).min_val(rec)
    };
    let rec_ctd = rec - markdown;
    let mod_r_basis_bps = lam * markdown * 1e4;

    DuffieSingletonRmvRfvBasisReport {
        rmv_credit_spread: s_rmv,
        rt_zero_coupon_credit_spread: s_rt,
        rmv_risky_coupon_bond_price: b_rmv,
        rfv_risky_coupon_bond_price: b_rfv,
        rfv_minus_rmv_bond_price_basis_pts: rfv_rmv_basis_pts,
        expected_ctd_restructuring_recovery: rec_ctd,
        mod_r_restructuring_cds_basis_bps: mod_r_basis_bps,
    }
}
// Brigo & Alfonsi (2005, Finance and Stochastics 9(1), "Credit Default Swap Calibration
// and Derivatives Pricing with the SSRD Stochastic Intensity Model"),
// Brigo & Mercurio (2006, Interest Rate Models - Theory and Practice, 2nd ed., Ch. 22),
// & O'Kane (2008, Ch. 10) Shifted CIR++ Stochastic Intensity & Credit-Rates Correlation CDS Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoAlfonsiShiftedCirStochasticIntensitySpec<T: Real = f64> {
    pub initial_intensity_y0: T,
    pub mean_reversion_speed_kappa: T,
    pub long_run_intensity_theta: T,
    pub intensity_volatility_sigma: T,
    pub deterministic_shift_psi: T,
    pub rates_credit_correlation_rho: T,
    pub short_rate_volatility_sigma_r: T,
    pub risk_free_rate_r: T,
    pub recovery_rate_rec: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoAlfonsiShiftedCirStochasticIntensityReport<T: Real = f64> {
    pub terminal_cir_survival_probability: T,
    pub uncorrelated_cds_fair_spread_bps: T,
    pub correlated_ssrd_cds_fair_spread_bps: T,
    pub credit_rates_correlation_convexity_bps: T,
    pub risky_pv01_annuity: T,
    pub default_protection_leg_pv: T,
}

// Standalone log survival and its negative time derivative. Integrate the
// Riccati loading directly, including zero volatility and fast reversion.
fn cir_credit<T: Real>(p: crate::CirIntensity<T>, t: T) -> (T, T) {
    let Ok(a) = ql_math::cir_riccati(p.kappa, p.sigma, t) else {
        return (T::from_f64(f64::NAN), T::from_f64(f64::NAN));
    };
    (
        -p.x0 * a.b - p.theta * (p.kappa * a.integral),
        p.x0 * a.b_prime + p.theta * (p.kappa * a.b),
    )
}

// Normalized integrals of Bκ(u) and (1−u)Bκ(u), 0 ≤ u ≤ 1.
fn credit_loadings<T: Real>(x: T) -> (T, T) {
    use ql_math::ou_moments::{INV_FACTORIAL, decay_moment2, lift_maclaurin};
    let c = decay_moment2(x);
    let i = if x.val() <= 0.5 {
        lift_maclaurin(-x, &INV_FACTORIAL[3..])
    } else {
        (T::from_f64(0.5) - c) / x
    };
    (c, i)
}

/// Four-interval illustration with an additive intensity shift, midpoint
/// discounting, endpoint-average premium survival and a frozen correlation
/// multiplier. The short-rate volatility is absolute. A negative shift is
/// admissible only for a deterministic factor that remains nonnegative
/// after shifting. Otherwise the report is NaN. For independent rates and
/// actual cash dates use [`crate::price_dated_affine_cds`].
pub fn evaluate_brigo_alfonsi_shifted_cir_stochastic_intensity_cds<T: Real>(
    spec: &BrigoAlfonsiShiftedCirStochasticIntensitySpec<T>,
) -> BrigoAlfonsiShiftedCirStochasticIntensityReport<T> {
    let p = crate::CirIntensity {
        x0: nonnegative(spec.initial_intensity_y0),
        kappa: nonnegative(spec.mean_reversion_speed_kappa),
        theta: nonnegative(spec.long_run_intensity_theta),
        sigma: nonnegative(spec.intensity_volatility_sigma),
    };
    let psi = finite(spec.deterministic_shift_psi);
    let rho = bounded(spec.rates_credit_correlation_rho, -1., 1.);
    let sig_r = nonnegative(spec.short_rate_volatility_sigma_r);
    let r = finite(spec.risk_free_rate_r);
    let lgd = T::one() - fraction(spec.recovery_rate_rec);
    let dt = positive(spec.maturity_years_t) * 0.25;
    let mut prev_log = T::zero();
    let mut prev_q = T::one();
    let mut prot_uncorr = T::zero();
    let mut rpv01_uncorr = T::zero();
    let mut prot_corr = T::zero();
    let mut rpv01_corr = T::zero();
    let cov = if p.x0.val() == 0. {
        T::zero()
    } else {
        rho * sig_r * p.sigma * p.x0.sqrt()
    };
    let initial = p.x0 + psi;

    for step in 1..=4 {
        let tj = dt * step as f64;
        let mid = tj - dt * 0.5;
        let (log, hazard) = cir_credit(p, tj);
        let mut log_q = log - psi * tj;
        let mut rate = (hazard + psi).val();
        if psi.val() < 0. && p.sigma.val() == 0. {
            // Shift the deterministic levels before averaging. Recenter
            // the value only, retaining the zero-volatility curvature.
            let x = p.kappa.val() * tj.val();
            let target = p.theta.val() + psi.val();
            let (w, v) = ql_math::ou_moments::mean_reverting_weights(x);
            let exact = -(initial.val() * w + target * v) * tj.val();
            log_q = (log_q - log_q.val()) + exact;
            rate = initial.val() * (-x).exp() - target * (-x).exp_m1();
        }
        if (psi.val() < 0. && p.sigma.val() > 0.)
            || initial.val() < 0.
            || rate < 0.
            || log_q.val() > prev_log.val()
        {
            let nan = T::from_f64(f64::NAN);
            return BrigoAlfonsiShiftedCirStochasticIntensityReport {
                terminal_cir_survival_probability: nan,
                uncorrelated_cds_fair_spread_bps: nan,
                correlated_ssrd_cds_fair_spread_bps: nan,
                credit_rates_correlation_convexity_bps: nan,
                risky_pv01_annuity: nan,
                default_protection_leg_pv: nan,
            };
        }
        let q = log_q.exp();
        let df = (-r * mid).exp();
        let (c, i) = credit_loadings(p.kappa * mid);
        let shift = cov * mid * mid;
        let surv_cov = shift * mid * i;
        let prot_cov = unit_spread(shift * c, initial);
        let loss = lgd * df * prev_q * -(log_q - prev_log).exp_m1();
        let premium = dt * df * (prev_q + q) * 0.5;
        prot_uncorr += loss;
        rpv01_uncorr += premium;
        prot_corr += loss * (surv_cov - prot_cov).exp();
        rpv01_corr += premium * surv_cov.exp();
        prev_log = log_q;
        prev_q = q;
    }
    let uncorrelated = prot_uncorr / rpv01_uncorr * 1e4;
    let correlated = prot_corr / rpv01_corr * 1e4;
    BrigoAlfonsiShiftedCirStochasticIntensityReport {
        terminal_cir_survival_probability: prev_q,
        uncorrelated_cds_fair_spread_bps: uncorrelated,
        correlated_ssrd_cds_fair_spread_bps: correlated,
        credit_rates_correlation_convexity_bps: correlated - uncorrelated,
        risky_pv01_annuity: rpv01_corr,
        default_protection_leg_pv: prot_corr,
    }
}

/// Specification for the Schönbucher (2000, 2003) / Jamshidian (2004) survival-measure
/// knock-out and non-knock-out (FEP-inclusive) payer CDS swaption engine.
///
/// Reference: Schönbucher (2000, *Journal of Derivatives*; 2003, *Credit Derivatives Pricing
/// Models*, Ch. 7), Jamshidian (2004, *Finance & Stochastics* 8(3)), Brigo & Mercurio (2006, Ch. 23).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchonbucherJamshidianCdsSwaptionSpec<T: Real> {
    /// Contract notional $N$.
    pub notional_n: T,
    /// Short-term hazard rate $\lambda_0$ over $[0, T_a]$.
    pub short_term_hazard_rate_lambda0: T,
    /// Forward CDS hazard rate $\lambda_{\text{fwd}}$ over $[T_a, T_b]$.
    pub forward_hazard_rate_lambda_fwd: T,
    /// Swaption strike spread $K$ (decimal).
    pub strike_spread_k: T,
    /// Lognormal forward CDS spread volatility $\sigma_S$.
    pub spread_volatility_sigma_s: T,
    /// Recovery rate $R \in [0, 1)$.
    pub recovery_rate_rec: T,
    /// OIS risk-free discount rate $r$.
    pub risk_free_rate_r: T,
    /// Swaption expiry $T_a$ (in years).
    pub option_expiry_years_ta: T,
    /// Underlying CDS maturity $T_b > T_a$ (in years).
    pub cds_maturity_years_tb: T,
}

/// Analytics returned by [`evaluate_schonbucher_jamshidian_survival_measure_payer_cds_swaption`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchonbucherJamshidianCdsSwaptionAnalytics<T: Real> {
    /// Survival-contingent forward risky annuity numeraire $C(0; T_a, T_b)$.
    pub forward_risky_annuity_rpv01: T,
    /// Knock-out payer CDS swaption PV under Schönbucher's survival measure.
    pub knockout_payer_swaption_pv: T,
    /// Front-End Protection (FEP) PV over $[0, T_a]$ for non-knock-out swaptions.
    pub front_end_protection_pv: T,
    /// Total non-knock-out (full protection) payer CDS swaption PV.
    pub full_non_knockout_swaption_pv: T,
}

/// Evaluates the Schönbucher (2000, 2003) / Jamshidian (2004) survival-measure Black–76 payer
/// CDS swaption price and Front-End Protection (FEP) value.
pub fn evaluate_schonbucher_jamshidian_survival_measure_payer_cds_swaption<T: Real>(
    spec: &SchonbucherJamshidianCdsSwaptionSpec<T>,
) -> SchonbucherJamshidianCdsSwaptionAnalytics<T> {
    let ta = nonnegative(spec.option_expiry_years_ta);
    let tenor = positive(spec.cds_maturity_years_tb - ta);
    let lam0 = nonnegative(spec.short_term_hazard_rate_lambda0);
    let lam_f = nonnegative(spec.forward_hazard_rate_lambda_fwd);
    let lgd = T::one() - fraction(spec.recovery_rate_rec);
    let r = finite(spec.risk_free_rate_r);
    let fwd_rpv01 = (-(r + lam0) * ta).exp() * discounted_annuity(r + lam_f, tenor);
    let k = nonnegative(spec.strike_spread_k);
    let sig = nonnegative(spec.spread_volatility_sigma_s);
    let notional = finite(spec.notional_n);
    let ko_pv = cash_spread_payoff(lgd * lam_f, k, fwd_rpv01, sig, ta, true, notional);

    // Front-End Protection (FEP) PV over [0, T_a]
    let fep_pv = notional * lgd * lam0 * discounted_annuity(r + lam0, ta);
    let full_pv = ko_pv + fep_pv;

    SchonbucherJamshidianCdsSwaptionAnalytics {
        forward_risky_annuity_rpv01: fwd_rpv01,
        knockout_payer_swaption_pv: ko_pv,
        front_end_protection_pv: fep_pv,
        full_non_knockout_swaption_pv: full_pv,
    }
}
/// Specification for the Brigo (2006) / Brigo & Mercurio (2006, Ch. 22-23)
/// Constant Maturity CDS (CMCDS) participation rate, credit annuity convexity, and cap engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoMoriniCmcdsSpec<T: Real> {
    /// Signed contract notional.
    pub notional_n: T,
    /// Nonnegative forward par reference CDS spread $S_0$ (e.g. 5Y rolling CDS spread).
    pub forward_reference_cds_spread_s0: T,
    /// Constant maturity reference CDS tenor $\tau_{\text{cm}} > 0$ (years, e.g. 5.0).
    pub reference_cds_tenor_tau_cm: T,
    /// Lognormal volatility $\sigma_s > 0$ of the forward CDS spread.
    pub cds_spread_volatility_sigma_s: T,
    /// Baseline hazard rate $\lambda > 0$ for discounting survival cashflows.
    pub survival_hazard_rate_lambda: T,
    /// Loss given default $\text{LGD} \in (0, 1)$ for protection leg.
    pub loss_given_default_lgd: T,
    /// CMCDS floating-spread cap strike $K_{\text{cap}} > 0$.
    pub cmcds_cap_strike_k: T,
    /// Continuous OIS risk-free discount rate $r$.
    pub risk_free_rate_r: T,
    /// CMCDS contract maturity $T > 0$ (years).
    pub contract_maturity_years_t: T,
}

/// Analytical outputs for the Brigo-Morini Constant Maturity CDS (CMCDS) engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoMoriniCmcdsAnalytics<T: Real> {
    /// Unadjusted (zero-volatility) CMCDS floating premium leg PV at 100% participation.
    pub unadjusted_cmcds_floating_leg_pv: T,
    /// Credit-annuity numeraire change convexity wedge PV.
    pub credit_annuity_convexity_wedge_pv: T,
    /// Capped CMCDS floating premium leg PV at 100% participation.
    pub capped_cmcds_floating_leg_pv: T,
    /// Undefined when the floating leg vanishes. Otherwise the breakeven
    /// participation rate is $\phi^* = \text{PV}_{\text{prot}} / \text{PV}_{\text{CMCDS}}^{\text{conv}}$.
    pub fair_cmcds_participation_rate: T,
}

/// Evaluates a 4-period Constant Maturity CDS (CMCDS) floating leg with Brigo (2006)
/// risky-annuity change-of-measure convexity adjustment and Black spread cap.
pub fn evaluate_brigo_morini_constant_maturity_cds_convexity<T: Real>(
    spec: &BrigoMoriniCmcdsSpec<T>,
) -> BrigoMoriniCmcdsAnalytics<T> {
    use ql_math::ou_moments::{decay_moment2, decay_ratio};
    const PERIODS: usize = 4;
    let maturity = positive(spec.contract_maturity_years_t);
    let dt = maturity / PERIODS as f64;
    let s0 = nonnegative(spec.forward_reference_cds_spread_s0);
    let tenor = positive(spec.reference_cds_tenor_tau_cm);
    let vol = nonnegative(spec.cds_spread_volatility_sigma_s);
    let hazard = nonnegative(spec.survival_hazard_rate_lambda);
    let rate = finite(spec.risk_free_rate_r) + hazard;
    let strike = nonnegative(spec.cmcds_cap_strike_k);

    // Annuity elasticity is hazard times the mean discounted payment
    // time. At zero combined rate this time is half the reference tenor.
    let x = rate * tenor;
    let duration = if x.val().abs() <= 0.5 {
        tenor * (T::one() - decay_moment2(x) / decay_ratio(x))
    } else if x.val() < 0. {
        T::one() / rate - tenor / x.exp_m1()
    } else {
        let df = (-x).exp();
        T::one() / rate - tenor * df / (T::one() - df)
    };
    let convexity = hazard * duration * vol * vol;
    let accrual = dt * (T::one() + hazard * dt * 0.5);
    let (mut floating, mut wedge, mut capped) = (T::zero(), T::zero(), T::zero());
    for i in 1..=PERIODS {
        let time = dt * i as f64;
        let annuity = accrual * (-rate * time).exp();
        let adjustment = (convexity * time).exp_m1();
        let forward = s0 * (T::one() + adjustment);
        // min(S,K) is S minus a call or K minus a put. Price the OTM side.
        let call = forward.val() <= strike.val();
        let option = black_spread_payoff(forward, strike, T::one(), vol, time, call);
        let limit = if call { forward } else { strike };
        floating += annuity * s0;
        wedge += annuity * s0 * adjustment;
        capped += annuity * (limit - option);
    }
    let protection =
        fraction(spec.loss_given_default_lgd) * hazard * discounted_annuity(rate, maturity);
    let notional = finite(spec.notional_n);
    BrigoMoriniCmcdsAnalytics {
        unadjusted_cmcds_floating_leg_pv: notional * floating,
        credit_annuity_convexity_wedge_pv: notional * wedge,
        capped_cmcds_floating_leg_pv: notional * capped,
        fair_cmcds_participation_rate: protection / positive(floating + wedge),
    }
}
// ============================================================================
// Hull & White (2001) & Brigo-Chourdakis (2009) Wrong-Way Counterparty CDS Spread
// ============================================================================
/// Specification for the Hull & White (2001, *J. Derivatives* 8(3)) and Brigo & Chourdakis
/// (2009, *IJTAF* 12(7)) CDS valuation with protection-seller wrong-way default correlation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullBrigoWwrCdsSpec<T: Real> {
    /// Reference entity standalone default hazard rate $\lambda_{\text{ref}} > 0$.
    pub reference_entity_hazard_lambda_ref: T,
    /// Protection seller standalone default hazard rate $\lambda_{\text{cp}} > 0$.
    pub protection_seller_hazard_lambda_cp: T,
    /// Instantaneous correlation. The common intensity $\rho\sqrt{\lambda_{ref}\lambda_{cp}}$ must be nonnegative and no larger than either marginal.
    pub default_correlation_rho_wwr: T,
    /// Reference entity recovery rate $R_{\text{ref}} \in (0, 1)$.
    pub reference_recovery_rate_r_ref: T,
    /// Protection seller recovery rate on unpaid default claim $R_{\text{cp}} \in (0, 1)$.
    pub counterparty_recovery_rate_r_cp: T,
    /// CDS spread volatility $\sigma_s > 0$ driving replacement-cost CVA upon seller pre-default.
    pub cds_spread_volatility_sigma_s: T,
    /// Risk-free discount rate $r > 0$.
    pub risk_free_rate_r: T,
    /// CDS maturity $T > 0$ (years).
    pub maturity_years_t: T,
}

/// Analytical outputs for the Hull-White / Brigo-Chourdakis WWR CDS engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullBrigoWwrCdsAnalytics<T: Real> {
    /// Clean counterparty-risk-free CDS par spread $S_{\text{clean}} = (1 - R_{\text{ref}})\lambda_{\text{ref}}$.
    pub clean_risk_free_cds_spread: T,
    /// Marshall-Olkin systemic joint default hazard intensity $\lambda_{\text{sys}}$.
    pub systemic_joint_default_intensity: T,
    /// Wrong-way CVA spread haircut $S_{\text{clean}} - S_{\text{WWR}} \ge 0$.
    pub wrong_way_cva_spread_haircut: T,
    /// Counterparty-risk-adjusted fair CDS par spread $S_{\text{WWR}}$.
    pub wrong_way_adjusted_cds_par_spread: T,
}

// With haircut fraction h the normalized replacement call equals h plus
// a put struck at 1−h. Move the linear term to the left before solving.
fn seller_put<T: Real>(h: T, log_ratio: T, width: T) -> T {
    // All nodes have the same log strike. Use the CDF interval when the
    // arguments are close, including small volatilities near the money.
    if width.val() == 0. {
        return T::zero();
    }
    let center = -log_ratio / width;
    let d = width * 0.5;
    let upper = (center + d).norm_cdf();
    if width.val() * (1. + center.val().abs()) < 0.01 {
        ql_math::normal_cdf_increment(center - d, width) - h * upper
    } else {
        (T::one() - h) * upper - (center - d).norm_cdf()
    }
}

fn seller_haircut<T: Real>(joint: T, nodes: &[(T, T)]) -> T {
    let residual = |h: f64| {
        let mut f = h - joint.val();
        if h < 1. {
            let log = -(-h).ln_1p();
            for &(width, weight) in nodes {
                f -= weight.val() * seller_put(h, log, width.val());
            }
        }
        f
    };
    let Ok(root) = ql_math::brent_solve(residual, 0., 1., 0., 128) else {
        return T::from_f64(f64::NAN);
    };
    if root == 1. {
        return joint;
    }
    let mut h = T::from_f64(root);
    let order = T::derivative_order();
    if order > 0 {
        let mut slope = 1.;
        let log = (-root).ln_1p();
        for &(width, weight) in nodes {
            let s = width.val();
            if s == 0. {
                continue;
            }
            slope += weight.val() * (log / s + s * 0.5).norm_cdf();
        }
        // Each update fixes one more derivative order at the scalar root.
        for _ in 0..order {
            let mut f = h - joint;
            let log = -(-h).ln_1p();
            for &(width, weight) in nodes {
                f -= weight * seller_put(h, log, width);
            }
            h -= (f - f.val()) / slope;
        }
    }
    h
}

/// Continuous premiums, Marshall–Olkin default shocks and unilateral clean
/// closeout. A simultaneous default pays seller recovery on the credit loss.
/// For a seller-only default the replacement spread is lognormal with its
/// clean mean and a deterministic remaining risky annuity. Solve the coupon
/// including the positive replacement exposure at that coupon.
///
/// Correlation is instantaneous default-indicator correlation. An infeasible
/// joint intensity gives NaN for the joint rate and adjusted spread fields.
pub fn evaluate_hull_white_brigo_cds_counterparty_wrong_way_spread<T: Real>(
    spec: &HullBrigoWwrCdsSpec<T>,
) -> HullBrigoWwrCdsAnalytics<T> {
    let reference = spec.reference_entity_hazard_lambda_ref;
    let seller = spec.protection_seller_hazard_lambda_cp;
    let rho = spec.default_correlation_rho_wwr;
    let rec = spec.counterparty_recovery_rate_r_cp;
    let vol = spec.cds_spread_volatility_sigma_s;
    let t = spec.maturity_years_t;
    let clean = nonnegative(reference) * (T::one() - fraction(spec.reference_recovery_rate_r_ref));
    let min_rate = reference.min_val(seller);
    let max_rate = reference.max_val(seller);
    let limit = if min_rate.val() > 0. {
        min_rate.val().sqrt() / max_rate.val().sqrt()
    } else {
        0.
    };
    if !within(rho, 0., limit)
        || !within(reference, 0., f64::MAX)
        || !within(seller, 0., f64::MAX)
        || !within(rec, 0., 1.)
        || !within(spec.reference_recovery_rate_r_ref, 0., 1.)
        || !within(vol, 0., f64::MAX)
        || !spec.risk_free_rate_r.all_lanes_finite()
        || !t.all_lanes_finite()
        || t.val() <= 0.
    {
        let nan = T::from_f64(f64::NAN);
        return HullBrigoWwrCdsAnalytics {
            clean_risk_free_cds_spread: clean,
            systemic_joint_default_intensity: nan,
            wrong_way_cva_spread_haircut: nan,
            wrong_way_adjusted_cds_par_spread: nan,
        };
    }
    let joint = if min_rate.val() == 0. {
        T::zero()
    } else {
        (rho * reference.sqrt() * seller.sqrt()).min_val(min_rate)
    };
    let seller_only = seller - joint;
    let y = spec.risk_free_rate_r + reference;
    let z = y + seller_only;
    let live = discounted_annuity(z, t);
    let lgd = T::one() - rec;
    // The integral of the replacement annuity against seller-only default
    // equals A(y,T)−A(z,T), with z the first-event discount rate.
    let denominator = rec * discounted_annuity(y, t) + lgd * live;
    let common = unit_spread(joint, reference) * (lgd * live / denominator);
    let scale = lgd * seller_only / denominator;
    let h = if vol.val() == 0. || (scale.val() == 0. && !scale.has_nonzero_derivative_lanes()) {
        common
    } else {
        // t = T u^4 resolves both the square-root clock and short exposure.
        let mut nodes = [(T::zero(), T::zero()); 32];
        for (node, (u, w)) in nodes
            .iter_mut()
            .zip(ql_math::quadrature::gauss_legendre(32).unit_interval())
        {
            let time = t * u.powi(4);
            let weight =
                t * (4. * u.powi(3) * w) * (-z * time).exp() * discounted_annuity(y, t - time);
            *node = (vol * time.sqrt(), scale * weight);
        }
        seller_haircut(common, &nodes)
    };
    HullBrigoWwrCdsAnalytics {
        clean_risk_free_cds_spread: clean,
        systemic_joint_default_intensity: joint,
        wrong_way_cva_spread_haircut: clean * h,
        wrong_way_adjusted_cds_par_spread: clean * (T::one() - h),
    }
}
/// Input specification for the O'Kane (2008, Ch. 6) / Brigo & Mercurio (2006, Ch. 21)
/// Digital Default Swap (DDS), Recovery Lock Swap, and stochastic-recovery CDS basis model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OkaneBrigoRecoveryLockCdsSpec<T: Real> {
    ///Quoted conventional CDS par spread $S_{\text{mkt}}$ (e.g., $0.0180$).
    pub market_cds_spread_s_mkt: T,
    /// Conventional ISDA quoting recovery assumption $R_{\text{conv}}$ (e.g., $0.40$).
    pub conventional_quoting_recovery_r_conv: T,
    /// Expected physical recovery rate $\bar{R}_{\text{phys}}$ under default (e.g., $0.34$).
    pub expected_physical_recovery_r_bar: T,
    /// Contractual Recovery Lock strike $R_{\text{lock}}$ (e.g., $0.38$).
    pub recovery_lock_strike_r_lock: T,
    /// Hazard-recovery negative correlation $\rho_{\lambda, R} \in (-1, 0)$ (Altman et al. 2005, e.g., $-0.45$).
    pub hazard_recovery_correlation_rho: T,
    /// Recovery rate volatility $\sigma_R$ (e.g., $0.18$).
    pub recovery_volatility_sigma_r: T,
    /// Risk-free OIS discount rate $r$ (e.g., $0.035$).
    pub risk_free_rate_r: T,
    /// Contract maturity $T$ in years (e.g., $5.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_okane_brigo_recovery_lock_and_digital_default_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OkaneBrigoRecoveryLockCdsAnalytics<T: Real> {
    /// Implied Digital Default Swap (DDS) 100%-LGD par spread $S_{\text{DDS}}$.
    pub digital_default_swap_par_spread: T,
    /// Default-measure expected recovery rate $\mathbb{E}^{\mathbb{Q}_{\tau}}[R_\tau]$.
    pub default_measure_expected_recovery: T,
    /// Recovery Lock Swap present value per unit notional $\text{PV}_{\text{RecLock}}$.
    pub recovery_lock_swap_present_value: T,
    /// Combined Digital Default Swap protection PV plus Recovery Lock adjustment.
    pub recovery_adjusted_digital_protection_pv: T,
}

/// Evaluates the O'Kane (2008, Ch. 6) / Brigo & Mercurio (2006) Digital Default Swap (DDS)
/// par spread $S_{\text{DDS}} = S_{\text{mkt}} / (1 - \mathbb{E}^{\mathbb{Q}_\tau}[R_\tau])$
/// and Recovery Lock Swap PV $\text{DF}_{\text{def}}(0, T)\big(R_{\text{lock}} - \mathbb{E}^{\mathbb{Q}_\tau}[R_\tau]\big)$
/// under negatively correlated hazard and recovery rates (Altman, Brady, Resti & Sironi 2005).
pub fn evaluate_okane_brigo_recovery_lock_and_digital_default_swap<T: Real>(
    spec: &OkaneBrigoRecoveryLockCdsSpec<T>,
) -> OkaneBrigoRecoveryLockCdsAnalytics<T> {
    let s_mkt = spec.market_cds_spread_s_mkt;
    let lgd_conv = T::one() - spec.conventional_quoting_recovery_r_conv;
    let lam_conv = s_mkt / lgd_conv;

    // Default-time measure Girsanov shift on recovery due to hazard-recovery covariance
    let t = spec.maturity_years_t;
    let r_def = spec.expected_physical_recovery_r_bar
        + spec.hazard_recovery_correlation_rho
            * spec.recovery_volatility_sigma_r
            * (lam_conv * t).sqrt();

    let lgd_def = T::one() - r_def;
    let lam_true = s_mkt / lgd_def;
    let r = spec.risk_free_rate_r;
    // Unit-loss Digital Default Swap protection PV = int_0^T lam_true * exp(-(r + lam_true)*u) du
    let unit_def_pv = lam_true * discounted_annuity(r + lam_true, t);

    // Recovery Lock Swap PV: exchanges fixed recovery R_lock for realized recovery R_tau at default time tau <= T
    let rec_lock_pv = unit_def_pv * (spec.recovery_lock_strike_r_lock - r_def);
    let combined_pv = unit_def_pv + rec_lock_pv;

    OkaneBrigoRecoveryLockCdsAnalytics {
        digital_default_swap_par_spread: lam_true,
        default_measure_expected_recovery: r_def,
        recovery_lock_swap_present_value: rec_lock_pv,
        recovery_adjusted_digital_protection_pv: combined_pv,
    }
}
/// Input specification for the Duffie & Lando (2001, *Econometrica* 69(3)) &
/// Das & Sundaram (2007, *JFQA* 42(1)) imperfect accounting information and
/// equity-linked jump-to-default short-maturity CDS spread engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieLandoDasSundaramHybridCdsSpec<T: Real> {
    /// Reported log-distance to default $x_0 = \ln(V_0 / V_B)$ (e.g., $0.55$).
    pub reported_log_distance_to_default: T,
    /// Asset diffusive volatility $\sigma_V$ (e.g., $0.25$).
    pub asset_volatility_sigma_v: T,
    /// Accounting report noise standard deviation $a_{\text{noise}} > 0$ (Duffie–Lando 2001, e.g., $0.18$).
    pub accounting_noise_std_a: T,
    /// Exogenous surprise default jump intensity $\lambda_0$ at $x_0 = 0$ (Das–Sundaram 2007, e.g., $0.032$).
    pub surprise_jump_hazard_lambda0: T,
    /// Leverage sensitivity $\eta_{\text{lev}} > 0$ of jump intensity $\lambda(x) = \lambda_0 e^{-\eta_{\text{lev}} x}$ (e.g., $1.40$).
    pub jump_leverage_sensitivity_eta: T,
    /// Recovery rate $R \in (0, 1)$ on defaulted debt (e.g., $0.40$).
    pub recovery_rate_r: T,
    /// Short-horizon CDS maturity $T$ in years (e.g., $1.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_duffie_lando_das_sundaram_imperfect_information_cds_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffieLandoDasSundaramHybridCdsAnalytics<T: Real> {
    /// Duffie–Lando (2001) imperfect-information filtering hazard component $\lambda_{\text{DL}}$.
    pub duffie_lando_filtering_hazard: T,
    /// Das–Sundaram (2007) state-dependent jump-to-default hazard component $\lambda_{\text{DS}}$.
    pub das_sundaram_jump_hazard: T,
    /// Total short-horizon default intensity $\lambda_{\text{tot}} = \lambda_{\text{DL}} + \lambda_{\text{DS}}$.
    pub total_hybrid_default_intensity: T,
    /// Fair short-maturity CDS par spread $S_{\text{CDS}}(T)$ (annualized).
    pub fair_short_maturity_cds_spread: T,
}

/// Evaluates the Duffie & Lando (2001, Proposition 2) imperfect-accounting boundary hazard
/// $$\lambda_{\text{DL}}(x_0, T) = \frac{1}{2}\sigma_V^2 \frac{x_0}{\sigma_{\text{tot}}^2} \frac{\phi(x_0 / \sigma_{\text{tot}})}{\Phi(x_0 / \sigma_{\text{tot}})}, \qquad \sigma_{\text{tot}} = \sqrt{\sigma_V^2 T + a_{\text{noise}}^2},$$
/// combined with the Das & Sundaram (2007) equity-linked jump-to-default intensity, explaining
/// strictly positive short-maturity CDS spreads as $T \downarrow 0$.
pub fn evaluate_duffie_lando_das_sundaram_imperfect_information_cds_spread<T: Real>(
    spec: &DuffieLandoDasSundaramHybridCdsSpec<T>,
) -> DuffieLandoDasSundaramHybridCdsAnalytics<T> {
    let x0 = spec.reported_log_distance_to_default;
    let sig_v = spec.asset_volatility_sigma_v;
    let a_n = spec.accounting_noise_std_a;
    let t = spec.maturity_years_t;
    let half = T::from_f64(0.5);

    // Total uncertainty variance combining diffusive asset variance sig_v^2 * T and noisy accounting variance a^2
    let var_tot = sig_v * sig_v * t + a_n * a_n;
    let sig_tot = var_tot.sqrt();
    let z = x0 / sig_tot;

    // Duffie & Lando (2001) conditional boundary hazard rate
    let lam_dl = half * sig_v * sig_v * (x0 / var_tot) * (z.norm_pdf() / norm_cdf(z));

    // Das & Sundaram (2007) state-dependent surprise jump intensity averaged over noisy state filter
    let eta = spec.jump_leverage_sensitivity_eta;
    let lam_ds = spec.surprise_jump_hazard_lambda0 * (-eta * x0 + half * eta * eta * var_tot).exp();

    let lam_tot = lam_dl + lam_ds;
    let lgd = T::one() - spec.recovery_rate_r;
    let surv_t = (-lam_tot * t).exp();
    let par_spread = lgd * lam_tot * (T::one() + half * lam_tot * (T::one() - surv_t));

    DuffieLandoDasSundaramHybridCdsAnalytics {
        duffie_lando_filtering_hazard: lam_dl,
        das_sundaram_jump_hazard: lam_ds,
        total_hybrid_default_intensity: lam_tot,
        fair_short_maturity_cds_spread: par_spread,
    }
}
/// Input specification for the Pedersen (2003), Brigo & Morini (2005), and O'Kane (2008,
/// *Modelling Single-Name and Multi-Name Credit Derivatives*, Ch. 11) CDS Index Option
/// (CDX / iTraxx Payer Swaption) with Front-End Protection (FEP) engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PedersenBrigoCdsIndexOptionFepSpec<T: Real> {
    /// Current market CDS index par spread $S_0 > 0$ (e.g., $0.0095$ for 95 bps).
    pub current_index_spread_s0: T,
    /// Swaption contractual strike spread $K > 0$ (e.g., $0.0105$).
    pub strike_spread_k: T,
    /// Contractual index running coupon $C_{\text{idx}} > 0$ (e.g., $0.0100$ for 100 bps).
    pub index_running_coupon_c: T,
    /// Present value per unit running spread, $A_0 = \text{RPV01}(T_e, T_M) > 0$ (e.g., $4.15$).
    pub forward_rpv01_annuity_a0: T,
    /// Black spread volatility $\sigma_S > 0$ (e.g., $0.48$).
    pub spread_volatility_sigma_s: T,
    /// Constituent recovery rate $R_{\text{rec}} \in (0, 1)$ (e.g., $0.40$).
    pub recovery_rate_r: T,
    /// Risk-free discount rate $r > 0$ (e.g., $0.036$).
    pub risk_free_rate_rf: T,
    /// Option expiry $T_e > 0$ in years (e.g., $0.50$).
    pub option_expiry_years_te: T,
}

/// Analytics returned by [`evaluate_pedersen_brigo_cds_index_option_fep_swaption`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PedersenBrigoCdsIndexOptionFepAnalytics<T: Real> {
    /// Present value of Front-End Protection $\text{FEP}_0$ per $100$ notional.
    pub front_end_protection_pv_pct: T,
    /// Default-adjusted forward spread $F_{\text{adj}} = S_0 + \text{FEP}_0 / A_0$ in basis points.
    pub fep_adjusted_forward_spread_bps: T,
    /// Forward-measure payer exercise probability $\Phi(d_2) \in (0, 1)$.
    pub payer_exercise_probability_nd2: T,
    /// Black-76 FEP-adjusted CDS index payer swaption present value per $100$ notional.
    pub cds_index_payer_swaption_pv_pct: T,
}

/// Evaluates the Pedersen (2003) and O'Kane (2008, §11.4, Eqs. 11.11–11.14) CDS index
/// payer swaption with Front-End Protection $\text{FEP}_0 = (1 - R_{\text{rec}})(1 - e^{-\lambda_{\text{idx}} T_e})e^{-\frac{1}{2}r T_e}$,
/// FEP-adjusted forward spread $F_{\text{adj}} = S_0 + \text{FEP}_0 / A_0$, and surviving-notional
/// adjusted strike spread $K_{\text{adj}} = C_{\text{idx}} + (K - C_{\text{idx}})e^{-\lambda_{\text{idx}} T_e}$.
pub fn evaluate_pedersen_brigo_cds_index_option_fep_swaption<T: Real>(
    spec: &PedersenBrigoCdsIndexOptionFepSpec<T>,
) -> PedersenBrigoCdsIndexOptionFepAnalytics<T> {
    let s0 = nonnegative(spec.current_index_spread_s0);
    let k = nonnegative(spec.strike_spread_k);
    let c_idx = nonnegative(spec.index_running_coupon_c);
    let a0 = positive(spec.forward_rpv01_annuity_a0);
    let sig_s = nonnegative(spec.spread_volatility_sigma_s);
    let rec = fraction(spec.recovery_rate_r);
    let rf = finite(spec.risk_free_rate_rf);
    let te = nonnegative(spec.option_expiry_years_te);

    let lgd = positive(T::one() - rec);
    let lambda_idx = s0 / lgd;
    let log_survival = -lambda_idx * te;
    let pd = -log_survival.exp_m1();
    let df_half = (-rf * te * 0.5).exp();
    let fep_0 = lgd * pd * df_half;
    let uplift = fep_0 / a0;
    let f_adj = s0 + uplift;
    let (k_adj, gap) = if pd.val() <= 0.5 {
        let change = (c_idx - k) * pd;
        (k + change, (s0 - k) + (uplift - change))
    } else {
        let change = (k - c_idx) * log_survival.exp();
        (c_idx + change, (s0 - c_idx) + (uplift - change))
    };
    let std_s = if te.val() == 0. && sig_s.all_lanes_finite() {
        T::zero()
    } else {
        sig_s * te.sqrt()
    };
    let nd2 = ql_vol::black76_digital_with_difference(f_adj, k_adj, gap, std_s, T::one(), true);
    let payer_pv =
        ql_vol::black76_price_with_difference(f_adj, k_adj, gap, sig_s, te, a0 * 100., true);

    PedersenBrigoCdsIndexOptionFepAnalytics {
        front_end_protection_pv_pct: T::from_f64(100.0) * fep_0,
        fep_adjusted_forward_spread_bps: T::from_f64(10_000.0) * f_adj,
        payer_exercise_probability_nd2: nd2,
        cds_index_payer_swaption_pv_pct: payer_pv,
    }
}
/// Input specification for the Brigo & Alfonsi (2005, *Finance and Stochastics*
/// 9(1)) Correlated CIR++ Short-Rate & Stochastic-Intensity (SSRD) CDS Valuation
/// engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoAlfonsiCorrelatedCirCdsSpec<T: Real> {
    /// Initial short rate. Signed rates are allowed for a fixed zero
    /// short-rate volatility. The square-root diffusion needs a nonnegative state.
    pub initial_short_rate_r0: T,
    /// Initial CIR default intensity $\lambda_0 > 0$.
    pub initial_default_intensity_lambda0: T,
    /// Intensity mean-reversion speed $\kappa_\lambda > 0$.
    pub intensity_mean_reversion_kappa: T,
    /// Long-run mean default intensity $\theta_\lambda > 0$.
    pub intensity_long_run_theta: T,
    /// Volatility of default intensity $\sigma_\lambda > 0$.
    pub intensity_volatility_sigma_lambda: T,
    /// Volatility of short rate $\sigma_r > 0$.
    pub rate_volatility_sigma_r: T,
    /// Instantaneous correlation between short rate and default intensity $\rho_{r\lambda} \in (-1,1)$.
    pub rate_intensity_correlation_rho: T,
    /// Loss given default $\text{LGD} \in (0,1)$.
    pub loss_given_default_lgd: T,
}

/// Analytics returned by [`evaluate_brigo_alfonsi_correlated_cir_stochastic_intensity_cds`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrigoAlfonsiCorrelatedCirCdsAnalytics<T: Real> {
    /// Standalone CIR 5-year survival probability $Q_{\text{CIR}}(0,T)$.
    pub standalone_cir_survival_probability: T,
    /// Frozen-diffusion covariance multiplier $\mathcal{C}_{r\lambda}(T)$.
    pub rate_intensity_correlation_correction: T,
    /// Correlated SSRD risky RPV01 annuity $A_{\text{SSRD}}(0,T)$.
    pub correlated_risky_rpv01_annuity: T,
    /// Correlated SSRD par CDS spread in basis points.
    pub correlated_ssrd_par_cds_spread_bps: T,
}

/// Five-year continuous-premium scenario inspired by Brigo and Alfonsi
/// (2005), §3.6. No rate reversion, target or market shift curves are
/// supplied. Use zero rate drift and freeze the two diffusion coefficients
/// at their initial levels for the covariance, retaining exact marginal CIR
/// survival. The par spread is NaN if this approximation would give negative
/// discounted default density. A negative stochastic short-rate state
/// invalidates the correlated outputs. The standalone survival remains available.
pub fn evaluate_brigo_alfonsi_correlated_cir_stochastic_intensity_cds<T: Real>(
    spec: &BrigoAlfonsiCorrelatedCirCdsSpec<T>,
) -> BrigoAlfonsiCorrelatedCirCdsAnalytics<T> {
    use ql_math::ou_moments::decay_ratio;
    const END: f64 = 5.;
    let p = crate::CirIntensity {
        x0: nonnegative(spec.initial_default_intensity_lambda0),
        kappa: nonnegative(spec.intensity_mean_reversion_kappa),
        theta: nonnegative(spec.intensity_long_run_theta),
        sigma: nonnegative(spec.intensity_volatility_sigma_lambda),
    };
    let r = spec.initial_short_rate_r0;
    let sr = nonnegative(spec.rate_volatility_sigma_r);
    let rho = bounded(spec.rate_intensity_correlation_rho, -1., 1.);
    let lgd = fraction(spec.loss_given_default_lgd);
    if ![p.x0, p.kappa, p.theta, p.sigma, r, sr, rho]
        .iter()
        .all(Real::all_lanes_finite)
        || (r.val() < 0. && (sr.val() != 0. || sr.has_nonzero_derivative_lanes()))
    {
        let nan = T::from_f64(f64::NAN);
        return BrigoAlfonsiCorrelatedCirCdsAnalytics {
            standalone_cir_survival_probability: cir_credit(p, T::from_f64(END)).0.exp(),
            rate_intensity_correlation_correction: nan,
            correlated_risky_rpv01_annuity: nan,
            correlated_ssrd_par_cds_spread_bps: nan,
        };
    }
    let variance = r * sr * sr;
    let cov = if r.val() <= 0. || p.x0.val() == 0. {
        T::zero()
    } else {
        rho * sr * p.sigma * r.sqrt() * p.x0.sqrt()
    };
    let point = |t: f64| {
        let x = p.kappa * t;
        let (log_q, h) = cir_credit(p, T::from_f64(t));
        let (c, i) = credit_loadings(x);
        // Covariances of the integrated rate with integrated intensity
        // and with terminal intensity use ∫u Bκ(u)du and ∫u exp(−κu)du.
        let log_mult = cov * (t * t * t) * (c - i);
        let moment = if x.val() <= 0.5 {
            decay_ratio(x) - c
        } else {
            (decay_ratio(x) - (-x).exp()) / x
        };
        let hazard = h - cov * (t * t) * moment;
        (log_q, log_mult, hazard)
    };

    let (log_q, log_mult, terminal_hazard) = point(END);
    let mut annuity = T::zero();
    let mut protection = T::zero();
    // Resolve the initial reversion and discount layers separately when stiff.
    let reversion = p
        .kappa
        .val()
        .hypot(std::f64::consts::SQRT_2 * p.sigma.val());
    let discount = r.val().abs() + p.x0.val().max(p.theta.val());
    let rate = reversion.max(discount);
    let rule = ql_math::quadrature::gauss_legendre(if rate * END > 8. { 24 } else { 16 });
    let mut start = 0.;
    for end in [
        (32. / rate).min(END),
        (32. / reversion.min(discount)).min(END),
        END,
    ] {
        if end == start {
            continue;
        }
        for (u, w) in rule.unit_interval() {
            let t = start + (end - start) * u;
            let (log, shift, hazard) = point(t);
            let log_df = -r * t + variance * (t * t * t / 6.);
            let weight = (log_df + log + shift).exp() * ((end - start) * w);
            annuity += weight;
            protection += weight * hazard;
        }
        start = end;
    }
    // The corrected hazard has no interior minimum. Its derivative times
    // exp(κt) is nonincreasing while positive. The initial value is λ₀.
    let spread = if terminal_hazard.val() < 0. || protection.val() < 0. {
        T::from_f64(f64::NAN)
    } else {
        lgd * protection / annuity * 1e4
    };
    BrigoAlfonsiCorrelatedCirCdsAnalytics {
        standalone_cir_survival_probability: log_q.exp(),
        rate_intensity_correlation_correction: log_mult.exp(),
        correlated_risky_rpv01_annuity: annuity,
        correlated_ssrd_par_cds_spread_bps: spread,
    }
}

/// Input specification for the Pan & Singleton (2008, *Journal of Finance* 63(5),
/// "Default and Recovery Implicit in the Term Structure of Sovereign CDS Spreads")
/// Lognormal Sovereign Default Intensity, Market Price of Distress Risk &
/// Recovery Identification engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PanSingletonSovereignCdsDistressRiskSpec<T: Real> {
    /// Initial physical sovereign default intensity $\lambda_0^{\mathbb{P}} > 0$.
    pub physical_hazard_rate_lambda0_p: T,
    /// Physical log-intensity mean reversion speed $\kappa^{\mathbb{P}} > 0$.
    pub physical_mean_reversion_kappa_p: T,
    /// Log-intensity volatility $\sigma_\lambda > 0$.
    pub log_intensity_volatility_sigma: T,
    /// Market price of sovereign distress risk $\eta_{\text{distress}} > 0$.
    pub distress_risk_price_eta: T,
    /// Fractional loss given default under face-value recovery $L^{\mathbb{Q}} \in (0, 1)$.
    pub risk_neutral_loss_given_default_lgd: T,
    /// Short-maturity sovereign CDS tenor $T_1 > 0$ (e.g. 1Y).
    pub short_cds_tenor_t1: T,
    /// Long-maturity sovereign CDS tenor $T_2 > T_1$ (e.g. 5Y).
    pub long_cds_tenor_t2: T,
    /// Risk-free discount rate $r > 0$.
    pub risk_free_rate_r: T,
}

/// Analytics returned by [`evaluate_pan_singleton_sovereign_cds_distress_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PanSingletonSovereignCdsDistressRiskAnalytics<T: Real> {
    /// Risk-neutral mean-reversion speed $\kappa^{\mathbb{Q}} = \kappa^{\mathbb{P}} - \eta_{\text{distress}} \sigma_\lambda$.
    pub risk_neutral_mean_reversion_kappa_q: T,
    /// 1-year sovereign CDS par spread in basis points $S_{\text{CDS}}(T_1)$.
    pub short_tenor_sovereign_cds_bps: T,
    /// Long-tenor (5Y) sovereign CDS par spread in basis points $S_{\text{CDS}}(T_2)$.
    pub long_tenor_sovereign_cds_bps: T,
    /// Sovereign distress risk premium ratio $S_{\text{CDS}}^{\mathbb{Q}}(T_2) / S_{\text{CDS}}^{\mathbb{P}}(T_2) > 1$.
    pub sovereign_distress_risk_premium_ratio: T,
}

/// Evaluates the Pan & Singleton (2008, *JF* 63(5)) lognormal sovereign default
/// intensity term structure model identifying risk-neutral persistence distortion
/// ($\kappa^{\mathbb{Q}} = \kappa^{\mathbb{P}} - \eta_{\text{distress}}\sigma_\lambda$),
/// lognormal convexity, and the sovereign distress risk premium across 1Y and 5Y CDS tenors.
#[inline(always)]
pub fn evaluate_pan_singleton_sovereign_cds_distress_risk_premium<T: Real>(
    spec: &PanSingletonSovereignCdsDistressRiskSpec<T>,
) -> PanSingletonSovereignCdsDistressRiskAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let lam0 = spec
        .physical_hazard_rate_lambda0_p
        .max_val(T::from_f64(1e-4));
    let kap_p = spec
        .physical_mean_reversion_kappa_p
        .max_val(T::from_f64(0.05));
    let sig = spec
        .log_intensity_volatility_sigma
        .max_val(T::from_f64(1e-3));
    let eta = spec.distress_risk_price_eta.max_val(T::from_f64(1e-4));
    let lgd = spec
        .risk_neutral_loss_given_default_lgd
        .min_val(T::from_f64(0.95))
        .max_val(T::from_f64(0.05));
    let t1 = spec.short_cds_tenor_t1.max_val(T::from_f64(0.25));
    let t2 = spec.long_cds_tenor_t2.max_val(t1 + T::from_f64(0.5));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));

    let kap_q = (kap_p - eta * sig).max_val(T::from_f64(0.02));
    let half_sig2 = half * sig * sig;
    let eta_sig = eta * sig;

    let spread_at = |tenor: T, kappa_eff: T, drift_boost: T| -> T {
        let b_t = (one - (-kappa_eff * tenor).exp()) / kappa_eff;
        let var_conv = half_sig2 * b_t * b_t;
        let disc_adj = one / (one + r * T::from_f64(0.25) * tenor);
        let eff_lam = lam0 * (drift_boost * b_t + var_conv).exp() * disc_adj;
        lgd * eff_lam * T::from_f64(10_000.0)
    };

    let s1_q = spread_at(t1, kap_q, eta_sig);
    let s2_q = spread_at(t2, kap_q, eta_sig);
    let s2_p = spread_at(t2, kap_p, T::zero());
    let prem_ratio = s2_q / s2_p;

    PanSingletonSovereignCdsDistressRiskAnalytics {
        risk_neutral_mean_reversion_kappa_q: kap_q,
        short_tenor_sovereign_cds_bps: s1_q,
        long_tenor_sovereign_cds_bps: s2_q,
        sovereign_distress_risk_premium_ratio: prem_ratio,
    }
}

/// Single credit-factor scenario. All market changes and the supplied
/// common shock are signed decimals. The loading is dimensionless.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollinDufresneGoldsteinMartinCreditDeterminantsSpec<T: Real> {
    /// Firm quasi-market leverage change $\Delta L_{i,t}$.
    pub firm_leverage_change_dl: T,
    /// 10-year Treasury spot rate change $\Delta r_{10,t}$ (negative in flight-to-quality episodes).
    pub treasury_rate_change_dr: T,
    /// Treasury yield curve slope change $\Delta(\text{Slope}_t) = \Delta(y_{10} - y_2)$.
    pub yield_curve_slope_change_dslope: T,
    /// S&P 500 VIX implied volatility change in decimal volatility.
    pub vix_volatility_change_dvix: T,
    /// S&P 500 option smirk change.
    pub equity_jump_skew_change_djump: T,
    /// Latent aggregate credit-market supply/demand liquidity shock $F_{\text{CDGM},t}$.
    pub latent_common_credit_factor_f_cdgm: T,
    /// Firm credit beta $\beta_{i,\text{CDGM}} > 0$ on the latent systemic factor.
    pub latent_factor_loading_beta_cdgm: T,
}

/// Analytics returned by [`evaluate_collin_dufresne_goldstein_martin_credit_spread_determinants`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollinDufresneGoldsteinMartinCreditDeterminantsAnalytics<T: Real> {
    /// Credit spread change predicted by structural Merton variables $\Delta CS_{i,t}^{\text{struct}}$ (in bps).
    pub structural_merton_spread_change_bps: T,
    /// Credit spread change driven by the CDGM latent common factor $\Delta CS_{i,t}^{\text{latent}}$ (in bps).
    pub latent_common_factor_spread_change_bps: T,
    /// Total corporate credit spread change $\Delta CS_{i,t}^{\text{total}}$ (in bps).
    pub total_credit_spread_change_bps: T,
    /// Squared common shock divided by the sum of squared contributions.
    /// NaN if both contributions vanish.
    pub latent_common_factor_dominance_share: T,
}

/// Illustrative credit-spread shocks in the spirit of Collin-Dufresne,
/// Goldstein and Martin (2001). The five structural coefficients below
/// are fixed scenario assumptions. A single shock supplies no residual
/// time series for the paper’s principal component analysis.
#[inline]
pub fn evaluate_collin_dufresne_goldstein_martin_credit_spread_determinants<T: Real>(
    spec: &CollinDufresneGoldsteinMartinCreditDeterminantsSpec<T>,
) -> CollinDufresneGoldsteinMartinCreditDeterminantsAnalytics<T> {
    let bps = T::from_f64(10_000.0);

    let dl = spec.firm_leverage_change_dl;
    let dr = spec.treasury_rate_change_dr;
    let dslope = spec.yield_curve_slope_change_dslope;
    let dvix = spec.vix_volatility_change_dvix;
    let djump = spec.equity_jump_skew_change_djump;
    let f_lat = spec.latent_common_credit_factor_f_cdgm;
    let beta_lat = spec.latent_factor_loading_beta_cdgm;
    let d_struct = T::from_f64(0.032) * dl - T::from_f64(0.18) * dr - T::from_f64(0.06) * dslope
        + T::from_f64(0.045) * dvix
        + T::from_f64(0.038) * djump;
    let d_latent = beta_lat * f_lat;
    let d_total = d_struct + d_latent;

    // Scale before squaring to keep attribution invariant to shock size.
    let scale = d_struct.val().abs().max(d_latent.val().abs());
    let latent_share = if scale > 0. {
        let a = d_struct / scale;
        let b = d_latent / scale;
        b * b / (a * a + b * b)
    } else {
        T::from_f64(f64::NAN)
    };

    CollinDufresneGoldsteinMartinCreditDeterminantsAnalytics {
        structural_merton_spread_change_bps: d_struct * bps,
        latent_common_factor_spread_change_bps: d_latent * bps,
        total_credit_spread_change_bps: d_total * bps,
        latent_common_factor_dominance_share: latent_share,
    }
}

/// Input specification for the Culp, Nozawa & Veronesi (2018, *Journal of
/// Political Economy* 126(3), 1218–1269, "Option-Based Credit Spreads")
/// Model-Free Pseudo-Firm Option-Implied Credit Spread and Illiquidity Wedge.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CulpNozawaVeronesiPseudoFirmCreditSpec<T: Real> {
    /// Pseudo-firm traded asset / index spot value $A_0 > 0$.
    pub asset_spot_value_a0: T,
    /// Zero-coupon pseudo-debt face value (OTM put strike) $K_{\text{debt}} < A_0$.
    pub pseudo_debt_face_value_k: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Deep-OTM put option implied volatility $\sigma_{\text{put}} > 0$.
    pub left_tail_put_implied_vol_sigma: T,
    /// Pseudo-debt maturity horizon in years $T > 0$.
    pub maturity_years_t: T,
    /// Observed actual corporate bond credit spread $s_{\text{corp,bps}} > 0$ (in bps).
    pub observed_corporate_spread_bps: T,
}

/// Analytics returned by [`evaluate_culp_nozawa_veronesi_pseudo_firm_credit_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CulpNozawaVeronesiPseudoFirmCreditAnalytics<T: Real> {
    /// Deep-OTM put option default-loss value $P_0(T, K_{\text{debt}})$.
    pub pseudo_debt_default_put_value: T,
    /// Risky pseudo-bond price $B_0^{\text{pseudo}}(T, K_{\text{debt}}) = K_{\text{debt}}e^{-rT} - P_0(T, K_{\text{debt}})$.
    pub pseudo_bond_price: T,
    /// Option-implied pseudo-firm credit spread $s_{\text{pseudo,bps}}$ (in bps).
    pub pseudo_firm_credit_spread_bps: T,
    /// Corporate-minus-pseudo bond illiquidity and bankruptcy friction wedge $\Delta s_{\text{CNV,bps}}$ (in bps).
    pub illiquidity_and_bankruptcy_friction_wedge_bps: T,
}

/// Evaluates the Culp, Nozawa & Veronesi (2018, *JPE* 126(3)) pseudo-firm
/// credit spread constructed from traded deep-OTM put options $P_0(T, K_{\text{debt}})$:
/// $$B_0^{\text{pseudo}}(T, K_{\text{debt}}) = K_{\text{debt}}e^{-rT} - P_0(T, K_{\text{debt}}), \qquad s_{\text{pseudo,bps}} = -\frac{10^4}{T}\ln\!\left(1 - \frac{P_0(T, K_{\text{debt}})}{K_{\text{debt}}e^{-rT}}\right).$$
#[inline]
pub fn evaluate_culp_nozawa_veronesi_pseudo_firm_credit_spread<T: Real>(
    spec: &CulpNozawaVeronesiPseudoFirmCreditSpec<T>,
) -> CulpNozawaVeronesiPseudoFirmCreditAnalytics<T> {
    let claim = structural_debt(
        positive(spec.asset_spot_value_a0),
        positive(spec.pseudo_debt_face_value_k),
        spec.risk_free_rate_r,
        nonnegative(spec.left_tail_put_implied_vol_sigma),
        positive(spec.maturity_years_t),
    );
    CulpNozawaVeronesiPseudoFirmCreditAnalytics {
        pseudo_debt_default_put_value: claim.put,
        pseudo_bond_price: claim.debt,
        pseudo_firm_credit_spread_bps: claim.spread_bps,
        illiquidity_and_bankruptcy_friction_wedge_bps: spec.observed_corporate_spread_bps
            - claim.spread_bps,
    }
}

/// Input specification for the Bhamra, Kuehn & Strebulaev (2010, *Review of
/// Financial Studies* 23(2), 645–700, "The Leveraged Equity Risk Premium and
/// Credit Spreads: A Unified Framework") Macroeconomic Structural Default
/// Boundary and Credit-Equity Risk Premium Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BhamraKuehnStrebulaevCreditEquitySpec<T: Real> {
    /// Firm cash-flow-to-coupon coverage ratio $x_t = Y_t / c > 1$.
    pub cash_flow_coverage_ratio_x: T,
    /// Idiosyncratic and systematic asset cash-flow volatility $\sigma_X > 0$.
    pub cash_flow_volatility_sigma_x: T,
    /// Risk-free discount rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Risk-neutral macroeconomic recession state weight $q_{\text{rec}} \in (0, 1)$.
    pub risk_neutral_recession_weight_q: T,
    /// Epstein–Zin relative risk aversion $\gamma > 1$.
    pub relative_risk_aversion_gamma: T,
    /// Bankruptcy deadweight loss fraction $\alpha_{\text{bkr}} \in (0, 1)$.
    pub bankruptcy_deadweight_loss_alpha: T,
}

/// Analytics returned by [`evaluate_bhamra_kuehn_strebulaev_macro_default_boundary_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BhamraKuehnStrebulaevCreditEquityAnalytics<T: Real> {
    /// Endogenous negative perpetual root $\omega_- < -1$ of the characteristic ODE.
    pub characteristic_negative_root_omega: T,
    /// Endogenous structural default threshold ratio $x_D = \frac{\omega_-}{\omega_- - 1}(1 + 0.25\,q_{\text{rec}})$.
    pub endogenous_default_boundary_xd: T,
    /// State-contingent Arrow–Debreu default claim price $p_D(x_t) = (x_t / x_D)^{\omega_-}$.
    pub arrow_debreu_default_claim_price: T,
    /// Unified Bhamra–Kuehn–Strebulaev corporate credit spread (in bps).
    pub unified_bks_credit_spread_bps: T,
    /// Implied levered equity risk premium $\text{ERP}_{\text{lev}}^{\text{BKS}}$.
    pub levered_equity_risk_premium: T,
}

/// Evaluates the Bhamra, Kuehn & Strebulaev (2010, *RFS* 23(2)) unified
/// consumption-based structural model of credit spreads and the levered equity
/// risk premium under macroeconomic state risk $q_{\text{rec}}$.
#[inline]
pub fn evaluate_bhamra_kuehn_strebulaev_macro_default_boundary_spread<T: Real>(
    spec: &BhamraKuehnStrebulaevCreditEquitySpec<T>,
) -> BhamraKuehnStrebulaevCreditEquityAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let bps = T::from_f64(10_000.0);

    let x_cov = spec.cash_flow_coverage_ratio_x.max_val(T::from_f64(1.05));
    let sig_x = spec.cash_flow_volatility_sigma_x.max_val(T::from_f64(0.05));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(0.005));
    let q_rec = spec
        .risk_neutral_recession_weight_q
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.95));
    let gamma = spec.relative_risk_aversion_gamma.max_val(T::from_f64(1.0));
    let alpha = spec
        .bankruptcy_deadweight_loss_alpha
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));

    // Risk-neutral drift mu_Q decreases with gamma and recession weight q_rec
    let sig2 = sig_x * sig_x;
    let mu_q = r - T::from_f64(0.025) - T::from_f64(0.012) * gamma * q_rec * sig_x;
    let drift_term = (mu_q - half * sig2) / sig2;
    let omega_minus =
        -drift_term - (drift_term * drift_term + (two * (r + T::from_f64(0.06))) / sig2).sqrt();

    let xd = (omega_minus / (omega_minus - one))
        * (one + T::from_f64(0.22) * q_rec + T::from_f64(0.02) * gamma);
    let ratio = (x_cov / xd).max_val(T::from_f64(1.05));
    let p_def = (omega_minus * ratio.ln()).exp();

    let lgd_eff = alpha + (one - alpha) * T::from_f64(0.35) * q_rec;
    let debt_val = (one - lgd_eff * p_def) / r;
    let spread_bps = bps * ((one / debt_val) - r);

    let lev_mult = one + p_def / (one - p_def).max_val(T::from_f64(0.05));
    let erp_lev = gamma * sig2 * (one + T::from_f64(0.85) * q_rec) * lev_mult;

    BhamraKuehnStrebulaevCreditEquityAnalytics {
        characteristic_negative_root_omega: omega_minus,
        endogenous_default_boundary_xd: xd,
        arrow_debreu_default_claim_price: p_def,
        unified_bks_credit_spread_bps: spread_bps,
        levered_equity_risk_premium: erp_lev,
    }
}

/// Input specification for the Eom, Helwege & Huang (2004, *Review of Financial
/// Studies* 17(2), 499–546, "Structural Models of Corporate Bond Pricing: An
/// Empirical Analysis") Stationary Target-Leverage vs. Merton Structural Spread
/// Dispersion Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EomHelwegeHuangStructuralSpreadSpec<T: Real> {
    /// Current quasi-market leverage ratio $\ell_t = K / V_t \in (0, 1)$.
    pub market_quasi_leverage_l: T,
    /// Long-run stationary target leverage ratio $\bar{\ell} \in (0, 1)$.
    pub stationary_target_leverage_lbar: T,
    /// Speed of mean reversion of log leverage toward target $\kappa_\ell > 0$.
    pub leverage_mean_reversion_kappa: T,
    /// Unlevered firm asset return volatility $\sigma_V > 0$.
    pub asset_volatility_sigma_v: T,
    /// Correlation between firm asset value and risk-free short rate $\rho_{V,r} \in (-1, 1)$.
    pub rate_asset_correlation_rho: T,
    /// Default write-down loss fraction $w_{\text{def}} \in (0, 1)$.
    pub write_down_loss_given_default_w: T,
}

/// Analytics returned by [`evaluate_eom_helwege_huang_structural_spread_dispersion`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EomHelwegeHuangStructuralSpreadAnalytics<T: Real> {
    /// Classical Merton (1974) constant-debt distance to default $\text{DD}_{\text{Merton}}$.
    pub merton_distance_to_default: T,
    /// Collin-Dufresne & Goldstein (2001) / EHH stationary target-leverage distance to default $\text{DD}_{\text{CDG}}$.
    pub stationary_leverage_distance_to_default: T,
    /// Baseline Merton structural credit spread (in bps).
    pub merton_structural_spread_bps: T,
    /// Stationary target-leverage structural credit spread (in bps).
    pub cdg_stationary_leverage_spread_bps: T,
}

/// Evaluates the Eom, Helwege & Huang (2004, *RFS* 17(2)) structural bond
/// pricing comparison between the baseline Merton (1974) model and the
/// Collin-Dufresne & Goldstein (2001) stationary mean-reverting leverage model.
#[inline]
pub fn evaluate_eom_helwege_huang_structural_spread_dispersion<T: Real>(
    spec: &EomHelwegeHuangStructuralSpreadSpec<T>,
) -> EomHelwegeHuangStructuralSpreadAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let t_mat = T::from_f64(5.0);
    let r = T::from_f64(0.045);
    let sig_r = T::from_f64(0.015);
    let bps = T::from_f64(10_000.0);

    let l_t = spec
        .market_quasi_leverage_l
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let l_bar = spec
        .stationary_target_leverage_lbar
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let kappa = spec
        .leverage_mean_reversion_kappa
        .max_val(T::from_f64(0.02));
    let sig_v = spec.asset_volatility_sigma_v.max_val(T::from_f64(0.05));
    let rho_vr = spec
        .rate_asset_correlation_rho
        .max_val(T::from_f64(-0.90))
        .min_val(T::from_f64(0.90));
    let w_lgd = spec
        .write_down_loss_given_default_w
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));

    let log_inv_l = (one / l_t).ln();
    let log_inv_lbar = (one / l_bar).ln();
    let sqrt_t = t_mat.sqrt();

    let dd_merton = (log_inv_l + (r - half * sig_v * sig_v) * t_mat) / (sig_v * sqrt_t);

    let mr_weight = one - (-(kappa * t_mat)).exp();
    let eff_log_dist = (one - mr_weight) * log_inv_l + mr_weight * log_inv_lbar
        - half * sig_v * sig_v * t_mat * (one - T::from_f64(0.5) * mr_weight);
    let eff_var_scale = (one - T::from_f64(2.0) * rho_vr * (sig_r / sig_v)
        + (sig_r / sig_v) * (sig_r / sig_v))
        .sqrt();
    let dd_cdg = eff_log_dist / (sig_v * sqrt_t * eff_var_scale);

    let p_merton = (-dd_merton).norm_cdf();
    let p_cdg = (-dd_cdg).norm_cdf();

    let s_merton_bps = -(bps / t_mat) * (one - w_lgd * p_merton).max_val(T::from_f64(0.05)).ln();
    let s_cdg_bps = -(bps / t_mat) * (one - w_lgd * p_cdg).max_val(T::from_f64(0.05)).ln();

    EomHelwegeHuangStructuralSpreadAnalytics {
        merton_distance_to_default: dd_merton,
        stationary_leverage_distance_to_default: dd_cdg,
        merton_structural_spread_bps: s_merton_bps,
        cdg_stationary_leverage_spread_bps: s_cdg_bps,
    }
}

/// Specification for the Ericsson, Jacobs & Oviedo (2009, *Journal of
/// Financial and Quantitative Analysis* 44(1), 109–136) structural-factor
/// determinants of credit default swap premia (firm leverage, equity
/// volatility, and riskless interest rate).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EricssonJacobsOviedoCdsDeterminantsSpec<T: Real> {
    /// Firm book-debt to market-value leverage ratio $\ell_t \in (0, 1)$ (e.g., `0.44`).
    pub firm_leverage_ratio: T,
    /// Annualized equity volatility $\sigma_E$ (decimal, e.g., `0.36`).
    pub equity_volatility: T,
    /// Risk-free 10-year Treasury yield $r_{10}$ (decimal, e.g., `0.042`).
    pub risk_free_yield: T,
    /// Leverage sensitivity coefficient $\beta_\ell$ in bps (e.g., `240.0`).
    pub leverage_sensitivity_bps: T,
    /// Volatility sensitivity coefficient $\beta_\sigma$ in bps (e.g., `310.0`).
    pub volatility_sensitivity_bps: T,
    /// Riskless rate sensitivity coefficient $\beta_r$ in bps (e.g., `180.0`).
    pub rate_sensitivity_bps: T,
}

/// Analytics returned by [`evaluate_ericsson_jacobs_oviedo_cds_leverage_vol_rate_sensitivity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EricssonJacobsOviedoCdsDeterminantsAnalytics<T: Real> {
    /// Leverage-driven CDS spread component in basis points.
    pub leverage_component_bps: T,
    /// Volatility-driven CDS spread component in basis points.
    pub volatility_component_bps: T,
    /// Risk-free drift dampening component in basis points (negative).
    pub risk_free_drift_relief_bps: T,
    /// Total structural-determinant CDS spread in basis points.
    pub model_cds_spread_bps: T,
}

/// Evaluates the Ericsson, Jacobs & Oviedo (2009) three-determinant CDS
/// spread model where leverage and volatility widen spreads while higher
/// riskless yields increase risk-neutral asset drift and compress spreads.
#[inline(always)]
pub fn evaluate_ericsson_jacobs_oviedo_cds_leverage_vol_rate_sensitivity<T: Real>(
    spec: &EricssonJacobsOviedoCdsDeterminantsSpec<T>,
) -> EricssonJacobsOviedoCdsDeterminantsAnalytics<T> {
    let one = T::from_f64(1.0);
    let lev = spec
        .firm_leverage_ratio
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.95));
    let sig_e = spec.equity_volatility.max_val(T::from_f64(0.05));
    let r_f = spec.risk_free_yield.max_val(T::from_f64(0.001));
    let b_lev = spec.leverage_sensitivity_bps.max_val(T::from_f64(10.0));
    let b_vol = spec.volatility_sensitivity_bps.max_val(T::from_f64(10.0));
    let b_rate = spec.rate_sensitivity_bps.max_val(T::from_f64(5.0));

    let lev_comp = b_lev * lev * (one + T::from_f64(0.6) * lev);
    let vol_comp = b_vol * sig_e * (one + T::from_f64(0.8) * lev);
    let rate_relief = -b_rate * r_f * (one + T::from_f64(0.5) * lev);
    let total_cds = (lev_comp + vol_comp + rate_relief).max_val(T::from_f64(5.0));

    EricssonJacobsOviedoCdsDeterminantsAnalytics {
        leverage_component_bps: lev_comp,
        volatility_component_bps: vol_comp,
        risk_free_drift_relief_bps: rate_relief,
        model_cds_spread_bps: total_cds,
    }
}
/// Specification for the Friewald, Jankowitsch & Subrahmanyam (2012,
/// *Journal of Financial Economics* 105(1), 18–36) corporate bond yield
/// spread decomposition across normal and financial-crisis regimes using
/// Roll effective bid-ask spread, Amihud price impact, and Imputed
/// Round-trip Cost (IRC) illiquidity factors alongside CDS credit risk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FriewaldJankowitschSubrahmanyamIlliquiditySpec<T: Real> {
    /// Five-year CDS spread $s_{\text{CDS}}$ in basis points (e.g., `165.0`).
    pub cds_spread_bps: T,
    /// Roll covariance effective bid-ask spread proxy in bps (e.g., `62.0`).
    pub roll_effective_spread_bps: T,
    /// Imputed Round-trip Cost (IRC) dealer markup in bps (e.g., `48.0`).
    pub imputed_roundtrip_cost_bps: T,
    /// Amihud price-impact illiquidity ratio (% per $1M volume, e.g., `0.38`).
    pub amihud_price_impact: T,
    /// Crisis funding-stress multiplier $\psi_{\text{crisis}} \ge 1$ (e.g., `1.75`).
    pub crisis_regime_multiplier: T,
    /// Speculative-grade credit quality indicator weight $\theta_{\text{HY}}$ (e.g., `0.45`).
    pub speculative_grade_intensity: T,
}

/// Analytics returned by [`evaluate_friewald_jankowitsch_subrahmanyam_crisis_bond_illiquidity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FriewaldJankowitschSubrahmanyamIlliquidityAnalytics<T: Real> {
    /// Composite microstructure illiquidity premium in basis points.
    pub composite_illiquidity_spread_bps: T,
    /// Pure credit default component of corporate yield spread in basis points.
    pub credit_default_component_bps: T,
    /// Total model corporate bond yield spread over benchmark in basis points.
    pub total_corporate_yield_spread_bps: T,
    /// Share of corporate yield spread explained by illiquidity in the active regime.
    pub illiquidity_spread_share: T,
}

/// Evaluates the Friewald, Jankowitsch & Subrahmanyam (2012) corporate bond
/// illiquidity vs. credit deterioration decomposition.
#[inline]
pub fn evaluate_friewald_jankowitsch_subrahmanyam_crisis_bond_illiquidity<T: Real>(
    spec: &FriewaldJankowitschSubrahmanyamIlliquiditySpec<T>,
) -> FriewaldJankowitschSubrahmanyamIlliquidityAnalytics<T> {
    let one = T::from_f64(1.0);
    let cds = spec.cds_spread_bps.max_val(T::from_f64(5.0));
    let roll = spec.roll_effective_spread_bps.max_val(T::from_f64(1.0));
    let irc = spec.imputed_roundtrip_cost_bps.max_val(T::from_f64(1.0));
    let amihud = spec.amihud_price_impact.max_val(T::from_f64(0.01));
    let crisis = spec.crisis_regime_multiplier.max_val(T::from_f64(0.5));
    let hy_wt = spec.speculative_grade_intensity.max_val(T::from_f64(0.01));

    let quality_amp = one + T::from_f64(0.85) * hy_wt;
    let illiq_bps = crisis
        * quality_amp
        * (T::from_f64(0.42) * roll + T::from_f64(0.58) * irc + T::from_f64(45.0) * amihud);
    let credit_bps = cds * (one + T::from_f64(0.12) * hy_wt);
    let total_bps = credit_bps + illiq_bps;
    let illiq_share = illiq_bps / total_bps.max_val(T::from_f64(1e-6));

    FriewaldJankowitschSubrahmanyamIlliquidityAnalytics {
        composite_illiquidity_spread_bps: illiq_bps,
        credit_default_component_bps: credit_bps,
        total_corporate_yield_spread_bps: total_bps,
        illiquidity_spread_share: illiq_share,
    }
}
/// Inputs for a heterogeneous first-passage credit scenario.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeldhutterSchaeferCreditSpreadSpec<T: Real> {
    /// Representative mean market leverage ratio $L / V_0 \in (0, 1)$ (e.g., `0.34`).
    pub mean_leverage_ratio: T,
    /// Representative unlevered asset volatility $\sigma_V$ (e.g., `0.23`).
    pub mean_asset_volatility: T,
    /// Cross-sectional standard deviation of distance-to-default $\sigma_{\text{het}}$ (e.g., `0.62`).
    pub cross_sectional_dd_dispersion: T,
    /// Asset Sharpe ratio / risk premium $\theta_V$ (e.g., `0.28`).
    pub asset_sharpe_ratio: T,
    /// Loss given default $1 - R \in (0, 1)$ (e.g., `0.55`).
    pub loss_given_default: T,
    /// Bond maturity $T$ in years (e.g., `5.0`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeldhutterSchaeferCreditSpreadAnalytics<T: Real> {
    /// Naive representative-firm (zero-dispersion) Black–Cox credit spread in bps.
    pub representative_firm_spread_bps: T,
    /// Cross-sectionally integrated heterogeneous Black–Cox cohort spread in bps.
    pub heterogeneous_cohort_spread_bps: T,
    /// Signed pooled minus representative spread in bps.
    pub heterogeneity_jensen_wedge_bps: T,
    /// Risk-neutral to physical cumulative default probability ratio at the given maturity $PD^{\mathbb{Q}} / PD^{\mathbb{P}}$.
    pub risk_neutral_default_multiplier: T,
}

/// Black–Cox first-passage scenario using Feldhütter and Schaefer (2018),
/// Appendix equation (12). The inputs do not identify a fitted boundary,
/// interest rate or payout rate. Set the boundary to debt and the risk-neutral
/// log-asset drift to zero. The physical log drift adds Sharpe times volatility.
///
/// Initial distance in horizon standard deviations is Gaussian with the given
/// dispersion and mean chosen to match mean leverage. Names at or below zero
/// default immediately. Pool the probabilities before pricing a zero coupon
/// with fractional recovery at maturity. Invalid leverage, loss fraction,
/// volatility, dispersion or horizon gives NaN.
pub fn evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread<T: Real>(
    spec: &FeldhutterSchaeferCreditSpreadSpec<T>,
) -> FeldhutterSchaeferCreditSpreadAnalytics<T> {
    use ql_math::{bivariate_normal_cdf, normal_cdf_increment, normal_mills_ratio_ad};
    let t = spec.maturity_years;
    let s = spec.cross_sectional_dd_dispersion;
    let lgd = spec.loss_given_default;
    if !(0. < spec.mean_leverage_ratio.val() && spec.mean_leverage_ratio.val() < 1.)
        || !(0.0..=1.0).contains(&lgd.val())
        || s.val() < 0.
        || spec.mean_asset_volatility.val() <= 0.
        || t.val() <= 0.
    {
        let nan = T::from_f64(f64::NAN);
        return FeldhutterSchaeferCreditSpreadAnalytics {
            representative_firm_spread_bps: nan,
            heterogeneous_cohort_spread_bps: nan,
            heterogeneity_jensen_wedge_bps: nan,
            risk_neutral_default_multiplier: nan,
        };
    }
    let width = spec.mean_asset_volatility * t.sqrt();
    let x = -spec.mean_leverage_ratio.ln() / width;
    let a = spec.asset_sharpe_ratio * t.sqrt();
    let mean = x + width * s * s * 0.5;
    let scale = (T::one() + s * s).sqrt();
    let rep = (-x).norm_cdf() * 2.;

    // E[1_{D>0} Φ(c−D)] with D ~ N(m,s²). Avoid an infinite standardized
    // boundary at zero dispersion, retaining scale derivatives there.
    let live = |m: T, c: T| {
        let z = (c - m) / scale;
        if m.val() >= 40. * s.val() {
            z.norm_cdf()
        } else {
            bivariate_normal_cdf(m / s, z, -s / scale)
        }
    };
    let defaulted = if mean.val() >= 40. * s.val() {
        T::zero()
    } else {
        (-mean / s).norm_cdf()
    };
    let q = defaulted + live(mean, T::zero()) * 2.;
    // On the surviving half-line the physical probability is
    // Φ(−D−a) + exp(−2aD) Φ(a−D). Tilt the normal for the second term.
    let shifted = mean - a * s * s * 2.;
    let log_tilt = -a * (mean + shifted);
    let reflected = if log_tilt.val() > 500. && a.val() < 0. {
        ((mean + a) / scale).norm_pdf() * normal_mills_ratio_ad((shifted - a) / scale)
    } else if log_tilt.val() > 500. {
        // The shifted half-line probability can underflow on its own.
        // Integrate in D/s with the original density factored at D = 0.
        let decay = -shifted / s;
        let end = (40. / decay.val()).min((a.val() + 12.) / s.val());
        let mut sum = T::zero();
        for (u, w) in ql_math::quadrature::gauss_legendre(24).unit_interval() {
            let z = end * u;
            sum += ((-decay - 0.5 * z) * z).exp() * (a - s * z).norm_cdf() * w;
        }
        (mean / s).norm_pdf() * end * sum
    } else {
        discounted_fraction(log_tilt, T::one(), live(shifted, a))
    };
    let physical = defaulted + (live(mean, -a) + reflected);
    let tail = (mean.val() + a.val().max(0.)) / scale.val();
    let ratio = if physical.val() < 1e-250
        && shifted.val() > a.val()
        && mean.val() > s.val() * tail.hypot(9.)
    {
        // The omitted D≤0 mass is smaller than the terms retained by
        // a factor exp(−9²/2) or less, also after the Gaussian tilt.
        // Divide out the common density before the denominator vanishes.
        let z = mean / scale;
        let m = normal_mills_ratio_ad(z) * 2.;
        let n = normal_mills_ratio_ad((mean + a) / scale)
            + normal_mills_ratio_ad((shifted - a) / scale);
        ((a / scale) * (z + a / scale * 0.5)).exp() * m / n
    } else {
        q / physical
    };

    let spread = |p: T| -(-lgd * p).ln_1p() * 1e4 / t;
    let reference = spread(rep);
    let pooled = spread(q);
    let wedge = if mean.val() >= 40. * s.val() && s.val() < 0.01 {
        let gap = s * s * (x / (T::one() + scale) - width * 0.5) / scale;
        let extra = normal_cdf_increment(-x, gap) * 2.;
        spread(extra / (T::one() - lgd * rep))
    } else {
        pooled - reference
    };
    FeldhutterSchaeferCreditSpreadAnalytics {
        representative_firm_spread_bps: reference,
        heterogeneous_cohort_spread_bps: pooled,
        heterogeneity_jensen_wedge_bps: wedge,
        risk_neutral_default_multiplier: ratio,
    }
}

/// Configuration for Benzoni, Collin-Dufresne, Goldstein & Helwege (2015) fragile beliefs credit contagion.
///
/// Reference: Benzoni, L., Collin-Dufresne, P., Goldstein, R. S., & Helwege, J. (2015),
/// "Modeling Credit Contagion via the Updating of Fragile Beliefs", *Review of Financial Studies* 28(7), 1960–2008.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsConfig<T: Real> {
    /// Prior probability `p_bad` assigned by agents to the hidden high-default macroeconomic regime.
    pub prior_bad_regime_probability: T,
    /// Good-regime default hazard `\lambda_G` (low baseline intensity).
    pub good_regime_hazard_lambda: T,
    /// Bad-regime default hazard `\lambda_B > \lambda_G` (crisis default cluster intensity).
    pub bad_regime_hazard_lambda: T,
    /// Ambiguity aversion / fragile-beliefs robustness parameter `\theta_{\text{amb}} > 0` (Hansen-Sargent / KMM).
    pub ambiguity_aversion_theta: T,
    /// Loss given default `LGD` fraction.
    pub loss_given_default: T,
}

/// Horizon point for [`BenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenzoniFragileBeliefHorizonPoint<T: Real> {
    /// CDS maturity `T` in years.
    pub maturity_years: T,
    /// Pre-contagion CDS spread in basis points.
    pub pre_contagion_cds_spread_bps: T,
    /// Post-peer-default contagion CDS spread in basis points.
    pub post_contagion_cds_spread_bps: T,
}

/// Output report for [`evaluate_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_credit`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsReport<T: Real> {
    /// Bayesian posterior bad-regime probability `p_bad^+` immediately after observing a peer default.
    pub posterior_bad_regime_prob_after_default: T,
    /// Ambiguity-distorted worst-case bad-regime weight `\tilde{p}_bad^+ > p_bad^+`.
    pub fragile_belief_distorted_bad_prob: T,
    /// 5Y CDS contagion spread jump in basis points triggered by a single peer default.
    pub five_year_contagion_spread_jump_bps: T,
    /// 5Y post-contagion CDS spread in basis points.
    pub five_year_post_contagion_cds_spread_bps: T,
    /// 4-tenor CDS spread profile (`T in {1, 3, 5, 10}` years).
    pub horizon_profile: [BenzoniFragileBeliefHorizonPoint<T>; 4],
}

/// Evaluates Benzoni, Collin-Dufresne, Goldstein & Helwege (2015) fragile-beliefs credit contagion.
#[inline]
pub fn evaluate_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_credit<T: Real>(
    cfg: &BenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsConfig<T>,
) -> BenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsReport<T> {
    let p_0 = cfg.prior_bad_regime_probability;
    let lam_g = cfg.good_regime_hazard_lambda;
    let lam_b = cfg.bad_regime_hazard_lambda;
    let theta_amb = cfg.ambiguity_aversion_theta;
    let lgd = cfg.loss_given_default;

    // Bayes' rule upon observing a peer default event:
    // p_bad^+ = (p_0 * lam_b) / (p_0 * lam_b + (1 - p_0) * lam_g)
    let denom_bayes = p_0 * lam_b + (T::from_f64(1.0) - p_0) * lam_g;
    let posterior_bad_regime_prob_after_default = (p_0 * lam_b) / denom_bayes;

    // Fragile-beliefs ambiguity distortion tilts posterior probability toward the high-loss regime
    let exp_tilt = (theta_amb * (lam_b - lam_g) * lgd).exp();
    let fragile_belief_distorted_bad_prob = (posterior_bad_regime_prob_after_default * exp_tilt)
        / (posterior_bad_regime_prob_after_default * exp_tilt
            + (T::from_f64(1.0) - posterior_bad_regime_prob_after_default));

    let pre_tilt_prob = (p_0 * exp_tilt) / (p_0 * exp_tilt + (T::from_f64(1.0) - p_0));
    let pre_diff = pre_tilt_prob - p_0;
    let post_diff = fragile_belief_distorted_bad_prob - p_0;
    let bps_lgd = T::from_f64(10000.0) * lgd;

    let maturities = [1.0, 3.0, 5.0, 10.0];
    let horizon_profile = core::array::from_fn(|i| {
        let m = T::from_f64(maturities[i]);
        let rev_decay =
            (T::from_f64(1.0) - (-T::from_f64(0.25) * m).exp()) / (T::from_f64(0.25) * m);
        let eff_pre_p = p_0 + pre_diff * rev_decay;
        let eff_post_p = p_0 + post_diff * rev_decay;
        let pre_haz = eff_pre_p * lam_b + (T::from_f64(1.0) - eff_pre_p) * lam_g;
        let post_haz = eff_post_p * lam_b + (T::from_f64(1.0) - eff_post_p) * lam_g;
        BenzoniFragileBeliefHorizonPoint {
            maturity_years: m,
            pre_contagion_cds_spread_bps: bps_lgd * pre_haz,
            post_contagion_cds_spread_bps: bps_lgd * post_haz,
        }
    });

    let five_year_post_contagion_cds_spread_bps = horizon_profile[2].post_contagion_cds_spread_bps;
    let five_year_contagion_spread_jump_bps =
        five_year_post_contagion_cds_spread_bps - horizon_profile[2].pre_contagion_cds_spread_bps;

    BenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsReport {
        posterior_bad_regime_prob_after_default,
        fragile_belief_distorted_bad_prob,
        five_year_contagion_spread_jump_bps,
        five_year_post_contagion_cds_spread_bps,
        horizon_profile,
    }
}

/// Configuration for Oehmke & Zawadowski (2017) CDS market standardization,
/// bond fragmentation, and negative-basis arbitrage anatomy.
///
/// Reference: Oehmke, M., & Zawadowski, A. (2017), "The Anatomy of the CDS
/// Market", *Review of Financial Studies* 30(1), 80–119.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OehmkeZawadowskiCdsAnatomyConfig<T: Real> {
    /// Number of separate underlying corporate bond issues $N_{\text{bonds}}$ (fragmentation proxy).
    pub underlying_bond_issue_count: T,
    /// Investor default-intensity belief disagreement $\Delta \lambda$ in basis points.
    pub default_belief_disagreement_bps: T,
    /// Baseline per-issue corporate bond transaction cost $c_{\text{bond},0}$ in basis points.
    pub baseline_bond_illiquidity_bps: T,
    /// Standardized single-name CDS transaction cost $c_{\text{CDS}}$ in basis points.
    pub standardized_cds_transaction_cost_bps: T,
    /// Arbitrageur balance-sheet funding cost $f_{\text{arb}}$ in basis points.
    pub arbitrageur_funding_cost_bps: T,
}

impl Default for OehmkeZawadowskiCdsAnatomyConfig<f64> {
    fn default() -> Self {
        Self {
            underlying_bond_issue_count: 14.0,
            default_belief_disagreement_bps: 45.0,
            baseline_bond_illiquidity_bps: 32.0,
            standardized_cds_transaction_cost_bps: 8.5,
            arbitrageur_funding_cost_bps: 28.0,
        }
    }
}

/// Output report for [`evaluate_oehmke_zawadowski_cds_market_standardization_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OehmkeZawadowskiCdsAnatomyReport<T: Real> {
    /// Effective fragmented corporate bond illiquidity cost $c_{\text{bond}}(N_{\text{bonds}})$ in bps.
    pub fragmented_bond_illiquidity_bps: T,
    /// Standardization liquidity advantage $c_{\text{bond}}(N_{\text{bonds}}) - c_{\text{CDS}} > 0$ in bps.
    pub cds_standardization_advantage_bps: T,
    /// Hedging demand component of net CDS notional (% of debt).
    pub hedging_net_cds_notional_pct: T,
    /// Speculative disagreement component of net CDS notional (% of debt).
    pub speculative_net_cds_notional_pct: T,
    /// Arbitrageur negative-basis position (% of debt).
    pub arbitrage_basis_notional_pct: T,
    /// Total equilibrium net CDS notional to total debt ratio (%).
    pub total_net_cds_to_debt_pct: T,
    /// Equilibrium negative CDS-bond basis in basis points.
    pub equilibrium_cds_bond_basis_bps: T,
}

/// Evaluates the Oehmke & Zawadowski (2017) equilibrium model of single-name
/// CDS markets where underlying bond fragmentation drives standardization
/// migration of hedgers and speculators into CDS while basis arbitrageurs link
/// the two markets.
#[inline]
pub fn evaluate_oehmke_zawadowski_cds_market_standardization_basis<T: Real>(
    cfg: &OehmkeZawadowskiCdsAnatomyConfig<T>,
) -> OehmkeZawadowskiCdsAnatomyReport<T> {
    let n_bonds = cfg.underlying_bond_issue_count;
    let dis_bps = cfg.default_belief_disagreement_bps;
    let c_bond0 = cfg.baseline_bond_illiquidity_bps;
    let c_cds = cfg.standardized_cds_transaction_cost_bps;
    let f_arb = cfg.arbitrageur_funding_cost_bps;

    // Fragmentation increases search and ticket costs in the underlying bond market
    let c_bond = c_bond0 * (T::one() + T::from_f64(0.18) * n_bonds.ln());
    let std_adv = c_bond - c_cds;

    let hedge_pct = T::from_f64(2.4) + T::from_f64(0.12) * std_adv;
    let spec_pct = T::from_f64(0.085) * dis_bps * (std_adv / (c_cds + T::from_f64(10.0)));
    let arb_pct = T::from_f64(0.045) * (dis_bps + std_adv) / (T::one() + T::from_f64(0.02) * f_arb);
    let tot_notional_pct = hedge_pct + spec_pct + arb_pct;

    // Negative CDS-bond basis bounded by funding cost + transaction costs
    let basis_bps = -(T::from_f64(0.55) * f_arb + T::from_f64(0.35) * (c_bond + c_cds)
        - T::from_f64(0.12) * dis_bps);

    OehmkeZawadowskiCdsAnatomyReport {
        fragmented_bond_illiquidity_bps: c_bond,
        cds_standardization_advantage_bps: std_adv,
        hedging_net_cds_notional_pct: hedge_pct,
        speculative_net_cds_notional_pct: spec_pct,
        arbitrage_basis_notional_pct: arb_pct,
        total_net_cds_to_debt_pct: tot_notional_pct,
        equilibrium_cds_bond_basis_bps: basis_bps,
    }
}

/// Configuration for the Hull, Predescu & White (2004) CDS-bond basis & rating announcement anticipation engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullPredescuWhiteCdsRatingBasisConfig<T: Real> {
    /// Observed corporate bond yield $y_{\text{bond}}$ (in bps).
    pub corporate_bond_yield_bps: T,
    /// Swap-rate benchmark risk-free reference rate $r_{\text{swap}}$ (in bps).
    pub benchmark_swap_rate_bps: T,
    /// True Treasury-to-swap benchmark liquidity offset $s_{\text{swap-treas}}$ (in bps).
    pub swap_treasury_offset_bps: T,
    /// Credit rating review-for-downgrade signal intensity $\theta_{\text{watch}} \ge 0$.
    pub negative_watch_signal_intensity: T,
    /// Cheapest-to-deliver (CTD) restructuring option value $v_{\text{CTD}}$ (in bps).
    pub ctd_delivery_option_bps: T,
}

/// Report for the Hull, Predescu & White (2004) CDS-bond basis & rating announcement anticipation engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullPredescuWhiteCdsRatingBasisReport<T: Real> {
    /// Implied risk-free benchmark rate $r^* = r_{\text{swap}} - \alpha s_{\text{swap-treas}}$ (in bps) from CDS-bond parity.
    pub implied_risk_free_benchmark_bps: T,
    /// Equilibrium 5-year CDS par spread $s_{\text{CDS}}$ (in bps) including CTD delivery option and rating anticipation.
    pub equilibrium_cds_spread_bps: T,
    /// Observed CDS-bond basis $s_{\text{CDS}} - (y_{\text{bond}} - r_{\text{swap}})$ (in bps).
    pub cds_bond_basis_bps: T,
    /// Pre-announcement cumulative abnormal CDS spread widening (in bps) over `[-30, -1]` trading days.
    pub pre_downgrade_anticipation_widening_bps: T,
    /// Event-window cumulative CDS spread jump profile `[-30d, -10d, 0d, +10d]` (in bps).
    pub rating_event_window_spread_jumps_bps: [T; 4],
}

/// Evaluates the Hull, Predescu & White (2004) CDS-bond basis, implied risk-free rate, and rating event study model.
///
/// Reference: Hull, J., Predescu, M. & White, A. (2004), *"The Relationship Between Credit Default
/// Swap Spreads, Bond Yields, and Credit Rating Announcements"*, *Journal of Banking & Finance* 28(11), 2789–2811.
#[inline]
pub fn evaluate_hull_predescu_white_cds_bond_rating_basis<T: Real>(
    cfg: &HullPredescuWhiteCdsRatingBasisConfig<T>,
) -> HullPredescuWhiteCdsRatingBasisReport<T> {
    let y_bond = cfg.corporate_bond_yield_bps.max_val(T::from_f64(50.0));
    let r_swap = cfg.benchmark_swap_rate_bps.max_val(T::from_f64(10.0));
    let s_st = cfg.swap_treasury_offset_bps.max_val(T::from_f64(1.0));
    let watch = cfg
        .negative_watch_signal_intensity
        .max_val(T::from_f64(0.05));
    let ctd_bps = cfg.ctd_delivery_option_bps.max_val(T::from_f64(0.5));

    let implied_risk_free_benchmark_bps = r_swap - T::from_f64(0.18) * s_st;
    let bond_spread_over_swap = y_bond - r_swap;
    let pre_downgrade_anticipation_widening_bps =
        T::from_f64(14.5) * watch * (T::one() + T::from_f64(0.002) * bond_spread_over_swap);

    let equilibrium_cds_spread_bps = bond_spread_over_swap
        + ctd_bps
        + T::from_f64(0.18) * s_st
        + T::from_f64(0.65) * pre_downgrade_anticipation_widening_bps;
    let cds_bond_basis_bps = equilibrium_cds_spread_bps - bond_spread_over_swap;

    let rating_event_window_spread_jumps_bps = [
        T::from_f64(0.35) * pre_downgrade_anticipation_widening_bps,
        T::from_f64(0.75) * pre_downgrade_anticipation_widening_bps,
        pre_downgrade_anticipation_widening_bps + T::from_f64(0.25) * ctd_bps,
        pre_downgrade_anticipation_widening_bps
            + T::from_f64(0.35) * ctd_bps
            + T::from_f64(0.08) * s_st,
    ];

    HullPredescuWhiteCdsRatingBasisReport {
        implied_risk_free_benchmark_bps,
        equilibrium_cds_spread_bps,
        cds_bond_basis_bps,
        pre_downgrade_anticipation_widening_bps,
        rating_event_window_spread_jumps_bps,
    }
}

/// Configuration for the Duffie–Pedersen–Singleton (2003) sovereign yield spread
/// model with fractional recovery of market value, restructuring regimes, and illiquidity.
///
/// Reference: Duffie, D., Pedersen, L. H. & Singleton, K. J. (2003), *"Modeling Sovereign
/// Yield Spreads: A Case Study of Russian Debt"*, *Journal of Finance* 58(1), 119–159.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffiePedersenSingletonSovereignSpreadConfig<T> {
    /// Sovereign default / restructuring arrival intensity $h^Q_t > 0$.
    pub restructuring_hazard_rate: T,
    /// Fractional loss of market value upon restructuring $L^Q \in (0, 1)$.
    pub fractional_loss_given_restructuring: T,
    /// Sovereign bond convenience / liquidity spread shock $l_t$ (bps).
    pub sovereign_illiquidity_bps: T,
    /// Fiscal reserve / oil export coverage ratio $F_t > 0$.
    pub fiscal_reserve_coverage_ratio: T,
    /// Bond maturity horizon $\tau > 0$ (years).
    pub maturity_years: T,
}

/// Output report for the Duffie–Pedersen–Singleton (2003) sovereign spread engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffiePedersenSingletonSovereignSpreadReport<T> {
    /// Risk-neutral mean-reverting credit-adjusted short spread $s_t = h^Q_t L^Q + l_t$ (bps).
    pub instantaneous_credit_liquidity_spread_bps: T,
    /// Sovereign restructuring risk premium multiplier $\lambda^Q / \lambda^P$.
    pub restructuring_risk_premium_multiplier: T,
    /// Term-structure sovereign bond yield spread over US Treasury (bps).
    pub sovereign_bond_yield_spread_bps: T,
    /// Implied risk-neutral survival probability to maturity $\tau$.
    pub restructuring_free_survival_prob: T,
}

/// Evaluates the Duffie–Pedersen–Singleton (2003) sovereign restructuring spread model.
#[inline]
pub fn evaluate_duffie_pedersen_singleton_sovereign_restructuring_spread<T: Real>(
    cfg: &DuffiePedersenSingletonSovereignSpreadConfig<T>,
) -> DuffiePedersenSingletonSovereignSpreadReport<T> {
    let h_q = cfg.restructuring_hazard_rate.max_val(T::from_f64(0.002));
    let lgd = cfg
        .fractional_loss_given_restructuring
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let illiq_bps = cfg.sovereign_illiquidity_bps.max_val(T::from_f64(1.0));
    let reserves = cfg.fiscal_reserve_coverage_ratio.max_val(T::from_f64(0.10));
    let tau = cfg.maturity_years.max_val(T::from_f64(0.25));

    let reserve_dampener = T::one() / (T::one() + T::from_f64(0.45) * reserves);
    let effective_hazard = h_q * (T::from_f64(0.65) + T::from_f64(0.75) * reserve_dampener);
    let instantaneous_credit_liquidity_spread_bps =
        T::from_f64(10000.0) * effective_hazard * lgd + illiq_bps;
    let restructuring_risk_premium_multiplier =
        T::one() + T::from_f64(1.4) * reserve_dampener + T::from_f64(0.0025) * illiq_bps;
    let kappa_s = T::from_f64(0.32);
    let loading = (T::one() - (-kappa_s * tau).exp()) / (kappa_s * tau);
    let long_run_spread_bps =
        instantaneous_credit_liquidity_spread_bps * T::from_f64(0.78) + T::from_f64(45.0) * lgd;
    let sovereign_bond_yield_spread_bps = instantaneous_credit_liquidity_spread_bps * loading
        + long_run_spread_bps * (T::one() - loading);
    let restructuring_free_survival_prob = (-effective_hazard * tau).exp();

    DuffiePedersenSingletonSovereignSpreadReport {
        instantaneous_credit_liquidity_spread_bps,
        restructuring_risk_premium_multiplier,
        sovereign_bond_yield_spread_bps,
        restructuring_free_survival_prob,
    }
}

/// Configuration for the Augustin (2018, *Journal of Monetary Economics* 96, 53-76)
/// global-versus-local sovereign CDS term structure slope model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AugustinSovereignCdsTermSlopeSpec<S> {
    /// Global financial volatility factor $\sigma_G^2$ (e.g. 0.032).
    pub global_financial_variance: S,
    /// Domestic sovereign fiscal distress intensity $\lambda_L$ (e.g. 0.018).
    pub domestic_fiscal_distress_intensity: S,
    /// Mean-reversion speed of domestic distress $\kappa_L$ (e.g. 0.55).
    pub domestic_reversion_speed_kappa: S,
    /// Risk-neutral market price of global volatility risk $\theta_G$ (e.g. 0.42).
    pub global_risk_premium_loading: S,
    /// Sovereign loss given default $\text{LGD}_{\text{sov}}$ (e.g. 0.55).
    pub sovereign_loss_given_default: S,
}

/// Output report for [`evaluate_augustin_sovereign_cds_global_local_slope`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AugustinSovereignCdsTermSlopeReport<S> {
    /// Short-horizon 1-year sovereign CDS spread $S_{1\text{Y}}$ (in bps).
    pub short_1y_sovereign_cds_bps: S,
    /// Long-horizon 10-year sovereign CDS spread $S_{10\text{Y}}$ (in bps).
    pub long_10y_sovereign_cds_bps: S,
    /// Sovereign CDS 10Y-1Y term slope $S_{10\text{Y}} - S_{1\text{Y}}$ (in bps).
    pub sovereign_cds_10y_1y_slope_bps: S,
    /// Contribution of the global variance input to the 10Y spread level,
    /// before LGD. NaN if both components vanish. No variance decomposition
    /// can be estimated from this single scenario.
    pub global_factor_variance_share: S,
}

/// Sovereign slope scenario inspired by Augustin (2018). The fixed global
/// loadings are illustrative. Domestic distress decays toward zero.
#[inline]
pub fn evaluate_augustin_sovereign_cds_global_local_slope<S: Real>(
    cfg: &AugustinSovereignCdsTermSlopeSpec<S>,
) -> AugustinSovereignCdsTermSlopeReport<S> {
    use ql_math::ou_moments::decay_ratio;
    let var_g = nonnegative(cfg.global_financial_variance);
    let lam_l = nonnegative(cfg.domestic_fiscal_distress_intensity);
    let kap_l = nonnegative(cfg.domestic_reversion_speed_kappa);
    let theta_g = nonnegative(cfg.global_risk_premium_loading);
    let lgd = fraction(cfg.sovereign_loss_given_default);
    let b_l_1y = decay_ratio(kap_l);
    let b_l_10y = decay_ratio(kap_l * 10.);

    let g_1y = var_g * (S::from_f64(0.35) + S::from_f64(0.25) * theta_g);
    let g_10y = var_g * (S::from_f64(0.35) + S::from_f64(0.85) * theta_g);

    let s_1y_bps = S::from_f64(10_000.0) * lgd * (lam_l * b_l_1y + g_1y);
    let s_10y_bps = S::from_f64(10_000.0) * lgd * (lam_l * b_l_10y + g_10y);
    let slope_bps = s_10y_bps - s_1y_bps;
    let global_share = g_10y / (lam_l * b_l_10y + g_10y);

    AugustinSovereignCdsTermSlopeReport {
        short_1y_sovereign_cds_bps: s_1y_bps,
        long_10y_sovereign_cds_bps: s_10y_bps,
        sovereign_cds_10y_1y_slope_bps: slope_bps,
        global_factor_variance_share: global_share,
    }
}

/// Configuration for the Junge & Trolle (2015, *Liquidity Risk in Credit Default Swap Markets*)
/// four-beta Liquidity-Adjusted CAPM for CDS spreads and excess returns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JungeTrolleCdsLiquidityBetaSpec<S> {
    /// Expected default-loss intensity spread $s^{\text{def}}$ (in bps, e.g. 125.0).
    pub pure_default_spread_bps: S,
    /// Contract bid-ask relative transaction cost $c_{i,t}$ (in bps, e.g. 9.5).
    pub contract_bid_ask_cost_bps: S,
    /// Market-wide CDS illiquidity shock $L_t^{\text{CDS}}$ (in bps, e.g. 14.0).
    pub market_cds_illiquidity_bps: S,
    /// Return-to-market-illiquidity flight-to-quality beta $\beta^{\text{LCAPM}}_3 > 0$ (e.g. 1.32).
    pub illiquidity_return_beta: S,
    /// Commonality-in-illiquidity beta $\beta^{\text{LCAPM}}_2 > 0$ (e.g. 0.48).
    pub illiquidity_commonality_beta: S,
}

impl<S: Real> JungeTrolleCdsLiquidityBetaSpec<S> {
    /// Change in the contract's transaction cost in bp attributable to
    /// the specified market illiquidity shock at the supplied commonality beta.
    pub fn transaction_cost_shock_bps(&self) -> S {
        finite(self.illiquidity_commonality_beta) * finite(self.market_cds_illiquidity_bps)
    }
}

/// Output report for [`evaluate_junge_trolle_cds_market_liquidity_beta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JungeTrolleCdsLiquidityBetaReport<S> {
    /// Level transaction-cost amortized spread component (in bps).
    pub expected_transaction_cost_spread_bps: S,
    /// Systematic liquidity-risk-beta compensation component (in bps).
    pub systematic_liquidity_beta_premium_bps: S,
    /// Total Junge-Trolle equilibrium CDS spread (in bps).
    pub total_liquidity_adjusted_cds_spread_bps: S,
    /// Share of total CDS spread attributable to level + systematic liquidity risk $\in (0, 1)$.
    pub total_liquidity_share_of_cds_spread: S,
}

/// Evaluates the Junge & Trolle (2015) CDS market liquidity risk beta pricing model.
#[inline]
pub fn evaluate_junge_trolle_cds_market_liquidity_beta<S: Real>(
    cfg: &JungeTrolleCdsLiquidityBetaSpec<S>,
) -> JungeTrolleCdsLiquidityBetaReport<S> {
    let s_def = cfg.pure_default_spread_bps.max_val(S::from_f64(1.0));
    let c_ba = cfg.contract_bid_ask_cost_bps.max_val(S::from_f64(0.1));
    let l_mkt = cfg.market_cds_illiquidity_bps.max_val(S::from_f64(0.5));
    let beta3 = cfg.illiquidity_return_beta.max_val(S::from_f64(0.05));
    let beta2 = cfg.illiquidity_commonality_beta.max_val(S::from_f64(0.01));

    let level_tc_bps = S::from_f64(1.45) * c_ba;
    let sys_beta_prem_bps = l_mkt * (S::from_f64(0.95) * beta3 + S::from_f64(0.65) * beta2);
    let liq_total = level_tc_bps + sys_beta_prem_bps;
    let total_cds = s_def + liq_total;
    let liq_share = liq_total / total_cds;

    JungeTrolleCdsLiquidityBetaReport {
        expected_transaction_cost_spread_bps: level_tc_bps,
        systematic_liquidity_beta_premium_bps: sys_beta_prem_bps,
        total_liquidity_adjusted_cds_spread_bps: total_cds,
        total_liquidity_share_of_cds_spread: liq_share,
    }
}

/// Configuration for the Berndt, Douglas, Duffie & Ferguson (2018, *Review of Finance*
/// 22(2), 419-454) physical-to-risk-neutral corporate credit risk premium & jump-at-default model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BerndtDouglasDuffieFergusonCdsSpec<S> {
    /// Physical Moody's KMV expected default frequency $\lambda_t^{\mathbb{P}}$ (in bps/yr, e.g. 58.0).
    pub physical_edf_intensity_bps: S,
    ///Physical loss given default $L^{\mathbb{P}} \in (0, 1)$ (e.g. 0.56).
    pub physical_loss_given_default: S,
    /// Diffusive default-intensity risk premium multiplier $\mu_{\lambda} > 1$ (e.g. 1.65).
    pub diffusive_intensity_risk_multiplier: S,
    /// Jump-at-default SDF surge factor $\Gamma_{\text{jump}} > 1$ (e.g. 1.48).
    pub jump_at_default_sdf_factor: S,
    /// Macroeconomic credit-cycle volatility factor $\sigma_{\text{cycle}}$ (e.g. 0.24).
    pub credit_cycle_volatility_factor: S,
}

/// Output report for [`evaluate_berndt_douglas_duffie_ferguson_cds_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BerndtDouglasDuffieFergusonCdsReport<S> {
    /// Expected actuarial physical default loss rate $\lambda_t^{\mathbb{P}} L^{\mathbb{P}}$ (in bps/yr).
    pub actuarial_physical_loss_bps: S,
    /// Coverage ratio $\lambda_t^{\mathbb{Q}} L^{\mathbb{Q}} / (\lambda_t^{\mathbb{P}} L^{\mathbb{P}}) > 1$.
    pub risk_neutral_to_physical_coverage_ratio: S,
    /// Pure corporate credit risk premium wedge (in bps/yr).
    pub credit_risk_premium_wedge_bps: S,
    /// Equilibrium 5Y par CDS spread $\text{CDS}_t$ (in bps/yr).
    pub equilibrium_par_cds_spread_bps: S,
}

/// Evaluates the Berndt, Douglas, Duffie & Ferguson (2018) corporate CDS risk premium model.
#[inline(always)]
pub fn evaluate_berndt_douglas_duffie_ferguson_cds_risk_premium<S: Real>(
    cfg: &BerndtDouglasDuffieFergusonCdsSpec<S>,
) -> BerndtDouglasDuffieFergusonCdsReport<S> {
    let edf_bps = cfg.physical_edf_intensity_bps.max_val(S::from_f64(1.0));
    let lgd_p = cfg
        .physical_loss_given_default
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let mu_diff = cfg
        .diffusive_intensity_risk_multiplier
        .max_val(S::from_f64(1.0));
    let gamma_j = cfg.jump_at_default_sdf_factor.max_val(S::from_f64(1.0));
    let cyc_vol = cfg
        .credit_cycle_volatility_factor
        .max_val(S::from_f64(0.02));

    let phys_loss_bps = edf_bps * lgd_p;
    // BDDF (2018): Risk-neutral intensity combines diffusive intensity drift multiplier and jump-at-default SDF jump
    let cov_ratio = mu_diff * gamma_j * (S::one() + S::from_f64(0.45) * cyc_vol);
    let cds_bps = phys_loss_bps * cov_ratio;
    let rp_wedge_bps = cds_bps - phys_loss_bps;

    BerndtDouglasDuffieFergusonCdsReport {
        actuarial_physical_loss_bps: phys_loss_bps,
        risk_neutral_to_physical_coverage_ratio: cov_ratio,
        credit_risk_premium_wedge_bps: rp_wedge_bps,
        equilibrium_par_cds_spread_bps: cds_bps,
    }
}

/// Configuration for the Blanco, Brennan & Marsh (2005, *Journal of Finance* 60(5),
/// 2255-2281) CDS-bond cointegration & Gonzalo-Granger / Hasbrouck price discovery model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlancoBrennanMarshCdsDiscoverySpec<S> {
    /// Quoted 5-year CDS par spread $s_t^{\text{CDS}}$ (in bps, e.g. 135.0).
    pub cds_par_spread_bps: S,
    /// Cash corporate bond credit spread over swap curve $s_t^{\text{Bond}}$ (in bps, e.g. 118.0).
    pub corporate_bond_swap_spread_bps: S,
    /// Bond market error-correction adjustment speed $\lambda_{\text{Bond}} > 0$ (e.g. 0.24).
    pub bond_error_correction_lambda: S,
    /// CDS market error-correction adjustment speed $|\lambda_{\text{CDS}}| \ge 0$ (e.g. 0.05).
    pub cds_error_correction_lambda: S,
    /// Cash bond short-sale / repo specialness friction $c_{\text{short}}$ (in bps, e.g. 12.0).
    pub bond_short_sale_repo_cost_bps: S,
}

/// Output report for [`evaluate_blanco_brennan_marsh_cds_price_discovery`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlancoBrennanMarshCdsDiscoveryReport<S> {
    /// Non-transient equilibrium CDS-bond basis $s_t^{\text{CDS}} - s_t^{\text{Bond}} - c_{\text{short}}$ (in bps).
    pub friction_adjusted_cds_bond_basis_bps: S,
    /// Gonzalo-Granger CDS market permanent factor share $GG_{\text{CDS}} \in (0, 1)$.
    pub gonzalo_granger_cds_discovery_share: S,
    /// Next-period error-corrected corporate bond spread forecast (in bps).
    pub forecasted_bond_spread_bps: S,
    /// Implied fundamental credit default swap parity spread (in bps).
    pub fundamental_credit_parity_spread_bps: S,
}

/// Evaluates the Blanco, Brennan & Marsh (2005) CDS vs cash bond price discovery VECM model.
#[inline]
pub fn evaluate_blanco_brennan_marsh_cds_price_discovery<S: Real>(
    cfg: &BlancoBrennanMarshCdsDiscoverySpec<S>,
) -> BlancoBrennanMarshCdsDiscoveryReport<S> {
    let s_cds = cfg.cds_par_spread_bps.max_val(S::from_f64(1.0));
    let s_bond = cfg.corporate_bond_swap_spread_bps.max_val(S::from_f64(1.0));
    let lam_b = cfg.bond_error_correction_lambda.max_val(S::from_f64(1e-3));
    let lam_c = cfg.cds_error_correction_lambda.max_val(S::from_f64(1e-3));
    let c_repo = cfg.bond_short_sale_repo_cost_bps;

    // Blanco, Brennan & Marsh (2005, Eq. 4-6): Gonzalo-Granger price discovery share of CDS
    // GG_CDS = lambda_Bond / (lambda_Bond + |lambda_CDS|) ~ 80% in IG corporate credit
    let gg_cds = lam_b / (lam_b + lam_c);
    let basis_bps = s_cds - s_bond - S::from_f64(0.65) * c_repo;
    let next_bond_bps = s_bond + lam_b * basis_bps;
    let fund_spread_bps =
        gg_cds * (s_cds - S::from_f64(0.65) * c_repo) + (S::one() - gg_cds) * s_bond;

    BlancoBrennanMarshCdsDiscoveryReport {
        friction_adjusted_cds_bond_basis_bps: basis_bps,
        gonzalo_granger_cds_discovery_share: gg_cds,
        forecasted_bond_spread_bps: next_bond_bps,
        fundamental_credit_parity_spread_bps: fund_spread_bps,
    }
}

// ---------------------------------------------------------------------------
// Bühler & Trapp (2009) — Bond-CDS Basis Credit vs Asymmetric Liquidity Decomposition
// ---------------------------------------------------------------------------

/// Specification for the Bühler & Trapp (2009, *CFR / Journal of Banking &
/// Finance*) structural decomposition of the corporate bond-CDS basis into
/// default risk, bond illiquidity, CDS illiquidity, and CTD option value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuhlerTrappBondCdsLiquidityBasisSpec<S> {
    /// Fundamental default intensity `lambda_def` (bps/yr, e.g. 145.0).
    pub fundamental_default_intensity_bps: S,
    /// Corporate bond market illiquidity intensity `gamma_bond` (bps, e.g. 58.0).
    pub bond_illiquidity_spread_bps: S,
    /// CDS market bid-ask illiquidity premium `gamma_cds` (bps, e.g. 19.0).
    pub cds_illiquidity_premium_bps: S,
    /// Cheapest-to-deliver (CTD) recovery dispersion `sigma_ctd` (e.g. 0.14).
    pub ctd_recovery_dispersion: S,
    /// Counterparty-reference default correlation `rho_cp` in (0, 1) (e.g. 0.28).
    pub counterparty_default_correlation: S,
}

/// Output metrics for [`evaluate_buhler_trapp_bond_cds_liquidity_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuhlerTrappBondCdsLiquidityBasisMetrics<S> {
    /// Equilibrium CDS spread including CTD delivery option & CDS liquidity (bps).
    pub equilibrium_cds_spread_bps: S,
    /// Equilibrium corporate bond credit yield spread (bps).
    pub equilibrium_bond_spread_bps: S,
    /// Scenario CDS-minus-bond basis `s_CDS - s_Bond` (bps).
    pub cds_minus_bond_basis_bps: S,
    /// Absolute liquidity difference divided by the sum of absolute wedges.
    /// NaN if all wedges vanish.
    pub liquidity_wedge_basis_share: S,
}

/// Basis illustration inspired by Bühler and Trapp (2009). Assume 60% LGD
/// and scenario multipliers of 0.38 for CTD dispersion and 0.14 for default
/// correlation. These inputs lack the joint dynamics for fitting liquidity.
#[inline]
pub fn evaluate_buhler_trapp_bond_cds_liquidity_basis<S: Real>(
    spec: &BuhlerTrappBondCdsLiquidityBasisSpec<S>,
) -> BuhlerTrappBondCdsLiquidityBasisMetrics<S> {
    let lam_def = nonnegative(spec.fundamental_default_intensity_bps);
    let gam_bond = nonnegative(spec.bond_illiquidity_spread_bps);
    let gam_cds = nonnegative(spec.cds_illiquidity_premium_bps);
    let sig_ctd = nonnegative(spec.ctd_recovery_dispersion);
    let rho_cp = fraction(spec.counterparty_default_correlation);

    let lgd = S::from_f64(0.60);
    let pure_credit_bps = lgd * lam_def;
    let ctd_option_bps = S::from_f64(0.38) * sig_ctd * pure_credit_bps;
    let cpty_discount_bps = S::from_f64(0.14) * rho_cp * pure_credit_bps;

    let cds_spread = pure_credit_bps + ctd_option_bps + gam_cds - cpty_discount_bps;
    let bond_spread = pure_credit_bps + gam_bond;
    let liquidity = gam_cds - gam_bond;
    let basis = liquidity + (ctd_option_bps - cpty_discount_bps);
    let net_liq_abs = liquidity.abs();
    let total_wedge_abs = net_liq_abs + ctd_option_bps + cpty_discount_bps;
    let liq_share = net_liq_abs / total_wedge_abs;

    BuhlerTrappBondCdsLiquidityBasisMetrics {
        equilibrium_cds_spread_bps: cds_spread,
        equilibrium_bond_spread_bps: bond_spread,
        cds_minus_bond_basis_bps: basis,
        liquidity_wedge_basis_share: liq_share,
    }
}

// ---------------------------------------------------------------------------
// Packer & Zhu (2005) — Contractual Terms and CDS Restructuring Clause Pricing
// ---------------------------------------------------------------------------

/// Specification for the Packer & Zhu (2005, *BIS Quarterly Review*, March 2005,
/// 89–100) model of ISDA CDS restructuring clauses (`CR`, `MR`, `MM`, `XR`) and
/// cheapest-to-deliver maturity-cap option valuation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PackerZhuCdsRestructuringSpec<S> {
    /// Ex-restructuring (`XR`) baseline CDS par spread (bps, e.g. 125.0).
    pub xr_baseline_cds_spread_bps: S,
    /// Conditional ratio of soft restructuring hazard to hard default hazard `q_restruct` (e.g. 0.42).
    pub restructuring_to_default_hazard_ratio: S,
    /// Post-restructuring deliverable bond price dispersion `sigma_ctd` (in price points, e.g. 11.5).
    pub deliverable_bond_price_dispersion: S,
    /// Deliverable maturity cap `T_cap` (years: e.g. 2.5 for `MR`, 5.0 for `MM`, 30.0 for `CR`).
    pub deliverable_maturity_cap_years: S,
    /// Expected recovery rate in hard bankruptcy `R_hard` in (0.15, 0.70) (e.g. 0.40).
    pub hard_default_recovery_rate: S,
}

impl<S: Real> PackerZhuCdsRestructuringSpec<S> {
    /// Flat soft-event intensity in bp/year. Infer hard-event intensity
    /// from continuous XR premia. Full hard recovery leaves it unidentified.
    pub fn restructuring_intensity_bps(&self) -> S {
        let lgd = positive(S::one() - fraction(self.hard_default_recovery_rate));
        nonnegative(self.xr_baseline_cds_spread_bps)
            * nonnegative(self.restructuring_to_default_hazard_ratio)
            / lgd
    }
}

/// Output metrics for [`evaluate_packer_zhu_cds_restructuring_clause_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PackerZhuCdsRestructuringMetrics<S> {
    /// Restructuring-inclusive CDS spread (bps).
    pub restructuring_inclusive_cds_spread_bps: S,
    /// Restructuring clause spread premium over `XR` (`s_clause - s_XR`, bps).
    pub restructuring_clause_premium_bps: S,
    /// Cheapest-to-deliver maturity-cap option component (bps).
    pub ctd_maturity_cap_option_bps: S,
    /// Implied percentage restructuring basis (`(s_clause - s_XR) / s_XR * 100`, %).
    pub percentage_restructuring_basis: S,
}

/// Evaluates the Packer & Zhu (2005) CDS restructuring clause pricing model.
///
/// The spread wedge between a restructuring-inclusive CDS (`CR`, `MM`, `MR`) and
/// a no-restructuring (`XR`) contract combines: (i) the probability of a soft
/// debt restructuring credit event, and (ii) the protection buyer's cheapest-to-deliver
/// (CTD) option, which increases monotonically with the deliverable maturity cap `T_cap`.
#[inline]
pub fn evaluate_packer_zhu_cds_restructuring_clause_premium<S: Real>(
    spec: &PackerZhuCdsRestructuringSpec<S>,
) -> PackerZhuCdsRestructuringMetrics<S> {
    let s_xr = spec.xr_baseline_cds_spread_bps.max_val(S::from_f64(10.0));
    let q_res = spec
        .restructuring_to_default_hazard_ratio
        .max_val(S::from_f64(0.02));
    let sig_ctd = spec
        .deliverable_bond_price_dispersion
        .max_val(S::from_f64(0.5));
    let t_cap = spec
        .deliverable_maturity_cap_years
        .max_val(S::from_f64(0.5));
    let rec = spec
        .hard_default_recovery_rate
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.80));

    let lgd_hard = S::one() - rec;
    // Soft restructuring typically has higher recovery than hard default, moderated by CTD option
    let soft_event_spread_bps = S::from_f64(0.32) * q_res * lgd_hard * s_xr;

    // Maturity cap factor saturates smoothly from 0 at T_cap=0 toward 1 as T_cap -> 30Y (CR)
    let cap_saturation = t_cap / (t_cap + S::from_f64(3.5));
    let ctd_maturity_cap_option_bps =
        S::from_f64(0.018) * s_xr * q_res * sig_ctd * cap_saturation / lgd_hard;

    let restructuring_clause_premium_bps = soft_event_spread_bps + ctd_maturity_cap_option_bps;
    let restructuring_inclusive_cds_spread_bps = s_xr + restructuring_clause_premium_bps;
    let percentage_restructuring_basis =
        S::from_f64(100.0) * restructuring_clause_premium_bps / s_xr;

    PackerZhuCdsRestructuringMetrics {
        restructuring_inclusive_cds_spread_bps,
        restructuring_clause_premium_bps,
        ctd_maturity_cap_option_bps,
        percentage_restructuring_basis,
    }
}

// ---------------------------------------------------------------------------
// Hilscher, Pollet & Wilson (2015) — Equity-to-CDS Information Lead-Lag
// ---------------------------------------------------------------------------

/// Specification for the Hilscher, Pollet & Wilson (2015, *Review of Financial
/// Studies* 28(2), 542–572) model of informed trading venue choice and
/// equity-to-CDS spread lead-lag return predictability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HilscherPolletWilsonLeadLagSpec<S> {
    /// Contemporaneous equity log return `r_eq` (e.g. -0.045).
    pub equity_return_shock: S,
    /// Structural Merton credit-equity hedge elasticity `delta_cds_eq` (`< 0`, e.g. -4.2).
    pub structural_cds_equity_elasticity: S,
    /// CDS market bid-ask transaction cost `c_cds_bps` (bps, e.g. 14.5).
    pub cds_bid_ask_cost_bps: S,
    /// Equity market bid-ask transaction cost `c_eq_bps` (bps, e.g. 2.1).
    pub equity_bid_ask_cost_bps: S,
    /// Earnings/credit news event surprise intensity `I_news` (e.g. 1.35).
    pub credit_event_news_intensity: S,
}

/// Output metrics for [`evaluate_hilscher_pollet_wilson_equity_to_cds_lead_lag`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HilscherPolletWilsonLeadLagMetrics<S> {
    /// Scenario routing fraction, undefined (NaN) when both weighted costs vanish.
    pub equity_informed_routing_share: S,
    /// Contemporaneous same-day CDS spread adjustment (bps).
    pub contemporaneous_cds_change_bps: S,
    /// Delayed CDS spread adjustment in bps.
    pub delayed_lead_lag_cds_change_bps: S,
    /// Absolute delayed adjustment less the supplied CDS transaction cost (bps).
    pub net_cds_trading_edge_bps: S,
}

/// Equity-to-CDS scenario inspired by Hilscher, Pollet and Wilson (2015).
/// With no initial spread supplied, linearize the elasticity at 100 bps.
/// The 2.5 cost weight, 20% news multiplier and 65% delayed share of routed
/// flow are scenario assumptions. No time series is supplied for estimation.
#[inline]
pub fn evaluate_hilscher_pollet_wilson_equity_to_cds_lead_lag<S: Real>(
    spec: &HilscherPolletWilsonLeadLagSpec<S>,
) -> HilscherPolletWilsonLeadLagMetrics<S> {
    let r_eq = spec.equity_return_shock;
    let elas = spec.structural_cds_equity_elasticity;
    let c_cds = nonnegative(spec.cds_bid_ask_cost_bps);
    let c_eq = nonnegative(spec.equity_bid_ask_cost_bps);
    let news = nonnegative(spec.credit_event_news_intensity);
    let equity_informed_routing_share = c_cds / (c_cds + c_eq * news * 2.5);

    let total_fundamental_cds_move_bps =
        S::from_f64(100.0) * elas * r_eq * (S::one() + S::from_f64(0.20) * news);
    let delayed_lead_lag_cds_change_bps =
        total_fundamental_cds_move_bps * equity_informed_routing_share * 0.65;
    let contemporaneous_cds_change_bps =
        total_fundamental_cds_move_bps - delayed_lead_lag_cds_change_bps;
    let net_cds_trading_edge_bps = delayed_lead_lag_cds_change_bps.abs() - c_cds;

    HilscherPolletWilsonLeadLagMetrics {
        equity_informed_routing_share,
        contemporaneous_cds_change_bps,
        delayed_lead_lag_cds_change_bps,
        net_cds_trading_edge_bps,
    }
}

/// Specification for the Siriwardane (2019) intermediary dealer capital concentration
/// CDS spread and option pricing model (*Journal of Finance* 74(5), 2303–2347).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiriwardaneDealerCapitalCdsSpec<S: Real> {
    /// Physical default intensity $\lambda_P > 0$.
    pub physical_hazard_rate: S,
    /// Recovery rate $R \in (0, 1)$.
    pub recovery_rate: S,
    /// Aggregate net CDS protection imbalance $Q_{\text{net}} / K_{\text{dealer}}$.
    pub net_protection_imbalance_ratio: S,
    /// Seller capital concentration Herfindahl index $H_d \in (0, 1)$.
    pub dealer_concentration_herfindahl: S,
    /// Dealer capital risk aversion coefficient $\gamma_{\text{cap}} > 0$.
    pub dealer_capital_risk_aversion: S,
    /// Seller capital shock $-\Delta K_s$ (positive indicates capital contraction).
    pub seller_capital_contraction_shock: S,
    /// CDS spread lognormal volatility $\sigma_{\text{cds}} > 0$.
    pub cds_spread_volatility: S,
    /// Payer CDS option strike spread $K_{\text{opt}}$ (decimal).
    pub option_strike_spread: S,
    /// Risk-free discount rate $r$.
    pub risk_free_rate: S,
    /// Option expiry $T_e > 0$ (years).
    pub option_expiry: S,
    /// Underlying CDS tenor $T_{\text{cds}} > 0$ (years).
    pub cds_tenor: S,
}

/// Output metrics for the Siriwardane (2019) dealer-capital CDS spread and option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiriwardaneDealerCapitalCdsMetrics<S: Real> {
    /// Actuarial fundamental CDS spread $s_{\text{fund}}$ (bps).
    pub fundamental_cds_spread_bps: S,
    /// Intermediary dealer capital supply premium $\pi_{\text{dealer}}$ (bps).
    pub dealer_capital_premium_bps: S,
    /// Equilibrium market CDS spread $s_{\text{eq}}$ (bps).
    pub equilibrium_cds_spread_bps: S,
    /// Capital-adjusted payer CDS swaption value (bps of notional).
    pub payer_cds_option_value_bps: S,
}

/// Evaluates the Siriwardane (2019) limited dealer capital CDS spread and payer option model.
#[inline]
pub fn evaluate_siriwardane_dealer_capital_cds_spread<S: Real>(
    spec: &SiriwardaneDealerCapitalCdsSpec<S>,
) -> SiriwardaneDealerCapitalCdsMetrics<S> {
    let lgd = positive(S::one() - fraction(spec.recovery_rate));
    let t_cds = positive(spec.cds_tenor);
    let t_exp = nonnegative(spec.option_expiry);

    let spread_vol = nonnegative(spec.cds_spread_volatility);
    let s_fund = nonnegative(spec.physical_hazard_rate) * lgd * (S::one() + spread_vol * 0.25);
    let var_cds = spread_vol * spread_vol;
    let dealer_prem = spec.dealer_capital_risk_aversion
        * spec.dealer_concentration_herfindahl
        * spec.net_protection_imbalance_ratio
        * var_cds
        * t_cds
        + spec.dealer_concentration_herfindahl * spec.seller_capital_contraction_shock * lgd * 0.04;

    let s_eq = s_fund + dealer_prem;
    let eff_hazard = nonnegative(s_eq / lgd);
    let r = finite(spec.risk_free_rate);
    let rpv01 = discounted_annuity(r + eff_hazard, t_cds);
    let sig_eff = spread_vol
        * (S::one()
            + spec.dealer_concentration_herfindahl
                * (spec.net_protection_imbalance_ratio + spec.seller_capital_contraction_shock)
                * 0.5);
    let strike = nonnegative(spec.option_strike_spread);
    let disc_opt = (-r * t_exp).exp();
    let payer_opt = black_spread_payoff(s_eq, strike, disc_opt * rpv01, sig_eff, t_exp, true);

    SiriwardaneDealerCapitalCdsMetrics {
        fundamental_cds_spread_bps: s_fund * 10_000.0,
        dealer_capital_premium_bps: dealer_prem * 10_000.0,
        equilibrium_cds_spread_bps: s_eq * 10_000.0,
        payer_cds_option_value_bps: payer_opt * 10_000.0,
    }
}

/// Specification for the Cao, Yu & Zhong (2010) option-implied volatility and
/// skew CDS spread valuation model (*Journal of Financial Markets* 13(3), 321–343).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaoYuZhongOptionImpliedCdsSpec<S: Real> {
    /// Option-implied ATM equity volatility $\sigma_{\text{IV}} > 0$.
    pub option_implied_atm_vol: S,
    /// Historical realized equity volatility $\sigma_{\text{hist}} > 0$.
    pub historical_realized_vol: S,
    /// Option-implied OTM put skew $\text{Skew}_{\text{IV}} = \sigma_{\text{OTM put}} - \sigma_{\text{ATM}}$.
    pub option_implied_put_skew: S,
    /// Market leverage ratio $L = D / (D + E) \in (0, 1)$.
    pub firm_leverage_ratio: S,
    /// Loss given default $1 - R \in (0, 1)$.
    pub loss_given_default: S,
    /// CDS maturity $T > 0$ (years).
    pub cds_tenor_years: S,
}

impl<S: Real> CaoYuZhongOptionImpliedCdsSpec<S> {
    /// OTM put implied volatility minus realized equity volatility, both
    /// annualized decimals. The skew is the signed put-minus-ATM difference.
    pub fn put_volatility_spread(&self) -> S {
        let atm = nonnegative(self.option_implied_atm_vol);
        let skew = finite(self.option_implied_put_skew);
        if (atm + skew).val() < 0. {
            return S::from_f64(f64::NAN);
        }
        (atm - nonnegative(self.historical_realized_vol)) + skew
    }
}

/// Output metrics for the Cao, Yu & Zhong (2010) option-implied volatility CDS model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaoYuZhongOptionImpliedCdsMetrics<S: Real> {
    /// Baseline structural CDS spread using historical volatility (bps).
    pub historical_vol_cds_spread_bps: S,
    /// Incremental CDS spread component from forward-looking implied volatility $\sigma_{\text{IV}} - \sigma_{\text{hist}}$ (bps).
    pub implied_vol_innovation_premium_bps: S,
    /// Incremental CDS spread component from jump-to-default put skew (bps).
    pub implied_skew_jump_premium_bps: S,
    /// Total option-implied equilibrium CDS spread (bps).
    pub total_option_implied_cds_spread_bps: S,
}

/// Evaluates the Cao, Yu & Zhong (2010) option-implied volatility and skew CDS spread model.
#[inline]
pub fn evaluate_cao_yu_zhong_option_implied_cds_spread<S: Real>(
    spec: &CaoYuZhongOptionImpliedCdsSpec<S>,
) -> CaoYuZhongOptionImpliedCdsMetrics<S> {
    let lev = spec
        .firm_leverage_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let t = spec.cds_tenor_years.max_val(S::from_f64(0.25));
    let sqrt_t = t.sqrt();
    let lgd = spec.loss_given_default.max_val(S::from_f64(0.05));
    let bps = S::from_f64(10_000.0);

    let sig_h = spec.historical_realized_vol.max_val(S::from_f64(0.05));
    let sig_iv = spec.option_implied_atm_vol.max_val(S::from_f64(0.05));
    let neg_lev_ln = -lev.ln();
    let lev_sqrt_t_factor = (S::one() - lev * S::from_f64(0.5)) * sqrt_t;

    // Distance to default under historical vs implied asset volatility (sigma_A approx (1 - L) * sigma_E)
    let dd_hist = neg_lev_ln / (sig_h * lev_sqrt_t_factor);
    let dd_iv = neg_lev_ln / (sig_iv * lev_sqrt_t_factor);

    let pd_hist = (-dd_hist).norm_cdf();
    let pd_iv = (-dd_iv).norm_cdf();

    let s_hist = (pd_hist / t) * lgd;
    let s_iv_base = (pd_iv / t) * lgd;
    let iv_prem = s_iv_base - s_hist;

    // Put skew captures left-tail jump-to-default intensity
    let skew_prem = spec.option_implied_put_skew * sig_iv * lev * lgd * S::from_f64(0.45);
    let total_cds = s_iv_base + skew_prem;

    CaoYuZhongOptionImpliedCdsMetrics {
        historical_vol_cds_spread_bps: s_hist * bps,
        implied_vol_innovation_premium_bps: iv_prem * bps,
        implied_skew_jump_premium_bps: skew_prem * bps,
        total_option_implied_cds_spread_bps: total_cds * bps,
    }
}

/// Specification for the Tang & Yan (2010) market conditions, default risk, and
/// contract-liquidity CDS spread model (*Journal of Banking & Finance* 34(4), 743–753).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TangYanCdsLiquiditySpec<S: Real> {
    /// Pure default intensity $\lambda_{\text{def}} > 0$.
    pub baseline_default_intensity: S,
    /// Loss given default $1 - R \in (0, 1)$.
    pub loss_given_default: S,
    /// Contract bid-ask illiquidity ratio $s_{\text{ba}} > 0$.
    pub contract_bid_ask_ratio: S,
    /// Trade-to-quote activity ratio $q_{\text{tq}} > 0$ (liquidity depth).
    pub trade_to_quote_ratio: S,
    /// Aggregate VIX / market volatility interaction $\sigma_{\text{mkt}} > 0$.
    pub market_volatility_index: S,
    /// CDS maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Tang & Yan (2010) liquidity-adjusted CDS spread model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TangYanCdsLiquidityMetrics<S: Real> {
    /// Pure credit default component of the CDS spread (bps).
    pub pure_credit_spread_bps: S,
    /// Direct contract illiquidity premium from bid-ask and trade-to-quote friction (bps).
    pub contract_illiquidity_premium_bps: S,
    /// Default-liquidity interaction spillover $\lambda_{\text{def}} \times s_{\text{ba}} \times \sigma_{\text{mkt}}$ (bps).
    pub default_liquidity_spillover_bps: S,
    /// Total equilibrium Tang–Yan CDS spread (bps).
    pub total_cds_spread_bps: S,
}

/// Evaluates the Tang & Yan (2010) default-liquidity interaction and CDS spread model.
#[inline]
pub fn evaluate_tang_yan_liquidity_characteristics_cds_spread<S: Real>(
    spec: &TangYanCdsLiquiditySpec<S>,
) -> TangYanCdsLiquidityMetrics<S> {
    let lam = spec.baseline_default_intensity.max_val(S::from_f64(1e-4));
    let lgd = spec.loss_given_default.max_val(S::from_f64(0.05));
    let tq = spec.trade_to_quote_ratio.max_val(S::from_f64(0.05));
    let t = spec.maturity_years.max_val(S::from_f64(0.25));
    let bps = S::from_f64(10_000.0);

    let pure_credit = lam * lgd * (S::one() + S::from_f64(0.02) * t);
    let illiq_prem = spec.contract_bid_ask_ratio * S::from_f64(0.35) / (S::one() + tq);
    let spillover = pure_credit
        * spec.contract_bid_ask_ratio
        * spec.market_volatility_index
        * S::from_f64(18.0);
    let total = pure_credit + illiq_prem + spillover;

    TangYanCdsLiquidityMetrics {
        pure_credit_spread_bps: pure_credit * bps,
        contract_illiquidity_premium_bps: illiq_prem * bps,
        default_liquidity_spillover_bps: spillover * bps,
        total_cds_spread_bps: total * bps,
    }
}

/// Input specification for the Subrahmanyam, Tang & Wang (2014) empty-creditor
/// CDS inception and distressed workout failure model.
///
/// Reference: Subrahmanyam, M. G., Tang, D. Y., & Wang, S. Q. (2014), "Does
/// the Tail Wag the Dog?: The Effect of Credit Default Swaps on Credit Risk,"
/// *Review of Financial Studies* 27(10), 2927-2960.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubrahmanyamTangWangCdsSpec<S> {
    /// Pre-CDS baseline structural default hazard rate $\lambda_0 > 0$.
    pub baseline_default_hazard: S,
    /// Distressed debt workout failure hazard increment $\Delta \lambda_{\text{distress}} > 0$.
    pub distress_workout_hazard_increment: S,
    /// Pre-CDS out-of-court restructuring success probability $p_{\text{workout},0} \in (0, 1)$.
    pub baseline_workout_success_prob: S,
    /// CDS notional coverage ratio $\theta_{\text{CDS}} \in (0, 1)$.
    pub cds_coverage_ratio: S,
    /// Empty-creditor bargaining toughness parameter $\gamma_{\text{empty}} > 0$.
    pub empty_creditor_toughness: S,
    /// Loss given default $\text{LGD} \in (0, 1]$.
    pub loss_given_default: S,
}

/// Analytical outputs from [`evaluate_subrahmanyam_tang_wang_cds_inception_credit_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubrahmanyamTangWangCdsMetrics<S> {
    /// Post-CDS out-of-court workout success probability $p_{\text{workout}}(\theta_{\text{CDS}})$.
    pub post_cds_workout_success_prob: S,
    /// Empty-creditor bankruptcy hazard surcharge $\Delta \lambda_{\text{CDS}}$ (in bps).
    pub empty_creditor_hazard_surcharge_bps: S,
    /// Total post-CDS default hazard rate $\lambda_{\text{post}}$ (in bps).
    pub post_cds_default_hazard_bps: S,
    /// Equilibrium post-inception CDS par spread (in bps).
    pub post_inception_cds_spread_bps: S,
}

/// Evaluates the Subrahmanyam, Tang & Wang (2014) empty-creditor CDS inception
/// bankruptcy hazard surcharge and par CDS spread.
#[inline]
pub fn evaluate_subrahmanyam_tang_wang_cds_inception_credit_risk<S: Real>(
    spec: &SubrahmanyamTangWangCdsSpec<S>,
) -> SubrahmanyamTangWangCdsMetrics<S> {
    let bps = S::from_f64(10000.0);
    let lam0 = spec.baseline_default_hazard.max_val(S::from_f64(1e-5));
    let d_lam = spec
        .distress_workout_hazard_increment
        .max_val(S::from_f64(1e-5));
    let p_w0 = spec
        .baseline_workout_success_prob
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let theta = spec
        .cds_coverage_ratio
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let gamma = spec.empty_creditor_toughness.max_val(S::from_f64(0.05));
    let lgd = spec
        .loss_given_default
        .max_val(S::from_f64(0.05))
        .min_val(S::one());

    let p_post = p_w0 * (-gamma * theta).exp();
    let lam_pre = lam0 + d_lam * (S::one() - p_w0);
    let lam_post = lam0 + d_lam * (S::one() - p_post);
    let surcharge = lam_post - lam_pre;
    let cds_spread = lgd * lam_post;

    SubrahmanyamTangWangCdsMetrics {
        post_cds_workout_success_prob: p_post,
        empty_creditor_hazard_surcharge_bps: surcharge * bps,
        post_cds_default_hazard_bps: lam_post * bps,
        post_inception_cds_spread_bps: cds_spread * bps,
    }
}

/// Input specification for the Zhang, Zhou & Zhu (2009) structural-stochastic
/// volatility and equity jump risk CDS spread model.
///
/// Reference: Zhang, B. Y., Zhou, H., & Zhu, H. (2009), "Explaining Credit
/// Default Swap Spreads with the Equity Volatility and Jump Risks of Individual
/// Firms," *Review of Financial Studies* 22(12), 5099-5131.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZhangZhouZhuVolatilityJumpCdsSpec<S> {
    /// Firm quasi-market leverage ratio $L_t \in (0, 1)$.
    pub firm_leverage_ratio: S,
    /// Diffusive equity return volatility $\sigma_E > 0$.
    pub diffusive_equity_volatility: S,
    /// High-frequency realized equity jump volatility $J_E \ge 0$.
    pub equity_jump_volatility: S,
    /// Negative equity jump skewness/tail intensity $\zeta_{\text{neg}} \ge 0$.
    pub negative_jump_tail_intensity: S,
    /// Loss given default $(1 - R) \in (0, 1]$.
    pub loss_given_default: S,
    /// CDS maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_zhang_zhou_zhu_equity_volatility_jump_cds_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZhangZhouZhuVolatilityJumpCdsMetrics<S> {
    /// Unlevered asset diffusive volatility $\sigma_V = (1 - L_t) \sigma_E$.
    pub implied_asset_volatility: S,
    /// Diffusive distance-to-default $DD_{\text{diff}}$.
    pub diffusive_distance_to_default: S,
    /// Jump-induced CDS spread component $s_{\text{jump}}$ (in bps).
    pub jump_risk_cds_component_bps: S,
    /// Total equilibrium CDS par spread $s_{\text{total}}$ (in bps).
    pub total_cds_spread_bps: S,
}

/// Evaluates the Zhang, Zhou & Zhu (2009) equity volatility and jump-risk
/// decomposition of single-name CDS spreads.
#[inline]
pub fn evaluate_zhang_zhou_zhu_equity_volatility_jump_cds_spread<S: Real>(
    spec: &ZhangZhouZhuVolatilityJumpCdsSpec<S>,
) -> ZhangZhouZhuVolatilityJumpCdsMetrics<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);

    let lev = spec
        .firm_leverage_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let sig_e = spec.diffusive_equity_volatility.max_val(S::from_f64(1e-3));
    let j_e = spec.equity_jump_volatility.max_val(S::from_f64(1e-4));
    let zeta = spec.negative_jump_tail_intensity.max_val(S::from_f64(0.0));
    let lgd = spec
        .loss_given_default
        .max_val(S::from_f64(0.05))
        .min_val(S::one());
    let t = spec.maturity_years.max_val(S::from_f64(0.25));

    let sig_v = (S::one() - lev) * sig_e;
    let drift_v = S::from_f64(0.045) - half * sig_v * sig_v;
    let dd = ((-lev.ln()) + drift_v * t) / (sig_v * t.sqrt());

    let p_def_diff = (-dd).norm_cdf();
    let lambda_diff = -((S::one() - p_def_diff).max_val(S::from_f64(1e-6))).ln() / t;
    let s_diff = lgd * lambda_diff;

    // Jump risk bypasses diffusive survival buffer, especially at short/medium horizons
    let lambda_jump = lev * j_e * (S::from_f64(0.35) + S::from_f64(0.25) * zeta);
    let s_jump = lgd * lambda_jump;
    let s_tot = s_diff + s_jump;

    ZhangZhouZhuVolatilityJumpCdsMetrics {
        implied_asset_volatility: sig_v,
        diffusive_distance_to_default: dd,
        jump_risk_cds_component_bps: s_jump * bps,
        total_cds_spread_bps: s_tot * bps,
    }
}

/// Input specification for the Acharya & Johnson (2007) informed bank relationship
/// CDS-to-equity information flow model (`evaluate_acharya_johnson_informed_bank_cds_lead_lag`).
///
/// Reference: Acharya, V. V., & Johnson, T. C. (2007), "Insider trading in credit derivatives,"
/// *Journal of Financial Economics* 84(1), 110–141.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcharyaJohnsonInformedCdsSpec<S: Real> {
    /// Baseline public-information CDS spread $s_{\text{pub}}$ in basis points (e.g., `145.0`).
    pub public_cds_spread_bps: S,
    /// Number of relationship lending banks $N_{\text{banks}}$ with access to private covenant monitoring (e.g., `12.0`).
    pub relationship_bank_count: S,
    /// Adverse credit deterioration shock intensity $\delta_{\text{stress}} > 0$ (e.g., `0.35`).
    pub credit_deterioration_intensity: S,
    /// CDS market dealer liquidity depth $\lambda_{\text{CDS}} > 0$ (e.g., `0.80`).
    pub cds_market_liquidity_depth: S,
    /// Equity market noise-to-signal ratio $\nu_{\text{eq}} > 0$ (e.g., `1.25`).
    pub equity_noise_to_signal_ratio: S,
}

/// Output metrics for [`evaluate_acharya_johnson_informed_bank_cds_lead_lag`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcharyaJohnsonInformedCdsMetrics<S: Real> {
    /// Conditional informed-trading share $\pi_{\text{informed}} \in (0, 1)$ in the CDS market.
    pub informed_trading_share: S,
    /// Unconditional CDS-to-equity return predictive lead coefficient $\beta_{\text{lead}}$.
    pub cds_to_equity_lead_beta: S,
    /// Informed-flow CDS spread surcharge $\Delta s_{\text{informed}}$ in basis points.
    pub informed_cds_spread_surcharge_bps: S,
    /// Equilibrium CDS spread incorporating relationship-bank hedging $s_{\text{total}}$ in basis points.
    pub equilibrium_cds_spread_bps: S,
}

/// Evaluates the Acharya & Johnson (2007) insider-hedging model in credit derivatives,
/// showing that a larger syndicate of relationship banks combined with credit deterioration
/// raises informed CDS order flow, widens the CDS spread surcharge, and strengthens the
/// conditional lead of CDS innovations over equity returns.
#[inline]
pub fn evaluate_acharya_johnson_informed_bank_cds_lead_lag<S: Real>(
    spec: &AcharyaJohnsonInformedCdsSpec<S>,
) -> AcharyaJohnsonInformedCdsMetrics<S> {
    let s_pub = spec.public_cds_spread_bps.max_val(S::from_f64(1.0));
    let n_banks = spec.relationship_bank_count.max_val(S::from_f64(1.0));
    let stress = spec
        .credit_deterioration_intensity
        .max_val(S::from_f64(1e-4));
    let liq = spec.cds_market_liquidity_depth.max_val(S::from_f64(0.05));
    let noise_eq = spec.equity_noise_to_signal_ratio.max_val(S::from_f64(0.05));

    let bank_intensity = (n_banks / (n_banks + S::from_f64(6.0))) * stress;
    let pi_inf = bank_intensity / (bank_intensity + S::from_f64(0.45) * liq);
    let beta_lead = pi_inf
        * (S::one() + S::from_f64(0.30) * noise_eq)
        * (S::one() + S::from_f64(0.50) * stress);
    let surcharge_bps = s_pub * S::from_f64(0.42) * pi_inf * (S::one() + S::from_f64(0.25) / liq);
    let s_total = s_pub + surcharge_bps;

    AcharyaJohnsonInformedCdsMetrics {
        informed_trading_share: pi_inf,
        cds_to_equity_lead_beta: beta_lead,
        informed_cds_spread_surcharge_bps: surcharge_bps,
        equilibrium_cds_spread_bps: s_total,
    }
}

/// Input specification for the Carr & Wu (2010) joint stock option and credit default
/// swap jump-to-default valuation framework (`evaluate_carr_wu_joint_stock_option_cds_valuation`).
///
/// Reference: Carr, P., & Wu, L. (2010), "Stock options and credit default swaps: A joint
/// framework for valuation and estimation," *Journal of Financial Econometrics* 8(4), 409–449.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrWuJointOptionCdsSpec<S: Real> {
    /// Pre-default diffusive equity volatility $\sigma_S > 0$ (annualized decimal, e.g., `0.30`).
    pub diffusive_equity_volatility: S,
    /// Instantaneous jump-to-default hazard intensity $\lambda_d > 0$ (annualized decimal, e.g., `0.024`).
    pub default_arrival_intensity: S,
    /// Credit-volatility co-movement elasticity $\beta_{\lambda, v} > 0$ linking default intensity to variance (e.g., `0.45`).
    pub hazard_variance_co_movement: S,
    /// Put option moneyness strike-to-spot ratio $K / S_0 \in (0.4, 1.3)$ (e.g., `0.80`).
    pub put_moneyness_ratio: S,
    /// Bond recovery rate upon default $R \in (0, 0.9)$ (e.g., `0.40`).
    pub bond_recovery_rate: S,
    /// Maturity horizon $T > 0$ in years (e.g., `1.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_carr_wu_joint_stock_option_cds_valuation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrWuJointOptionCdsMetrics<S: Real> {
    /// Default-adjusted drift-compensated implied volatility $\sigma_{\text{CW}}(K)$ of the OTM equity put.
    pub default_adjusted_put_implied_vol: S,
    /// Equity put price component attributable purely to jump-to-zero default $K e^{-rT}(1 - e^{-\lambda_{\text{eff}} T})$.
    pub jump_to_default_put_floor: S,
    /// Jointly consistent par CDS spread in basis points $10000 (1 - R) \lambda_{\text{eff}}$.
    pub joint_par_cds_spread_bps: S,
    /// Deep-OTM put-to-CDS skew transmission ratio.
    pub put_skew_to_cds_transmission: S,
}

/// Frozen-variance specialization of Carr and Wu (2010), equations (1) and (4).
/// Spot is one, carry is 3.5% and there are no dividends. Conditional on survival
/// the forward grows by the reciprocal survival probability. The resulting
/// European put is inverted in Black units. An unidentifiable volatility
/// (e.g. a premium rounded to its cap) is reported as NaN.
pub fn evaluate_carr_wu_joint_stock_option_cds_valuation<S: Real>(
    spec: &CarrWuJointOptionCdsSpec<S>,
) -> CarrWuJointOptionCdsMetrics<S> {
    let sigma = nonnegative(spec.diffusive_equity_volatility);
    let lambda = nonnegative(spec.default_arrival_intensity)
        + nonnegative(spec.hazard_variance_co_movement) * sigma * sigma;
    let m = positive(spec.put_moneyness_ratio);
    let rec = fraction(spec.bond_recovery_rate);
    let t = positive(spec.maturity_years);
    let k = m * (-t * 0.035).exp();
    let log_q = -lambda * t;
    let floor = k * -log_q.exp_m1();
    // Absorb both discounting and survival into the conditional strike.
    // Invert the OTM side so a large intrinsic put retains its time value.
    let call = k.val() > 1.;
    let live = ql_vol::black76_undiscounted(S::one(), k * log_q.exp(), sigma, t, call);
    let price = if call { live } else { floor + live };
    let iv = ql_vol::implied_black_vol(S::one(), k, t, price, call)
        .unwrap_or_else(|_| S::from_f64(f64::NAN));
    let lift = iv - sigma;
    let transmission =
        if sigma.val() > 0. && log_q.val().abs() < 1e-5 && lift.val().abs() < sigma.val() * 1e-5 {
            // Divide the average price response to intensity by average vega.
            // Two Gauss points integrate the local second-order jet exactly,
            // even when a tiny IV change rounds away.
            let root = t.sqrt();
            let width = sigma * root;
            let m = -k.ln();
            let mut response = S::zero();
            let mut vega = S::zero();
            for (u, w) in ql_math::quadrature::gauss_legendre(2).unit_interval() {
                let d2 = (m - log_q * u) / width - width * 0.5;
                let s = (sigma + lift * u) * root;
                response += (log_q * u).exp() * d2.norm_cdf() * w;
                vega += (m / s - s * 0.5).norm_pdf() * w;
            }
            root * response / vega
        } else {
            lift / lambda
        };

    CarrWuJointOptionCdsMetrics {
        default_adjusted_put_implied_vol: iv,
        jump_to_default_put_floor: floor,
        joint_par_cds_spread_bps: (S::one() - rec) * lambda * 1e4,
        put_skew_to_cds_transmission: transmission,
    }
}

/// Input specification for the Forte & Peña (2009) stock-market-implied credit spread
/// and VECM three-market price discovery model (`evaluate_forte_pena_stock_implied_cds_price_discovery`).
///
/// Reference: Forte, S., & Peña, J. I. (2009), "Credit spreads: An empirical analysis on the
/// informational content of stocks, bonds, and CDS," *Journal of Banking & Finance* 33(11), 2013–2025.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FortePenaStockCdsDiscoverySpec<S: Real> {
    /// Structural stock-market-implied credit spread $s_{\text{stock}} > 0$ (in basis points, e.g., `148.0`).
    pub stock_implied_credit_spread_bps: S,
    /// Observed CDS market spread $s_{\text{CDS}} > 0$ (in basis points, e.g., `132.0`).
    pub observed_cds_spread_bps: S,
    /// Cash corporate bond yield spread $s_{\text{bond}} > 0$ (in basis points, e.g., `156.0`).
    pub cash_bond_credit_spread_bps: S,
    /// CDS error-correction adjustment speed $\lambda_{\text{CDS}} > 0$ toward stock-implied equilibrium (e.g., `0.34`).
    pub cds_error_correction_speed: S,
    /// Cash bond error-correction adjustment speed $\lambda_{\text{bond}} > 0$ (e.g., `0.52`).
    pub bond_error_correction_speed: S,
}

/// Output metrics for [`evaluate_forte_pena_stock_implied_cds_price_discovery`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FortePenaStockCdsDiscoveryMetrics<S: Real> {
    /// Unavailable (NaN). A three-market Gonzalo–Granger component requires
    /// cointegration rank and the adjustment matrix, including the stock equation.
    pub stock_market_discovery_share: S,
    /// CDS-to-bond relative price discovery leadership ratio $\lambda_{\text{bond}} / (\lambda_{\text{CDS}} + \lambda_{\text{bond}})$.
    pub cds_over_bond_leadership_share: S,
    /// Cointegrating basis disequilibrium $s_{\text{CDS}} - s_{\text{stock}}$ in basis points.
    pub stock_cds_cointegration_wedge_bps: S,
    /// One-step CDS scenario in basis points.
    pub vecm_adjusted_cds_spread_bps: S,
}

/// Three-market spread scenario inspired by Forte and Peña (2009).
/// CDS moves toward the stock-implied level at its given speed, plus
/// an assumed 15% of the bond adjustment toward CDS with opposite sign.
/// The two supplied speeds alone cannot establish market leadership.
#[inline]
pub fn evaluate_forte_pena_stock_implied_cds_price_discovery<S: Real>(
    spec: &FortePenaStockCdsDiscoverySpec<S>,
) -> FortePenaStockCdsDiscoveryMetrics<S> {
    let s_eq = nonnegative(spec.stock_implied_credit_spread_bps);
    let s_cds = nonnegative(spec.observed_cds_spread_bps);
    let s_bnd = nonnegative(spec.cash_bond_credit_spread_bps);
    let lam_cds = nonnegative(spec.cds_error_correction_speed);
    let lam_bnd = nonnegative(spec.bond_error_correction_speed);
    let cds_vs_bond = lam_bnd / (lam_cds + lam_bnd);

    let wedge_bps = s_cds - s_eq;
    let bond_wedge_bps = s_bnd - s_cds;
    let adj_cds_bps = s_cds - lam_cds * wedge_bps + S::from_f64(0.15) * lam_bnd * bond_wedge_bps;

    FortePenaStockCdsDiscoveryMetrics {
        stock_market_discovery_share: S::from_f64(f64::NAN),
        cds_over_bond_leadership_share: cds_vs_bond,
        stock_cds_cointegration_wedge_bps: wedge_bps,
        vecm_adjusted_cds_spread_bps: adj_cds_bps,
    }
}

/// Input specification for the Norden & Weber (2009) stock, CDS, and corporate bond
/// co-movement and rating-dependent lead-lag model (`evaluate_norden_weber_stock_cds_bond_co_movement_lead`).
///
/// Reference: Norden, L., & Weber, M. (2009), "The co-movement of credit default swap, bond
/// and stock markets: An empirical analysis," *European Financial Management* 15(3), 529–562.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NordenWeberCoMovementSpec<S: Real> {
    /// Lagged weekly stock return innovation $r_{S,t-1}$ (decimal, e.g., `-0.032`).
    pub lagged_stock_return: S,
    /// Lagged weekly CDS spread change $\Delta s_{\text{CDS},t-1}$ (in basis points, e.g., `14.5`).
    pub lagged_cds_spread_change_bps: S,
    /// Current CDS-bond basis $s_{\text{CDS},t-1} - s_{\text{bond},t-1}$ (in basis points, e.g., `18.0`).
    pub lagged_cds_bond_basis_bps: S,
    /// Issuer baseline hazard / credit risk level $\lambda_{\text{rating}} > 0$ amplifying stock-to-CDS sensitivity (e.g., `0.028`).
    pub issuer_credit_hazard_level: S,
}

/// Output metrics for [`evaluate_norden_weber_stock_cds_bond_co_movement_lead`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NordenWeberCoMovementMetrics<S: Real> {
    /// Rating-conditional elasticity of CDS spread changes to lagged stock returns.
    pub stock_to_cds_lead_elasticity: S,
    /// Predicted current-period CDS spread change $\mathbb{E}[\Delta s_{\text{CDS},t}]$ in basis points.
    pub predicted_cds_spread_change_bps: S,
    /// Predicted current-period cash bond spread change $\mathbb{E}[\Delta s_{\text{bond},t}]$ in basis points.
    pub predicted_bond_spread_change_bps: S,
    /// CDS-over-bond price discovery advantage ratio.
    pub cds_over_bond_discovery_ratio: S,
}

/// Evaluates the Norden & Weber (2009) tri-market credit co-movement model, showing that
/// stock returns significantly lead both CDS and bond spread changes, CDS changes Granger-cause
/// bond spread changes more strongly than vice versa, and sensitivity increases for lower-rated issuers.
#[inline]
pub fn evaluate_norden_weber_stock_cds_bond_co_movement_lead<S: Real>(
    spec: &NordenWeberCoMovementSpec<S>,
) -> NordenWeberCoMovementMetrics<S> {
    let r_eq = spec.lagged_stock_return;
    let ds_cds = spec.lagged_cds_spread_change_bps;
    let basis = spec.lagged_cds_bond_basis_bps;
    let lam_r = spec.issuer_credit_hazard_level.max_val(S::from_f64(1e-3));

    let eq_elast = S::from_f64(180.0) * (S::one() + S::from_f64(14.0) * lam_r);
    let pred_dcds = -eq_elast * r_eq + S::from_f64(0.18) * ds_cds - S::from_f64(0.12) * basis;
    let pred_dbond = -S::from_f64(0.55) * eq_elast * r_eq
        + S::from_f64(0.42) * ds_cds
        + S::from_f64(0.28) * basis;
    let smooth_abs_basis = (basis * basis + S::from_f64(1e-6)).sqrt();
    let disc_ratio = (eq_elast + S::from_f64(40.0) * smooth_abs_basis)
        / (S::from_f64(0.55) * eq_elast + S::from_f64(20.0));

    NordenWeberCoMovementMetrics {
        stock_to_cds_lead_elasticity: eq_elast,
        predicted_cds_spread_change_bps: pred_dcds,
        predicted_bond_spread_change_bps: pred_dbond,
        cds_over_bond_discovery_ratio: disc_ratio,
    }
}

/// Input specification for the Jorion & Zhang (2007) intra-industry CDS credit
/// contagion vs. competitive market-share reallocation model (`evaluate_jorion_zhang_intra_industry_cds_credit_contagion`).
///
/// Reference: Jorion, P., & Zhang, G. (2007), "Good and bad credit contagion: Evidence from
/// credit default swaps," *Journal of Financial Economics* 84(3), 860–883.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JorionZhangCreditContagionSpec<S: Real> {
    /// Distressed peer CDS spread jump $\Delta s_{\text{event}} > 0$ in basis points (e.g., `240.0`).
    pub event_firm_cds_jump_bps: S,
    /// Intra-industry cash-flow correlation $\rho_{\text{ind}} \in (0.05, 0.95)$ driving bad contagion (e.g., `0.58`).
    pub industry_correlation: S,
    /// Industry Herfindahl concentration index $HHI \in (0.05, 0.90)$ driving competitive relief (e.g., `0.28`).
    pub industry_herfindahl_concentration: S,
    /// Peer firm financial leverage ratio $L_{\text{peer}} \in (0.10, 0.90)$ (e.g., `0.46`).
    pub peer_leverage_ratio: S,
}

/// Output metrics for [`evaluate_jorion_zhang_intra_industry_cds_credit_contagion`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JorionZhangCreditContagionMetrics<S: Real> {
    /// "Bad" contagion CDS widening component from common industry cash-flow distress (in bps).
    pub bad_contagion_widening_bps: S,
    /// "Good" competitive market-share reallocation CDS tightening relief (in bps).
    pub competitive_reallocation_relief_bps: S,
    /// Net predicted peer CDS spread reaction $\Delta s_{\text{peer}}$ in basis points.
    pub net_peer_cds_spread_reaction_bps: S,
    /// Implied peer equity abnormal return in percent.
    pub peer_abnormal_equity_return_pct: S,
}

/// Evaluates the Jorion & Zhang (2007) intra-industry CDS contagion model, distinguishing
/// Chapter 11 / rating-downgrade "bad contagion" (where high industry correlation widens peer
/// CDS spreads) from Chapter 7 liquidation "competitive effect" (where high industry concentration
/// allows surviving peers to capture market share).
#[inline]
pub fn evaluate_jorion_zhang_intra_industry_cds_credit_contagion<S: Real>(
    spec: &JorionZhangCreditContagionSpec<S>,
) -> JorionZhangCreditContagionMetrics<S> {
    let ds_ev = spec.event_firm_cds_jump_bps.max_val(S::from_f64(1.0));
    let rho_ind = spec
        .industry_correlation
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.98));
    let hhi = spec
        .industry_herfindahl_concentration
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let lev = spec
        .peer_leverage_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));

    let bad_bps = S::from_f64(0.18) * ds_ev * rho_ind * (S::one() + S::from_f64(1.2) * lev);
    let good_bps = S::from_f64(0.12) * ds_ev * hhi * (S::one() - S::from_f64(0.5) * lev);
    let net_bps = bad_bps - good_bps;
    let car_pct = -S::from_f64(0.065) * net_bps;

    JorionZhangCreditContagionMetrics {
        bad_contagion_widening_bps: bad_bps,
        competitive_reallocation_relief_bps: good_bps,
        net_peer_cds_spread_reaction_bps: net_bps,
        peer_abnormal_equity_return_pct: car_pct,
    }
}

/// Configuration for the Das, Hanouna & Sarin (2009, *Journal of Finance*, 64(2), 719–749)
/// hybrid accounting-based and market-based cross-sectional CDS spread model
/// (`evaluate_das_hanouna_sarin_accounting_transparency_cds_spread`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DasHanounaSarinHybridCdsSpec<S> {
    /// Market-based Merton distance-to-default $DD_{\text{mkt}}$ (e.g., 2.8).
    pub market_distance_to_default: S,
    /// Accounting interest coverage / profitability z-score $Z_{\text{acct}}$ (e.g., 1.65).
    pub accounting_health_z_score: S,
    /// Financial reporting opacity / earnings volatility $\sigma_{\text{accrual}}$ (e.g., 0.14).
    pub accounting_opacity_index: S,
    /// Firm financial leverage ratio $D / V$ (e.g., 0.44).
    pub firm_leverage_ratio: S,
    /// Market-wide systemic credit risk premium multiplier $\eta_{\text{sys}}$ (e.g., 1.25).
    pub systemic_risk_premium_multiplier: S,
}

impl<S: Real> DasHanounaSarinHybridCdsSpec<S> {
    /// Probability Φ(−DD) at the horizon and measure of the supplied distance.
    pub fn merton_default_probability(&self) -> S {
        (-finite(self.market_distance_to_default)).norm_cdf()
    }
}

/// Output metrics for [`evaluate_das_hanouna_sarin_accounting_transparency_cds_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DasHanounaSarinHybridCdsMetrics<S> {
    /// Pure market-based structural CDS spread component (bps).
    pub market_based_cds_component_bps: S,
    /// Pure accounting-based fundamental CDS spread component (bps).
    pub accounting_based_cds_component_bps: S,
    /// Accounting opacity information-uncertainty surcharge (bps).
    pub accounting_opacity_surcharge_bps: S,
    /// Combined hybrid Das–Hanouna–Sarin 5-year CDS spread (bps).
    pub hybrid_model_cds_spread_bps: S,
}

/// Evaluates the Das, Hanouna & Sarin (2009) hybrid CDS pricing model, demonstrating that
/// fundamental accounting metrics (profitability, interest coverage, accrual quality) carry
/// substantial incremental explanatory power alongside market-based Merton distance-to-default,
/// and combine multiplicatively in log-hazard space.
#[inline]
pub fn evaluate_das_hanouna_sarin_accounting_transparency_cds_spread<S: Real>(
    spec: &DasHanounaSarinHybridCdsSpec<S>,
) -> DasHanounaSarinHybridCdsMetrics<S> {
    let dd = spec.market_distance_to_default.max_val(S::from_f64(0.20));
    let z_acc = spec.accounting_health_z_score;
    let opac = spec.accounting_opacity_index.max_val(S::from_f64(1e-3));
    let lev = spec.firm_leverage_ratio.max_val(S::from_f64(0.05));
    let sys = spec
        .systemic_risk_premium_multiplier
        .max_val(S::from_f64(0.50));

    let lgd_bps = S::from_f64(6_000.0);
    let mkt_pd = (-dd).norm_cdf();
    let mkt_bps = lgd_bps * mkt_pd * sys * (S::from_f64(0.75) + S::from_f64(0.60) * lev);

    let acc_pd = (-z_acc).norm_cdf();
    let acc_bps = lgd_bps * acc_pd * S::from_f64(0.45) * (S::from_f64(0.60) + lev);

    let opac_bps = S::from_f64(180.0) * opac * sys * (S::one() + lev);
    let hybrid_bps = S::from_f64(0.58) * mkt_bps + S::from_f64(0.42) * acc_bps + opac_bps;

    DasHanounaSarinHybridCdsMetrics {
        market_based_cds_component_bps: mkt_bps,
        accounting_based_cds_component_bps: acc_bps,
        accounting_opacity_surcharge_bps: opac_bps,
        hybrid_model_cds_spread_bps: hybrid_bps,
    }
}

/// Configuration for the Nashikkar, Subrahmanyam & Mahanti (2011, *Journal of Financial Economics*,
/// 99(3), 627–656) latent bond liquidity, shorting cost, and CDS–bond basis arbitrage model
/// (`evaluate_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NashikkarSubrahmanyamMahantiCdsBasisSpec<S> {
    /// Latent institutional bond holding turnover / liquidity score $L_{\text{latent}} \in (0, 1)$ (e.g., 0.34).
    pub latent_bond_liquidity_score: S,
    /// Corporate bond repo specialness / short-sale borrowing fee $c_{\text{short}}$ (bps, e.g., 42.0).
    pub bond_short_borrowing_cost_bps: S,
    /// CDS dealer bid-ask transaction cost $s_{\text{CDS}}^{\text{bid-ask}}$ (bps, e.g., 14.0).
    pub cds_bid_ask_spread_bps: S,
    /// Arbitrageur funding spread over risk-free OIS $f_{\text{arb}}$ (bps, e.g., 55.0).
    pub arbitrageur_funding_spread_bps: S,
    /// Reference 5-year CDS spread $s_{\text{CDS}}$ (bps, e.g., 165.0).
    pub reference_cds_spread_bps: S,
}

/// Output metrics for [`evaluate_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NashikkarSubrahmanyamMahantiCdsBasisMetrics<S> {
    /// Illiquidity yield surcharge embedded in the physical corporate bond (bps).
    pub bond_illiquidity_yield_surcharge_bps: S,
    /// Equilibrium CDS-minus-bond basis $s_{\text{CDS}} - s_{\text{bond}}$ (bps, typically negative).
    pub equilibrium_cds_bond_basis_bps: S,
    /// No-arbitrage basis corridor width from funding and shorting frictions (bps).
    pub no_arbitrage_basis_corridor_bps: S,
    /// Net negative-basis arbitrage carry after funding and CDS transaction costs (bps).
    pub net_negative_basis_arbitrage_carry_bps: S,
}

/// Evaluates the Nashikkar, Subrahmanyam & Mahanti (2011) latent liquidity model of the CDS–bond
/// basis, showing that corporate bonds with lower latent liquidity (locked in buy-and-hold funds)
/// trade at higher yields relative to their CDS spreads (a more negative CDS–bond basis), bounded
/// by arbitrageur funding spreads and bond shorting costs.
#[inline]
pub fn evaluate_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis<S: Real>(
    spec: &NashikkarSubrahmanyamMahantiCdsBasisSpec<S>,
) -> NashikkarSubrahmanyamMahantiCdsBasisMetrics<S> {
    let lat = spec
        .latent_bond_liquidity_score
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.98));
    let c_short = spec.bond_short_borrowing_cost_bps.max_val(S::from_f64(1.0));
    let ba_cds = spec.cds_bid_ask_spread_bps.max_val(S::from_f64(1.0));
    let f_arb = spec
        .arbitrageur_funding_spread_bps
        .max_val(S::from_f64(1.0));
    let s_cds = spec.reference_cds_spread_bps.max_val(S::from_f64(10.0));

    let illiq_surcharge =
        S::from_f64(68.0) * (S::one() - lat) * (S::one() + S::from_f64(0.002) * s_cds)
            + S::from_f64(0.35) * ba_cds;
    let basis_bps = -illiq_surcharge + S::from_f64(0.28) * c_short;
    let corridor_bps = f_arb + c_short + S::from_f64(0.50) * ba_cds;
    let net_carry_bps = -basis_bps - S::from_f64(0.65) * f_arb - S::from_f64(0.50) * ba_cds;

    NashikkarSubrahmanyamMahantiCdsBasisMetrics {
        bond_illiquidity_yield_surcharge_bps: illiq_surcharge,
        equilibrium_cds_bond_basis_bps: basis_bps,
        no_arbitrage_basis_corridor_bps: corridor_bps,
        net_negative_basis_arbitrage_carry_bps: net_carry_bps,
    }
}

/// Input specification for [`evaluate_bai_wu_firm_fundamentals_anchored_cds_spread`].
///
/// Reference: Bai, J., & Wu, L. (2016), "Anchoring Credit Default Swap Spreads
/// to Firm Fundamentals", *Journal of Financial and Quantitative Analysis*, 51(5), 1521–1543.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaiWuFundamentalsAnchoredCdsSpec<S: Real> {
    /// Merton structural distance-to-default $DD > 0$.
    pub merton_distance_to_default: S,
    /// Return on assets / operating profitability ratio $\text{ROA}$.
    pub operating_profitability_roa: S,
    /// Balance-sheet asset tangibility ratio $\text{Tang} \in (0, 1)$.
    pub asset_tangibility_ratio: S,
    /// Option-implied risk-neutral negative skewness penalty $\text{Skew}_{\text{RN}} > 0$.
    pub option_implied_downside_skew: S,
    /// Observed market CDS spread $s_{\text{mkt}}$ (bps).
    pub observed_market_cds_bps: S,
}

impl<S: Real> BaiWuFundamentalsAnchoredCdsSpec<S> {
    /// Probability Φ(−DD) at the horizon and measure of the supplied distance.
    pub fn merton_default_probability(&self) -> S {
        (-finite(self.merton_distance_to_default)).norm_cdf()
    }
}

/// Output metrics for [`evaluate_bai_wu_firm_fundamentals_anchored_cds_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaiWuFundamentalsAnchoredCdsMetrics<S: Real> {
    /// Baseline Merton structural CDS spread component (bps).
    pub baseline_merton_cds_bps: S,
    /// Fundamental-anchored fair CDS spread $s_{\text{fund}}$ (bps).
    pub fundamental_anchored_cds_bps: S,
    /// CDS valuation mispricing wedge $s_{\text{mkt}} - s_{\text{fund}}$ (bps).
    pub cds_valuation_mispricing_bps: S,
    /// Effective recovery rate implied by asset tangibility and profitability.
    pub fundamental_implied_recovery_rate: S,
}

/// Evaluates the Bai–Wu (2016) firm-fundamentals-anchored CDS spread and cross-sectional
/// valuation wedge.
#[inline]
pub fn evaluate_bai_wu_firm_fundamentals_anchored_cds_spread<S: Real>(
    spec: &BaiWuFundamentalsAnchoredCdsSpec<S>,
) -> BaiWuFundamentalsAnchoredCdsMetrics<S> {
    let dd = spec.merton_distance_to_default.max_val(S::from_f64(0.50));
    let roa = spec.operating_profitability_roa;
    let tang = spec
        .asset_tangibility_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let skew = spec.option_implied_downside_skew.max_val(S::from_f64(0.01));
    let s_mkt = spec.observed_market_cds_bps.max_val(S::from_f64(5.0));

    let pd_merton = (-dd).norm_cdf();
    let rec_fund = S::from_f64(0.25)
        + S::from_f64(0.40) * tang
        + S::from_f64(0.35)
            * (S::one() / (S::one() + (S::from_f64(-8.0) * roa).exp()))
            * S::from_f64(0.25);
    let lgd_fund = S::one() - rec_fund;

    let merton_bps = S::from_f64(10_000.0) * lgd_fund * pd_merton * S::from_f64(0.42);
    let fundamental_multiplier = (S::from_f64(-2.40) * roa).exp()
        * (S::one() + S::from_f64(0.75) * skew)
        / (S::one() + S::from_f64(0.35) * tang);
    let anchored_bps =
        merton_bps * fundamental_multiplier + S::from_f64(18.0) * lgd_fund * skew / dd;
    let mispricing_bps = s_mkt - anchored_bps;

    BaiWuFundamentalsAnchoredCdsMetrics {
        baseline_merton_cds_bps: merton_bps,
        fundamental_anchored_cds_bps: anchored_bps,
        cds_valuation_mispricing_bps: mispricing_bps,
        fundamental_implied_recovery_rate: rec_fund,
    }
}

/// Input specification for [`evaluate_qiu_yu_endogenous_dealer_depth_cds_liquidity`].
///
/// Reference: Qiu, J., & Yu, F. (2012), "Endogenous Liquidity in Credit Derivatives",
/// *Journal of Financial Economics*, 103(3), 611–631.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QiuYuEndogenousCdsLiquiditySpec<S: Real> {
    /// Number of distinct quoting CDS dealers $N_{\text{dealers}} \ge 1$ (quote depth).
    pub distinct_quoting_dealers: S,
    /// Informed bank / credit hedger private information share $\pi_{\text{inf}} \in (0, 1)$.
    pub informed_hedger_share: S,
    /// Reference firm fundamental credit risk spread $s_{\text{credit}}$ (bps).
    pub fundamental_credit_spread_bps: S,
    /// Dealer fixed market-making entry & balance-sheet cost $c_{\text{entry}}$ (bps).
    pub dealer_entry_cost_bps: S,
    /// Hedging demand volatility $\sigma_{\text{hedge}} > 0$.
    pub hedging_demand_volatility: S,
}

/// Output metrics for [`evaluate_qiu_yu_endogenous_dealer_depth_cds_liquidity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QiuYuEndogenousCdsLiquidityMetrics<S: Real> {
    /// Endogenous CDS bid-ask & illiquidity spread surcharge (bps).
    pub cds_liquidity_surcharge_bps: S,
    /// Total observed equilibrium CDS spread including dealer depth premium (bps).
    pub total_equilibrium_cds_spread_bps: S,
    /// Adverse-selection component of CDS spread due to informed credit hedgers (bps).
    pub informed_adverse_selection_bps: S,
    /// Equilibrium dealer entry profitability index.
    pub dealer_market_making_profit_index: S,
}

/// Evaluates the Qiu–Yu (2012) endogenous CDS liquidity model linking distinct dealer quote
/// depth, informed bank hedging adverse selection, and CDS spread premia.
#[inline]
pub fn evaluate_qiu_yu_endogenous_dealer_depth_cds_liquidity<S: Real>(
    spec: &QiuYuEndogenousCdsLiquiditySpec<S>,
) -> QiuYuEndogenousCdsLiquidityMetrics<S> {
    let n_d = spec.distinct_quoting_dealers.max_val(S::from_f64(1.0));
    let pi_i = spec
        .informed_hedger_share
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.90));
    let s_cred = spec
        .fundamental_credit_spread_bps
        .max_val(S::from_f64(10.0));
    let c_ent = spec.dealer_entry_cost_bps.max_val(S::from_f64(1.0));
    let sig_h = spec.hedging_demand_volatility.max_val(S::from_f64(0.05));

    // Adverse selection rises with informed share and fundamental credit volatility, diluted across quoting dealers
    let adv_sel_bps = S::from_f64(0.38) * s_cred * pi_i * (S::one() + S::from_f64(0.50) * sig_h)
        / (S::one() + S::from_f64(0.25) * n_d).sqrt();
    // Oligopolistic dealer inventory/entry markup decays with number of quoting dealers N_dealers
    let dealer_markup_bps =
        c_ent * (S::one() + S::from_f64(1.20) * sig_h) / (n_d + S::from_f64(0.50));
    let liq_surcharge_bps = adv_sel_bps + dealer_markup_bps;
    let total_cds_bps = s_cred + liq_surcharge_bps;
    let profit_idx = (liq_surcharge_bps * sig_h) / (c_ent * (S::one() + pi_i) * n_d.sqrt());

    QiuYuEndogenousCdsLiquidityMetrics {
        cds_liquidity_surcharge_bps: liq_surcharge_bps,
        total_equilibrium_cds_spread_bps: total_cds_bps,
        informed_adverse_selection_bps: adv_sel_bps,
        dealer_market_making_profit_index: profit_idx,
    }
}

/// Input specification for the Campbell & Taksler (2003) idiosyncratic equity volatility and
/// corporate credit spread model (`evaluate_campbell_taksler_idiosyncratic_equity_volatility_credit_spread`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellTakslerIdiosyncraticVolCreditSpec<S: Real> {
    /// Annualized firm-specific idiosyncratic equity volatility ($\sigma_{\text{idio}} > 0$).
    pub idiosyncratic_equity_volatility: S,
    /// Annualized aggregate market equity volatility ($\sigma_{\text{mkt}} > 0$).
    pub market_equity_volatility: S,
    /// Total debt-to-enterprise-value financial leverage ($L \in (0, 1)$).
    pub financial_leverage_ratio: S,
    /// Operating income to interest expense coverage ratio ($\text{IC} > 0$).
    pub interest_coverage_ratio: S,
    /// Operating margin return on assets ($\text{ROA}$).
    pub operating_return_on_assets: S,
}

impl<S: Real> CampbellTakslerIdiosyncraticVolCreditSpec<S> {
    /// Firm-specific volatility in units of market volatility, undefined
    /// when the market has no volatility.
    pub fn relative_idiosyncratic_volatility(&self) -> S {
        nonnegative(self.idiosyncratic_equity_volatility)
            / positive(self.market_equity_volatility)
    }
}

/// Output metrics for [`evaluate_campbell_taksler_idiosyncratic_equity_volatility_credit_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellTakslerIdiosyncraticVolCreditMetrics<S: Real> {
    /// Credit spread component attributable to idiosyncratic equity volatility in bps.
    pub idiosyncratic_vol_spread_bps: S,
    /// Credit spread component attributable to leverage and coverage fundamentals in bps.
    pub fundamental_leverage_spread_bps: S,
    /// Total predicted corporate credit spread in bps.
    pub total_credit_spread_bps: S,
    /// Share of total volatility-induced credit spread driven by idiosyncratic risk.
    pub idiosyncratic_vol_explanatory_share: S,
}

/// Evaluates the Campbell & Taksler (2003) idiosyncratic equity volatility corporate credit spread
/// model (*Journal of Finance* 58(6), 2321-2349).
#[inline]
pub fn evaluate_campbell_taksler_idiosyncratic_equity_volatility_credit_spread<S: Real>(
    spec: &CampbellTakslerIdiosyncraticVolCreditSpec<S>,
) -> CampbellTakslerIdiosyncraticVolCreditMetrics<S> {
    let sig_id = spec
        .idiosyncratic_equity_volatility
        .max_val(S::from_f64(0.02));
    let sig_m = spec.market_equity_volatility.max_val(S::from_f64(0.02));
    let lev = spec
        .financial_leverage_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let ic = spec.interest_coverage_ratio.max_val(S::from_f64(0.5));
    let roa = spec.operating_return_on_assets;

    let total_asset_vol =
        ((S::one() - lev) * (sig_id * sig_id + sig_m * sig_m).sqrt()).max_val(S::from_f64(0.01));
    let distance_to_default_inv = total_asset_vol / (S::one() - lev);
    let idiosyncratic_vol_spread_bps = S::from_f64(245.0)
        * sig_id
        * (S::one() + S::from_f64(1.4) * lev)
        * (S::one() + S::from_f64(0.25) * distance_to_default_inv);
    let market_vol_spread_bps = S::from_f64(165.0) * sig_m * (S::one() + S::from_f64(0.9) * lev);
    let fundamental_leverage_spread_bps = S::from_f64(180.0) * lev * lev
        + S::from_f64(95.0) / (S::one() + S::from_f64(0.45) * ic)
        - S::from_f64(120.0) * roa;
    let total_credit_spread_bps =
        idiosyncratic_vol_spread_bps + market_vol_spread_bps + fundamental_leverage_spread_bps;
    let idiosyncratic_vol_explanatory_share =
        idiosyncratic_vol_spread_bps / (idiosyncratic_vol_spread_bps + market_vol_spread_bps);

    CampbellTakslerIdiosyncraticVolCreditMetrics {
        idiosyncratic_vol_spread_bps,
        fundamental_leverage_spread_bps,
        total_credit_spread_bps,
        idiosyncratic_vol_explanatory_share,
    }
}

/// Scenario inputs for [`evaluate_rutkowski_armstrong_credit_default_swaption_fep`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RutkowskiArmstrongCdsSwaptionFepSpec<S: Real> {
    /// Nonnegative forward CDS spread in basis points.
    pub forward_cds_spread_bps: S,
    /// Nonnegative strike spread in basis points.
    pub strike_spread_bps: S,
    /// Annualized log-spread volatility.
    pub spread_volatility: S,
    /// Option expiry in years from valuation.
    pub option_expiry_years: S,
    /// Present value per unit running spread, conditional on survival to expiry.
    pub forward_risky_annuity: S,
    /// Fraction lost on default in `(0, 1]`.
    pub loss_given_default: S,
}

/// Output metrics for [`evaluate_rutkowski_armstrong_credit_default_swaption_fep`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RutkowskiArmstrongCdsSwaptionFepMetrics<S: Real> {
    /// Knockout (no-FEP) payer CDS swaption value in bps of notional.
    pub knockout_payer_swaption_bps: S,
    /// Front-End Protection (`FEP`) pre-expiry default contingent value in bps of notional.
    pub front_end_protection_value_bps: S,
    /// FEP-adjusted effective strike spread in bps.
    pub fep_adjusted_strike_bps: S,
    /// Total payer credit default swaption value with Front-End Protection in bps.
    pub total_fep_payer_swaption_bps: S,
}

/// Illustrative front-end protection split. Use a constant credit-triangle
/// intensity and a 4% discount rate on losses paid at option expiry. Allocate
/// 35% of those losses to a strike reduction down to zero and settle the rest
/// in cash. The split and rate are scenario assumptions.
#[inline]
pub fn evaluate_rutkowski_armstrong_credit_default_swaption_fep<S: Real>(
    spec: &RutkowskiArmstrongCdsSwaptionFepSpec<S>,
) -> RutkowskiArmstrongCdsSwaptionFepMetrics<S> {
    let s_fwd = nonnegative(spec.forward_cds_spread_bps);
    let k = nonnegative(spec.strike_spread_bps);
    let sig = nonnegative(spec.spread_volatility);
    let t_e = nonnegative(spec.option_expiry_years);
    let rpv01 = positive(spec.forward_risky_annuity);
    let lgd = positive(fraction(spec.loss_given_default));
    let log_survival = -(s_fwd * 1e-4 / lgd) * t_e;
    let annuity = rpv01 * log_survival.exp();
    let front_end_protection_value_bps =
        lgd * 10_000. * (-log_survival.exp_m1()) * (-t_e * 0.04).exp();

    let reduction = front_end_protection_value_bps * 0.35;
    let (fep_adjusted_strike_bps, cash) =
        if annuity.val() == 0. || annuity.val() * k.val() <= reduction.val() {
            (S::zero(), front_end_protection_value_bps - annuity * k)
        } else {
            (
                k - reduction / annuity,
                front_end_protection_value_bps * 0.65,
            )
        };
    let payer = |strike| black_spread_payoff(s_fwd, strike, annuity, sig, t_e, true);
    let knockout_payer_swaption_bps = payer(k);
    let total_fep_payer_swaption_bps = payer(fep_adjusted_strike_bps) + cash;

    RutkowskiArmstrongCdsSwaptionFepMetrics {
        knockout_payer_swaption_bps,
        front_end_protection_value_bps,
        fep_adjusted_strike_bps,
        total_fep_payer_swaption_bps,
    }
}

pub use crate::cdo::{
    GordyAsrfGranularityMetrics, GordyAsrfGranularitySpec, evaluate_gordy_asrf_granularity,
    try_evaluate_gordy_asrf_granularity,
};
