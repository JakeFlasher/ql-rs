//! European right to enter the remaining contractual cash of a single-name
//! CDS. The exercise state is weighted by survival, not a lognormal spread.
mod measure;
mod region;

use crate::{
    AffineCdsConvention, AffineCdsError, AffineCondition, AffineSurvivalError, CirIntensity,
    DatedAffineSurvival, DatedCds, IsdaDiscount, ProtectionSide,
    affine_default_cash::{
        AffineCashClock, AffineDefaultCash, CashError, affine_default_cash_segment,
        affine_discount_segment,
    },
    price_dated_affine_cds,
};
use ql_ad::{Dual, Real, ScaledJetCoeff as Wide};
use ql_curves::{DiscountCurve, FlatForwardCurve};
use ql_time::{Date, DayCounter};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CdsOptionDefault {
    Knockout,
    PayerAtExercise,
    PayerAtDefault,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DatedAffineCdsOption {
    pub exercise: Date,
    pub side: ProtectionSide,
    pub notional: f64,
    /// Annual decimal running strike and fractional clean contractual upfront;
    /// paid cash is not revived on entry.
    pub running_spread: f64,
    pub upfront: f64,
    pub recovery: f64,
    pub pre_exercise: CdsOptionDefault,
    pub include_exercise_today: bool,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffineCdsOptionAccuracy {
    /// Absolute option PV accuracy, in valuation-date currency.
    pub absolute_tolerance: f64,
    /// Budget for distinct actual exercise-date CDS marks.
    pub max_evaluations: usize,
}
impl Default for AffineCdsOptionAccuracy {
    fn default() -> Self {
        Self {
            absolute_tolerance: 1e-8,
            max_evaluations: 8192,
        }
    }
}
#[derive(Debug, Clone, PartialEq)]
pub struct AffineCdsOptionValue {
    pub npv: f64,
    pub knockout_npv: f64,
    pub front_end_protection_npv: f64,
    pub survival_to_exercise: f64,
    /// Under the survivor-weighted state distribution; exercise requires a
    /// strictly positive enter-transaction value (ties are not exercised).
    pub exercise_probability: f64,
    /// Probability allowed for omitted mixture/tail states.
    pub omitted_probability_bound: f64,
    pub exercise_boundaries: Vec<f64>,
    /// Currency sensitivities per unit *annual decimal running strike*. No
    /// derivative is asserted at a material exercised-state atom tie.
    pub spread_delta: Option<f64>,
    /// Includes moving state boundaries; absent if a tail or a tangency does
    /// not identify all such sensitivities.
    pub spread_gamma: Option<f64>,
    /// State-interpolation and truncation estimate in cash. The underlying
    /// dated default cash integrator retains its own numerical precision.
    pub estimated_error: f64,
    pub evaluations: usize,
}
impl AffineCdsOptionValue {
    fn empty() -> Self {
        Self {
            npv: 0.,
            knockout_npv: 0.,
            front_end_protection_npv: 0.,
            survival_to_exercise: 0.,
            exercise_probability: 0.,
            omitted_probability_bound: 0.,
            exercise_boundaries: Vec::new(),
            spread_delta: Some(0.),
            spread_gamma: Some(0.),
            estimated_error: 0.,
            evaluations: 0,
        }
    }
}
#[derive(Debug, thiserror::Error)]
pub enum AffineCdsOptionError {
    #[error("invalid option, original CDS entitlement, funding clock or accuracy")]
    Input,
    #[error("exercise regions or requested integration accuracy were not resolved")]
    Unresolved,
    #[error("unrepresentable state law, cash or risk")]
    Numerical,
    #[error(transparent)]
    Survival(#[from] AffineSurvivalError),
    #[error(transparent)]
    Underlying(#[from] AffineCdsError),
}
impl From<CashError> for AffineCdsOptionError {
    fn from(e: CashError) -> Self {
        match e {
            CashError::Input => Self::Input,
            CashError::Integration => Self::Unresolved,
            CashError::Numerical => Self::Numerical,
            CashError::Survival(e) => Self::Survival(e),
        }
    }
}
type Result<T> = std::result::Result<T, AffineCdsOptionError>;
fn finite(x: f64) -> Result<f64> {
    x.is_finite()
        .then_some(x)
        .ok_or(AffineCdsOptionError::Numerical)
}
fn years(a: Date, b: Date) -> f64 {
    (i64::from(b.days()) - i64::from(a.days())) as f64 / 365.
}
fn rebase(d: &IsdaDiscount, e: Date) -> Result<IsdaDiscount> {
    let s = years(d.reference_date(), e);
    if s == 0. {
        return Ok(d.clone());
    }
    let mut times = Vec::new();
    let mut dfs = Vec::new();
    let (mut prev, mut log) = (s, 0.);
    for &k in d.knots().iter().filter(|&&k| k > s) {
        log += affine_discount_segment(d, prev)?.1 * (k - prev);
        let df = log.exp();
        if !df.is_finite() || df <= 0. {
            return Err(AffineCdsOptionError::Numerical);
        }
        times.push(k - s);
        dfs.push(df);
        prev = k;
    }
    if times.is_empty() {
        Ok(IsdaDiscount::Flat(FlatForwardCurve::new(
            e,
            -affine_discount_segment(d, s)?.1,
        )))
    } else {
        Ok(IsdaDiscount::LogLinear(
            DiscountCurve::try_new(e, times, dfs).map_err(|_| AffineCdsOptionError::Numerical)?,
        ))
    }
}
#[derive(Copy, Clone)]
struct Mark {
    v: f64,
    dy: f64,
    k: f64,
    ky: f64,
}
struct Marks<'a> {
    cds: &'a DatedCds,
    opt: &'a DatedAffineCdsOption,
    convention: AffineCdsConvention,
    law: DatedAffineSurvival<Dual<1>>,
    disc: IsdaDiscount<Dual<1>>,
    scale: Wide,
    cache: BTreeMap<u64, Mark>,
    remaining: usize,
}
impl Marks<'_> {
    fn at(&mut self, y: f64) -> Result<Mark> {
        if let Some(&v) = self.cache.get(&y.to_bits()) {
            return Ok(v);
        }
        if self.remaining == 0 {
            return Err(AffineCdsOptionError::Unresolved);
        }
        self.remaining -= 1;
        let c = Dual::from_f64;
        let o = self.opt;
        let v = price_dated_affine_cds(
            self.cds,
            o.side,
            o.notional,
            c(o.running_spread),
            c(o.upfront),
            c(o.recovery),
            &self.disc,
            &self.law,
            AffineCondition::State(Dual::variable(y, 0)),
            self.convention,
            true,
        )?;
        let sign = if o.side == ProtectionSide::Buyer {
            -1.
        } else {
            1.
        };
        let scale = self.scale;
        let fee = scale * o.notional * sign;
        let z = Mark {
            v: finite((scale * v.npv.val).to_f64())?,
            dy: finite((scale * v.npv.d[0]).to_f64())?,
            k: finite((fee * v.clean_annuity.val).to_f64())?,
            ky: finite((fee * v.clean_annuity.d[0]).to_f64())?,
        };
        self.cache.insert(y.to_bits(), z);
        Ok(z)
    }
}
struct Bounds {
    pay: f64,
    variation: f64,
    slope_variation: f64,
    min_loading: f64,
    max_loading: f64,
    earliest: f64,
    monotone: bool,
    initial_variation: f64,
    credit_end: f64,
}
impl Bounds {
    fn variation_on(&self, lo: f64, width: f64, n: i32, spread: bool, weight: f64) -> f64 {
        // Maximize B^n exp(−lo B) on the support of the survival loadings.
        let b = if lo > 0. {
            self.max_loading.min((n as f64 / lo).max(self.min_loading))
        } else {
            self.max_loading
        };
        let tv = if spread {
            self.slope_variation
        } else {
            self.variation
        };
        let step = Wide::from_f64(b) * width;
        (Wide::from_f64(tv)
            * weight
            * ql_math::scaled_math::scaled_exp(-Wide::from_f64(b) * lo)
            * (0..n).fold(Wide::from_f64(1.), |p, _| p * step))
        .to_f64()
    }
}
fn bounds(
    cds: &DatedCds,
    o: &DatedAffineCdsOption,
    d: &IsdaDiscount,
    law: &DatedAffineSurvival<f64>,
    e: f64,
    beta: Wide,
    convention: AffineCdsConvention,
) -> Result<Bounds> {
    let ep = o.exercise;
    let last = cds
        .latest_payment_date()
        .max(cds.maturity())
        .max(cds.cash_settlement());
    let horizon = years(ep, last);
    let mut prev = 1.;
    let (mut max_df, mut var) = (1_f64, 0.);
    let mut decreasing_df = true;
    let mut prev_t = 0.;
    for t in d
        .knots()
        .iter()
        .copied()
        .filter(|&t| t > 0. && t < horizon)
        .chain([horizon])
    {
        decreasing_df &= affine_discount_segment(d, prev_t)?.1 <= 0.;
        prev_t = t;
        let f = affine_discount_segment(d, t)?.0.exp();
        max_df = max_df.max(f);
        var += (f - prev).abs();
        prev = f;
    }
    if matches!(convention, AffineCdsConvention::IsdaHalfDay) && !cds.coupon_basis().is_finite() {
        return Err(AffineCdsOptionError::Input);
    }
    let (mut count, mut fractions, mut earliest) = (0., 0., horizon);
    let (mut same_pay, mut max_frac) = (true, 0_f64);
    for (a, b, p, frac) in cds.option_coupons() {
        same_pay &= p == b;
        max_frac = max_frac.max(frac);
        count += 1.;
        fractions += if matches!(convention, AffineCdsConvention::IsdaHalfDay) {
            frac.max(
                ((i64::from(p.days()) - i64::from(a.days())) as f64 + 0.5) / cds.coupon_basis(),
            )
        } else {
            frac
        };
        for day in [a, b, p, a.add_days(-1), b.add_days(-1), p.add_days(-1)] {
            if day > ep {
                earliest = earliest.min(years(ep, day));
            }
        }
    }
    for day in [
        cds.protection_start(),
        cds.protection_start().add_days(-1),
        cds.cash_settlement(),
    ] {
        if day > ep {
            earliest = earliest.min(years(ep, day));
        }
    }
    for k in d
        .knots()
        .iter()
        .copied()
        .chain(law.knot_times().iter().map(|&x| x - e))
    {
        if k > 0. {
            earliest = earliest.min(k);
        }
    }
    let rebate = cds.option_rebate_fraction().abs();
    let loss = 1. - o.recovery;
    let k = o.running_spread;
    let n = beta * o.notional;
    // Q(t;y)=A(t)exp(−B(t)y). Integration by parts on each default
    // payment bounds the signed survival coefficients by |w(a)|+|w(b)|+TV(w).
    let slope_tv = (3. * max_df + var) * fractions + max_df * (fractions + rebate);
    let loss_tv = count * loss * (2. * max_df + var);
    let p = law.exercise_prior(e, e, 0., AffineCondition::State(0.))?.0;
    let survival_end = match convention {
        AffineCdsConvention::Contract {
            premium_entitlement: crate::CdsPremiumEntitlement::PaymentDate,
            ..
        } => cds.latest_payment_date().max(cds.maturity()),
        AffineCdsConvention::IsdaHalfDay => {
            cds.latest_payment_date().add_days(-1).max(cds.maturity())
        }
        _ => cds.maturity(),
    };
    let loading = |day| -> Result<f64> {
        let u = law.operational_span_over(e, years(law.reference_date(), day), years(ep, day))?;
        Ok(ql_math::cir_riccati(p.kappa, p.sigma, u)
            .map_err(AffineSurvivalError::from)?
            .b)
    };
    // CIR B is increasing. Even under ISDA no state-dependent payment
    // uses survival before the day preceding protection start. Upfront
    // and rebate are constant in the exercise state.
    let first = cds.protection_start().add_days(-1);
    let min_loading = if first > ep { loading(first)? } else { 0. };
    let max_loading = loading(survival_end)?;
    let pay =
        finite((n * max_df * (loss + k * (2. * fractions + rebate) + o.upfront.abs())).to_f64())?;
    // Variation of the realized payoff before the first future event: only
    // default payment/elapsed accrual can move. A gap before protection pays neither.
    let gap = first > ep;
    let slope = affine_discount_segment(d, 0.)?.1.abs();
    let time_var = if gap {
        0.
    } else {
        let prorata = !matches!(
            convention,
            AffineCdsConvention::Contract {
                default_premium: crate::CdsDefaultPremium::None
                    | crate::CdsDefaultPremium::FullCoupon,
                ..
            }
        );
        (n * max_df * (slope * (loss + k * fractions) + if prorata { 2.1 * k } else { 0. }))
            .to_f64()
    };
    // With no protection gap, coincident accrual/payment dates, and falling
    // DFs, moving a default earlier never hurts a protection buyer if loss
    // covers the largest default premium. Larger raw CIR state advances default.
    let monotone = cds.protection_start() == ep
        && same_pay
        && decreasing_df
        && matches!(convention, AffineCdsConvention::Contract { .. })
        && (matches!(
            convention,
            AffineCdsConvention::Contract {
                default_premium: crate::CdsDefaultPremium::None,
                ..
            }
        ) || loss >= k * max_frac);
    Ok(Bounds {
        pay,
        variation: finite((n * (loss_tv + k * slope_tv)).to_f64())?,
        slope_variation: finite((n * slope_tv).to_f64())?,
        min_loading,
        max_loading,
        earliest,
        monotone,
        initial_variation: time_var,
        credit_end: years(law.reference_date(), survival_end),
    })
}

fn fep(
    cds: &DatedAffineSurvival<f64>,
    d: &IsdaDiscount,
    cond: AffineCondition<f64>,
    o: &DatedAffineCdsOption,
) -> Result<f64> {
    if o.pre_exercise == CdsOptionDefault::Knockout
        || d.reference_date() == o.exercise
        || o.recovery == 1.
    {
        return Ok(0.);
    }
    let n = Wide::from_f64(o.notional);
    if o.pre_exercise == CdsOptionDefault::PayerAtExercise {
        let (df, _) = affine_discount_segment(d, years(d.reference_date(), o.exercise))?;
        return Ok(cds
            .interval_dates(d.reference_date(), d.reference_date(), o.exercise, cond)?
            .discounted_mass(df, 1. - o.recovery, n)?);
    }
    let clock = AffineCashClock::new(d, cds);
    let time = years(d.reference_date(), o.exercise);
    let mut left = 0.;
    let mut v = 0.;
    for right in clock.between(0., time).chain([time]) {
        let window = clock.window(left, right);
        let (ld, r) = affine_discount_segment(d, left)?;
        v += affine_default_cash_segment(
            cds,
            cond,
            window,
            AffineDefaultCash {
                log_discount_start: ld,
                log_discount_increment: r * window[4],
                payout_start: 1. - o.recovery,
                payout_end: 1. - o.recovery,
                scale: n,
            },
        )?;
        left = right;
    }
    finite(v)
}

/// Price from the actual signed CDS cash at exercise under its survivor-tilted
/// raw CIR state law. Funding is deterministic. A future CDS upfront is the
/// original exercise-contingent contractual payment, not today's option premium.
pub fn price_dated_affine_cds_option(
    cds: &DatedCds,
    opt: &DatedAffineCdsOption,
    discount: &IsdaDiscount,
    law: &DatedAffineSurvival,
    condition: AffineCondition<f64>,
    convention: AffineCdsConvention,
    accuracy: AffineCdsOptionAccuracy,
) -> Result<AffineCdsOptionValue> {
    let eval = discount.reference_date();
    let ep = opt.exercise;
    let o = opt;
    if !discount.valid()
        || law.day_counter() != &DayCounter::Act365Fixed
        || eval < law.reference_date()
        || ep > cds.protection_start()
        || ep >= cds.latest_payment_date()
        || cds.trade_date() > ep
        || !o.notional.is_finite()
        || o.notional <= 0.
        || !o.running_spread.is_finite()
        || o.running_spread < 0.
        || !o.upfront.is_finite()
        || !(0. ..=1.).contains(&o.recovery)
        || o.side == ProtectionSide::Seller && o.pre_exercise != CdsOptionDefault::Knockout
        || !accuracy.absolute_tolerance.is_finite()
        || accuracy.absolute_tolerance <= 0.
        || accuracy.max_evaluations == 0
        || matches!(condition,AffineCondition::State(x) if !x.is_finite()||x<0.)
    {
        return Err(AffineCdsOptionError::Input);
    }
    if ep < eval || ep == eval && !o.include_exercise_today {
        return Ok(AffineCdsOptionValue::empty());
    }
    let (s, e) = (
        years(law.reference_date(), eval),
        years(law.reference_date(), ep),
    );
    let surv = law
        .interval_dates(eval, ep, ep, condition)?
        .log_survival_to_left;
    let d = rebase(discount, ep)?;
    let ld = affine_discount_segment(discount, years(eval, ep))?.0;
    let beta = ql_math::scaled_math::scaled_exp(Wide::from_f64(surv) + Wide::from_f64(ld));
    let front = fep(law, discount, condition, o)?;
    let bd = bounds(cds, o, &d, law, e, beta, convention)?;
    let mut marks = Marks {
        cds,
        opt,
        convention,
        law: law.for_state_risk(accuracy.max_evaluations.min(65_536))?,
        disc: d.map(Dual::from_f64),
        scale: beta,
        cache: BTreeMap::new(),
        remaining: accuracy.max_evaluations,
    };
    let (p, x, dt, b, bp) = law.exercise_prior(s, e, years(eval, ep), condition)?;
    let money = bd
        .pay
        .max(bd.slope_variation * 0.01)
        .max(accuracy.absolute_tolerance);
    let dist = measure::ExerciseLaw::new(
        p,
        x,
        dt,
        b,
        bp,
        (accuracy.absolute_tolerance / money * 0.02).min(1e-14),
        accuracy.max_evaluations,
    )?;
    let mut out = region::price(&mut marks, dist, &bd, law, e, accuracy)?;
    out.survival_to_exercise = surv.exp();
    out.front_end_protection_npv = front;
    out.npv = finite(out.knockout_npv + front)?;
    out.evaluations = marks.cache.len();
    Ok(out)
}
