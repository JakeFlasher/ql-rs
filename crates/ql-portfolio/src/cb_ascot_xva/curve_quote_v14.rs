//! Multi-pillar curve quote calibration and quote-space risk pullbacks.
//!
//! The implementation deliberately keeps the calibration order explicit: a
//! pillar is solved only after all earlier pillars in its block have been
//! populated.  The scalar residual is evaluated with the same resolved
//! schedules as the returned curves; quote derivatives are then lifted through
//! the scalar implicit equation rather than through solver iterations.

use ql_ad::{Dual, Dual2, Real};
use ql_curves::{DiscountCurve, YieldTermStructure};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Clone, Debug, PartialEq)]
pub enum ConvertibleCurveRoleV14 {
    Discount,
    Projection,
    Credit {
        issuer_id: String,
        recovery: f64,
        discount_curve: usize,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCurveBlockV14 {
    pub id: String,
    pub role: ConvertibleCurveRoleV14,
    pub pillar_dates: Vec<Date>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCurveCouponV14 {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub payment_date: Date,
    pub accrual_fraction: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ConvertibleCurveHelperV14 {
    Deposit {
        curve: usize,
        start: Date,
        end: Date,
        accrual: f64,
    },
    OisSwap {
        discount_curve: usize,
        start: Date,
        fixed: Vec<ConvertibleCurveCouponV14>,
        floating: Vec<ConvertibleCurveCouponV14>,
    },
    IrsSwap {
        discount_curve: usize,
        projection_curve: usize,
        fixed: Vec<ConvertibleCurveCouponV14>,
        floating: Vec<ConvertibleCurveCouponV14>,
    },
    ParCds {
        credit_curve: usize,
        step_in: Date,
        cash_settlement: Date,
        coupons: Vec<ConvertibleCurveCouponV14>,
        accrued_rebate: f64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum ConvertibleCurveQuoteSlotV14 {
    Pillar {
        curve: usize,
        pillar: usize,
        helper: ConvertibleCurveHelperV14,
    },
    Volatility {
        factor_id: String,
        unit: ql_xva::BucketedVolQuoteUnitV14,
    },
    Spot {
        equity_id: String,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCurveQuoteSpecV14 {
    pub as_of: Date,
    pub currency: ccb::Currency,
    pub curves: Vec<ConvertibleCurveBlockV14>,
    pub quote_ids: Vec<String>,
    pub quote_units: Vec<f64>,
    pub slots: Vec<ConvertibleCurveQuoteSlotV14>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCurveBootstrapConfigV14 {
    pub coordinate_brackets: Vec<[f64; 2]>,
    pub root_coordinate_tolerance: f64,
    pub residual_tolerance: f64,
    pub max_iterations: usize,
    pub max_scaled_condition: f64,
}

#[derive(Clone, Debug, Error, PartialEq)]
pub enum ConvertibleCurveQuoteErrorV14 {
    #[error("invalid curve quote input: {0}")]
    InvalidInput(String),
    #[error("curve quote helpers are not in a triangular order")]
    InvalidTriangularOrder,
    #[error("curve quote bootstrap failed at pillar {pillar}")]
    BootstrapFailed { pillar: usize },
    #[error("non-finite curve quote coordinate at pillar {pillar}")]
    NonFinite { pillar: usize },
    #[error("singular curve quote equation at pillar {pillar}")]
    Singular { pillar: usize },
    #[error("curve quote calibration is ill-conditioned")]
    IllConditioned,
    #[error("unsupported derivative order")]
    UnsupportedDerivativeOrder,
    #[error("curve quote risk is not differentiable on the requested point")]
    NonDifferentiable,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCurveSetV14<T: Real> {
    pub discount_and_projection: Vec<DiscountCurve<T>>,
    pub credit: Vec<ql_credit::SurvivalProbabilityCurve<T>>,
    pub external_quotes: Vec<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCurveQuotePullbackV14<const Q: usize> {
    pub spec: ConvertibleCurveQuoteSpecV14,
    pub quote_values: [f64; Q],
    pub curves: ConvertibleCurveSetV14<Dual2<Q>>,
    pub pillar_jets: Vec<Dual2<Q>>,
    pub max_normalized_root_correction: f64,
    pub max_scaled_solve_residual: f64,
    pub scaled_condition: f64,
}

fn year(as_of: Date, date: Date) -> f64 {
    DayCounter::Act365Fixed.year_fraction(as_of, date, None, None)
}

fn discount_at<T: Real>(curve: &DiscountCurve<T>, as_of: Date, date: Date) -> T {
    curve.discount_factor(year(as_of, date))
}

fn coupon_alpha(as_of: Date, c: &ConvertibleCurveCouponV14) -> f64 {
    if c.accrual_fraction > 0.0 {
        c.accrual_fraction
    } else {
        year(as_of, c.accrual_end) - year(as_of, c.accrual_start)
    }
}

fn non_credit_block_index(
    spec: &ConvertibleCurveQuoteSpecV14,
    compact: usize,
) -> Result<usize, ConvertibleCurveQuoteErrorV14> {
    spec.curves
        .iter()
        .enumerate()
        .filter(|(_, b)| !matches!(b.role, ConvertibleCurveRoleV14::Credit { .. }))
        .nth(compact)
        .map(|(i, _)| i)
        .ok_or(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder)
}

pub(super) fn credit_block_index(
    spec: &ConvertibleCurveQuoteSpecV14,
    compact: usize,
) -> Result<usize, ConvertibleCurveQuoteErrorV14> {
    spec.curves
        .iter()
        .enumerate()
        .filter(|(_, b)| matches!(b.role, ConvertibleCurveRoleV14::Credit { .. }))
        .nth(compact)
        .map(|(i, _)| i)
        .ok_or(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder)
}

fn validate_coupon_schedule(
    as_of: Date,
    coupons: &[ConvertibleCurveCouponV14],
    label: &str,
) -> Result<(), ConvertibleCurveQuoteErrorV14> {
    if coupons.is_empty()
        || coupons.iter().any(|c| {
            c.accrual_start < as_of
                || c.accrual_start >= c.accrual_end
                || c.accrual_end > c.payment_date
                || c.payment_date <= as_of
                || !c.accrual_fraction.is_finite()
                || c.accrual_fraction < 0.0
        })
        || coupons
            .windows(2)
            .any(|w| w[1].payment_date <= w[0].payment_date)
    {
        return Err(ConvertibleCurveQuoteErrorV14::InvalidInput(format!(
            "empty or unordered {label} schedule"
        )));
    }
    Ok(())
}

fn set_builder<T: Real>(
    spec: &ConvertibleCurveQuoteSpecV14,
    block_values: &[Vec<T>],
    external_quotes: Vec<T>,
) -> Result<ConvertibleCurveSetV14<T>, ConvertibleCurveQuoteErrorV14> {
    let mut discount = Vec::new();
    let mut credit = Vec::new();
    for (i, block) in spec.curves.iter().enumerate() {
        match block.role {
            ConvertibleCurveRoleV14::Discount | ConvertibleCurveRoleV14::Projection => {
                let times: Vec<_> = block
                    .pillar_dates
                    .iter()
                    .map(|d| year(spec.as_of, *d))
                    .collect();
                let c = DiscountCurve::try_new(spec.as_of, times, block_values[i].clone())
                    .map_err(|e| ConvertibleCurveQuoteErrorV14::InvalidInput(e.to_string()))?;
                discount.push(c);
            }
            ConvertibleCurveRoleV14::Credit { .. } => {
                let times: Vec<_> = block
                    .pillar_dates
                    .iter()
                    .map(|d| year(spec.as_of, *d))
                    .collect();
                let c = ql_credit::SurvivalProbabilityCurve::try_new(
                    spec.as_of,
                    times,
                    block_values[i].clone(),
                )
                .map_err(|e| ConvertibleCurveQuoteErrorV14::InvalidInput(e.to_string()))?;
                credit.push(c);
            }
        }
    }
    Ok(ConvertibleCurveSetV14 {
        discount_and_projection: discount,
        credit,
        external_quotes,
    })
}

fn quote_residual<T: Real>(
    spec: &ConvertibleCurveQuoteSpecV14,
    helper: &ConvertibleCurveHelperV14,
    quote: T,
    curves: &ConvertibleCurveSetV14<T>,
) -> Result<T, ConvertibleCurveQuoteErrorV14> {
    let dcurve = |i: usize| {
        curves
            .discount_and_projection
            .get(i)
            .ok_or(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder)
    };
    let coupon_discount_sum = |curve: &DiscountCurve<T>, coupons: &[ConvertibleCurveCouponV14]| {
        coupons.iter().fold(T::zero(), |sum, c| {
            sum + T::from_f64(coupon_alpha(spec.as_of, c))
                * discount_at(curve, spec.as_of, c.payment_date)
        })
    };
    match helper {
        ConvertibleCurveHelperV14::Deposit {
            curve,
            start,
            end,
            accrual,
        } => {
            let c = dcurve(*curve)?;
            let ds = discount_at(c, spec.as_of, *start);
            let de = discount_at(c, spec.as_of, *end);
            Ok(ds - (T::one() + quote * *accrual) * de)
        }
        ConvertibleCurveHelperV14::OisSwap {
            discount_curve,
            fixed,
            floating,
            ..
        } => {
            let c = dcurve(*discount_curve)?;
            let mut float_leg = T::zero();
            for cpn in floating {
                let a = discount_at(c, spec.as_of, cpn.accrual_start);
                let b = discount_at(c, spec.as_of, cpn.accrual_end);
                if cpn.payment_date == cpn.accrual_end {
                    float_leg += a - b;
                } else {
                    let df = discount_at(c, spec.as_of, cpn.payment_date);
                    float_leg += (a / b - T::one()) * df;
                }
            }
            Ok(float_leg - quote * coupon_discount_sum(c, fixed))
        }
        ConvertibleCurveHelperV14::IrsSwap {
            discount_curve,
            projection_curve,
            fixed,
            floating,
        } => {
            let d = dcurve(*discount_curve)?;
            let p = dcurve(*projection_curve)?;
            let mut float_leg = T::zero();
            for c in floating {
                let a = discount_at(p, spec.as_of, c.accrual_start);
                let b = discount_at(p, spec.as_of, c.accrual_end);
                let df = discount_at(d, spec.as_of, c.payment_date);
                float_leg += (a / b - T::one()) * df;
            }
            Ok(float_leg - quote * coupon_discount_sum(d, fixed))
        }
        ConvertibleCurveHelperV14::ParCds {
            credit_curve,
            cash_settlement,
            coupons,
            accrued_rebate,
            ..
        } => {
            let c = curves
                .credit
                .get(*credit_curve)
                .ok_or(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder)?;
            let credit_block = credit_block_index(spec, *credit_curve)?;
            let (recovery, discount_block) = match &spec.curves[credit_block].role {
                ConvertibleCurveRoleV14::Credit {
                    recovery,
                    discount_curve,
                    ..
                } => (*recovery, *discount_curve),
                _ => return Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder),
            };
            let discount = dcurve(locate_curve_index(spec, discount_block)?)?;
            let payment_times: Vec<_> = coupons
                .iter()
                .map(|x| year(spec.as_of, x.payment_date))
                .collect();
            let accruals: Vec<_> = coupons
                .iter()
                .map(|x| coupon_alpha(spec.as_of, x))
                .collect();
            let cds = ql_credit::CreditDefaultSwap {
                side: ql_credit::ProtectionSide::Buyer,
                notional: 1.0,
                running_spread: quote.val(),
                recovery_rate: recovery,
                payment_times,
                accrual_fractions: accruals,
            };
            // The credit engine's quote is scalar in the running coupon.  For
            // quote AD, re-form the premium cash leg with `quote` so the direct
            // quote derivative is retained.  The checked entry point preserves
            // typed schedule/annuity failures instead of manufacturing NaNs.
            let value = ql_credit::IsdaCdsEngine::try_price(&cds, discount, c)
                .map_err(|e| ConvertibleCurveQuoteErrorV14::InvalidInput(e.to_string()))?;
            let direct = value.protection_leg_npv - quote * value.risky_annuity
                + T::from_f64(*accrued_rebate)
                    * discount_at(discount, spec.as_of, *cash_settlement);
            Ok(direct)
        }
    }
}

fn scalar_residual(
    spec: &ConvertibleCurveQuoteSpecV14,
    helper: &ConvertibleCurveHelperV14,
    quote: f64,
    block_values: &[Vec<f64>],
) -> Result<f64, ConvertibleCurveQuoteErrorV14> {
    let curves = set_builder(spec, block_values, Vec::new())?;
    Ok(quote_residual(spec, helper, quote, &curves)?.val())
}

pub(super) fn locate_curve_index(
    spec: &ConvertibleCurveQuoteSpecV14,
    block: usize,
) -> Result<usize, ConvertibleCurveQuoteErrorV14> {
    let role = spec
        .curves
        .get(block)
        .ok_or(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder)?
        .role
        .clone();
    match role {
        ConvertibleCurveRoleV14::Credit { .. } => {
            Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder)
        }
        _ => Ok(spec.curves[..block]
            .iter()
            .filter(|b| !matches!(b.role, ConvertibleCurveRoleV14::Credit { .. }))
            .count()),
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_coordinate(
    spec: &ConvertibleCurveQuoteSpecV14,
    helper: &ConvertibleCurveHelperV14,
    quote: f64,
    values: &mut [Vec<f64>],
    block: usize,
    pillar: usize,
    config: &ConvertibleCurveBootstrapConfigV14,
    slot: usize,
) -> Result<(f64, f64, f64, f64), ConvertibleCurveQuoteErrorV14> {
    let bracket = config.coordinate_brackets.get(slot).copied().unwrap_or(
        if matches!(
            spec.curves[block].role,
            ConvertibleCurveRoleV14::Credit { .. }
        ) {
            [1e-10, 5.0]
        } else {
            [1e-6, 2.0]
        },
    );
    if !bracket[0].is_finite() || !bracket[1].is_finite() || bracket[0] >= bracket[1] {
        return Err(ConvertibleCurveQuoteErrorV14::InvalidInput(
            "invalid coordinate bracket".into(),
        ));
    }
    let tolerance = config.residual_tolerance.max(1e-14);
    let mut lo = bracket[0];
    let mut hi = bracket[1];
    values[block][pillar] = lo;
    let mut flo = scalar_residual(spec, helper, quote, values)?;
    values[block][pillar] = hi;
    let mut fhi = scalar_residual(spec, helper, quote, values)?;
    if !flo.is_finite() || !fhi.is_finite() {
        return Err(ConvertibleCurveQuoteErrorV14::BootstrapFailed { pillar: slot });
    }
    if flo.abs() <= tolerance {
        values[block][pillar] = lo;
        let d = coordinate_derivative(spec, helper, quote, values, block, pillar, lo, slot)?;
        return Ok((lo, 0.0, 0.0, d));
    }
    if fhi.abs() <= tolerance {
        values[block][pillar] = hi;
        let d = coordinate_derivative(spec, helper, quote, values, block, pillar, hi, slot)?;
        return Ok((hi, 0.0, 0.0, d));
    }
    if flo.signum() == fhi.signum() {
        values[block][pillar] = 0.5 * (lo + hi);
        return Err(ConvertibleCurveQuoteErrorV14::BootstrapFailed { pillar: slot });
    }

    let mut x = 0.5 * (lo + hi);
    let mut fx = {
        values[block][pillar] = x;
        scalar_residual(spec, helper, quote, values)?
    };
    for _ in 0..config.max_iterations.max(8) {
        if fx.abs() <= tolerance {
            break;
        }
        let derivative =
            coordinate_derivative(spec, helper, quote, values, block, pillar, x, slot)?;
        let mut candidate = if derivative.is_finite() && derivative.abs() >= 1e-14 {
            x - fx / derivative
        } else {
            f64::NAN
        };
        if !candidate.is_finite() || candidate <= lo || candidate >= hi {
            candidate = 0.5 * (lo + hi);
        }
        values[block][pillar] = candidate;
        let fc = scalar_residual(spec, helper, quote, values)?;
        if !fc.is_finite() {
            return Err(ConvertibleCurveQuoteErrorV14::BootstrapFailed { pillar: slot });
        }
        if fc.abs() <= tolerance {
            x = candidate;
            break;
        }
        if flo.signum() == fc.signum() {
            lo = candidate;
            flo = fc;
        } else {
            hi = candidate;
            fhi = fc;
        }
        debug_assert!(flo.signum() != fhi.signum());
        x = candidate;
        fx = fc;
        values[block][pillar] = x;
        if (hi - lo).abs() <= config.root_coordinate_tolerance.max(1e-14) {
            break;
        }
    }
    values[block][pillar] = x;
    let f = scalar_residual(spec, helper, quote, values)?;
    let derivative = coordinate_derivative(spec, helper, quote, values, block, pillar, x, slot)?;
    if !x.is_finite() || !f.is_finite() || !derivative.is_finite() || derivative.abs() < 1e-14 {
        return Err(ConvertibleCurveQuoteErrorV14::BootstrapFailed { pillar: slot });
    }
    Ok((x, (f / derivative).abs(), f.abs(), derivative))
}

#[allow(clippy::too_many_arguments)]
fn coordinate_derivative(
    spec: &ConvertibleCurveQuoteSpecV14,
    helper: &ConvertibleCurveHelperV14,
    quote: f64,
    values: &[Vec<f64>],
    block: usize,
    pillar: usize,
    root: f64,
    slot: usize,
) -> Result<f64, ConvertibleCurveQuoteErrorV14> {
    let mut dual_values: Vec<Vec<Dual<1>>> = values
        .iter()
        .map(|row| row.iter().copied().map(Dual::from_value).collect())
        .collect();
    dual_values[block][pillar] = Dual::variable(root, 0);
    let curves = set_builder(spec, &dual_values, Vec::new())?;
    let residual = quote_residual(spec, helper, Dual::from_value(quote), &curves)?;
    if !residual.val.is_finite() || !residual.d[0].is_finite() {
        return Err(ConvertibleCurveQuoteErrorV14::BootstrapFailed { pillar: slot });
    }
    Ok(residual.d[0])
}

fn validate_spec<const Q: usize>(
    spec: &ConvertibleCurveQuoteSpecV14,
    quotes: &[f64; Q],
    config: &ConvertibleCurveBootstrapConfigV14,
) -> Result<(), ConvertibleCurveQuoteErrorV14> {
    if spec.curves.is_empty()
        || spec.quote_ids.len() != Q
        || spec.quote_units.len() != Q
        || spec.slots.len() != Q
        || quotes.iter().any(|x| !x.is_finite())
        || spec
            .quote_ids
            .iter()
            .enumerate()
            .any(|(i, id)| id.trim().is_empty() || spec.quote_ids[..i].iter().any(|x| x == id))
        || spec.quote_units.iter().any(|x| !x.is_finite() || *x <= 0.0)
        || config.max_iterations == 0
        || !config.root_coordinate_tolerance.is_finite()
        || !config.residual_tolerance.is_finite()
        || !config.max_scaled_condition.is_finite()
        || config.root_coordinate_tolerance <= 0.0
        || config.residual_tolerance <= 0.0
        || config.max_scaled_condition < 1.0
    {
        return Err(ConvertibleCurveQuoteErrorV14::InvalidInput(
            "invalid quote registry or bootstrap configuration".into(),
        ));
    }
    let mut curve_ids = std::collections::BTreeSet::new();
    for (i, c) in spec.curves.iter().enumerate() {
        if c.id.trim().is_empty()
            || !curve_ids.insert(&c.id)
            || c.pillar_dates.is_empty()
            || c.pillar_dates.iter().any(|d| *d <= spec.as_of)
            || c.pillar_dates.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(ConvertibleCurveQuoteErrorV14::InvalidInput(format!(
                "invalid pillar dates in curve {i}"
            )));
        }
        if let ConvertibleCurveRoleV14::Credit {
            recovery,
            discount_curve,
            issuer_id,
        } = &c.role
        {
            if issuer_id.trim().is_empty()
                || !recovery.is_finite()
                || !(0.0..1.0).contains(recovery)
                || *discount_curve >= spec.curves.len()
            {
                return Err(ConvertibleCurveQuoteErrorV14::InvalidInput(
                    "invalid credit curve role".into(),
                ));
            }
            if *discount_curve >= spec.curves.len()
                || *discount_curve >= i
                || matches!(
                    spec.curves[*discount_curve].role,
                    ConvertibleCurveRoleV14::Credit { .. }
                )
            {
                return Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder);
            }
        }
    }
    let mut seen_pillars = std::collections::BTreeSet::new();
    for slot in &spec.slots {
        match slot {
            ConvertibleCurveQuoteSlotV14::Pillar {
                curve,
                pillar,
                helper,
            } => {
                let block = spec
                    .curves
                    .get(*curve)
                    .ok_or(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder)?;
                if *pillar >= block.pillar_dates.len() || !seen_pillars.insert((*curve, *pillar)) {
                    return Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder);
                }
                match helper {
                    ConvertibleCurveHelperV14::Deposit {
                        curve: dep_curve,
                        start,
                        end,
                        accrual,
                    } => {
                        if !matches!(block.role, ConvertibleCurveRoleV14::Discount)
                            || *dep_curve != locate_curve_index(spec, *curve)?
                            || *start < spec.as_of
                            || *end <= *start
                            || !accrual.is_finite()
                            || *accrual <= 0.0
                        {
                            return Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder);
                        }
                    }
                    ConvertibleCurveHelperV14::OisSwap {
                        discount_curve,
                        start,
                        fixed,
                        floating,
                    } => {
                        if !(*start >= spec.as_of
                            && floating
                                .first()
                                .is_some_and(|first| first.accrual_start == *start))
                        {
                            return Err(ConvertibleCurveQuoteErrorV14::InvalidInput(
                                "OIS start must match first floating accrual start".into(),
                            ));
                        }
                        validate_coupon_schedule(spec.as_of, fixed, "OIS fixed")?;
                        validate_coupon_schedule(spec.as_of, floating, "OIS floating")?;
                        if !matches!(block.role, ConvertibleCurveRoleV14::Discount)
                            || *discount_curve != locate_curve_index(spec, *curve)?
                        {
                            return Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder);
                        }
                    }
                    ConvertibleCurveHelperV14::IrsSwap {
                        discount_curve,
                        projection_curve,
                        fixed,
                        floating,
                    } => {
                        validate_coupon_schedule(spec.as_of, fixed, "IRS fixed")?;
                        validate_coupon_schedule(spec.as_of, floating, "IRS floating")?;
                        if !matches!(block.role, ConvertibleCurveRoleV14::Projection)
                            || *projection_curve != locate_curve_index(spec, *curve)?
                            || *discount_curve >= spec.curves.len()
                        {
                            return Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder);
                        }
                        let db = non_credit_block_index(spec, *discount_curve)?;
                        if db >= *curve {
                            return Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder);
                        }
                    }
                    ConvertibleCurveHelperV14::ParCds {
                        credit_curve,
                        step_in,
                        cash_settlement,
                        coupons,
                        accrued_rebate,
                    } => {
                        validate_coupon_schedule(spec.as_of, coupons, "CDS coupon")?;
                        if !matches!(block.role, ConvertibleCurveRoleV14::Credit { .. })
                            || !accrued_rebate.is_finite()
                            || *step_in < spec.as_of
                            || *cash_settlement < *step_in
                        {
                            return Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder);
                        }
                        let expected = spec.curves[..=*curve]
                            .iter()
                            .filter(|b| matches!(b.role, ConvertibleCurveRoleV14::Credit { .. }))
                            .count()
                            - 1;
                        if *credit_curve != expected {
                            return Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder);
                        }
                        let credit_role = match &block.role {
                            ConvertibleCurveRoleV14::Credit { discount_curve, .. } => {
                                *discount_curve
                            }
                            _ => unreachable!(),
                        };
                        if credit_role >= *curve
                            || matches!(
                                spec.curves[credit_role].role,
                                ConvertibleCurveRoleV14::Credit { .. }
                            )
                        {
                            return Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder);
                        }
                    }
                }
            }
            ConvertibleCurveQuoteSlotV14::Volatility { factor_id, .. }
                if factor_id.trim().is_empty() =>
            {
                return Err(ConvertibleCurveQuoteErrorV14::InvalidInput(
                    "empty volatility factor id".into(),
                ));
            }
            ConvertibleCurveQuoteSlotV14::Spot { equity_id } if equity_id.trim().is_empty() => {
                return Err(ConvertibleCurveQuoteErrorV14::InvalidInput(
                    "empty spot equity id".into(),
                ));
            }
            _ => {}
        }
    }
    if spec
        .curves
        .iter()
        .enumerate()
        .any(|(i, c)| (0..c.pillar_dates.len()).any(|p| !seen_pillars.contains(&(i, p))))
    {
        return Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder);
    }
    Ok(())
}

pub fn bootstrap_convertible_curve_quotes_v14<const Q: usize>(
    spec: &ConvertibleCurveQuoteSpecV14,
    quotes: [f64; Q],
    config: &ConvertibleCurveBootstrapConfigV14,
) -> Result<ConvertibleCurveQuotePullbackV14<Q>, ConvertibleCurveQuoteErrorV14> {
    validate_spec(spec, &quotes, config)?;
    let mut values: Vec<Vec<f64>> = spec
        .curves
        .iter()
        .map(|c| {
            vec![
                if matches!(c.role, ConvertibleCurveRoleV14::Credit { .. }) {
                    0.01
                } else {
                    0.98
                };
                c.pillar_dates.len()
            ]
        })
        .collect();
    let mut dual_values: Vec<Vec<Dual2<Q>>> = values
        .iter()
        .map(|v| v.iter().map(|x| Dual2::from_value(*x)).collect())
        .collect();
    let mut correction: f64 = 0.0;
    let mut scaled_residual: f64 = 0.0;
    let mut min_derivative = f64::INFINITY;
    let mut max_derivative: f64 = 0.0;
    let mut calibrated: Vec<Vec<bool>> = spec
        .curves
        .iter()
        .map(|c| vec![false; c.pillar_dates.len()])
        .collect();

    for (slot_idx, slot) in spec.slots.iter().enumerate() {
        let ConvertibleCurveQuoteSlotV14::Pillar {
            curve,
            pillar,
            helper,
        } = slot
        else {
            continue;
        };
        if *curve >= spec.curves.len()
            || *pillar >= spec.curves[*curve].pillar_dates.len()
            || calibrated[*curve][..*pillar].iter().any(|x| !*x)
        {
            return Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder);
        }
        match helper {
            ConvertibleCurveHelperV14::Deposit { curve: c, .. }
            | ConvertibleCurveHelperV14::OisSwap {
                discount_curve: c, ..
            } if *c != locate_curve_index(spec, *curve)? => {
                return Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder);
            }
            ConvertibleCurveHelperV14::IrsSwap {
                discount_curve,
                projection_curve,
                ..
            } => {
                let discount_block = non_credit_block_index(spec, *discount_curve)?;
                let projection_block = non_credit_block_index(spec, *projection_curve)?;
                if projection_block != *curve
                    || calibrated[discount_block].iter().any(|ready| !*ready)
                {
                    return Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder);
                }
            }
            ConvertibleCurveHelperV14::ParCds {
                credit_curve: c, ..
            } => {
                let credit_index = spec.curves[..*curve]
                    .iter()
                    .filter(|b| matches!(b.role, ConvertibleCurveRoleV14::Credit { .. }))
                    .count();
                if *c != credit_index {
                    return Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder);
                }
                let credit_block = credit_block_index(spec, *c)?;
                let discount_block = match &spec.curves[credit_block].role {
                    ConvertibleCurveRoleV14::Credit { discount_curve, .. } => *discount_curve,
                    _ => return Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder),
                };
                if calibrated[discount_block].iter().any(|ready| !*ready) {
                    return Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder);
                }
            }
            _ => {}
        }
        let (root, root_correction, root_residual, derivative) = solve_coordinate(
            spec,
            helper,
            quotes[slot_idx],
            &mut values,
            *curve,
            *pillar,
            config,
            slot_idx,
        )?;
        if !root.is_finite() {
            return Err(ConvertibleCurveQuoteErrorV14::NonFinite { pillar: slot_idx });
        }
        correction = correction.max(root_correction);
        scaled_residual = scaled_residual.max(root_residual);
        min_derivative = min_derivative.min(derivative.abs());
        max_derivative = max_derivative.max(derivative.abs());

        // Rebuild the already-calibrated prefix in the AD domain.  The target
        // coordinate is held constant while the residual is differentiated;
        // one Newton correction then supplies both first and second quote jets.
        let external: Vec<_> = quotes
            .iter()
            .enumerate()
            .map(|(i, q)| Dual2::variable(*q, i))
            .collect();
        dual_values[*curve][*pillar] = Dual2::from_value(root);
        let current_set = set_builder(spec, &dual_values, external.clone())?;
        let q = Dual2::variable(quotes[slot_idx], slot_idx);
        let residual = quote_residual(spec, helper, q, &current_set)?;
        let mut jet = Dual2::from_value(root) - residual / derivative;
        let residual_after = {
            dual_values[*curve][*pillar] = jet;
            let set = set_builder(spec, &dual_values, external)?;
            let out = quote_residual(spec, helper, q, &set)?;
            dual_values[*curve][*pillar] = Dual2::from_value(root);
            out
        };
        // A second pass catches the tiny scalar Newton remainder without
        // changing the converged primal root.
        jet -= residual_after / derivative;
        dual_values[*curve][*pillar] = jet;
        values[*curve][*pillar] = root;
        calibrated[*curve][*pillar] = true;
    }
    // Slots that are not pillars remain external quote coordinates.  A pillar
    // slot's quote is also retained in the external registry for exact binding.
    let external_quotes = quotes
        .iter()
        .enumerate()
        .map(|(i, q)| Dual2::variable(*q, i))
        .collect::<Vec<_>>();
    let curves = set_builder(spec, &dual_values, external_quotes)?;
    let pillars = dual_values.iter().flatten().copied().collect::<Vec<_>>();
    let condition = if !min_derivative.is_finite() {
        1.0
    } else if min_derivative > 0.0 {
        (max_derivative / min_derivative).max(1.0)
    } else {
        f64::INFINITY
    };
    if !condition.is_finite() || condition > config.max_scaled_condition {
        return Err(ConvertibleCurveQuoteErrorV14::IllConditioned);
    }
    if correction > config.root_coordinate_tolerance || scaled_residual > config.residual_tolerance
    {
        return Err(ConvertibleCurveQuoteErrorV14::BootstrapFailed { pillar: 0 });
    }
    Ok(ConvertibleCurveQuotePullbackV14 {
        spec: spec.clone(),
        quote_values: quotes,
        curves,
        pillar_jets: pillars,
        max_normalized_root_correction: correction,
        max_scaled_solve_residual: scaled_residual,
        scaled_condition: condition,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCurveQuoteRiskV14<const Q: usize> {
    pub channels: [Dual2<Q>; 10],
    pub horizon_times: Vec<f64>,
    pub exposure: Vec<Dual2<Q>>,
    pub initial_margin: Vec<Dual2<Q>>,
    pub non_differentiable: bool,
}

pub fn evaluate_convertible_curve_quote_risk_v14<const Q: usize>(
    market: &ConvertibleCurveQuotePullbackV14<Q>,
    evaluate_full_curves: impl FnOnce(
        &ConvertibleCurveSetV14<Dual2<Q>>,
    ) -> Result<
        ConvertibleCurveQuoteRiskV14<Q>,
        ConvertibleCurveQuoteErrorV14,
    >,
) -> Result<ConvertibleCurveQuoteRiskV14<Q>, ConvertibleCurveQuoteErrorV14> {
    if Q == 0 || market.quote_values.iter().any(|x| !x.is_finite()) {
        return Err(ConvertibleCurveQuoteErrorV14::InvalidInput(
            "empty/non-finite quote registry".into(),
        ));
    }
    let risk = evaluate_full_curves(&market.curves)?;
    if risk.horizon_times.len() != risk.exposure.len()
        || risk.horizon_times.len() != risk.initial_margin.len()
        || risk
            .horizon_times
            .iter()
            .any(|x| !x.is_finite() || *x < 0.0)
        || risk.horizon_times.windows(2).any(|w| w[1] <= w[0])
        || risk.exposure.iter().any(|x| {
            !(x.val.is_finite()
                && x.d1.iter().all(|d| d.is_finite())
                && x.d2.iter().flatten().all(|d| d.is_finite()))
        })
        || risk.initial_margin.iter().any(|x| {
            !(x.val.is_finite()
                && x.d1.iter().all(|d| d.is_finite())
                && x.d2.iter().flatten().all(|d| d.is_finite()))
        })
        || risk.channels.iter().any(|x| {
            !(x.val.is_finite()
                && x.d1.iter().all(|d| d.is_finite())
                && x.d2.iter().flatten().all(|d| d.is_finite()))
        })
    {
        return Err(ConvertibleCurveQuoteErrorV14::InvalidInput(
            "invalid horizon or curve-risk channels".into(),
        ));
    }
    if risk.non_differentiable {
        return Err(ConvertibleCurveQuoteErrorV14::NonDifferentiable);
    }
    Ok(risk)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deposit_quote_lifts_discount_pillar_to_dual2() {
        let as_of = Date::from_ymd(2024, 1, 1).unwrap();
        let end = as_of.add_days(365);
        let spec = ConvertibleCurveQuoteSpecV14 {
            as_of,
            currency: ccb::Currency::Usd,
            curves: vec![ConvertibleCurveBlockV14 {
                id: "usd-ois".into(),
                role: ConvertibleCurveRoleV14::Discount,
                pillar_dates: vec![end],
            }],
            quote_ids: vec!["dep-1y".into()],
            quote_units: vec![1.0],
            slots: vec![ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 0,
                pillar: 0,
                helper: ConvertibleCurveHelperV14::Deposit {
                    curve: 0,
                    start: as_of,
                    end,
                    accrual: 1.0,
                },
            }],
        };
        let result = bootstrap_convertible_curve_quotes_v14(
            &spec,
            [0.02],
            &ConvertibleCurveBootstrapConfigV14 {
                coordinate_brackets: vec![[0.5, 1.2]],
                root_coordinate_tolerance: 1e-8,
                residual_tolerance: 1e-10,
                max_iterations: 32,
                max_scaled_condition: 1e8,
            },
        )
        .unwrap();
        assert!(
            (result.curves.discount_and_projection[0].discounts[0].val - 1.0 / 1.02).abs() < 1e-8
        );
        assert!(result.pillar_jets[0].d1[0].is_finite());
    }

    #[test]
    fn risk_rejects_non_differentiable_margin_channels() {
        let as_of = Date::from_ymd(2024, 1, 1).unwrap();
        let end = as_of.add_days(365);
        let spec = ConvertibleCurveQuoteSpecV14 {
            as_of,
            currency: ccb::Currency::Usd,
            curves: vec![ConvertibleCurveBlockV14 {
                id: "usd".into(),
                role: ConvertibleCurveRoleV14::Discount,
                pillar_dates: vec![end],
            }],
            quote_ids: vec!["q".into()],
            quote_units: vec![1.0],
            slots: vec![ConvertibleCurveQuoteSlotV14::Pillar {
                curve: 0,
                pillar: 0,
                helper: ConvertibleCurveHelperV14::Deposit {
                    curve: 0,
                    start: as_of,
                    end,
                    accrual: 1.0,
                },
            }],
        };
        let market = bootstrap_convertible_curve_quotes_v14(
            &spec,
            [0.02],
            &ConvertibleCurveBootstrapConfigV14 {
                coordinate_brackets: vec![[0.5, 1.2]],
                root_coordinate_tolerance: 1e-8,
                residual_tolerance: 1e-10,
                max_iterations: 32,
                max_scaled_condition: 1e8,
            },
        )
        .unwrap();
        let error = evaluate_convertible_curve_quote_risk_v14(&market, |_| {
            Ok(ConvertibleCurveQuoteRiskV14 {
                channels: std::array::from_fn(|_| Dual2::from_value(0.0)),
                horizon_times: vec![1.0],
                exposure: vec![Dual2::from_value(0.0)],
                initial_margin: vec![Dual2::from_value(0.0)],
                non_differentiable: true,
            })
        })
        .unwrap_err();
        assert_eq!(error, ConvertibleCurveQuoteErrorV14::NonDifferentiable);
    }

    #[test]
    fn par_cds_uses_the_credit_role_discount_curve() {
        let as_of = Date::from_ymd(2024, 1, 1).unwrap();
        let end = as_of.add_days(365);
        let coupon = ConvertibleCurveCouponV14 {
            accrual_start: as_of,
            accrual_end: end,
            payment_date: end,
            accrual_fraction: 1.0,
        };
        let spec = ConvertibleCurveQuoteSpecV14 {
            as_of,
            currency: ccb::Currency::Usd,
            curves: vec![
                ConvertibleCurveBlockV14 {
                    id: "discount".into(),
                    role: ConvertibleCurveRoleV14::Discount,
                    pillar_dates: vec![end],
                },
                ConvertibleCurveBlockV14 {
                    id: "projection".into(),
                    role: ConvertibleCurveRoleV14::Projection,
                    pillar_dates: vec![end],
                },
                ConvertibleCurveBlockV14 {
                    id: "credit".into(),
                    role: ConvertibleCurveRoleV14::Credit {
                        issuer_id: "issuer".into(),
                        recovery: 0.4,
                        discount_curve: 1,
                    },
                    pillar_dates: vec![end],
                },
            ],
            quote_ids: vec!["dep".into(), "irs".into(), "cds".into()],
            quote_units: vec![1.0; 3],
            slots: vec![
                ConvertibleCurveQuoteSlotV14::Pillar {
                    curve: 0,
                    pillar: 0,
                    helper: ConvertibleCurveHelperV14::Deposit {
                        curve: 0,
                        start: as_of,
                        end,
                        accrual: 1.0,
                    },
                },
                ConvertibleCurveQuoteSlotV14::Pillar {
                    curve: 1,
                    pillar: 0,
                    helper: ConvertibleCurveHelperV14::IrsSwap {
                        discount_curve: 0,
                        projection_curve: 1,
                        fixed: vec![coupon.clone()],
                        floating: vec![coupon.clone()],
                    },
                },
                ConvertibleCurveQuoteSlotV14::Pillar {
                    curve: 2,
                    pillar: 0,
                    helper: ConvertibleCurveHelperV14::ParCds {
                        credit_curve: 0,
                        step_in: as_of,
                        cash_settlement: as_of.add_days(3),
                        coupons: vec![coupon],
                        accrued_rebate: 0.0,
                    },
                },
            ],
        };
        let result = bootstrap_convertible_curve_quotes_v14(
            &spec,
            [0.02, 0.03, 0.04],
            &ConvertibleCurveBootstrapConfigV14 {
                coordinate_brackets: vec![[0.5, 1.2], [0.5, 1.2], [1e-8, 1.0]],
                root_coordinate_tolerance: 1e-10,
                residual_tolerance: 1e-11,
                max_iterations: 64,
                max_scaled_condition: 1e10,
            },
        )
        .unwrap();
        let credit = &result.curves.credit[0];
        let cds = ql_credit::CreditDefaultSwap {
            side: ql_credit::ProtectionSide::Buyer,
            notional: 1.0,
            running_spread: 0.04,
            recovery_rate: 0.4,
            payment_times: vec![1.0],
            accrual_fractions: vec![1.0],
        };
        let value = ql_credit::IsdaCdsEngine::try_price(
            &cds,
            &result.curves.discount_and_projection[1],
            credit,
        )
        .unwrap();
        assert!(value.npv.val.abs() < 1e-9);
    }
}
