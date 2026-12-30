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
        /// Effective start of protection. Accrual runs from the coupon start.
        step_in: Date,
        cash_settlement: Date,
        coupons: Vec<ConvertibleCurveCouponV14>,
        /// Cash per unit notional paid to the buyer at settlement.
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
    /// Quote-coordinate scales: helpers consume `quote_values[i] / quote_units[i]`.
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

impl<const Q: usize> ConvertibleCurveQuotePullbackV14<Q> {
    /// Dimensionless helper Jacobian: active pillar rows, quote-slot columns.
    pub fn normalized_quote_jacobian(
        &self,
    ) -> Result<Vec<Vec<f64>>, ConvertibleCurveQuoteErrorV14> {
        normalized_quote_jacobian(&self.spec, &self.quote_values, &self.pillar_values()?)
    }

    fn pillar_values(&self) -> Result<Vec<Vec<f64>>, ConvertibleCurveQuoteErrorV14> {
        let mut offset = 0;
        let mut values = Vec::with_capacity(self.spec.curves.len());
        for block in &self.spec.curves {
            let end = offset + block.pillar_dates.len();
            let pillars = self
                .pillar_jets
                .get(offset..end)
                .ok_or(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder)?;
            values.push(pillars.iter().map(|p| p.val).collect());
            offset = end;
        }
        if offset != self.pillar_jets.len() {
            return Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder);
        }
        Ok(values)
    }

    // Dual2 equality checks the primal only. Include every first and second
    // derivative in the supplied quote coordinates, allowing signed zero.
    fn matches_binding(&self, other: &Self) -> bool {
        fn jets<const Q: usize>(
            m: &ConvertibleCurveQuotePullbackV14<Q>,
        ) -> impl Iterator<Item = &Dual2<Q>> {
            m.pillar_jets
                .iter()
                .chain(&m.curves.external_quotes)
                .chain(
                    m.curves
                        .discount_and_projection
                        .iter()
                        .flat_map(|c| &c.discounts),
                )
                .chain(m.curves.credit.iter().flat_map(|c| &c.hazard_rates))
        }
        self == other
            && jets(self)
                .zip(jets(other))
                .all(|(a, b)| a.d1 == b.d1 && a.d2 == b.d2)
    }

    pub(super) fn bound_quote_jacobian(
        &self,
        prepared: &Self,
    ) -> Result<Vec<Vec<f64>>, ConvertibleCurveQuoteErrorV14> {
        let mismatch =
            || ConvertibleCurveQuoteErrorV14::InvalidInput("curve quote binding mismatch".into());
        if !self.matches_binding(prepared) {
            return Err(mismatch());
        }
        // Both views may alias a pullback edited before grid preparation.
        // Lift the stored roots once without another solve or any unit pricing.
        let (expected, jacobian) = build_pullback(
            &self.spec,
            self.quote_values,
            CurveRoots::Replay(&self.pillar_values()?),
        )?;
        if !self.matches_binding(&expected) {
            return Err(mismatch());
        }
        Ok(jacobian)
    }
}

fn normalized_quote_jacobian<const Q: usize>(
    spec: &ConvertibleCurveQuoteSpecV14,
    quotes: &[f64; Q],
    values: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, ConvertibleCurveQuoteErrorV14> {
    if spec.slots.len() != Q
        || spec.quote_units.len() != Q
        || spec.quote_units.iter().any(|u| !u.is_finite() || *u <= 0.0)
    {
        return Err(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder);
    }
    let mut coordinates: Vec<Vec<Dual<Q>>> = values
        .iter()
        .map(|row| row.iter().copied().map(Dual::from_value).collect())
        .collect();
    for (column, slot) in spec.slots.iter().enumerate() {
        if let ConvertibleCurveQuoteSlotV14::Pillar { curve, pillar, .. } = slot {
            let coordinate = coordinates
                .get_mut(*curve)
                .and_then(|v| v.get_mut(*pillar))
                .ok_or(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder)?;
            // Native pillar p_j is represented by q_j = u_j p_j.
            coordinate.d[column] = 1.0 / spec.quote_units[column];
        }
    }
    let curves = set_builder(spec, &coordinates, Vec::new())?;
    let mut jacobian = Vec::new();
    for (row, slot) in spec.slots.iter().enumerate() {
        if let ConvertibleCurveQuoteSlotV14::Pillar { helper, .. } = slot {
            let u_i = spec.quote_units[row];
            // F_i = u_i f_i, F_tilde_i = F_i/u_i, q_j = u_j q_tilde_j.
            let residual =
                quote_residual(spec, helper, Dual::from_value(quotes[row] / u_i), &curves)? * u_i;
            let normalized: Vec<_> = residual
                .d
                .iter()
                .enumerate()
                .map(|(column, derivative)| (spec.quote_units[column] / u_i) * derivative)
                .collect();
            if normalized.iter().any(|v| !v.is_finite()) {
                return Err(ConvertibleCurveQuoteErrorV14::IllConditioned);
            }
            jacobian.push(normalized);
        }
    }
    Ok(jacobian)
}

fn year(as_of: Date, date: Date) -> f64 {
    DayCounter::Act365Fixed.year_fraction(as_of, date, None, None)
}

fn discount_at<T: Real>(curve: &DiscountCurve<T>, as_of: Date, date: Date) -> T {
    curve.discount_factor(year(as_of, date))
}

pub(super) fn coupon_alpha(as_of: Date, c: &ConvertibleCurveCouponV14) -> f64 {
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

fn validate_helper_terminal_date(
    bound: Date,
    helper: &ConvertibleCurveHelperV14,
) -> Result<(), ConvertibleCurveQuoteErrorV14> {
    let invalid = || ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder;
    let coupons_reach_bound =
        |fixed: &[ConvertibleCurveCouponV14], floating: &[ConvertibleCurveCouponV14]| {
            let mut max_end: Option<Date> = None;
            for coupon in fixed.iter().chain(floating.iter()) {
                if coupon.accrual_end > bound {
                    return false;
                }
                max_end = Some(max_end.map_or(coupon.accrual_end, |m| m.max(coupon.accrual_end)));
            }
            max_end == Some(bound)
        };
    match helper {
        ConvertibleCurveHelperV14::Deposit { start, end, .. } => {
            if *start > bound || *end != bound {
                return Err(invalid());
            }
        }
        ConvertibleCurveHelperV14::OisSwap {
            start,
            fixed,
            floating,
            ..
        } => {
            if *start > bound || !coupons_reach_bound(fixed, floating) {
                return Err(invalid());
            }
        }
        ConvertibleCurveHelperV14::IrsSwap {
            fixed, floating, ..
        } => {
            if !coupons_reach_bound(fixed, floating) {
                return Err(invalid());
            }
        }
        ConvertibleCurveHelperV14::ParCds { coupons, .. } => {
            if coupons.is_empty()
                || coupons.iter().any(|c| c.accrual_end > bound)
                || coupons
                    .iter()
                    .map(|c| c.accrual_end)
                    .max()
                    .is_none_or(|date| date < bound.add_days(-3))
            {
                return Err(invalid());
            }
        }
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

/// Unit buyer PV shared by scheduled CDS calibration and upfront hedge tapes.
pub(super) fn scheduled_cds<T: Real>(
    spec: &ConvertibleCurveQuoteSpecV14,
    curves: &ConvertibleCurveSetV14<T>,
    credit_curve: usize,
    (step_in, settlement): (Date, Date),
    coupons: &[ConvertibleCurveCouponV14],
    running: T,
    rebate: f64,
) -> Result<T, ConvertibleCurveQuoteErrorV14> {
    use ConvertibleCurveQuoteErrorV14::{InvalidInput, InvalidTriangularOrder};
    validate_coupon_schedule(spec.as_of, coupons, "CDS coupon")?;
    if step_in < spec.as_of
        || settlement < step_in
        || !running.all_lanes_finite()
        || !rebate.is_finite()
    {
        return Err(InvalidInput("invalid CDS dates or cash terms".into()));
    }
    let credit = curves
        .credit
        .get(credit_curve)
        .ok_or(InvalidTriangularOrder)?;
    let block = credit_block_index(spec, credit_curve)?;
    let ConvertibleCurveRoleV14::Credit {
        recovery,
        discount_curve,
        ..
    } = spec.curves[block].role
    else {
        return Err(InvalidTriangularOrder);
    };
    let discount = curves
        .discount_and_projection
        .get(locate_curve_index(spec, discount_curve)?)
        .ok_or(InvalidTriangularOrder)?;
    if discount.reference_date != spec.as_of {
        return Err(InvalidTriangularOrder);
    }
    let yf = |date| year(spec.as_of, date);
    let periods: Vec<_> = coupons
        .iter()
        .map(|c| (yf(c.accrual_start), yf(c.accrual_end)))
        .collect();
    let cds = ql_credit::CreditDefaultSwap {
        side: ql_credit::ProtectionSide::Buyer,
        notional: 1.0,
        running_spread: running.val(),
        recovery_rate: recovery,
        payment_times: coupons.iter().map(|c| yf(c.payment_date)).collect(),
        accrual_fractions: coupons
            .iter()
            .map(|c| coupon_alpha(spec.as_of, c))
            .collect(),
    };
    let value = ql_credit::IsdaCdsEngine::try_price_with_accruals(
        &cds,
        discount,
        credit,
        yf(step_in),
        &periods,
    )
    .map_err(|e| InvalidInput(e.to_string()))?;
    // Keep the direct quote derivative on the premium leg. The rebate
    // is already a cash amount per unit of notional.
    let pv = value.protection_leg_npv - running * value.risky_annuity
        + T::from_f64(rebate) * discount_at(discount, spec.as_of, settlement);
    if !pv.all_lanes_finite() {
        return Err(InvalidInput("non-finite CDS PV".into()));
    }
    Ok(pv)
}

/// Unit fixed-leg annuity and floating PV, in the discount curve currency.
pub(super) fn scheduled_swap_legs<T: Real>(
    as_of: Date,
    curves: &ConvertibleCurveSetV14<T>,
    discount_curve: usize,
    projection_curve: usize,
    fixed: &[ConvertibleCurveCouponV14],
    floating: &[ConvertibleCurveCouponV14],
) -> Result<(T, T), ConvertibleCurveQuoteErrorV14> {
    use ConvertibleCurveQuoteErrorV14::{InvalidInput, InvalidTriangularOrder};
    validate_coupon_schedule(as_of, fixed, "fixed coupon")?;
    validate_coupon_schedule(as_of, floating, "floating coupon")?;
    let curve = |index: usize| {
        curves
            .discount_and_projection
            .get(index)
            .filter(|c| c.reference_date == as_of)
            .ok_or(InvalidTriangularOrder)
    };
    let d = curve(discount_curve)?;
    let p = curve(projection_curve)?;
    let annuity = fixed.iter().fold(T::zero(), |sum, c| {
        sum + T::from_f64(coupon_alpha(as_of, c)) * discount_at(d, as_of, c.payment_date)
    });
    let mut float_leg = T::zero();
    for c in floating {
        let start = discount_at(p, as_of, c.accrual_start);
        let end = discount_at(p, as_of, c.accrual_end);
        if start.val() <= 0.0 || end.val() <= 0.0 {
            return Err(InvalidInput("non-positive projected discount".into()));
        }
        if discount_curve == projection_curve && c.payment_date == c.accrual_end {
            float_leg += start - end;
        } else {
            let df = discount_at(d, as_of, c.payment_date);
            if df.val() <= 0.0 {
                return Err(InvalidInput("non-positive payment discount".into()));
            }
            float_leg += if (start.val() - end.val()).abs() < f64::EPSILON.sqrt() * end.val() {
                ql_math::scaled_math::mul_ratio(df, start - end, end)
            } else {
                (start / end - T::one()) * df
            };
        }
    }
    if !annuity.all_lanes_finite() || annuity.val() <= 0.0 || !float_leg.all_lanes_finite() {
        return Err(InvalidInput("invalid scheduled swap cash flows".into()));
    }
    Ok((annuity, float_leg))
}

fn quote_residual<T: Real>(
    spec: &ConvertibleCurveQuoteSpecV14,
    helper: &ConvertibleCurveHelperV14,
    quote: T,
    curves: &ConvertibleCurveSetV14<T>,
) -> Result<T, ConvertibleCurveQuoteErrorV14> {
    match helper {
        ConvertibleCurveHelperV14::Deposit {
            curve,
            start,
            end,
            accrual,
        } => {
            let c = curves
                .discount_and_projection
                .get(*curve)
                .ok_or(ConvertibleCurveQuoteErrorV14::InvalidTriangularOrder)?;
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
            let (annuity, float_leg) = scheduled_swap_legs(
                spec.as_of,
                curves,
                *discount_curve,
                *discount_curve,
                fixed,
                floating,
            )?;
            Ok(float_leg - quote * annuity)
        }
        ConvertibleCurveHelperV14::IrsSwap {
            discount_curve,
            projection_curve,
            fixed,
            floating,
        } => {
            let (annuity, float_leg) = scheduled_swap_legs(
                spec.as_of,
                curves,
                *discount_curve,
                *projection_curve,
                fixed,
                floating,
            )?;
            Ok(float_leg - quote * annuity)
        }
        ConvertibleCurveHelperV14::ParCds {
            credit_curve,
            step_in,
            cash_settlement,
            coupons,
            accrued_rebate,
        } => scheduled_cds(
            spec,
            curves,
            *credit_curve,
            (*step_in, *cash_settlement),
            coupons,
            quote,
            *accrued_rebate,
        ),
    }
}

pub(crate) fn scheduled_helper_residual_v16<T: Real>(
    spec: &ConvertibleCurveQuoteSpecV14,
    helper: &ConvertibleCurveHelperV14,
    quote: T,
    curves: &ConvertibleCurveSetV14<T>,
) -> Result<T, ConvertibleCurveQuoteErrorV14> {
    if !quote.all_lanes_finite() {
        return Err(ConvertibleCurveQuoteErrorV14::InvalidInput(
            "non-finite scheduled helper quote".to_owned(),
        ));
    }
    let value = quote_residual(spec, helper, quote, curves)?;
    if !value.all_lanes_finite() {
        return Err(ConvertibleCurveQuoteErrorV14::InvalidInput(
            "non-finite scheduled helper residual".to_owned(),
        ));
    }
    Ok(value)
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

#[derive(Clone, Copy, Debug)]
struct CoordinateKey {
    block: usize,
    pillar: usize,
    slot: usize,
}

fn solve_coordinate(
    spec: &ConvertibleCurveQuoteSpecV14,
    helper: &ConvertibleCurveHelperV14,
    quote: f64,
    values: &mut [Vec<f64>],
    key: CoordinateKey,
    config: &ConvertibleCurveBootstrapConfigV14,
) -> Result<(f64, f64, f64, f64), ConvertibleCurveQuoteErrorV14> {
    let CoordinateKey {
        block,
        pillar,
        slot,
    } = key;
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
        let d = coordinate_derivative(
            spec,
            helper,
            quote,
            values,
            CoordinateKey {
                block,
                pillar,
                slot,
            },
            lo,
        )?;
        return Ok((lo, 0.0, 0.0, d));
    }
    if fhi.abs() <= tolerance {
        values[block][pillar] = hi;
        let d = coordinate_derivative(
            spec,
            helper,
            quote,
            values,
            CoordinateKey {
                block,
                pillar,
                slot,
            },
            hi,
        )?;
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
        let derivative = coordinate_derivative(
            spec,
            helper,
            quote,
            values,
            CoordinateKey {
                block,
                pillar,
                slot,
            },
            x,
        )?;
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
    let derivative = coordinate_derivative(
        spec,
        helper,
        quote,
        values,
        CoordinateKey {
            block,
            pillar,
            slot,
        },
        x,
    )?;
    if !x.is_finite() || !f.is_finite() || !derivative.is_finite() || derivative.abs() < 1e-14 {
        return Err(ConvertibleCurveQuoteErrorV14::BootstrapFailed { pillar: slot });
    }
    Ok((x, (f / derivative).abs(), f.abs(), derivative))
}

fn coordinate_derivative(
    spec: &ConvertibleCurveQuoteSpecV14,
    helper: &ConvertibleCurveHelperV14,
    quote: f64,
    values: &[Vec<f64>],
    key: CoordinateKey,
    root: f64,
) -> Result<f64, ConvertibleCurveQuoteErrorV14> {
    let CoordinateKey {
        block,
        pillar,
        slot,
    } = key;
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
    let mut seen_volatility = std::collections::BTreeSet::new();
    let mut seen_spots = std::collections::BTreeSet::new();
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
                validate_helper_terminal_date(block.pillar_dates[*pillar], helper)?;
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
            ConvertibleCurveQuoteSlotV14::Volatility { factor_id, .. } => {
                if factor_id.trim().is_empty() || !seen_volatility.insert(factor_id) {
                    return Err(ConvertibleCurveQuoteErrorV14::InvalidInput(
                        "empty or duplicate volatility factor id".into(),
                    ));
                }
            }
            ConvertibleCurveQuoteSlotV14::Spot { equity_id } => {
                if equity_id.trim().is_empty() || !seen_spots.insert(equity_id) {
                    return Err(ConvertibleCurveQuoteErrorV14::InvalidInput(
                        "empty or duplicate spot equity id".into(),
                    ));
                }
            }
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
    if config.max_iterations == 0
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
    build_pullback(spec, quotes, CurveRoots::Solve(config)).map(|(market, _)| market)
}

#[derive(Clone, Copy)]
enum CurveRoots<'a> {
    Solve(&'a ConvertibleCurveBootstrapConfigV14),
    Replay(&'a [Vec<f64>]),
}

fn build_pullback<const Q: usize>(
    spec: &ConvertibleCurveQuoteSpecV14,
    quotes: [f64; Q],
    roots: CurveRoots<'_>,
) -> Result<(ConvertibleCurveQuotePullbackV14<Q>, Vec<Vec<f64>>), ConvertibleCurveQuoteErrorV14> {
    validate_spec(spec, &quotes)?;
    let external_quotes: Vec<Dual2<Q>> = quotes
        .iter()
        .enumerate()
        .map(|(i, q)| Dual2::variable(*q, i) / spec.quote_units[i])
        .collect();
    if external_quotes.iter().any(|q| !q.all_lanes_finite()) {
        return Err(ConvertibleCurveQuoteErrorV14::InvalidInput(
            "non-finite normalized quote".into(),
        ));
    }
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
    let mut correction_slot = 0usize;
    let mut scaled_residual: f64 = 0.0;
    let mut diagnostic_slot = 0usize;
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
        let key = CoordinateKey {
            block: *curve,
            pillar: *pillar,
            slot: slot_idx,
        };
        let q = external_quotes[slot_idx];
        let quote = q.val;
        let (root, derivative) = match roots {
            CurveRoots::Solve(config) => {
                let (mut root, _, _, mut derivative) =
                    solve_coordinate(spec, helper, quote, &mut values, key, config)?;
                for _ in 0..2 {
                    if !derivative.is_finite() || derivative.abs() < 1e-14 {
                        return Err(ConvertibleCurveQuoteErrorV14::Singular { pillar: slot_idx });
                    }
                    root -= scalar_residual(spec, helper, quote, &values)? / derivative;
                    if !root.is_finite() {
                        return Err(ConvertibleCurveQuoteErrorV14::NonFinite { pillar: slot_idx });
                    }
                    values[*curve][*pillar] = root;
                    derivative = coordinate_derivative(spec, helper, quote, &values, key, root)?;
                }
                (root, derivative)
            }
            CurveRoots::Replay(stored) => {
                let root = stored[*curve][*pillar];
                values[*curve][*pillar] = root;
                (
                    root,
                    coordinate_derivative(spec, helper, quote, &values, key, root)?,
                )
            }
        };
        if !derivative.is_finite() || derivative.abs() < 1e-14 {
            return Err(ConvertibleCurveQuoteErrorV14::Singular { pillar: slot_idx });
        }
        let root_residual = scalar_residual(spec, helper, quote, &values)?.abs();
        if root_residual > 1e-15 * (1.0 + (root * derivative).abs()) {
            return Err(ConvertibleCurveQuoteErrorV14::BootstrapFailed { pillar: slot_idx });
        }
        let root_correction = root_residual / derivative.abs();
        if root_correction > correction {
            correction = root_correction;
            correction_slot = slot_idx;
        }
        if root_residual > scaled_residual {
            scaled_residual = root_residual;
            diagnostic_slot = slot_idx;
        }

        dual_values[*curve][*pillar] = Dual2::from_value(root);
        let current_set = set_builder(spec, &dual_values, Vec::new())?;
        let r0 = quote_residual(spec, helper, q, &current_set)?;
        let mut jet = Dual2::from_value(root);
        jet.d1 = r0.d1.map(|d| -d / derivative);
        dual_values[*curve][*pillar] = jet;
        let lifted = set_builder(spec, &dual_values, Vec::new())?;
        let r1 = quote_residual(spec, helper, q, &lifted)?;
        for i in 0..Q {
            for j in 0..=i {
                let d2 = 0.5 * (-r1.d2[i][j] / derivative - r1.d2[j][i] / derivative);
                jet.d2[i][j] = d2;
                jet.d2[j][i] = d2;
            }
        }
        if !jet.all_lanes_finite() {
            return Err(ConvertibleCurveQuoteErrorV14::NonFinite { pillar: slot_idx });
        }
        dual_values[*curve][*pillar] = jet;
        calibrated[*curve][*pillar] = true;
    }
    // Slots that are not pillars remain external quote coordinates.  A pillar
    // slot's quote is also retained in the external registry for exact binding.
    let curves = set_builder(spec, &dual_values, external_quotes)?;
    let pillars = dual_values.iter().flatten().copied().collect::<Vec<_>>();
    let jacobian = normalized_quote_jacobian(spec, &quotes, &values)?;
    let condition = if jacobian.is_empty() {
        1.0
    } else {
        let matrix = nalgebra::DMatrix::from_fn(jacobian.len(), Q, |i, j| jacobian[i][j]);
        let singular_values = matrix.svd(false, false).singular_values;
        let minimum = singular_values.min();
        if minimum > 0.0 {
            (singular_values.max() / minimum).max(1.0)
        } else {
            f64::INFINITY
        }
    };
    if !condition.is_finite()
        || matches!(roots, CurveRoots::Solve(config) if condition > config.max_scaled_condition)
    {
        return Err(ConvertibleCurveQuoteErrorV14::IllConditioned);
    }
    if let CurveRoots::Solve(config) = roots {
        if correction > config.root_coordinate_tolerance
            || scaled_residual > config.residual_tolerance
        {
            let failing_slot = if correction > config.root_coordinate_tolerance {
                correction_slot
            } else {
                diagnostic_slot
            };
            let pillar = match spec.slots.get(failing_slot) {
                Some(ConvertibleCurveQuoteSlotV14::Pillar { pillar, .. }) => *pillar,
                _ => failing_slot,
            };
            return Err(ConvertibleCurveQuoteErrorV14::BootstrapFailed { pillar });
        }

        // Re-evaluate every solved helper against the completed curve system.  A
        // sequential solve must never leave a future-pillar seed hidden in the
        // final report.
        for (slot, quote_slot) in spec.slots.iter().enumerate() {
            if let ConvertibleCurveQuoteSlotV14::Pillar { helper, .. } = quote_slot {
                let residual = scheduled_helper_residual_v16(
                    spec,
                    helper,
                    curves.external_quotes[slot],
                    &curves,
                )?;
                let normalized = residual.val().abs();
                let lanes_ok = (0..Q).all(|i| {
                    (residual.d1[i] * spec.quote_units[i]).abs() <= config.residual_tolerance * 32.0
                        && (0..Q).all(|j| {
                            (residual.d2[i][j] * spec.quote_units[i] * spec.quote_units[j]).abs()
                                <= config.residual_tolerance * 128.0
                        })
                });
                if !residual.all_lanes_finite()
                    || !lanes_ok
                    || normalized > config.residual_tolerance
                {
                    let pillar = match quote_slot {
                        ConvertibleCurveQuoteSlotV14::Pillar { pillar, .. } => *pillar,
                        _ => 0,
                    };
                    return Err(ConvertibleCurveQuoteErrorV14::BootstrapFailed { pillar });
                }
            }
        }
    }
    Ok((
        ConvertibleCurveQuotePullbackV14 {
            spec: spec.clone(),
            quote_values: quotes,
            curves,
            pillar_jets: pillars,
            max_normalized_root_correction: correction,
            max_scaled_solve_residual: scaled_residual,
            scaled_condition: condition,
        },
        jacobian,
    ))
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
        || risk
            .exposure
            .iter()
            .chain(&risk.initial_margin)
            .chain(&risk.channels)
            .any(|x| !x.all_lanes_finite())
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

pub use self::{
    ConvertibleCurveBootstrapConfigV14 as ConvertibleCurveBootstrapConfig,
    ConvertibleCurveQuoteErrorV14 as ConvertibleCurveQuoteError,
    ConvertibleCurveQuotePullbackV14 as ConvertibleCurveQuotePullback,
    ConvertibleCurveQuoteSpecV14 as ConvertibleCurveQuoteSpec,
    ConvertibleCurveSetV14 as ConvertibleCurveSet,
    bootstrap_convertible_curve_quotes_v14 as bootstrap_convertible_curve_quotes,
    evaluate_convertible_curve_quote_risk_v14 as evaluate_convertible_curve_quote_risk,
};
