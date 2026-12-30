//! Hagan's yield-curve mappings for a dated CMS coupon. The first-order
//! moment approximation and smile-integrated replication are separate models.
use crate::cms::integrate_smile;
use crate::dated_cms::CmsProjection;
use crate::quadrature::gauss_legendre;
use crate::{
    CmsCash, CmsError, CmsValue, DatedCmsCoupon, DatedSwapIndexMarket, HaganShiftMapping,
    SwaptionVolQuery, SwaptionVolQuote,
};
use ql_ad::Real;
use ql_curves::{CashflowDiscount, FixedCouponPeriod, SwapValuationDates, YieldTermStructure};
use ql_time::{Date, DayCounter};
use ql_vol::OptionletModel;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HaganYieldCurve<T: Real = f64> {
    Standard,
    ExactYield,
    ParallelShifts,
    NonParallelShifts { mean_reversion: T },
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HaganRange {
    /// Explicit option integration limits in absolute annual swap rate units.
    Rates { lower: f64, upper: f64 },
    /// Normal: F ± n standard deviations. Black: [0, F exp(n*stddev)].
    StdDevs { count: f64, hard_upper: f64 },
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HaganReplication {
    Analytic,
    Numerical {
        range: HaganRange,
        order: usize,
    },
    /// Replicate using the positive weight G(clamp(S,lower,upper)) and divide
    /// by its replicated expectation. Unlike Hagan's unnormalized convention,
    /// this enforces unit mass and put-call parity across strikes.
    Normalized {
        range: HaganRange,
        order: usize,
    },
}
#[derive(Clone, Copy, Debug)]
pub struct CmsHagan<'a, T: Real = f64> {
    pub yield_curve: HaganYieldCurve<T>,
    pub replication: HaganReplication,
    pub vol_reference: Date,
    pub vol_clock: &'a DayCounter,
}

enum Mapping<'a, T: Real> {
    Regular {
        years: f64,
        interval: f64,
        delta: f64,
    },
    Actual {
        periods: &'a [FixedCouponPeriod],
        delta: f64,
    },
    Shift(HaganShiftMapping<T>),
}
fn finite<T: Real>(x: T) -> Result<T, CmsError> {
    x.all_lanes_finite()
        .then_some(x)
        .ok_or(CmsError::InvalidValue)
}
// log((exp(z)-1)/z) and its first two derivatives. The even-power expansion keeps
// G, G' and G'' (and their seeded risk) continuous at a zero quoted yield.
fn log_exprel<T: Real>(z: T) -> (T, T, T) {
    if z.val().abs() < 0.125 {
        let x = z * z;
        let c2 = 1. / 24.;
        let c4 = -1. / 2880.;
        let c6 = 1. / 181440.;
        let c8 = -1. / 9676800.;
        let c10 = 1. / 479001600.;
        (
            z * 0.5 + x * (x * (x * (x * (x * c10 + c8) + c6) + c4) + c2),
            z * (x * (x * (x * (x * (10. * c10) + 8. * c8) + 6. * c6) + 4. * c4) + 2. * c2) + 0.5,
            x * (x * (x * (x * (90. * c10) + 56. * c8) + 30. * c6) + 12. * c4) + 2. * c2,
        )
    } else {
        let az = z.abs();
        let q = -(-az).exp_m1();
        let h = q.ln() - az.ln();
        let dz = if z.val() > 0. {
            T::one() / q
        } else {
            -(-az).exp() / q
        };
        (
            if z.val() > 0. { z + h } else { h },
            dz - T::one() / z,
            T::one() / (z * z) - (-az).exp() / (q * q),
        )
    }
}
impl<T: Real> Mapping<'_, T> {
    fn derivatives(&self, x: T) -> Result<(T, T, T), CmsError> {
        let (g, d1, d2) = match self {
            Self::Regular {
                years,
                interval,
                delta,
            } => {
                let h = *interval;
                let n = *years / h;
                let z = x * h;
                if z.val() <= -1. {
                    return Err(CmsError::InvalidValue);
                }
                let y = z.ln_1p();
                let (a, a1, a2) = log_exprel(y);
                let (b, b1, b2) = log_exprel(y * (-n));
                let g = (a - b - y * *delta).exp() / *years;
                let dy = T::from_f64(h) / (T::one() + z);
                let ly = a1 + b1 * n - *delta;
                let lyy = a2 - b2 * (n * n);
                (g, g * ly * dy, g * (ly * ly + lyy - ly) * dy * dy)
            }
            Self::Actual { periods, delta } => {
                let mut p = T::one();
                let (mut a, mut b, mut c) = (T::zero(), T::zero(), T::zero());
                let (mut sum, mut squares) = (T::zero(), T::zero());
                for row in *periods {
                    let tau = row.fraction;
                    let den = x.mul_add(T::from_f64(tau), T::one());
                    if den.val() <= 0. {
                        return Err(CmsError::InvalidValue);
                    }
                    p /= den;
                    let dur = T::from_f64(tau) / den;
                    sum += dur;
                    squares += dur * dur;
                    let w = p * tau;
                    a += w;
                    b += w * sum;
                    c += w * (sum * sum + squares);
                }
                let h = periods[0].fraction;
                let dur = T::from_f64(h) / (T::one() + x * h);
                let g = ((x * h).ln_1p() * (-*delta)).exp() / a;
                let mean = b / a;
                let l = mean - dur * *delta;
                (
                    g,
                    g * l,
                    g * (l * l + dur * dur * *delta + mean * mean - c / a),
                )
            }
            Self::Shift(s) => s.value_derivatives(x).map_err(|_| CmsError::InvalidValue)?,
        };
        if ![g, d1, d2].iter().all(|x| x.all_lanes_finite()) || g.val() <= 0. {
            return Err(CmsError::InvalidValue);
        }
        Ok((g, d1, d2))
    }
}
fn regime<T: Real>(m: OptionletModel<T>) -> Result<bool, CmsError> {
    match m {
        OptionletModel::Normal => Ok(false),
        OptionletModel::ShiftedLognormal { shift }
            if shift.all_lanes_finite()
                && shift.val() == 0.
                && !shift.has_nonzero_derivative_lanes() =>
        {
            Ok(true)
        }
        _ => Err(CmsError::InvalidSmile),
    }
}
// At zero volatility a moving wing contains no quadrature nodes. Its
// integrated call (or put) divided by half the variance has the limit
// Phi(c)-1/2 + c*Bachelier(0,c,1). The normalized mapping subtracts the
// last term through the slope jump at the cutoff.
fn zero_wing(count: f64, normalized: bool) -> (f64, f64) {
    let mass = ql_math::normal_cdf_increment(0., count);
    let tail = ql_vol::bachelier_price(0., count, 1., 1., 1., true);
    if normalized {
        (mass, tail)
    } else {
        (mass + count * tail, 0.)
    }
}

/// Yield mapping for one resolved underlying swap and CMS payment date.
pub struct HaganRateMapping<'a, T: Real = f64>(Mapping<'a, T>);
impl<'a, T: Real> HaganRateMapping<'a, T> {
    pub fn resolve(
        swap: &'a ql_instruments::DatedIborSwap,
        payment: Date,
        m: &DatedSwapIndexMarket<'_, T>,
        model: HaganYieldCurve<T>,
    ) -> Result<Self, CmsError> {
        let dc = swap.fixed_clock();
        let periods = swap.fixed_leg();
        let first = &periods[0];
        let years = crate::swaption_grid::tenor_length(m.index.tenor())
            .map_err(|_| CmsError::InvalidTerms)?;
        let mapping = match model {
            HaganYieldCurve::Standard | HaganYieldCurve::ExactYield => {
                let (origin, start) = match model {
                    HaganYieldCurve::ExactYield => {
                        (m.ibor.forward.reference_date(), first.accrual_start)
                    }
                    _ => (
                        m.discount.reference_date(),
                        first
                            .accrual_start
                            .min(swap.floating_leg()[0].accrual_start()),
                    ),
                };
                let t = |d| dc.year_fraction(origin, d, None, None);
                let span = t(first.accrual_end) - t(start);
                let delta = (t(payment) - t(start)) / span;
                if !delta.is_finite() || span <= 0. {
                    return Err(CmsError::InvalidDates);
                }
                match model {
                    HaganYieldCurve::ExactYield => Mapping::Actual { periods, delta },
                    _ => Mapping::Regular {
                        years,
                        interval: crate::swaption_grid::tenor_length(swap.fixed_tenor())
                            .map_err(|_| CmsError::InvalidTerms)?,
                        delta,
                    },
                }
            }
            _ => {
                let a = if let HaganYieldCurve::NonParallelShifts { mean_reversion } = model {
                    mean_reversion
                } else {
                    T::zero()
                };
                Mapping::Shift(
                    HaganShiftMapping::new(
                        first.accrual_start,
                        payment,
                        periods,
                        m.ibor.forward,
                        m.ibor.curve_clock,
                        dc,
                        a,
                    )
                    .map_err(|_| CmsError::InvalidValue)?,
                )
            }
        };
        Ok(Self(mapping))
    }
    /// G(rate), its slope, and its curvature on the positive-discount domain.
    pub fn value_derivatives(&self, rate: T) -> Result<(T, T, T), CmsError> {
        ql_ad::TapeScope::rollback_on_err(|| self.0.derivatives(rate))
    }
}

impl<T: Real> DatedCmsCoupon<T> {
    /// Hagan's G-function pricers use the market swap forward and the vol at
    /// each strike. Shifted Black with a nonzero displacement is not this model.
    pub fn cash_hagan(
        &self,
        m: &DatedSwapIndexMarket<'_, T>,
        cfg: CmsHagan<'_, T>,
        mut lookup: impl FnMut(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<CmsCash<T>, CmsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.cash_with_projection(
                m,
                cfg.vol_reference,
                cfg.vol_clock,
                |CmsProjection {
                     swap,
                     forward: f,
                     annuity,
                     time,
                 }| {
                    let years = crate::swaption_grid::tenor_length(self.tenor())
                        .map_err(|_| CmsError::InvalidTerms)?;
                    let mapping =
                        HaganRateMapping::resolve(&swap, self.payment_date(), m, cfg.yield_curve)?;
                    let mut quote = |k| {
                        lookup(SwaptionVolQuery {
                            exercise: self.fixing_date(),
                            swap_length: years,
                            strike: k,
                            forward: f,
                        })
                    };
                    let atm = quote(f)?;
                    let black = regime(atm.model)?;
                    if !atm.volatility.all_lanes_finite()
                        || atm.volatility.val() < 0.
                        || black && f.val() <= 0.
                    {
                        return Err(CmsError::InvalidSmile);
                    }
                    let sd = atm.volatility * time.sqrt();
                    let var = sd * sd;
                    let common = matches!(self.payoff(), crate::CmsPayoff::Naked(s) if s.common_strike().is_some());
                    let (g, g1, _) = mapping.value_derivatives(f)?;
                    let mut vanilla = |k: T, gap: T, call: bool| {
                        let q = quote(k)?;
                        if regime(q.model)? != black {
                            return Err(CmsError::InvalidSmile);
                        }
                        Ok::<T, CmsError>(q.model.unit_price_with_difference(
                            f,
                            k,
                            gap,
                            time,
                            q.volatility,
                            call,
                        )?)
                    };
                    match cfg.replication {
                        HaganReplication::Analytic => {
                            let d = CashflowDiscount::new(
                                m.discount,
                                m.discount_clock,
                                m.discount.reference_date(),
                            )?
                            .at(self.payment_date())?;
                            let coef = g1 * (annuity / d);
                            let adjustment = coef * if black { f * f * var.exp_m1() } else { var };
                            let adjusted = finite(f + adjustment)?;
                            let parity = |_| common;
                            self.cash_from_options(f, adjusted, parity, |k, call| {
                                let sign = if call { 1. } else { -1. };
                                if black && k.val() <= 0. {
                                    return Ok(if call { adjusted - k } else { T::zero() });
                                }
                                let base = vanilla(k, f - k, call)?;
                                let moment = if sd.val() == 0. {
                                    let active = if sign * (f.val() - k.val()) > 0. {
                                        1.
                                    } else if f.val() == k.val() {
                                        0.5
                                    } else {
                                        0.
                                    };
                                    (if black { f * f } else { T::one() }) * var * (sign * active)
                                } else if black {
                                    let d1 = if (f.val() - k.val()).abs() < 0.5 * k.val() {
                                        ((f - k) / k).ln_1p() / sd + sd * 0.5
                                    } else {
                                        (f.ln() - k.ln()) / sd + sd * 0.5
                                    };
                                    // Eval the equivalent covariance via a short smooth delta integral
                                    // when subtracting the three CDF terms would erase its small variance.
                                    if sd.val() < 0.02 {
                                        let rule = gauss_legendre(6);
                                        let mut integral = T::zero();
                                        for (&z, &w) in rule.nodes().iter().zip(rule.weights()) {
                                            let u = (z + 1.) * 0.5;
                                            integral += (var * u).exp()
                                                * ((d1 + sd * u) * sign).norm_cdf()
                                                * (w * 0.5);
                                        }
                                        f * f * var * (integral * sign)
                                    } else {
                                        let (lo, mid, hi) = (
                                            ((d1 - sd) * sign).norm_cdf(),
                                            (d1 * sign).norm_cdf(),
                                            ((d1 + sd) * sign).norm_cdf(),
                                        );
                                        f * ((f * var.exp_m1() * hi)
                                            + (f * (hi - mid))
                                            + (k * (lo - mid)))
                                            * sign
                                    }
                                } else {
                                    var * (((f - k) * sign) / sd).norm_cdf() * sign
                                };
                                finite(coef.mul_add(moment, base))
                            })
                        }
                        HaganReplication::Numerical { range, order }
                        | HaganReplication::Normalized { range, order } => {
                            let normalized =
                                matches!(cfg.replication, HaganReplication::Normalized { .. });
                            if let HaganRange::StdDevs { count, hard_upper } = range
                                && sd.val() == 0.
                                && !sd.has_nonzero_derivative_lanes()
                            {
                                if !count.is_finite()
                                    || count <= 0.
                                    || !hard_upper.is_finite()
                                    || !(2..=256).contains(&order)
                                {
                                    return Err(CmsError::InvalidTerms);
                                }
                                let parity = |_| common;
                                return self.cash_from_options(f, f, parity, |k, call| {
                                    let q = quote(k)?;
                                    if regime(q.model)? != black
                                        || q.volatility.val() != 0.
                                        || !q.volatility.all_lanes_finite()
                                        || q.volatility.has_nonzero_derivative_lanes()
                                    {
                                        return Err(CmsError::InvalidSmile);
                                    }
                                    Ok((if call { f - k } else { k - f }).max_val(T::zero()))
                                });
                            }
                            if !(2..=256).contains(&order) {
                                return Err(CmsError::InvalidTerms);
                            }
                            let width = if black { f * sd } else { sd };
                            let (lo, hi, lower, upper) = match range {
                                HaganRange::Rates { lower, upper } => {
                                    let (lo, hi) = (T::from_f64(lower), T::from_f64(upper));
                                    (lo, hi, lo - f, hi - f)
                                }
                                HaganRange::StdDevs { count, hard_upper } => {
                                    if !count.is_finite() || count <= 0. || !hard_upper.is_finite()
                                    {
                                        return Err(CmsError::InvalidTerms);
                                    }
                                    let lower = if black { -f } else { -sd * count };
                                    let upper = if black {
                                        f * (sd * count).exp_m1()
                                    } else {
                                        sd * count
                                    };
                                    let cap = T::from_f64(hard_upper);
                                    let (hi, upper) = if upper.val() > (cap - f).val() {
                                        (cap, cap - f)
                                    } else {
                                        (f + upper, upper)
                                    };
                                    (f + lower, hi, lower, upper)
                                }
                            };
                            if !lo.all_lanes_finite()
                                || !hi.all_lanes_finite()
                                || lo.val() > f.val()
                                || hi.val() < f.val()
                                || black && lo.val() < 0.
                            {
                                return Err(CmsError::InvalidSmile);
                            }
                            let zero_limit = if let HaganRange::StdDevs { count, hard_upper } =
                                range
                                && sd.val() == 0.
                            {
                                let (l, lp) = if black {
                                    (0.5, 0.)
                                } else {
                                    zero_wing(count, normalized)
                                };
                                let (u, up) = zero_wing(
                                    if hard_upper == f.val() { 0. } else { count },
                                    normalized,
                                );
                                let slope = g1 / g;
                                Some((l, u, slope * width * (lp - up), slope * width * width))
                            } else {
                                None
                            };
                            let rule = gauss_legendre(order);
                            // The normalized model holds its likelihood ratio constant outside
                            // the integration bounds. Boundary slope jumps multiply puts/calls.
                            let mut z = T::one();
                            let mut left = T::zero();
                            let mut right = T::zero();
                            let (mut gl, mut gu) = (T::zero(), T::zero());
                            if normalized {
                                let (l, l1, _) = mapping.value_derivatives(lo)?;
                                let (u, u1, _) = mapping.value_derivatives(hi)?;
                                gl = l / g;
                                gu = u / g;
                                if !black || lo.val() > 0. {
                                    left = l1 / g * vanilla(lo, -lower, false)?;
                                }
                                right = u1 / g * vanilla(hi, -upper, true)?;
                                z += left - right;
                                z += integrate_smile(&rule, lower, upper, width, |x| {
                                    Ok::<_, CmsError>((
                                        mapping.value_derivatives(f + x)?.2 / g,
                                        vanilla(f + x, -x, x.val() >= 0.)?,
                                    ))
                                })?;
                                if !z.all_lanes_finite() || z.val() <= 0. {
                                    return Err(CmsError::InvalidSmile);
                                }
                            }
                            let mut opt = |k: T,
                                           call: bool,
                                           subtract_atm: bool|
                             -> Result<T, CmsError> {
                                if k.val() < lo.val() || k.val() > hi.val() {
                                    if normalized && (call == (k.val() > hi.val())) {
                                        return finite(
                                            vanilla(k, f - k, call)? * if call { gu } else { gl }
                                                / z,
                                        );
                                    }
                                    return Err(CmsError::InvalidSmile);
                                }
                                let sign = if call { 1. } else { -1. };
                                // The two ATM vanilla terms cancel in the CMS
                                // adjustment. Avoid rounding the smaller integrals
                                // away by adding that common value to each side.
                                let boundary = if subtract_atm {
                                    T::zero()
                                } else {
                                    mapping.value_derivatives(k)?.0 / g * vanilla(k, f - k, call)?
                                };
                                if let Some((l, u, norm, adj)) = zero_limit
                                    && k.val() == f.val()
                                {
                                    return finite(
                                        boundary * (T::one() - norm)
                                            + adj * if call { u } else { -l },
                                    );
                                }
                                let delta = k - f;
                                let (l, r) = if call { (delta, upper) } else { (lower, delta) };
                                let integral = integrate_smile(&rule, l, r, width, |x| {
                                    let (_, gp, gpp) = mapping.value_derivatives(f + x)?;
                                    Ok::<_, CmsError>((
                                        (gp * 2. + (x - delta) * gpp) / g,
                                        vanilla(f + x, -x, call)?,
                                    ))
                                })?;
                                let jump = if call {
                                    -(upper - delta) * right
                                } else {
                                    (delta - lower) * left
                                };
                                finite((boundary + integral * sign + jump) / z)
                            };
                            let adjusted =
                                finite(f + (opt(f, true, true)? - opt(f, false, true)?))?;
                            let parity = |_| normalized && common;
                            let cash = self.cash_from_options(f, adjusted, parity, |k, call| {
                                if black && k.val() <= 0. {
                                    return Ok(if call { adjusted - k } else { T::zero() });
                                }
                                // The normalized model has exact parity. Replicate
                                // the OTM side also inside the moving bounds.
                                if normalized && k.val() < f.val() && call {
                                    return finite(opt(k, false, false)? + (adjusted - k));
                                }
                                if normalized && k.val() > f.val() && !call {
                                    return finite(opt(k, true, false)? + (k - adjusted));
                                }
                                opt(k, call, false)
                            })?;
                            if normalized {
                                use crate::{CmsPayoff, DatedCapFloorStrike as Strike};
                                let r = cash.rate.val();
                                let eps = 64. * f64::EPSILON * (1. + r.abs());
                                let invalid = match self.payoff() {
                                    CmsPayoff::Covered(Strike::Cap(k)) => r - k.val() > eps,
                                    CmsPayoff::Covered(Strike::Floor(k)) => k.val() - r > eps,
                                    CmsPayoff::Covered(Strike::Collar { cap, floor }) => {
                                        r - cap.val() > eps || floor.val() - r > eps
                                    }
                                    CmsPayoff::Naked(Strike::Cap(_) | Strike::Floor(_)) => r < -eps,
                                    _ => false,
                                };
                                if invalid {
                                    return Err(CmsError::InvalidSmile);
                                }
                            }
                            Ok(cash)
                        }
                    }
                },
            )
        })
    }

    pub fn price_hagan<D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &DatedSwapIndexMarket<'_, T>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        cfg: CmsHagan<'_, T>,
        lookup: impl FnMut(SwaptionVolQuery<T>) -> Result<SwaptionVolQuote<T>, CmsError>,
    ) -> Result<CmsValue<T>, CmsError> {
        self.discounted_cash(market.ibor.as_of, discount, discount_clock, dates, || {
            self.cash_hagan(market, cfg, lookup)
        })
    }
}
