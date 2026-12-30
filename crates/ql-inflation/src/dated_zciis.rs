//! Growth-only zero-coupon inflation swap on two dated CPI observations.
//! The annual fixed rate compounds over the unadjusted contract dates.
use crate::dated_index::interpolate;
use crate::{CpiInterpolation, CpiObservation, DatedCpiError, MonthlyCpiHistory, MonthlyCpiIndex};
use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use ql_curves::{CashflowDiscount, DatedCashflowError, SwapValuationDates, YieldTermStructure};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZciisSide {
    PayFixed,
    PayInflation,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedZciisTerms {
    pub side: ZciisSide,
    pub notional: f64,
    pub start: Date,
    pub maturity: Date,
    /// Independently adjusted contractual payment dates.
    pub fixed_payment: Date,
    pub inflation_payment: Date,
    pub day_counter: DayCounter,
    pub observation_lag_months: u32,
    pub interpolation: CpiInterpolation,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedZciis {
    index: MonthlyCpiIndex,
    interpolation: CpiInterpolation,
    side: ZciisSide,
    notional: f64,
    start: CpiObservation,
    end: CpiObservation,
    fixed_payment: Date,
    inflation_payment: Date,
    years: f64,
}

#[derive(Debug, Error, PartialEq)]
pub enum DatedZciisError {
    #[error("invalid ZCIIS dates, notional, fixed rate, or observation lag")]
    InvalidTerms,
    #[error("unrepresentable ZCIIS valuation")]
    InvalidValue,
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedZciisValue<T: Real = f64> {
    pub npv: T,
    /// Both legs carry the trade's sign.
    pub fixed_leg_npv: T,
    pub inflation_leg_npv: T,
    /// Change in fixed-leg PV for an exact +1bp move in the annual fixed rate.
    pub fixed_leg_bps: T,
    /// Break-even rate for the entitled payments, not an undiscounted CPI yield.
    pub fair_fixed_rate: Option<T>,
    /// No CPI lookup is made once the inflation payment is no longer entitled.
    pub start_cpi: Option<T>,
    pub end_cpi: Option<T>,
}

// A small change in CPI can round away in the quoted index, yet be
// material on a growth-only leg. Carry that remainder through interpolation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CpiProjection<T: Real> {
    pub level: T,
    remainder: T,
}

impl<T: Real> CpiProjection<T> {
    pub fn exact(level: T) -> Self {
        Self {
            level,
            remainder: T::zero(),
        }
    }

    pub fn scaled(self, level: T, factor: f64) -> Self {
        if factor == 1. {
            return self;
        }
        let remainder = self.level.mul_add(T::from_f64(factor), -level) + self.remainder * factor;
        Self { level, remainder }
    }

    pub fn adjusted(self, level: T, log: T) -> Self {
        let remainder = if log.val().abs() <= 0.5 {
            let change = log.exp_m1();
            self.level.mul_add(change, self.level - level) + self.remainder * (change + 1.)
        } else {
            T::zero()
        };
        Self { level, remainder }
    }

    pub fn observe<E: From<DatedCpiError>>(
        obs: CpiObservation,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        mut forecast: impl FnMut(Date) -> Result<Self, E>,
    ) -> Result<Self, E> {
        let mut resolve = |month| -> Result<Self, E> {
            let mut remainder = T::zero();
            let level = index.monthly_level(month, as_of, history, |m| {
                let p = forecast(m)?;
                remainder = p.remainder;
                Ok::<_, E>(p.level)
            })?;
            Ok(Self { level, remainder })
        };
        let first = resolve(obs.first_month())?;
        let Some((month, w)) = obs.weighted_month() else {
            return Ok(first);
        };
        let p = first.interpolate(resolve(month)?, w);
        if !p.level.all_lanes_finite() || p.level.val() <= 0. {
            return Err(DatedCpiError::InvalidLevel.into());
        }
        Ok(p)
    }

    pub fn interpolate(self, end: Self, w: (u16, u16)) -> Self {
        let level = interpolate(self.level, end.level, w);
        // A floating interpolation weight can create a false change even
        // for 100 + 31 * 14/31. Recover the rounding error in day units.
        let (n, d) = (f64::from(w.0), f64::from(w.1));
        let (a, b) = (self.level.val(), end.level.val());
        let error = if (b - a).abs() <= 0.5 * a && a <= f64::MAX / d {
            // Both subtractions are exact here. Keep the low product.
            let gap = a - level.val();
            let hi = gap * d;
            (b - a).mul_add(n, hi) + gap.mul_add(d, -hi)
        } else {
            let c = ScaledJetCoeff::from_f64;
            f64::sum_products(&[(c(d - n), [a]), (c(n), [b]), (c(-d), [level.val()])])
        };
        let remainder = interpolate(self.remainder, end.remainder, w) + error / d;
        Self { level, remainder }
    }

    pub fn growth_to(self, end: Self) -> CpiGrowth<T> {
        let gross = end.level / self.level;
        // Preserve the difference near par and the last representable
        // gross growth above zero during severe deflation.
        let residual = end.remainder - gross * self.remainder;
        let net = if gross.val() < 0.5 {
            gross - T::one() + residual / self.level
        } else {
            ((end.level - self.level) + residual) / self.level
        };
        CpiGrowth { gross, net }
    }
}

// Use net growth for cash and the gross ratio in severe deflation.
#[derive(Clone, Copy)]
pub(crate) struct CpiGrowth<T: Real> {
    pub gross: T,
    pub net: T,
}

impl<T: Real> CpiGrowth<T> {
    pub fn adjusted(self, gross: T, log_adjustment: T) -> Self {
        let net = if log_adjustment.val().abs() <= 0.5 {
            self.gross.mul_add(log_adjustment.exp_m1(), self.net)
        } else {
            gross - T::one()
        };
        Self { gross, net }
    }
}

fn discounted_face<T: Real>(p: T, face: f64) -> Option<T> {
    if !(p.val() * face).is_normal() {
        return None;
    }
    let cash = p * face;
    cash.all_lanes_finite().then_some(cash)
}

const BP: f64 = 1e-4;
type CashTerm<T> = (ScaledJetCoeff, [T; 4]);

// Contract the zero-primal displacement only after scaling. The j-th
// derivative of g^n uses (n)_j / g^j times the supplied principal.
pub(crate) fn annual_power_terms<T: Real>(
    dr: T,
    years: f64,
    discount: T,
    gross: ScaledJetCoeff,
    principal: impl Fn(f64) -> ScaledJetCoeff,
) -> [CashTerm<T>; 4] {
    let one = T::one();
    let slope = ScaledJetCoeff::from_f64(years) / gross;
    let curvature = slope * ((years - 1.) * 0.5) / gross;
    let higher = match T::derivative_order() {
        0..=2 => (ScaledJetCoeff::ZERO, [one; 4]),
        3 => (
            principal(3.) * curvature * (years - 2.) / 3. / gross,
            [discount, dr, dr, dr],
        ),
        order => {
            // Only the requested Taylor coefficients enter the zero-primal
            // displacement. Keep the discount and powers in the scaled sum.
            let mut terms = Vec::new();
            let mut coefficient = curvature;
            let mut extra = one;
            for i in 3..=order {
                coefficient = coefficient * (years - (i - 1) as f64) / i as f64 / gross;
                if coefficient.is_zero() {
                    break;
                }
                if i > 3 {
                    extra *= dr;
                }
                terms.push((
                    principal(i as f64) * coefficient,
                    [discount, dr, dr, dr, extra],
                ));
            }
            (
                ScaledJetCoeff::from_f64(1.),
                [T::sum_products(&terms), one, one, one],
            )
        }
    };
    [
        (principal(0.), [discount, one, one, one]),
        (principal(1.) * slope, [discount, dr, one, one]),
        (principal(2.) * curvature, [discount, dr, dr, one]),
        higher,
    ]
}

// Keep the par repayment separate so it can cancel the other par
// payment even when both net legs round to par.
fn compound_terms<T: Real>(k: T, n: f64, p: T, face: ScaledJetCoeff) -> ([CashTerm<T>; 5], T) {
    use ql_math::scaled_math::{scaled_exp, scaled_exp_m1, scaled_ln_1p};
    let c = ScaledJetCoeff::from_f64;
    let one = T::one();
    let unit = [p, one, one, one];
    if n == 1. {
        let zero = (ScaledJetCoeff::ZERO, unit);
        return (
            [(face, [p, k, one, one]), zero, zero, zero, zero],
            T::sum_products(&[(face * BP, [p])]),
        );
    }
    let base = c(1.) + c(k.val());
    let up = base + c(BP);
    let step = scaled_ln_1p(c(BP) / base);
    let log = scaled_ln_1p(c(k.val())) * n;
    let power = face * scaled_exp(log);
    let bumped = face * scaled_exp(log + step * n);
    let dr = k - k.val();
    let [gross, slope, curvature, higher] = annual_power_terms(dr, n, p, base, |_| power);
    // For the bump the power difference has exponent n-j.
    let difference = |order: f64| -bumped * scaled_exp_m1(step * (order - n));
    let bump = T::sum_products(&annual_power_terms(dr, n, p, up, difference));
    ([(-face, unit), gross, slope, curvature, higher], bump)
}

// Log of the compounded fair level on the fixed payment date.
// Normalize before forming a net payment or cancelling two par amounts.
fn fair_log<T: Real>(p: T, q: T, net: T, ratio: T) -> Option<T> {
    let unit = ScaledJetCoeff::from_f64(1.) / p.val();
    let growth = (unit * q.val() * net.val()).to_f64();
    if growth > 1. {
        let l = ql_math::scaled_math::log_ratio(q, p) + net.ln();
        return Some(l + (-l).exp().ln_1p());
    }
    let base = T::sum_products(&[(unit, [p])]);
    if growth > -0.5 {
        let cash = T::sum_products(&[(unit, [q, net])]);
        return Some((cash / base).ln_1p());
    }
    let level = if ratio.val() < 0.5 {
        T::sum_products(&[
            (unit, [p, T::one()]),
            (-unit, [q, T::one()]),
            (unit, [q, ratio]),
        ])
    } else {
        T::sum_products(&[(unit, [p, T::one()]), (unit, [q, net])])
    };
    (level.val() > 0.).then(|| ql_math::scaled_math::log_ratio(level, base))
}

impl DatedZciis {
    pub fn resolve(index: MonthlyCpiIndex, t: DatedZciisTerms) -> Result<Self, DatedZciisError> {
        if !t.notional.is_finite()
            || t.notional <= 0.
            || t.start >= t.maturity
            || t.fixed_payment <= t.start
            || t.inflation_payment <= t.start
            || t.observation_lag_months
                .checked_sub(u32::from(t.interpolation == CpiInterpolation::Linear))
                .is_none_or(|lag| lag < index.availability_lag_months())
        {
            return Err(DatedZciisError::InvalidTerms);
        }
        let years = t.day_counter.year_fraction(t.start, t.maturity, None, None);
        if !years.is_finite() || years <= 0. {
            return Err(DatedZciisError::InvalidTerms);
        }
        let end = CpiObservation::resolve(t.maturity, t.observation_lag_months, t.interpolation)?;
        if end.latest_month() > index.availability_month(t.inflation_payment)? {
            return Err(DatedZciisError::InvalidTerms);
        }
        Ok(Self {
            interpolation: t.interpolation,
            index,
            side: t.side,
            notional: t.notional,
            start: CpiObservation::resolve(t.start, t.observation_lag_months, t.interpolation)?,
            end,
            fixed_payment: t.fixed_payment,
            inflation_payment: t.inflation_payment,
            years,
        })
    }
    pub fn index(&self) -> &MonthlyCpiIndex {
        &self.index
    }
    pub fn interpolation(&self) -> CpiInterpolation {
        self.interpolation
    }
    pub fn start_observation(&self) -> CpiObservation {
        self.start
    }
    pub fn end_observation(&self) -> CpiObservation {
        self.end
    }
    pub fn fixed_payment(&self) -> Date {
        self.fixed_payment
    }
    pub fn inflation_payment(&self) -> Date {
        self.inflation_payment
    }
    pub fn year_fraction(&self) -> f64 {
        self.years
    }

    /// The caller supplies projected monthly CPI levels, not growth rates.
    /// Historical levels remain frozen and expiry is determined per leg.
    #[allow(clippy::too_many_arguments)]
    pub fn price<
        T: Real,
        D: YieldTermStructure<T> + ?Sized,
        E: From<DatedZciisError> + From<DatedCpiError>,
    >(
        &self,
        as_of: Date,
        history: &MonthlyCpiHistory,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        fixed_rate: T,
        mut forecast: impl FnMut(Date) -> Result<T, E>,
    ) -> Result<DatedZciisValue<T>, E> {
        self.price_with_inflation_ratio(as_of, discount, discount_clock, dates, fixed_rate, || {
            let mut observe = |obs| {
                CpiProjection::observe(obs, &self.index, as_of, history, |month| {
                    forecast(month).map(CpiProjection::exact)
                })
            };
            let start = observe(self.start)?;
            let end = observe(self.end)?;
            Ok((start.level, end.level, start.growth_to(end)))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn price_with_inflation_ratio<
        T: Real,
        D: YieldTermStructure<T> + ?Sized,
        E: From<DatedZciisError> + From<DatedCpiError>,
    >(
        &self,
        as_of: Date,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        fixed_rate: T,
        eval_inflation: impl FnOnce() -> Result<(T, T, CpiGrowth<T>), E>,
    ) -> Result<DatedZciisValue<T>, E> {
        TapeScope::rollback_on_err(|| {
            if !fixed_rate.all_lanes_finite()
                || fixed_rate.val() <= -1.
                || !dates.valid(as_of, discount.reference_date())
            {
                return Err(DatedZciisError::InvalidTerms.into());
            }
            let inflation = dates.entitled(self.inflation_payment);
            let fixed = dates.entitled(self.fixed_payment);
            let mut v = DatedZciisValue {
                npv: T::zero(),
                fixed_leg_npv: T::zero(),
                inflation_leg_npv: T::zero(),
                fixed_leg_bps: T::zero(),
                fair_fixed_rate: None,
                start_cpi: None,
                end_cpi: None,
            };
            if !inflation && !fixed {
                return Ok(v);
            }
            let df = CashflowDiscount::new(discount, discount_clock, dates.npv_date)
                .map_err(DatedZciisError::from)?;
            let sign = match self.side {
                ZciisSide::PayFixed => 1.,
                ZciisSide::PayInflation => -1.,
            };
            let face = ScaledJetCoeff::from_f64(sign * self.notional);
            let mut infl_net = T::zero();
            let mut inflation_df = T::zero();
            let mut infl_ratio: Option<T> = None;
            if inflation {
                let (start, end, growth) = eval_inflation()?;
                if ![start, end, growth.gross]
                    .iter()
                    .all(|x| x.all_lanes_finite() && x.val() > 0.)
                {
                    return Err(DatedZciisError::InvalidValue.into());
                }
                let p = df
                    .at(self.inflation_payment)
                    .map_err(DatedZciisError::from)?;
                inflation_df = p;
                infl_net = growth.net;
                v.inflation_leg_npv = discounted_face(p, sign * self.notional).map_or_else(
                    || T::sum_products(&[(face, [p, infl_net])]),
                    |cash| cash * infl_net,
                );
                v.npv = v.inflation_leg_npv;
                v.start_cpi = Some(start);
                v.end_cpi = Some(end);
                infl_ratio = Some(growth.gross);
            }
            if fixed {
                let p = df.at(self.fixed_payment).map_err(DatedZciisError::from)?;
                let n = self.years;
                if (n == 1. || (fixed_rate.val().ln_1p() * n).abs() <= 0.5)
                    && infl_ratio.is_none_or(|x| x.val() >= 0.5)
                    && let Some(unit) = discounted_face(p, -sign * self.notional)
                {
                    let net = if n == 1. {
                        fixed_rate
                    } else {
                        (fixed_rate.ln_1p() * n).exp_m1()
                    };
                    let bump = if n == 1. {
                        T::from_f64(BP)
                    } else if n == 2. {
                        ((fixed_rate + 1.) * 2. + BP) * BP
                    } else {
                        let step = (T::from_f64(BP) / (fixed_rate + 1.)).ln_1p() * n;
                        (net + 1.) * step.exp_m1()
                    };
                    v.fixed_leg_npv = unit * net;
                    v.fixed_leg_bps = unit * bump;
                    v.npv = if self.inflation_payment == self.fixed_payment {
                        unit * (net - infl_net)
                    } else {
                        T::sum_products(&[(face, [inflation_df, infl_net]), (-face, [p, net])])
                    };
                } else {
                    let (fixed, bump) = compound_terms(fixed_rate, n, p, -face);
                    v.fixed_leg_npv = T::sum_products(&fixed);
                    v.fixed_leg_bps = bump;
                    let [a, b, c, d, e] = fixed;
                    let one = T::one();
                    v.npv = if let Some(ratio) = infl_ratio.filter(|r| r.val() < 0.5) {
                        T::sum_products(&[
                            a,
                            b,
                            c,
                            d,
                            e,
                            (-face, [inflation_df, one, one, one]),
                            (face, [inflation_df, ratio, one, one]),
                        ])
                    } else {
                        T::sum_products(&[
                            a,
                            b,
                            c,
                            d,
                            e,
                            (face, [inflation_df, infl_net, one, one]),
                        ])
                    };
                }
                let log_level = match infl_ratio {
                    None => Some(T::zero()),
                    Some(ratio) if self.fixed_payment == self.inflation_payment => {
                        Some(if ratio.val() < 0.5 {
                            ratio.ln()
                        } else {
                            infl_net.ln_1p()
                        })
                    }
                    Some(ratio) => fair_log(p, inflation_df, infl_net, ratio),
                };
                if let Some(log_level) = log_level {
                    let k = (log_level / self.years).exp_m1();
                    if !k.all_lanes_finite() {
                        return Err(DatedZciisError::InvalidValue.into());
                    }
                    if k.val() > -1. {
                        v.fair_fixed_rate = Some(k);
                    }
                }
            }
            if ![v.npv, v.fixed_leg_npv, v.inflation_leg_npv, v.fixed_leg_bps]
                .iter()
                .all(|n| n.all_lanes_finite())
            {
                return Err(DatedZciisError::InvalidValue.into());
            }
            Ok(v)
        })
    }
}
