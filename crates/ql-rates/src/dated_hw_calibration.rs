//! Single-curve calibration to dated physical, unit-notional IBOR swaptions.
//! A helper freezes its curve snapshot; rebuild it on a curve shock (including
//! its ATM strike). Volatility shocks alone leave that snapshot unchanged.
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, Real};
use ql_curves::{CashflowDiscount, DatedCashflowError, RateIndex, YieldTermStructure};
use ql_instruments::{DatedIborError, DatedIborSwap, DatedIborSwapTerms, SwapPayment, SwapType};
use ql_models::{HullWhite1F, HwBondCashflow, HwBondOptionError};
use ql_time::{
    BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period, ScheduleBuilder, TimeError,
};
use ql_vol::{OptionletError, OptionletModel, implied_black_with_difference, implied_normal_vol};
use std::sync::Arc;
use thiserror::Error;

#[derive(Clone, Debug)]
pub struct HwHelperConvention {
    pub index: Arc<RateIndex>,
    pub fixed_tenor: Period,
    pub fixed_clock: DayCounter,
    pub float_clock: DayCounter,
    pub quote_model: OptionletModel,
}
#[derive(Clone, Copy, Debug)]
pub struct HwHelperQuote {
    pub expiry: Period,
    pub tenor: Period,
    pub strike: Option<f64>,
    /// Annual normal (rate units) or shifted-Black volatility.
    pub volatility: f64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HwFitObjective {
    RelativePrice,
    AbsolutePrice,
    ImpliedVolatility,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HwReversionFit {
    Fixed(f64),
    Free { initial: f64 },
}
#[derive(Debug, Error)]
pub enum HwFitError {
    #[error("invalid calibration quote, terms or initial model")]
    InvalidTerms,
    #[error("floating leg does not telescope to start and end bonds")]
    NonEquivalentSwap,
    #[error("premium does not identify an interior implied volatility")]
    UnidentifiableVol,
    #[error("calibration basket or objective does not locally identify the requested parameters")]
    RankDeficient,
    #[error("no finite interior least-squares solution found")]
    NoConvergence,
    #[error(transparent)]
    Dates(#[from] TimeError),
    #[error(transparent)]
    Index(#[from] ql_curves::RateIndexError),
    #[error(transparent)]
    Swap(#[from] DatedIborError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Quote(#[from] OptionletError),
    #[error(transparent)]
    Model(#[from] HwBondOptionError),
}
#[derive(Clone, Debug)]
pub struct HwCalibrationHelper {
    pub(crate) reference_date: Date,
    pub(crate) model_clock: DayCounter,
    expiry: Date,
    start: Date,
    end: Date,
    pub(crate) model_expiry: f64,
    pub(crate) model_start: f64,
    pub(crate) quote_time: f64,
    annuity: f64,
    forward: f64,
    strike: f64,
    payer: bool,
    pub(crate) ds: f64,
    pub(crate) flows: Vec<HwBondCashflow>,
    pub(crate) quote_model: OptionletModel,
    vol: f64,
    market: f64,
}
// The single- and multi-curve helpers share the same spot convention.
pub(crate) fn resolve_helper_swap<
    E: From<TimeError> + From<ql_curves::RateIndexError> + From<DatedIborError>,
>(
    c: &HwHelperConvention,
    q: HwHelperQuote,
    origin: Date,
    side: SwapType,
    bad_dates: E,
) -> Result<(Date, Date, Date, DatedIborSwap), E> {
    let cal = c.index.fixing_calendar();
    let bdc = c.index.business_day_convention();
    let expiry = cal.try_advance(origin, q.expiry, bdc, false)?;
    let start = c
        .index
        .value_date(cal.try_adjust(expiry, BusinessDayConvention::Following)?)?;
    let end = cal.try_advance(start, q.tenor, bdc, false)?;
    if expiry <= origin || start < expiry || end <= start {
        return Err(bad_dates);
    }
    let schedule = |tenor| {
        ScheduleBuilder::new(start, end, tenor, Arc::new(cal.clone()))
            .rule(DateGenerationRule::Forward)
            .convention(bdc)
            .termination_convention(bdc)
            .end_of_month(false)
            .try_build()
    };
    let pay = SwapPayment {
        calendar: cal,
        convention: bdc,
        lag_business_days: 0,
    };
    let swap = DatedIborSwap::from_schedules(
        &schedule(c.fixed_tenor)?,
        &schedule(c.index.tenor())?,
        DatedIborSwapTerms {
            side,
            notional: 1.,
            index: c.index.clone(),
            fixed_tenor: c.fixed_tenor,
            float_tenor: c.index.tenor(),
            fixed_clock: c.fixed_clock.clone(),
            float_clock: c.float_clock.clone(),
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: Default::default(),
        },
    )?;
    Ok((expiry, start, end, swap))
}

impl HwCalibrationHelper {
    /// Spot start uses the index value-date convention. Schedules run forward
    /// without EOM. Market vol expires on ACT/365F; model time uses curve_clock.
    pub fn resolve<D: YieldTermStructure<f64> + ?Sized>(
        c: &HwHelperConvention,
        q: HwHelperQuote,
        curve: &D,
        curve_clock: &DayCounter,
    ) -> Result<Self, HwFitError> {
        if c.index.is_overnight() {
            return Err(HwFitError::InvalidTerms);
        }
        let origin = curve.reference_date();
        let (expiry, start, end, swap) =
            resolve_helper_swap(c, q, origin, SwapType::Receiver, HwFitError::InvalidTerms)?;
        let mut cursor = start;
        for f in swap.floating_leg() {
            if f.fixing_value_date() != cursor
                || f.fixing_end_date() != f.payment_date()
                || f.fixing_date() < expiry
                || f.accrual_fraction()
                    != c.index
                        .day_counter()
                        .year_fraction(cursor, f.fixing_end_date(), None, None)
            {
                return Err(HwFitError::NonEquivalentSwap);
            }
            cursor = f.fixing_end_date();
        }
        if cursor != end
            || swap
                .fixed_leg()
                .last()
                .is_none_or(|p| p.payment_date != end)
        {
            return Err(HwFitError::NonEquivalentSwap);
        }
        let time = |d| curve_clock.year_fraction(origin, d, None, None);
        let quote_time = DayCounter::Act365Fixed.year_fraction(origin, expiry, None, None);
        let df = CashflowDiscount::new(curve, curve_clock, origin)?;
        let ds = df.at(start)?;
        let mut flows = Vec::new();
        let mut annuity = 0.;
        for f in swap.fixed_leg() {
            let p = df.at(f.payment_date)?;
            annuity += p * f.fraction;
            flows.push(HwBondCashflow {
                payment_time: time(f.payment_date),
                discount: p,
                amount: f.fraction,
            });
        }
        let de = df.at(end)?;
        let float_cash = if (ds - de).abs() <= f64::EPSILON.sqrt() * de {
            ql_curves::forecast_log_growth(start, end, curve, curve_clock)?.exp_m1() * de
        } else {
            ds - de
        };
        let forward = float_cash / annuity;
        let strike = q.strike.unwrap_or(forward);
        let payer = strike > forward;
        let model_expiry = time(expiry);
        let model_start = time(start);
        if !forward.is_finite()
            || !strike.is_finite()
            || !annuity.is_finite()
            || annuity <= 0.
            || !model_expiry.is_finite()
            || model_expiry <= 0.
            || !model_start.is_finite()
            || model_start < model_expiry
        {
            return Err(HwFitError::InvalidTerms);
        }
        let last = flows.len() - 1;
        for (i, f) in flows.iter_mut().enumerate() {
            f.amount = f.amount.mul_add(strike, if i == last { 1. } else { 0. });
            if !f.amount.is_finite() {
                return Err(HwFitError::NonEquivalentSwap);
            }
        }
        let mut h = Self {
            reference_date: origin,
            model_clock: curve_clock.clone(),
            expiry,
            start,
            end,
            model_expiry,
            model_start,
            quote_time,
            annuity,
            forward,
            strike,
            payer,
            ds,
            flows,
            quote_model: c.quote_model,
            vol: 0.,
            market: 0.,
        };
        h.set_vol(q.volatility)?;
        Ok(h)
    }
    fn set_vol(&mut self, v: f64) -> Result<(), HwFitError> {
        if !v.is_finite() || v <= 0. {
            return Err(HwFitError::InvalidTerms);
        }
        let p = self.market_premium(v)?;
        if !p.is_finite() || p <= 0. {
            return Err(HwFitError::UnidentifiableVol);
        }
        self.vol = v;
        self.market = p;
        Ok(())
    }
    pub fn with_volatility(&self, v: f64) -> Result<Self, HwFitError> {
        let mut h = self.clone();
        h.set_vol(v)?;
        Ok(h)
    }
    pub fn expiry(&self) -> Date {
        self.expiry
    }
    pub fn start(&self) -> Date {
        self.start
    }
    pub fn end(&self) -> Date {
        self.end
    }
    pub fn strike(&self) -> f64 {
        self.strike
    }
    pub fn forward(&self) -> f64 {
        self.forward
    }
    pub fn annuity(&self) -> f64 {
        self.annuity
    }
    pub fn is_payer(&self) -> bool {
        self.payer
    }
    pub fn volatility(&self) -> f64 {
        self.vol
    }
    pub fn market_value(&self) -> f64 {
        self.market
    }
    fn market_premium<T: Real>(&self, vol: T) -> Result<T, HwFitError> {
        let model = match self.quote_model {
            OptionletModel::Normal => OptionletModel::Normal,
            OptionletModel::ShiftedLognormal { shift } => OptionletModel::ShiftedLognormal {
                shift: T::from_f64(shift),
            },
        };
        Ok(crate::dated_swaption::swaption_premium(
            model,
            T::from_f64(self.forward),
            T::from_f64(self.strike),
            self.quote_time,
            vol,
            self.payer,
            T::from_f64(self.annuity),
        )?)
    }
    pub fn model_value<T: Real>(&self, m: &HullWhite1F<T>) -> Result<T, HwFitError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if [m.a, m.sigma]
                .iter()
                .any(|v| !v.all_lanes_finite() || v.val() < 0.)
            {
                return Err(HwBondOptionError::InvalidTerms.into());
            }
            let width = m.sigma
                * crate::dated_hw_swaption::unit_var(m, self.model_expiry).sqrt()
                * (-m.a * (self.model_start - self.model_expiry)).exp();
            let terms = self
                .flows
                .iter()
                .map(|cash| ql_vol::gaussian_exposure::GaussianTerm {
                    pv: T::from_f64(cash.discount * cash.amount),
                    vol: width * m.b_factor(self.model_start, cash.payment_time),
                })
                .collect();
            Ok(crate::swaption::coupon_swaption(
                terms,
                T::from_f64(self.ds),
                T::from_f64((self.strike - self.forward) * self.annuity),
                self.payer,
            )?)
        })
    }
    fn residual<T: Real>(
        &self,
        m: &HullWhite1F<T>,
        vol: T,
        obj: HwFitObjective,
    ) -> Result<T, HwFitError> {
        let p = self.model_value(m)?;
        let r = match obj {
            HwFitObjective::AbsolutePrice => p - self.market_premium(vol)?,
            HwFitObjective::RelativePrice => {
                let market = self.market_premium(vol)?;
                (p - market) / market
            }
            HwFitObjective::ImpliedVolatility => {
                let unit = p / self.annuity;
                let e = T::from_f64(self.quote_time);
                if unit.val() <= 0. {
                    return Err(HwFitError::UnidentifiableVol);
                }
                let iv = match self.quote_model {
                    OptionletModel::Normal => implied_normal_vol(
                        T::from_f64(self.forward),
                        T::from_f64(self.strike),
                        e,
                        unit,
                        self.payer,
                    ),
                    OptionletModel::ShiftedLognormal { shift } => implied_black_with_difference(
                        T::from_f64(self.forward + shift),
                        T::from_f64(self.strike + shift),
                        T::from_f64(self.forward - self.strike),
                        e,
                        unit,
                        self.payer,
                    ),
                }
                .map_err(|_| HwFitError::UnidentifiableVol)?;
                if iv.val() <= 0. {
                    return Err(HwFitError::UnidentifiableVol);
                }
                iv - vol
            }
        };
        r.all_lanes_finite()
            .then_some(r)
            .ok_or(HwFitError::NoConvergence)
    }
}

#[derive(Clone, Debug)]
pub struct HwFitRow {
    pub market_value: f64,
    pub model_value: f64,
    /// Model minus market in the requested objective's units.
    pub residual: f64,
}
#[derive(Clone, Debug)]
pub struct HwCalibrationResult {
    pub model: HullWhite1F<f64>,
    pub rows: Vec<HwFitRow>,
    pub sum_squared_error: f64,
    /// Ratio of largest/smallest singular values of the log-parameter price/error Jacobian.
    pub condition_number: f64,
    /// d(a,sigma) per unit annual quote, holding the curve fixed and refitting.
    pub quote_risk: Vec<[f64; 2]>,
}

impl HwCalibrationResult {
    /// Model parameters seeded from annual market quote directions. The
    /// nominal curve, contractual terms, and fixed parameters stay fixed.
    pub fn with_quote_seeds<const N: usize>(
        &self,
        seeds: &[[f64; N]],
    ) -> Result<HullWhite1F<ql_ad::Dual<N>>, HwFitError> {
        if seeds.len() != self.quote_risk.len() || seeds.iter().flatten().any(|v| !v.is_finite()) {
            return Err(HwFitError::InvalidTerms);
        }
        let lift = |v, k: usize| {
            let d = std::array::from_fn(|i| {
                self.quote_risk
                    .iter()
                    .zip(seeds)
                    .fold(0., |acc, (s, q)| s[k].mul_add(q[i], acc))
            });
            let x = ql_ad::Dual { val: v, d };
            if x.all_lanes_finite() {
                Ok(x)
            } else {
                Err(HwFitError::RankDeficient)
            }
        };
        Ok(HullWhite1F {
            a: lift(self.model.a, 0)?,
            sigma: lift(self.model.sigma, 1)?,
        })
    }
}
/// Unit-weight nonlinear least squares. Fit positive sigma and, if requested,
/// positive mean reversion; a fixed reversion may be zero. Reject singular fits.
/// Quote sensitivities use the full residual Hessian at the solution.
pub fn calibrate_dated_hull_white(
    helpers: &[HwCalibrationHelper],
    reversion: HwReversionFit,
    initial_sigma: f64,
    objective: HwFitObjective,
) -> Result<HwCalibrationResult, HwFitError> {
    let (a, free) = match reversion {
        HwReversionFit::Fixed(a) => (a, false),
        HwReversionFit::Free { initial } => (initial, true),
    };
    let n = if free { 2 } else { 1 };
    if !a.is_finite()
        || a < 0.
        || free && a == 0.
        || !initial_sigma.is_finite()
        || initial_sigma <= 0.
    {
        return Err(HwFitError::InvalidTerms);
    }
    if helpers.len() < n {
        return Err(HwFitError::RankDeficient);
    }
    let start = if free {
        vec![a.ln(), initial_sigma.ln()]
    } else {
        vec![initial_sigma.ln()]
    };
    let scale = match objective {
        HwFitObjective::AbsolutePrice => helpers.iter().map(|h| h.market).fold(0., f64::max),
        HwFitObjective::RelativePrice => 1.,
        HwFitObjective::ImpliedVolatility => helpers.iter().map(|h| h.vol).fold(0., f64::max),
    };
    let run = |x: &DVector<f64>| {
        let m = HullWhite1F {
            a: if free {
                Dual::<2>::variable(x[0], 0).exp()
            } else {
                Dual::from_value(a)
            },
            sigma: Dual::variable(x[n - 1], n - 1).exp(),
        };
        let mut jac = DMatrix::zeros(helpers.len(), n);
        let mut r = DVector::zeros(helpers.len());
        for (i, h) in helpers.iter().enumerate() {
            let z = h.residual(&m, Dual::from_value(h.vol), objective)? / scale;
            r[i] = z.val;
            for k in 0..n {
                jac[(i, k)] = z.d[k];
            }
        }
        Ok::<_, HwFitError>((r, jac))
    };
    let start = DVector::from_vec(start);
    run(&start)?; // preserve a typed initial quote/model domain failure
    let theta = ql_math::levenberg_marquardt(
        start,
        |p| {
            run(p).unwrap_or_else(|_| {
                (
                    DVector::from_element(helpers.len(), f64::NAN),
                    DMatrix::zeros(helpers.len(), n),
                )
            })
        },
        1e-12,
        300,
    )
    .map_err(|_| HwFitError::NoConvergence)?;
    let (r, j) = run(&theta)?;
    let singular = j.clone().svd(false, false).singular_values;
    let (top, low) = (singular[0], singular[n - 1]);
    if !top.is_finite() || low <= top * f64::EPSILON.sqrt() {
        return Err(HwFitError::RankDeficient);
    }
    let model = HullWhite1F {
        a: if free { theta[0].exp() } else { a },
        sigma: theta[n - 1].exp(),
    };
    let mut rows = vec![];
    let mut hessian = DMatrix::<f64>::zeros(n, n);
    let mut mixed = DMatrix::<f64>::zeros(n, helpers.len());
    for (i, h) in helpers.iter().enumerate() {
        let m = HullWhite1F {
            a: if free {
                Dual2::<3>::variable(theta[0], 0).exp()
            } else {
                Dual2::from_value(a)
            },
            sigma: Dual2::variable(theta[n - 1], n - 1).exp(),
        };
        let z = h.residual(&m, Dual2::variable(h.vol, 2), objective)? / scale;
        for k in 0..n {
            for l in 0..n {
                hessian[(k, l)] += z.d1[k] * z.d1[l] + z.val * z.d2[k][l];
            }
            mixed[(k, i)] = -(z.d1[k] * z.d1[2] + z.val * z.d2[k][2]);
        }
        rows.push(HwFitRow {
            market_value: h.market,
            model_value: h.model_value(&model)?,
            residual: z.val * scale,
        });
    }
    // Avoid interpreting a stalled/damped step as a locally stationary fit.
    for k in 0..n {
        if j.column(k).dot(&r).abs() > 1e-7 * j.column(k).norm() * (1. + r.norm()) {
            return Err(HwFitError::NoConvergence);
        }
    }
    let sensitivities = hessian
        .cholesky()
        .ok_or(HwFitError::RankDeficient)?
        .solve(&mixed);
    let quote_risk = (0..helpers.len())
        .map(|i| {
            [
                if free {
                    model.a * sensitivities[(0, i)]
                } else {
                    0.
                },
                model.sigma * sensitivities[(n - 1, i)],
            ]
        })
        .collect::<Vec<_>>();
    let sum_squared_error = rows.iter().map(|p| p.residual * p.residual).sum::<f64>();
    if !sum_squared_error.is_finite() || quote_risk.iter().flatten().any(|v| !v.is_finite()) {
        return Err(HwFitError::NoConvergence);
    }
    Ok(HwCalibrationResult {
        model,
        rows,
        sum_squared_error,
        condition_number: top / low,
        quote_risk,
    })
}
