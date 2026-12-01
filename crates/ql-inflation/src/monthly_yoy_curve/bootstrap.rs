use super::{MonthlyYoyCurve, MonthlyYoyCurveError as Error, MonthlyYoyTerms};
use crate::{
    CpiInterpolation, DatedMultiplicativeSeasonality, DatedYoyError, DatedYoySwap, YoyHistory,
    cpi_month_offset,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Real};
use ql_curves::{FrozenDiscount, SwapValuationDates, YieldTermStructure};
use ql_time::{Date, DayCounter, days_in_month};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MonthlyYoyPillar {
    /// Last monthly rate the final coupon can actually use.
    LastUsed,
    /// QuantLib LastRelevantDate: pass the explicit helper start date, or
    /// the maturity date for a relative-start helper. Ties favor the left month.
    DominantAt(Date),
}

fn resolve_yoy_pillar(
    trade: &DatedYoySwap,
    mode: MonthlyYoyPillar,
) -> Result<(Date, Date, Date), Error> {
    let end = trade
        .yoy_leg()
        .last()
        .ok_or(Error::InvalidLadder)?
        .observation;
    let earliest = end.first_month();
    let latest = if trade.interpolation() == CpiInterpolation::Linear {
        cpi_month_offset(earliest, 1)?
    } else {
        earliest
    };
    let pillar = match mode {
        MonthlyYoyPillar::LastUsed => end.latest_month(),
        MonthlyYoyPillar::DominantAt(d) => {
            let (y, m, day) = d.ymd();
            if (day - 1) * 2 > days_in_month(y, m) {
                latest
            } else {
                earliest
            }
        }
    };
    Ok((pillar, earliest, latest))
}

#[derive(Clone, Debug)]
pub struct DatedYoyRateHelper {
    trade: DatedYoySwap,
    quote: f64,
    pillar: Date,
    earliest: Date,
    latest: Date,
}
impl DatedYoyRateHelper {
    pub fn new(trade: DatedYoySwap, quote: f64, mode: MonthlyYoyPillar) -> Result<Self, Error> {
        if !quote.is_finite() || quote <= -1. {
            return Err(Error::InvalidLadder);
        }
        let (pillar, earliest, latest) = resolve_yoy_pillar(&trade, mode)?;
        Ok(Self {
            trade,
            quote,
            pillar,
            earliest,
            latest,
        })
    }
    pub fn trade(&self) -> &DatedYoySwap {
        &self.trade
    }
    pub fn quote(&self) -> f64 {
        self.quote
    }
    pub fn earliest_date(&self) -> Date {
        self.earliest
    }
    pub fn pillar_date(&self) -> Date {
        self.pillar
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.latest
    }

    pub fn implied_quote<T: Real>(
        &self,
        c: &MonthlyYoyCurve<T>,
        m: &MonthlyYoyMarket<'_>,
    ) -> Result<T, Error> {
        // Only YoY-rate knots vary. Nominal DFs, observed prints and optional
        // zero-CPI projection belong to the exogenous market.
        let mut cpi = |d| -> Result<T, Error> {
            let f = m
                .forecast_cpi
                .ok_or(DatedYoyError::MissingCpiProjection(d))?;
            Ok(T::from_f64(f(d)?))
        };
        self.trade
            .price(
                m.as_of,
                m.history,
                &FrozenDiscount(m.discount),
                m.discount_clock,
                m.dates,
                T::zero(),
                T::zero(),
                |d| c.monthly_rate(d),
                Some(&mut cpi),
            )?
            .fair_fixed_rate
            .ok_or(Error::InvalidLadder)
    }
}

#[derive(Clone, Debug)]
pub struct DatedYoyAdHelper<T: Real = f64> {
    trade: DatedYoySwap,
    quote: T,
    pillar: Date,
    earliest: Date,
    latest: Date,
}

impl<T: Real> DatedYoyAdHelper<T> {
    pub fn new(trade: DatedYoySwap, quote: T, mode: MonthlyYoyPillar) -> Result<Self, Error> {
        if !quote.all_lanes_finite() || quote.val() <= -1. {
            return Err(Error::InvalidLadder);
        }
        let (pillar, earliest, latest) = resolve_yoy_pillar(&trade, mode)?;
        Ok(Self {
            trade,
            quote,
            pillar,
            earliest,
            latest,
        })
    }
    pub fn trade(&self) -> &DatedYoySwap {
        &self.trade
    }
    pub fn quote(&self) -> T {
        self.quote
    }
    pub fn earliest_date(&self) -> Date {
        self.earliest
    }
    pub fn pillar_date(&self) -> Date {
        self.pillar
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.latest
    }
    #[allow(clippy::too_many_arguments)]
    pub fn implied_quote<D: YieldTermStructure<T> + ?Sized>(
        &self,
        c: &MonthlyYoyCurve<T>,
        as_of: Date,
        history: YoyHistory<'_>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        forecast_cpi: Option<&dyn Fn(Date) -> Result<T, Error>>,
    ) -> Result<T, Error> {
        let mut cpi = |d| -> Result<T, Error> {
            let f = forecast_cpi.ok_or(DatedYoyError::MissingCpiProjection(d))?;
            f(d)
        };
        self.trade
            .price(
                as_of,
                history,
                discount,
                discount_clock,
                dates,
                T::zero(),
                T::zero(),
                |d| c.monthly_rate(d),
                Some(&mut cpi),
            )?
            .fair_fixed_rate
            .ok_or(Error::InvalidLadder)
    }
}

pub struct MonthlyYoyMarket<'a> {
    pub as_of: Date,
    pub history: YoyHistory<'a>,
    pub discount: &'a dyn YieldTermStructure<f64>,
    pub discount_clock: &'a DayCounter,
    pub dates: SwapValuationDates,
    /// Supplemental CPI projection for historical-ratio interpolation only.
    pub forecast_cpi: Option<&'a dyn Fn(Date) -> Result<f64, Error>>,
}

#[derive(Clone, Debug)]
pub struct MonthlyYoyCalibration {
    pub curve: MonthlyYoyCurve,
    /// D(non-base YoY knots)/D(par quotes), holding all exogenous inputs fixed.
    pub quote_sensitivity: DMatrix<f64>,
}
impl MonthlyYoyCalibration {
    pub fn with_quote_seeds<const N: usize>(
        &self,
        quotes: &[[f64; N]],
    ) -> Result<MonthlyYoyCurve<Dual<N>>, Error> {
        let data = self.curve.rates();
        let n = data.len() - 1;
        if quotes.len() != n
            || self.quote_sensitivity.shape() != (n, n)
            || quotes.iter().flatten().any(|x| !x.is_finite())
        {
            return Err(Error::InvalidLadder);
        }
        let mut pillar_rates = Vec::with_capacity(n);
        for row in 0..n {
            let val = data[row + 1];
            let d = std::array::from_fn(|k| {
                (0..n).fold(0., |x, col| {
                    self.quote_sensitivity[(row, col)].mul_add(quotes[col][k], x)
                })
            });
            pillar_rates.push(Dual { val, d });
        }
        MonthlyYoyCurve::new_with_seasonality(
            self.curve.terms().clone(),
            &self.curve.dates()[1..],
            &pillar_rates,
            self.curve.seasonality().cloned(),
        )
    }

    pub fn fit(
        terms: MonthlyYoyTerms,
        m: &MonthlyYoyMarket<'_>,
        helpers: &[DatedYoyRateHelper],
    ) -> Result<Self, Error> {
        Self::fit_with_seasonality(terms, m, helpers, None)
    }

    pub fn fit_with_seasonality(
        terms: MonthlyYoyTerms,
        m: &MonthlyYoyMarket<'_>,
        helpers: &[DatedYoyRateHelper],
        seasonality: Option<DatedMultiplicativeSeasonality>,
    ) -> Result<Self, Error> {
        let n = helpers.len();
        if n == 0
            || helpers[0].pillar <= terms.base_month
            || helpers.windows(2).any(|h| h[0].pillar >= h[1].pillar)
        {
            return Err(Error::InvalidLadder);
        }
        let pillars: Vec<_> = helpers.iter().map(|h| h.pillar).collect();
        let anchor = if let Some(s) = &seasonality {
            let f0 = s.yoy_growth_ratio(terms.base_month, terms.base_month)?;
            if f0 == 1.0 {
                terms.base_rate
            } else {
                (1.0 + terms.base_rate) / f0 - 1.0
            }
        } else {
            terms.base_rate
        };
        // The par quotes are affine in the raw YoY knots even under multiplicative
        // YoY seasonality `(1 + r) * f(m) - 1`.
        let mut rhs = DVector::zeros(n);
        let mut jac = DMatrix::zeros(n, n);
        for col in 0..n {
            let seed: Vec<_> = (0..n)
                .map(|i| Dual {
                    val: anchor,
                    d: [f64::from(i == col)],
                })
                .collect();
            let c = MonthlyYoyCurve::new_with_seasonality(
                terms.clone(),
                &pillars,
                &seed,
                seasonality.clone(),
            )?;
            for (i, h) in helpers.iter().enumerate() {
                let q = h.implied_quote(&c, m)?;
                jac[(i, col)] = q.d[0];
                if col == 0 {
                    rhs[i] = h.quote - q.val;
                }
            }
        }
        let lu = crate::quote_lu(jac).ok_or(Error::InvalidLadder)?;
        let rates = lu
            .solve(&rhs)
            .ok_or(Error::InvalidLadder)?
            .add_scalar(anchor);
        let inv = lu.try_inverse().ok_or(Error::InvalidLadder)?;
        let curve =
            MonthlyYoyCurve::new_with_seasonality(terms, &pillars, rates.as_slice(), seasonality)?;
        if !inv.iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidLadder);
        }
        for h in helpers {
            if (h.implied_quote(&curve, m)? - h.quote).abs() > 1e-12 * (1. + h.quote.abs()) {
                return Err(Error::InvalidLadder);
            }
        }
        Ok(Self {
            curve,
            quote_sensitivity: inv,
        })
    }
}

struct PrimalYoyDiscount<'a, T: Real, D: YieldTermStructure<T> + ?Sized>(
    &'a D,
    std::marker::PhantomData<T>,
);
impl<T: Real, D: YieldTermStructure<T> + ?Sized> YieldTermStructure<f64>
    for PrimalYoyDiscount<'_, T, D>
{
    fn reference_date(&self) -> Date {
        self.0.reference_date()
    }
    fn discount_factor(&self, t: f64) -> f64 {
        self.0.discount_factor(t).val()
    }
    fn zero_rate(&self, t: f64) -> f64 {
        self.0.zero_rate(t).val()
    }
    fn instantaneous_forward(&self, t: f64) -> f64 {
        self.0.instantaneous_forward(t).val()
    }
}

/// Bootstrap a `MonthlyYoyCurve<T>` (`f64`, `Dual<N>`, `Dual2<N>`, `TapeVar`) with optional
/// `DatedMultiplicativeSeasonality` and exact first- and second-order IFT sensitivities.
#[allow(clippy::too_many_arguments)]
pub fn bootstrap_monthly_yoy_curve<T: Real, D: YieldTermStructure<T> + ?Sized>(
    terms: MonthlyYoyTerms,
    as_of: Date,
    history: YoyHistory<'_>,
    discount: &D,
    discount_clock: &DayCounter,
    dates: SwapValuationDates,
    helpers: &[DatedYoyAdHelper<T>],
    forecast_cpi: Option<&dyn Fn(Date) -> Result<T, Error>>,
    seasonality: Option<DatedMultiplicativeSeasonality>,
) -> Result<MonthlyYoyCurve<T>, Error> {
    let n = helpers.len();
    if n == 0 {
        return Err(Error::InvalidLadder);
    }
    let scalar_helpers: Vec<DatedYoyRateHelper> = helpers
        .iter()
        .map(|h| DatedYoyRateHelper {
            trade: h.trade.clone(),
            quote: h.quote.val(),
            pillar: h.pillar,
            earliest: h.earliest,
            latest: h.latest,
        })
        .collect();
    let primal_disc = PrimalYoyDiscount(discount, std::marker::PhantomData);
    let scalar_cpi = |d: Date| -> Result<f64, Error> {
        let f = forecast_cpi.ok_or(DatedYoyError::MissingCpiProjection(d))?;
        Ok(f(d)?.val())
    };
    let scalar_market = MonthlyYoyMarket {
        as_of,
        history,
        discount: &primal_disc,
        discount_clock,
        dates,
        forecast_cpi: forecast_cpi.map(|_| &scalar_cpi as &dyn Fn(Date) -> Result<f64, Error>),
    };
    let cal = MonthlyYoyCalibration::fit_with_seasonality(
        terms,
        &scalar_market,
        &scalar_helpers,
        seasonality,
    )?;
    let pillars = &cal.curve.dates()[1..];
    let mut solved: Vec<T> = cal.curve.rates()[1..]
        .iter()
        .map(|&v| T::from_f64(v))
        .collect();
    let build = |s: &[T]| {
        MonthlyYoyCurve::new_with_seasonality(
            cal.curve.terms().clone(),
            pillars,
            s,
            cal.curve.seasonality().cloned(),
        )
    };
    let passes = if T::needs_second_order() { 2 } else { 1 };
    for _ in 0..passes {
        let c = build(&solved)?;
        let mut centered = Vec::with_capacity(n);
        let mut active = T::needs_second_order();
        for h in helpers {
            let imp = h.implied_quote(
                &c,
                as_of,
                history,
                discount,
                discount_clock,
                dates,
                forecast_cpi,
            )?;
            let diff = imp - h.quote;
            if !diff.all_lanes_finite() {
                return Err(Error::InvalidCurve);
            }
            let delta = diff - T::from_f64(diff.val());
            active |= delta.has_nonzero_derivative_lanes();
            centered.push(delta);
        }
        if !active {
            return Ok(c);
        }
        for row in 0..n {
            let mut step = T::zero();
            for col in 0..n {
                step = centered[col].mul_add(T::from_f64(cal.quote_sensitivity[(row, col)]), step);
            }
            solved[row] -= step;
        }
    }
    let out = build(&solved)?;
    for h in helpers {
        let diff = h.implied_quote(
            &out,
            as_of,
            history,
            discount,
            discount_clock,
            dates,
            forecast_cpi,
        )? - h.quote;
        if !diff.all_lanes_finite() || diff.val().abs() > 1e-12 * (1. + h.quote.val().abs()) {
            return Err(Error::InvalidCurve);
        }
    }
    Ok(out)
}
