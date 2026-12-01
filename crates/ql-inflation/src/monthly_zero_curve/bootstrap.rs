//! Reprice real dated swaps. A linear CPI observation can reach beyond its chosen pillar,
//! so the full quote/rate Jacobian need not be triangular.
use super::{MonthlyZeroCurve, MonthlyZeroError, MonthlyZeroTerms};
use crate::{CpiInterpolation, DatedZciis, MonthlyCpiHistory, cpi_month_offset};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Real};
use ql_curves::{FrozenDiscount, SwapValuationDates, YieldTermStructure};
use ql_time::{Date, DayCounter};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MonthlyZeroPillar {
    /// QuantLib's explicitly dated helper uses the *effective* date's interpolation
    /// weight to choose the left or right lagged maturity month. Ties choose left.
    Dominant,
    /// The last month with nonzero weight in the actual end observation.
    LastUsed,
}

#[derive(Clone, Debug)]
pub struct DatedZciisRateHelper {
    trade: DatedZciis,
    quote: f64,
    pillar: Date,
    latest: Date,
}
impl DatedZciisRateHelper {
    pub fn new(
        trade: DatedZciis,
        quote: f64,
        mode: MonthlyZeroPillar,
    ) -> Result<Self, MonthlyZeroError> {
        if !quote.is_finite() || quote <= -1. {
            return Err(MonthlyZeroError::InvalidLadder);
        }
        let end = trade.end_observation();
        let left = end.first_month();
        let latest = if trade.interpolation() == CpiInterpolation::Linear {
            cpi_month_offset(left, 1)?
        } else {
            left
        };
        let pillar = match mode {
            MonthlyZeroPillar::LastUsed => end.latest_month(),
            MonthlyZeroPillar::Dominant => {
                if trade
                    .start_observation()
                    .second_month()
                    .is_some_and(|(_, w)| w > 0.5)
                {
                    latest
                } else {
                    left
                }
            }
        };
        Ok(Self {
            trade,
            quote,
            pillar,
            latest,
        })
    }
    pub fn earliest_date(&self) -> Date {
        self.trade.end_observation().first_month()
    }
    pub fn pillar_date(&self) -> Date {
        self.pillar
    }
    /// Conservative upper fixing month, including the following month for day-one linear helpers.
    pub fn latest_relevant_date(&self) -> Date {
        self.latest
    }
    pub fn quote(&self) -> f64 {
        self.quote
    }
    pub fn implied_quote<T: Real>(
        &self,
        curve: &MonthlyZeroCurve<T>,
        market: &MonthlyZciisMarket<'_>,
    ) -> Result<T, MonthlyZeroError> {
        self.trade
            .price(
                market.as_of,
                market.history,
                &FrozenDiscount(market.discount),
                market.discount_clock,
                market.dates,
                T::zero(),
                |d| curve.monthly_level(d),
            )?
            .fair_fixed_rate
            .ok_or(MonthlyZeroError::InvalidLadder)
    }
}
pub struct MonthlyZciisMarket<'a> {
    pub as_of: Date,
    pub history: &'a MonthlyCpiHistory,
    pub discount: &'a dyn YieldTermStructure<f64>,
    pub discount_clock: &'a DayCounter,
    pub dates: SwapValuationDates,
}
#[derive(Debug, Clone)]
pub struct MonthlyZciisCalibration {
    pub curve: MonthlyZeroCurve,
    /// d(non-base raw rate knots)/d(annual market quotes), in supplied pillar order.
    pub quote_sensitivity: DMatrix<f64>,
}

impl MonthlyZciisCalibration {
    /// Lift raw zero knots into first-order market quote directions without
    /// refitting. The base CPI is observed, but its raw zero knot tracks
    /// the first solved knot exactly as it did in the calibration.
    pub fn with_quote_seeds<const N: usize>(
        &self,
        quotes: &[[f64; N]],
    ) -> Result<MonthlyZeroCurve<Dual<N>>, MonthlyZeroError> {
        let data = self.curve.rates();
        let n = data.len() - 1;
        if quotes.len() != n
            || self.quote_sensitivity.shape() != (n, n)
            || quotes.iter().flatten().any(|x| !x.is_finite())
        {
            return Err(MonthlyZeroError::InvalidLadder);
        }
        let mut rates = Vec::with_capacity(data.len());
        for (i, &val) in data.iter().enumerate() {
            let row = i.saturating_sub(1);
            let d = std::array::from_fn(|k| {
                (0..n).fold(0., |x, j| {
                    self.quote_sensitivity[(row, j)].mul_add(quotes[j][k], x)
                })
            });
            rates.push(Dual { val, d });
        }
        MonthlyZeroCurve::new(
            self.curve.terms().clone(),
            self.curve.dates().to_vec(),
            rates,
        )
    }
    /// Helpers must have unique increasing pillars. In the calibrated curve the base
    /// raw rate equals the first solved rate; the base CPI remains a known constant.
    /// If a dominant pillar precedes the last weighted fixing, select explicit
    /// extrapolation (linear matches QuantLib) or construct a last-used pillar.
    pub fn fit(
        terms: MonthlyZeroTerms,
        market: &MonthlyZciisMarket<'_>,
        helpers: &[DatedZciisRateHelper],
    ) -> Result<Self, MonthlyZeroError> {
        let n = helpers.len();
        if n == 0
            || helpers
                .iter()
                .any(|h| h.trade.index() != market.history.index())
            || helpers[0].pillar <= terms.base_month
            || helpers.windows(2).any(|w| w[0].pillar >= w[1].pillar)
            || market.history.index().historical_level(
                terms.base_month,
                market.as_of,
                market.history,
            )? != Some(terms.base_cpi)
        {
            return Err(MonthlyZeroError::InvalidLadder);
        }
        let dates: Vec<_> = std::iter::once(terms.base_month)
            .chain(helpers.iter().map(|h| h.pillar))
            .collect();
        let curve = |rates: &[f64]| {
            MonthlyZeroCurve::new(
                terms.clone(),
                dates.clone(),
                std::iter::once(rates[0])
                    .chain(rates.iter().copied())
                    .collect(),
            )
        };
        let mut rates = DVector::zeros(n);
        for _ in 0..48 {
            let c = curve(rates.as_slice())?;
            let residual = residuals(&c, market, helpers)?;
            let mut j = DMatrix::zeros(n, n);
            for k in 0..n {
                let nodes: Vec<_> = rates
                    .iter()
                    .enumerate()
                    .map(|(i, &val)| Dual {
                        val,
                        d: [f64::from(i == k)],
                    })
                    .collect();
                let trial = MonthlyZeroCurve::new(
                    terms.clone(),
                    dates.clone(),
                    std::iter::once(nodes[0]).chain(nodes).collect(),
                )?;
                for (i, h) in helpers.iter().enumerate() {
                    j[(i, k)] = h.implied_quote(&trial, market)?.d[0];
                }
            }
            let lu = crate::quote_lu(j).ok_or(MonthlyZeroError::InvalidLadder)?;
            let err = residual.amax();
            if err <= 3e-14 {
                let inv = lu.try_inverse().ok_or(MonthlyZeroError::InvalidLadder)?;
                if inv.iter().any(|x| !x.is_finite()) {
                    return Err(MonthlyZeroError::InvalidLadder);
                }
                return Ok(Self {
                    curve: c,
                    quote_sensitivity: inv,
                });
            }
            let step = lu.solve(&residual).ok_or(MonthlyZeroError::InvalidLadder)?;
            let mut scale = 1.;
            let mut improved = None;
            for _ in 0..40 {
                let candidate = &rates - scale * &step;
                if let Ok(next) = curve(candidate.as_slice())
                    && let Ok(v) = residuals(&next, market, helpers)
                    && v.amax() < err
                {
                    improved = Some(candidate);
                    break;
                }
                scale *= 0.5;
            }
            rates = improved.ok_or(MonthlyZeroError::NoConvergence)?;
        }
        Err(MonthlyZeroError::NoConvergence)
    }
}
fn residuals(
    c: &MonthlyZeroCurve,
    market: &MonthlyZciisMarket<'_>,
    helpers: &[DatedZciisRateHelper],
) -> Result<DVector<f64>, MonthlyZeroError> {
    let v = helpers
        .iter()
        .map(|h| Ok(h.implied_quote(c, market)? - h.quote))
        .collect::<Result<Vec<_>, MonthlyZeroError>>()?;
    if v.iter().any(|x| !x.is_finite()) {
        return Err(MonthlyZeroError::InvalidValue);
    }
    Ok(DVector::from_vec(v))
}
