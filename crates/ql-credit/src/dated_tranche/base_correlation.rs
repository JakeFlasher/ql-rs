//! A quoted Gaussian base correlation is not a tranche-loss distribution.
use super::{DatedEtlSurface, EtlPillar, TrancheError};
use crate::{SurvivalProbabilityCurve, vasicek_lhp_closed_form_base_tranche_loss};
use ql_ad::{Real, TapeScope};
use ql_math::{BicubicSplineInterpolator, BilinearInterpolator, Interpolator2D};
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period};
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BaseCorrelationInterpolation {
    Bilinear,
    NaturalBicubic,
}

/// Rebuild a snapshot after changing quotes or rolling the evaluation date.
/// Matrix rows are detachments, columns are tenors. Values are latent Gaussian
/// correlations, not factor loadings, compound correlations or expected losses.
#[derive(Clone, Debug)]
pub struct BaseCorrelationMarket<T: Real = f64> {
    pub settlement_days: u32,
    pub calendar: BitsetCalendar,
    pub convention: BusinessDayConvention,
    pub clock: DayCounter,
    pub tenors: Vec<Period>,
    pub detachments: Vec<f64>,
    pub correlations: Vec<Vec<T>>,
    pub interpolation: BaseCorrelationInterpolation,
}
#[derive(Clone, Debug)]
enum QuoteGrid<T: Real> {
    Linear(BilinearInterpolator<T>),
    Cubic(BicubicSplineInterpolator<T>),
}
#[derive(Clone, Debug)]
pub struct DatedBaseCorrelation<T: Real = f64> {
    reference: Date,
    dates: Vec<Date>,
    clock: DayCounter,
    strikes: usize,
    grid: QuoteGrid<T>,
    constant_quote: Option<f64>,
}

impl<T: Real> BaseCorrelationMarket<T> {
    pub fn surface(&self, as_of: Date) -> Result<DatedBaseCorrelation<T>, TrancheError> {
        TapeScope::rollback_on_err(|| {
            let n = self.detachments.len();
            if n == 0
                || self.tenors.is_empty()
                || self.correlations.len() != n
                || self
                    .correlations
                    .iter()
                    .any(|r| r.len() != self.tenors.len())
            {
                return Err(TrancheError::Shape);
            }
            if self.detachments.iter().any(|&k| !(k > 0. && k <= 1.))
                || self.detachments.windows(2).any(|p| p[0] >= p[1])
                || self
                    .correlations
                    .iter()
                    .flatten()
                    .any(|v| !v.all_lanes_finite() || !(0. ..=1.).contains(&v.val()))
            {
                return Err(TrancheError::Domain);
            }
            let lag = i32::try_from(self.settlement_days).map_err(|_| TrancheError::Date)?;
            let advance = |d, p, b| {
                self.calendar
                    .try_advance(d, p, b, false)
                    .map_err(|_| TrancheError::Date)
            };
            let reference = advance(as_of, Period::Days(lag), BusinessDayConvention::Following)?;
            if self.clock.year_fraction(reference, reference, None, None) != 0. {
                return Err(TrancheError::Date);
            }
            let mut dates = Vec::with_capacity(self.tenors.len());
            let mut ts = Vec::with_capacity(self.tenors.len());
            for &p in &self.tenors {
                let d = advance(reference, p, self.convention)?;
                let t = self.clock.year_fraction(reference, d, None, None);
                if p.compare_length(Period::Days(0)) != Some(Ordering::Greater)
                    || d <= *dates.last().unwrap_or(&reference)
                    || !t.is_finite()
                    || t <= *ts.last().unwrap_or(&0.)
                {
                    return Err(TrancheError::Date);
                }
                dates.push(d);
                ts.push(t);
            }
            let first = self.correlations[0][0].val();
            let constant_quote = self
                .correlations
                .iter()
                .flatten()
                .all(|q| q.val() == first)
                .then_some(first);
            let mut ks = self.detachments.clone();
            let mut z = self.correlations.clone();
            // A single quoted strip is constant along its missing dimension;
            // strict range checks still use only the real market pillars.
            if ks.len() == 1 {
                ks.push(ks[0] + 1.);
                z.push(z[0].clone());
            }
            if ts.len() == 1 {
                ts.push(ts[0] + 1.);
                for row in &mut z {
                    row.push(row[0]);
                }
            }
            let grid = match self.interpolation {
                BaseCorrelationInterpolation::Bilinear => QuoteGrid::Linear(
                    BilinearInterpolator::try_new(ks, ts, z).map_err(|_| TrancheError::Domain)?,
                ),
                BaseCorrelationInterpolation::NaturalBicubic => QuoteGrid::Cubic(
                    BicubicSplineInterpolator::try_new(ks, ts, z)
                        .map_err(|_| TrancheError::Domain)?,
                ),
            };
            Ok(DatedBaseCorrelation {
                reference,
                dates,
                clock: self.clock.clone(),
                strikes: n,
                constant_quote,
                grid,
            })
        })
    }
}

impl<T: Real> DatedBaseCorrelation<T> {
    pub fn reference_date(&self) -> Date {
        self.reference
    }
    pub fn pillar_dates(&self) -> &[Date] {
        &self.dates
    }
    pub fn max_date(&self) -> Date {
        self.dates[self.dates.len() - 1]
    }
    pub fn detachments(&self) -> &[f64] {
        let ks = match &self.grid {
            QuoteGrid::Linear(g) => &g.x,
            QuoteGrid::Cubic(g) => &g.x,
        };
        &ks[..self.strikes]
    }
    /// Rejects requests outside the quoted rectangle. Also rejects a cubic
    /// overshoot outside `[0, 1]` rather than passing it to a loss model.
    pub fn correlation(&self, date: Date, detachment: f64) -> Result<T, TrancheError> {
        self.quote(date, detachment, false)
    }
    /// Flat quote wings in both tenor and detachment, never before reference.
    pub fn correlation_flat(&self, date: Date, detachment: f64) -> Result<T, TrancheError> {
        self.quote(date, detachment, true)
    }
    /// Reprice *quoted pillars* with a homogeneous Gaussian LHP and test them
    /// for consistency as a dated, piecewise-linear expected-loss surface.
    /// Off-pillar interpolation is then in losses, **not** base correlation.
    /// `index_dates` are optional intervening index-EL clock observations on
    /// the supplied hazard curve; with no marks, interpolate in calendar days.
    pub fn gaussian_etl_surface(
        &self,
        curve: &SurvivalProbabilityCurve<T>,
        clock: &DayCounter,
        recovery: f64,
        index_dates: &[Date],
    ) -> Result<DatedEtlSurface<T>, TrancheError> {
        TapeScope::rollback_on_err(|| {
            if !(0. ..=1.).contains(&recovery) {
                return Err(TrancheError::Domain);
            }
            curve.validate_nodes().map_err(|_| TrancheError::Domain)?;
            let origin = curve.reference_date;
            if origin > self.reference
                || clock.year_fraction(origin, origin, None, None) != 0.
                || index_dates.windows(2).any(|p| p[0] >= p[1])
                || index_dates
                    .iter()
                    .any(|&d| d < self.reference || d > self.max_date())
            {
                return Err(TrancheError::Date);
            }
            let start = clock.year_fraction(origin, self.reference, None, None);
            if !start.is_finite() || start < 0. {
                return Err(TrancheError::Date);
            }
            let prob = |d| {
                let end = clock.year_fraction(origin, d, None, None);
                if !end.is_finite() || end < start {
                    return Err(TrancheError::Date);
                }
                let p = curve.conditional_default_probability(start, end);
                if p.all_lanes_finite() && (0. ..=1.).contains(&p.val()) {
                    Ok(p)
                } else {
                    Err(TrancheError::Numerical)
                }
            };
            let cap = 1. - recovery;
            let strikes = &self.detachments()[..self.detachments().partition_point(|&k| k < cap)];
            let mut rows = Vec::with_capacity(self.dates.len());
            for &date in &self.dates {
                let p = prob(date)?;
                let mut base_losses = Vec::with_capacity(strikes.len());
                for &k in strikes {
                    let rho = self.correlation(date, k)?;
                    let b = vasicek_lhp_closed_form_base_tranche_loss(
                        p,
                        T::from_f64(recovery),
                        T::from_f64(k),
                        rho,
                    );
                    if !b.all_lanes_finite() {
                        return Err(TrancheError::UndefinedRisk);
                    }
                    base_losses.push(b);
                }
                rows.push(EtlPillar {
                    date,
                    detachments: strikes.to_vec(),
                    base_losses,
                    index_loss: p * cap,
                });
            }
            let marks = index_dates
                .iter()
                .filter(|&&d| d != self.reference && self.dates.binary_search(&d).is_err())
                .map(|&d| Ok((d, prob(d)? * cap)))
                .collect::<Result<Vec<_>, TrancheError>>()?;
            DatedEtlSurface::new(self.reference, cap, rows, &marks)
        })
    }
    fn quote(&self, date: Date, k: f64, flat: bool) -> Result<T, TrancheError> {
        TapeScope::rollback_on_err(|| {
            let ks = self.detachments();
            let (lo, hi) = (ks[0], ks[ks.len() - 1]);
            if date < self.reference || (!flat && (date < self.dates[0] || date > self.max_date()))
            {
                return Err(TrancheError::Date);
            }
            if !(0. ..=1.).contains(&k) || (!flat && !(lo..=hi).contains(&k)) {
                return Err(TrancheError::Domain);
            }
            let date = date.clamp(self.dates[0], self.max_date());
            let t = T::from_f64(self.clock.year_fraction(self.reference, date, None, None));
            let k = T::from_f64(k.clamp(lo, hi));
            let eval = |times: &[f64]| {
                t.val().is_finite() && t.val() >= times[0] && t.val() <= times[self.dates.len() - 1]
            };
            let q = match &self.grid {
                QuoteGrid::Linear(g) if eval(&g.y) => g.eval(k, t),
                QuoteGrid::Cubic(g) if eval(&g.y) => g.eval(k, t),
                _ => return Err(TrancheError::Date),
            };
            if !q.all_lanes_finite() {
                return Err(TrancheError::Numerical);
            }
            // A bilinear price is a convex combination. Restore its exact bounds
            // (and constants for either interpolant) if weight summation rounded
            // off by a last bit. Do not mask actual cubic overshoots or lose jets.
            let primal = self.constant_quote.unwrap_or_else(|| match self.grid {
                QuoteGrid::Linear(_) => q.val().clamp(0., 1.),
                QuoteGrid::Cubic(_) => q.val(),
            });
            if !(0. ..=1.).contains(&primal) {
                return Err(TrancheError::Domain);
            }
            Ok(if primal == q.val() {
                q
            } else {
                q - q.val() + primal
            })
        })
    }
}

/// Scalar Gaussian base correlation implied by a *single unconditional capped
/// loss*, not by a running or upfront premium. At a full-pool cap, for example,
/// the index mean contains no correlation information.
pub fn implied_gaussian_base_correlation(
    pd: f64,
    recovery: f64,
    detachment: f64,
    base_loss: f64,
) -> Result<f64, TrancheError> {
    if [pd, recovery, detachment, base_loss]
        .into_iter()
        .any(|v| !(0. ..=1.).contains(&v))
    {
        return Err(TrancheError::Domain);
    }
    let lgd = 1. - recovery;
    let (low, high) = (pd * lgd.min(detachment), (pd * lgd).min(detachment));
    if !(low..=high).contains(&base_loss) {
        return Err(TrancheError::InconsistentLoss);
    }
    if low == high {
        return Err(TrancheError::Unidentified);
    }
    if base_loss == low {
        return Ok(1.);
    }
    if base_loss == high {
        return Ok(0.);
    }
    let residual =
        |rho| vasicek_lhp_closed_form_base_tranche_loss(pd, recovery, detachment, rho) - base_loss;
    let rho = ql_math::bisection_solve(residual, 0., 1., 0., 1100)
        .map_err(|_| TrancheError::Numerical)?;
    let err = residual(rho);
    // Near a singular end even adjacent representable rhos can bracket two
    // very different prices. Don't report a fit in that case.
    if !err.is_finite() || err.abs() > 64. * f64::EPSILON * base_loss {
        return Err(TrancheError::Numerical);
    }
    Ok(rho)
}
