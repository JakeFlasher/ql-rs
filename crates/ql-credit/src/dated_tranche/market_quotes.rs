//! Commercial inversion on fresh adjacent tranche contracts. At fixed index
//! marks, each contract's cash is affine in its own latest layer loss.
use super::etl::live_difference;
use super::{
    DatedEtlSurface, DatedSyntheticTranche, EtlPillar, TrancheError, TrancheGrid, TrancheHistory,
    TrancheLossLaw,
};
use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use ql_curves::{SwapValuationDates, YieldTermStructure};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Clone, Debug)]
pub struct TrancheQuotePillar<T: Real = f64> {
    pub date: Date,
    pub index_loss: T,
    /// Original deals (including running spread, signed upfront and actual
    /// cash dates), ordered from equity to the support of new pool loss.
    pub tranches: Vec<DatedSyntheticTranche<T>>,
}

#[derive(Clone, Debug)]
pub struct DatedTrancheMarket<T: Real = f64> {
    pub reference_date: Date,
    pub max_loss: f64,
    pub pillars: Vec<TrancheQuotePillar<T>>,
    pub index_clock: Vec<(Date, T)>,
}

#[derive(Clone, Copy, Debug)]
pub struct TrancheCalibrationSettings {
    /// Absolute tolerance on each original upfront fraction, not pool cash.
    pub upfront_tolerance: f64,
    /// Includes every actual trade valuation used to probe or reprice.
    pub max_trade_prices: usize,
}

impl Default for TrancheCalibrationSettings {
    fn default() -> Self {
        Self {
            upfront_tolerance: 1e-12,
            max_trade_prices: usize::MAX,
        }
    }
}

#[derive(Debug, Error, Clone, PartialEq)]
pub enum TrancheMarketError {
    #[error("invalid tranche market: {0}")]
    Input(TrancheError),
    #[error("invalid commercial quote at pillar {pillar}, layer {layer}")]
    InvalidQuote { pillar: usize, layer: usize },
    #[error("valuation failed at pillar {pillar}, layer {layer}: {source}")]
    Trade {
        pillar: usize,
        layer: usize,
        source: TrancheError,
    },
    #[error("the commercial cash does not identify a loss at pillar {pillar}, layer {layer}")]
    Unidentified { pillar: usize, layer: usize },
    #[error(
        "commercial cash requires an unattainable layer loss at pillar {pillar}, layer {layer}"
    )]
    Unattainable { pillar: usize, layer: usize },
    #[error("fitted losses are not an admissible dated surface: {0}")]
    Surface(TrancheError),
    #[error("original upfront repricing failed at pillar {pillar}, layer {layer}")]
    Repricing { pillar: usize, layer: usize },
    #[error("trade price budget exhausted")]
    Budget,
}

#[derive(Clone, Debug)]
pub struct TrancheMarketFit<T: Real = f64> {
    pub surface: DatedEtlSurface<T>,
    /// Original pool units, `[maturity][layer]`, as repriced on the final law.
    pub layer_losses: Vec<Vec<T>>,
    /// Final buyer fair upfront fraction less the supplied fraction, same layout.
    pub upfront_residuals: Vec<Vec<T>>,
    pub trade_prices: usize,
}

// An admissible one-layer term structure for *this* cash probe. No claim is
// made that provisional losses on uncalibrated strikes form a portfolio law.
struct LayerTrial<'a, T: Real> {
    clock: &'a DatedEtlSurface<T>,
    previous: &'a [Vec<T>],
    current: T,
    band: usize,
    strikes: (f64, f64),
}

impl<T: Real> TrancheLossLaw<T> for LayerTrial<'_, T> {
    fn reference_date(&self) -> Date {
        self.clock.reference_date()
    }
    fn expected_layer_loss(&self, date: Date, a: T, d: T) -> Result<T, TrancheError> {
        if (a.val(), d.val()) != self.strikes {
            return Err(TrancheError::Domain);
        }
        self.clock.interpolate_layer(date, |i| {
            if i == 0 {
                Ok(T::zero())
            } else if i == self.previous.len() + 1 {
                Ok(self.current)
            } else {
                self.previous
                    .get(i - 1)
                    .map(|p| p[self.band])
                    .ok_or(TrancheError::Date)
            }
        })
    }
}

fn cash_root<T: Real>(low: T, high: T, u0: T, u1: T, target: T) -> Option<T> {
    let den = u1 - u0;
    if den.val() == 0. {
        return None;
    }
    let (price, base) = if (target.val() - u0.val()).abs() <= (target.val() - u1.val()).abs() {
        (u0, low)
    } else {
        (u1, high)
    };
    Some((high - low).mul_add((target - price) / den, base))
}

fn bounded<T: Real>(
    v: T,
    low: T,
    high: T,
    scale: f64,
    pillar: usize,
    layer: usize,
) -> Result<T, TrancheMarketError> {
    if !v.all_lanes_finite() {
        return Err(TrancheMarketError::Input(TrancheError::Numerical));
    }
    let eps = 32. * f64::EPSILON * scale;
    if v.val() < low.val() - eps || v.val() > high.val() + eps {
        return Err(TrancheMarketError::Unattainable { pillar, layer });
    }
    // Roundoff of an endpoint accounting identity isn't a quote-sized projection.
    if (v.val() <= low.val() && live_difference(v, low))
        || (v.val() >= high.val() && live_difference(v, high))
    {
        return Err(TrancheMarketError::Input(TrancheError::UndefinedRisk));
    }
    let x = v.val().clamp(low.val(), high.val());
    Ok(if x == v.val() { v } else { (v - v.val()) + x })
}

// The one index identity fixes one otherwise free layer. Several constant-cash
// quotes can still have a unique answer if tail order or total loss pins them.
fn complete<T: Real>(
    mut levels: Vec<Option<T>>,
    prev: &[T],
    ks: &[f64],
    mean: T,
    h: usize,
) -> Result<Vec<T>, TrancheMarketError> {
    use TrancheMarketError as E;
    let holes: Vec<_> = (0..levels.len()).filter(|&j| levels[j].is_none()).collect();
    if holes.len() > 1 {
        let n = levels.len();
        let mut min = vec![T::zero(); n];
        let mut max = min.clone();
        let mut next = T::zero();
        for j in (0..n).rev() {
            let w = ks[j + 1] - ks[j];
            let old = prev[j] / w;
            next = next.max_val(old);
            if let Some(v) = levels[j] {
                if next.val() - v.val() / w > 64. * f64::EPSILON * next.val() {
                    return Err(E::Surface(TrancheError::InconsistentLoss));
                }
                next = v / w;
                min[j] = v;
            } else {
                min[j] = next * w;
            }
        }
        let mut last = T::one();
        for (j, v) in levels.iter().enumerate() {
            let w = ks[j + 1] - ks[j];
            max[j] = if let Some(v) = v {
                last = *v / w;
                *v
            } else {
                last * w
            };
        }
        let sum = |xs: &[T]| xs.iter().fold(T::zero(), |a, &x| a + x);
        let (lo, hi) = (sum(&min), sum(&max));
        if lo.val() > mean.val() || hi.val() < mean.val() {
            let e = 32. * f64::EPSILON * mean.val();
            if lo.val() - mean.val() > e || mean.val() - hi.val() > e {
                return Err(E::Unattainable {
                    pillar: h,
                    layer: holes[0],
                });
            }
        }
        // Away from a binding total these previously insensitive deals no
        // longer determine a unique distribution, even if the primal fits.
        if mean.val() <= lo.val() || mean.val() >= hi.val() {
            let (bound, row) = if mean.val() <= lo.val() {
                (lo, min)
            } else {
                (hi, max)
            };
            if live_difference(mean, bound) {
                return Err(E::Input(TrancheError::UndefinedRisk));
            }
            return Ok(row);
        }
        for &j in &holes {
            if min[j].val() == max[j].val() {
                if live_difference(min[j], max[j]) {
                    return Err(E::Input(TrancheError::UndefinedRisk));
                }
                levels[j] = Some(min[j]);
            }
        }
        if levels.iter().filter(|v| v.is_none()).count() > 1 {
            return Err(E::Unidentified {
                pillar: h,
                layer: holes[0],
            });
        }
    }
    if let Some(j) = levels.iter().position(|v| v.is_none()) {
        // Subtract the high and low parts separately for a small residual layer.
        let (mut sum, mut err) = (T::zero(), T::zero());
        for &v in levels.iter().flatten() {
            let t = sum + v;
            err += if sum.val() >= v.val() {
                (sum - t) + v
            } else {
                (v - t) + sum
            };
            sum = t;
        }
        let w = ks[j + 1] - ks[j];
        levels[j] = Some(bounded(
            (mean - sum) - err,
            prev[j],
            T::from_f64(w),
            mean.val().max(w),
            h,
            j,
        )?);
    }
    Ok(levels.into_iter().map(Option::unwrap).collect())
}

impl<T: Real> DatedTrancheMarket<T> {
    /// Invert fresh (not seasoned) deals with fixed adjacent strikes. Support,
    /// index loss and the last quote are redundant: fit the independent cash
    /// equations, then check *all* original deals against the one final law.
    /// Risk differentiates the cash equations *along admissible perturbations*,
    /// not an independent bump through binding shape constraints. The senior
    /// upfront is a consistency check: its residual tangent exposes departures
    /// from the redundant equation, not an additional surface risk factor.
    /// A narrow senior residual may be refined in value alone if its sum with
    /// the other layers still rounds to the very same index loss.
    /// If one earlier cash equation is constant, the senior quote replaces
    /// that equation and the index fixes the missing layer instead.
    pub fn calibrate<D: YieldTermStructure<T> + ?Sized>(
        &self,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        grid: TrancheGrid<'_>,
        settings: TrancheCalibrationSettings,
    ) -> Result<TrancheMarketFit<T>, TrancheMarketError> {
        TapeScope::rollback_on_err(|| {
            use TrancheMarketError as E;
            if !settings.upfront_tolerance.is_finite()
                || settings.upfront_tolerance < 0.
                || !(self.max_loss > 0. && self.max_loss <= 1.)
            {
                return Err(E::Input(TrancheError::Domain));
            }
            if !dates.valid(self.reference_date, discount.reference_date()) {
                return Err(E::Input(TrancheError::Date));
            }
            let first = self.pillars.first().ok_or(E::Input(TrancheError::Shape))?;
            let n = first.tranches.len();
            if n == 0 || self.pillars.iter().any(|p| p.tranches.len() != n) {
                return Err(E::Input(TrancheError::Shape));
            }
            let strikes: Vec<_> = std::iter::once(0.)
                .chain(first.tranches.iter().map(|t| t.terms().detachment.val()))
                .collect();
            if strikes[n] != self.max_loss {
                return Err(E::Input(TrancheError::Shape));
            }
            for (h, p) in self.pillars.iter().enumerate() {
                for (j, t) in p.tranches.iter().enumerate() {
                    let x = t.terms();
                    if x.attachment.val() != strikes[j]
                        || x.detachment.val() != strikes[j + 1]
                        || x.attachment.has_nonzero_derivative_lanes()
                        || x.detachment.has_nonzero_derivative_lanes()
                        || x.protection_start < self.reference_date
                        || x.protection_end != p.date
                        || t.periods()[0].accrual_start < self.reference_date
                        || t.periods().last().unwrap().accrual_end != p.date
                        || !dates.entitled(x.upfront_date)
                    {
                        return Err(E::InvalidQuote {
                            pillar: h,
                            layer: j,
                        });
                    }
                }
            }
            let anchors = self
                .pillars
                .iter()
                .map(|p| EtlPillar {
                    date: p.date,
                    index_loss: p.index_loss,
                    detachments: vec![],
                    base_losses: vec![],
                })
                .collect();
            let clock = DatedEtlSurface::new(
                self.reference_date,
                self.max_loss,
                anchors,
                &self.index_clock,
            )
            .map_err(E::Input)?;
            let history =
                TrancheHistory::new(self.reference_date, T::one(), vec![]).map_err(E::Input)?;
            let mut trade_prices = 0;
            let mut fair = |h: usize, j: usize, law: &dyn TrancheLossLaw<T>| {
                if trade_prices == settings.max_trade_prices {
                    return Err(E::Budget);
                }
                trade_prices += 1;
                self.pillars[h].tranches[j]
                    .price(&history, law, discount, discount_clock, dates, grid)
                    .map_err(|source| E::Trade {
                        pillar: h,
                        layer: j,
                        source,
                    })?
                    .fair_upfront_fraction
                    .ok_or(E::InvalidQuote {
                        pillar: h,
                        layer: j,
                    })
            };

            let mut fitted: Vec<Vec<T>> = Vec::with_capacity(self.pillars.len());
            let mut redundant = Vec::with_capacity(self.pillars.len());
            let mut previous_mean = T::zero();
            for (h, p) in self.pillars.iter().enumerate() {
                let flat = previous_mean.val() == p.index_loss.val();
                if flat && live_difference(p.index_loss, previous_mean) {
                    return Err(E::Input(TrancheError::UndefinedRisk));
                }
                let full = p.index_loss.val() == self.max_loss;
                if full && p.index_loss.has_nonzero_derivative_lanes() {
                    return Err(E::Input(TrancheError::UndefinedRisk));
                }
                let prior = fitted.last().cloned().unwrap_or_else(|| vec![T::zero(); n]);
                let mut levels = Vec::with_capacity(n);
                let mut missing = false;
                for (j, t) in p.tranches.iter().enumerate() {
                    let (a, d) = (strikes[j], strikes[j + 1]);
                    let low = prior[j];
                    let high = T::from_f64(d - a);
                    levels.push(if full {
                        Some(high)
                    } else if flat || low.val() == high.val() {
                        Some(low)
                    } else if j + 1 == n && !missing {
                        None
                    } else {
                        let trial = |current| LayerTrial {
                            clock: &clock,
                            previous: &fitted,
                            current,
                            band: j,
                            strikes: (a, d),
                        };
                        let u0 = fair(h, j, &trial(low))?;
                        let u1 = fair(h, j, &trial(high))?;
                        let target = t.terms().upfront_fraction;
                        if let Some(x) = cash_root(low, high, u0, u1, target) {
                            Some(bounded(x, low, high, high.val(), h, j)?)
                        } else {
                            if (target.val() - u0.val()).abs() > settings.upfront_tolerance {
                                return Err(E::Unattainable {
                                    pillar: h,
                                    layer: j,
                                });
                            }
                            // Pivot to the normally redundant senior equation.
                            missing = true;
                            None
                        }
                    });
                }
                redundant.push(!missing && n > 1 && levels[n - 1].is_none());
                let layers = complete(levels, &prior, &strikes, p.index_loss, h)?;
                fitted.push(layers);
                previous_mean = p.index_loss;
            }
            let (surface, layer_losses, upfront_residuals) = loop {
                let check = TapeScope::rollback_on_err(|| {
                    let surface = clock
                        .clone()
                        .with_layer_losses(&strikes, &fitted)
                        .map_err(E::Surface)?;
                    let mut losses = Vec::with_capacity(fitted.len());
                    let mut residuals = Vec::with_capacity(fitted.len());
                    for (h, p) in self.pillars.iter().enumerate() {
                        let mut row = Vec::with_capacity(n);
                        let mut errors = Vec::with_capacity(n);
                        for (j, t) in p.tranches.iter().enumerate() {
                            let m = t.terms();
                            row.push(
                                surface
                                    .expected_layer_loss(p.date, m.attachment, m.detachment)
                                    .map_err(E::Surface)?,
                            );
                            let error = fair(h, j, &surface)? - m.upfront_fraction;
                            if !error.all_lanes_finite()
                                || error.val().abs() > settings.upfront_tolerance
                            {
                                return Err(E::Repricing {
                                    pillar: h,
                                    layer: j,
                                });
                            }
                            errors.push(error);
                        }
                        losses.push(row);
                        residuals.push(errors);
                    }
                    Ok((surface, losses, residuals))
                });
                let (h, j) = match check {
                    Ok(report) => break report,
                    Err(E::Repricing {
                        pillar: h,
                        layer: j,
                    }) if j + 1 == n && redundant[h] => (h, j),
                    Err(e) => return Err(e),
                };
                // The senior equation cannot supply risk. Try one detached
                // refinement per pillar, then rebuild and reprice every deal.
                redundant[h] = false;
                let failure = E::Repricing {
                    pillar: h,
                    layer: j,
                };
                let p = &self.pillars[h];
                let lo = if h == 0 { 0. } else { fitted[h - 1][j].val() };
                let hi = strikes[j + 1] - strikes[j];
                let x = TapeScope::probe(|| {
                    let mut at = |value| {
                        fair(
                            h,
                            j,
                            &LayerTrial {
                                clock: &clock,
                                previous: &fitted[..h],
                                current: T::from_f64(value),
                                band: j,
                                strikes: (strikes[j], strikes[j + 1]),
                            },
                        )
                        .map(Real::val)
                    };
                    cash_root(
                        lo,
                        hi,
                        at(lo)?,
                        at(hi)?,
                        p.tranches[j].terms().upfront_fraction.val(),
                    )
                    .ok_or(failure.clone())
                })?;
                let sum: Vec<_> = fitted[h][..j]
                    .iter()
                    .map(|v| v.val())
                    .chain([x])
                    .map(|v| (ScaledJetCoeff::from_f64(1.), [v]))
                    .collect();
                if !(lo..=hi).contains(&x) || f64::sum_products(&sum) != p.index_loss.val() {
                    return Err(failure);
                }
                fitted[h][j] = (fitted[h][j] - fitted[h][j].val()) + x;
            };
            Ok(TrancheMarketFit {
                surface,
                layer_losses,
                upfront_residuals,
                trade_prices,
            })
        })
    }
}
