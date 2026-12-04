//! Nonlinear claims on the *realized* full-window variance. Continuous CIR
//! quadratic variation and sampled Gaussian squared returns have different laws.
use super::{
    DatedVarianceSwap, DatedVarianceSwapError, Term, VarianceDynamics, VarianceObservations,
    VarianceSwapMarket, Variations, finite, variance_discount_parts, w,
};
use ql_ad::{Real, ScaledJetCoeff as Wide, sum_products};
use ql_instruments::{EquityDiscountCurve, SwapValuationDates};
use ql_models::variance_window_transform::{CirVarianceWindow, VarianceWindowTransformError};
use ql_time::Date;
mod transform;
use transform::{FutureLaw, Inversion};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RealizedVariancePayoff<T: Real = f64> {
    /// Positive part of realized variance less an absolute decimal variance.
    Cap {
        level: T,
    },
    Floor {
        level: T,
    },
    /// Receives the floor and pays the cap, with no underlying variance swap.
    NakedCollar {
        floor: T,
        cap: T,
    },
    /// Original variance swap with a lower and/or upper bound on its floating rate.
    CappedFlooredSwap {
        floor: Option<T>,
        cap: Option<T>,
    },
    /// Receives sqrt(realized variance); notional is cash per *decimal* volatility.
    VolatilitySwap {
        strike_vol: T,
        signed_notional_per_decimal_vol: T,
    },
}
#[derive(Clone, Copy, Debug)]
pub struct VarianceTransformOptions {
    /// Adaptive quadrature/series tolerance in decimal payoff-rate units, not lot currency.
    pub absolute_tolerance: f64,
    /// Relative to the local integration/rate scale, not a guarantee of relative wing accuracy.
    pub relative_tolerance: f64,
    /// Maximum total sampled transform frequencies in this valuation.
    pub max_evaluations: usize,
}
impl Default for VarianceTransformOptions {
    fn default() -> Self {
        Self {
            absolute_tolerance: 1e-11,
            relative_tolerance: 1e-10,
            max_evaluations: 8192,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedNonlinearVarianceValue<T> {
    pub fair_variance: Option<T>,
    pub fair_volatility: Option<T>,
    pub cap_rate: Option<T>,
    pub floor_rate: Option<T>,
    pub payment_amount: T,
    pub npv: T,
    pub evaluations: usize,
}
#[derive(Debug, thiserror::Error)]
pub enum NonlinearVarianceError {
    #[error("invalid nonlinear variance payoff or integration controls")]
    Terms,
    #[error("the supplied dynamics do not specify supported independent Gaussian returns")]
    UnsupportedDynamics,
    #[error("requested sensitivities are not smooth or identified at this boundary")]
    BoundaryRisk,
    #[error("variance transform did not achieve a representable price")]
    Numerical,
    #[error("variance transform work limit exhausted")]
    WorkLimit,
    #[error(transparent)]
    Trade(#[from] DatedVarianceSwapError),
    #[error(transparent)]
    Transform(#[from] VarianceWindowTransformError),
}
use NonlinearVarianceError as E;
type Result<T> = std::result::Result<T, E>;
fn term<T: Real>(x: T, k: f64) -> Term<T> {
    (w(k), [x, T::one()])
}
fn signed<T: Real>(out: &mut Vec<Term<T>>, t: &[Term<T>], s: f64) {
    out.extend(t.iter().map(|(a, b)| (*a * s, *b)));
}
fn checked<T: Real>(v: T) -> Result<T> {
    v.all_lanes_finite().then_some(v).ok_or(E::Numerical)
}
impl<T: Real> DatedVarianceSwap<T> {
    /// Conditional expectation of the original owned payment, discounted to the
    /// separate reporting date. Paid claims do not read history or future curves.
    pub fn price_nonlinear(
        &self,
        asof: Date,
        dates: SwapValuationDates,
        discount: &EquityDiscountCurve<T>,
        market: &VarianceSwapMarket<'_, T>,
        payoff: RealizedVariancePayoff<T>,
        options: VarianceTransformOptions,
    ) -> Result<DatedNonlinearVarianceValue<T>> {
        use RealizedVariancePayoff::*;
        let (floor, cap, linear, vol) = match payoff {
            Cap { level } => (None, Some(level), false, None),
            Floor { level } => (Some(level), None, false, None),
            NakedCollar { floor, cap } => (Some(floor), Some(cap), false, None),
            CappedFlooredSwap { floor, cap } => (floor, cap, true, None),
            VolatilitySwap {
                strike_vol,
                signed_notional_per_decimal_vol,
            } => (
                None,
                None,
                false,
                Some((strike_vol, signed_notional_per_decimal_vol)),
            ),
        };
        if !dates.valid(asof, discount.reference_date())
            || !options.absolute_tolerance.is_finite()
            || options.absolute_tolerance < 0.
            || !options.relative_tolerance.is_finite()
            || options.relative_tolerance < 0.
            || options.absolute_tolerance + options.relative_tolerance == 0.
            || [floor, cap, vol.map(|x| x.0)]
                .into_iter()
                .flatten()
                .any(|x| !x.all_lanes_finite() || x.val() < 0.)
            || floor.zip(cap).is_some_and(|(f, c)| f.val() > c.val())
            || vol.is_some_and(|(_, n)| !n.all_lanes_finite() || n.val() == 0.)
        {
            return Err(E::Terms);
        }
        let mut out = DatedNonlinearVarianceValue {
            fair_variance: None,
            fair_volatility: None,
            cap_rate: None,
            floor_rate: None,
            payment_amount: T::zero(),
            npv: T::zero(),
            evaluations: 0,
        };
        if !dates.entitled(self.payment) {
            return Ok(out);
        }
        // The unbounded linear holding already has an exact first-moment price,
        // including sampled Heston returns, for which an option law is not supplied.
        if linear && floor.is_none() && cap.is_none() {
            let v = self.price(asof, dates, discount, market)?;
            out.fair_variance = v.fair_variance;
            out.payment_amount = v.payment_amount;
            out.npv = v.npv;
            return Ok(out);
        }
        let (scale, df) = variance_discount_parts(discount, dates.npv_date, self.payment)?;
        let mut normals = vec![];
        let Variations { fixed, projected } =
            self.variations_observing(asof, market, w(1.), |mu, low, v| {
                normals.push((mu, low, v))
            })?;
        let mut known = fixed.clone();
        let law = match (&self.observations, market.dynamics) {
            (
                VarianceObservations::Continuous { start, end },
                Some(VarianceDynamics::Heston {
                    model,
                    origin,
                    clock,
                    observed_variance,
                }),
            ) if asof < *end => {
                let t = |d| clock.year_fraction(origin, d, None, None);
                let state = observed_variance
                    .or_else(|| (origin == asof).then_some(model.v0))
                    .ok_or(DatedVarianceSwapError::MissingMarket)?;
                FutureLaw::Cir(CirVarianceWindow::new(
                    model,
                    state,
                    t(asof),
                    t(asof.max(*start)),
                    t(*end),
                )?)
            }
            (VarianceObservations::Sampled(obs), dynamics) => {
                if let Some(VarianceDynamics::Heston {
                    model,
                    origin,
                    clock,
                    ..
                }) = dynamics
                    && obs[obs.len() - 1] > asof
                {
                    let a = clock.year_fraction(origin, asof, None, None);
                    let b = clock.year_fraction(origin, obs[obs.len() - 1], None, None);
                    // A stochastic state *before* the first remaining return also mixes its variance.
                    if std::iter::once(a)
                        .chain(model.time_grid.iter().copied().filter(|t| *t > a && *t < b))
                        .map(|t| model.piece_at(t).sigma_v)
                        .any(|s| s.val() != 0. || s.has_nonzero_derivative_lanes())
                    {
                        // A strike already below booked QV makes this side
                        // linear even when the remaining distribution is not known.
                        let earned = fixed
                            .iter()
                            .map(|(k, f)| (*k * self.annualizer, *f))
                            .collect::<Vec<_>>();
                        if vol.is_some()
                            || [floor, cap].into_iter().flatten().any(|k| {
                                let mut h = vec![term(k, 1.)];
                                signed(&mut h, &earned, -1.);
                                let h: T = sum_products(&h);
                                h.val() > 0. || (h.val() == 0. && h.has_nonzero_derivative_lanes())
                            })
                        {
                            return Err(E::UnsupportedDynamics);
                        }
                        normals.clear();
                    }
                }
                let mut slots = vec![];
                for (m, low, v) in normals {
                    if v.val() == 0. && !v.has_nonzero_derivative_lanes() {
                        super::square(&mut known, m, low)
                    } else {
                        slots.push((m + T::from_f64(low.to_f64()), v))
                    }
                }
                FutureLaw::Gaussian(slots)
            }
            _ => FutureLaw::Gaussian(vec![]),
        };
        let annual = |v: &[Term<T>]| {
            v.iter()
                .map(|(c, f)| (*c * self.annualizer, *f))
                .collect::<Vec<_>>()
        };
        let mut full = annual(&fixed);
        full.extend(annual(&projected));
        let known = annual(&known);
        let mean = checked(sum_products(&full))?;
        out.fair_variance = Some(mean);
        let mut integ = Inversion::new(&law, self.annualizer, options)?;
        let (mut cash_terms, mut subtract) = (vec![], false);
        if let Some((strike, n)) = vol {
            let (baseline, correction) = integ.volatility(mean, checked(sum_products(&known))?)?;
            // Retain the low part of sqrt(E[R]) when its displayed value
            // rounds to the booked strike. Its monetary residual need not vanish.
            let low = if baseline.val() > 0. {
                let norm = w(1.).scale_exp2(-w(mean.val()).exp2);
                let mut v = full
                    .iter()
                    .map(|(c, [x, y])| (*c * norm, [x.val(), y.val()]))
                    .collect::<Vec<_>>();
                v.push((-norm, [baseline.val(), baseline.val()]));
                w(sum_products(&v)) / norm / w(baseline.val()) * 0.5
            } else {
                Wide::ZERO
            };
            let fv = [
                (w(1.), [baseline]),
                (w(1.), [correction]),
                (low, [T::one()]),
            ];
            out.fair_volatility = Some(checked(sum_products(&fv))?);
            let amount = |k: Wide, d: T| {
                finite(sum_products(&[
                    (k, [n, baseline, d]),
                    (k, [n, correction, d]),
                    (k * low, [n, T::one(), d]),
                    (-k, [n, strike, d]),
                ]))
            };
            out.payment_amount = amount(w(1.), T::one())?;
            out.npv = amount(scale, df)?;
        } else {
            if linear {
                cash_terms = full.clone();
                subtract = true
            }
            for (lev, is_cap) in [(floor, false), (cap, true)] {
                let Some(level) = lev else { continue };
                let mut gaps = full.clone();
                gaps.push(term(level, -1.));
                let gap = checked(sum_products(&gaps))?;
                let mut h = vec![term(level, 1.)];
                signed(&mut h, &known, -1.);
                let h = checked(sum_products(&h))?;
                let (k, tv) = integ.time_value(gap, h)?;
                let mut option = vec![(k, [tv, T::one()])];
                if (is_cap && gap.val() >= 0.) || (!is_cap && gap.val() < 0.) {
                    signed(&mut option, &gaps, if is_cap { 1. } else { -1. })
                }
                let price = checked(sum_products(&option))?;
                if is_cap {
                    out.cap_rate = Some(price)
                } else {
                    out.floor_rate = Some(price)
                }
                signed(
                    &mut cash_terms,
                    &option,
                    if is_cap && (linear || floor.is_some()) {
                        -1.
                    } else {
                        1.
                    },
                );
            }
            out.payment_amount =
                self.quote
                    .payoff_amount(&cash_terms, w(1.), T::one(), subtract)?;
            out.npv = self.quote.payoff_amount(&cash_terms, scale, df, subtract)?;
        }
        out.evaluations = integ.used;
        Ok(out)
    }
}
