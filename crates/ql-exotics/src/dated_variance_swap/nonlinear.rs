//! Nonlinear claims on the *realized* full-window variance. Continuous CIR
//! quadratic variation, sampled Gaussian squared returns, and sampled stochastic
//! Heston squared returns have distinct laws.
use super::{
    DatedVarianceSwap, DatedVarianceSwapError, Term, VarianceDynamics, VarianceObservations,
    VarianceSwapMarket, Variations, finite, variance_discount_parts, w,
};
use ql_ad::{Real, ScaledJetCoeff as Wide, sum_products};
use ql_instruments::{EquityDiscountCurve, SwapValuationDates};
use ql_models::HestonLogReturnInterval;
use ql_models::variance_window_transform::{CirVarianceWindow, VarianceWindowTransformError};
use ql_time::Date;
mod sampled_heston;
mod transform;
use sampled_heston::{SampledHestonEngine, SampledHestonLaw};
use transform::{FutureLaw, Inversion};

enum NonlinearBackend<T: Real> {
    Laplace(FutureLaw<T>),
    SampledHeston(SampledHestonLaw<T>),
}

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
            max_evaluations: 131_072,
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
    #[error("the supplied dynamics do not specify a supported nonlinear variance law")]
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
        ql_ad::TapeScope::rollback_on_err(|| {
            self.price_nonlinear_inner(asof, dates, discount, market, payoff, options)
        })
    }

    fn price_nonlinear_inner(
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
        // including sampled Heston returns of arbitrary return count.
        if linear && floor.is_none() && cap.is_none() {
            let v = self.price(asof, dates, discount, market)?;
            out.fair_variance = v.fair_variance;
            out.payment_amount = v.payment_amount;
            out.npv = v.npv;
            return Ok(out);
        }
        let (scale, df) = variance_discount_parts(discount, dates.npv_date, self.payment)?;
        let mut unfinished = vec![];
        let Variations { fixed, projected } =
            self.variations_observing(asof, market, w(1.), |u| unfinished.push(u))?;
        let annual = |v: &[Term<T>]| {
            v.iter()
                .map(|(c, f)| (*c * self.annualizer, *f))
                .collect::<Vec<_>>()
        };
        let mut known = fixed.clone();
        let backend = match (&self.observations, market.dynamics) {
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
                NonlinearBackend::Laplace(FutureLaw::Cir(CirVarianceWindow::new(
                    model,
                    state,
                    t(asof),
                    t(asof.max(*start)),
                    t(*end),
                )?))
            }
            (VarianceObservations::Sampled(_), dynamics) => {
                let mut active = Vec::new();
                for u in unfinished {
                    if u.variance.val() == 0. && !u.variance.has_nonzero_derivative_lanes() {
                        super::square(&mut known, u.mean, u.mean_low);
                    } else {
                        active.push(u);
                    }
                }
                if active.is_empty() {
                    NonlinearBackend::Laplace(FutureLaw::Gaussian(vec![]))
                } else if let Some(VarianceDynamics::Heston {
                    model,
                    origin,
                    clock,
                    observed_variance,
                }) = dynamics
                {
                    let a = clock.year_fraction(origin, asof, None, None);
                    let b = clock.year_fraction(origin, active.last().unwrap().to, None, None);
                    let mut v_cur = match observed_variance {
                        Some(v) => v,
                        None => {
                            let mut v = model.v0;
                            let mut pre: Vec<f64> = std::iter::once(0.0)
                                .chain(
                                    model
                                        .time_grid
                                        .iter()
                                        .copied()
                                        .filter(|t| *t > 0.0 && *t < a),
                                )
                                .chain(std::iter::once(a))
                                .collect();
                            pre.dedup();
                            for w_pre in pre.windows(2) {
                                let (t0, t1) = (w_pre[0], w_pre[1]);
                                if t1 > t0 {
                                    let p = model.piece_at(t0);
                                    let x = p.kappa * (t1 - t0);
                                    v = v * (-x).exp() + p.theta * (-(-x).exp_m1());
                                }
                            }
                            v
                        }
                    };
                    let mut knots: Vec<f64> = std::iter::once(a)
                        .chain(model.time_grid.iter().copied().filter(|t| *t > a && *t < b))
                        .chain(std::iter::once(b))
                        .collect();
                    knots.dedup();
                    let mut stochastic_vol = false;
                    for w_knot in knots.windows(2) {
                        let (t0, t1) = (w_knot[0], w_knot[1]);
                        if t1 <= t0 {
                            continue;
                        }
                        let piece = model.piece_at(t0);
                        let kt = piece.kappa * piece.theta;
                        let v_alive = v_cur.val() != 0.
                            || v_cur.has_nonzero_derivative_lanes()
                            || kt.val() != 0.
                            || kt.has_nonzero_derivative_lanes();
                        if v_alive
                            && (piece.sigma_v.val() != 0.
                                || piece.sigma_v.has_nonzero_derivative_lanes())
                        {
                            stochastic_vol = true;
                            break;
                        }
                        let x = piece.kappa * (t1 - t0);
                        v_cur = v_cur * (-x).exp() + piece.theta * (-(-x).exp_m1());
                    }
                    if !stochastic_vol {
                        let slots = active
                            .into_iter()
                            .map(|u| (u.mean + T::from_f64(u.mean_low.to_f64()), u.variance))
                            .collect();
                        NonlinearBackend::Laplace(FutureLaw::Gaussian(slots))
                    } else {
                        // A strike already below booked QV makes this side
                        // linear even when > 2 stochastic returns remain.
                        let earned = annual(&known);
                        let all_below_earned = vol.is_none()
                            && [floor, cap].into_iter().flatten().all(|k| {
                                let mut h = vec![term(k, 1.)];
                                signed(&mut h, &earned, -1.);
                                let h: T = sum_products(&h);
                                h.val() < 0. || (h.val() == 0. && !h.has_nonzero_derivative_lanes())
                            });
                        if all_below_earned {
                            NonlinearBackend::Laplace(FutureLaw::Gaussian(vec![]))
                        } else if active.len() > 2 {
                            return Err(E::UnsupportedDynamics);
                        } else {
                            let v_obs = observed_variance
                                .or_else(|| (origin == asof).then_some(model.v0))
                                .ok_or(DatedVarianceSwapError::MissingMarket)?;
                            let mut intervals = Vec::with_capacity(active.len());
                            let mut raw_ey2 = Vec::with_capacity(active.len());
                            let mut has_zero_slot_variance = false;
                            for u in &active {
                                has_zero_slot_variance |= u.variance.val() == 0.;
                                intervals.push(HestonLogReturnInterval {
                                    start: clock.year_fraction(origin, u.from, None, None),
                                    end: clock.year_fraction(origin, u.to, None, None),
                                    log_shift: u.log_shift,
                                });
                                let mut ey2_terms = vec![(w(1.), [u.variance, T::one()])];
                                super::square(&mut ey2_terms, u.mean, u.mean_low);
                                raw_ey2.push(checked(sum_products(&ey2_terms))?);
                            }
                            let cf = model
                                .prepare_joint_log_returns(a, v_obs, &intervals)
                                .map_err(|_| DatedVarianceSwapError::Terms)?;
                            NonlinearBackend::SampledHeston(SampledHestonLaw {
                                cf,
                                raw_ey2,
                                has_zero_slot_variance,
                            })
                        }
                    }
                } else {
                    let slots = active
                        .into_iter()
                        .map(|u| (u.mean + T::from_f64(u.mean_low.to_f64()), u.variance))
                        .collect();
                    NonlinearBackend::Laplace(FutureLaw::Gaussian(slots))
                }
            }
            _ => NonlinearBackend::Laplace(FutureLaw::Gaussian(vec![])),
        };
        let mut full = annual(&fixed);
        full.extend(annual(&projected));
        let known = annual(&known);
        let mean = checked(sum_products(&full))?;
        out.fair_variance = Some(mean);

        match &backend {
            NonlinearBackend::Laplace(law) => {
                let mut integ = Inversion::new(law, self.annualizer, options)?;
                let (mut cash_terms, mut subtract) = (vec![], false);
                if let Some((strike, n)) = vol {
                    let (baseline, correction) =
                        integ.volatility(mean, checked(sum_products(&known))?)?;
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
            }
            NonlinearBackend::SampledHeston(law) => {
                let known_sum = checked(sum_products(&known))?;
                let g_f64 = self.annualizer.to_f64();
                let r_hint = [floor, cap]
                    .into_iter()
                    .flatten()
                    .map(|k| ((k.val() - known_sum.val()).max(0.0) / g_f64).sqrt())
                    .fold(0.0_f64, f64::max);
                let has_strike_ad = [floor, cap]
                    .into_iter()
                    .flatten()
                    .any(|k| k.has_nonzero_derivative_lanes())
                    || known_sum.has_nonzero_derivative_lanes();
                let mut eng =
                    SampledHestonEngine::new(law, self.annualizer, r_hint, has_strike_ad, options)?;
                if let Some((strike, n)) = vol {
                    let (baseline, correction) = eng.volatility(mean, known_sum)?;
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
                    let mut cash_terms = if linear { full.clone() } else { vec![] };
                    let subtract = linear;
                    let disc_mag = (scale * df.val()).to_f64().abs();
                    let cash_face = self.quote.unit_scale()
                        * if disc_mag.is_finite() && disc_mag > 1.0 {
                            w(disc_mag)
                        } else {
                            w(1.0)
                        };
                    for (lev, is_cap) in [(floor, false), (cap, true)] {
                        let Some(level) = lev else { continue };
                        let mut gaps = full.clone();
                        gaps.push(term(level, -1.));
                        let gap = checked(sum_products(&gaps))?;
                        let mut h = vec![term(level, 1.)];
                        signed(&mut h, &known, -1.);
                        let h = checked(sum_products(&h))?;
                        let option = eng.option_price(is_cap, &gaps, gap, h, cash_face)?;
                        let price = checked(sum_products(&option))?;
                        if is_cap {
                            out.cap_rate = Some(price);
                        } else {
                            out.floor_rate = Some(price);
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
                out.evaluations = eng.used;
            }
        }
        Ok(out)
    }
}
