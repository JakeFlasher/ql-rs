//! Nonlinear claims on the *realized* full-window variance. Continuous CIR
//! quadratic variation, sampled Gaussian squared returns, and sampled stochastic
//! Heston squared returns have distinct laws.
use super::{
    DatedVarianceSwap, DatedVarianceSwapError, Term, VarianceDynamics, VarianceObservations,
    VarianceSwapMarket, Variations, finite, variance_discount_parts, w,
};
use ql_ad::{Real, ScaledJetCoeff as Wide, sum_products};
use ql_instruments::{EquityDiscountCurve, SwapValuationDates};
use ql_math::quadrature::gauss_legendre;
use ql_models::variance_window_transform::{CirVarianceWindow, VarianceWindowTransformError};
use ql_models::{
    Complex, HestonLogReturnInterval, PiecewiseTimeDependentHestonModel, PtdHestonPiece,
};
use ql_time::{Date, DayCounter};
use std::f64::consts::PI;
mod sampled_heston;
mod transform;
use sampled_heston::{SampledHestonEngine, SampledHestonLaw};
use transform::{FutureLaw, Inversion};

/// Configuration for the CTMC sampled-Heston quadratic-variation MGF engine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CtmcSampledHestonConfig {
    /// Number of non-uniform Lamperti variance states `G >= 12`.
    pub grid_states: usize,
    /// Abate--Whitt Bromwich contour damping `a = A / 2` (default `10.0`).
    pub euler_damping_a: f64,
    /// Truncation order before Euler binomial averaging (default `16`).
    pub euler_order: usize,
    /// Binomial Euler averaging width (default `14`).
    pub euler_terms: usize,
}

impl Default for CtmcSampledHestonConfig {
    fn default() -> Self {
        Self {
            grid_states: 28,
            euler_damping_a: 9.5,
            euler_order: 12,
            euler_terms: 11,
        }
    }
}

enum NonlinearBackend<T: Real> {
    Laplace(FutureLaw<T>),
    SampledHeston(SampledHestonLaw<T>),
    CtmcSampledHeston(Box<CtmcSampledHestonLaw<T>>),
    CtmcMarkedTape(Box<CtmcMarkedTapePlan<T>>),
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
            self.price_nonlinear_inner(asof, dates, discount, market, payoff, options, None)
        })
    }

    /// Evaluates a sampled Heston nonlinear variance or volatility swap explicitly via
    /// the arbitrary-`M` conservative CTMC quadratic-variation MGF engine (supporting any
    /// unfinished return count `M >= 1`, including `M = 2` for cross-validation against
    /// the 2-step exact Fourier engine).
    #[allow(clippy::too_many_arguments)]
    pub fn price_nonlinear_ctmc(
        &self,
        asof: Date,
        dates: SwapValuationDates,
        discount: &EquityDiscountCurve<T>,
        market: &VarianceSwapMarket<'_, T>,
        payoff: RealizedVariancePayoff<T>,
        options: VarianceTransformOptions,
        ctmc_config: CtmcSampledHestonConfig,
    ) -> Result<DatedNonlinearVarianceValue<T>> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if ctmc_config.grid_states < 12
                || !ctmc_config.euler_damping_a.is_finite()
                || !(2.0..=20.0).contains(&ctmc_config.euler_damping_a)
                || ctmc_config.euler_order == 0
                || ctmc_config.euler_terms == 0
            {
                return Err(E::Terms);
            }
            self.price_nonlinear_inner(
                asof,
                dates,
                discount,
                market,
                payoff,
                options,
                Some(ctmc_config),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn price_nonlinear_inner(
        &self,
        asof: Date,
        dates: SwapValuationDates,
        discount: &EquityDiscountCurve<T>,
        market: &VarianceSwapMarket<'_, T>,
        payoff: RealizedVariancePayoff<T>,
        options: VarianceTransformOptions,
        force_ctmc: Option<CtmcSampledHestonConfig>,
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
                        } else if active.len() > 2 || force_ctmc.is_some() {
                            let v_obs = observed_variance
                                .or_else(|| (origin == asof).then_some(model.v0))
                                .ok_or(DatedVarianceSwapError::MissingMarket)?;
                            let cfg = force_ctmc.unwrap_or_default();
                            let intervals: Vec<(Date, Date, T)> =
                                active.iter().map(|u| (u.from, u.to, u.log_shift)).collect();
                            let use_marked = is_first_order_tape_var(model, v_obs, &intervals)
                                || floor.is_some_and(|x| x.shares_recorded_node(&x))
                                || cap.is_some_and(|x| x.shares_recorded_node(&x))
                                || fixed.iter().chain(&projected).any(|(_, [a, b])| {
                                    a.shares_recorded_node(a) || b.shares_recorded_node(b)
                                });
                            if use_marked
                                && ql_ad::TapeScope::try_with_active(|_| true).unwrap_or(false)
                            {
                                NonlinearBackend::CtmcMarkedTape(Box::new(CtmcMarkedTapePlan {
                                    time_grid: model.time_grid.clone(),
                                    pieces: model.pieces.clone(),
                                    origin,
                                    clock: clock.clone(),
                                    asof_t: a,
                                    v_obs,
                                    intervals,
                                    cfg,
                                }))
                            } else {
                                let law = CtmcSampledHestonLaw::build_from_intervals(
                                    model, origin, clock, a, v_obs, &intervals, cfg,
                                )?;
                                NonlinearBackend::CtmcSampledHeston(Box::new(law))
                            }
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
            NonlinearBackend::CtmcSampledHeston(law) => {
                let known_sum = checked(sum_products(&known))?;
                let exact_future_var = checked(mean - known_sum)?;
                let mut eng =
                    CtmcSampledHestonEngine::new(law, self.annualizer, exact_future_var, options)?;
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
                    for (lev, is_cap) in [(floor, false), (cap, true)] {
                        let Some(level) = lev else { continue };
                        let mut gaps = full.clone();
                        gaps.push(term(level, -1.));
                        let gap = checked(sum_products(&gaps))?;
                        let mut h = vec![term(level, 1.)];
                        signed(&mut h, &known, -1.);
                        let h = checked(sum_products(&h))?;
                        let price = eng.option_rate(is_cap, gap, h)?;
                        if is_cap {
                            out.cap_rate = Some(price);
                        } else {
                            out.floor_rate = Some(price);
                        }
                        let option = vec![(w(1.), [price, T::one()])];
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
            NonlinearBackend::CtmcMarkedTape(plan) => {
                let known_sum = checked(sum_products(&known))?;
                let exact_future_var = checked(mean - known_sum)?;
                if let Some((strike, n)) = vol {
                    let (baseline, correction, used) = plan.eval_volatility(
                        self.annualizer,
                        exact_future_var,
                        mean,
                        known_sum,
                        options,
                    )?;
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
                    out.evaluations = used;
                } else {
                    let mut cash_terms = if linear { full.clone() } else { vec![] };
                    let subtract = linear;
                    let mut total_used = 0usize;
                    for (lev, is_cap) in [(floor, false), (cap, true)] {
                        let Some(level) = lev else { continue };
                        let mut gaps = full.clone();
                        gaps.push(term(level, -1.));
                        let gap = checked(sum_products(&gaps))?;
                        let mut h = vec![term(level, 1.)];
                        signed(&mut h, &known, -1.);
                        let h = checked(sum_products(&h))?;
                        let mut opt_rem = options;
                        opt_rem.max_evaluations =
                            options.max_evaluations.saturating_sub(total_used);
                        let (price, used) = plan.eval_option_rate(
                            self.annualizer,
                            exact_future_var,
                            is_cap,
                            gap,
                            h,
                            opt_rem,
                        )?;
                        total_used += used;
                        if is_cap {
                            out.cap_rate = Some(price);
                        } else {
                            out.floor_rate = Some(price);
                        }
                        let option = vec![(w(1.), [price, T::one()])];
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
                    out.evaluations = total_used;
                }
            }
        }
        Ok(out)
    }
}

// ============================================================================
// Arbitrary-M Sampled Heston CTMC Quadratic-Variation MGF Engine
// ============================================================================

#[inline]
fn real_asinh<T: Real>(x: T) -> T {
    if x.val() >= 0.0 {
        (x + (x * x + 1.0).sqrt()).ln()
    } else {
        let nx = -x;
        -(nx + (nx * nx + 1.0).sqrt()).ln()
    }
}

#[inline]
fn real_sinh<T: Real>(x: T) -> T {
    (x.exp() - (-x).exp()) * 0.5
}

struct TridiagQ<T: Real> {
    l: Vec<T>,
    d: Vec<T>,
    u: Vec<T>,
}

/// Precomputed per-entry Broadie--Kaya conditional Gamma--Laguerre moments for one interval.
#[derive(Clone, Copy)]
struct BkEntry<T: Real> {
    p: T,
    w1: T,
    i1: T,
    w2: T,
    i2: T,
    m1_base: T,
    m2_base: T,
    omr2: T,
    has_second: bool,
}

struct CtmcStepProto<T: Real> {
    /// Flattened `G x G` Broadie--Kaya conditional quadrature entries (with `log_shift = 0`).
    entries: Vec<BkEntry<T>>,
}

struct CtmcStepRun<T: Real> {
    proto_idx: usize,
    log_shift: T,
    count: usize,
}

struct CtmcSampledHestonLaw<T: Real> {
    g_states: usize,
    cfg: CtmcSampledHestonConfig,
    /// Optional untitled pre-window Markov transition matrix (for forward-starting swaps).
    pre_window: Option<Vec<T>>,
    /// Unique dynamics prototypes (one per unique `(dt, piece_subsegments)`).
    protos: Vec<CtmcStepProto<T>>,
    /// Run-length encoded monitoring intervals in chronological order.
    runs: Vec<CtmcStepRun<T>>,
    /// Non-negative 2-point convex linear initial weights `(index_start, [w0, w1])` at `v_obs`.
    init_idx: usize,
    init_weights: [T; 2],
}

fn build_conservative_cir_q<T: Real>(grid: &[T], piece: &PtdHestonPiece<T>) -> TridiagQ<T> {
    let g = grid.len();
    let (mut l, mut d, mut u) = (vec![T::zero(); g], vec![T::zero(); g], vec![T::zero(); g]);
    let kt = (piece.kappa * piece.theta).max_val(T::zero());
    u[0] = kt / (grid[1] - grid[0]);
    d[0] = -u[0];
    let sig2 = piece.sigma_v * piece.sigma_v;
    for i in 1..(g - 1) {
        let hm = grid[i] - grid[i - 1];
        let hp = grid[i + 1] - grid[i];
        let mu = piece.kappa * (piece.theta - grid[i]);
        let a = sig2 * grid[i];
        if a.val() >= (hp * mu).val() && a.val() >= -(hm * mu).val() {
            let hsum = hm + hp;
            l[i] = (a - hp * mu) / (hm * hsum);
            u[i] = (a + hm * mu) / (hp * hsum);
        } else if mu.val() >= 0.0 {
            u[i] = mu / hp;
        } else {
            l[i] = -mu / hm;
        }
        d[i] = -(l[i] + u[i]);
    }
    let mu_last = piece.kappa * (piece.theta - grid[g - 1]);
    l[g - 1] = (-mu_last).max_val(T::zero()) / (grid[g - 1] - grid[g - 2]);
    d[g - 1] = -l[g - 1];
    TridiagQ { l, d, u }
}

fn matmul_real<T: Real>(a: &[T], b: &[T], g: usize) -> Vec<T> {
    let mut out = vec![T::zero(); g * g];
    for i in 0..g {
        let row_a = &a[i * g..(i + 1) * g];
        let row_o = &mut out[i * g..(i + 1) * g];
        for (k, &aik) in row_a.iter().enumerate() {
            if aik.val() == 0.0 && !aik.has_nonzero_derivative_lanes() {
                continue;
            }
            let row_b = &b[k * g..(k + 1) * g];
            for j in 0..g {
                row_o[j] += aik * row_b[j];
            }
        }
    }
    out
}

fn matmul_complex<T: Real>(a: &[Complex<T>], b: &[Complex<T>], g: usize) -> Vec<Complex<T>> {
    let mut out = vec![Complex::zero(); g * g];
    for i in 0..g {
        let row_a = &a[i * g..(i + 1) * g];
        let row_o = &mut out[i * g..(i + 1) * g];
        for (k, &aik) in row_a.iter().enumerate() {
            if aik.re.val() == 0.0
                && aik.im.val() == 0.0
                && !aik.re.has_nonzero_derivative_lanes()
                && !aik.im.has_nonzero_derivative_lanes()
            {
                continue;
            }
            let row_b = &b[k * g..(k + 1) * g];
            for j in 0..g {
                row_o[j] = row_o[j] + aik * row_b[j];
            }
        }
    }
    out
}

fn q_mul_dense<T: Real>(q: &TridiagQ<T>, a: &[T], g: usize) -> Vec<T> {
    let mut out = vec![T::zero(); g * g];
    for i in 0..g {
        let (li, di, ui) = (q.l[i], q.d[i], q.u[i]);
        let dst = &mut out[i * g..(i + 1) * g];
        let row = &a[i * g..(i + 1) * g];
        for j in 0..g {
            let mut v = di * row[j];
            if i > 0 {
                v += li * a[(i - 1) * g + j];
            }
            if i + 1 < g {
                v += ui * a[(i + 1) * g + j];
            }
            dst[j] = v;
        }
    }
    out
}

/// Computes `(P0, P1, H2)` for a single constant-piece segment of duration `dt`, where:
/// `P0 = exp(dt Q)`, `P1 = E[I * 1_{V_dt} | V_0]`, `H2 = 0.5 * E[I^2 * 1_{V_dt} | V_0]`.
fn compute_segment_moments<T: Real>(
    q: &TridiagQ<T>,
    grid: &[T],
    dt: f64,
    need_iv_moments: bool,
) -> (Vec<T>, Vec<T>, Vec<T>) {
    let g = grid.len();
    let norm_q = (0..g)
        .map(|i| q.l[i].val().abs() + q.d[i].val().abs() + q.u[i].val().abs())
        .fold(0.0_f64, f64::max)
        * dt;
    let mut squarings = 0u32;
    while norm_q / ((1u64 << squarings) as f64) > 0.25 && squarings < 20 {
        squarings += 1;
    }
    let h = dt / ((1u64 << squarings) as f64);

    let mut p0 = vec![T::zero(); g * g];
    for i in 0..g {
        p0[i * g + i] = T::one();
    }
    let mut p1 = vec![T::zero(); g * g];
    let mut h2 = vec![T::zero(); g * g];
    let mut t0 = p0.clone();
    let mut t1 = vec![T::zero(); g * g];
    let mut t2 = vec![T::zero(); g * g];

    for k in 1..=12 {
        let c = h / (k as f64);
        let qt0 = q_mul_dense(q, &t0, g);
        let nt0: Vec<T> = qt0.iter().map(|&v| v * c).collect();
        if need_iv_moments {
            let qt1 = q_mul_dense(q, &t1, g);
            let qt2 = q_mul_dense(q, &t2, g);
            let mut nt1 = vec![T::zero(); g * g];
            let mut nt2 = vec![T::zero(); g * g];
            for (i, &vi) in grid.iter().enumerate() {
                for j in 0..g {
                    let idx = i * g + j;
                    nt1[idx] = (qt1[idx] + vi * t0[idx]) * c;
                    nt2[idx] = (qt2[idx] + vi * t1[idx]) * c;
                }
            }
            for idx in 0..(g * g) {
                p1[idx] += nt1[idx];
                h2[idx] += nt2[idx];
            }
            t1 = nt1;
            t2 = nt2;
        }
        for idx in 0..(g * g) {
            p0[idx] += nt0[idx];
        }
        t0 = nt0;
    }

    for _ in 0..squarings {
        let np0 = matmul_real(&p0, &p0, g);
        if need_iv_moments {
            let a01 = matmul_real(&p0, &p1, g);
            let a10 = matmul_real(&p1, &p0, g);
            let b02 = matmul_real(&p0, &h2, g);
            let b11 = matmul_real(&p1, &p1, g);
            let b20 = matmul_real(&h2, &p0, g);
            for idx in 0..(g * g) {
                p1[idx] = a01[idx] + a10[idx];
                h2[idx] = b02[idx] + b11[idx] + b20[idx];
            }
        }
        p0 = np0;
    }
    (p0, p1, h2)
}

/// Composes two consecutive 3-block moment operators `(P0, P1, H2)` across a piece knot.
fn compose_moments<T: Real>(
    lhs: &(Vec<T>, Vec<T>, Vec<T>),
    rhs: &(Vec<T>, Vec<T>, Vec<T>),
    g: usize,
) -> (Vec<T>, Vec<T>, Vec<T>) {
    let p0 = matmul_real(&lhs.0, &rhs.0, g);
    let a01 = matmul_real(&lhs.0, &rhs.1, g);
    let a10 = matmul_real(&lhs.1, &rhs.0, g);
    let b02 = matmul_real(&lhs.0, &rhs.2, g);
    let b11 = matmul_real(&lhs.1, &rhs.1, g);
    let b20 = matmul_real(&lhs.2, &rhs.0, g);
    let mut p1 = vec![T::zero(); g * g];
    let mut h2 = vec![T::zero(); g * g];
    for idx in 0..(g * g) {
        p1[idx] = a01[idx] + a10[idx];
        h2[idx] = b02[idx] + b11[idx] + b20[idx];
    }
    (p0, p1, h2)
}

fn collect_subsegments<T: Real>(
    model: &PiecewiseTimeDependentHestonModel<T>,
    t0: f64,
    t1: f64,
) -> Vec<(f64, usize)> {
    let mut knots = vec![t0];
    for &kt in &model.time_grid {
        if kt > t0 + 1e-14 && kt < t1 - 1e-14 {
            knots.push(kt);
        }
    }
    knots.push(t1);
    let n_pieces = model.pieces.len();
    let mut segs = Vec::with_capacity(knots.len() - 1);
    for w_k in knots.windows(2) {
        let dt = w_k[1] - w_k[0];
        if dt <= 1e-15 {
            continue;
        }
        let mid = 0.5 * (w_k[0] + w_k[1]);
        let idx = if mid <= model.time_grid[0] {
            0
        } else {
            model.time_grid[..n_pieces]
                .partition_point(|&knot| knot <= mid)
                .saturating_sub(1)
                .min(n_pieces - 1)
        };
        segs.push((dt, idx));
    }
    segs
}

impl<T: Real> CtmcSampledHestonLaw<T> {
    fn build_from_intervals(
        model: &PiecewiseTimeDependentHestonModel<T>,
        origin: Date,
        clock: &DayCounter,
        asof_t: f64,
        v_obs: T,
        intervals: &[(Date, Date, T)],
        cfg: CtmcSampledHestonConfig,
    ) -> Result<Self> {
        if intervals.is_empty() || !v_obs.all_lanes_finite() || v_obs.val() < 0.0 {
            return Err(E::Terms);
        }
        let t_first = clock.year_fraction(origin, intervals[0].0, None, None);
        let t_last = clock.year_fraction(origin, intervals.last().unwrap().1, None, None);
        if t_last <= asof_t || t_first < asof_t - 1e-14 {
            return Err(E::Terms);
        }

        // Smooth time-weighted scale parameters over [asof_t, t_last] for Lamperti grid.
        let full_segs = collect_subsegments(model, asof_t, t_last);
        let t_tot = (t_last - asof_t).max(1e-6);
        let (mut bar_k, mut bar_th, mut bar_sig2) = (T::zero(), T::zero(), T::zero());
        for &(dt, pidx) in &full_segs {
            let p = &model.pieces[pidx];
            if p.sigma_v.val() == 0.0 && p.sigma_v.has_nonzero_derivative_lanes() {
                return Err(E::BoundaryRisk);
            }
            let wt = dt / t_tot;
            bar_k += p.kappa * wt;
            bar_th += p.theta * wt;
            bar_sig2 += p.sigma_v * p.sigma_v * wt;
        }

        // Smooth scale-free Lamperti sqrt(v) non-uniform sinh grid.
        let g = cfg.grid_states.max(12);
        let v_scale = (v_obs + bar_th) * 0.5 + T::from_f64(1e-16);
        let excursion_scale = bar_sig2 * (-(-bar_k * t_tot).exp_m1()) / (bar_k * 2.0 + 1e-12);
        let stat_var = (bar_sig2 * bar_th) / (bar_k * 2.0 + 0.1)
            + bar_sig2 * (v_obs + bar_th) * t_tot.min(2.5)
            + v_scale * v_scale * 1e-12;
        let v_hi_base = v_obs.max_val(bar_th);
        let v_max = (v_hi_base * 2.5 + stat_var.sqrt() * 8.0)
            .max_val(v_hi_base + excursion_scale * 4.0)
            .max_val(T::from_f64(1e-12));
        let y_max = v_max.sqrt();
        let yc = v_obs
            .max_val(v_scale * 0.25)
            .max_val(T::from_f64(1e-16))
            .sqrt();
        let raw_sd_y = stat_var.sqrt() / (yc * 2.0);
        let (lo_cs, hi_cs) = (y_max * 1e-4, y_max * 0.35);
        let cs_lo = (raw_sd_y * raw_sd_y + lo_cs * lo_cs).sqrt();
        let cs = (cs_lo * hi_cs) / (cs_lo * cs_lo + hi_cs * hi_cs).sqrt();
        let c1 = real_asinh(-yc / cs);
        let c2 = real_asinh((y_max - yc) / cs);
        let mut grid = Vec::with_capacity(g);
        for i in 0..g {
            if i == 0 {
                grid.push(T::zero());
            } else if i + 1 == g {
                grid.push(v_max);
            } else {
                let eta = (i as f64) / ((g - 1) as f64);
                let y = yc + cs * real_sinh(c1 + (c2 - c1) * eta);
                grid.push(y * y);
            }
        }
        if grid.iter().any(|x| !x.all_lanes_finite())
            || grid.windows(2).any(|w_g| w_g[1].val() <= w_g[0].val())
        {
            return Err(E::Numerical);
        }

        // Build conservative tridiagonal generator Q per Heston piece.
        let piece_qs: Vec<TridiagQ<T>> = model
            .pieces
            .iter()
            .map(|p| build_conservative_cir_q(&grid, p))
            .collect();

        // Optional pre-window propagation if forward-starting (`t_first > asof_t`).
        let pre_window = if t_first > asof_t + 1e-14 {
            let pre_segs = collect_subsegments(model, asof_t, t_first);
            let mut p_acc: Option<Vec<T>> = None;
            for &(dt, pidx) in &pre_segs {
                let (p0, _, _) = compute_segment_moments(&piece_qs[pidx], &grid, dt, false);
                p_acc = Some(match p_acc {
                    None => p0,
                    Some(prev) => matmul_real(&prev, &p0, g),
                });
            }
            p_acc
        } else {
            None
        };

        // Group monitoring intervals into unique dynamics prototypes `(subsegments)`.
        let mut proto_keys: Vec<Vec<(f64, usize)>> = Vec::new();
        let mut protos: Vec<CtmcStepProto<T>> = Vec::new();
        let mut runs: Vec<CtmcStepRun<T>> = Vec::new();

        for &(from, to, log_shift) in intervals {
            let ts = clock.year_fraction(origin, from, None, None);
            let te = clock.year_fraction(origin, to, None, None);
            if te <= ts {
                return Err(E::Terms);
            }
            let segs = collect_subsegments(model, ts, te);
            let proto_idx = if let Some(pos) = proto_keys.iter().position(|k| {
                k.len() == segs.len()
                    && k.iter()
                        .zip(&segs)
                        .all(|(&(d1, p1), &(d2, p2))| p1 == p2 && (d1 - d2).abs() <= 1e-13)
            }) {
                pos
            } else {
                let proto = Self::build_proto(&model.pieces, &piece_qs, &grid, &segs)?;
                proto_keys.push(segs);
                protos.push(proto);
                protos.len() - 1
            };

            let same_as_last = runs.last().is_some_and(|last| {
                last.proto_idx == proto_idx
                    && (last.log_shift.val() - log_shift.val()).abs() <= 1e-14
                    && !last.log_shift.has_nonzero_derivative_lanes()
                    && !log_shift.has_nonzero_derivative_lanes()
            });
            if same_as_last {
                runs.last_mut().unwrap().count += 1;
            } else {
                runs.push(CtmcStepRun {
                    proto_idx,
                    log_shift,
                    count: 1,
                });
            }
        }

        // Non-negative 2-point convex linear initial weights on `grid[k0] <= v_obs <= grid[k0 + 1]`.
        let mut k0 = if v_obs.val() >= grid[g - 1].val() {
            g - 2
        } else {
            0
        };
        for i in 0..(g - 1) {
            if grid[i].val() <= v_obs.val() && v_obs.val() <= grid[i + 1].val() {
                k0 = i;
                break;
            }
        }
        let (x0, x1) = (grid[k0], grid[k0 + 1]);
        let w1 = ((v_obs - x0) / (x1 - x0))
            .max_val(T::zero())
            .min_val(T::one());
        let w0 = T::one() - w1;
        checked(w0)?;
        checked(w1)?;

        Ok(Self {
            g_states: g,
            cfg,
            pre_window,
            protos,
            runs,
            init_idx: k0,
            init_weights: [w0, w1],
        })
    }

    fn build_proto(
        pieces: &[PtdHestonPiece<T>],
        piece_qs: &[TridiagQ<T>],
        grid: &[T],
        segs: &[(f64, usize)],
    ) -> Result<CtmcStepProto<T>> {
        let g = grid.len();
        let dt_tot: f64 = segs.iter().map(|&(d, _)| d).sum();
        let mut mom: Option<(Vec<T>, Vec<T>, Vec<T>)> = None;
        let (mut eff_k, mut eff_th, mut eff_sig, mut eff_rho) =
            (T::zero(), T::zero(), T::zero(), T::zero());
        for &(dt, pidx) in segs {
            let sm = compute_segment_moments(&piece_qs[pidx], grid, dt, true);
            mom = Some(match mom {
                None => sm,
                Some(prev) => compose_moments(&prev, &sm, g),
            });
            let wt = dt / dt_tot;
            let pc = &pieces[pidx];
            eff_k += pc.kappa * wt;
            eff_th += pc.theta * wt;
            eff_sig += pc.sigma_v * wt;
            eff_rho += pc.rho * wt;
        }
        let (p0, p1, h2) = mom.ok_or(E::Terms)?;
        let base_omr2 = (T::one() - eff_rho * eff_rho).max_val(T::zero());

        let mut entries = Vec::with_capacity(g * g);
        let mut row_cells: Vec<Option<(T, T, T, T)>> = vec![None; g];
        for i in 0..g {
            let mut i_bar = T::zero();
            let mut i2_bar = T::zero();
            let mut w_mean = T::zero();
            for j in 0..g {
                let idx = i * g + j;
                let p = p0[idx];
                if p.val() <= 1e-18 {
                    row_cells[j] = None;
                    continue;
                }
                let mu = (p1[idx] / p).max_val(T::zero());
                let m2 = (h2[idx] * 2.0) / p;
                let var = (m2 - mu * mu).max_val(T::zero());
                let w_ij = (grid[j] - grid[i]) - eff_k * (eff_th * dt_tot - mu);
                i_bar += p * mu;
                i2_bar += p * m2.max_val(mu * mu);
                w_mean += p * w_ij;
                row_cells[j] = Some((p, mu, var, w_ij));
            }
            let mut v_w = T::zero();
            let mut w4 = T::zero();
            for cell in &row_cells {
                let Some((p, _, var, w_ij)) = *cell else {
                    continue;
                };
                let dw = w_ij - w_mean;
                let dw2 = dw * dw + eff_k * eff_k * var;
                v_w += p * dw2;
                w4 += p * dw2 * dw2;
            }
            let true_vw = eff_sig * eff_sig * i_bar;
            let (c_i, omr2_i) = if i_bar.val() <= 1e-20 || eff_sig.val().abs() <= 1e-15 {
                (T::zero(), T::one())
            } else {
                let eps = true_vw * 0.01 + T::from_f64(1e-30);
                let softplus = |u: T| (u + (u * u + eps * eps).sqrt()) * 0.5;
                let i2_rms = (i2_bar + i_bar * i_bar * 1e-12 + T::from_f64(1e-48)).sqrt();
                let kurt_vw = (w4 / 3.0 + T::from_f64(1e-36)).sqrt() * (i_bar / i2_rms);
                let denom = true_vw + softplus(v_w - true_vw) + softplus(kurt_vw - true_vw * 1.5);
                let c_i = eff_rho * eff_sig * i_bar / denom;
                let omr2_i = (T::one() - c_i * c_i * v_w / i_bar).max_val(base_omr2);
                (c_i, omr2_i)
            };

            for (j, cell) in row_cells.iter().enumerate() {
                let Some((p, mu, var, _)) = *cell else {
                    entries.push(BkEntry {
                        p: T::zero(),
                        w1: T::one(),
                        i1: T::zero(),
                        w2: T::zero(),
                        i2: T::zero(),
                        m1_base: T::zero(),
                        m2_base: T::zero(),
                        omr2: T::one(),
                        has_second: false,
                    });
                    continue;
                };
                let base_jump = (grid[j] - grid[i]) - eff_k * eff_th * dt_tot - w_mean;
                if mu.val() <= 1e-16 || var.val() <= 1e-12 * mu.val() * mu.val() {
                    let m1 = c_i * (base_jump + eff_k * mu) - mu * 0.5;
                    entries.push(BkEntry {
                        p,
                        w1: T::one(),
                        i1: mu,
                        w2: T::zero(),
                        i2: mu,
                        m1_base: m1,
                        m2_base: m1,
                        omr2: omr2_i,
                        has_second: false,
                    });
                } else {
                    let c2 = var / (mu * mu);
                    let c = c2.sqrt();
                    let rt = (c2 + 1.0).sqrt();
                    let xp = c2 + 1.0 + c * rt;
                    let xm = (c2 + 1.0) / xp;
                    let wm = (T::one() + c / rt) * 0.5;
                    let wp = (T::one() - c / rt) * 0.5;
                    let (i1, i2) = (mu * xm, mu * xp);
                    entries.push(BkEntry {
                        p,
                        w1: wm,
                        i1,
                        w2: wp,
                        i2,
                        m1_base: c_i * (base_jump + eff_k * i1) - i1 * 0.5,
                        m2_base: c_i * (base_jump + eff_k * i2) - i2 * 0.5,
                        omr2: omr2_i,
                        has_second: true,
                    });
                }
            }
        }
        Ok(CtmcStepProto { entries })
    }

    /// Evaluates the raw QV MGF `Phi_QV(s) = E[exp(-s * sum R_k^2)]` for real `s >= 0`.
    fn mgf_real(&self, s: T) -> Result<T> {
        let g = self.g_states;
        let mut vec = vec![T::one(); g];
        for run in self.runs.iter().rev() {
            let proto = &self.protos[run.proto_idx];
            let shift = run.log_shift;
            let mut mat = vec![T::zero(); g * g];
            for (dst, e) in mat.iter_mut().zip(&proto.entries) {
                if e.p.val() <= 0.0 {
                    continue;
                }
                let m1 = e.m1_base + shift;
                let d1 = T::one() + s * (e.omr2 * e.i1 * 2.0);
                let psi1 = (-s * m1 * m1 / d1).exp() / d1.sqrt();
                *dst = if e.has_second {
                    let m2 = e.m2_base + shift;
                    let d2 = T::one() + s * (e.omr2 * e.i2 * 2.0);
                    let psi2 = (-s * m2 * m2 / d2).exp() / d2.sqrt();
                    e.p * (e.w1 * psi1 + e.w2 * psi2)
                } else {
                    e.p * psi1
                };
            }
            vec = apply_real_power(&mat, &vec, g, run.count);
        }
        if let Some(pre) = &self.pre_window {
            vec = matvec_real(pre, &vec, g);
        }
        let k = self.init_idx;
        checked(self.init_weights[0] * vec[k] + self.init_weights[1] * vec[k + 1])
    }

    /// Evaluates the raw QV MGF `Phi_QV(s) = E[exp(-s * sum R_k^2)]` for complex `s` (`Re(s) > 0`).
    fn mgf_complex(&self, s: Complex<T>) -> Result<Complex<T>> {
        let g = self.g_states;
        let mut vec = vec![Complex::one(); g];
        for run in self.runs.iter().rev() {
            let proto = &self.protos[run.proto_idx];
            let shift = run.log_shift;
            let mut mat = vec![Complex::zero(); g * g];
            for (dst, e) in mat.iter_mut().zip(&proto.entries) {
                if e.p.val() <= 0.0 {
                    continue;
                }
                let m1 = e.m1_base + shift;
                let d1 = Complex::one() + s * (e.omr2 * e.i1 * 2.0);
                let psi1 = (-(s * (m1 * m1)) / d1).exp() / d1.sqrt();
                *dst = if e.has_second {
                    let m2 = e.m2_base + shift;
                    let d2 = Complex::one() + s * (e.omr2 * e.i2 * 2.0);
                    let psi2 = (-(s * (m2 * m2)) / d2).exp() / d2.sqrt();
                    (psi1 * e.w1 + psi2 * e.w2) * e.p
                } else {
                    psi1 * e.p
                };
            }
            vec = apply_complex_power(&mat, &vec, g, run.count);
        }
        if let Some(pre) = &self.pre_window {
            let mut out = vec![Complex::zero(); g];
            for i in 0..g {
                let mut acc = Complex::zero();
                let row = &pre[i * g..(i + 1) * g];
                for j in 0..g {
                    acc = acc + vec[j] * row[j];
                }
                out[i] = acc;
            }
            vec = out;
        }
        let k = self.init_idx;
        let res = vec[k] * self.init_weights[0] + vec[k + 1] * self.init_weights[1];
        checked(res.re)?;
        checked(res.im)?;
        Ok(res)
    }

    /// Exact first moment `-d/ds Phi_QV(0) = E_CTMC[sum R_k^2]` under the CTMC law.
    fn expected_qv(&self) -> Result<T> {
        let g = self.g_states;
        let mut pi = vec![T::zero(); g];
        pi[self.init_idx] = self.init_weights[0];
        pi[self.init_idx + 1] = self.init_weights[1];
        if let Some(pre) = &self.pre_window {
            pi = vecmat_real(&pi, pre, g);
        }
        let mut total = T::zero();
        for run in &self.runs {
            let proto = &self.protos[run.proto_idx];
            let shift = run.log_shift;
            let mut r_step = vec![T::zero(); g];
            let mut p0 = vec![T::zero(); g * g];
            for (i, r_slot) in r_step.iter_mut().enumerate() {
                let mut acc = T::zero();
                for j in 0..g {
                    let idx = i * g + j;
                    let e = &proto.entries[idx];
                    if e.p.val() <= 0.0 {
                        continue;
                    }
                    p0[idx] = e.p;
                    let m1 = e.m1_base + shift;
                    let e1 = m1 * m1 + e.omr2 * e.i1;
                    let er2 = if e.has_second {
                        let m2 = e.m2_base + shift;
                        let e2 = m2 * m2 + e.omr2 * e.i2;
                        e.w1 * e1 + e.w2 * e2
                    } else {
                        e1
                    };
                    acc += e.p * er2;
                }
                *r_slot = acc;
            }
            let (next_pi, run_sum) = accumulate_step_mean(&pi, &p0, &r_step, g, run.count);
            pi = next_pi;
            total += run_sum;
        }
        checked(total)
    }
}

fn vecmat_real<T: Real>(v: &[T], a: &[T], g: usize) -> Vec<T> {
    let mut out = vec![T::zero(); g];
    for i in 0..g {
        let vi = v[i];
        if vi.val() == 0.0 && !vi.has_nonzero_derivative_lanes() {
            continue;
        }
        let row = &a[i * g..(i + 1) * g];
        for j in 0..g {
            out[j] += vi * row[j];
        }
    }
    out
}

fn accumulate_step_mean<T: Real>(
    pi: &[T],
    p0: &[T],
    r_step: &[T],
    g: usize,
    mut count: usize,
) -> (Vec<T>, T) {
    let bits = (usize::BITS - count.leading_zeros()).saturating_sub(1) as usize;
    if count <= bits.saturating_mul(g).max(4) {
        let mut cur_pi = pi.to_vec();
        let mut total = T::zero();
        for _ in 0..count {
            for i in 0..g {
                total += cur_pi[i] * r_step[i];
            }
            cur_pi = vecmat_real(&cur_pi, p0, g);
        }
        return (cur_pi, total);
    }
    let mut cur_pi = pi.to_vec();
    let mut total = T::zero();
    let mut base_p = p0.to_vec();
    let mut base_r = r_step.to_vec();
    while count > 0 {
        if count & 1 == 1 {
            for i in 0..g {
                total += cur_pi[i] * base_r[i];
            }
            cur_pi = vecmat_real(&cur_pi, &base_p, g);
        }
        count >>= 1;
        if count > 0 {
            let pr = matvec_real(&base_p, &base_r, g);
            for i in 0..g {
                base_r[i] += pr[i];
            }
            base_p = matmul_real(&base_p, &base_p, g);
        }
    }
    (cur_pi, total)
}

fn matvec_real<T: Real>(a: &[T], v: &[T], g: usize) -> Vec<T> {
    let mut out = vec![T::zero(); g];
    for i in 0..g {
        let mut acc = T::zero();
        let row = &a[i * g..(i + 1) * g];
        for j in 0..g {
            let aij = row[j];
            if aij.val() == 0.0 && !aij.has_nonzero_derivative_lanes() {
                continue;
            }
            acc += aij * v[j];
        }
        out[i] = acc;
    }
    out
}

fn matvec_complex<T: Real>(a: &[Complex<T>], v: &[Complex<T>], g: usize) -> Vec<Complex<T>> {
    let mut out = vec![Complex::zero(); g];
    for i in 0..g {
        let mut acc = Complex::zero();
        let row = &a[i * g..(i + 1) * g];
        for j in 0..g {
            let aij = row[j];
            if aij.re.val() == 0.0
                && aij.im.val() == 0.0
                && !aij.re.has_nonzero_derivative_lanes()
                && !aij.im.has_nonzero_derivative_lanes()
            {
                continue;
            }
            acc = acc + aij * v[j];
        }
        out[i] = acc;
    }
    out
}

fn apply_real_power<T: Real>(mat: &[T], vec: &[T], g: usize, mut count: usize) -> Vec<T> {
    let bits = (usize::BITS - count.leading_zeros()).saturating_sub(1) as usize;
    if count <= bits.saturating_mul(g).max(4) {
        let mut cur = vec.to_vec();
        for _ in 0..count {
            cur = matvec_real(mat, &cur, g);
        }
        return cur;
    }
    let mut cur = vec.to_vec();
    let mut base = mat.to_vec();
    while count > 0 {
        if count & 1 == 1 {
            cur = matvec_real(&base, &cur, g);
        }
        count >>= 1;
        if count > 0 {
            base = matmul_real(&base, &base, g);
        }
    }
    cur
}

fn apply_complex_power<T: Real>(
    mat: &[Complex<T>],
    vec: &[Complex<T>],
    g: usize,
    mut count: usize,
) -> Vec<Complex<T>> {
    let bits = (usize::BITS - count.leading_zeros()).saturating_sub(1) as usize;
    if count <= bits.saturating_mul(g).max(4) {
        let mut cur = vec.to_vec();
        for _ in 0..count {
            cur = matvec_complex(mat, &cur, g);
        }
        return cur;
    }
    let mut cur = vec.to_vec();
    let mut base = mat.to_vec();
    while count > 0 {
        if count & 1 == 1 {
            cur = matvec_complex(&base, &cur, g);
        }
        count >>= 1;
        if count > 0 {
            base = matmul_complex(&base, &base, g);
        }
    }
    cur
}

struct CtmcSampledHestonEngine<'a, T: Real> {
    law: &'a CtmcSampledHestonLaw<T>,
    g_scale: T,
    opt: VarianceTransformOptions,
    pub used: usize,
}

impl<'a, T: Real> CtmcSampledHestonEngine<'a, T> {
    fn new(
        law: &'a CtmcSampledHestonLaw<T>,
        g_ann: Wide,
        exact_future_var: T,
        opt: VarianceTransformOptions,
    ) -> Result<Self> {
        let g = g_ann.to_f64();
        if !g.is_finite() || g <= 0.0 {
            return Err(E::Numerical);
        }
        let ctmc_qv = law.expected_qv()?;
        let g_scale = if exact_future_var.val() > 1e-18 && ctmc_qv.val() > 1e-18 {
            let alpha = checked(exact_future_var / (ctmc_qv * g))?;
            if alpha.val() <= 0.0 {
                return Err(E::Numerical);
            }
            checked(alpha * g)?
        } else {
            T::from_f64(g)
        };
        Ok(Self {
            law,
            g_scale,
            opt,
            used: 0,
        })
    }

    fn eval_real(&mut self, s: T) -> Result<T> {
        if self.used >= self.opt.max_evaluations {
            return Err(E::WorkLimit);
        }
        self.used += 1;
        self.law.mgf_real(s)
    }

    fn eval_complex(&mut self, s: Complex<T>) -> Result<Complex<T>> {
        if self.used >= self.opt.max_evaluations {
            return Err(E::WorkLimit);
        }
        self.used += 1;
        self.law.mgf_complex(s)
    }

    /// Schürger / Carr--Lee Laplace integral for `E[sqrt(known + g * QV)]`.
    fn volatility(&mut self, mean: T, known: T) -> Result<(T, T)> {
        if mean.val() < 0.0 {
            return Err(E::Numerical);
        }
        if mean.val() == 0.0 {
            if mean.has_nonzero_derivative_lanes() {
                return Err(E::BoundaryRisk);
            }
            return Ok((T::zero(), T::zero()));
        }
        let root = mean.sqrt();
        let sc = mean.val();
        let rsc_inv_sqrt_pi = sc.sqrt() / PI.sqrt();
        let gl = gauss_legendre(24);
        let mut corr = T::zero();
        for &(a, b) in &[(0.0_f64, 0.5_f64), (0.5_f64, 1.0_f64)] {
            let (mid, half) = (0.5 * (a + b), 0.5 * (b - a));
            for (&xg, &wg) in gl.nodes().iter().zip(gl.weights()) {
                let x = mid + half * xg;
                let y = x / (1.0 - x);
                let q = (y * y) / sc;
                let phi_qv = self.eval_real(self.g_scale * q)?;
                let phi_rv = (-known * q).exp() * phi_qv;
                let diff = (-mean * q).exp() - phi_rv;
                corr += diff * (half * wg * rsc_inv_sqrt_pi / (x * x));
            }
        }
        Ok((root, checked(corr)?))
    }

    /// Abate--Whitt Euler Laplace inversion of `E[(h - g * QV)_+]` with alias removal at `3h`.
    fn invert_floor_euler(&mut self, h: T, a: f64, order: usize, euler_n: usize) -> Result<T> {
        let total = order + euler_n + 1;
        let mut partials = Vec::with_capacity(total);
        let mut sum = T::zero();
        let exp_a = a.exp();
        for k in 0..total {
            let z = Complex::from_f64(a, PI * (k as f64));
            let u = z / (h / self.g_scale);
            let phi = self.eval_complex(u)?;
            let term = (phi * T::from_f64(exp_a) / (z * z)).re;
            let sign_w = if k == 0 {
                0.5
            } else if k % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            sum += term * sign_w;
            partials.push(sum);
        }
        let mut wt = 2.0_f64.powi(-(euler_n as i32));
        let mut av = T::zero();
        for j in 0..=euler_n {
            av += partials[order + j] * wt;
            wt *= ((euler_n - j) as f64) / ((j + 1) as f64);
        }
        checked(av * h)
    }

    fn option_rate(&mut self, is_cap: bool, gap: T, h: T) -> Result<T> {
        if h.val() < 0.0 || (h.val() == 0.0 && !h.has_nonzero_derivative_lanes()) {
            return checked(if is_cap { gap } else { T::zero() });
        }
        if h.val() == 0.0 {
            return Err(E::BoundaryRisk);
        }
        let cfg = self.law.cfg;
        let a = cfg.euler_damping_a;
        let q = (-2.0 * a).exp();
        let raw = self.invert_floor_euler(h, a, cfg.euler_order, cfg.euler_terms)?;
        let img =
            self.invert_floor_euler(h * 3.0, a, cfg.euler_order.min(10), cfg.euler_terms.min(10))?;
        let floor_val = checked(raw - img * q)?;
        let price = if is_cap { floor_val + gap } else { floor_val };
        let tol = (self.opt.absolute_tolerance + self.opt.relative_tolerance * h.val()).max(1e-7);
        if price.val() >= 0.0 {
            checked(price)
        } else if price.val() >= -tol {
            Ok(if price.has_nonzero_derivative_lanes() {
                price - T::from_f64(price.val())
            } else {
                T::zero()
            })
        } else {
            Err(E::Numerical)
        }
    }
}

fn is_first_order_tape_var<T: Real>(
    model: &PiecewiseTimeDependentHestonModel<T>,
    v_obs: T,
    intervals: &[(Date, Date, T)],
) -> bool {
    v_obs.shares_recorded_node(&v_obs)
        || model.pieces.iter().any(|p| {
            p.kappa.shares_recorded_node(&p.kappa)
                || p.theta.shares_recorded_node(&p.theta)
                || p.sigma_v.shares_recorded_node(&p.sigma_v)
                || p.rho.shares_recorded_node(&p.rho)
        })
        || intervals
            .iter()
            .any(|&(_, _, ls)| ls.shares_recorded_node(&ls))
}

fn euler_weights(order: usize, euler_n: usize) -> Vec<f64> {
    let total = order + euler_n + 1;
    let mut binom = vec![0.0_f64; euler_n + 1];
    let mut wt = 2.0_f64.powi(-(euler_n as i32));
    for (j, slot) in binom.iter_mut().enumerate() {
        *slot = wt;
        wt *= ((euler_n - j) as f64) / ((j + 1) as f64);
    }
    let mut suffix = vec![0.0_f64; euler_n + 1];
    let mut acc = 0.0;
    for j in (0..=euler_n).rev() {
        acc += binom[j];
        suffix[j] = acc;
    }
    (0..total)
        .map(|k| {
            let sign = if k == 0 {
                0.5
            } else if k % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            let tail = if k <= order { 1.0 } else { suffix[k - order] };
            sign * tail
        })
        .collect()
}

/// Prefix-marked inner reverse-AAD plan for first-order `TapeVar<f64>` evaluation of
/// the CTMC engine without polluting an outer `WideVal`-tagged tape.
struct CtmcMarkedTapePlan<T: Real> {
    time_grid: Vec<f64>,
    pieces: Vec<PtdHestonPiece<T>>,
    origin: Date,
    clock: DayCounter,
    asof_t: f64,
    v_obs: T,
    intervals: Vec<(Date, Date, T)>,
    cfg: CtmcSampledHestonConfig,
}

struct CtmcInnerPrefix {
    model: PiecewiseTimeDependentHestonModel<ql_ad::TapeVar<f64>>,
    v_obs: ql_ad::TapeVar<f64>,
    intervals: Vec<(Date, Date, ql_ad::TapeVar<f64>)>,
    exact_future_var: ql_ad::TapeVar<f64>,
}

struct CtmcDual2Slots {
    v_obs: Option<usize>,
    pieces: Vec<[Option<usize>; 4]>,
    intervals: Vec<Option<usize>>,
    exact_future_var: Option<usize>,
}

fn register_outer_input<T: Real>(outer_inputs: &mut Vec<T>, x: T) -> Option<usize> {
    if !x.has_nonzero_derivative_lanes() {
        return None;
    }
    if let Some(pos) = outer_inputs
        .iter()
        .position(|existing| existing.shares_recorded_node(&x))
    {
        Some(pos)
    } else {
        let pos = outer_inputs.len();
        outer_inputs.push(x);
        Some(pos)
    }
}

impl<T: Real> CtmcMarkedTapePlan<T> {
    fn register_prefix(
        &self,
        exact_future_var: T,
        outer_inputs: &mut Vec<T>,
        inner_vars: &mut Vec<ql_ad::TapeVar<f64>>,
    ) -> CtmcInnerPrefix {
        use ql_ad::{TapeScope, TapeVar};
        let mut reg = |x: T| -> TapeVar<f64> {
            if x.has_nonzero_derivative_lanes() {
                let v = TapeScope::with_active(|t| t.variable(x.val()));
                outer_inputs.push(x);
                inner_vars.push(v);
                v
            } else {
                TapeVar::from_f64(x.val())
            }
        };
        let v_obs_v = reg(self.v_obs);
        let pieces_v: Vec<PtdHestonPiece<TapeVar<f64>>> = self
            .pieces
            .iter()
            .map(|p| PtdHestonPiece {
                kappa: reg(p.kappa),
                theta: reg(p.theta),
                sigma_v: reg(p.sigma_v),
                rho: reg(p.rho),
            })
            .collect();
        let intervals_v: Vec<(Date, Date, TapeVar<f64>)> = self
            .intervals
            .iter()
            .map(|&(a, b, ls)| (a, b, reg(ls)))
            .collect();
        let efv_v = reg(exact_future_var);
        let model_v =
            PiecewiseTimeDependentHestonModel::new(v_obs_v, self.time_grid.clone(), pieces_v);
        CtmcInnerPrefix {
            model: model_v,
            v_obs: v_obs_v,
            intervals: intervals_v,
            exact_future_var: efv_v,
        }
    }

    fn collect_dual2_prefix_slots(
        &self,
        exact_future_var: T,
        outer_inputs: &mut Vec<T>,
    ) -> CtmcDual2Slots {
        let v_obs = register_outer_input(outer_inputs, self.v_obs);
        let pieces = self
            .pieces
            .iter()
            .map(|p| {
                [
                    register_outer_input(outer_inputs, p.kappa),
                    register_outer_input(outer_inputs, p.theta),
                    register_outer_input(outer_inputs, p.sigma_v),
                    register_outer_input(outer_inputs, p.rho),
                ]
            })
            .collect();
        let intervals = self
            .intervals
            .iter()
            .map(|&(_, _, ls)| register_outer_input(outer_inputs, ls))
            .collect();
        let exact_future_var = register_outer_input(outer_inputs, exact_future_var);
        CtmcDual2Slots {
            v_obs,
            pieces,
            intervals,
            exact_future_var,
        }
    }

    #[allow(clippy::type_complexity)]
    fn build_dual2_prefix<const N: usize>(
        &self,
        exact_future_var: f64,
        slots: &CtmcDual2Slots,
        lane_of: &impl Fn(usize) -> Option<usize>,
    ) -> (
        PiecewiseTimeDependentHestonModel<ql_ad::Dual2<N>>,
        ql_ad::Dual2<N>,
        Vec<(Date, Date, ql_ad::Dual2<N>)>,
        ql_ad::Dual2<N>,
    ) {
        let mk = |val: f64, slot: Option<usize>| match slot.and_then(lane_of) {
            Some(lane) => ql_ad::Dual2::<N>::variable(val, lane),
            None => ql_ad::Dual2::<N>::from_value(val),
        };
        let v_obs = mk(self.v_obs.val(), slots.v_obs);
        let pieces: Vec<PtdHestonPiece<ql_ad::Dual2<N>>> = self
            .pieces
            .iter()
            .zip(&slots.pieces)
            .map(|(p, s)| PtdHestonPiece {
                kappa: mk(p.kappa.val(), s[0]),
                theta: mk(p.theta.val(), s[1]),
                sigma_v: mk(p.sigma_v.val(), s[2]),
                rho: mk(p.rho.val(), s[3]),
            })
            .collect();
        let intervals: Vec<(Date, Date, ql_ad::Dual2<N>)> = self
            .intervals
            .iter()
            .zip(&slots.intervals)
            .map(|(&(a, b, ls), &s)| (a, b, mk(ls.val(), s)))
            .collect();
        let efv = mk(exact_future_var, slots.exact_future_var);
        let model = PiecewiseTimeDependentHestonModel::new(v_obs, self.time_grid.clone(), pieces);
        (model, v_obs, intervals, efv)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_floor_dual2<const N: usize>(
        &self,
        g_ann: Wide,
        exact_future_var: f64,
        h: f64,
        slots: &CtmcDual2Slots,
        h_slot: Option<usize>,
        opt: VarianceTransformOptions,
        lane_of: impl Fn(usize) -> Option<usize>,
    ) -> Result<(ql_ad::Dual2<N>, usize)> {
        let (model_d, v_obs_d, intervals_d, efv_d) =
            self.build_dual2_prefix::<N>(exact_future_var, slots, &lane_of);
        let h_d = match h_slot.and_then(&lane_of) {
            Some(lane) => ql_ad::Dual2::<N>::variable(h, lane),
            None => ql_ad::Dual2::<N>::from_value(h),
        };
        let law = CtmcSampledHestonLaw::build_from_intervals(
            &model_d,
            self.origin,
            &self.clock,
            self.asof_t,
            v_obs_d,
            &intervals_d,
            self.cfg,
        )?;
        let mut eng = CtmcSampledHestonEngine::new(&law, g_ann, efv_d, opt)?;
        let a = self.cfg.euler_damping_a;
        let q = (-2.0 * a).exp();
        let raw = eng.invert_floor_euler(h_d, a, self.cfg.euler_order, self.cfg.euler_terms)?;
        let img = eng.invert_floor_euler(
            h_d * 3.0,
            a,
            self.cfg.euler_order.min(10),
            self.cfg.euler_terms.min(10),
        )?;
        Ok((checked(raw - img * q)?, eng.used))
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_vol_corr_dual2<const N: usize>(
        &self,
        g_ann: Wide,
        exact_future_var: f64,
        mean: f64,
        known: f64,
        slots: &CtmcDual2Slots,
        mean_slot: Option<usize>,
        known_slot: Option<usize>,
        opt: VarianceTransformOptions,
        lane_of: impl Fn(usize) -> Option<usize>,
    ) -> Result<(ql_ad::Dual2<N>, usize)> {
        let (model_d, v_obs_d, intervals_d, efv_d) =
            self.build_dual2_prefix::<N>(exact_future_var, slots, &lane_of);
        let mean_d = match mean_slot.and_then(&lane_of) {
            Some(lane) => ql_ad::Dual2::<N>::variable(mean, lane),
            None => ql_ad::Dual2::<N>::from_value(mean),
        };
        let known_d = match known_slot.and_then(&lane_of) {
            Some(lane) => ql_ad::Dual2::<N>::variable(known, lane),
            None => ql_ad::Dual2::<N>::from_value(known),
        };
        let law = CtmcSampledHestonLaw::build_from_intervals(
            &model_d,
            self.origin,
            &self.clock,
            self.asof_t,
            v_obs_d,
            &intervals_d,
            self.cfg,
        )?;
        let mut eng = CtmcSampledHestonEngine::new(&law, g_ann, efv_d, opt)?;
        let (_, corr) = eng.volatility(mean_d, known_d)?;
        Ok((corr, eng.used))
    }

    fn lift_outer_jet2(val: f64, outer_inputs: &[T], d1: &[f64], d2: &[Vec<f64>]) -> Result<T> {
        if !val.is_finite()
            || d1.iter().any(|g| !g.is_finite())
            || d2.iter().any(|row| row.iter().any(|h| !h.is_finite()))
        {
            return Err(E::Numerical);
        }
        if outer_inputs.is_empty() {
            return Ok(T::from_f64(val));
        }
        checked(T::lift_jet2_fn(
            outer_inputs,
            val,
            |i| w(d1[i]),
            |i, j| w(d2[i][j]),
        ))
    }

    fn extract_dual2<const N: usize>(
        res: ql_ad::Dual2<N>,
        n: usize,
    ) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
        let d1 = (0..n).map(|i| res.d1[i]).collect();
        let d2 = (0..n)
            .map(|i| (0..n).map(|j| res.d2[i][j]).collect())
            .collect();
        (res.val, d1, d2)
    }

    fn eval_option_rate_hessian(
        &self,
        g_ann: Wide,
        exact_future_var: T,
        h: T,
        opt: VarianceTransformOptions,
    ) -> Result<(T, usize)> {
        if self
            .pieces
            .iter()
            .any(|p| p.sigma_v.val() == 0.0 && p.sigma_v.has_nonzero_derivative_lanes())
        {
            return Err(E::BoundaryRisk);
        }
        let mut outer_inputs = Vec::new();
        let slots = self.collect_dual2_prefix_slots(exact_future_var, &mut outer_inputs);
        let h_slot = register_outer_input(&mut outer_inputs, h);
        let n = outer_inputs.len();
        let (efv_f, h_f) = (exact_future_var.val(), h.val());
        let (val, d1, d2, used) = match n {
            0 => {
                let (r, u) =
                    self.eval_floor_dual2::<1>(g_ann, efv_f, h_f, &slots, h_slot, opt, |_| None)?;
                (r.val, Vec::new(), Vec::new(), u)
            }
            1..=4 => {
                let (r, u) =
                    self.eval_floor_dual2::<4>(g_ann, efv_f, h_f, &slots, h_slot, opt, Some)?;
                let (v, g1, g2) = Self::extract_dual2(r, n);
                (v, g1, g2, u)
            }
            5..=8 => {
                let (r, u) =
                    self.eval_floor_dual2::<8>(g_ann, efv_f, h_f, &slots, h_slot, opt, Some)?;
                let (v, g1, g2) = Self::extract_dual2(r, n);
                (v, g1, g2, u)
            }
            9..=12 => {
                let (r, u) =
                    self.eval_floor_dual2::<12>(g_ann, efv_f, h_f, &slots, h_slot, opt, Some)?;
                let (v, g1, g2) = Self::extract_dual2(r, n);
                (v, g1, g2, u)
            }
            _ => {
                let nb = n.div_ceil(4);
                let mut val = 0.0_f64;
                let mut used = 0usize;
                let mut d1 = vec![0.0_f64; n];
                let mut d2 = vec![vec![0.0_f64; n]; n];
                for bi in 0..nb {
                    let i0 = bi * 4;
                    let wi = (n - i0).min(4);
                    for bj in (bi + 1)..nb {
                        let j0 = bj * 4;
                        let wj = (n - j0).min(4);
                        let (r, u) = self.eval_floor_dual2::<8>(
                            g_ann,
                            efv_f,
                            h_f,
                            &slots,
                            h_slot,
                            opt,
                            |idx| {
                                if idx >= i0 && idx < i0 + wi {
                                    Some(idx - i0)
                                } else if idx >= j0 && idx < j0 + wj {
                                    Some(wi + (idx - j0))
                                } else {
                                    None
                                }
                            },
                        )?;
                        if bi == 0 && bj == 1 {
                            val = r.val;
                            used = u;
                            for a in 0..wi {
                                d1[i0 + a] = r.d1[a];
                                for b in 0..wi {
                                    d2[i0 + a][i0 + b] = r.d2[a][b];
                                }
                            }
                        }
                        if bi == 0 {
                            for b in 0..wj {
                                d1[j0 + b] = r.d1[wi + b];
                                for c in 0..wj {
                                    d2[j0 + b][j0 + c] = r.d2[wi + b][wi + c];
                                }
                            }
                        }
                        for a in 0..wi {
                            for b in 0..wj {
                                d2[i0 + a][j0 + b] = r.d2[a][wi + b];
                                d2[j0 + b][i0 + a] = r.d2[wi + b][a];
                            }
                        }
                    }
                }
                (val, d1, d2, used)
            }
        };
        Ok((Self::lift_outer_jet2(val, &outer_inputs, &d1, &d2)?, used))
    }

    fn eval_volatility_hessian(
        &self,
        g_ann: Wide,
        exact_future_var: T,
        mean: T,
        known: T,
        opt: VarianceTransformOptions,
    ) -> Result<(T, usize)> {
        if self
            .pieces
            .iter()
            .any(|p| p.sigma_v.val() == 0.0 && p.sigma_v.has_nonzero_derivative_lanes())
        {
            return Err(E::BoundaryRisk);
        }
        let mut outer_inputs = Vec::new();
        let slots = self.collect_dual2_prefix_slots(exact_future_var, &mut outer_inputs);
        let mean_slot = register_outer_input(&mut outer_inputs, mean);
        let known_slot = register_outer_input(&mut outer_inputs, known);
        let n = outer_inputs.len();
        let (efv_f, mean_f, known_f) = (exact_future_var.val(), mean.val(), known.val());
        let (val, d1, d2, used) = match n {
            0 => {
                let (r, u) = self.eval_vol_corr_dual2::<1>(
                    g_ann,
                    efv_f,
                    mean_f,
                    known_f,
                    &slots,
                    mean_slot,
                    known_slot,
                    opt,
                    |_| None,
                )?;
                (r.val, Vec::new(), Vec::new(), u)
            }
            1..=4 => {
                let (r, u) = self.eval_vol_corr_dual2::<4>(
                    g_ann, efv_f, mean_f, known_f, &slots, mean_slot, known_slot, opt, Some,
                )?;
                let (v, g1, g2) = Self::extract_dual2(r, n);
                (v, g1, g2, u)
            }
            5..=8 => {
                let (r, u) = self.eval_vol_corr_dual2::<8>(
                    g_ann, efv_f, mean_f, known_f, &slots, mean_slot, known_slot, opt, Some,
                )?;
                let (v, g1, g2) = Self::extract_dual2(r, n);
                (v, g1, g2, u)
            }
            9..=12 => {
                let (r, u) = self.eval_vol_corr_dual2::<12>(
                    g_ann, efv_f, mean_f, known_f, &slots, mean_slot, known_slot, opt, Some,
                )?;
                let (v, g1, g2) = Self::extract_dual2(r, n);
                (v, g1, g2, u)
            }
            _ => {
                let nb = n.div_ceil(4);
                let mut val = 0.0_f64;
                let mut used = 0usize;
                let mut d1 = vec![0.0_f64; n];
                let mut d2 = vec![vec![0.0_f64; n]; n];
                for bi in 0..nb {
                    let i0 = bi * 4;
                    let wi = (n - i0).min(4);
                    for bj in (bi + 1)..nb {
                        let j0 = bj * 4;
                        let wj = (n - j0).min(4);
                        let (r, u) = self.eval_vol_corr_dual2::<8>(
                            g_ann,
                            efv_f,
                            mean_f,
                            known_f,
                            &slots,
                            mean_slot,
                            known_slot,
                            opt,
                            |idx| {
                                if idx >= i0 && idx < i0 + wi {
                                    Some(idx - i0)
                                } else if idx >= j0 && idx < j0 + wj {
                                    Some(wi + (idx - j0))
                                } else {
                                    None
                                }
                            },
                        )?;
                        if bi == 0 && bj == 1 {
                            val = r.val;
                            used = u;
                            for a in 0..wi {
                                d1[i0 + a] = r.d1[a];
                                for b in 0..wi {
                                    d2[i0 + a][i0 + b] = r.d2[a][b];
                                }
                            }
                        }
                        if bi == 0 {
                            for b in 0..wj {
                                d1[j0 + b] = r.d1[wi + b];
                                for c in 0..wj {
                                    d2[j0 + b][j0 + c] = r.d2[wi + b][wi + c];
                                }
                            }
                        }
                        for a in 0..wi {
                            for b in 0..wj {
                                d2[i0 + a][j0 + b] = r.d2[a][wi + b];
                                d2[j0 + b][i0 + a] = r.d2[wi + b][a];
                            }
                        }
                    }
                }
                (val, d1, d2, used)
            }
        };
        Ok((Self::lift_outer_jet2(val, &outer_inputs, &d1, &d2)?, used))
    }

    fn compute_g_scale_inner(
        law: &CtmcSampledHestonLaw<ql_ad::TapeVar<f64>>,
        g_ann: Wide,
        exact_future_var: ql_ad::TapeVar<f64>,
    ) -> Result<ql_ad::TapeVar<f64>> {
        let g = g_ann.to_f64();
        if !g.is_finite() || g <= 0.0 {
            return Err(E::Numerical);
        }
        let ctmc_qv = law.expected_qv()?;
        if exact_future_var.val() > 1e-18 && ctmc_qv.val() > 1e-18 {
            let alpha = checked(exact_future_var / (ctmc_qv * g))?;
            if alpha.val() <= 0.0 {
                return Err(E::Numerical);
            }
            checked(alpha * g)
        } else {
            Ok(ql_ad::TapeVar::from_f64(g))
        }
    }

    fn reconstruct_outer(val: f64, outer_inputs: &[T], grads: &[f64]) -> Result<T> {
        let mut out = T::from_f64(val);
        for (&inp, &g) in outer_inputs.iter().zip(grads) {
            if !g.is_finite() {
                return Err(E::Numerical);
            }
            if g != 0.0 {
                out += (inp - T::from_f64(inp.val())) * g;
            }
        }
        checked(out)
    }

    fn eval_option_rate(
        &self,
        g_ann: Wide,
        exact_future_var: T,
        is_cap: bool,
        gap: T,
        h: T,
        opt: VarianceTransformOptions,
    ) -> Result<(T, usize)> {
        use ql_ad::{CONST_IDX, TapeScope, TapeVar};
        if h.val() < 0.0 || (h.val() == 0.0 && !h.has_nonzero_derivative_lanes()) {
            return Ok((checked(if is_cap { gap } else { T::zero() })?, 0));
        }
        if h.val() == 0.0 {
            return Err(E::BoundaryRisk);
        }
        let (floor_val, used) = if TapeScope::try_with_active(|t| t.hessian_enabled())
            .unwrap_or(false)
        {
            self.eval_option_rate_hessian(g_ann, exact_future_var, h, opt)?
        } else {
            let mut outer_inputs = Vec::new();
            let mut inner_vars = Vec::new();
            let (val, grads, used) = {
                let _guard = TapeScope::guard();
                let CtmcInnerPrefix {
                    model: model_v,
                    v_obs: v_obs_v,
                    intervals: intervals_v,
                    exact_future_var: efv_v,
                } = self.register_prefix(exact_future_var, &mut outer_inputs, &mut inner_vars);
                let h_v = if h.has_nonzero_derivative_lanes() {
                    let v = TapeScope::with_active(|t| t.variable(h.val()));
                    outer_inputs.push(h);
                    inner_vars.push(v);
                    v
                } else {
                    TapeVar::from_f64(h.val())
                };
                let law = CtmcSampledHestonLaw::build_from_intervals(
                    &model_v,
                    self.origin,
                    &self.clock,
                    self.asof_t,
                    v_obs_v,
                    &intervals_v,
                    self.cfg,
                )?;
                let g_scale = Self::compute_g_scale_inner(&law, g_ann, efv_v)?;
                let mark = TapeScope::with_active(|t| {
                    t.set_mark();
                    t.mark()
                });
                let mut mark_adj = vec![0.0_f64; mark];
                let mut adj_scratch: Vec<f64> = Vec::new();
                let a = self.cfg.euler_damping_a;
                let q = (-2.0 * a).exp();
                let exp_a = a.exp();
                let mut total_val = 0.0_f64;
                let mut used = 0usize;

                let passes = [
                    (1.0_f64, 1.0_f64, self.cfg.euler_order, self.cfg.euler_terms),
                    (
                        3.0_f64,
                        -q,
                        self.cfg.euler_order.min(10),
                        self.cfg.euler_terms.min(10),
                    ),
                ];
                for (h_mult, pass_scale, order, euler_n) in passes {
                    let weights = euler_weights(order, euler_n);
                    for (k, &wk) in weights.iter().enumerate() {
                        if used >= opt.max_evaluations {
                            return Err(E::WorkLimit);
                        }
                        used += 1;
                        let h_eff = h_v * h_mult;
                        let z = Complex::from_f64(a, PI * (k as f64));
                        let u = z / (h_eff / g_scale);
                        let phi = law.mgf_complex(u)?;
                        let term = (phi * TapeVar::from_f64(exp_a) / (z * z)).re * h_eff;
                        let seed = pass_scale * wk;
                        total_val += seed * term.val();
                        TapeScope::with_active(|tape| {
                            let cur_len = tape.len();
                            if term.idx != CONST_IDX && (term.idx as usize) < cur_len {
                                if adj_scratch.len() < cur_len {
                                    adj_scratch.resize(cur_len, 0.0);
                                }
                                adj_scratch[..cur_len].fill(0.0);
                                adj_scratch[term.idx as usize] = seed;
                                tape.propagate_to_mark(&mut adj_scratch[..cur_len]);
                                for (dst, &src) in mark_adj.iter_mut().zip(&adj_scratch[..mark]) {
                                    *dst += src;
                                }
                            }
                            tape.rewind_to_mark();
                        });
                    }
                }
                TapeScope::with_active(|tape| {
                    tape.propagate_mark_to_start(&mut mark_adj);
                });
                let grads: Vec<f64> = inner_vars
                    .iter()
                    .map(|v| mark_adj[v.idx as usize])
                    .collect();
                (total_val, grads, used)
            };
            (Self::reconstruct_outer(val, &outer_inputs, &grads)?, used)
        };
        let price = if is_cap { floor_val + gap } else { floor_val };
        let tol = (opt.absolute_tolerance + opt.relative_tolerance * h.val()).max(1e-7);
        let out = if price.val() >= 0.0 {
            checked(price)?
        } else if price.val() >= -tol {
            if price.has_nonzero_derivative_lanes() {
                price - T::from_f64(price.val())
            } else {
                T::zero()
            }
        } else {
            return Err(E::Numerical);
        };
        Ok((out, used))
    }

    fn eval_volatility(
        &self,
        g_ann: Wide,
        exact_future_var: T,
        mean: T,
        known: T,
        opt: VarianceTransformOptions,
    ) -> Result<(T, T, usize)> {
        use ql_ad::{CONST_IDX, TapeScope, TapeVar};
        if mean.val() < 0.0 {
            return Err(E::Numerical);
        }
        if mean.val() == 0.0 {
            if mean.has_nonzero_derivative_lanes() {
                return Err(E::BoundaryRisk);
            }
            return Ok((T::zero(), T::zero(), 0));
        }
        let root = mean.sqrt();
        if TapeScope::try_with_active(|t| t.hessian_enabled()).unwrap_or(false) {
            let (corr, used) =
                self.eval_volatility_hessian(g_ann, exact_future_var, mean, known, opt)?;
            return Ok((root, corr, used));
        }
        let sc = mean.val();
        let rsc_inv_sqrt_pi = sc.sqrt() / PI.sqrt();
        let gl = gauss_legendre(24);
        let mut outer_inputs = Vec::new();
        let mut inner_vars = Vec::new();
        let (val, grads, used) = {
            let _guard = TapeScope::guard();
            let CtmcInnerPrefix {
                model: model_v,
                v_obs: v_obs_v,
                intervals: intervals_v,
                exact_future_var: efv_v,
            } = self.register_prefix(exact_future_var, &mut outer_inputs, &mut inner_vars);
            let mut reg_scalar = |x: T| -> TapeVar<f64> {
                if x.has_nonzero_derivative_lanes() {
                    let v = TapeScope::with_active(|t| t.variable(x.val()));
                    outer_inputs.push(x);
                    inner_vars.push(v);
                    v
                } else {
                    TapeVar::from_f64(x.val())
                }
            };
            let mean_v = reg_scalar(mean);
            let known_v = reg_scalar(known);
            let law = CtmcSampledHestonLaw::build_from_intervals(
                &model_v,
                self.origin,
                &self.clock,
                self.asof_t,
                v_obs_v,
                &intervals_v,
                self.cfg,
            )?;
            let g_scale = Self::compute_g_scale_inner(&law, g_ann, efv_v)?;
            let mark = TapeScope::with_active(|t| {
                t.set_mark();
                t.mark()
            });
            let mut mark_adj = vec![0.0_f64; mark];
            let mut adj_scratch: Vec<f64> = Vec::new();
            let mut total_val = 0.0_f64;
            let mut used = 0usize;

            for &(a, b) in &[(0.0_f64, 0.5_f64), (0.5_f64, 1.0_f64)] {
                let (mid, half) = (0.5 * (a + b), 0.5 * (b - a));
                for (&xg, &wg) in gl.nodes().iter().zip(gl.weights()) {
                    if used >= opt.max_evaluations {
                        return Err(E::WorkLimit);
                    }
                    used += 1;
                    let x = mid + half * xg;
                    let y = x / (1.0 - x);
                    let q = (y * y) / sc;
                    let phi_qv = law.mgf_real(g_scale * q)?;
                    let phi_rv = (-known_v * q).exp() * phi_qv;
                    let diff = (-mean_v * q).exp() - phi_rv;
                    let wt = half * wg * rsc_inv_sqrt_pi / (x * x);
                    total_val += wt * diff.val();
                    TapeScope::with_active(|tape| {
                        let cur_len = tape.len();
                        if diff.idx != CONST_IDX && (diff.idx as usize) < cur_len {
                            if adj_scratch.len() < cur_len {
                                adj_scratch.resize(cur_len, 0.0);
                            }
                            adj_scratch[..cur_len].fill(0.0);
                            adj_scratch[diff.idx as usize] = wt;
                            tape.propagate_to_mark(&mut adj_scratch[..cur_len]);
                            for (dst, &src) in mark_adj.iter_mut().zip(&adj_scratch[..mark]) {
                                *dst += src;
                            }
                        }
                        tape.rewind_to_mark();
                    });
                }
            }
            TapeScope::with_active(|tape| {
                tape.propagate_mark_to_start(&mut mark_adj);
            });
            let grads: Vec<f64> = inner_vars
                .iter()
                .map(|v| mark_adj[v.idx as usize])
                .collect();
            (total_val, grads, used)
        };
        let corr = Self::reconstruct_outer(val, &outer_inputs, &grads)?;
        Ok((root, corr, used))
    }
}
