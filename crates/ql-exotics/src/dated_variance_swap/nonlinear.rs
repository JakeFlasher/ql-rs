//! Nonlinear claims on the *realized* full-window variance. Continuous CIR
//! quadratic variation, sampled Gaussian squared returns, and sampled stochastic
//! Heston squared returns have distinct laws.
use super::{
    DatedVarianceSwap, DatedVarianceSwapError, Term, UnfinishedReturn, VarianceDynamics,
    VarianceObservations, VarianceSwapMarket, VarianceTradeQuote, Variations, finite, heston_state,
    variance_discount_parts, w,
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
    /// Abate--Whitt Bromwich contour damping `a = A / 2` (default `9.5`).
    pub euler_damping_a: f64,
    /// Truncation order before Euler binomial averaging (default `12`).
    pub euler_order: usize,
    /// Binomial Euler averaging width (default `11`, maximum `1074`).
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

// Keep short-window variances in their projection units until we know
// whether a nonzero Gaussian return would round away in the inversion.
fn gaussian_returns<T: Real>(
    active: Vec<UnfinishedReturn<T>>,
    unit: Wide,
    factor: Wide,
    tangent: i64,
) -> NonlinearBackend<T> {
    let root = ql_math::scaled_math::scaled_sqrt(factor);
    let sum = |terms: &[Term<T>]| {
        if tangent == 0 {
            sum_products(terms)
        } else {
            sum_products(&scaled_terms(terms, 0, -tangent))
        }
    };
    let slots = active
        .into_iter()
        .map(|u| {
            let one = T::one();
            let mean = sum(&[(root, [u.mean, one]), (root * u.mean_low, [one, one])]);
            let variance = sum(&[(unit * factor, [u.variance, one])]);
            (mean, variance)
        })
        .collect();
    NonlinearBackend::Laplace(FutureLaw::Gaussian(slots))
}

// A positive mean remains positive over every finite CIR segment. Check
// reachability directly so an underflowed decay cannot hide a live diffusion.
fn stochastic_variance<T: Real>(
    model: &PiecewiseTimeDependentHestonModel<T>,
    state: T,
    start: f64,
    end: f64,
) -> bool {
    let live = |x: T| x.val() != 0. || x.has_nonzero_derivative_lanes();
    let mut reachable = live(state);
    std::iter::once(start)
        .chain(
            model
                .time_grid
                .iter()
                .copied()
                .filter(|&t| start < t && t < end),
        )
        .any(|t| {
            let p = model.piece_at(t);
            reachable |= live(p.kappa) && live(p.theta);
            reachable && live(p.sigma_v)
        })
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
    /// Legacy compatibility variant; all current `VarianceDynamics` regimes (deterministic
    /// and continuous or sampled Heston, including multi-return CTMC) are supported.
    #[error(
        "legacy compatibility variant: all current VarianceDynamics regimes are supported by nonlinear variance pricing"
    )]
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
// Normalize the primal and first-order variation separately. A unit strike
// shock multiplied by the entire normalization can exceed binary64.
fn scaled_terms<T: Real>(terms: &[Term<T>], power: i64, tangent: i64) -> Vec<Term<T>> {
    let mut out = Vec::with_capacity(terms.len());
    for &(k, [x, y]) in terms {
        let k = k.scale_exp2(power);
        if tangent == 0 {
            out.push((k, [x, y]));
        } else {
            let [a, b] = [x, y].map(|v| T::from_f64(v.val()));
            out.push((k, [a, b]));
            let d = k.scale_exp2(tangent);
            if x.has_nonzero_derivative_lanes() {
                out.push((d, [x - a, b]));
            }
            if y.has_nonzero_derivative_lanes() {
                out.push((d, [a, y - b]));
            }
        }
    }
    out
}
fn scaled_rate<T: Real>(terms: &[Term<T>], power: i64) -> Result<T> {
    checked(sum_products(&scaled_terms(terms, power, 0)))
}
fn option_terms<T: Real>(
    is_cap: bool,
    gaps: &[Term<T>],
    gap: T,
    mut option: Vec<Term<T>>,
) -> Vec<Term<T>> {
    if (is_cap && gap.val() >= 0.) || (!is_cap && gap.val() < 0.) {
        signed(&mut option, gaps, if is_cap { 1. } else { -1. });
    }
    option
}
fn checked<T: Real>(v: T) -> Result<T> {
    v.all_lanes_finite().then_some(v).ok_or(E::Numerical)
}

// Preserve the components of each payoff until they are summed in payment units.
struct VarianceSettlement<'a, T: Real> {
    full: &'a [Term<T>],
    known: &'a [Term<T>],
    quote: VarianceTradeQuote<T>,
    scale: Wide,
    df: T,
}

impl<T: Real> VarianceSettlement<'_, T> {
    fn volatility(
        &self,
        out: &mut DatedNonlinearVarianceValue<T>,
        (strike, n): (T, T),
        (baseline, correction): (T, T),
    ) -> Result<()> {
        // Recover the low part of sqrt(mean) before subtracting the strike.
        let low = if baseline.val() > 0. {
            let norm = w(1.).scale_exp2(-2 * w(baseline.val()).exp2);
            let mut v = self
                .full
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
        out.npv = amount(self.scale, self.df)?;
        Ok(())
    }

    fn ctmc_moments(&self) -> Result<(T, T)> {
        let mut future = self.full.to_vec();
        signed(&mut future, self.known, -1.);
        Ok((
            checked(sum_products(self.known))?,
            checked(sum_products(&future))?,
        ))
    }

    fn options(
        &self,
        out: &mut DatedNonlinearVarianceValue<T>,
        [floor, cap]: [Option<T>; 2],
        linear: bool,
        mut evaluate: impl FnMut(bool, &[Term<T>], T, T) -> Result<Vec<Term<T>>>,
    ) -> Result<()> {
        let mut cash_terms = if linear { self.full.to_vec() } else { vec![] };
        for (lev, is_cap) in [(floor, false), (cap, true)] {
            let Some(level) = lev else { continue };
            let mut gaps = self.full.to_vec();
            gaps.push(term(level, -1.));
            let gap = checked(sum_products(&gaps))?;
            let mut h = vec![term(level, 1.)];
            signed(&mut h, self.known, -1.);
            let h = checked(sum_products(&h))?;
            let option = evaluate(is_cap, &gaps, gap, h)?;
            let price = checked(sum_products(&option))?;
            if is_cap {
                out.cap_rate = Some(price);
            } else {
                out.floor_rate = Some(price);
            }
            let short_cap = is_cap && (linear || floor.is_some());
            signed(&mut cash_terms, &option, if short_cap { -1. } else { 1. });
        }
        out.payment_amount = self
            .quote
            .payoff_amount(&cash_terms, w(1.), T::one(), linear)?;
        out.npv = self
            .quote
            .payoff_amount(&cash_terms, self.scale, self.df, linear)?;
        Ok(())
    }
}

impl<T: Real> DatedVarianceSwap<T> {
    /// Conditional expectation of the original owned payment, discounted to the
    /// separate reporting date. Paid claims do not read history or future curves.
    /// Automatic sampled-Heston CTMC inversion can retry once at Euler order
    /// 22 and width 18 on an out-of-bounds premium, within the same work limit.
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
    /// the 2-step exact Fourier engine). Uses the requested orders without
    /// automatic refinement. Out-of-bounds rates beyond tolerance are errors.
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
            let grid = ctmc_config.grid_states;
            if grid < 12
                || grid.checked_mul(grid).is_none_or(|n| std::alloc::Layout::array::<BkEntry<T>>(n).is_err())
                || !ctmc_config.euler_damping_a.is_finite()
                || !(2.0..=20.0).contains(&ctmc_config.euler_damping_a)
                || ctmc_config.euler_order == 0
                // The initial binomial weight 2^(-n) must be representable.
                || !(1..=1074).contains(&ctmc_config.euler_terms)
                || ctmc_config.euler_order.checked_add(ctmc_config.euler_terms + 1)
                    .is_none_or(|n| std::alloc::Layout::array::<T>(n).is_err())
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
        let Variations {
            fixed,
            projected,
            unfinished,
            unit,
        } = self.cash_variations(asof, market, scale * df.val(), vol.is_some(), true)?;
        let annual = |v: &[Term<T>]| {
            v.iter()
                .map(|(c, f)| (*c * self.annualizer, *f))
                .collect::<Vec<_>>()
        };
        let mut full = annual(&fixed);
        full.extend(annual(&projected));
        let mean = checked(sum_products(&full))?;
        out.fair_variance = Some(mean);
        // Underflowed squared returns can still have a representable root
        // or original currency payoff. Work in scaled annual variance there.
        let power = if mean.val() < f64::MIN_POSITIVE.sqrt() && !unfinished.is_empty() {
            let m = full
                .iter()
                .fold(Wide::ZERO, |s, (k, [x, y])| s + *k * x.val() * y.val());
            -2 * m.exp2.div_euclid(2)
        } else {
            0
        };
        let gaussian_factor = if power != 0 {
            self.annualizer.scale_exp2(power)
        } else {
            w(1.)
        };
        let tangent = if vol.is_none() && !T::needs_second_order() && !T::has_nested_derivatives() {
            power / 2
        } else {
            0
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
                let state = heston_state(asof, origin, model.v0, observed_variance)?;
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
                    let v_obs = heston_state(asof, origin, model.v0, observed_variance)?;
                    if !stochastic_variance(model, v_obs, a, b) {
                        gaussian_returns(active, unit, gaussian_factor, tangent)
                    } else {
                        // A strike already below booked QV makes this side
                        // linear even when > 2 stochastic returns remain.
                        let earned = annual(&known);
                        let all_below_earned = vol.is_none()
                            && ql_ad::TapeScope::probe(|| {
                                [floor, cap].into_iter().flatten().all(|k| {
                                    let mut h = vec![term(k, 1.)];
                                    signed(&mut h, &earned, -1.);
                                    let h: T = sum_products(&h);
                                    h.val() < 0.
                                        || (h.val() == 0. && !h.has_nonzero_derivative_lanes())
                                })
                            });
                        if all_below_earned {
                            NonlinearBackend::Laplace(FutureLaw::Gaussian(vec![]))
                        } else if active.len() > 2 || force_ctmc.is_some() {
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
                                let mut ey2_terms = vec![(unit, [u.variance, T::one()])];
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
                    gaussian_returns(active, unit, gaussian_factor, tangent)
                }
            }
            _ => NonlinearBackend::Laplace(FutureLaw::Gaussian(vec![])),
        };
        let known = annual(&known);

        let settlement = VarianceSettlement {
            full: &full,
            known: &known,
            quote: self.quote,
            scale,
            df,
        };
        let levels = [floor, cap];
        match &backend {
            NonlinearBackend::Laplace(law) => {
                let boosted = power != 0 && matches!(law, FutureLaw::Gaussian(v) if !v.is_empty());
                let g = if boosted { w(1.) } else { self.annualizer };
                let mut integ = Inversion::new(law, g, options)?;
                if let Some(position) = vol {
                    let values = if boosted {
                        let (base, corr) = integ.volatility(
                            scaled_rate(&full, power)?,
                            scaled_rate(&known, power)?,
                            &full,
                        )?;
                        let root_unit = w(1.).scale_exp2(-power / 2);
                        (
                            sum_products(&[(root_unit, [base])]),
                            sum_products(&[(root_unit, [corr])]),
                        )
                    } else {
                        integ.volatility(mean, checked(sum_products(&known))?, &full)?
                    };
                    settlement.volatility(&mut out, position, values)?;
                } else {
                    settlement.options(&mut out, levels, linear, |is_cap, gaps, gap, h| {
                        if !boosted {
                            return Ok(option_terms(
                                is_cap,
                                gaps,
                                gap,
                                vec![integ.time_value(gap, h)?],
                            ));
                        }
                        // For a squared Gaussian sum of normalized mean ≤ 2,
                        // the Chernoff bound 8 exp(1/2−h/8) vanishes here.
                        let unit_h = w(h.val()).scale_exp2(power);
                        if unit_h.exp2 > 32 || h.val() < 0. {
                            return Ok(option_terms(is_cap, gaps, gap, vec![term(T::zero(), 1.)]));
                        }
                        let normalized = |v: &[Term<T>]| {
                            checked(sum_products(&scaled_terms(v, power, -tangent)))
                        };
                        let gap = normalized(gaps)?;
                        let h = normalized(&[term(h, 1.)])?;
                        let tv = integ.time_value(gap, h)?;
                        Ok(option_terms(
                            is_cap,
                            gaps,
                            gap,
                            scaled_terms(&[tv], -power, tangent),
                        ))
                    })?;
                }
                out.evaluations = integ.used;
            }
            NonlinearBackend::SampledHeston(law) => {
                let known_sum = checked(sum_products(&known))?;
                let g_f64 = self.annualizer.to_f64();
                let r_hint = levels
                    .into_iter()
                    .flatten()
                    .map(|k| ((k.val() - known_sum.val()).max(0.0) / g_f64).sqrt())
                    .fold(0.0_f64, f64::max);
                let has_strike_ad = levels
                    .into_iter()
                    .flatten()
                    .any(|k| k.has_nonzero_derivative_lanes())
                    || known_sum.has_nonzero_derivative_lanes();
                let mut eng =
                    SampledHestonEngine::new(law, self.annualizer, r_hint, has_strike_ad, options)?;
                if let Some(position) = vol {
                    settlement.volatility(&mut out, position, eng.volatility(mean, known_sum)?)?;
                } else {
                    let disc_mag = (scale * df.val()).to_f64().abs();
                    let cash_face = self.quote.unit_scale()
                        * if disc_mag.is_finite() && disc_mag > 1.0 {
                            w(disc_mag)
                        } else {
                            w(1.0)
                        };
                    settlement.options(&mut out, levels, linear, |is_cap, gaps, gap, h| {
                        eng.option_price(is_cap, gaps, gap, h, cash_face)
                    })?;
                }
                out.evaluations = eng.used;
            }
            NonlinearBackend::CtmcSampledHeston(law) => {
                let (known_sum, exact_future_var) = settlement.ctmc_moments()?;
                let mut eng = CtmcSampledHestonEngine::new(law, exact_future_var, options)?;
                if let Some(position) = vol {
                    settlement.volatility(&mut out, position, eng.volatility(mean, known_sum)?)?;
                } else {
                    settlement.options(&mut out, levels, linear, |is_cap, gaps, gap, h| {
                        let tv = ctmc_time_value(
                            exact_future_var,
                            gap,
                            h,
                            options,
                            force_ctmc.is_none(),
                            |refine| eng.correction(h, refine),
                        )?;
                        Ok(option_terms(is_cap, gaps, gap, vec![term(tv, 1.)]))
                    })?;
                }
                out.evaluations = eng.used;
            }
            NonlinearBackend::CtmcMarkedTape(plan) => {
                let (known_sum, exact_future_var) = settlement.ctmc_moments()?;
                if let Some(position) = vol {
                    let (baseline, correction, used) =
                        plan.eval_volatility(exact_future_var, mean, known_sum, options)?;
                    settlement.volatility(&mut out, position, (baseline, correction))?;
                    out.evaluations = used;
                } else {
                    let mut total_used = 0usize;
                    settlement.options(&mut out, levels, linear, |is_cap, gaps, gap, h| {
                        let tv = ctmc_time_value(
                            exact_future_var,
                            gap,
                            h,
                            options,
                            force_ctmc.is_none(),
                            |refine| {
                                let mut remaining = options;
                                remaining.max_evaluations -= total_used;
                                let (value, used) = plan.evaluate(
                                    exact_future_var,
                                    CtmcClaim::Option { h, refine },
                                    remaining,
                                )?;
                                total_used += used;
                                Ok(value)
                            },
                        )?;
                        Ok(option_terms(is_cap, gaps, gap, vec![term(tv, 1.)]))
                    })?;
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
    /// Optional untilted pre-window Markov transition matrix (for forward-starting swaps).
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
        let g = cfg.grid_states;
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

    /// In the body propagate Phi(s). In the right wing propagate h * (Phi(s)-1)
    /// by an affine recursion D_i = h*(psi_i-1) + psi_i D_{i+1}, where
    /// psi_i is the conditional transform of the squared return in slot i.
    /// The extra coordinate is constant, including through repeated squaring.
    fn mgf_complex(&self, s: Complex<T>, center: Option<T>) -> Result<Complex<T>> {
        let g = self.g_states;
        let size = g + usize::from(center.is_some());
        let mut vec = vec![Complex::one(); size];
        if center.is_some() {
            vec[..g].fill(Complex::zero());
        }
        let transform = |m: T, v: T| {
            let y = s * (v * 2.);
            let d = y + T::one();
            let root = d.sqrt();
            let x = -(s * (m * m)) / d;
            if let Some(h) = center {
                // Rationalize sqrt(1+y)-1, which otherwise rounds to zero.
                let delta = (ql_models::complex_expm1(x) - y / (root + T::one())) / root;
                (delta + T::one(), delta * h)
            } else {
                (x.exp() / root, Complex::zero())
            }
        };
        for run in self.runs.iter().rev() {
            let proto = &self.protos[run.proto_idx];
            let mut mat = vec![Complex::zero(); size * size];
            if center.is_some() {
                mat[g * size + g] = Complex::one();
            }
            for (row, entries) in mat
                .chunks_exact_mut(size)
                .zip(proto.entries.chunks_exact(g))
            {
                for (j, e) in entries.iter().enumerate() {
                    if e.p.val() <= 0. {
                        continue;
                    }
                    let (mut psi, mut delta) = transform(e.m1_base + run.log_shift, e.omr2 * e.i1);
                    if e.has_second {
                        let (psi2, delta2) = transform(e.m2_base + run.log_shift, e.omr2 * e.i2);
                        psi = psi * e.w1 + psi2 * e.w2;
                        if center.is_some() {
                            delta = delta * e.w1 + delta2 * e.w2;
                        }
                    }
                    row[j] = psi * e.p;
                    if center.is_some() {
                        row[g] = row[g] + delta * e.p;
                    }
                }
            }
            vec = apply_complex_power(&mat, &vec, size, run.count);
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
    future: T,
    opt: VarianceTransformOptions,
    pub used: usize,
}

impl<'a, T: Real> CtmcSampledHestonEngine<'a, T> {
    fn new(
        law: &'a CtmcSampledHestonLaw<T>,
        exact_future_var: T,
        opt: VarianceTransformOptions,
    ) -> Result<Self> {
        let ctmc_qv = law.expected_qv()?;
        if ctmc_qv.val() <= 0. || exact_future_var.val() <= 0. {
            return Err(E::Numerical);
        }
        let g_scale = checked(exact_future_var / ctmc_qv)?;
        if g_scale.val() <= 0. {
            return Err(E::Numerical);
        }
        Ok(Self {
            law,
            g_scale,
            future: exact_future_var,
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

    /// Schürger / Carr--Lee Laplace integral for `E[sqrt(known + g * QV)]`.
    fn volatility(&mut self, mean: T, known: T) -> Result<(T, T)> {
        let root = ctmc_root(mean)?;
        if mean.val() == 0. {
            return Ok((root, T::zero()));
        }
        let mut correction = T::zero();
        self.volatility_terms(mean, known, |term, weight| correction += term * weight)?;
        Ok((root, checked(correction)?))
    }

    fn volatility_terms(
        &mut self,
        mean: T,
        known: T,
        mut accumulate: impl FnMut(T, f64),
    ) -> Result<()> {
        let sc = mean.val();
        let rsc_inv_sqrt_pi = sc.sqrt() / PI.sqrt();
        let gl = gauss_legendre(24);
        for &(a, b) in &[(0.0_f64, 0.5_f64), (0.5_f64, 1.0_f64)] {
            let (mid, half) = (0.5 * (a + b), 0.5 * (b - a));
            for (&xg, &wg) in gl.nodes().iter().zip(gl.weights()) {
                let x = mid + half * xg;
                let y = x / (1.0 - x);
                let q = (y * y) / sc;
                let phi_qv = self.eval_real(self.g_scale * q)?;
                let phi_rv = (-known * q).exp() * phi_qv;
                let diff = (-mean * q).exp() - phi_rv;
                accumulate(diff, half * wg * rsc_inv_sqrt_pi / (x * x));
            }
        }
        Ok(())
    }

    fn check_euler_work(&self, order: usize, n: usize) -> Result<usize> {
        let total = order + n + 1; // checked by price_nonlinear_ctmc
        if total > self.opt.max_evaluations.saturating_sub(self.used) {
            return Err(E::WorkLimit);
        }
        Ok(total)
    }

    /// Same-mean exponential control. Invert (Phi(s) - 1/(1+s*mu))/s²,
    /// the identical correction for a floor or a cap. Scaling before inversion
    /// avoids subtracting two quantities of the order of the strike.
    fn option_term(&mut self, h: T, mult: f64, k: usize) -> Result<T> {
        self.used += 1; // check_euler_work reserves the whole pass.
        let a = self.law.cfg.euler_damping_a;
        let z = Complex::from_f64(a, PI * k as f64);
        // Only augment the matrix once centering is needed to avoid
        // cancellation. Both forms evaluate the same transform residual.
        let residual = if h.val() / self.future.val() > 4. || h.val() > f64::MAX / 3. {
            let s = z * (self.g_scale / h / mult);
            let d = self.law.mgf_complex(s, Some(h))?;
            d * T::from_f64(mult) + z * self.future / (z * (self.future / h / mult) + T::one())
        } else {
            let level = h * mult;
            let phi = self.law.mgf_complex(z / (level / self.g_scale), None)?;
            (phi - Complex::from_real(level) / (z * self.future + level)) * level
        };
        Ok((residual * T::from_f64(a.exp()) / (z * z)).re)
    }

    // (g*sum(R²) - h)+ <= g*sum((R² - h/(g*n))+). If the threshold
    // exceeds |m| + 80*sd in every conditional normal, the right side is
    // bounded by 2*(Q(80) + 81*phi(80))*future, below f64 even at MAX.
    fn cap_underflows(&self, h: T) -> bool {
        if h.val() / self.future.val() <= 1500. {
            return false; // The exponential control must also underflow.
        }
        let count = self.law.runs.iter().map(|r| r.count).sum::<usize>();
        let threshold = h.val().sqrt() / (self.g_scale.val().sqrt() * (count as f64).sqrt());
        self.law.runs.iter().all(|run| {
            self.law.protos[run.proto_idx].entries.iter().all(|e| {
                let below = |m: T, i: T| {
                    let sd = e.omr2.val().sqrt() * i.val().sqrt();
                    (m.val() + run.log_shift.val()).abs() + 80. * sd < threshold
                };
                e.p.val() <= 0.
                    || (below(e.m1_base, e.i1) && (!e.has_second || below(e.m2_base, e.i2)))
            })
        })
    }

    /// Abate--Whitt Euler inversion, removing the first alias at 3h.
    fn passes(&self, h: T, refine: bool) -> Option<[(f64, f64, usize, usize); 2]> {
        if self.cap_underflows(h) {
            return None;
        }
        let cfg = self.law.cfg;
        let (order, n) = if refine {
            (22, 18)
        } else {
            (cfg.euler_order, cfg.euler_terms)
        };
        Some([
            (1., 1., order, n),
            (
                3.,
                -(-2. * cfg.euler_damping_a).exp(),
                order.min(10),
                n.min(10),
            ),
        ])
    }

    fn first_order_terms(
        &mut self,
        claim: CtmcClaim<T>,
        mut accumulate: impl FnMut(T, f64),
    ) -> Result<()> {
        match claim {
            CtmcClaim::Volatility { mean, known } => {
                self.volatility_terms(mean, known, accumulate)?
            }
            CtmcClaim::Option { h, refine } => {
                for (mult, scale, order, n) in self.passes(h, refine).into_iter().flatten() {
                    self.check_euler_work(order, n)?;
                    for (k, weight) in euler_weights(order, n).enumerate() {
                        let term = self.option_term(h, mult, k)?;
                        accumulate(term, scale * weight);
                    }
                }
            }
        }
        Ok(())
    }

    fn correction(&mut self, h: T, refine: bool) -> Result<T> {
        let mut out = T::zero();
        for (mult, scale, order, n) in self.passes(h, refine).into_iter().flatten() {
            let total = self.check_euler_work(order, n)?;
            let mut partials = Vec::with_capacity(n + 1);
            let mut sum = T::zero();
            for k in 0..total {
                let term = self.option_term(h, mult, k)?;
                sum += term * euler_sign(k);
                if k >= order {
                    partials.push(sum);
                }
            }
            let mut av = T::zero();
            for (value, weight) in partials.into_iter().zip(binomial_weights(n)) {
                av += value * weight;
            }
            out += av * scale;
        }
        checked(out)
    }
}

fn ctmc_root<T: Real>(mean: T) -> Result<T> {
    if mean.val() < 0.0 {
        return Err(E::Numerical);
    }
    if mean.val() == 0.0 {
        if mean.has_nonzero_derivative_lanes() {
            return Err(E::BoundaryRisk);
        }
        return Ok(T::zero());
    }
    Ok(mean.sqrt())
}

fn ctmc_time_value<T: Real>(
    future: T,
    gap: T,
    h: T,
    opt: VarianceTransformOptions,
    automatic: bool,
    mut correction: impl FnMut(bool) -> Result<T>,
) -> Result<T> {
    if h.val() < 0. || (h.val() == 0. && !h.has_nonzero_derivative_lanes()) {
        return Ok(T::zero());
    }
    if h.val() == 0. {
        return Err(E::BoundaryRisk);
    }
    let upper = gap.val() < 0.;
    let base = if upper {
        if h.val() / future.val() > 1500. {
            T::zero()
        } else if h.val() / future.val() > 700. {
            (future.ln() - h / future).exp()
        } else {
            future * (-h / future).exp()
        }
    } else {
        let x = h / future;
        h * x * ql_math::ou_moments::decay_moment2(x)
    };
    // Time value cannot exceed either leg. Retry a failed bound check
    // without retaining the rejected outer tape or refunding frequencies.
    let bound = h.val().min(future.val());
    let tol = opt.absolute_tolerance + opt.relative_tolerance * bound;
    let mut estimate = |refine: bool, retry: &mut bool| {
        let tv = checked(base + correction(refine)?)?;
        let price = tv.val().clamp(0., bound);
        if (tv.val() - price).abs() > tol {
            *retry = true;
            return Err(E::Numerical);
        }
        if price == tv.val() {
            Ok(tv)
        } else {
            checked((tv - T::from_f64(tv.val())) + price)
        }
    };
    let mut retry = false;
    let attempt = ql_ad::TapeScope::rollback_on_err(|| estimate(false, &mut retry));
    if retry && automatic {
        estimate(true, &mut retry)
    } else {
        attempt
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

fn euler_sign(k: usize) -> f64 {
    if k == 0 {
        0.5
    } else if k.is_multiple_of(2) {
        1.
    } else {
        -1.
    }
}

fn binomial_weights(n: usize) -> impl Iterator<Item = f64> {
    let mut weight = 0.5_f64.powi(n as i32);
    (0..=n).map(move |j| {
        let current = weight;
        weight *= ((n - j) as f64) / ((j + 1) as f64);
        current
    })
}

fn euler_weights(order: usize, n: usize) -> impl Iterator<Item = f64> {
    let mut suffix = binomial_weights(n).collect::<Vec<_>>();
    for j in (0..n).rev() {
        suffix[j] += suffix[j + 1];
    }
    (0..=order + n).map(move |k| {
        let tail = if k <= order { 1. } else { suffix[k - order] };
        euler_sign(k) * tail
    })
}

/// Differentiate the CTMC correction locally and record only its derivatives
/// with respect to the market and payoff inputs on the caller's tape.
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

#[derive(Clone, Copy)]
enum CtmcClaim<V> {
    Option { h: V, refine: bool },
    Volatility { mean: V, known: V },
}

impl<V> CtmcClaim<V> {
    fn map<U>(self, mut f: impl FnMut(V) -> U) -> CtmcClaim<U> {
        match self {
            Self::Option { h, refine } => CtmcClaim::Option { h: f(h), refine },
            Self::Volatility { mean, known } => CtmcClaim::Volatility {
                mean: f(mean),
                known: f(known),
            },
        }
    }
}

struct CtmcInputs<V> {
    v_obs: V,
    pieces: Vec<[V; 4]>,
    shifts: Vec<V>,
    exact_future_var: V,
    claim: CtmcClaim<V>,
}

type CtmcInputSlot = (f64, Option<usize>);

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
    // Register the same market, then payoff inputs for both AD modes.
    fn inputs<V>(
        &self,
        exact_future_var: T,
        claim: CtmcClaim<T>,
        mut register: impl FnMut(T) -> V,
    ) -> CtmcInputs<V> {
        CtmcInputs {
            v_obs: register(self.v_obs),
            pieces: self
                .pieces
                .iter()
                .map(|p| [p.kappa, p.theta, p.sigma_v, p.rho].map(&mut register))
                .collect(),
            shifts: self
                .intervals
                .iter()
                .map(|&(_, _, ls)| register(ls))
                .collect(),
            exact_future_var: register(exact_future_var),
            claim: claim.map(register),
        }
    }

    fn build_law<V: Copy, U: Real>(
        &self,
        inputs: &CtmcInputs<V>,
        lift: impl Fn(V) -> U,
    ) -> Result<CtmcSampledHestonLaw<U>> {
        let v_obs = lift(inputs.v_obs);
        let pieces = inputs
            .pieces
            .iter()
            .map(|&p| {
                let [kappa, theta, sigma_v, rho] = p.map(&lift);
                PtdHestonPiece {
                    kappa,
                    theta,
                    sigma_v,
                    rho,
                }
            })
            .collect();
        let intervals: Vec<_> = self
            .intervals
            .iter()
            .zip(&inputs.shifts)
            .map(|(&(a, b, _), &ls)| (a, b, lift(ls)))
            .collect();
        let model =
            PiecewiseTimeDependentHestonModel::try_new(v_obs, self.time_grid.clone(), pieces)
                .map_err(|_| E::Terms)?;
        CtmcSampledHestonLaw::build_from_intervals(
            &model,
            self.origin,
            &self.clock,
            self.asof_t,
            v_obs,
            &intervals,
            self.cfg,
        )
    }

    fn eval_dual2<const N: usize>(
        &self,
        inputs: &CtmcInputs<CtmcInputSlot>,
        opt: VarianceTransformOptions,
        lane_of: impl Fn(usize) -> Option<usize>,
    ) -> Result<(ql_ad::Dual2<N>, usize)> {
        let lift = |(val, slot): CtmcInputSlot| match slot.and_then(&lane_of) {
            Some(lane) => ql_ad::Dual2::<N>::variable(val, lane),
            None => ql_ad::Dual2::<N>::from_value(val),
        };
        let law = self.build_law(inputs, lift)?;
        let mut eng = CtmcSampledHestonEngine::new(&law, lift(inputs.exact_future_var), opt)?;
        let val = match inputs.claim.map(lift) {
            CtmcClaim::Option { h, refine } => eng.correction(h, refine)?,
            CtmcClaim::Volatility { mean, known } => eng.volatility(mean, known)?.1,
        };
        Ok((val, eng.used))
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

    fn eval_hessian(
        &self,
        exact_future_var: T,
        claim: CtmcClaim<T>,
        opt: VarianceTransformOptions,
    ) -> Result<(T, usize)> {
        let mut outer_inputs = Vec::new();
        let inputs = self.inputs(exact_future_var, claim, |x| {
            (x.val(), register_outer_input(&mut outer_inputs, x))
        });
        let n = outer_inputs.len();
        let (val, d1, d2, used) = match n {
            0 => {
                let (r, u) = self.eval_dual2::<1>(&inputs, opt, |_| None)?;
                (r.val, Vec::new(), Vec::new(), u)
            }
            1..=4 => {
                let (r, u) = self.eval_dual2::<4>(&inputs, opt, Some)?;
                let (v, g1, g2) = Self::extract_dual2(r, n);
                (v, g1, g2, u)
            }
            5..=8 => {
                let (r, u) = self.eval_dual2::<8>(&inputs, opt, Some)?;
                let (v, g1, g2) = Self::extract_dual2(r, n);
                (v, g1, g2, u)
            }
            9..=12 => {
                let (r, u) = self.eval_dual2::<12>(&inputs, opt, Some)?;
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
                        let (r, u) = self.eval_dual2::<8>(&inputs, opt, |idx| {
                            if idx >= i0 && idx < i0 + wi {
                                Some(idx - i0)
                            } else if idx >= j0 && idx < j0 + wj {
                                Some(wi + (idx - j0))
                            } else {
                                None
                            }
                        })?;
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

    fn evaluate(
        &self,
        exact_future_var: T,
        claim: CtmcClaim<T>,
        opt: VarianceTransformOptions,
    ) -> Result<(T, usize)> {
        use ql_ad::{CONST_IDX, TapeScope, TapeVar};
        if TapeScope::try_with_active(|t| t.hessian_enabled()).unwrap_or(false) {
            return self.eval_hessian(exact_future_var, claim, opt);
        }

        // A short parameter list fits one forward pass through the same
        // frequency weights, avoiding a large reverse tape for the CTMC grid.
        const LANES: usize = 8;
        let mut local = Vec::new();
        let inputs = self.inputs(exact_future_var, claim, |x| {
            let slot = if local.len() <= LANES {
                register_outer_input(&mut local, x)
            } else {
                None
            };
            (x.val(), slot)
        });
        if local.len() <= LANES {
            let lift = |(v, i): CtmcInputSlot| match i {
                Some(i) => ql_ad::Dual::<LANES>::variable(v, i),
                None => ql_ad::Dual::<LANES>::from_value(v),
            };
            let law = self.build_law(&inputs, lift)?;
            let mut eng = CtmcSampledHestonEngine::new(&law, lift(inputs.exact_future_var), opt)?;
            let mut total = ql_ad::Dual::<LANES>::from_value(0.);
            eng.first_order_terms(inputs.claim.map(lift), |term, weight| {
                total += term * weight
            })?;
            let out = Self::reconstruct_outer(total.val, &local, &total.d[..local.len()])?;
            return Ok((out, eng.used));
        }
        let mut outer_inputs = Vec::new();
        let mut inner_vars = Vec::new();
        let (val, grads, used) = {
            let _guard = TapeScope::guard();
            let inputs = self.inputs(exact_future_var, claim, |x| {
                if x.has_nonzero_derivative_lanes() {
                    let v = TapeScope::with_active(|t| t.variable(x.val()));
                    outer_inputs.push(x);
                    inner_vars.push(v);
                    v
                } else {
                    TapeVar::from_f64(x.val())
                }
            });
            let law = self.build_law(&inputs, std::convert::identity)?;
            let mut eng = CtmcSampledHestonEngine::new(&law, inputs.exact_future_var, opt)?;
            let mark = TapeScope::with_active(|t| {
                t.set_mark();
                t.mark()
            });
            let mut mark_adj = vec![0.; mark];
            let mut scratch = Vec::new();
            let mut total = 0.;
            // Reverse each frequency to the shared prefix, then reuse the suffix.
            let accumulate = |term: TapeVar<f64>, weight: f64| {
                total += weight * term.val();
                TapeScope::with_active(|tape| {
                    let n = tape.len();
                    if term.idx != CONST_IDX && (term.idx as usize) < n {
                        scratch.resize(n, 0.);
                        scratch.fill(0.);
                        scratch[term.idx as usize] = weight;
                        tape.propagate_to_mark(&mut scratch);
                        for (dst, src) in mark_adj.iter_mut().zip(&scratch) {
                            *dst += *src;
                        }
                    }
                    tape.rewind_to_mark();
                });
            };
            eng.first_order_terms(inputs.claim, accumulate)?;
            TapeScope::with_active(|t| t.propagate_mark_to_start(&mut mark_adj));
            let grads: Vec<_> = inner_vars
                .iter()
                .map(|v| mark_adj[v.idx as usize])
                .collect();
            (total, grads, eng.used)
        };
        Ok((Self::reconstruct_outer(val, &outer_inputs, &grads)?, used))
    }

    fn eval_volatility(
        &self,
        exact_future_var: T,
        mean: T,
        known: T,
        opt: VarianceTransformOptions,
    ) -> Result<(T, T, usize)> {
        let root = ctmc_root(mean)?;
        if mean.val() == 0. {
            return Ok((root, T::zero(), 0));
        }
        let (correction, used) =
            self.evaluate(exact_future_var, CtmcClaim::Volatility { mean, known }, opt)?;
        Ok((root, correction, used))
    }
}
