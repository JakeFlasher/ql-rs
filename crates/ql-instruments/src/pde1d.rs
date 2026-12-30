use crate::options::{
    AmericanOption, BarrierOption, BarrierType, BermudanOption, EuropeanOption, OptionType,
};
use ql_ad::Real;
use serde::{Deserialize, Serialize};
/// Log-spot finite differences with Rannacher startup. When the central
/// stencil would lose monotonicity or the diffusion spans less than one
/// cell, use analytic European and barrier payoffs. Blend over the next
/// factor of two in resolution. Early exercise and at-hit rebates retain
/// the grid, with upwind drift where the central stencil has negative weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fd1dBlackScholesEngine {
    pub grid_points: usize,
    pub time_steps: usize,
}
#[derive(Clone, Copy)]
enum Exercise<'a> {
    European,
    American,
    Bermudan(&'a [f64]),
}

struct FdContract<'a, T> {
    kind: OptionType,
    barrier: Option<(T, BarrierType, T)>,
    grid_anchor: Option<(T, BarrierType)>,
    exercise: Exercise<'a>,
    terminal_rebate: Option<T>,
}
// C² weight on the grid value, from zero at one cell to one at two.
fn grid_weight<T: Real>(scale: T, cell: T) -> T {
    if scale.val() >= 2. * cell.val() {
        return T::one();
    }
    if scale.val() <= cell.val() {
        return T::zero();
    }
    let z = scale / cell - 1.;
    z * z * z * (z * (z * 6. - 15.) + 10.)
}

impl Default for Fd1dBlackScholesEngine {
    fn default() -> Self {
        Self {
            grid_points: 200,
            time_steps: 200,
        }
    }
}
impl Fd1dBlackScholesEngine {
    pub fn new(grid_points: usize, time_steps: usize) -> Self {
        Self {
            grid_points: grid_points.max(40),
            time_steps: time_steps.max(2),
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real>(
        &self,
        spot: T,
        strike: T,
        expiry: T,
        vol: T,
        rate: T,
        dividend: T,
        kind: OptionType,
    ) -> T {
        self.fd(
            [spot, strike, expiry, vol, rate, dividend],
            FdContract {
                kind,
                barrier: None,
                grid_anchor: None,
                exercise: Exercise::European,
                terminal_rebate: None,
            },
        )
    }
    fn fd<T: Real>(&self, terms: [T; 6], contract: FdContract<'_, T>) -> T {
        let [spot, strike, expiry, vol, rate, dividend] = terms;
        let FdContract {
            kind,
            barrier,
            grid_anchor,
            exercise,
            terminal_rebate,
        } = contract;
        if ![spot, strike, expiry, vol, rate, dividend]
            .iter()
            .all(|x| x.all_lanes_finite())
            || spot.val() <= 0.0
            || strike.val() <= 0.0
            || expiry.val() < 0.0
            || vol.val() < 0.0
            || barrier.is_some_and(|(b, _, rb)| {
                !b.all_lanes_finite() || !rb.all_lanes_finite() || b.val() <= 0.0
            })
            || grid_anchor.is_some_and(|(b, _)| !b.all_lanes_finite() || b.val() <= 0.0)
            || terminal_rebate.is_some_and(|tr| !tr.all_lanes_finite())
        {
            return T::from_f64(f64::NAN);
        }
        let events = match exercise {
            Exercise::Bermudan(times) => times,
            _ => &[],
        };
        if events.iter().any(|t| !(0.0..=expiry.val()).contains(t)) {
            return T::from_f64(f64::NAN);
        }
        if expiry.val() == 0.0 {
            return if let Some(tr) = terminal_rebate {
                tr
            } else if kind.is_call() {
                (spot - strike).max_val(T::zero())
            } else {
                (strike - spot).max_val(T::zero())
            };
        }
        if vol.val() == 0. {
            if matches!(exercise, Exercise::American) {
                return crate::deterministic_american_price(
                    spot,
                    strike,
                    rate,
                    dividend,
                    expiry,
                    kind.is_call(),
                );
            }
            let at = |t| {
                ql_vol::black_scholes_price(spot, strike, vol, t, rate, dividend, kind.is_call())
            };
            return events
                .iter()
                .fold(at(expiry), |best, &t| best.max_val(at(T::from_f64(t))));
        }
        let n = self.grid_points.max(40);
        let m = self.time_steps.max(2);
        if n.checked_add(1)
            .is_none_or(|len| std::alloc::Layout::array::<T>(len).is_err())
            || n.checked_mul(m).is_none()
        {
            return T::from_f64(f64::NAN);
        }
        let mut exercise_steps: Vec<_> = events
            .iter()
            .filter(|&&t| t < expiry.val())
            .map(|&t| {
                let time = (expiry.val() - t) / expiry.val();
                (time * m as f64).round().clamp(1., m as f64) as usize
            })
            .collect();
        exercise_steps.sort_unstable();
        exercise_steps.dedup();
        let american = matches!(exercise, Exercise::American) || !exercise_steps.is_empty();
        let bounds_barrier = barrier.map(|(b, t, _)| (b, t)).or(grid_anchor);
        let lower = (strike * 0.01).min_val(spot * 0.1);
        let mut smin = lower.val();
        let mut smax = 4. * spot.val().max(strike.val());
        if let Some((level, bt)) = bounds_barrier {
            let down = matches!(bt, BarrierType::DownAndOut | BarrierType::DownAndIn);
            smin = smin.min(level.val() * if down { 0.5 } else { 0.25 });
            smax = smax.max(level.val() * if down { 4. } else { 2. });
        }
        let mut xmin = smin.ln();
        let dx = (smax.ln() - xmin) / n as f64;
        let sig2 = vol * vol;
        let drift = rate - dividend - sig2 * 0.5;
        let active = american
            && !crate::american::is_european_only(rate.val(), dividend.val(), kind.is_call());
        let weight = if active {
            T::one()
        } else {
            grid_weight(vol * expiry.sqrt(), T::from_f64(dx)) * grid_weight(sig2, drift.abs() * dx)
        };
        let analytic = if weight.val() < 1. {
            let vanilla = ql_vol::black_scholes_price(
                spot,
                strike,
                vol,
                expiry,
                rate,
                dividend,
                kind.is_call(),
            );
            let exact = if let Some((b, _, _)) = barrier {
                let (_, survival, _, out) =
                    crate::equity::single_barrier_split(terms, b, kind.is_call(), vanilla);
                terminal_rebate.map_or(out, |rebate| rebate * (-rate * expiry).exp() * survival)
            } else {
                vanilla
            };
            // Linearity separates the hit payment from the terminal payoff.
            // Only the latter is blended with the closed form.
            if weight.val() == 0.
                && !barrier
                    .is_some_and(|(_, _, rb)| rb.val() != 0. || rb.has_nonzero_derivative_lanes())
            {
                return exact;
            }
            Some((T::one() - weight) * exact)
        } else {
            None
        };
        let terminal = |pay: T| {
            if analytic.is_some() {
                weight * pay
            } else {
                pay
            }
        };
        // Move the grid to the barrier and classify its nodes by integer
        // location. Currency units must not determine which nodes are hit.
        let (xmin_t, barrier_node) = if let Some((level, bt)) = bounds_barrier {
            let down = matches!(bt, BarrierType::DownAndOut | BarrierType::DownAndIn);
            let j = ((level.val().ln() - xmin) / dx).round() as usize;
            let j = if down {
                j.clamp(1, n - 2)
            } else {
                j.clamp(2, n - 1)
            };
            xmin = level.val().ln() - j as f64 * dx;
            (level.ln() - T::from_f64(j as f64 * dx), j)
        } else {
            (lower.ln(), 0)
        };
        // A knockout is a Dirichlet boundary. Restrict both the solve and
        // the interpolation stencil to the surviving side of that boundary.
        let (first, last) = match barrier {
            Some((_, BarrierType::DownAndOut, _)) => (barrier_node, n),
            Some((_, BarrierType::UpAndOut, _)) => (0, barrier_node),
            _ => (0, n),
        };
        let n = last - first;
        let knocked = |j| barrier.is_some() && j == barrier_node;
        let translation = (xmin_t - T::from_f64(xmin)).exp();
        let grid_spot = |j: usize| T::from_f64((xmin + j as f64 * dx).exp()) * translation;
        let payoff = |s: T| {
            let gain = if kind.is_call() {
                s - strike
            } else {
                strike - s
            };
            gain.max_val(T::zero())
        };
        let mut v: Vec<_> = (first..=last)
            .map(|j| {
                if let Some((_, _, rb)) = barrier
                    && knocked(j)
                {
                    rb
                } else if let Some(tr) = terminal_rebate {
                    terminal(tr)
                } else {
                    terminal(payoff(grid_spot(j)))
                }
            })
            .collect();
        let intrinsic = if american { v.clone() } else { Vec::new() };
        let mut rhs = vec![T::zero(); n - 1];
        let mut scratch = vec![T::zero(); n - 1];
        let mut pivots = vec![T::zero(); n - 1];
        let dt = expiry / T::from_f64(m as f64);
        let diff_term = T::from_f64(0.5) * sig2 / T::from_f64(dx * dx);
        let conv_term = drift / T::from_f64(2.0 * dx);
        // Add only enough diffusion to keep both transition rates nonnegative.
        let diffusion = diff_term.max_val(conv_term.abs());
        let aa = diffusion - conv_term;
        let cc = diffusion + conv_term;
        let bb = -(aa + cc) - rate;
        // The backward Euler half steps and Crank-Nicolson full steps
        // have the same implicit matrix. Factor it once.
        let half = dt * 0.5;
        let lower_step = -half * aa;
        let diag_step = T::one() - half * bb;
        let upper_step = -half * cc;
        pivots[0] = diag_step;
        for i in 1..n - 1 {
            scratch[i - 1] = upper_step / pivots[i - 1];
            pivots[i] = diag_step - lower_step * scratch[i - 1];
        }
        let mut tau = T::zero();
        for step in 0..=m {
            let (h, ex) = if step < 2 {
                (half, T::zero())
            } else {
                (dt, half)
            };
            for j in 1..n {
                rhs[j - 1] = v[j] + ex * (aa * v[j - 1] + bb * v[j] + cc * v[j + 1]);
            }
            let tnew = (tau + h).min_val(expiry);
            let df_r = (-rate * tnew).exp();
            let df_q = (-dividend * tnew).exp();
            let step_american = matches!(exercise, Exercise::American)
                || exercise_steps.binary_search(&step).is_ok();
            let boundary = |j: usize| {
                if let Some((_, _, rb)) = barrier
                    && knocked(first + j)
                {
                    return rb;
                }
                if let Some(tr) = terminal_rebate {
                    return terminal(tr * df_r);
                }
                let s = grid_spot(first + j);
                let gain = (s * df_q - strike * df_r) * if kind.is_call() { 1. } else { -1. };
                let continuation = terminal(gain.max_val(T::zero()));
                if step_american {
                    continuation.max_val(intrinsic[j])
                } else {
                    continuation
                }
            };
            v[0] = boundary(0);
            v[n] = boundary(n);
            rhs[0] -= lower_step * v[0];
            rhs[n - 2] -= upper_step * v[n];
            rhs[0] /= pivots[0];
            for i in 1..n - 1 {
                rhs[i] = (rhs[i] - lower_step * rhs[i - 1]) / pivots[i];
            }
            for i in (0..n - 2).rev() {
                let correction = scratch[i] * rhs[i + 1];
                rhs[i] -= correction;
            }
            v[1..n].copy_from_slice(&rhs);
            if step_american {
                for (j, vj) in v.iter_mut().enumerate().take(n).skip(1) {
                    *vj = (*vj).max_val(intrinsic[j]);
                }
            }
            tau = tnew;
        }
        let x = spot.ln();
        let z = ((x.val() - xmin) / dx).clamp((first + 1) as f64, (last - 1) as f64);
        let i = z.floor() as usize;
        if !(first + 1..last).contains(&i) {
            return T::from_f64(f64::NAN);
        }
        let xm = xmin_t + T::from_f64((i - 1) as f64 * dx);
        let x0 = xmin_t + T::from_f64(i as f64 * dx);
        let xp = xmin_t + T::from_f64((i + 1) as f64 * dx);
        let lm = (x - x0) * (x - xp) / T::from_f64(2.0 * dx * dx);
        let l0 = -(x - xm) * (x - xp) / T::from_f64(dx * dx);
        let lp = (x - xm) * (x - x0) / T::from_f64(2.0 * dx * dx);
        let i = i - first;
        let price = lm * v[i - 1] + l0 * v[i] + lp * v[i + 1];
        let price = analytic.map_or(price, |exact| price + exact);
        // Interpolation in log spot need not preserve the exercise bound.
        if matches!(exercise, Exercise::American) || events.contains(&0.) {
            price.max_val(payoff(spot))
        } else {
            price
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn price_barrier<T: Real>(
        &self,
        spot: T,
        strike: T,
        barrier: T,
        expiry: T,
        vol: T,
        rate: T,
        kind: OptionType,
        bt: BarrierType,
    ) -> T {
        self.price_barrier_with_rebate_dividend(
            [spot, strike, expiry, vol, rate, T::zero()],
            barrier,
            kind,
            bt,
            T::zero(),
        )
    }

    fn price_barrier_with_rebate_dividend<T: Real>(
        &self,
        terms: [T; 6],
        barrier: T,
        kind: OptionType,
        bt: BarrierType,
        rebate: T,
    ) -> T {
        let [spot, strike, expiry, vol, rate, dividend] = terms;
        if ![spot, strike, expiry, vol, rate, dividend, barrier, rebate]
            .iter()
            .all(|x| x.all_lanes_finite())
            || spot.val() <= 0.0
            || strike.val() <= 0.0
            || barrier.val() <= 0.0
            || expiry.val() < 0.0
            || vol.val() < 0.0
        {
            return T::from_f64(f64::NAN);
        }
        let up = matches!(bt, BarrierType::UpAndOut | BarrierType::UpAndIn);
        let knock_in = matches!(bt, BarrierType::UpAndIn | BarrierType::DownAndIn);
        let breached = |s: f64| {
            if up {
                s >= barrier.val()
            } else {
                s <= barrier.val()
            }
        };
        let vanilla = || self.price(spot, strike, expiry, vol, rate, dividend, kind);
        if breached(spot.val()) {
            return if knock_in { vanilla() } else { rebate };
        }
        if expiry.val() == 0. || vol.val() == 0. {
            let drift = rate - dividend;
            let log_move = if (barrier.val() - spot.val()).abs() < 0.5 * spot.val() {
                ((barrier - spot) / spot).ln_1p()
            } else {
                barrier.ln() - spot.ln()
            };
            let travel = drift.val() * expiry.val();
            let hit = if up {
                travel >= log_move.val()
            } else {
                travel <= log_move.val()
            };
            return if hit == knock_in {
                vanilla()
            } else if hit {
                rebate * (-rate * (log_move / drift)).exp()
            } else {
                rebate * (-rate * expiry).exp()
            };
        }
        let out_bt = if up {
            BarrierType::UpAndOut
        } else {
            BarrierType::DownAndOut
        };
        if knock_in {
            let vanilla = self.fd(
                [spot, strike, expiry, vol, rate, dividend],
                FdContract {
                    kind,
                    barrier: None,
                    grid_anchor: Some((barrier, bt)),
                    exercise: Exercise::European,
                    terminal_rebate: None,
                },
            );
            let out_no_rebate = self.fd(
                [spot, strike, expiry, vol, rate, dividend],
                FdContract {
                    kind,
                    barrier: Some((barrier, out_bt, T::zero())),
                    grid_anchor: Some((barrier, out_bt)),
                    exercise: Exercise::European,
                    terminal_rebate: None,
                },
            );
            // With zero rebate and no active rebate derivative lanes, knock-in
            // equals vanilla minus knock-out; solve the survival rebate PDE only
            // when a rebate contribution is present.
            let rebate_survival = if rebate.val() == 0.0 && !rebate.has_nonzero_derivative_lanes() {
                T::zero()
            } else {
                self.fd(
                    [spot, strike, expiry, vol, rate, dividend],
                    FdContract {
                        kind,
                        barrier: Some((barrier, out_bt, T::zero())),
                        grid_anchor: Some((barrier, out_bt)),
                        exercise: Exercise::European,
                        terminal_rebate: Some(rebate),
                    },
                )
            };
            vanilla - out_no_rebate + rebate_survival
        } else {
            self.fd(
                [spot, strike, expiry, vol, rate, dividend],
                FdContract {
                    kind,
                    barrier: Some((barrier, bt, rebate)),
                    grid_anchor: Some((barrier, bt)),
                    exercise: Exercise::European,
                    terminal_rebate: None,
                },
            )
        }
    }
    pub fn price_european<T: Real>(&self, o: &EuropeanOption) -> T {
        // `EuropeanOption` is parameterized by a *forward* and a discount
        // factor (the same convention as Black--76), whereas `price` solves
        // the spot Black--Scholes PDE.  Run the PDE in the zero-rate forward
        // measure and apply the supplied discount factor once.  Passing the
        // forward straight through without this factor returned an
        // undiscounted value and silently disagreed with `EuropeanOption::price`.
        T::from_f64(o.discount)
            * self.price(
                T::from_f64(o.forward),
                T::from_f64(o.strike),
                T::from_f64(o.expiry),
                T::from_f64(o.volatility),
                T::zero(),
                T::zero(),
                o.option_type,
            )
    }
    pub fn price_american<T: Real>(&self, o: &AmericanOption) -> T {
        self.price_american_with_dividend(o, T::zero())
    }

    pub fn price_american_with_dividend<T: Real>(&self, o: &AmericanOption, dividend: T) -> T {
        self.fd(
            [
                T::from_f64(o.spot),
                T::from_f64(o.strike),
                T::from_f64(o.expiry),
                T::from_f64(o.volatility),
                T::from_f64(o.rate),
                dividend,
            ],
            FdContract {
                kind: o.option_type,
                barrier: None,
                grid_anchor: None,
                exercise: Exercise::American,
                terminal_rebate: None,
            },
        )
    }
    pub fn price_american_ad<T: Real>(
        &self,
        spot: T,
        strike: T,
        expiry: T,
        vol: T,
        rate: T,
        kind: OptionType,
    ) -> T {
        self.fd(
            [spot, strike, expiry, vol, rate, T::zero()],
            FdContract {
                kind,
                barrier: None,
                grid_anchor: None,
                exercise: Exercise::American,
                terminal_rebate: None,
            },
        )
    }
    pub fn price_barrier_option<T: Real>(&self, o: &crate::options::BarrierOption) -> T {
        self.price_barrier_option_with_dividend(o, T::zero())
    }

    pub fn price_barrier_option_with_dividend<T: Real>(&self, o: &BarrierOption, dividend: T) -> T {
        self.price_barrier_with_rebate_dividend(
            [
                T::from_f64(o.underlying),
                T::from_f64(o.strike),
                T::from_f64(o.expiry),
                T::from_f64(o.volatility),
                T::from_f64(o.rate),
                dividend,
            ],
            T::from_f64(o.barrier),
            o.option_type,
            o.barrier_type,
            T::from_f64(o.rebate),
        )
    }

    pub fn price_bermudan<T: Real>(&self, o: &BermudanOption) -> T {
        self.fd(
            [
                T::from_f64(o.spot),
                T::from_f64(o.strike),
                T::from_f64(o.expiry),
                T::from_f64(o.volatility),
                T::from_f64(o.rate),
                T::from_f64(o.dividend_yield),
            ],
            FdContract {
                kind: o.option_type,
                barrier: None,
                grid_anchor: None,
                exercise: Exercise::Bermudan(&o.exercise_times),
                terminal_rebate: None,
            },
        )
    }
}
