use crate::options::{
    AmericanOption, BarrierOption, BarrierType, BermudanOption, EuropeanOption, OptionType,
};
use ql_ad::Real;
use serde::{Deserialize, Serialize};
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fd1dBlackScholesEngine {
    pub grid_points: usize,
    pub time_steps: usize,
}
struct FdContract<'a, T> {
    kind: OptionType,
    barrier: Option<(T, BarrierType, T)>,
    grid_anchor: Option<(T, BarrierType)>,
    american: bool,
    terminal_rebate: Option<T>,
    exercise_steps: Option<&'a [usize]>,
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
                american: false,
                terminal_rebate: None,
                exercise_steps: None,
            },
        )
    }
    fn fd<T: Real>(&self, terms: [T; 6], contract: FdContract<'_, T>) -> T {
        let [spot, strike, expiry, vol, rate, dividend] = terms;
        let FdContract {
            kind,
            barrier,
            grid_anchor,
            american,
            terminal_rebate,
            exercise_steps,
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
        if let Some((b, bt, rb)) = barrier {
            let eps = 1e-12 * b.val().abs().max(1.0);
            let spot_knocked = (matches!(bt, BarrierType::UpAndOut) && spot.val() >= b.val() - eps)
                || (matches!(bt, BarrierType::DownAndOut) && spot.val() <= b.val() + eps);
            if spot_knocked {
                return rb;
            }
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
        let n = self.grid_points.max(40);
        let m = self.time_steps.max(2);
        let s0 = spot.val().max(1e-8);
        let k = strike.val().max(1e-8);
        let bounds_barrier = barrier.map(|(b, t, _)| (b, t)).or(grid_anchor);
        let smin = (k * 0.01)
            .min(s0 * 0.1)
            .min(bounds_barrier.map_or(f64::INFINITY, |(b, t)| {
                if matches!(t, BarrierType::DownAndOut | BarrierType::DownAndIn) {
                    0.5 * b.val()
                } else {
                    0.25 * b.val()
                }
            }))
            .max(1e-8);
        let smax = (4.0 * s0).max(4.0 * k).max(
            bounds_barrier
                .map(|(b, t)| {
                    if matches!(t, BarrierType::UpAndOut | BarrierType::UpAndIn) {
                        2.0 * b.val()
                    } else {
                        4.0 * b.val()
                    }
                })
                .unwrap_or(0.0),
        );
        let mut xmin = smin.ln();
        let dx = (smax.ln() - xmin) / n as f64;
        // Translate the log grid so a monitored barrier is represented by an
        // exact node rather than an O(dx) quantized level.
        let xmin_t = if let Some((barrier_level, bt, _)) = barrier {
            let mut j = ((barrier_level.val().ln() - xmin) / dx).round();
            if matches!(bt, BarrierType::DownAndOut | BarrierType::DownAndIn) {
                j = j.clamp(1.0, (n - 2) as f64);
            } else {
                j = j.clamp(2.0, (n - 1) as f64);
            }
            xmin = barrier_level.val().ln() - j * dx;
            barrier_level.ln() - T::from_f64(j * dx)
        } else if let Some((anchor, bt)) = grid_anchor {
            let mut j = ((anchor.val().ln() - xmin) / dx).round();
            if matches!(bt, BarrierType::DownAndOut | BarrierType::DownAndIn) {
                j = j.clamp(1.0, (n - 2) as f64);
            } else {
                j = j.clamp(2.0, (n - 1) as f64);
            }
            xmin = anchor.val().ln() - j * dx;
            anchor.ln() - T::from_f64(j * dx)
        } else {
            let lower = (strike.max_val(T::from_f64(1e-8)) * 0.01)
                .min_val(spot.max_val(T::from_f64(1e-8)) * 0.1)
                .max_val(T::from_f64(1e-8));
            lower.ln()
        };
        let translation = (xmin_t - T::from_f64(xmin)).exp();
        let smin_actual = xmin.exp();
        let smax_actual = (xmin + n as f64 * dx).exp();
        let grid_spots: Vec<T> = (0..=n)
            .map(|j| T::from_f64((xmin + j as f64 * dx).exp()) * translation)
            .collect();
        let knocked: Vec<bool> = grid_spots
            .iter()
            .map(|&sj| {
                barrier.is_some_and(|(b, bt, _)| {
                    let eps = 1e-12 * b.val().abs().max(1.0);
                    (matches!(bt, BarrierType::UpAndOut) && sj.val() >= b.val() - eps)
                        || (matches!(bt, BarrierType::DownAndOut) && sj.val() <= b.val() + eps)
                })
            })
            .collect();
        let intrinsic: Vec<T> = if american {
            grid_spots
                .iter()
                .map(|&sj| {
                    if kind.is_call() {
                        (sj - strike).max_val(T::zero())
                    } else {
                        (strike - sj).max_val(T::zero())
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut v = vec![T::zero(); n + 1];
        for (j, vj) in v.iter_mut().enumerate() {
            let sj = grid_spots[j];
            *vj = if let Some(tr) = terminal_rebate
                && !knocked[j]
            {
                tr
            } else if kind.is_call() {
                (sj - strike).max_val(T::zero())
            } else {
                (strike - sj).max_val(T::zero())
            };
            if knocked[j] {
                let rb = barrier.map(|(_, _, rb)| rb).unwrap_or_else(T::zero);
                *vj = rb;
            }
        }
        let mut lower = vec![T::zero(); n - 1];
        let mut diag = vec![T::zero(); n - 1];
        let mut upper = vec![T::zero(); n - 1];
        let mut rhs = vec![T::zero(); n - 1];
        let mut out = vec![T::zero(); n - 1];
        let mut scratch = vec![T::zero(); n - 1];
        let mut pivots = vec![T::zero(); n - 1];
        let mut old = vec![T::zero(); n + 1];
        let dt = expiry / T::from_f64(m as f64);
        let sig2 = vol * vol;
        let drift = rate - dividend - T::from_f64(0.5) * sig2;
        let diff_term = T::from_f64(0.5) * sig2 / T::from_f64(dx * dx);
        let conv_term = drift / T::from_f64(2.0 * dx);
        let aa = diff_term - conv_term;
        let cc = diff_term + conv_term;
        let bb = -(aa + cc) - rate;
        let mut tau = T::zero();
        for step in 0..=m {
            let (h, theta) = if step < 2 {
                (dt * 0.5, T::one())
            } else {
                (dt, T::from_f64(0.5))
            };
            old.copy_from_slice(&v);
            let th = theta * h;
            let ex = (T::one() - theta) * h;
            let lower_step = -th * aa;
            let diag_step = T::one() - th * bb;
            let upper_step = -th * cc;
            if step == 0 {
                lower.fill(lower_step);
                diag.fill(diag_step);
                upper.fill(upper_step);
                if barrier.is_some() {
                    for j in 1..n {
                        if knocked[j] {
                            lower[j - 1] = T::zero();
                            diag[j - 1] = T::one();
                            upper[j - 1] = T::zero();
                        }
                    }
                }
            }
            for j in 1..n {
                rhs[j - 1] = old[j] + ex * (aa * old[j - 1] + bb * old[j] + cc * old[j + 1]);
            }
            let tnew = (tau + h).min_val(expiry);
            let df_r = (-rate * tnew).exp();
            let df_q = (-dividend * tnew).exp();
            // At the lower spot boundary an American put is exercised
            // immediately, hence its exact asymptotic value is K-S (not the
            // discounted European K e^{-r tau}-S e^{-q tau}).  Using the
            // European boundary here suppresses early exercise near S=0 and
            // biases the American price/delta on coarse grids.
            let rebate_or = |is_high: bool, fallback: &dyn Fn() -> T| {
                if let Some((b, bt, rb)) = barrier {
                    let eps = 1e-12 * b.val().abs().max(1.0);
                    let knocked_out = if is_high {
                        matches!(bt, BarrierType::UpAndOut) && smax_actual >= b.val() - eps
                    } else {
                        matches!(bt, BarrierType::DownAndOut) && smin_actual <= b.val() + eps
                    };
                    if knocked_out {
                        rb
                    } else if let Some(tr) = terminal_rebate {
                        tr * df_r
                    } else {
                        fallback()
                    }
                } else if let Some(tr) = terminal_rebate {
                    tr * df_r
                } else {
                    fallback()
                }
            };
            let step_american =
                american && exercise_steps.is_none_or(|steps| steps.binary_search(&step).is_ok());
            let (lowb, highb) = if kind.is_call() {
                let callb = rebate_or(true, &|| {
                    (T::from_f64(smax_actual) * translation * df_q - strike * df_r)
                        .max_val(T::zero())
                });
                (rebate_or(false, &|| T::zero()), callb)
            } else {
                let putb = if step_american {
                    rebate_or(false, &|| {
                        (strike - T::from_f64(smin_actual) * translation).max_val(T::zero())
                    })
                } else {
                    rebate_or(false, &|| {
                        (strike * df_r - T::from_f64(smin_actual) * translation * df_q)
                            .max_val(T::zero())
                    })
                };
                (putb, rebate_or(true, &|| T::zero()))
            };
            rhs[0] -= lower_step * lowb;
            rhs[n - 2] -= upper_step * highb;
            if let Some((_, _, rb)) = barrier {
                for j in 1..n {
                    if knocked[j] {
                        rhs[j - 1] = rb;
                    }
                }
            }
            // BE half steps and CN full steps have the same theta*h and
            // knockout mask. Factor once; keep the same Thomas arithmetic.
            if step == 0 {
                pivots[0] = diag[0];
                scratch[0] = upper[0] / pivots[0];
                for i in 1..n - 1 {
                    pivots[i] = diag[i] - lower[i - 1] * scratch[i - 1];
                    scratch[i] = if i + 1 < n - 1 {
                        upper[i] / pivots[i]
                    } else {
                        T::zero()
                    };
                }
            }
            out[0] = rhs[0] / pivots[0];
            for i in 1..n - 1 {
                out[i] = (rhs[i] - lower[i - 1] * out[i - 1]) / pivots[i];
            }
            for i in (0..n - 2).rev() {
                let correction = scratch[i] * out[i + 1];
                out[i] -= correction;
            }
            v[1..n].copy_from_slice(&out);
            v[0] = lowb;
            v[n] = highb;
            if step_american {
                for (j, vj) in v.iter_mut().enumerate().take(n).skip(1) {
                    *vj = (*vj).max_val(intrinsic[j]);
                }
            }
            if let Some((_b, bt, rb)) = barrier
                && matches!(bt, BarrierType::UpAndOut | BarrierType::DownAndOut)
            {
                for (j, vj) in v.iter_mut().enumerate() {
                    if knocked[j] {
                        *vj = rb;
                    }
                }
            }
            tau = tnew;
        }
        let x = spot.ln();
        let z = ((x.val() - xmin) / dx).clamp(1.0, n as f64 - 1.0);
        let i = z.floor() as usize;
        if !(1..n).contains(&i) {
            return T::from_f64(f64::NAN);
        }
        let xm = xmin_t + T::from_f64((i - 1) as f64 * dx);
        let x0 = xmin_t + T::from_f64(i as f64 * dx);
        let xp = xmin_t + T::from_f64((i + 1) as f64 * dx);
        let lm = (x - x0) * (x - xp) / T::from_f64(2.0 * dx * dx);
        let l0 = -(x - xm) * (x - xp) / T::from_f64(dx * dx);
        let lp = (x - xm) * (x - x0) / T::from_f64(2.0 * dx * dx);
        lm * v[i - 1] + l0 * v[i] + lp * v[i + 1]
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
        self.price_barrier_with_rebate(
            [spot, strike, expiry, vol, rate],
            barrier,
            kind,
            bt,
            T::zero(),
        )
    }
    fn price_barrier_with_rebate<T: Real>(
        &self,
        terms: [T; 5],
        barrier: T,
        kind: OptionType,
        bt: BarrierType,
        rebate: T,
    ) -> T {
        let [spot, strike, expiry, vol, rate] = terms;
        self.price_barrier_with_rebate_dividend(
            [spot, strike, expiry, vol, rate, T::zero()],
            barrier,
            kind,
            bt,
            rebate,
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
        let eps = 1e-12 * barrier.val().abs().max(1.0);
        let breached = match bt {
            BarrierType::UpAndOut | BarrierType::UpAndIn => spot.val() >= barrier.val() - eps,
            BarrierType::DownAndOut | BarrierType::DownAndIn => spot.val() <= barrier.val() + eps,
        };
        if breached {
            return if matches!(bt, BarrierType::UpAndOut | BarrierType::DownAndOut) {
                rebate
            } else {
                self.price(spot, strike, expiry, vol, rate, dividend, kind)
            };
        }
        let out_bt = if matches!(bt, BarrierType::UpAndIn | BarrierType::UpAndOut) {
            BarrierType::UpAndOut
        } else {
            BarrierType::DownAndOut
        };
        if matches!(bt, BarrierType::UpAndIn | BarrierType::DownAndIn) {
            let vanilla = self.fd(
                [spot, strike, expiry, vol, rate, dividend],
                FdContract {
                    kind,
                    barrier: None,
                    grid_anchor: Some((barrier, bt)),
                    american: false,
                    terminal_rebate: None,
                    exercise_steps: None,
                },
            );
            let out_no_rebate = self.fd(
                [spot, strike, expiry, vol, rate, dividend],
                FdContract {
                    kind,
                    barrier: Some((barrier, out_bt, T::zero())),
                    grid_anchor: Some((barrier, out_bt)),
                    american: false,
                    terminal_rebate: None,
                    exercise_steps: None,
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
                        american: false,
                        terminal_rebate: Some(rebate),
                        exercise_steps: None,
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
                    american: false,
                    terminal_rebate: None,
                    exercise_steps: None,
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
        self.fd(
            [
                T::from_f64(o.spot),
                T::from_f64(o.strike),
                T::from_f64(o.expiry),
                T::from_f64(o.volatility),
                T::from_f64(o.rate),
                T::zero(),
            ],
            FdContract {
                kind: o.option_type,
                barrier: None,
                grid_anchor: None,
                american: true,
                terminal_rebate: None,
                exercise_steps: None,
            },
        )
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
                american: true,
                terminal_rebate: None,
                exercise_steps: None,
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
                american: true,
                terminal_rebate: None,
                exercise_steps: None,
            },
        )
    }
    pub fn price_barrier_option<T: Real>(&self, o: &crate::options::BarrierOption) -> T {
        self.price_barrier_with_rebate(
            [
                T::from_f64(o.underlying),
                T::from_f64(o.strike),
                T::from_f64(o.expiry),
                T::from_f64(o.volatility),
                T::from_f64(o.rate),
            ],
            T::from_f64(o.barrier),
            o.option_type,
            o.barrier_type,
            T::from_f64(o.rebate),
        )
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
        if o.exercise_times.is_empty() {
            return self.price(
                T::from_f64(o.spot),
                T::from_f64(o.strike),
                T::from_f64(o.expiry),
                T::from_f64(o.volatility),
                T::from_f64(o.rate),
                T::from_f64(o.dividend_yield),
                o.option_type,
            );
        }
        let m = self.time_steps.max(2);
        let expiry = o.expiry.max(0.0);
        let mut steps = Vec::new();
        for t in o.exercise_times.iter().copied() {
            let tau = (expiry - t.clamp(0.0, expiry)).max(0.0);
            if expiry > 1e-14 && tau > 1e-12 {
                let idx = ((tau / expiry) * m as f64).round().clamp(1.0, m as f64) as usize;
                if !steps.contains(&idx) {
                    steps.push(idx);
                }
            }
        }
        steps.sort_unstable();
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
                american: true,
                terminal_rebate: None,
                exercise_steps: Some(&steps),
            },
        )
    }
}
