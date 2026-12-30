use ql_ad::{Real, try_ift_lift_1d};
use ql_math::brent_solve;
use ql_math::ou_moments::{decay_ratio, mean_reverting_average, mean_reverting_weights};
use ql_math::sample_moments::AntitheticMean;
use ql_math::scaled_math::{crr_probability, forward_log_ratio, log_ratio};
use ql_models::HestonParams;
use ql_vol::{bachelier_price, black_scholes_price, black76_with_difference};

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DiscreteDividend<T: Real = f64> {
    pub time: f64,
    pub cash: T,
    pub proportional: T,
}
/// Bos–Vandermark near/far approximation for affine dividends. At each
/// ex-date apply the proportional reduction before subtracting cash.
/// Events at the same time retain their input order.
#[allow(clippy::too_many_arguments)]
pub fn price_european_discrete_dividends_bv<T: Real>(
    spot: T,
    strike: T,
    vol: T,
    rate: T,
    div: T,
    expiry: T,
    dividends: &[DiscreteDividend<T>],
    is_call: bool,
) -> T {
    let mut prop = T::one();
    let mut ds = T::zero();
    let mut dk = T::zero();
    let mut events: Vec<_> = dividends
        .iter()
        .filter(|d| d.time > 0. && d.time <= expiry.val())
        .collect();
    events.sort_by(|a, b| a.time.total_cmp(&b.time));
    for d in events {
        let factor = T::one() - d.proportional;
        prop *= factor;
        ds *= factor;
        dk *= factor;
        if d.cash.val() != 0. || d.cash.has_nonzero_derivative_lanes() {
            let time = T::from_f64(d.time);
            let remaining = expiry - time;
            let carry = rate - div;
            ds += d.cash * (remaining / expiry) * (-carry * time).exp();
            dk += d.cash * (time / expiry) * (carry * remaining).exp();
        }
    }
    black_scholes_price(
        spot * prop - ds,
        strike + dk,
        vol,
        expiry,
        rate,
        div,
        is_call,
    )
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TimerOptionSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub rate: T,
    pub div_yield: T,
    pub variance_budget: T,
    pub is_call: bool,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TimerOptionValuation<T: Real> {
    pub npv: T,
    pub effective_expiry: T,
    pub variance_budget: T,
}

fn timer_budget<T: Real>(budget: T) -> T {
    if budget.val() >= 0. {
        budget
    } else {
        T::from_f64(1e-14)
    }
}

fn never_hits<T: Real>(h: &HestonParams<T>, budget: T) -> bool {
    (h.v0.val() == 0. && (h.kappa.val() == 0. || h.theta.val() == 0.))
        || (h.theta.val() == 0.
            && h.sigma_v.val() == 0.
            && h.kappa.val() > 0.
            && h.kappa.val().mul_add(budget.val(), -h.v0.val()) >= 0.)
}

fn timer_limit<T: Real>(
    s: &TimerOptionSpec<T>,
    h: &HestonParams<T>,
) -> Option<TimerOptionValuation<T>> {
    if s.variance_budget.val() == 0. {
        let d = s.spot - s.strike;
        return Some(TimerOptionValuation {
            npv: (if s.is_call { d } else { -d }).max_val(T::zero()),
            effective_expiry: T::zero(),
            variance_budget: T::zero(),
        });
    }
    if s.variance_budget.val() > 0. && never_hits(h, s.variance_budget) {
        return Some(TimerOptionValuation {
            npv: T::zero(),
            effective_expiry: T::from_f64(f64::INFINITY),
            variance_budget: s.variance_budget,
        });
    }
    None
}

fn expected_variance<T: Real>(h: &HestonParams<T>, t: T) -> T {
    let u = h.kappa.val() * t.val();
    if u > 1500. {
        h.theta
    } else if u > 0.5 {
        h.theta + (h.v0 - h.theta) * (-h.kappa * t).exp()
    } else {
        h.v0 - (h.theta - h.v0) * (-h.kappa * t).exp_m1()
    }
}

// Solve the deterministic variance clock (Li and Mercurio, eq. 18).
// Its slope is the expected instantaneous variance at the stopping time.
fn timer_clock<T: Real>(h: &HestonParams<T>, b: T) -> Result<T, &'static str> {
    let (k, v, theta) = (h.kappa.val(), h.v0.val(), h.theta.val());
    let root = if k == 0. || v == theta {
        b.val() / v
    } else if theta == 0. {
        let residual = (-k).mul_add(b.val(), v);
        if residual <= 0. {
            return Err("unreachable timer clock");
        }
        if residual < 0.5 * v {
            log_ratio(v, residual) / k
        } else if k * b.val() <= f64::EPSILON * v {
            b.val() / v
        } else {
            -(-k * b.val() / v).ln_1p() / k
        }
    } else {
        // For zero initial variance x−1+exp(−x) >= x²/(x+2).
        let d = b.val() / theta;
        let upper = d + (2. * d).sqrt() / k.sqrt();
        let hi = (b.val() / v.min(theta)).min(upper).next_up().min(f64::MAX);
        brent_solve(
            |t| {
                let x = k * t;
                let average = if x == 0. {
                    v
                } else if v < 0.125 * theta && x < 0.25 {
                    mean_reverting_average(v, theta, x)
                } else {
                    (v - theta).mul_add(-(-x).exp_m1() / x, theta)
                };
                (average * t - b.val()).min(f64::MAX)
            },
            0.,
            hi,
            f64::from_bits(1),
            256,
        )
        .map_err(|_| "unconverged timer clock")?
    };
    let t = T::from_f64(root);
    if ![h.kappa, h.v0, h.theta, b]
        .iter()
        .any(Real::has_nonzero_derivative_lanes)
    {
        return Ok(t);
    }
    let slope = expected_variance(h, t);
    let curvature = k * (-k * root).exp() * (theta - v);
    try_ift_lift_1d(
        root,
        |t| mean_reverting_average(h.v0, h.theta, h.kappa * t) * t - b,
        slope,
        curvature,
    )
    .map_err(|_| "unrepresentable timer clock risk")
}

// On the timer clock the total variance is already known. Using unit time
// avoids dividing the volatility by a very short stopping time.
fn timer_black<T: Real>(s: &TimerOptionSpec<T>, t: T, budget: T) -> T {
    black_scholes_price(
        s.spot,
        s.strike,
        budget.sqrt(),
        T::one(),
        s.rate * t,
        s.div_yield * t,
        s.is_call,
    )
}

// Calendar-time curvature of Black at fixed total variance.
fn timer_time_curvature<T: Real>(s: &TimerOptionSpec<T>, t: T, b: T) -> T {
    let omega = if s.is_call { 1. } else { -1. };
    let spot_df = s.spot * (-s.div_yield * t).exp();
    let strike_df = s.strike * (-s.rate * t).exp();
    let carry = s.rate - s.div_yield;
    let sqrt_b = b.sqrt();
    let d1 = forward_log_ratio(s.spot, s.strike, carry * t) / sqrt_b + sqrt_b * 0.5;
    spot_df * s.div_yield * s.div_yield * omega * (d1 * omega).norm_cdf()
        - strike_df * s.rate * s.rate * omega * ((d1 - sqrt_b) * omega).norm_cdf()
        + carry * carry * spot_df * d1.norm_pdf() / sqrt_b
}

fn timer_analytic_at<T: Real>(
    s: &TimerOptionSpec<T>,
    h: &HestonParams<T>,
    b: T,
    t: T,
) -> TimerOptionValuation<T> {
    // At the clock root (E[V_t] - v0)/kappa + B - theta*t = 0.
    let mut npv = timer_black(s, t, b);
    if h.sigma_v.val() != 0. || h.sigma_v.has_nonzero_derivative_lanes() {
        let vend = expected_variance(h, t);
        let d2 = timer_time_curvature(s, t, b);
        let k_eff = h.kappa.max_val(T::from_f64(1e-4));
        let weighted = (((d2 * (b * 0.5)) * h.sigma_v) / k_eff) / vend;
        npv += ((weighted * h.sigma_v) / k_eff) / vend;
    }
    TimerOptionValuation {
        npv: npv.max_val(T::zero()),
        effective_expiry: t,
        variance_budget: b,
    }
}

/// Perpetual timer approximation. A zero budget settles immediately.
/// An unreachable deterministic target has zero payment and infinite
/// exercise time. At either boundary the time and price sensitivity to
/// the budget are held fixed.
pub fn price_timer_option_analytic<T: Real>(
    s: &TimerOptionSpec<T>,
    h: &HestonParams<T>,
) -> TimerOptionValuation<T> {
    if let Some(value) = timer_limit(s, h) {
        return value;
    }
    let b = timer_budget(s.variance_budget);
    let t = timer_clock(h, b).unwrap_or_else(|_| b / h.theta.max_val(T::from_f64(1e-12)));
    timer_analytic_at(s, h, b, t)
}

/// Match the conditional CIR moments before truncating negative variance
/// and use the integrated conditional mean for the exercise clock. The
/// Philox coordinates are (pair,step), with an unpaired final path if odd.
/// Zero and unreachable deterministic budgets follow [`price_timer_option_analytic`].
/// A stochastic path still open after 2.5 mean-clock horizons settles then.
pub fn price_timer_option_heston_mc_ad<T: Real>(
    s: &TimerOptionSpec<T>,
    h: &HestonParams<T>,
    n_steps: usize,
    n_paths: usize,
    seed: u64,
) -> TimerOptionValuation<T> {
    if let Some(value) = timer_limit(s, h) {
        return value;
    }
    let b = timer_budget(s.variance_budget);
    let t = timer_clock(h, b).unwrap_or_else(|_| b / h.theta.max_val(T::from_f64(1e-12)));
    let steps = n_steps.max(8);
    let paths = n_paths.max(2);
    let dt = t * (2.5 / steps as f64);
    let x = h.kappa * dt;
    let (a, c) = mean_reverting_weights(x);
    let decay = (-x).exp();
    let rise = -(-x).exp_m1();
    let deterministic = h.sigma_v.val() == 0. && !h.sigma_v.has_nonzero_derivative_lanes();
    let rho_comp = (T::one() - h.rho * h.rho).max_val(T::zero()).sqrt();
    let rng = ql_mc::PhiloxRng::new(seed);
    let mut value = AntitheticMean::new(false);
    let mut times = AntitheticMean::new(false);
    for pair in 0..paths.div_ceil(2) {
        let count = (paths - 2 * pair).min(2);
        let mut log_moves = [T::zero(); 2];
        let mut levels = [h.v0; 2];
        let mut accrued = [T::zero(); 2];
        let mut dates = [T::zero(); 2];
        let mut live = count;
        let mut hit_already = [false; 2];
        for step in 0..steps {
            let q = rng.normal4(pair as u64, step as u32);
            let stock = h.rho * q[0] + rho_comp * q[1];
            for j in 0..count {
                if hit_already[j] {
                    continue;
                }
                let sign = if j == 0 { 1. } else { -1. };
                let vp = if levels[j].val() > 0. {
                    levels[j]
                } else {
                    T::zero()
                };
                let average = if a.val() < 0.5 {
                    (vp - h.theta).mul_add(a, h.theta)
                } else {
                    (h.theta - vp).mul_add(c, vp)
                };
                let variance_step = average * dt;
                let remaining = b - accrued[j];
                let hit = variance_step.val() >= remaining.val();
                let elapsed = if !hit {
                    dt
                } else if deterministic {
                    t - dates[j]
                } else {
                    let current = HestonParams { v0: vp, ..*h };
                    timer_clock(&current, remaining)
                        .unwrap_or_else(|_| dt * (remaining / variance_step))
                        .min_val(dt)
                };
                let variance = if hit { remaining } else { variance_step };
                let shock = if variance.val() > 0. {
                    variance.sqrt()
                } else {
                    T::zero()
                };
                log_moves[j] +=
                    (s.rate - s.div_yield) * elapsed - variance * 0.5 + shock * (stock * sign);
                dates[j] += elapsed;
                if hit {
                    hit_already[j] = true;
                    live -= 1;
                    continue;
                }
                let end = if x.val() > 0.5 {
                    h.theta + (vp - h.theta) * decay
                } else {
                    vp + (h.theta - vp) * rise
                };
                let var = dt * a * (vp * decay + h.theta * rise * 0.5);
                levels[j] = if var.val() > 0. {
                    end + h.sigma_v * (q[0] * sign) * var.sqrt()
                } else {
                    end
                };
                accrued[j] += variance_step;
            }
            if live == 0 {
                break;
            }
        }
        for j in 0..count {
            let (log_move, tau) = (log_moves[j], dates[j]);
            let gap = if log_move.val().abs() < 0.5 {
                s.spot.mul_add(log_move.exp_m1(), s.spot - s.strike)
            } else {
                s.spot.mul_add(log_move.exp(), -s.strike)
            };
            let payoff = if s.is_call { gap } else { -gap };
            value.push(payoff.max_val(T::zero()) * (-s.rate * tau).exp());
            times.push(tau);
        }
    }
    TimerOptionValuation {
        npv: value.finish().expect("at least two timer paths"),
        effective_expiry: times.finish().expect("at least two timer paths"),
        variance_budget: b,
    }
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PassportOptionSpec<T: Real = f64> {
    pub spot: T,
    pub initial_account: T,
    pub rate: T,
    pub div_yield: T,
    pub account_rate: T,
    pub cost_of_carry_rate: T,
    pub vol: T,
    pub expiry: T,
    pub n_steps: usize,
}
/// Positive part of the terminal trading account with holdings in [-1,1].
/// The account accrues at `account_rate` and the stock position is financed
/// at `rate - cost_of_carry_rate`.
pub fn price_passport_option<T: Real>(s: &PassportOptionSpec<T>) -> T {
    let a = s.initial_account;
    let premium = s.cost_of_carry_rate - s.div_yield;
    let growth = s.rate - s.div_yield;
    let drift = s.account_rate - growth;
    if s.expiry.val() <= 0. {
        return a.max_val(T::zero());
    }
    let symmetric = drift.val() == 0. && premium.val() == 0.;
    if s.vol.val() == 0. && !symmetric {
        // With deterministic carry hold one share with the better sign.
        let earnings = premium.abs() * s.spot * s.expiry * decay_ratio(drift * s.expiry);
        return (a + earnings).max_val(T::zero()) * ((s.account_rate - s.rate) * s.expiry).exp();
    }

    // In the stock numeraire driftless log(1+|account/stock|) reflects
    // at zero. Integrating the two terms in its maximum law gives Black
    // and normal calls (Nagayama, Pricing of Passport Option, §5).
    let st = s.vol * s.expiry.sqrt();
    let balance = a.abs();
    let k = s.spot + balance;
    let barrier = if balance.val() <= s.spot.val() {
        (balance / s.spot).ln_1p()
    } else {
        log_ratio(k, s.spot)
    };
    let lognormal = black76_with_difference(s.spot, k, -balance, s.vol, s.expiry, true);
    let normal = bachelier_price(st * st * 0.5, barrier, st, T::one(), s.spot, true);
    let sym = (a.max_val(T::zero()) + (lognormal + normal) * 0.5) * (-s.div_yield * s.expiry).exp();
    if symmetric
        && (s.vol.val() == 0.
            || (!drift.has_nonzero_derivative_lanes() && !premium.has_nonzero_derivative_lanes()))
    {
        return sym;
    }

    let n = s.n_steps.clamp(8, 64);
    let dt = s.expiry / n as f64;
    let step = s.vol * dt.sqrt();
    // Evolve account/stock under the share measure. Its drift with
    // position h is drift*y + h*premium, diffusion vol*(h-y).
    let up = (-step).exp_m1();
    let down = step.exp_m1();
    let pd = crr_probability(T::zero(), step);
    let pu = T::one() - pd;
    let size = 2 * n + 1;
    let w0 = a / s.spot;
    let width = w0.abs() + st * 4. + premium.abs() * s.expiry;
    let dw = width / n as f64;
    let grid = |i: usize| dw * (i as f64 - n as f64);
    let interp = |arr: &[T], w: T| {
        let pos = w / dw + n as f64;
        if pos.val() <= 0. {
            return arr[0];
        }
        // Extrapolate the nearly linear upper tail instead of capping wealth.
        let i = (pos.val() as usize).min(size - 2);
        arr[i] + (arr[i + 1] - arr[i]) * (pos - i as f64)
    };
    let eval_tree = |factor: T, income: T| {
        let mut vals: Vec<T> = (0..size).map(|i| grid(i).max_val(T::zero())).collect();
        let mut next = vec![T::zero(); size];
        let mut origin = T::zero();
        let best = income.abs();
        for _ in 0..n {
            // Keep a grid point at the deterministic break-even account.
            for (i, v) in next.iter_mut().enumerate() {
                let continuation = |position: f64| {
                    let center = grid(i) * factor + (income * position - best);
                    let exposure = center + origin - position;
                    pu * interp(&vals, center + exposure * up)
                        + pd * interp(&vals, center + exposure * down)
                };
                *v = continuation(1.).max_val(continuation(-1.));
            }
            origin = (origin - best) / factor;
            std::mem::swap(&mut vals, &mut next);
        }
        interp(&vals, w0 - origin)
    };
    let acc = (drift * dt).exp();
    let income = premium * dt * decay_ratio(-drift * dt);
    let correction = eval_tree(acc, income) - eval_tree(T::one(), T::zero());
    (s.spot * (-s.div_yield * s.expiry).exp() * correction + sym).max_val(T::zero())
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FiniteCapTimerOptionSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub rate: T,
    pub div_yield: T,
    pub variance_budget: T,
    pub t_max: T,
    pub is_call: bool,
}

// Truncated inverse-Gaussian mass and first moment. Writing the
// exponential image as φ(z) M(x) avoids exp(2/c²) at small dispersion.
fn capped_clock<T: Real>(mu: T, cap: T, c: T, z: T) -> (T, T, T) {
    let a = cap.sqrt() / mu.sqrt();
    let x = z.abs();
    let h = if z.val() >= 0. { T::one() / a } else { a } * 2. / c;
    let pdf = z.norm_pdf();
    let image = pdf * ql_math::normal_mills_ratio_ad(x + h);
    let (early, late) = if h.val() < 0.05 * (1. + x.val()) {
        // At high dispersion M(x)-M(x+h) is tiny. Integrate -M' directly.
        let rule = ql_math::quadrature::gauss_legendre(8);
        let mut diff = T::zero();
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let y = x + h * (0.5 * (1. + node));
            diff += (T::one() - y * ql_math::normal_mills_ratio_ad(y)) * (0.5 * weight);
        }
        let small = pdf * h * diff;
        let large = small + ql_math::normal_cdf_increment(-x, x * 2.);
        if z.val() >= 0. {
            (large, small)
        } else {
            (small, large)
        }
    } else {
        (z.norm_cdf() - image, (-z).norm_cdf() - image)
    };
    let time = mu * early + cap * late;
    (z.norm_cdf() + image, late, time)
}

/// Inverse-Gaussian clock approximation with exercise at the earlier of
/// the variance-budget hit and the cap. The deterministic limit uses the
/// integrated mean-reverting variance at exercise (Li and Mercurio, eq. 59).
pub fn price_capped_timer_option_quadrature<T: Real>(
    s: &FiniteCapTimerOptionSpec<T>,
    h: &HestonParams<T>,
) -> TimerOptionValuation<T> {
    let b = timer_budget(s.variance_budget);
    let timer = TimerOptionSpec {
        spot: s.spot,
        strike: s.strike,
        rate: s.rate,
        div_yield: s.div_yield,
        variance_budget: b,
        is_call: s.is_call,
    };
    if s.variance_budget.val() == 0. {
        return price_timer_option_analytic(&timer, h);
    }
    let cap = s.t_max.max_val(T::zero());
    let mu = if never_hits(h, b) {
        T::from_f64(f64::INFINITY)
    } else {
        timer_clock(h, b).unwrap_or_else(|_| b / h.theta.max_val(T::from_f64(1e-12)))
    };
    let capped_variance = if cap.val() < mu.val() {
        mean_reverting_average(h.v0, h.theta, h.kappa * cap) * cap
    } else {
        b
    };
    let at_cap = || TimerOptionValuation {
        npv: timer_black(&timer, cap, capped_variance),
        effective_expiry: cap,
        variance_budget: capped_variance,
    };
    if cap.val() == 0. || mu.val() == f64::INFINITY {
        return at_cap();
    }
    let v_bar = h.v0 * 0.5 + h.theta * 0.5;
    let c = h.sigma_v / (h.kappa.max_val(T::from_f64(0.1)) * v_bar.sqrt());
    if c.val() <= 0. {
        return if cap.val() < mu.val() {
            at_cap()
        } else {
            TimerOptionValuation {
                npv: timer_black(&timer, mu, b),
                effective_expiry: mu,
                variance_budget: b,
            }
        };
    }

    // z = (t-mu)/(c sqrt(mu t)). With r = sqrt(t/mu), the
    // density becomes 2 φ(z)/(1+r²), regardless of the scale in years.
    let z = (cap - mu) / cap.sqrt() / mu.sqrt() / c;
    if z.val() <= -12. {
        return at_cap();
    }
    let (hit, late, time) = if z.val() >= 12. {
        (T::one(), T::zero(), mu)
    } else {
        capped_clock(mu, cap, c, z)
    };
    let rule = ql_math::quadrature::gauss_legendre(16);
    let (mut value, mut mass) = (T::zero(), T::zero());
    // A broad clock in years has a sharp transition around z=0 over
    // width 2/c. Subdivide only until that transition is resolved.
    let mut cut = 3.;
    let mut splits = vec![cut];
    while c.val() * cut > 4. && cut > f64::EPSILON {
        cut *= 0.25;
        splits.push(cut);
    }
    let edges = splits
        .iter()
        .map(|&x| -x)
        .chain([0.])
        .chain(splits.iter().copied().rev())
        .chain([12.]);
    let mut left = -12.;
    for right in edges {
        let end = z.min_val(T::from_f64(right));
        let half = (end - left) * 0.5;
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let y = half * (1. + node) + left;
            let u = y * c * 0.5;
            let v = (u * u + 1.).sqrt();
            let r = if u.val() < 0. {
                T::one() / (v - u)
            } else {
                v + u
            };
            let t = mu * r * r;
            let w = half * (2. * weight) * y.norm_pdf() / (r * r + 1.);
            mass += w;
            value += w * timer_black(&timer, t, b);
        }
        if z.val() <= right {
            break;
        }
        left = right;
    }
    let mut npv = hit * (value / mass);
    if late.val() > 0. {
        npv += late * at_cap().npv;
    }
    TimerOptionValuation {
        npv,
        effective_expiry: time,
        variance_budget: b * hit + capped_variance * late,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BouzoubaaTimerOptionVarianceClockSpec<T: Real = f64> {
    pub spot_price: T,
    pub strike_price: T,
    pub risk_free_rate: T,
    pub target_budget_vol: T,
    pub nominal_horizon_years: T,
    pub market_implied_vol: T,
    pub expected_realized_vol: T,
    pub vol_of_vol_xi: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BouzoubaaTimerOptionVarianceClockReport<T: Real = f64> {
    pub variance_budget_bv: T,
    pub expected_stopping_time_years: T,
    pub stopping_time_variance: T,
    pub zero_rate_dds_timer_call: T,
    pub stopping_time_rate_convexity_adj: T,
    pub timer_call_fair_value: T,
    pub vanilla_market_implied_call: T,
    pub timer_savings_over_vanilla: T,
}

/// Independent variance-clock approximation without dividends. The rate
/// adjustment is the second-order expansion at the mean stopping time.
pub fn evaluate_bouzoubaa_timer_option_variance_clock<T: Real>(
    spec: &BouzoubaaTimerOptionVarianceClockSpec<T>,
) -> BouzoubaaTimerOptionVarianceClockReport<T> {
    let s0 = spec.spot_price;
    let k = spec.strike_price;
    let t_nom = spec.nominal_horizon_years.max_val(T::zero());
    let bv = spec.target_budget_vol * spec.target_budget_vol * t_nom;
    let v = spec.expected_realized_vol * spec.expected_realized_vol;
    let real_v2 = if v.val() > 0. { v } else { T::from_f64(1e-6) };
    let exp_tau = bv / real_v2;
    let relative_noise = spec.vol_of_vol_xi / real_v2;
    let var_tau = exp_tau * relative_noise * relative_noise;
    let timer = TimerOptionSpec {
        spot: s0,
        strike: k,
        rate: spec.risk_free_rate,
        div_yield: T::zero(),
        variance_budget: bv,
        is_call: true,
    };
    let dds_zero_call = timer_black(&timer, T::zero(), bv);
    let base_timer = timer_black(&timer, exp_tau, bv);
    let conv_adj = if bv.val() > 0. {
        timer_time_curvature(&timer, exp_tau, bv) * var_tau * 0.5
    } else {
        T::zero()
    };
    let timer_pv = base_timer + conv_adj;
    let van_pv = black_scholes_price(
        s0,
        k,
        spec.market_implied_vol,
        t_nom,
        spec.risk_free_rate,
        T::zero(),
        true,
    );

    BouzoubaaTimerOptionVarianceClockReport {
        variance_budget_bv: bv,
        expected_stopping_time_years: exp_tau,
        stopping_time_variance: var_tau,
        zero_rate_dds_timer_call: dds_zero_call,
        stopping_time_rate_convexity_adj: conv_adj,
        timer_call_fair_value: timer_pv,
        vanilla_market_implied_call: van_pv,
        timer_savings_over_vanilla: van_pv - timer_pv,
    }
}

/// Checked timer approximation. Zero mean reversion with stochastic variance has
/// no finite hitting-time variance in this approximation; deterministic variance is supported.
pub fn try_price_timer_option_analytic<T: Real>(
    s: &TimerOptionSpec<T>,
    h: &HestonParams<T>,
) -> Result<TimerOptionValuation<T>, &'static str> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if [
            s.spot,
            s.strike,
            s.rate,
            s.div_yield,
            s.variance_budget,
            h.v0,
            h.kappa,
            h.theta,
            h.sigma_v,
            h.rho,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || s.spot.val() <= 0.0
            || s.strike.val() <= 0.0
            || s.variance_budget.val() <= 0.0
            || h.v0.val() <= 0.0
            || h.theta.val() <= 0.0
            || h.kappa.val() < 0.0
            || h.sigma_v.val() < 0.0
            || h.rho.val().abs() > 1.0
            || (h.sigma_v.val() > 0.0 && h.kappa.val() < 1e-4)
        {
            return Err("unsupported timer approximation inputs");
        }
        let expiry = timer_clock(h, s.variance_budget)?;
        let r = timer_analytic_at(s, h, s.variance_budget, expiry);
        let t = r.effective_expiry.val();
        let mean = mean_reverting_average(h.v0.val(), h.theta.val(), h.kappa.val() * t) * t;
        if !mean.is_finite()
            || t <= 0.
            || !r.npv.all_lanes_finite()
            || !r.effective_expiry.all_lanes_finite()
            || !r.variance_budget.all_lanes_finite()
            || (mean - s.variance_budget.val()).abs() > 1e-11 * s.variance_budget.val()
        {
            return Err("unconverged or non-finite timer approximation");
        }
        Ok(r)
    })
}
