use ql_ad::Real;
use ql_instruments::{BarrierType, OptionType};
use ql_math::scaled_math::{crr_probability, log_ratio};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ExcursionClockKind {
    ParisianConsecutive,
    ParasianCumulative,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ParisianBarrierOptionSpec<T: Real> {
    pub option_type: OptionType,
    pub barrier_type: BarrierType,
    pub clock_kind: ExcursionClockKind,
    pub spot: T,
    pub strike: T,
    pub barrier: T,
    /// Cash paid at expiry on a knock-out. An untriggered knock-in pays zero.
    pub rebate: T,
    pub window_duration: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
    pub expiry: T,
}

#[inline]
fn is_breached<T: Real>(s: &ParisianBarrierOptionSpec<T>, spot: &T) -> bool {
    match s.barrier_type {
        BarrierType::UpAndOut | BarrierType::UpAndIn => spot.val() >= s.barrier.val(),
        BarrierType::DownAndOut | BarrierType::DownAndIn => spot.val() <= s.barrier.val(),
    }
}

#[inline]
fn is_knock_in<T: Real>(s: &ParisianBarrierOptionSpec<T>) -> bool {
    matches!(
        s.barrier_type,
        BarrierType::UpAndIn | BarrierType::DownAndIn
    )
}

#[inline]
fn advance_clock(
    clock_kind: ExcursionClockKind,
    breached: bool,
    clock: usize,
    window_steps: usize,
) -> usize {
    if clock == window_steps {
        clock
    } else if breached {
        clock + 1
    } else if clock_kind == ExcursionClockKind::ParisianConsecutive {
        0
    } else {
        clock
    }
}

#[inline]
fn vanilla_payoff<T: Real>(s: &ParisianBarrierOptionSpec<T>, spot: T) -> T {
    if s.option_type.is_call() {
        (spot - s.strike).max_val(T::zero())
    } else {
        (s.strike - spot).max_val(T::zero())
    }
}

fn terminal<T: Real>(s: &ParisianBarrierOptionSpec<T>, pay: T, knocked: bool) -> T {
    if knocked == is_knock_in(s) {
        pay
    } else if knocked {
        s.rebate
    } else {
        T::zero()
    }
}

fn expired<T: Real>(s: &ParisianBarrierOptionSpec<T>) -> Option<T> {
    if !s.expiry.all_lanes_finite() || s.expiry.val() < 0. {
        return Some(T::zero());
    }
    (s.expiry.val() == 0.).then(|| {
        terminal(
            s,
            vanilla_payoff(s, s.spot),
            s.window_duration.val() <= 0. && is_breached(s, &s.spot),
        )
    })
}

/// Recombining binomial lattice with an additional discrete excursion-clock
/// state.  The clock is measured in observation steps; consecutive clocks
/// reset on an out-of-barrier observation, while cumulative clocks retain all
/// time spent outside.  A zero window therefore reduces to an ordinary
/// discretely-monitored barrier option.
pub fn price_parisian_option_lattice<T: Real>(
    s: &ParisianBarrierOptionSpec<T>,
    n_steps: usize,
) -> T {
    if let Some(value) = expired(s) {
        return value;
    }
    let n = n_steps.max(16);
    let count = n as f64;
    let zero_window = s.window_duration.val() <= 0.;
    let live = s.window_duration.val() <= s.expiry.val();
    let target = ((s.window_duration.val() / s.expiry.val() * count).ceil() as usize).clamp(1, n);
    let initial = usize::from(zero_window && is_breached(s, &s.spot));
    let clock = |c, hit| advance_clock(s.clock_kind, live && hit, c, target);
    let total_carry = (s.rate - s.div_yield) * s.expiry;
    let payoff = |growth| {
        let (_, gap) = crate::forward_and_gap(s.spot, s.strike, growth);
        (if s.option_type.is_call() { gap } else { -gap }).max_val(T::zero())
    };
    let dt = s.expiry / count;
    let jump = s.vol * dt.sqrt();
    let up = matches!(s.barrier_type, BarrierType::UpAndOut | BarrierType::UpAndIn);
    if jump.val() == 0. {
        // A deterministic path breaches on one contiguous prefix or suffix.
        let toward = up == (total_carry.val() >= 0.);
        let i = if toward { n - target + 1 } else { target };
        let x = s.spot * (total_carry * (i as f64 / count)).exp();
        let hit = initial > 0 || live && is_breached(s, &x);
        return (-s.rate * s.expiry).exp() * terminal(s, payoff(total_carry), hit);
    }
    let carry = total_carry / count;
    // Outside the CRR cone use equiprobable log moves centered on the
    // requested forward. Clamping a probability would change the carry.
    let (shift, p) = if carry.val().abs() <= jump.val() {
        (T::zero(), crr_probability(carry, jump))
    } else {
        let log_cosh = if jump.val().abs() < 1. {
            let a = (jump * 0.5).sinh();
            (a * a * 2.).ln_1p()
        } else {
            jump.abs() + (-jump.abs() * 2.).exp().ln_1p() - std::f64::consts::LN_2
        };
        (carry - log_cosh, T::from_f64(0.5))
    };
    let discount = (-s.rate * dt).exp();
    let wall = log_ratio(s.barrier.val(), s.spot.val());
    let breached = |step: usize, j: usize| {
        let x = shift.val() * step as f64 + jump.val() * (2. * j as f64 - step as f64);
        if up { x >= wall } else { x <= wall }
    };
    let clocks = if live { target.saturating_add(1) } else { 1 };
    let Some(size) = n.checked_add(1).and_then(|m| m.checked_mul(clocks)) else {
        return T::from_f64(f64::NAN);
    };
    let mut values = Vec::new();
    if values.try_reserve_exact(size).is_err() {
        return T::from_f64(f64::NAN);
    }
    for j in 0..=n {
        let pay = payoff(shift * count + jump * (2. * j as f64 - count));
        for c in 0..clocks {
            values.push(terminal(s, pay, c == target));
        }
    }
    // Roll the layer in ascending j. Both children still contain their
    // next-date values until every parent clock has been priced.
    let mut row = vec![T::zero(); clocks];
    for step in (0..n).rev() {
        for j in 0..=step {
            let lo = j * clocks;
            let bd = breached(step + 1, j);
            let bu = breached(step + 1, j + 1);
            for (c, v) in row.iter_mut().enumerate() {
                *v = discount
                    * (p * values[lo + clocks + clock(c, bu)]
                        + (T::one() - p) * values[lo + clock(c, bd)]);
            }
            values[lo..lo + clocks].copy_from_slice(&row);
        }
    }
    values[initial]
}

/// Antithetic Monte Carlo estimator with a smooth barrier indicator.  The
/// random variates are Box--Muller normals with unit diffusion variance.
pub fn price_parisian_option_mc_ad<T: Real>(
    s: &ParisianBarrierOptionSpec<T>,
    n_paths: usize,
    n_steps: usize,
    smoothing_eps: f64,
    seed: u64,
) -> T {
    if let Some(value) = expired(s) {
        return value;
    }
    let n = n_steps.max(1);
    let paths = n_paths.max(2);
    let dt = s.expiry / T::from_f64(n as f64);
    let df = (-s.rate * s.expiry).exp();
    let drift_dt = (s.rate - s.div_yield - s.vol * s.vol * 0.5) * dt;
    let vol_sqrt_dt = s.vol * dt.sqrt();
    let eps = smoothing_eps.max(0.);
    let live = s.window_duration.val() <= s.expiry.val();
    let target = if live {
        s.window_duration / s.expiry * n as f64
    } else {
        T::zero()
    };
    // Smooth only in the last observation leading to the threshold. A
    // never-started clock pays nothing and a completed one is absorbing.
    let half = if eps > 0. {
        0.5 * target.val().clamp(0., 1.)
    } else {
        0.
    };
    let zero_window = s.window_duration.val() <= 0.0;
    let init_knocked = if zero_window {
        T::from_f64(if is_breached(s, &s.spot) { 1.0 } else { 0.0 })
    } else {
        T::zero()
    };
    let is_up = matches!(s.barrier_type, BarrierType::UpAndOut | BarrierType::UpAndIn);
    let mut total = T::zero();
    for pth in 0..paths {
        let sign = if pth % 2 == 0 { 1.0 } else { -1.0 };
        let mut seedv = seed.wrapping_add((pth / 2) as u64);
        let mut x = s.spot;
        let mut clock = T::zero();
        let mut knocked = init_knocked;
        for _ in 0..n {
            seedv = seedv.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u1 = (((seedv >> 11) as f64) / 9007199254740992.0).max(1e-15);
            seedv = seedv.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u2 = (seedv >> 11) as f64 / 9007199254740992.0;
            let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos() * sign;
            x *= (drift_dt + vol_sqrt_dt * z).exp();
            if !live {
                continue;
            }
            let breach = if is_up {
                (x - s.barrier).smooth_heaviside_c2(T::zero(), eps)
            } else {
                (s.barrier - x).smooth_heaviside_c2(T::zero(), eps)
            };
            clock = match s.clock_kind {
                ExcursionClockKind::ParisianConsecutive => breach * (clock + 1.),
                ExcursionClockKind::ParasianCumulative => clock + breach,
            };
            if zero_window {
                // For an instantaneous excursion window, a breach at the
                // observation itself is the stopping event.  Applying the
                // smooth clock gate at threshold zero would otherwise assign
                // an erroneous 0.5 weight to paths that never breach.
                knocked = knocked.max_val(breach);
            } else {
                let gate = clock.smooth_heaviside_c2(target - half, half);
                knocked = knocked.max_val(gate);
            }
        }
        let pay = vanilla_payoff(s, x);
        let terminal = if is_knock_in(s) {
            knocked * pay
        } else {
            knocked * s.rebate + (T::one() - knocked) * pay
        };
        total += terminal;
    }
    (total * df) / paths as f64
}
