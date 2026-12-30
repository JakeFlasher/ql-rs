use ql_ad::Real;

#[derive(Clone, Debug, PartialEq)]
pub struct CurranRogersShiArithmeticAsianSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub vol: T,
    pub fixing_times: Vec<T>,
}
#[derive(Clone, Debug, Copy, PartialEq)]
pub struct CurranRogersShiArithmeticAsianReport<T: Real = f64> {
    pub geometric_asian_call_price: T,
    pub curran_jensen_lower_bound_i1: T,
    /// Conditional moment approximation for the arithmetic-average call.
    pub curran_full_conditioned_price: T,
    pub rogers_shi_upper_bound: T,
    /// Upper bound less the full conditional approximation.
    pub rogers_shi_bound_spread: T,
    pub critical_conditioning_z_star: T,
    /// Spot sensitivity of the Jensen lower bound.
    pub delta: T,
    /// Volatility sensitivity of the Jensen lower bound.
    pub vega: T,
}
// At deterministic ATM the spot delta/gamma do not exist. The report marks
// delta unavailable (NaN); a fixed-moneyness price can still carry right vega.
fn deterministic_curran_asian<T: Real>(
    s: &CurranRogersShiArithmeticAsianSpec<T>,
    times: &[T],
    df: T,
) -> CurranRogersShiArithmeticAsianReport<T> {
    let n = times.len() as f64;
    let carry = s.risk_free_rate - s.dividend_yield;
    let end = times[times.len() - 1];
    let near = (carry.val() * end.val()).abs() < 0.5;
    let (mut variance, mut suffix, mut growth) = (T::zero(), T::zero(), T::zero());
    for &t in times.iter().rev() {
        let f = if near {
            let change = (carry * t).exp_m1();
            growth += change;
            T::one() + change
        } else {
            (carry * t).exp()
        };
        // At zero vol, dA/dσ is the sum of F_i W(t_i) divided by n.
        variance += f * (f + suffix * 2.) * t;
        suffix += f;
    }
    let carry_average = suffix / n;
    let diff = if near {
        s.spot.mul_add(growth / n, s.spot - s.strike)
    } else {
        s.spot * carry_average - s.strike
    };
    let right_vega = df * s.spot * ((variance / std::f64::consts::TAU).sqrt() / n);
    let mut price = df * diff.max_val(T::zero());
    if diff.val() == 0.0 && !diff.has_nonzero_derivative_lanes() {
        price += s.vol * right_vega;
    }
    let (delta, vega, z_star) = if diff.val() > 0.0 {
        (df * carry_average, T::zero(), f64::NEG_INFINITY)
    } else if diff.val() < 0.0 {
        (T::zero(), T::zero(), f64::INFINITY)
    } else {
        let vega = if end.val() == 0. {
            T::zero()
        } else if diff.has_nonzero_derivative_lanes() {
            T::from_f64(f64::NAN)
        } else {
            right_vega
        };
        (T::from_f64(f64::NAN), vega, 0.0)
    };
    CurranRogersShiArithmeticAsianReport {
        geometric_asian_call_price: price_geometric_asian_discrete(
            s.spot,
            s.strike,
            s.risk_free_rate,
            s.dividend_yield,
            s.vol,
            times,
            end,
            OptionType::Call,
        ),
        curran_jensen_lower_bound_i1: price,
        curran_full_conditioned_price: price,
        rogers_shi_upper_bound: price,
        rogers_shi_bound_spread: T::zero(),
        critical_conditioning_z_star: T::from_f64(z_star),
        delta,
        vega,
    }
}

#[derive(Clone, Copy)]
struct Fixing<T> {
    time: T,
    forward: T,
    loading: T,
    width: T,
    log_mean: T,
}

// Solve E[A | Z] = K for x = sigma Z. The bracket is the range of
// single-fixing roots after removing the known time-zero fixings.
fn conditional_root<T: Real>(points: &[Fixing<T>], log_strike: T) -> T {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in points {
        let x = (log_strike.val() - p.log_mean.val()) / p.loading.val();
        lo = lo.min(x);
        hi = hi.max(x);
    }
    for _ in 0..60 {
        let mid = lo.midpoint(hi);
        if mid == lo || mid == hi {
            break;
        }
        let sum = points
            .iter()
            .map(|p| (p.log_mean.val() - log_strike.val() + p.loading.val() * mid).exp_m1())
            .sum::<f64>();
        if sum < 0. {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    // Two Newton corrections recover first and second derivatives.
    let mut x = T::from_f64(lo.midpoint(hi));
    for _ in 0..2 {
        let mut f = T::zero();
        let mut slope = T::zero();
        for p in points {
            let gap = (p.log_mean - log_strike + p.loading * x).exp_m1();
            f += gap;
            slope += p.loading * (T::one() + gap);
        }
        x -= f / slope;
    }
    x
}

struct ConditionalPayoff<T> {
    weight: T,
    strike: T,
    mean: T,
    differences: Vec<T>,
    variance: T,
}

// Curran fits a positive lognormal residual A−G conditional on the
// geometric average G. Above the strike the Jensen bound is exact.
fn conditional_correction<T: Real>(
    points: &[Fixing<T>],
    sig2: T,
    log_g: T,
    width_g: T,
    log_k: T,
    critical: T,
) -> (T, T) {
    let n = points.len() as f64;
    let cutoff = (log_k - log_g) / width_g;
    let mut nodes = Vec::new();
    let floor = T::from_f64(-12.);
    let upper = cutoff.min_val(T::from_f64(12.)).max_val(floor);
    let pivot = critical.max_val(floor).min_val(upper);
    let rule = ql_math::quadrature::gauss_legendre(24);
    for side in [floor - pivot, upper - pivot] {
        if side.val() == 0. {
            continue;
        }
        for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
            // Concentrate nodes on each side of the conditional exercise point.
            let u = (x + 1.) * 0.5;
            let z = pivot + side * u.powi(3);
            let log_average = log_g + width_g * z;
            let differences: Vec<_> = points
                .iter()
                .map(|p| (p.log_mean + p.width * z - log_average).exp_m1())
                .collect();
            let mean = differences.iter().copied().fold(T::zero(), |a, b| a + b) / n;
            let strike = (log_k - log_average).exp_m1();
            if mean.val() > 0. && strike.val() > 0. {
                nodes.push(ConditionalPayoff {
                    differences,
                    mean,
                    strike,
                    variance: T::zero(),
                    weight: side.abs() * (1.5 * w * u * u) * z.norm_pdf() * log_average.exp(),
                });
            }
        }
    }

    // Deelstra, Diallo and Vanmaele (18). The conditional Brownian
    // covariance has zero row sums and can have negative off-diagonals.
    let mut residual = T::zero();
    let small = width_g.val() < 1e-4;
    for (i, p) in points.iter().enumerate() {
        for (j, q) in points.iter().enumerate().skip(i) {
            let projected = p.width * q.width;
            let covariance = sig2 * (p.time - p.loading * q.loading);
            let weight = if i == j { 1. } else { 2. };
            let nonlinear =
                covariance * covariance * ql_math::ou_moments::decay_moment2(-covariance);
            let forward_product = p.forward * q.forward;
            let bound = if small {
                // Use the unconditional second moment for a conservative
                // bound when the truncated covariance sum loses precision.
                (p.forward - T::one()) * (q.forward - T::one()) * covariance
                    + forward_product
                        * (projected.exp_m1() * covariance + projected.exp() * nonlinear)
            } else {
                forward_product
                    * projected.exp()
                    * (covariance + nonlinear)
                    * (cutoff - p.width - q.width).norm_cdf()
            };
            residual += bound * weight;
            for node in &mut nodes {
                // Center the linear covariance term at G. This retains
                // the O(sigma^4) variance close to the deterministic limit.
                let a = node.differences[i];
                let b = node.differences[j];
                node.variance +=
                    (a * b * covariance + (T::one() + a) * (T::one() + b) * nonlinear) * weight;
            }
        }
    }
    let square = cutoff.norm_cdf() * residual;
    let bound = if square.val() > 0. {
        square.sqrt() * (0.5 / n)
    } else {
        T::zero()
    };
    let mut extra = T::zero();
    for p in nodes {
        if p.variance.val() <= 0. {
            continue;
        }
        let variance = p.variance / (n * n) / p.mean / p.mean;
        let width = variance.ln_1p().sqrt();
        // The extra above conditional intrinsic is the OTM option.
        extra += ql_vol::black76_price(
            p.mean,
            p.strike,
            width,
            T::one(),
            p.weight,
            p.mean.val() < p.strike.val(),
        );
    }
    (extra, bound)
}

pub fn price_curran_rogers_shi_arithmetic_asian<T: Real>(
    s: &CurranRogersShiArithmeticAsianSpec<T>,
) -> CurranRogersShiArithmeticAsianReport<T> {
    curran(s, true)
}

// Horizon quadrature needs only the O(n) conditional lower bound.
pub(crate) fn curran_jensen<T: Real>(s: &CurranRogersShiArithmeticAsianSpec<T>) -> T {
    curran(s, false).curran_jensen_lower_bound_i1
}

fn curran<T: Real>(
    s: &CurranRogersShiArithmeticAsianSpec<T>,
    include_residual: bool,
) -> CurranRogersShiArithmeticAsianReport<T> {
    let default = [T::one()];
    let times = if s.fixing_times.is_empty() {
        &default[..]
    } else {
        &s.fixing_times
    };
    let times = chronological(times);
    let n = times.len();
    let nf = n as f64;
    let end = times[n - 1];
    let unit = time_unit(end.val());
    if unit != 1. {
        let normalized = CurranRogersShiArithmeticAsianSpec {
            spot: s.spot,
            strike: s.strike,
            risk_free_rate: s.risk_free_rate * unit,
            dividend_yield: s.dividend_yield * unit,
            vol: s.vol * unit.sqrt(),
            fixing_times: times.iter().map(|&t| t * unit.recip()).collect(),
        };
        let mut report = curran(&normalized, include_residual);
        report.vega = report.vega * unit.sqrt();
        return report;
    }
    let df = (-s.risk_free_rate * end).exp();
    if s.vol.val() == 0. || end.val() <= 0. {
        return deterministic_curran_asian(s, &times, df);
    }
    let carry = s.risk_free_rate - s.dividend_yield;
    let sig = s.vol.abs();
    let sig2 = sig * sig;
    // Cov(W_i, mean W) is a prefix sum plus the remaining weight at t_i.
    let mut prefix = T::zero();
    let mut total = T::zero();
    let times_mean: Vec<_> = times
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let cov = (prefix + t * ((n - i) as f64)) / nf;
            prefix += t;
            total += cov;
            cov
        })
        .collect();
    let mean_time = prefix / nf;
    let variance_time = total / nf;
    let g = variance_time.sqrt();
    let geo = geometric_average(
        [
            s.spot,
            s.strike,
            s.risk_free_rate,
            s.dividend_yield,
            sig,
            end,
        ],
        mean_time,
        variance_time,
        1.,
        true,
    );
    let points: Vec<_> = times
        .iter()
        .zip(times_mean)
        .map(|(&time, cov)| {
            let loading = cov / g;
            let width = sig * loading;
            Fixing {
                time,
                loading,
                width,
                forward: (carry * time).exp(),
                log_mean: carry * time - width * width * 0.5,
            }
        })
        .collect();
    let known = times.partition_point(|t| t.val() == 0.);
    let eff = s.strike + (s.strike - s.spot) * (known as f64 / (n - known) as f64);
    if eff.val() <= 0. {
        let delta = df * points.iter().fold(T::zero(), |a, p| a + p.forward) / nf;
        let price = delta * s.spot - df * s.strike;
        return CurranRogersShiArithmeticAsianReport {
            geometric_asian_call_price: geo,
            curran_jensen_lower_bound_i1: price,
            curran_full_conditioned_price: price,
            rogers_shi_upper_bound: price,
            rogers_shi_bound_spread: T::zero(),
            critical_conditioning_z_star: T::from_f64(f64::NEG_INFINITY),
            delta,
            vega: T::zero(),
        };
    }
    let log_k = crate::equity_decision_law::log_ratio;
    let x = conditional_root(&points[known..], log_k(eff, s.spot));
    let z = x / sig;
    let mut lower = T::zero();
    let mut delta = T::zero();
    let mut vega = T::zero();
    for p in &points {
        let a = p.width - z;
        delta += p.forward * a.norm_cdf();
        vega += p.forward * a.norm_pdf() * p.loading;
        if p.time.val() > 0. {
            let m = p.loading * x - p.width * p.width * 0.5;
            lower += ql_vol::black76_with_difference(
                p.forward,
                p.forward * m.exp(),
                -p.forward * m.exp_m1(),
                p.width,
                T::one(),
                true,
            );
        }
    }
    let scale = s.spot * df;
    let i1 = scale * (lower / nf);
    let (extra, bound) = if !include_residual || times[known].val() == end.val() {
        (T::zero(), T::zero())
    } else {
        conditional_correction(
            &points,
            sig2,
            (carry - sig2 * 0.5) * mean_time,
            sig * g,
            log_k(s.strike, s.spot),
            z,
        )
    };
    CurranRogersShiArithmeticAsianReport {
        geometric_asian_call_price: geo,
        curran_jensen_lower_bound_i1: i1,
        curran_full_conditioned_price: i1 + scale * extra,
        rogers_shi_upper_bound: i1 + scale * bound,
        rogers_shi_bound_spread: scale * (bound - extra),
        critical_conditioning_z_star: z,
        delta: df * delta / nf,
        vega: scale * (vega / nf),
    }
}

use ql_instruments::OptionType;
use std::borrow::Cow;

fn chronological<T: Real>(times: &[T]) -> Cow<'_, [T]> {
    if times.windows(2).all(|t| t[0].val() <= t[1].val()) {
        Cow::Borrowed(times)
    } else {
        let mut sorted = times.to_vec();
        sorted.sort_by(|a, b| a.val().total_cmp(&b.val()));
        Cow::Owned(sorted)
    }
}

fn average_payoff<T: Real>(
    spot: T,
    strike: T,
    growth: T,
    std: T,
    discount: T,
    call: bool,
) -> (T, T) {
    let (f, gap) = crate::forward_and_gap(spot, strike, growth);
    let price =
        ql_vol::black76_price_with_difference(f, strike, gap, std, T::one(), discount, call);
    (price, gap)
}

fn time_unit(t: f64) -> f64 {
    if t > 0. && t.is_finite() && !(1e-100..=1e100).contains(&t) {
        t.max(f64::MIN_POSITIVE)
    } else {
        1.
    }
}

fn geometric_average<T: Real>(
    inputs: [T; 6],
    mean_time: T,
    variance_time: T,
    unit: f64,
    call: bool,
) -> T {
    let [spot, strike, rate, dividend, vol, expiry] = inputs;
    let vol = vol * unit.sqrt();
    let adjustment = vol * (variance_time - mean_time) * vol * 0.5;
    let growth = ((rate - dividend) * unit) * mean_time + adjustment;
    let std = if variance_time.val() > 0. {
        vol * variance_time.sqrt()
    } else {
        T::zero()
    };
    let df = (-rate * expiry).exp();
    let (price, gap) = average_payoff(spot, strike, growth, std, df, call);
    // The zero-vol ATM Black jet holds the forward fixed. The geometric
    // average also has a second-order forward displacement.
    if vol.val() == 0. && gap.val() == 0. && variance_time.val() > 0. {
        price + df * strike * adjustment * if call { 0.5 } else { -0.5 }
    } else {
        price
    }
}

pub fn price_geometric_asian_continuous<T: Real>(
    spot: T,
    strike: T,
    rate: T,
    div_yield: T,
    vol: T,
    expiry: T,
    option_type: OptionType,
) -> T {
    let unit = time_unit(expiry.val());
    let t = expiry * unit.recip();
    geometric_average(
        [spot, strike, rate, div_yield, vol, expiry],
        t * 0.5,
        t / 3.,
        unit,
        option_type.is_call(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn price_geometric_asian_discrete<T: Real>(
    spot: T,
    strike: T,
    rate: T,
    div_yield: T,
    vol: T,
    fixing_times: &[T],
    expiry: T,
    option_type: OptionType,
) -> T {
    let n = fixing_times.len();
    if n == 0 {
        return T::zero();
    }
    let nf = n as f64;
    let mut sum = T::zero();
    let mut covariance = T::zero();
    let times = chronological(fixing_times);
    let unit = time_unit(times[n - 1].val());
    for (i, &time) in times.iter().enumerate() {
        let t = time * unit.recip();
        sum += t;
        covariance += t * (2. * (n - i - 1) as f64 + 1.);
    }
    geometric_average(
        [spot, strike, rate, div_yield, vol, expiry],
        sum / nf,
        covariance / (nf * nf),
        unit,
        option_type.is_call(),
    )
}

/// A fixing at time zero observes today's spot, including its spot sensitivity.
/// The running average contains only the supplied historical observations.
#[allow(clippy::too_many_arguments)]
pub fn price_turnbull_wakeman_arithmetic_asian<T: Real>(
    spot: T,
    strike: T,
    rate: T,
    div_yield: T,
    vol: T,
    future_fixing_times: &[T],
    expiry: T,
    past_fixings_count: usize,
    running_average: T,
    option_type: OptionType,
) -> T {
    let n = future_fixing_times.len();
    if n == 0 {
        return if past_fixings_count > 0 {
            let intrinsic = crate::lookback::intrinsic_payoff(running_average, strike, option_type);
            (-rate * expiry.max_val(T::zero())).exp() * intrinsic
        } else {
            T::zero()
        };
    }
    let m = past_fixings_count as f64;
    let total = m + n as f64;
    if expiry.val() <= 0. {
        let k_eff = (strike - running_average).mul_add(T::from_f64(m / n as f64), strike);
        return crate::lookback::intrinsic_payoff(spot, k_eff, option_type) * (n as f64 / total);
    }
    // Fit only the live average. Including a known shift in a lognormal fit
    // can give a put positive value despite guaranteed call exercise.
    let times = chronological(future_fixing_times);
    let today = times
        .iter()
        .take_while(|t| t.val() == 0. && t.all_lanes_finite())
        .count();
    // A wholly deterministic strip already has zero matched variance.
    let remaining = if today == n {
        &times[..]
    } else {
        &times[today..]
    };
    let count = remaining.len() as f64;
    let k_eff = if remaining.len() == n {
        (strike - running_average).mul_add(T::from_f64(m / count), strike)
    } else {
        let weight = ql_ad::ScaledJetCoeff::from_f64(1.) / count;
        T::sum_products(&[
            (weight, [strike, T::from_f64(total)]),
            (-weight, [running_average, T::from_f64(m)]),
            (-weight, [spot, T::from_f64(today as f64)]),
        ])
    };
    let unit = time_unit(expiry.val());
    let t = expiry * unit.recip();
    let volatility = if k_eff.val() <= 0. && vol.val() >= 0. && vol.all_lanes_finite() {
        T::zero()
    } else {
        vol * unit.sqrt()
    };
    let Ok(moments) = ql_instruments::turnbull_wakeman_moments(
        (rate - div_yield) * unit,
        volatility,
        t,
        remaining.iter().map(|&x| x * unit.recip()),
    ) else {
        return T::from_f64(f64::NAN);
    };
    average_payoff(
        spot,
        k_eff,
        moments.log_forward_ratio,
        moments.effective_volatility * t.sqrt(),
        (-rate * expiry).exp() * (count / total),
        option_type.is_call(),
    )
    .0
}

mod average_strike;
pub use average_strike::*;

mod arithmetic_choi;
pub use arithmetic_choi::try_price_choi_arithmetic_asian;
pub use average_strike::GeometricAsianFixing as AsianFixing;
