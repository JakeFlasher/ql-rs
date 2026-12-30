use ql_ad::{Real, ScaledJetCoeff, sum_products};
use ql_math::{
    ou_moments::{decay_moment2, log_ratio},
    quadrature::gauss_legendre,
};
use ql_vol::{black76_price, black76_with_difference};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VarianceSwapStrikeQuote<T: Real> {
    pub strike: T,
    pub implied_vol: T,
}

// Under flat Black volatility the full variance strip equals σ². Evaluate
// the OTM wing directly and take its complement only for the larger side.
fn flat_tail<T: Real>(f: T, k: T, vol: T, expiry: T, upper: bool) -> T {
    let std = vol * expiry.sqrt();
    let call = k.val() >= f.val();
    let wing = if std.val() == 0. && k.val() == f.val() {
        vol * vol * 0.5
    } else if k.val() <= 0. || k.val().is_infinite() || std.val() == 0. {
        T::zero()
    } else {
        let side = if call { 1. } else { -1. };
        let m = ql_math::scaled_math::log_ratio(f, k);
        let u = m / std;
        let d2 = u - std * 0.5;
        let probability = (d2 * side).norm_cdf();
        if u.val().is_infinite() {
            T::zero()
        } else if std.val() < 0.01 && u.val().abs() <= 40. {
            // Integrate the CDF difference after removing its leading density.
            // This avoids subtracting two O(std) terms before dividing by time.
            let rule = gauss_legendre(16);
            let mut correction = T::zero();
            for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
                let t = (1. + x) * 0.5;
                let log_ratio = (m + std * std * (0.5 * t)) * (1. - t);
                correction += log_ratio.exp_m1() * (0.5 * w);
            }
            let boundary = (u * u * decay_moment2(-m) + 0.5) * probability;
            (boundary + d2.norm_pdf() * side * (correction / std)) * (vol * vol * 2.)
        } else {
            let d1 = (d2 + std) * side;
            // F/K times the Gaussian density at d1 is the density at d2.
            let boundary = if d1.val() < -8. {
                d2.norm_pdf() * ql_math::normal_mills_ratio_ad(-d1)
            } else {
                f / k * d1.norm_cdf()
            } - probability;
            (boundary - std * (d2 * probability + d2.norm_pdf() * side)) * 2. / expiry
        }
    };
    if call == upper {
        wing
    } else {
        vol * vol - wing
    }
}

fn boundary_vol<T: Real>(quotes: &[VarianceSwapStrikeQuote<T>], k: T, lower: bool) -> T {
    // At knots use the slope inside the corridor, as in the clipped panel.
    let i = quotes
        .partition_point(|q| q.strike.val() < k.val() || (lower && q.strike.val() == k.val()));
    if i == 0 {
        return quotes[0].implied_vol;
    }
    let a = quotes[i - 1];
    let Some(b) = quotes.get(i) else {
        return a.implied_vol;
    };
    a.implied_vol + (b.implied_vol - a.implied_vol) * ((k - a.strike) / (b.strike - a.strike))
}

// Two nearly equal flat tails lose the premium of a narrow corridor. Integrate
// the OTM premium on each linear panel, retaining its width and forward gap.
fn narrow_corridor<T: Real>(
    f: T,
    expiry: T,
    lo: T,
    hi: T,
    quotes: &[VarianceSwapStrikeQuote<T>],
) -> T {
    let rule = gauss_legendre(12);
    let mut total = T::zero();
    for (mut a, end, call) in [(lo, hi.min_val(f), false), (lo.max_val(f), hi, true)] {
        if end.val() <= a.val() {
            continue;
        }
        let first = quotes.partition_point(|p| p.strike.val() <= a.val());
        let knots = quotes[first..]
            .iter()
            .map(|q| q.strike)
            .take_while(|k| k.val() < end.val());
        let mut va = boundary_vol(quotes, a, true);
        for b in knots.chain([end]) {
            let vb = boundary_vol(quotes, b, false);
            let width = b - a;
            for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
                let t = (1. + x) * 0.5;
                let step = width * t;
                let k = a + step;
                let v = va + (vb - va) * t;
                let premium = black76_with_difference(f, k, (f - a) - step, v, expiry, call);
                total += (premium / k) * (width / k) * w;
            }
            (a, va) = (b, vb);
        }
    }
    total / expiry
}

// Integrate by parts along the piecewise-linear smile. The annualized flat
// upper tail has vol derivative 2σ Φ(d₂) for weight 1/K², 2σ Φ(d₁) for 1/(KF).
// The lower tail uses the opposite CDF. Flat extrapolation adds no slope terms.
fn replicate_strip<T: Real>(
    forward: T,
    expiry: T,
    cut: T,
    quotes: &[VarianceSwapStrikeQuote<T>],
    corridor: Option<(T, T)>,
    with_gamma: bool,
) -> (T, T, T) {
    if quotes.len() < 2 || expiry.val() <= 0. {
        return (T::zero(), T::zero(), T::zero());
    }
    // Parity cancels the choice of cut. Use a quoted strike so each panel
    // needs just one wing, even when the requested cut falls between quotes.
    let idx = quotes
        .partition_point(|q| q.strike.val() < cut.val())
        .min(quotes.len() - 1);
    let pivot = quotes[idx];
    let mut split = pivot.strike;
    let mut variance = pivot.implied_vol * pivot.implied_vol;
    let mut gamma = variance;
    let mut basis = T::zero();
    if let Some((lo, hi)) = corridor {
        let v_lo = boundary_vol(quotes, lo, true);
        let v_hi = boundary_vol(quotes, hi, false);
        let width = hi.val() - lo.val();
        if lo.val() > 0. && width <= lo.val() * 1e-3 {
            let min_vol = quotes
                .iter()
                .filter(|q| lo.val() < q.strike.val() && q.strike.val() < hi.val())
                .fold(v_lo.val().min(v_hi.val()), |v, q| {
                    v.min(q.implied_vol.val())
                });
            if width / lo.val() <= 0.1 * min_vol * expiry.val().sqrt() {
                return (
                    narrow_corridor(forward, expiry, lo, hi, quotes),
                    T::zero(),
                    T::zero(),
                );
            }
        }
        let left = |upper| flat_tail(forward, lo, v_lo, expiry, upper);
        let right = |upper| flat_tail(forward, hi, v_hi, expiry, upper);
        // Avoid subtracting two large complementary tails in a one-sided corridor.
        if hi.val() <= forward.val() {
            split = hi;
        } else if lo.val() >= forward.val() {
            split = lo;
        }
        variance = if hi.val() <= split.val() {
            right(false) - left(false)
        } else if lo.val() >= split.val() {
            left(true) - right(true)
        } else {
            variance - left(false) - right(true)
        };
    }

    let root_t = expiry.sqrt();
    let standard = gauss_legendre(16);
    let steep = std::cell::LazyCell::new(|| gauss_legendre(64));
    for pair in quotes.windows(2) {
        let (p, q) = (pair[0], pair[1]);
        let dv = q.implied_vol - p.implied_vol;
        if dv.val() == 0. && !dv.has_nonzero_derivative_lanes() {
            continue;
        }
        let (lo, hi) = match corridor {
            Some((a, b)) => (a.max_val(p.strike), b.min_val(q.strike)),
            None => (p.strike, q.strike),
        };
        if hi.val() <= lo.val() {
            continue;
        }
        let side = if lo.val() < split.val() { -1. } else { 1. };
        let width = q.strike - p.strike;
        // The transition near the forward can be much narrower than the wings.
        let high = p.implied_vol.val().max(q.implied_vol.val());
        let rule = if dv.val().abs() > 0.5 * high {
            &*steep
        } else {
            &standard
        };
        let u = ((forward.val() - p.strike.val()) / width.val()).clamp(0., 1.);
        let local = 2. * root_t.val() * (p.implied_vol.val() + u * dv.val());
        let spread = 8. * root_t.val() * high;
        let clip = |k: T| lo.max_val(hi.min_val(k));
        let bounds = [
            lo,
            clip(forward * (-spread).exp()),
            clip(forward * (-local).exp()),
            clip(forward),
            clip(forward * local.exp()),
            clip(forward * spread.exp()),
            hi,
        ];
        for panel in bounds.windows(2) {
            let (a, b) = (panel[0], panel[1]);
            if b.val() <= a.val() {
                continue;
            }
            let change = dv * ((b - a) / width) * side;
            for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
                let k = a + (b - a) * (0.5 * (1. + x));
                let vol = p.implied_vol + dv * ((k - p.strike) / width);
                let std = vol * root_t;
                let weight = change * vol * w;
                if std.val() == 0. {
                    if (forward.val() - k.val()) * side > 0. {
                        variance += weight;
                        gamma += weight;
                    }
                    continue;
                }
                let ratio = forward.val() / k.val();
                let m = if (1e-50..=1e50).contains(&k.val())
                    && ratio.is_normal()
                    && (ratio - 1.).abs() > 1e-8
                {
                    (forward / k).ln()
                } else {
                    ql_math::scaled_math::log_ratio(forward, k)
                } / std;
                let d2 = (m - std * 0.5) * side;
                let p = d2.norm_cdf();
                variance += weight * p;
                if with_gamma {
                    let q = ((m + std * 0.5) * side).norm_cdf();
                    gamma += weight * q;
                    // The common pivot cancels exactly, including its rounding.
                    let diff = if std.val() < 0.01 || p.val().min(q.val()) > 0.99 {
                        ql_math::normal_cdf_increment(d2, std * side)
                    } else {
                        q - p
                    };
                    basis -= weight * diff;
                }
            }
        }
    }
    (variance, gamma, basis)
}

/// Annual variance and volatility from a linear strike smile with flat wings.
/// Put-call parity makes the value independent of the chosen cut strike.
pub fn replicate_variance_swap_fair_strike<T: Real>(
    spot: T,
    rate: T,
    div_yield: T,
    expiry: T,
    cut_strike: T,
    quotes: &[VarianceSwapStrikeQuote<T>],
) -> (T, T) {
    let forward = spot * ((rate - div_yield) * expiry).exp();
    let (variance, _, _) = replicate_strip(forward, expiry, cut_strike, quotes, None, false);
    (variance, variance.max_val(T::zero()).sqrt())
}

pub fn variance_swap_npv<T: Real>(
    notional_vega: T,
    strike_vol: T,
    fair_variance: T,
    discount_factor: T,
) -> T {
    quoted_vega_amount(notional_vega, strike_vol, fair_variance, discount_factor)
}

// N (V/K − K) / 2. Only the floating leg carries reciprocal curvature.
pub(super) fn quoted_vega_amount<T: Real>(n: T, strike: T, v: T, units: T) -> T {
    let k = strike.val();
    if k == 0. || !k.is_finite() {
        return T::from_f64(f64::NAN);
    }
    let half = ScaledJetCoeff::from_f64(0.5);
    let w = half / k;
    let one = T::one();
    if !strike.has_nonzero_derivative_lanes() && (k * k).is_normal() {
        return sum_products(&[(w, [n, units, v - k * k])]);
    }
    let fixed = if (k * k).is_normal() {
        // Preserve the rounded strike square used by a par quote.
        (-w, [n, units, T::from_f64(k * k), one, one])
    } else {
        (-half, [n, units, T::from_f64(k), one, one])
    };
    let floating = (w, [n, units, v, one, one]);
    if !strike.has_nonzero_derivative_lanes() {
        return sum_products(&[floating, fixed]);
    }
    if T::has_nested_derivatives() {
        return n * units * ((v - strike * strike) / strike) * 0.5;
    }
    let dk = strike - k;
    sum_products(&[
        floating,
        fixed,
        (-half, [n, units, dk, one, one]),
        (-w / k, [n, units, v, dk, one]),
        (w / k / k, [n, units, v, dk, dk]),
    ])
}

pub fn heston_analytical_fair_variance<T: Real>(v0: T, kappa: T, theta: T, expiry: T) -> T {
    ql_models::mean_reverting_average(v0, theta, kappa * expiry)
}

/// Second-order approximation to E[√V]. A nonnegative V with zero mean is
/// deterministic. The approximation can be poor for dispersed positive V.
pub fn volatility_swap_convexity_adjustment<T: Real>(fair_variance: T, var_of_var: T) -> T {
    if fair_variance.val() == 0. && var_of_var.val() == 0. {
        return T::zero();
    }
    let root = fair_variance.sqrt();
    root - (var_of_var / root / fair_variance) * 0.125
}

pub fn heston_integrated_variance_var<T: Real>(
    v0: T,
    kappa: T,
    theta: T,
    sigma_v: T,
    expiry: T,
) -> T {
    ql_models::variance_of_cir_average(v0, kappa, theta, sigma_v, expiry).max_val(T::zero())
}
pub fn heston_volatility_swap_fair_strike<T: Real>(
    v0: T,
    kappa: T,
    theta: T,
    sigma_v: T,
    expiry: T,
) -> T {
    volatility_swap_convexity_adjustment(
        heston_analytical_fair_variance(v0, kappa, theta, expiry),
        heston_integrated_variance_var(v0, kappa, theta, sigma_v, expiry),
    )
}
pub fn bates_analytical_fair_variance_qv<T: Real>(p: &ql_models::BatesParams<T>, expiry: T) -> T {
    let unit = ScaledJetCoeff::from_f64(1.);
    heston_analytical_fair_variance(p.heston.v0, p.heston.kappa, p.heston.theta, expiry)
        + sum_products(&[
            (unit, [p.lambda, p.mu_j, p.mu_j]),
            (unit, [p.lambda, p.sigma_j, p.sigma_j]),
        ])
}
pub fn bates_analytical_fair_variance_log<T: Real>(p: &ql_models::BatesParams<T>, expiry: T) -> T {
    let base = heston_analytical_fair_variance(p.heston.v0, p.heston.kappa, p.heston.theta, expiry);
    if p.lambda.val() == 0. && !p.lambda.has_nonzero_derivative_lanes() {
        return base;
    }
    let drift = ql_models::merton_log_drift(p.mu_j, p.sigma_j * p.sigma_j * 0.5);
    base - p.lambda * drift * 2.
}

#[allow(clippy::too_many_arguments)]
pub fn replicate_corridor_variance_swap_fair_strike<T: Real>(
    spot: T,
    rate: T,
    div_yield: T,
    expiry: T,
    cut_strike: T,
    lower_barrier: T,
    upper_barrier: T,
    quotes: &[VarianceSwapStrikeQuote<T>],
) -> (T, T) {
    if lower_barrier.val() >= upper_barrier.val() {
        return (T::zero(), T::zero());
    }
    let forward = spot * ((rate - div_yield) * expiry).exp();
    let (variance, _, _) = replicate_strip(
        forward,
        expiry,
        cut_strike,
        quotes,
        Some((lower_barrier, upper_barrier)),
        false,
    );
    (variance, variance.max_val(T::zero()).sqrt())
}

#[derive(Clone, Debug, PartialEq)]
pub struct GammaSwapAndVarOptionSpec<T: Real = f64> {
    pub spot: T,
    pub rate: T,
    pub div_yield: T,
    pub expiry: T,
    pub cut_strike: T,
    pub variance_strike: T,
    pub quotes: Vec<VarianceSwapStrikeQuote<T>>,
    pub heston: ql_models::HestonParams<T>,
    pub is_variance_call: bool,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GammaSwapAndVarOptionReport<T: Real> {
    pub fair_variance_strike: T,
    pub fair_gamma_swap_strike: T,
    pub variance_gamma_skew_spread: T,
    pub variance_option_price: T,
    pub expected_realized_variance: T,
    pub std_realized_variance: T,
}

pub fn price_gamma_swap_and_variance_option<T: Real>(
    spec: &GammaSwapAndVarOptionSpec<T>,
) -> GammaSwapAndVarOptionReport<T> {
    let forward = spec.spot * ((spec.rate - spec.div_yield) * spec.expiry).exp();
    let (fair_var, gamma, basis) = replicate_strip(
        forward,
        spec.expiry,
        spec.cut_strike,
        &spec.quotes,
        None,
        true,
    );
    let fair_gamma = gamma.max_val(T::zero());
    let skew_spread = if gamma.val() < 0. { fair_var } else { basis };
    let t = spec.expiry.max_val(T::zero());
    let h = spec.heston;
    let mean_rv = heston_analytical_fair_variance(h.v0, h.kappa, h.theta, t);
    // Factor out vol of variance to retain its ATM right derivative at zero.
    let unit_var = heston_integrated_variance_var(h.v0, h.kappa, h.theta, T::one(), t);
    let std_rv = h.sigma_v.abs() * unit_var.sqrt();
    let sigma_ln = if mean_rv.val() == 0. {
        T::zero()
    } else if std_rv.val() > mean_rv.val() {
        let inv = mean_rv / std_rv;
        (ql_math::scaled_math::log_ratio(std_rv, mean_rv) * 2. + (inv * inv).ln_1p()).sqrt()
    } else {
        let cv = std_rv / mean_rv;
        cv * log_ratio(cv * cv).sqrt()
    };
    let var_opt = black76_price(
        mean_rv,
        spec.variance_strike,
        sigma_ln,
        T::one(),
        (-spec.rate * t).exp(),
        spec.is_variance_call,
    );

    GammaSwapAndVarOptionReport {
        fair_variance_strike: fair_var,
        fair_gamma_swap_strike: fair_gamma,
        variance_gamma_skew_spread: skew_spread,
        variance_option_price: var_opt,
        expected_realized_variance: mean_rv,
        std_realized_variance: std_rv,
    }
}
