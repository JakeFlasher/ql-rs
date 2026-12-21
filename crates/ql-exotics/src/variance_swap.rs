use ql_ad::Real;
use ql_math::{
    ou_moments::{
        decay_moment2, decay_ratio, integrated_b_product, integrated_decay_square, log_ratio,
    },
    quadrature::gauss_legendre,
};
use ql_vol::black76_price;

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
        let m = if (f.val() - k.val()).abs() < 0.5 * k.val() {
            ((f - k) / k).ln_1p()
        } else {
            (f / k).ln()
        };
        let u = m / std;
        let d2 = u - std * 0.5;
        let probability = (d2 * side).norm_cdf();
        if std.val() < 0.01 && u.val().abs() <= 40. {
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
            let boundary = f / k * ((d2 + std) * side).norm_cdf() - probability;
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
) -> (T, T) {
    if quotes.len() < 2 || expiry.val() <= 0. {
        return (T::zero(), T::zero());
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
    if let Some((lo, hi)) = corridor {
        let v_lo = boundary_vol(quotes, lo, true);
        let v_hi = boundary_vol(quotes, hi, false);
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
                let m = (forward / k).ln() / std;
                variance += weight * ((m - std * 0.5) * side).norm_cdf();
                if with_gamma {
                    gamma += weight * ((m + std * 0.5) * side).norm_cdf();
                }
            }
        }
    }
    (variance, gamma)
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
    let (variance, _) = replicate_strip(forward, expiry, cut_strike, quotes, None, false);
    (variance, variance.max_val(T::zero()).sqrt())
}

pub fn variance_swap_npv<T: Real>(
    notional_vega: T,
    strike_vol: T,
    fair_variance: T,
    discount_factor: T,
) -> T {
    discount_factor
        * (notional_vega / (strike_vol * 2.0))
        * (fair_variance - strike_vol * strike_vol)
}

pub fn heston_analytical_fair_variance<T: Real>(v0: T, kappa: T, theta: T, expiry: T) -> T {
    let u = kappa * expiry;
    if u.val().abs() <= 0.5 {
        v0 + (theta - v0) * (u * decay_moment2(u))
    } else {
        theta + (v0 - theta) * decay_ratio(u)
    }
}

pub fn volatility_swap_convexity_adjustment<T: Real>(fair_variance: T, var_of_var: T) -> T {
    let root = fair_variance.max_val(T::from_f64(1e-16)).sqrt();
    root - var_of_var / (root * root * root * 8.0)
}

pub fn heston_integrated_variance_var<T: Real>(
    v0: T,
    kappa: T,
    theta: T,
    sigma_v: T,
    expiry: T,
) -> T {
    if expiry.val() <= 0.0 {
        return T::zero();
    }
    let u = kappa * expiry;
    // The initial variance contributes exp(-u) times the product of the
    // decays for u and -u. Use its bounded form away from zero.
    let initial = if u.val().abs() <= 0.5 {
        (-u).exp() * integrated_b_product(u, -u, 1.)
    } else {
        (decay_ratio(u * 2.) - (-u).exp()) * 2. / u / u
    };
    let value =
        sigma_v * sigma_v * expiry * ((v0 - theta) * initial + theta * integrated_decay_square(u));
    value.max_val(T::zero())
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
    heston_analytical_fair_variance(p.heston.v0, p.heston.kappa, p.heston.theta, expiry)
        + p.lambda * (p.mu_j * p.mu_j + p.sigma_j * p.sigma_j)
}
pub fn bates_analytical_fair_variance_log<T: Real>(p: &ql_models::BatesParams<T>, expiry: T) -> T {
    heston_analytical_fair_variance(p.heston.v0, p.heston.kappa, p.heston.theta, expiry)
        + p.lambda * 2.0 * ((p.mu_j + p.sigma_j * p.sigma_j * 0.5).exp() - 1.0 - p.mu_j)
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
    let (variance, _) = replicate_strip(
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
    let (fair_var, gamma) = replicate_strip(
        forward,
        spec.expiry,
        spec.cut_strike,
        &spec.quotes,
        None,
        true,
    );
    let fair_gamma = gamma.max_val(T::zero());
    let skew_spread = fair_var - fair_gamma;
    let t = spec.expiry.max_val(T::zero());
    let h = spec.heston;
    let mean_rv = heston_analytical_fair_variance(h.v0, h.kappa, h.theta, t);
    // Factor out vol of variance to retain its ATM right derivative at zero.
    let unit_var = heston_integrated_variance_var(h.v0, h.kappa, h.theta, T::one(), t);
    let std_rv = h.sigma_v.abs() * unit_var.sqrt();
    let sigma_ln = if mean_rv.val() == 0. {
        T::zero()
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
