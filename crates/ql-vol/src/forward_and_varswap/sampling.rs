//! Equal-interval log returns under square-root variance.
use super::ZhuLianDiscreteVarswapSpec;
use ql_ad::Real;
use ql_math::ou_moments::{
    cir_riccati_integrals, decay_ratio, exponential_b, mean_reverting_average,
};

// Choose a fixing interval uniformly. Return the continuous rate, the
// discrete-minus-continuous rate, and the variance of its average variance.
pub(super) fn heston_sampling<T: Real>(s: &ZhuLianDiscreteVarswapSpec<T>, carry: T) -> (T, T, T) {
    let v = s.initial_variance;
    let theta = s.long_run_variance;
    let k = s.mean_reversion_speed;
    let xi = s.vol_of_var;
    let t = s.maturity_years;
    let h = s.sampling_step_years;
    let q = k * h;
    let x = k * t;
    let b = decay_ratio(q);
    let mean = mean_reverting_average(v, theta, x);

    // For z = exp(-k t_i) at the left endpoint, average z, (1-z)/k,
    // and z(1-z)/k by geometric summation, including the k=0 limit.
    let z = decay_ratio(x) / b;
    let left = t - h;
    let a = left * exponential_b(q, k * left, 1.) / b;
    let e = (-q).exp();
    let cross = z * left * e * decay_ratio(k * left) / (T::one() + e);
    let [g, gi, _, _, j, ji] = cir_riccati_integrals(q);
    // Var(z) / k. At small k, use R(x) = D(2x)/D(x)² with D the
    // exponential average. R(x)−1 = x² gi(x) / (2 D(x)).
    let z_var = if x.val().abs() < 0.5 {
        let u = cir_riccati_integrals(x)[1] / (decay_ratio(x) * 2.);
        let w = gi / (b * 2.);
        z * z * k * (t * t * u - h * h * w) / (T::one() + q * q * w)
    } else {
        z * a - cross
    };
    let start_mean = v * z + theta * k * a;
    let spread = v - theta;
    let start_var =
        spread * spread * k * z_var + xi * xi * (v * cross + theta * (z_var + k * a * a) * 0.5);

    // Conditional on V_i, the random part of the interval average is
    // xi/h times the stochastic integral with kernel B_k(h-u). Its
    // variance and covariance with the return noise are affine in V_i.
    let variance = b * b * start_var + xi * xi * h * (start_mean * j + theta * q * ji);
    let leverage = s.spot_var_correlation * xi * (start_mean * g + theta * q * gi);
    let drift = carry - mean * 0.5;
    (
        mean,
        h * (drift * drift + variance * 0.25 - leverage),
        variance,
    )
}

// Sum a smooth function of a regular fixing or strike index. Keep the
// endpoints explicit. For dense strips use Euler–Maclaurin on the interior
// with successively wider quadrature panels towards the middle.
pub(super) fn uniform_sum<T: Real>(n: f64, term: impl Fn(f64) -> T) -> T {
    if !n.is_finite() {
        return T::from_f64(f64::NAN);
    }
    if n <= 1024. {
        return (0..n as usize).fold(T::zero(), |sum, i| sum + term(i as f64));
    }
    let last = n - 1.;
    let paired = |i: f64| term(i) + term(last - i);
    let mut sum = (0..128).fold(T::zero(), |s, i| s + paired(i as f64));
    let mut a: f64 = 128.;
    let first = (paired(a + 1.) - paired(a - 1.)) * 0.5;
    let third = (paired(a + 2.) - paired(a - 2.)) * 0.5 - first * 2.;
    sum += paired(a) * 0.5 - first / 12. + third * (11. / 720.);
    while a < last * 0.5 {
        let b = (a * 2.).min(last * 0.5);
        sum += super::unit_mean(16, |u| paired(a + (b - a) * u)) * (b - a);
        a = b;
    }
    sum
}
