use ql_ad::Real;
use ql_math::ou_moments::{
    decay_moment2, decay_ratio, exponential_b, exponential_difference_square, exponential_moments,
    integrate_loadings, integrated_b_product, integrated_decay_square,
};
use ql_math::scaled_math::{forward_gap, log_ratio};

pub(crate) const GL8_NODES: [f64; 8] = [
    -0.9602898564975363,
    -0.7966664774136267,
    -0.525532409916329,
    -0.1834346424956498,
    0.1834346424956498,
    0.525532409916329,
    0.7966664774136267,
    0.9602898564975363,
];
pub(crate) const GL8_WEIGHTS: [f64; 8] = [
    0.10122853629037626,
    0.22238103445337448,
    0.31370664587788727,
    0.362683783378362,
    0.362683783378362,
    0.31370664587788727,
    0.22238103445337448,
    0.10122853629037626,
];

// Y = a X1 + b X2 is driven by a unit Brownian motion. Store its
// correlations directly, including when a and b are large and opposite
// shocks almost cancel.
#[derive(Clone, Copy)]
struct BergomiLoadings<T: Real> {
    a: T,
    b: T,
    first: T,
    second: T,
    spot: T,
}
impl<T: Real> BergomiLoadings<T> {
    fn rotated(self) -> bool {
        self.b.val().abs() > 4.
    }
}
fn zero_loading<T: Real>(p: &Bergomi2FParams<T>) -> bool {
    p.theta.val() == 0.5 && p.rho12.val() == -1.
}
fn bergomi_loadings<T: Real>(p: &Bergomi2FParams<T>) -> BergomiLoadings<T> {
    let a = T::one() - p.theta;
    let b = p.theta;
    let d = T::one() - b * 2.;
    let corr = T::one() + p.rho12;
    let norm = if zero_loading(p) {
        T::from_f64(if p.omega.val() == 0. { 1. } else { f64::NAN })
    } else {
        ((corr + (T::one() - p.rho12) * d * d) * 0.5).sqrt()
    };
    BergomiLoadings {
        a: a / norm,
        b: b / norm,
        first: (d + b * corr) / norm,
        second: (-d + a * corr) / norm,
        spot: (d * p.rho_s1 + b * (p.rho_s1 + p.rho_s2)) / norm,
    }
}

// D(u) = (exp(-x u) - exp(-y u))/(y-x). Integrate exp(-x u) D(u)
// and D(u)^2 on the unit interval before contracting the loadings.
fn decay_differences<T: Real>(x: T, y: T) -> (T, T) {
    let gap = y - x;
    let xy = x + y;
    if gap.val().abs() <= 0.25 {
        return (
            exponential_b(x * 2., gap, 1.),
            exponential_difference_square(xy, gap),
        );
    }
    if x.val().min(y.val()) > 40. {
        let cross = T::one() / x / xy * 0.5;
        return (cross, cross / y);
    }
    let a = decay_ratio(x * 2.);
    let b = decay_ratio(xy);
    (
        (a - b) / gap,
        (a + decay_ratio(y * 2.) - b * 2.) / gap / gap,
    )
}

fn bergomi_covariance<T: Real>(p: &Bergomi2FParams<T>, w: BergomiLoadings<T>, t: T) -> [T; 3] {
    let (x, y) = (p.k1 * t, p.k2 * t);
    if !w.rotated() {
        return [
            bg_j(p.k1 * 2., t),
            p.rho12 * bg_j(p.k1 + p.k2, t),
            bg_j(p.k2 * 2., t),
        ];
    }
    let z = w.b * (y - x);
    let (c, d) = decay_differences(x, y);
    let yy = decay_ratio(x * 2.) + z * (z * d - w.second * c * 2.);
    let y2 = w.second * decay_ratio(x + y) + z * ((y - x) * d - c);
    [yy * t, y2 * t, bg_j(p.k2 * 2., t)]
}

fn shifted_exponential<T: Real>(x: T, y: T) -> T {
    if x.val() <= y.val() {
        (-x).exp() * (x - y).exp_m1()
    } else {
        -(-y).exp() * (y - x).exp_m1()
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Bergomi2FParams<T: Real = f64> {
    pub xi0: T,
    pub omega: T,
    pub theta: T,
    pub k1: T,
    pub k2: T,
    pub rho12: T,
    pub rho_s1: T,
    pub rho_s2: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BergomiForwardStartAndVarStripSpec<T: Real = f64> {
    pub params: Bergomi2FParams<T>,
    pub xi_long_run: T,
    pub xi_curve_decay: T,
    pub forward_start_t1: T,
    pub expiry_t2: T,
    pub log_moneyness_k: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BergomiForwardStartAndVarStripReport<T: Real = f64> {
    pub spot_start_implied_vol: T,
    pub forward_start_implied_vol: T,
    pub forward_variance_swap_fair_vol: T,
    pub volatility_swap_fair_strike: T,
    pub vol_swap_convexity_spread_bps: T,
    pub spot_start_atm_skew: T,
    pub forward_start_atm_skew: T,
    /// Flat-variance first-order SSR over the forward tenor (Smile Dynamics IV, §3).
    /// Reported in `[1, 2]`, including for mixed signs where monotonicity need
    /// not hold. Zero equity correlations use the equal-correlation limit.
    /// Zero vol-of-vol uses 1.
    pub bergomi_skew_stickiness_ratio_ssr: T,
}
pub fn evaluate_bergomi_forward_start_and_var_strip<T: Real>(
    s: &BergomiForwardStartAndVarStripSpec<T>,
) -> BergomiForwardStartAndVarStripReport<T> {
    let t1 = s.forward_start_t1.max_val(T::zero());
    let t2 = s.expiry_t2.max_val(t1 + T::from_f64(1e-8));
    let tau = (t2 - t1).max_val(T::from_f64(1e-8));
    let kap = s.xi_curve_decay.max_val(T::zero());
    let xi_at = |u: T| {
        let x = -kap * u;
        s.params.xi0 * x.exp() - s.xi_long_run * x.exp_m1()
    };
    let m1 = crate::heston::mean_reverting_average(xi_at(t1), s.xi_long_run, kap * tau);
    let w = bergomi_loadings(&s.params);
    let [sig11, sig12, sig22] = bergomi_covariance(&s.params, w, t1);
    let omega2 = s.params.omega * s.params.omega;
    // Resolve each short exponential near the forward start. After forty
    // decay times its contribution falls below double precision.
    let speeds = [
        s.params.k1.val() * tau.val(),
        s.params.k2.val() * tau.val(),
        kap.val() * tau.val(),
    ];
    let mut ends = speeds.map(|r| if r > 40. { 40. / r } else { 1. });
    ends.sort_by(f64::total_cmp);
    let mut points = Vec::new();
    let mut left = 0.;
    let mut scale = 0.0_f64;
    for right in ends.into_iter().chain([1.]) {
        if right <= left {
            continue;
        }
        let width = right - left;
        let exposure = speeds
            .into_iter()
            .filter(|r| r * left < 39.99)
            .fold(0., f64::max)
            * width;
        let n = if exposure <= 1.5 {
            8
        } else if exposure <= 8. {
            16
        } else {
            32
        };
        let rule = ql_math::quadrature::gauss_legendre(n);
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let u = tau * (left + width * ((node + 1.) * 0.5));
            let (x, y) = (s.params.k1 * u, s.params.k2 * u);
            let (e1, e2) = if w.rotated() {
                ((-x).exp(), w.b * shifted_exponential(x, y))
            } else {
                (w.a * (-x).exp(), w.b * (-y).exp())
            };
            let xi = xi_at(t1 + u);
            scale = scale.max(xi.val().abs());
            points.push((xi, weight * width * 0.5, e1, e2));
        }
        left = right;
    }
    // Integrate covariance directly in relative variance units.
    if scale > 0. {
        for (xi, _, _, _) in &mut points {
            *xi = *xi / scale;
        }
    }
    let mut m2 = T::zero();
    let mut m1_q = T::zero();
    for (i, &(xi, wi, a, b)) in points.iter().enumerate() {
        m1_q += xi * wi;
        let v1 = sig11 * a + sig12 * b;
        let v2 = sig12 * a + sig22 * b;
        for (j, &(xj, wj, c, d)) in points[..=i].iter().enumerate() {
            let covariance = omega2 * (v1 * c + v2 * d);
            let weight = if i == j { wi * wj } else { wi * wj * 2. };
            m2 += xi * xj * covariance.exp_m1() * weight;
        }
    }
    let nu = if zero_loading(&s.params) && s.params.omega.val() != 0. {
        T::from_f64(f64::NAN)
    } else if m1_q.val() == 0. {
        T::zero()
    } else {
        (m2 / (m1_q * m1_q)).max_val(T::zero()).ln_1p()
    };
    let fair = m1.max_val(T::zero()).sqrt();
    let exp_neg_nu_8 = (-nu * 0.125).exp();
    let vfair = fair * exp_neg_nu_8;
    let mut fwd_p = s.params;
    fwd_p.xi0 = m1;
    let (atm, skew, curv) = bergomi_2f_smile_moments_bg(&fwd_p, tau);
    let fsa = atm * exp_neg_nu_8;
    let fss = skew * exp_neg_nu_8;
    let fsc = curv + fair * nu / (T::from_f64(4.0) * tau);
    let fs_raw = fsa
        + fss * s.log_moneyness_k
        + T::from_f64(0.5) * fsc * s.log_moneyness_k * s.log_moneyness_k;
    let m1_spot = crate::heston::mean_reverting_average(s.params.xi0, s.xi_long_run, kap * t2);
    let mut spot_p = s.params;
    spot_p.xi0 = m1_spot;
    let (spot_atm, spot_skew, spot_curv) = bergomi_2f_smile_moments_bg(&spot_p, t2);
    let spot_iv = spot_atm
        + spot_skew * s.log_moneyness_k
        + T::from_f64(0.5) * spot_curv * s.log_moneyness_k * s.log_moneyness_k;
    let fs_iv = fs_raw;
    let (x, y) = (s.params.k1 * tau, s.params.k2 * tau);
    let (fi_1, fi_2) = (decay_ratio(x), decay_ratio(y));
    let (i2_1, i2_2) = (decay_moment2(x), decay_moment2(y));
    let (w1, w2) = (s.params.omega * w.a, s.params.omega * w.b);
    let (numerator, denominator, denom_scale) = if w.rotated() {
        let slide = w2 * s.params.rho_s2 * (y - x);
        let common = s.params.omega * w.spot;
        let d = slide * bg_cross(x, y);
        (
            common * fi_1 - slide * exponential_b(x, y - x, 1.),
            common * i2_1 - d,
            common.val().abs() * i2_1.val().abs() + d.val().abs(),
        )
    } else {
        let (a, b) = (w1 * s.params.rho_s1, w2 * s.params.rho_s2);
        (
            a * fi_1 + b * fi_2,
            a * i2_1 + b * i2_2,
            a.val().abs() * i2_1.val().abs() + b.val().abs() * i2_2.val().abs(),
        )
    };
    let ssr_raw = if denominator.val().abs() <= 1e-15 * denom_scale {
        if numerator.val().abs() <= 1e-15 * denom_scale {
            // Symmetric zero-correlation limit rho_s1 = rho_s2 -> 0 avoids 0/0 NaN.
            let w_denom = w1 * i2_1 + w2 * i2_2;
            if w_denom.val() != 0. {
                (w1 * fi_1 + w2 * fi_2) / w_denom
            } else {
                T::one()
            }
        } else if numerator.val() > 0.0 {
            T::from_f64(2.0)
        } else {
            T::one()
        }
    } else {
        numerator / denominator
    };
    let ssr = ssr_raw.max_val(T::one()).min_val(T::from_f64(2.0));
    BergomiForwardStartAndVarStripReport {
        spot_start_implied_vol: spot_iv,
        forward_start_implied_vol: fs_iv,
        forward_variance_swap_fair_vol: fair,
        volatility_swap_fair_strike: vfair,
        vol_swap_convexity_spread_bps: fair * (-nu * 0.125).exp_m1() * -10000.,
        spot_start_atm_skew: spot_skew,
        forward_start_atm_skew: fss,
        bergomi_skew_stickiness_ratio_ssr: ssr,
    }
}
fn bg_j<T: Real>(a: T, t: T) -> T {
    t * decay_ratio(a * t)
}
// J_x(u)=(1-exp(-xu))/x. The integral of J_x(u) J_y(1-u) on
// [0,1] is the negative divided difference of decay_moment2.
// Its centered series also retains both rate derivatives at a tie.
pub(super) fn bg_cross<T: Real>(x: T, y: T) -> T {
    if (x.val() - y.val()).abs() > 0.5 {
        return (decay_moment2(x) - decay_moment2(y)) / (y - x);
    }
    let moments = exponential_moments(x * 0.5 + y * 0.5);
    let half = (x - y) * 0.5;
    let d2 = half * half;
    let mut sum = T::zero();
    for j in (0..=7).rev() {
        let n = 2 * j + 1;
        sum = (moments[n] - moments[n + 1]) + sum * d2 / ((n + 1) * (n + 2)) as f64;
    }
    sum
}

fn bg_kernel_integrals_generic<T: Real>(k1: T, k2: T, expiry: T) -> [T; 8] {
    let (x, y) = (k1 * expiry, k2 * expiry);
    [
        decay_moment2(x),
        decay_moment2(y),
        integrated_decay_square(x),
        integrated_decay_square(y),
        integrated_b_product(x, y, 1.),
        bg_cross(x, x),
        bg_cross(y, y),
        bg_cross(x, y),
    ]
}

#[inline]
fn bg_kernel_integrals<T: Real>(k1: T, k2: T, expiry: T) -> [T; 8] {
    if !k1.has_nonzero_derivative_lanes()
        && !k2.has_nonzero_derivative_lanes()
        && !expiry.has_nonzero_derivative_lanes()
    {
        let vals = bg_kernel_integrals_generic(k1.val(), k2.val(), expiry.val());
        vals.map(T::from_f64)
    } else {
        bg_kernel_integrals_generic(k1, k2, expiry)
    }
}

// When opposing factors nearly cancel, integrate their difference
// directly. Splitting at 1/2 resolves the exponential at both endpoints.
fn bg_offset_integrals<T: Real>(
    p: &Bergomi2FParams<T>,
    w: BergomiLoadings<T>,
    x: T,
    y: T,
) -> (T, T) {
    let mut xx = T::zero();
    let mut mu = T::zero();
    let gap = y - x;
    let parts = |u: f64| {
        let first = bg_j(x, T::from_f64(u));
        let shift = -w.b * gap * exponential_b(x, gap, u);
        (
            first * first + shift * (first * w.second * 2. + shift),
            w.spot * first + p.rho_s2 * shift,
        )
    };
    integrate_loadings(x.val().min(y.val()), 0.5, |u, q| {
        let (a, l) = parts(u);
        let (b, r) = parts(1. - u);
        xx += (a + b) * q;
        mu += (l + r) * (l + r) * (q * 0.5);
    });
    (xx, mu)
}

/// The normalized loading is undefined at theta=1/2 and rho12=-1.
/// This gives NaN for nonzero vol-of-vol and the flat smile at zero.
pub fn bergomi_2f_smile_moments_bg<T: Real>(p: &Bergomi2FParams<T>, expiry: T) -> (T, T, T) {
    let w = bergomi_loadings(p);
    if p.xi0.val() <= 0. || expiry.val() <= 0. {
        return (p.xi0.max_val(T::zero()).sqrt(), T::zero(), T::zero());
    }
    let s0 = p.xi0.sqrt();
    let w0 = p.xi0 * expiry;
    let (x, y) = (p.k1 * expiry, p.k2 * expiry);
    let [i1, i2, k11, k22, k12, c11, c22, c12] = bg_kernel_integrals(p.k1, p.k2, expiry);
    let (a, b) = (w.a * p.rho_s1, w.b * p.rho_s2);
    // Bayer, Friz and Gatheral (7.2–7.3), (A.3) for a flat forward
    // variance. Both factors in C_mu are equity/variance covariances.
    // Use unit time throughout so the small-T powers cancel analytically.
    let leverage = if w.rotated() {
        w.spot * i1 - b * (y - x) * c12
    } else {
        a * i1 + b * i2
    };
    let (cxx, cmu) = if w.rotated() && (x.val() - y.val()).abs() < 0.5 * (1. + x.val().min(y.val()))
    {
        bg_offset_integrals(p, w, x, y)
    } else {
        (
            w.a * w.a * k11 + w.b * w.b * k22 + w.a * w.b * p.rho12 * k12 * 2.,
            (a * a * (k11 + c11) + b * b * (k22 + c22)) * 0.5 + a * b * (k12 + c12),
        )
    };
    ql_vol::bergomi_bg::smile_moments(s0, w0, expiry, p.omega, leverage, cxx, cmu)
}
#[inline]
fn bergomi_bg_strike_vol<T: Real>(a: T, s: T, c: T, forward: T, strike: T, floor: T) -> T {
    if !(forward.val() > 0.0 && strike.val() > 0.0) {
        return (a * f64::NAN)
            + (s * f64::NAN)
            + (c * f64::NAN)
            + (forward * f64::NAN)
            + (strike * f64::NAN);
    }
    let k = log_ratio(strike, forward);
    let raw = a + s * k + c * k * k * 0.5;
    if raw.val().is_nan() {
        raw
    } else {
        raw.max_val(floor)
    }
}

pub fn bergomi_2f_implied_vol_bg<T: Real>(
    p: &Bergomi2FParams<T>,
    forward: T,
    strike: T,
    expiry: T,
) -> T {
    let (a, s, c) = bergomi_2f_smile_moments_bg(p, expiry);
    bergomi_bg_strike_vol(a, s, c, forward, strike, T::from_f64(1e-8))
}

/// Evaluates the Bergomi-Guyon 2-factor implied volatility expansion across a strip of
/// strikes at a shared `forward` and `expiry`, hoisting the strike-independent smile
/// moments `(atm, skew, curvature)` once for all strikes.
pub fn bergomi_2f_implied_vol_strip_bg<T: Real>(
    p: &Bergomi2FParams<T>,
    forward: T,
    strikes: &[T],
    expiry: T,
) -> Vec<T> {
    if strikes.is_empty() {
        return Vec::new();
    }
    let (a, s, c) = bergomi_2f_smile_moments_bg(p, expiry);
    let floor = T::from_f64(1e-8);
    strikes
        .iter()
        .map(|&strike| bergomi_bg_strike_vol(a, s, c, forward, strike, floor))
        .collect()
}
#[allow(clippy::too_many_arguments)]
pub fn bergomi_2f_mc_price<T: Real>(
    p: &Bergomi2FParams<T>,
    spot: T,
    strike: T,
    rate: T,
    div: T,
    expiry: T,
    n_steps: usize,
    n_paths: usize,
    is_call: bool,
    seed: u64,
) -> T {
    bergomi_simulation(
        p,
        (spot, strike, rate, div, expiry),
        n_steps.max(1),
        n_paths.max(1),
        is_call,
        seed,
        false,
    )
    .unwrap_or_else(|_| T::from_f64(f64::NAN))
}

fn bergomi_simulation<T: Real>(
    p: &Bergomi2FParams<T>,
    market: (T, T, T, T, T),
    steps: usize,
    paths: usize,
    is_call: bool,
    seed: u64,
    checked: bool,
) -> Result<T, &'static str> {
    let (spot, strike, rate, div, expiry) = market;
    if zero_loading(p) {
        return if p.omega.val() == 0. {
            Ok(ql_vol::black_scholes_price(
                spot,
                strike,
                p.xi0.sqrt(),
                expiry,
                rate,
                div,
                is_call,
            ))
        } else {
            Err("undefined normalized Bergomi loading")
        };
    }
    let dt = expiry / steps as f64;
    let w = bergomi_loadings(p);
    let (x, y) = (p.k1 * dt, p.k2 * dt);
    let e1 = (-x).exp();
    let e2 = (-y).exp();
    let shear = if w.rotated() {
        w.b * shifted_exponential(x, y)
    } else {
        T::zero()
    };

    // Keep the Cholesky order X1, X2, spot, then form the innovation of
    // Y=a X1+b X2 before updating the state. At opposite Brownian
    // correlations the independent X2 innovation is linear in the rate gap.
    let gap = y - x;
    let dt_sqrt = dt.sqrt();
    let r = p.rho12;
    let a = decay_ratio(x * 2.);
    let l21 = r * decay_ratio(x + y) / a.sqrt();
    let l31 = p.rho_s1 * decay_ratio(x) / a.sqrt();
    let (l22, l32, first) = if gap.val().abs() <= 0.25 * (1. + x.val().min(y.val())) {
        let (c, d) = decay_differences(x, y);
        let residual = d - c * c / a;
        let l22 = if r.val().abs() == 1. && !r.has_nonzero_derivative_lanes() {
            gap.abs() * residual.sqrt()
        } else {
            ((T::one() - r) * (T::one() + r) * decay_ratio(y * 2.) + r * r * gap * gap * residual)
                .max_val(T::zero())
                .sqrt()
        };
        let dc = decay_ratio(x) * c / a - exponential_b(x, gap, 1.);
        let l32 = ((p.rho_s2 - r * p.rho_s1) * decay_ratio(y) + r * p.rho_s1 * gap * dc) / l22;
        (l22, l32, (w.first * a - w.b * r * gap * c) / a.sqrt())
    } else {
        let l22 = (decay_ratio(y * 2.) - l21 * l21).max_val(T::zero()).sqrt();
        let l32 = (p.rho_s2 * decay_ratio(y) - l31 * l21) / l22;
        (l22, l32, w.a * a.sqrt() + w.b * l21)
    };
    let rem = T::one() - l31 * l31 - l32 * l32;
    if checked
        && [dt, a, l22, rem]
            .iter()
            .any(|z| !z.val().is_finite() || z.val() <= 0.)
    {
        return Err("singular or indefinite Bergomi innovation covariance");
    }
    let l33 = rem.max_val(T::zero()).sqrt();
    let (ly1, ly2) = if w.rotated() {
        (first * dt_sqrt, w.b * l22 * dt_sqrt)
    } else {
        (a.sqrt() * dt_sqrt, T::zero())
    };
    let [l21, l22, l31, l32, l33] = [l21, l22, l31, l32, l33].map(|z| z * dt_sqrt);
    let var_y_steps: Vec<T> = (0..steps)
        .map(|j| {
            let [u, c, v] = bergomi_covariance(p, w, dt * j as f64);
            if w.rotated() {
                u
            } else {
                w.a * w.a * u + w.b * w.b * v + w.a * w.b * c * 2.
            }
        })
        .collect();
    let discount = (-rate * expiry).exp();
    // Preserve the original 1e-4 cash smoothing at spot 100 in all units.
    let relative_strike = strike / spot;
    let rng = ql_math::PhiloxRng::new(seed);
    let mut total = T::zero();
    for path in 0..paths {
        let anti = path % 2 == 1;
        let id = (path / 2) as u64;
        let mut log_s = T::zero();
        let mut x1 = T::zero();
        let mut x2 = T::zero();
        for (j, &var_y) in var_y_steps.iter().enumerate() {
            let y_j = if w.rotated() { x1 } else { w.a * x1 + w.b * x2 };
            let xi_inst = (p.xi0 * (p.omega * y_j - p.omega * p.omega * var_y * 0.5).exp())
                .max_val(T::from_f64(1e-12));
            let v = xi_inst.sqrt();
            let draws = rng.normal4(id, j as u32);
            let sgn = if anti { -1.0 } else { 1.0 };
            let z1 = draws[0] * sgn;
            let z2 = draws[1] * sgn;
            let z3 = draws[2] * sgn;
            let dws = l31 * z1 + l32 * z2 + l33 * z3;
            log_s += (rate - div - xi_inst * 0.5) * dt + v * dws;
            x1 = x1 * e1 + x2 * shear + ly1 * z1 + ly2 * z2;
            x2 = x2 * e2 + l21 * z1 + l22 * z2;
        }
        let gap = forward_gap(T::one(), relative_strike, log_s, log_s.exp());
        let diff = if is_call { gap } else { -gap };
        let payoff = ql_ad::smooth_positive_part(diff, 1e-6).0;
        total += payoff * discount;
    }
    Ok(total / paths as f64 * spot)
}

/// Checked joint-innovation simulation; market is (spot, strike, rate, dividend yield, expiry).
/// Singular innovation covariances are excluded from this differentiable boundary.
pub fn try_bergomi_2f_mc_price<T: Real>(
    p: &Bergomi2FParams<T>,
    market: (T, T, T, T, T),
    n_steps: usize,
    n_paths: usize,
    is_call: bool,
    seed: u64,
) -> Result<T, &'static str> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let (spot, strike, rate, div, expiry) = market;
        if [
            spot, strike, rate, div, expiry, p.xi0, p.omega, p.theta, p.k1, p.k2, p.rho12,
            p.rho_s1, p.rho_s2,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || spot.val() <= 0.0
            || strike.val() <= 0.0
            || expiry.val() <= 0.0
            || p.xi0.val() <= 0.0
            || [p.rho12, p.rho_s1, p.rho_s2]
                .iter()
                .any(|x| x.val().abs() > 1.0)
            || n_steps == 0
            || n_paths == 0
            || n_steps.checked_mul(n_paths).is_none_or(|n| n > 100_000_000)
        {
            return Err("invalid Bergomi simulation inputs");
        }
        // A coarse OU step can damp an invalid Brownian correlation into a valid covariance.
        let (r, a, b) = (p.rho12.val(), p.rho_s1.val(), p.rho_s2.val());
        if (1. - r * r) * (1. - a * a) - (b - r * a).powi(2) < -64. * f64::EPSILON {
            return Err("indefinite Bergomi Brownian correlation");
        }
        let price = bergomi_simulation(p, market, n_steps, n_paths, is_call, seed, true)?;
        if !price.all_lanes_finite() {
            return Err("non-finite Bergomi simulation");
        }
        Ok(price)
    })
}
