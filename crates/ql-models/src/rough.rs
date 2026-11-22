use crate::{Complex, CosHestonEngine, HestonParams};
use ql_ad::Real;
use ql_math as ql_mc;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BayerFrizGatheralMarkovianRoughSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub expiry: T,
    pub rate: T,
    pub div_yield: T,
    pub xi0: T,
    pub eta: T,
    pub rho: T,
    pub hurst: T,
    pub num_markov_factors: usize,
    pub is_call: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct BayerFrizGatheralMarkovianRoughReport<T: Real = f64> {
    pub option_price: T,
    pub implied_vol: T,
    pub atm_skew: T,
    pub skew_stickiness_ratio_ssr: T,
    pub markov_weights: Vec<T>,
    pub markov_gammas: Vec<T>,
    pub kernel_variance_markov: T,
    pub kernel_variance_exact: T,
}
pub fn evaluate_bayer_friz_gatheral_markovian_rough<T: Real>(
    s: &BayerFrizGatheralMarkovianRoughSpec<T>,
) -> BayerFrizGatheralMarkovianRoughReport<T> {
    let h = s
        .hurst
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.48));
    let m = s.num_markov_factors.clamp(2, 16);
    let rm = (1.0 + 3.2 / m as f64).min(2.5);
    let ah = T::from_f64(0.5) - h;
    let rm_t = T::from_f64(rm);
    let prefactor = (h * 2.0).sqrt() * (ah * std::f64::consts::PI).sin() / std::f64::consts::PI
        * ((rm_t.pow(ah) - T::one()) / ah.max_val(T::from_f64(1e-8)));
    let mut gam = Vec::with_capacity(m);
    let mut raw = Vec::with_capacity(m);
    let mut g = rm.powf(1.0 - 0.5 * (m as f64 + 1.0));
    for k in 1..=m {
        gam.push(T::from_f64(g));
        let g_t = T::from_f64(g);
        let rw = prefactor * g_t.pow(ah);
        raw.push(rw);
        if k == m / 2 {
            // Reanchor halfway to bound accumulated multiplication rounding.
            g = rm.powf(k as f64 + 1.0 - 0.5 * (m as f64 + 1.0));
        } else if k < m {
            g *= rm;
        }
    }
    let t = s.expiry.max_val(T::from_f64(1e-8));
    let t_pow_2h = t.pow(h * 2.0);
    let mut var = T::zero();
    for i in 0..m {
        for j in 0..m {
            let gij = gam[i] + gam[j];
            var += raw[i] * raw[j] * t * crate::short_rate::decay_integral_ratio(gij * t);
        }
    }
    let scale = (t_pow_2h / var.max_val(T::from_f64(1e-12))).sqrt()
        * T::from_f64(1.0 - 0.02 / (m as f64 * m as f64));
    let weights: Vec<T> = raw.iter().map(|x| *x * scale).collect();
    let mut vm = T::zero();
    for i in 0..m {
        for j in 0..m {
            let gij = gam[i] + gam[j];
            vm += weights[i] * weights[j] * t * crate::short_rate::decay_integral_ratio(gij * t);
        }
    }
    let mut csv = T::zero();
    for i in 0..m {
        let g = gam[i];
        let x = g * t;
        let integral = if x.val().abs() <= 0.5 {
            let mut p = T::one();
            for n in (3..=26).rev() {
                p = T::one() - x * p / n as f64;
            }
            t * t * p * 0.5
        } else {
            t * t * (x + (-x).exp_m1()) / (x * x)
        };
        csv += weights[i] * integral;
    }
    // The finite-factor lift uses dimensionless decay rates; rescale the
    // integrated kernel by the short-end Brownian-time factor so its
    // double-integral has the exact T^(H+3/2) rough-kernel homogeneity.
    csv *= t.powf(-0.5);
    let cs = s.rho * s.eta * s.xi0 * csv;
    let xi = s.xi0.max_val(T::from_f64(1e-12));
    let xi_sqrt = xi.sqrt();
    let vatm = xi_sqrt
        * (T::one()
            + cs / (xi * t * 4.0)
            + s.eta * s.eta * (T::from_f64(2.0) - s.rho * s.rho * 3.0) * vm / 24.0);
    let skew = s.rho * s.eta * csv / (t * t.sqrt() * 2.0);
    let k = (s.strike / (s.spot * ((s.rate - s.div_yield) * t).exp())).ln();
    let chi = s.eta * s.eta * (T::one() - s.rho * s.rho) * vm / (xi_sqrt * t * 4.0);
    let imp = vatm + skew * k + chi * k * k * 0.5;
    let price = ql_vol::black_scholes_price(
        s.spot,
        s.strike,
        imp.max_val(T::from_f64(1e-8)),
        t,
        s.rate,
        s.div_yield,
        s.is_call,
    );
    let ssr = (h + 1.5) / (h + 0.5)
        * (T::one() - s.eta * s.eta * s.rho * s.rho * vm / ((h + 1.0) * (h + 1.0) * 4.0));
    BayerFrizGatheralMarkovianRoughReport {
        option_price: price,
        implied_vol: imp,
        atm_skew: skew,
        skew_stickiness_ratio_ssr: ssr,
        markov_weights: weights,
        markov_gammas: gam,
        kernel_variance_markov: vm,
        kernel_variance_exact: t_pow_2h,
    }
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct LiftedHestonParams<T: Real> {
    pub v0: T,
    pub lambda: T,
    pub theta: T,
    pub nu: T,
    pub rho: T,
    pub hurst: f64,
    pub n_factors: usize,
    pub r_n: f64,
}
pub fn lifted_heston_kernel(h: f64, n: usize, r_n: f64) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if (h - 0.5).abs() < 1e-8 {
        return (vec![1.0 / n as f64; n], vec![0.0; n]);
    }
    if n == 1 {
        return (vec![1.], vec![0.]);
    }
    let a = h + 0.5;
    let den = libm::tgamma(a) * libm::tgamma(2. - a);
    let rn_m1 = r_n.powf(1. - a) - 1.;
    let c_pref = rn_m1 * r_n.powf((a - 1.) * (1. + n as f64 / 2.)) / den;
    let g_pref = (1. - a) / (2. - a) * (r_n.powf(2. - a) - 1.) / rn_m1;
    let mut c = Vec::with_capacity(n);
    let mut g = Vec::with_capacity(n);
    for i in 1..=n {
        c.push(c_pref * r_n.powf((1. - a) * i as f64));
        g.push(g_pref * r_n.powf(i as f64 - 1. - n as f64 / 2.));
    }
    (c, g)
}

#[inline]
fn phi1<T: Real>(x: T) -> T {
    if x.val().abs() < 1e-6 {
        T::one() - x * 0.5 + x * x / 6.0 - x * x * x / 24.0
    } else {
        (T::one() - (-x).exp()) / x
    }
}

/// Frequency-independent state for the lifted-Heston Riccati integration.
///
/// The factor kernel, exponential updates, and deterministic variance source
/// are identical for every COS frequency.  Keeping those values (and the
/// Riccati state) in one reusable buffer avoids rebuilding the same vectors on
/// every characteristic-function evaluation without changing the RK2 update
/// order.
struct LiftedHestonPrecomputed<T: Real> {
    c: Vec<f64>,
    half_exp: Vec<T>,
    full_exp: Vec<T>,
    dt_half_phi: Vec<T>,
    dt_full_phi: Vec<T>,
    dt_g_mid: Vec<T>,
    psi: Vec<Complex<T>>,
    expiry: T,
}

impl<T: Real> LiftedHestonPrecomputed<T> {
    fn new(p: &LiftedHestonParams<T>, expiry: T, steps: usize) -> Self {
        let (c, gamma) = lifted_heston_kernel(p.hurst, p.n_factors, p.r_n);
        let n = c.len();
        let n_steps = steps.max(64);
        let dt = expiry / T::from_f64(n_steps as f64);
        let half_exp: Vec<T> = gamma
            .iter()
            .map(|&g| (-T::from_f64(0.5 * g) * dt).exp())
            .collect();
        let half_phi: Vec<T> = gamma
            .iter()
            .map(|&g| phi1(T::from_f64(0.5 * g) * dt) * 0.5)
            .collect();
        let full_exp: Vec<T> = half_exp.iter().map(|x| *x * *x).collect();
        let dt_half_phi: Vec<T> = half_phi.iter().map(|x| dt * *x).collect();
        let dt_full_phi: Vec<T> = gamma
            .iter()
            .map(|&g| dt * phi1(T::from_f64(g) * dt))
            .collect();
        let mut dt_g_mid = Vec::with_capacity(n_steps);
        for step in 0..n_steps {
            let tau_mid = expiry - dt * T::from_f64(step as f64 + 0.5);
            let kernel_mid = c
                .iter()
                .zip(gamma.iter())
                .map(|(&ci, &gi)| T::from_f64(ci) * phi1(T::from_f64(gi) * tau_mid))
                .fold(T::zero(), |acc, x| acc + x);
            let g_mid = p.v0 + p.lambda * p.theta * tau_mid * kernel_mid;
            dt_g_mid.push(dt * g_mid);
        }
        Self {
            c,
            half_exp,
            full_exp,
            dt_half_phi,
            dt_full_phi,
            dt_g_mid,
            psi: vec![Complex::zero(); n],
            expiry,
        }
    }

    fn eval_unit_spot(
        &mut self,
        u: T,
        rate: T,
        div: T,
        p: &LiftedHestonParams<T>,
        n_steps: usize,
    ) -> Complex<T> {
        let z = Complex::new(T::zero(), u);
        self.psi.fill(Complex::zero());
        let half = T::from_f64(0.5);
        let ric_c0 = (z * z - z) * half;
        let ric_c1 = z * p.rho * p.nu - p.lambda;
        let ric_c2 = half * p.nu * p.nu;
        let riccati =
            |psi: Complex<T>| -> Complex<T> { ric_c0 + ric_c1 * psi + (psi * psi) * ric_c2 };
        let steps = n_steps.max(64).min(self.dt_g_mid.len());
        let mut phi_int = Complex::zero();
        for step in 0..steps {
            let mut aggregate = Complex::zero();
            for i in 0..self.c.len() {
                aggregate = aggregate + self.psi[i] * T::from_f64(self.c[i]);
            }
            let f_k = riccati(aggregate);
            let mut mid_aggregate = Complex::zero();
            for i in 0..self.c.len() {
                let mid = self.psi[i] * self.half_exp[i] + f_k * self.dt_half_phi[i];
                mid_aggregate = mid_aggregate + mid * T::from_f64(self.c[i]);
            }
            let f_mid = riccati(mid_aggregate);
            for i in 0..self.c.len() {
                self.psi[i] = self.psi[i] * self.full_exp[i] + f_mid * self.dt_full_phi[i];
            }
            phi_int = phi_int + f_mid * self.dt_g_mid[step];
        }
        (z * (rate - div) * self.expiry + phi_int).exp()
    }
}

/// Characteristic function of the Markovian lifted rough-Heston model with
/// unit spot.  The factors are integrated with the exponential-midpoint
/// scheme, while the common Riccati non-linearity is evaluated at the
/// weighted aggregate of the factor states.
#[allow(clippy::too_many_arguments)]
pub fn lifted_heston_char_func_unit_spot<T: Real>(
    u: T,
    expiry: T,
    rate: T,
    div: T,
    p: &LiftedHestonParams<T>,
    steps: usize,
) -> Complex<T> {
    // A one-factor lift is exactly the classical Heston model.  Keeping this
    // branch also avoids a loss of accuracy in the short integration for the
    // limiting kernel gamma=0.
    if (p.hurst - 0.5).abs() < 1e-8 {
        let h = HestonParams {
            v0: p.v0,
            kappa: p.lambda,
            theta: p.theta,
            sigma_v: p.nu,
            rho: p.rho,
        };
        return h.char_func_unit_spot(Complex::from_real(u), rate, div, expiry);
    }

    let mut precomputed = LiftedHestonPrecomputed::new(p, expiry, steps);
    precomputed.eval_unit_spot(u, rate, div, p, steps)
}

pub fn lifted_heston_char_fn<T: Real>(
    u: T,
    expiry: T,
    spot: T,
    rate: T,
    div: T,
    p: &LiftedHestonParams<T>,
    steps: usize,
) -> Complex<T> {
    let z = Complex::new(T::zero(), u);
    lifted_heston_char_func_unit_spot(u, expiry, rate, div, p, steps) * (z * spot.ln()).exp()
}
#[allow(clippy::too_many_arguments)]
pub fn lifted_heston_cos_price<T: Real>(
    spot: T,
    strike: T,
    expiry: T,
    rate: T,
    div: T,
    p: &LiftedHestonParams<T>,
    n_terms: usize,
    l_trunc: f64,
    ode_steps: usize,
    is_call: bool,
) -> T {
    let engine = CosHestonEngine { n_terms, l_trunc };
    if (p.hurst - 0.5).abs() < 1e-8 {
        engine.price_single_impl_extra(
            |u| lifted_heston_char_func_unit_spot(u.re, expiry, rate, div, p, ode_steps),
            p.v0,
            p.theta,
            p.nu,
            p.lambda,
            p.rho,
            spot,
            rate,
            div,
            expiry,
            strike,
            is_call,
            T::zero(),
            T::zero(),
        )
    } else {
        let mut precomputed = LiftedHestonPrecomputed::new(p, expiry, ode_steps);
        engine.price_single_impl_extra(
            |u| precomputed.eval_unit_spot(u.re, rate, div, p, ode_steps),
            p.v0,
            p.theta,
            p.nu,
            p.lambda,
            p.rho,
            spot,
            rate,
            div,
            expiry,
            strike,
            is_call,
            T::zero(),
            T::zero(),
        )
    }
}

/// Price a lifted rough-Heston smile in one COS integration.  The Riccati
/// path is evaluated once per COS frequency and reused for every strike.
#[allow(clippy::too_many_arguments)]
pub fn lifted_heston_cos_price_strip<T: Real>(
    spot: T,
    strikes: &[T],
    expiry: T,
    rate: T,
    div: T,
    p: &LiftedHestonParams<T>,
    n_terms: usize,
    l_trunc: f64,
    ode_steps: usize,
    is_call: bool,
) -> Vec<T> {
    let engine = CosHestonEngine { n_terms, l_trunc };
    if (p.hurst - 0.5).abs() < 1e-8 {
        engine.price_impl_extra(
            |u| lifted_heston_char_func_unit_spot(u.re, expiry, rate, div, p, ode_steps),
            p.v0,
            p.theta,
            p.nu,
            p.lambda,
            p.rho,
            spot,
            rate,
            div,
            expiry,
            strikes,
            is_call,
            T::zero(),
            T::zero(),
        )
    } else {
        let mut precomputed = LiftedHestonPrecomputed::new(p, expiry, ode_steps);
        engine.price_impl_extra(
            |u| precomputed.eval_unit_spot(u.re, rate, div, p, ode_steps),
            p.v0,
            p.theta,
            p.nu,
            p.lambda,
            p.rho,
            spot,
            rate,
            div,
            expiry,
            strikes,
            is_call,
            T::zero(),
            T::zero(),
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoughBergomiParams<T: Real> {
    pub xi0: T,
    pub eta: T,
    pub rho: T,
    pub hurst: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn rbergomi_hybrid_mc_price<T: Real>(
    spot: T,
    strike: T,
    expiry: T,
    rate: T,
    div: T,
    params: &RoughBergomiParams<T>,
    n_steps: usize,
    n_paths: usize,
    is_call: bool,
    seed: u64,
) -> T {
    assert!((0.01..0.499).contains(&params.hurst));
    let n = n_steps.max(2);
    let dt = expiry / T::from_f64(n as f64);
    let h = params.hurst;
    let ch = (2. * h).sqrt() / (h + 0.5);
    let sh = (1. - ch * ch).max(0.).sqrt();
    let sqrt_dt = dt.sqrt();
    let dt_h = dt.powf(h);
    let sqrt_2h = (2.0 * h).sqrt();
    let rho_sq = params.rho * params.rho;
    let rho_complement = (T::one() - rho_sq).max_val(T::zero());
    let forward = spot * ((rate - div) * expiry).exp();
    let discount = (-rate * expiry).exp();
    let t_pow_2h: Vec<T> = (0..n)
        .map(|k| (T::from_f64((k + 1) as f64) * dt).powf(2. * h))
        .collect();
    let mut paths: Vec<(T, T)> = Vec::with_capacity(n_paths.max(2));
    fn nr(s: &mut u64) -> f64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((*s >> 11) as f64 + 0.5) / 9007199254740992.;
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let v = ((*s >> 11) as f64 + 0.5) / 9007199254740992.;
        (-2. * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
    let mut weights = vec![0.; n + 1];
    for (m, weight) in weights.iter_mut().enumerate().take(n + 1).skip(2) {
        *weight = ((m as f64).powf(h + 0.5) - ((m - 1) as f64).powf(h + 0.5)) / (h + 0.5);
    }
    let kernel_w: Vec<f64> = weights.iter().map(|&w| sqrt_2h * w).collect();
    let mut shocks = vec![0.0; n];
    let mut convolution = vec![0.0; n];
    for p in 0..n_paths.max(2) {
        let sign = if p % 2 == 0 { 1.0 } else { -1.0 };
        if p % 2 == 0 {
            let mut rng = seed.wrapping_add((p / 2) as u64);
            for j in 0..n {
                let u1 = nr(&mut rng);
                let u2 = nr(&mut rng);
                shocks[j] = u1;
                convolution[j] = ch * u1 + sh * u2;
                for k in 0..j {
                    convolution[j] += kernel_w[j + 1 - k] * shocks[k];
                }
            }
        }
        let mut s_par = forward;
        let mut qv = T::zero();
        let mut v = params.xi0;
        for k in 0..n {
            s_par *= (params.rho * v.sqrt() * (sqrt_dt * (shocks[k] * sign))
                - params.rho * params.rho * v * dt * 0.5)
                .exp();
            qv += rho_complement * v * dt;
            let conv = dt_h * (convolution[k] * sign);
            v = params.xi0
                * (params.eta * conv - params.eta * params.eta * t_pow_2h[k] * 0.5).exp();
        }
        let vol = (qv / expiry.max_val(T::from_f64(1e-12)))
            .max_val(T::from_f64(1e-16))
            .sqrt();
        paths.push((s_par, vol));
    }
    let target_forward = forward;
    let mean_spot = paths
        .iter()
        .map(|(s_path, _)| *s_path)
        .fold(T::zero(), |a, z| a + z)
        / paths.len() as f64;
    let martingale_scale = target_forward / mean_spot.max_val(T::from_f64(1e-12));
    let sum = paths
        .into_iter()
        .map(|(s_path, vol)| {
            ql_vol::black_scholes_price(
                s_path * martingale_scale,
                strike,
                vol,
                expiry,
                T::zero(),
                T::zero(),
                is_call,
            ) * discount
        })
        .fold(T::zero(), |a, z| a + z);
    sum / n_paths.max(2) as f64
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct QuadraticRoughHestonParams<T: Real = f64> {
    pub hurst: f64,
    pub nu: T,
    pub lambda: T,
    pub a: T,
    pub b: T,
    pub c: T,
    pub z0: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatheralRosenbaumJointSpxVixQrhSpec<T: Real = f64> {
    pub params: QuadraticRoughHestonParams<T>,
    pub spot: T,
    pub spx_strike: T,
    pub vix_strike: T,
    pub expiry: T,
    pub rate: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatheralRosenbaumJointSpxVixQrhReport<T: Real = f64> {
    pub spx_implied_vol: T,
    pub spx_atm_skew: T,
    pub vix_futures_fair_value: T,
    pub vix_variance_swap_strike: T,
    pub vix_call_option_price: T,
    pub vix_implied_vol: T,
    pub vix_atm_upside_skew: T,
    pub zumbach_time_reversal_asymmetry: T,
}
pub fn evaluate_gatheral_rosenbaum_joint_spx_vix_qrh<T: Real>(
    s: &GatheralRosenbaumJointSpxVixQrhSpec<T>,
) -> GatheralRosenbaumJointSpxVixQrhReport<T> {
    let p = &s.params;
    let fwd_spx = s.spot * (s.rate * s.expiry).exp();
    let iv = qrh_implied_vol_expansion(p, fwd_spx, s.spx_strike, s.expiry);
    let zb = p.z0 - p.b;
    let abs_zb = (zb * zb + T::from_f64(1e-12)).sqrt();
    let t_safe = s.expiry.max_val(T::from_f64(1e-8));
    let v0 = (p.a * zb * zb + p.c).max_val(T::from_f64(1e-8));
    let h = p.hurst.clamp(0.02, 0.49);
    let gh = T::from_f64(libm::tgamma(h + 0.5));
    // At zero expiry the state is deterministic; fractional time derivatives
    // are not identified there. Do not manufacture NaNs in unrelated lanes.
    let t_h = if s.expiry.val() == 0.0 {
        T::zero()
    } else {
        s.expiry.powf(h)
    };
    let varz = p.nu * p.nu * v0 * t_h * t_h / (T::from_f64(2.0 * h) * gh * gh)
        * crate::short_rate::decay_integral_ratio(T::from_f64(2.0) * p.lambda * s.expiry);
    let muz = p.z0 * (-p.lambda * s.expiry).exp();
    let nodes = [
        -4.512745863399783,
        -3.20542900285647,
        -2.07684797867783,
        -1.0232556637891326,
        0.0,
        1.0232556637891326,
        2.07684797867783,
        3.20542900285647,
        4.512745863399783,
    ];
    let weights = [
        2.2345844007746583e-05,
        0.002789141321231769,
        0.04991640676521787,
        0.24409750289493945,
        0.40634920634920635,
        0.24409750289493945,
        0.04991640676521787,
        0.002789141321231769,
        2.2345844007746583e-05,
    ];
    let dv = T::from_f64(30.0 / 365.0);
    let mut vf = T::zero();
    let mut vv = T::zero();
    let mut call_sum = T::zero();
    let dv_decay = (-p.lambda * dv).exp();
    let dv_var = p.nu * p.nu * v0 * dv.powf(2.0 * h) / (T::from_f64(2.0 * h) * gh * gh) * dv_decay;
    let mut vix_nodes = Vec::with_capacity(9);
    let sqrt_varz = varz.max_val(T::zero()).sqrt();
    for i in 0..9 {
        let z = muz + sqrt_varz * T::from_f64(nodes[i]);
        let fwd = p.a * ((z - p.b) * (z - p.b) * dv_decay + dv_var).max_val(T::zero()) + p.c;
        let w = T::from_f64(weights[i]);
        let vix_i = fwd.max_val(T::from_f64(1e-16)).sqrt();
        vf += w * vix_i;
        vv += w * fwd;
        let diff = vix_i - s.vix_strike;
        let smooth_pos = T::from_f64(0.5) * (diff + (diff * diff + T::from_f64(1e-12)).sqrt());
        call_sum += w * smooth_pos;
        vix_nodes.push(vix_i);
    }
    let call = (-s.rate * s.expiry).exp() * call_sum;
    let vf_safe = vf.max_val(T::from_f64(1e-8));
    let zshock = p.nu * v0.sqrt() * t_h;
    let asym = T::from_f64(4.0) * p.a * p.b * zshock;
    let eta_h = p.nu * t_safe.powf(h - 0.5) / gh;
    GatheralRosenbaumJointSpxVixQrhReport {
        spx_implied_vol: iv,
        spx_atm_skew: -p.a * abs_zb * eta_h / (iv * t_safe.sqrt()).max_val(T::from_f64(1e-12)),
        vix_futures_fair_value: vf,
        vix_variance_swap_strike: vv.max_val(T::zero()).sqrt(),
        vix_call_option_price: call,
        vix_implied_vol: ((vix_nodes
            .iter()
            .enumerate()
            .map(|(i, v)| {
                T::from_f64(weights[i]) * {
                    let lv = (*v / vf_safe).ln();
                    lv * lv
                }
            })
            .fold(T::zero(), |a, x| a + x)
            / t_safe)
            .max_val(T::from_f64(1e-8)))
        .sqrt()
            + T::from_f64(0.5) * (-p.a * abs_zb) * (s.vix_strike / vf_safe).ln(),
        vix_atm_upside_skew: (T::from_f64(2.0) * p.a * zshock).abs(),
        zumbach_time_reversal_asymmetry: asym.abs(),
    }
}

pub fn qrh_implied_vol_expansion<T: Real>(
    p: &QuadraticRoughHestonParams<T>,
    forward: T,
    strike: T,
    expiry: T,
) -> T {
    let h = p.hurst.clamp(0.02, 0.49);
    let t = expiry.max_val(T::from_f64(1e-8));
    let zb = p.z0 - p.b;
    let v0 = (p.a * zb * zb + p.c).max_val(T::from_f64(1e-10));
    let gh = libm::tgamma(h + 1.5);
    let th = t.powf(h);
    let eta_h = p.nu * th / (T::from_f64(gh) + p.lambda * t.powf(h + 0.5));
    let atm_var = v0 + p.a * eta_h * eta_h * v0 * (2.0 * h / (2.0 * h + 1.0)) * 0.5;
    let atm = atm_var.max_val(T::from_f64(1e-10)).sqrt();
    let k = (strike / forward).ln();
    let skew = p.a * zb * eta_h / (atm * atm * t.sqrt());
    let curv = eta_h * eta_h / (atm * atm * atm * t)
        * (p.a + p.a * p.a * zb * zb * 2.0 / (atm * atm) * ((1.0 - 2.0 * h) / (1.0 + 2.0 * h)));
    let total =
        (T::one() + skew * k * 2.0 + (curv + skew * skew) * k * k).max_val(T::from_f64(0.04));
    atm * total.sqrt()
}

#[allow(clippy::too_many_arguments)]
pub fn qrh_mc_price<T: Real>(
    p: &QuadraticRoughHestonParams<T>,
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
    let h = p.hurst.clamp(0.02, 0.49);
    let steps = n_steps.max(4);
    let paths = n_paths.max(2);
    let dt = expiry / steps as f64;
    let sqrt_dt = dt.sqrt();
    let gh = libm::tgamma(h + 1.5);
    let dt_h = dt.powf(h + 0.5);
    let log_spot = spot.ln();
    let mut w_k = Vec::with_capacity(steps + 1);
    w_k.push(T::zero());
    for k in 1..=steps {
        let diff = (k as f64).powf(h + 0.5) - ((k - 1) as f64).powf(h + 0.5);
        w_k.push((dt_h * (diff / gh)) / dt);
    }
    let rng = ql_math::PhiloxRng::new(seed);
    let mut term_spots = Vec::with_capacity(paths);
    let mut mean_spot = T::zero();
    let mut dz_hist = vec![T::zero(); steps];
    for path in 0..paths {
        let anti = path % 2 == 1;
        let id = (path / 2) as u64;
        let mut log_s = log_spot;
        let mut z = p.z0;
        dz_hist.fill(T::zero());
        for i in 0..steps {
            let zb = z - p.b;
            let v = (p.a * zb * zb + p.c).max_val(T::from_f64(1e-10));
            let sqrt_v = v.sqrt();
            let eps = rng.normal4(id, i as u32)[0] * if anti { -1.0 } else { 1.0 };
            let dw = sqrt_dt * eps;
            log_s += (rate - div - v * 0.5) * dt + sqrt_v * dw;
            dz_hist[i] = -p.lambda * z * dt - p.nu * sqrt_v * dw;
            let mut conv = T::zero();
            for (j, &dz_j) in dz_hist.iter().enumerate().take(i + 1) {
                conv += w_k[i + 1 - j] * dz_j;
            }
            z = p.z0 + conv;
        }
        let s_t = log_s.exp();
        mean_spot += s_t;
        term_spots.push(s_t);
    }
    mean_spot = mean_spot / paths as f64;
    let target_fwd = spot * ((rate - div) * expiry).exp();
    let scale = target_fwd / mean_spot.max_val(T::from_f64(1e-12));
    let df = (-rate * expiry).exp();
    let mut sum = T::zero();
    for s_raw in term_spots {
        let s_t = s_raw * scale;
        let diff = if is_call { s_t - strike } else { strike - s_t };
        let payoff = (diff + (diff * diff + 1e-8).sqrt()) * 0.5;
        sum += payoff * df;
    }
    sum / paths as f64
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GuyonPdvParams<T: Real> {
    pub beta0: T,
    pub beta1: T,
    pub beta2: T,
    pub theta1: T,
    pub theta2: T,
    pub r10: T,
    pub r11: T,
    pub r20: T,
    pub r21: T,
}

pub fn pdv_implied_vol_expansion<T: Real>(
    p: &GuyonPdvParams<T>,
    spot: T,
    strike: T,
    expiry: T,
) -> T {
    let r1 = (T::one() - p.theta1) * p.r10 + p.theta1 * p.r11;
    let r2 = ((T::one() - p.theta2) * p.r20 + p.theta2 * p.r21).max_val(T::from_f64(1e-8));
    let sig0 = (p.beta0 + p.beta1 * r1 + p.beta2 * r2.sqrt()).max_val(T::from_f64(1e-4));
    let k_log = (strike.max_val(T::from_f64(1e-12)) / spot.max_val(T::from_f64(1e-12))).ln();
    let t = expiry.max_val(T::from_f64(1e-6));
    let lam_eff = T::from_f64(4.0) * (T::one() - p.theta1) + T::from_f64(1.0) * p.theta1;
    let decay = (T::one() - (-lam_eff * t).exp()) / (lam_eff * t).max_val(T::from_f64(1e-8));
    let skew_term = p.beta1 * decay * k_log * 0.5;
    let curv_term = (p.beta1 * p.beta1 + p.beta2 * p.beta2 / r2.sqrt()) * k_log * k_log * t * 0.25;
    (sig0 + skew_term + curv_term).max_val(T::from_f64(1e-4))
}

pub fn pdv_mc_price<T: Real>(
    p: &GuyonPdvParams<T>,
    spot: T,
    strike: T,
    expiry: T,
    rate: T,
    vol: T,
    paths: usize,
) -> T {
    let n_paths = paths.max(2);
    let n_steps = 8usize;
    let t_tot = expiry.max_val(T::from_f64(1e-6));
    let dt = t_tot / (n_steps as f64);
    let sqrt_dt = dt.sqrt();
    let e10 = (-dt * 8.0).exp();
    let e11 = (-dt * 1.5).exp();
    let e20 = (-dt * 6.0).exp();
    let e21 = (-dt * 1.0).exp();
    let vol_floor = vol.abs().min_val(T::from_f64(0.01));
    let dt_safe = dt.max_val(T::from_f64(1e-8));
    let one_m_e10 = T::one() - e10;
    let one_m_e11 = T::one() - e11;
    let one_m_e20 = T::one() - e20;
    let one_m_e21 = T::one() - e21;
    let one_m_theta1 = T::one() - p.theta1;
    let one_m_theta2 = T::one() - p.theta2;
    let rng = ql_mc::PhiloxRng::new(0x5044_5634_u64);

    let mut terminals = Vec::with_capacity(n_paths);
    let mut mean_s = T::zero();
    for pth in 0..n_paths {
        let anti = pth % 2 == 1;
        let pair = (pth / 2) as u64;
        let sgn = if anti { -1.0 } else { 1.0 };
        let mut s_cur = spot;
        let mut r10 = p.r10;
        let mut r11 = p.r11;
        let mut r20 = p.r20.max_val(T::from_f64(1e-8));
        let mut r21 = p.r21.max_val(T::from_f64(1e-8));

        for step in 0..n_steps {
            let z = rng.normal4(pair, step as u32)[0] * sgn;
            let dw = sqrt_dt * z;
            let r1 = one_m_theta1 * r10 + p.theta1 * r11;
            let r2 = (one_m_theta2 * r20 + p.theta2 * r21).max_val(T::from_f64(1e-8));
            let sig = (p.beta0 + p.beta1 * r1 + p.beta2 * r2.sqrt()).max_val(vol_floor);
            let sig_dw_dt = sig * dw / dt_safe;
            let sig2 = sig * sig;
            s_cur *= ((rate - sig2 * 0.5) * dt + sig * dw).exp();
            r10 = e10 * r10 + one_m_e10 * sig_dw_dt;
            r11 = e11 * r11 + one_m_e11 * sig_dw_dt;
            r20 = e20 * r20 + one_m_e20 * sig2;
            r21 = e21 * r21 + one_m_e21 * sig2;
        }
        mean_s += s_cur;
        terminals.push(s_cur);
    }
    mean_s /= T::from_f64(n_paths as f64);
    let fwd = spot * (rate * t_tot).exp();
    let scale = fwd / mean_s.max_val(T::from_f64(1e-12));
    let df = (-rate * t_tot).exp();
    let mut sum_payoff = T::zero();
    for s_end in terminals {
        let diff = s_end * scale - strike;
        let pay = (diff + (diff * diff + T::from_f64(1e-8)).sqrt()) * 0.5;
        sum_payoff += df * pay;
    }
    sum_payoff / (n_paths as f64)
}

#[derive(Clone, Debug, PartialEq)]
pub struct BayerHorvathOberhauserPathSignatureSpec<T: Real = f64> {
    pub time_grid: Vec<T>,
    pub sample_paths: Vec<Vec<T>>,
    pub strike: T,
    pub discount_factor: T,
    pub ridge_lambda: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BayerHorvathOberhauserPathSignatureReport<T: Real = f64> {
    pub path0_sig_level1: [T; 2],
    pub path0_sig_level2: [T; 4],
    pub path0_sig_level3: [T; 8],
    pub chens_identity_max_error: T,
    pub shuffle_identity_error: T,
    pub exact_asian_call_price: T,
    pub signature_linear_functional_price: T,
    pub signature_pricing_r_squared: T,
}
fn sig_seg<T: Real>(dt: T, dx: T) -> ([T; 2], [T; 4], [T; 8]) {
    let h = T::from_f64(0.5);
    let q = T::from_f64(1.0 / 6.0);
    (
        [dt, dx],
        [h * dt * dt, h * dt * dx, h * dx * dt, h * dx * dx],
        [
            q * dt * dt * dt,
            q * dt * dt * dx,
            q * dt * dx * dt,
            q * dt * dx * dx,
            q * dx * dt * dt,
            q * dx * dt * dx,
            q * dx * dx * dt,
            q * dx * dx * dx,
        ],
    )
}
fn sig_path<T: Real>(times: &[T], path: &[T]) -> ([T; 2], [T; 4], [T; 8]) {
    let mut l1 = [T::zero(); 2];
    let mut l2 = [T::zero(); 4];
    let mut l3 = [T::zero(); 8];
    for k in 1..times.len().min(path.len()) {
        let (a, b, c) = sig_seg(times[k] - times[k - 1], path[k] - path[k - 1]);
        let o1 = l1;
        let o2 = l2;
        let o3 = l3;
        for i in 0..2 {
            l1[i] = o1[i] + a[i];
        }
        for i in 0..4 {
            l2[i] = o2[i] + b[i] + o1[i / 2] * a[i % 2];
        }
        for i in 0..8 {
            let ii = i / 4;
            let jj = (i / 2) % 2;
            let kk = i % 2;
            l3[i] = o3[i] + c[i] + o2[ii * 2 + jj] * a[kk] + o1[ii] * b[jj * 2 + kk];
        }
    }
    (l1, l2, l3)
}
#[inline]
fn safe_pivot_14<T: Real>(x: T) -> T {
    if x.abs().val() < 1e-14 {
        if x.val() < 0.0 {
            T::from_f64(-1e-14)
        } else {
            T::from_f64(1e-14)
        }
    } else {
        x
    }
}

fn solve7<T: Real>(mut a: [[T; 7]; 7], mut b: [T; 7]) -> [T; 7] {
    for i in 0..7 {
        let mut r = i;
        for k in (i + 1)..7 {
            if a[k][i].abs().val() > a[r][i].abs().val() {
                r = k;
            }
        }
        if r != i {
            a.swap(i, r);
            b.swap(i, r);
        }
        let piv = safe_pivot_14(a[i][i]);
        for j in i + 1..7 {
            let f = a[j][i] / piv;
            for k in i..7 {
                a[j][k] -= f * a[i][k];
            }
            b[j] -= f * b[i];
        }
    }
    let mut x = [T::zero(); 7];
    for i in (0..7).rev() {
        let mut z = b[i];
        for j in i + 1..7 {
            z -= a[i][j] * x[j];
        }
        let piv = safe_pivot_14(a[i][i]);
        x[i] = z / piv;
    }
    x
}
fn smooth_pos_sig<T: Real>(x: T) -> T {
    (x + (x * x + T::from_f64(1e-8)).sqrt()) / T::from_f64(2.0)
}
pub fn evaluate_bayer_oberhauser_signature_option_pricing<T: Real>(
    s: &BayerHorvathOberhauserPathSignatureSpec<T>,
) -> BayerHorvathOberhauserPathSignatureReport<T> {
    let p0 = s.sample_paths.first().map(Vec::as_slice).unwrap_or(&[]);
    let path_len = s.time_grid.len().min(p0.len());
    let full = sig_path(&s.time_grid[..path_len], &p0[..path_len]);
    let (a, b) = if path_len == 0 {
        (sig_path(&[], &[]), sig_path(&[], &[]))
    } else {
        let mid = path_len / 2;
        (
            sig_path(&s.time_grid[..=mid], &p0[..=mid]),
            sig_path(&s.time_grid[mid..path_len], &p0[mid..path_len]),
        )
    };
    let mut err = T::zero();
    for i in 0..2 {
        err = err.max_val((full.0[i] - (a.0[i] + b.0[i])).abs());
    }
    for i in 0..4 {
        err = err.max_val((full.1[i] - (a.1[i] + b.1[i] + a.0[i / 2] * b.0[i % 2])).abs());
    }
    for i in 0..8 {
        let ii = i / 4;
        let jj = (i / 2) % 2;
        let kk = i % 2;
        err = err.max_val(
            (full.2[i]
                - (a.2[i] + b.2[i] + a.1[ii * 2 + jj] * b.0[kk] + a.0[ii] * b.1[jj * 2 + kk]))
                .abs(),
        );
    }
    let sh = (full.0[0] * full.0[1] - (full.1[1] + full.1[2])).abs();
    let mut xtx = [[T::zero(); 7]; 7];
    let mut xty = [T::zero(); 7];
    let mut ys = Vec::with_capacity(s.sample_paths.len());
    let mut feats = Vec::with_capacity(s.sample_paths.len());
    let t = s
        .time_grid
        .last()
        .copied()
        .unwrap_or(T::one())
        .max_val(T::from_f64(1e-12));
    for path in &s.sample_paths {
        let sg = sig_path(&s.time_grid, path);
        let x0 = path.first().copied().unwrap_or(T::zero());
        let avg = x0 + sg.1[2] / t;
        let y = s.discount_factor * smooth_pos_sig(avg - s.strike);
        let f = [
            T::one(),
            sg.0[0],
            sg.0[1],
            sg.1[0],
            sg.1[1],
            sg.1[2],
            sg.1[3],
        ];
        for i in 0..7 {
            xty[i] += f[i] * y;
            for j in i..7 {
                xtx[i][j] += f[i] * f[j];
            }
        }
        ys.push(y);
        feats.push(f);
    }
    for i in 0..7 {
        for j in i + 1..7 {
            xtx[j][i] = xtx[i][j];
        }
    }
    for (i, row) in xtx.iter_mut().enumerate() {
        row[i] += s.ridge_lambda;
    }
    let beta = solve7(xtx, xty);
    let mut pred = T::zero();
    let mut exact = T::zero();
    let mut predictions = Vec::with_capacity(feats.len());
    for (f, y) in feats.iter().zip(ys.iter()) {
        let mut z = T::zero();
        for i in 0..7 {
            z += beta[i] * f[i];
        }
        pred += z;
        exact += *y;
        predictions.push(z);
    }
    let n = s.sample_paths.len().max(1);
    pred /= T::from_f64(n as f64);
    exact /= T::from_f64(n as f64);
    let mut ss = T::zero();
    let mut se = T::zero();
    for y in &ys {
        ss += (*y - exact) * (*y - exact);
    }
    for (z, y) in predictions.iter().zip(ys.iter()) {
        se += (*y - *z) * (*y - *z);
    }
    let r2 = T::one() - se / ss.max_val(T::from_f64(1e-12));
    BayerHorvathOberhauserPathSignatureReport {
        path0_sig_level1: full.0,
        path0_sig_level2: full.1,
        path0_sig_level3: full.2,
        chens_identity_max_error: err,
        shuffle_identity_error: sh,
        exact_asian_call_price: exact,
        signature_linear_functional_price: pred,
        signature_pricing_r_squared: r2,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JacquierDeepRoughVolSurrogateSpec<T: Real = f64> {
    pub forward: T,
    pub maturity: T,
    pub initial_var_xi0: T,
    pub hurst_h: T,
    pub vol_of_vol_eta: T,
    pub spot_vol_corr_rho: T,
    pub target_market_vols_3_strikes: [T; 3],
    pub log_moneyness_strikes: [T; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JacquierDeepRoughVolSurrogateReport<T: Real = f64> {
    pub surrogate_smile_vols: [T; 3],
    pub calibrated_hurst_h: T,
    pub calibrated_eta: T,
    pub calibrated_rho: T,
    pub post_calibration_rmse: T,
    pub atm_skew_power_law_exponent: T,
    pub d_atm_vol_d_xi0: T,
    pub d_skew_d_rho: T,
}

fn gamma_real<T: Real>(z: T) -> T {
    let c = [
        0.9999999999998099,
        676.5203681218851,
        -1259.1392167224028,
        771.3234287776531,
        -176.6150291621406,
        12.507343278686905,
        -0.13857109526572012,
        9.984369578019572e-6,
        1.5056327351493116e-7,
    ];
    let zz = z.max_val(T::from_f64(0.400001));
    let mut x = T::from_f64(c[0]);
    for (i, ci) in c.iter().enumerate().skip(1) {
        x += T::from_f64(*ci) / (zz + T::from_f64(i as f64) - T::one());
    }
    let q = zz + T::from_f64(7.0) - T::from_f64(0.5);
    T::from_f64(2.0 * std::f64::consts::PI).sqrt() * q.pow(zz - T::from_f64(0.5)) * (-q).exp() * x
}

fn rough_surrogate_smile<T: Real>(p: [T; 3], t: T, sqrt_xi: T, strikes: [T; 3]) -> [T; 3] {
    let [h, eta, rho] = p;
    let g_half = gamma_real(h + 0.5);
    let g_three = (h + 0.5) * g_half;
    let c0 = (h - 0.1) * 0.25 / g_three;
    let c1 = rho * eta / g_three;
    let c2 = eta * eta / (g_half * g_half * 2.0);
    let level = T::one() + c0 * t.pow(h * 2.0);
    let skew = c1 * t.pow(h - 0.5);
    let curvature = c2 * t.pow(h * 2.0 - 1.0);
    strikes.map(|k| sqrt_xi * (level + skew * k + curvature * k * k).max_val(T::from_f64(1e-8)))
}

fn rough_surrogate_inverse(a: [[f64; 3]; 3]) -> Result<[[f64; 3]; 3], &'static str> {
    let mut m = [[0.0; 6]; 3];
    for i in 0..3 {
        let scale = a[i].iter().map(|x| x.abs()).fold(0.0, f64::max);
        if !scale.is_finite() || scale == 0.0 {
            return Err("singular rough calibration Jacobian");
        }
        for j in 0..3 {
            m[i][j] = a[i][j] / scale;
        }
        m[i][i + 3] = 1.0 / scale;
    }
    for i in 0..3 {
        let p = (i..3)
            .max_by(|&r, &q| m[r][i].abs().total_cmp(&m[q][i].abs()))
            .expect("nonempty pivot range");
        m.swap(i, p);
        let pivot = m[i][i];
        if !pivot.is_finite() || pivot.abs() <= 32.0 * f64::EPSILON {
            return Err("singular rough calibration Jacobian");
        }
        for x in &mut m[i] {
            *x /= pivot;
        }
        let pivot_row = m[i];
        for (r, row) in m.iter_mut().enumerate() {
            if r != i {
                let factor = row[i];
                for j in 0..6 {
                    row[j] -= factor * pivot_row[j];
                }
            }
        }
    }
    Ok(std::array::from_fn(|i| {
        std::array::from_fn(|j| m[i][j + 3])
    }))
}

/// Damped normal-equation lift `(J^T J + lambda I)^{-1} J^T` for rank-deficient
/// smile Jacobians; `try_evaluate_jacquier_chebyshev_rough_vol_surrogate`
/// remains strict while `evaluate_jacquier_chebyshev_rough_vol_surrogate` uses
/// this regularized fallback when strikes coincide.
fn rough_surrogate_damped_pseudoinverse(
    jacobian: [[f64; 3]; 3],
    lambda: f64,
) -> Option<[[f64; 3]; 3]> {
    if !lambda.is_finite() || lambda <= 0.0 {
        return None;
    }
    let mut normal = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            normal[i][j] = (0..3).map(|k| jacobian[k][i] * jacobian[k][j]).sum();
        }
        normal[i][i] += lambda;
    }
    let solve = |rhs: [f64; 3]| -> Option<[f64; 3]> {
        let mut aug = [[0.0; 4]; 3];
        for i in 0..3 {
            aug[i][..3].copy_from_slice(&normal[i]);
            aug[i][3] = rhs[i];
        }
        for i in 0..3 {
            let pivot = (i..3).max_by(|&a, &b| aug[a][i].abs().total_cmp(&aug[b][i].abs()))?;
            aug.swap(i, pivot);
            let p = aug[i][i];
            if !p.is_finite() || p.abs() <= 32.0 * f64::EPSILON {
                return None;
            }
            for value in aug[i].iter_mut().skip(i) {
                *value /= p;
            }
            for r in 0..3 {
                if r == i {
                    continue;
                }
                let factor = aug[r][i];
                for j in i..4 {
                    aug[r][j] -= factor * aug[i][j];
                }
            }
        }
        let out = [aug[0][3], aug[1][3], aug[2][3]];
        out.iter().all(|x| x.is_finite()).then_some(out)
    };
    let mut out = [[0.0; 3]; 3];
    for equation in 0..3 {
        let mut rhs = [0.0; 3];
        rhs.copy_from_slice(&jacobian[equation]);
        let column = solve(rhs)?;
        for parameter in 0..3 {
            out[parameter][equation] = column[parameter];
        }
    }
    Some(out)
}

#[inline]
fn rough_surrogate_admissible(p: [f64; 3]) -> bool {
    (0.02..=0.48).contains(&p[0])
        && p[1] >= 0.05
        && p[1].is_finite()
        && (-0.98..=0.98).contains(&p[2])
}

#[inline]
fn rough_surrogate_jacobian(p: [f64; 3], t0: f64, xi0: f64, k0: [f64; 3]) -> [[f64; 3]; 3] {
    type D = ql_ad::Dual<3>;
    rough_surrogate_smile(
        std::array::from_fn(|i| D::variable(p[i], i)),
        D::from_value(t0),
        D::from_value(xi0),
        k0.map(D::from_value),
    )
    .map(|x| x.d)
}

fn rough_surrogate_lift_and_report<T: Real>(
    s: &JacquierDeepRoughVolSurrogateSpec<T>,
    root: [f64; 3],
    linear_lift: [[f64; 3]; 3],
) -> ([T; 3], JacquierDeepRoughVolSurrogateReport<T>) {
    let t = s.maturity;
    let sqrt_xi = s.initial_var_xi0.sqrt();
    let fwd_shift = (s.forward / 100.0).ln() * 0.05;
    let ke = s.log_moneyness_strikes.map(|k| k - fwd_shift);
    let mut lifted = root.map(T::from_f64);
    // Two centered AD residual steps preserve the primal root while propagating
    // full first- and second-order implicit sensitivities.
    for _ in 0..2 {
        let values = rough_surrogate_smile(lifted, t, sqrt_xi, ke);
        let residual: [T; 3] = std::array::from_fn(|i| {
            let r = values[i] - s.target_market_vols_3_strikes[i];
            r - r.val()
        });
        for i in 0..3 {
            for (j, &r) in residual.iter().enumerate() {
                lifted[i] -= r * linear_lift[i][j];
            }
        }
    }
    let [h, eta, rho] = lifted;
    let vols = rough_surrogate_smile([h, eta, rho], t, sqrt_xi, ke);
    let mut err = T::zero();
    for i in 0..3 {
        let d = vols[i] - s.target_market_vols_3_strikes[i];
        err += d * d;
    }
    let rmse = (err / T::from_f64(3.0)).sqrt();
    let d_atm = T::from_f64(0.5) / sqrt_xi.max_val(T::from_f64(1e-12));
    let dskew = eta
        * gamma_real(h + T::from_f64(0.5))
            .max_val(T::from_f64(1e-12))
            .powf(-1.0)
        * t.pow(h - T::from_f64(0.5));
    (
        lifted,
        JacquierDeepRoughVolSurrogateReport {
            surrogate_smile_vols: vols,
            calibrated_hurst_h: h,
            calibrated_eta: eta,
            calibrated_rho: rho,
            post_calibration_rmse: rmse,
            atm_skew_power_law_exponent: s.hurst_h - T::from_f64(0.5),
            d_atm_vol_d_xi0: d_atm,
            d_skew_d_rho: dskew,
        },
    )
}

fn rough_surrogate_singular_fallback<T: Real>(
    s: &JacquierDeepRoughVolSurrogateSpec<T>,
) -> JacquierDeepRoughVolSurrogateReport<T> {
    let t0 = s.maturity.val();
    let xi0 = s.initial_var_xi0.val().sqrt();
    let shift0 = (s.forward.val() / 100.0).ln() * 0.05;
    let k0 = s.log_moneyness_strikes.map(|x| x.val() - shift0);
    let target = s.target_market_vols_3_strikes.map(|x| x.val());
    let mut root = [
        s.hurst_h.val().clamp(0.02, 0.48),
        s.vol_of_vol_eta.val().max(0.05),
        s.spot_vol_corr_rho.val().clamp(-0.98, 0.98),
    ];
    let residual_norm = |p: [f64; 3]| {
        rough_surrogate_smile(p, t0, xi0, k0)
            .into_iter()
            .zip(target)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
    };
    let mut lambda = 1e-8;
    for _ in 0..64 {
        let jacobian = rough_surrogate_jacobian(root, t0, xi0, k0);
        let Some(pinv) = rough_surrogate_damped_pseudoinverse(jacobian, lambda) else {
            lambda *= 10.0;
            continue;
        };
        let values = rough_surrogate_smile(root, t0, xi0, k0);
        let residual: [f64; 3] = std::array::from_fn(|i| target[i] - values[i]);
        let step: [f64; 3] =
            std::array::from_fn(|i| (0..3).map(|j| pinv[i][j] * residual[j]).sum::<f64>());
        let error = residual_norm(root);
        let mut weight = 1.0;
        let mut accepted = None;
        for _ in 0..32 {
            let trial = std::array::from_fn(|i| root[i] + weight * step[i]);
            if rough_surrogate_admissible(trial) && residual_norm(trial) < error {
                accepted = Some(trial);
                break;
            }
            weight *= 0.5;
        }
        if let Some(next) = accepted {
            root = next;
            lambda = (lambda * 0.5).max(1e-12);
        } else {
            lambda *= 10.0;
            if lambda > 1e8 {
                break;
            }
        }
    }
    let jacobian = rough_surrogate_jacobian(root, t0, xi0, k0);
    let pinv = rough_surrogate_damped_pseudoinverse(jacobian, 1e-8).unwrap_or([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]);
    rough_surrogate_lift_and_report(s, root, pinv).1
}

pub fn evaluate_jacquier_chebyshev_rough_vol_surrogate<T: Real>(
    s: &JacquierDeepRoughVolSurrogateSpec<T>,
) -> JacquierDeepRoughVolSurrogateReport<T> {
    match try_evaluate_jacquier_chebyshev_rough_vol_surrogate(s) {
        Ok(report) => report,
        Err("singular rough calibration Jacobian")
            if s.forward.val().is_finite()
                && s.maturity.val().is_finite()
                && s.initial_var_xi0.val().is_finite()
                && s.target_market_vols_3_strikes
                    .iter()
                    .all(|x| x.val().is_finite())
                && s.log_moneyness_strikes.iter().all(|x| x.val().is_finite()) =>
        {
            rough_surrogate_singular_fallback(s)
        }
        Err(error) => panic!("{error}"),
    }
}

/// Three-parameter analytic calibration with a full vector implicit second-jet lift.
pub fn try_evaluate_jacquier_chebyshev_rough_vol_surrogate<T: Real>(
    s: &JacquierDeepRoughVolSurrogateSpec<T>,
) -> Result<JacquierDeepRoughVolSurrogateReport<T>, &'static str> {
    if [
        s.forward,
        s.maturity,
        s.initial_var_xi0,
        s.hurst_h,
        s.vol_of_vol_eta,
        s.spot_vol_corr_rho,
    ]
    .iter()
    .chain(&s.target_market_vols_3_strikes)
    .chain(&s.log_moneyness_strikes)
    .any(|x| !x.all_lanes_finite())
        || s.forward.val() <= 0.0
        || s.maturity.val() <= 0.0
        || s.initial_var_xi0.val() <= 0.0
        || s.target_market_vols_3_strikes
            .iter()
            .any(|x| x.val() <= 0.0)
    {
        return Err("invalid rough calibration inputs");
    }
    let t0 = s.maturity.val();
    let xi0 = s.initial_var_xi0.val().sqrt();
    let shift0 = (s.forward.val() / 100.0).ln() * 0.05;
    let k0 = s.log_moneyness_strikes.map(|x| x.val() - shift0);
    let target = s.target_market_vols_3_strikes.map(|x| x.val());
    let mut root = [
        s.hurst_h.val().clamp(0.02, 0.48),
        s.vol_of_vol_eta.val().max(0.05),
        s.spot_vol_corr_rho.val().clamp(-0.98, 0.98),
    ];
    let norm = |p| {
        rough_surrogate_smile(p, t0, xi0, k0)
            .into_iter()
            .zip(target)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    };
    let tolerance = 1e-13 * target.iter().copied().fold(0.0, f64::max);
    for _ in 0..64 {
        let error = norm(root);
        if error <= tolerance {
            break;
        }
        let inv = rough_surrogate_inverse(rough_surrogate_jacobian(root, t0, xi0, k0))?;
        let values = rough_surrogate_smile(root, t0, xi0, k0);
        let step: [f64; 3] =
            std::array::from_fn(|i| (0..3).map(|j| inv[i][j] * (target[j] - values[j])).sum());
        let mut weight = 1.0;
        let mut accepted = None;
        for _ in 0..64 {
            let trial = std::array::from_fn(|i| root[i] + weight * step[i]);
            if rough_surrogate_admissible(trial) && norm(trial) < error {
                accepted = Some(trial);
                break;
            }
            weight *= 0.5;
        }
        root = accepted.ok_or("rough calibration did not converge within constraints")?;
    }
    if norm(root) > tolerance {
        return Err("rough calibration residual exceeds tolerance");
    }
    let inverse = rough_surrogate_inverse(rough_surrogate_jacobian(root, t0, xi0, k0))?;
    let (lifted, report) = rough_surrogate_lift_and_report(s, root, inverse);
    if lifted.iter().any(|x| !x.all_lanes_finite()) {
        return Err("non-finite rough calibration jet");
    }
    Ok(report)
}

#[cfg(test)]
mod singular_calibration_tests {
    use super::*;

    #[test]
    fn public_rough_surrogate_has_finite_damped_fallback_for_duplicate_strikes() {
        let spec = JacquierDeepRoughVolSurrogateSpec {
            forward: 100.0,
            maturity: 1.0,
            initial_var_xi0: 0.04,
            hurst_h: 0.1,
            vol_of_vol_eta: 0.4,
            spot_vol_corr_rho: -0.5,
            target_market_vols_3_strikes: [0.20, 0.21, 0.22],
            log_moneyness_strikes: [0.0, 0.0, 0.0],
        };
        assert_eq!(
            try_evaluate_jacquier_chebyshev_rough_vol_surrogate(&spec),
            Err("singular rough calibration Jacobian")
        );
        let report = evaluate_jacquier_chebyshev_rough_vol_surrogate(&spec);
        assert!(report.surrogate_smile_vols.iter().all(|x| x.is_finite()));
        assert!(report.post_calibration_rmse.is_finite());

        type D = ql_ad::Dual<2>;
        let dual = JacquierDeepRoughVolSurrogateSpec {
            forward: D::variable(100.0, 0),
            maturity: D::variable(1.0, 1),
            initial_var_xi0: D::from_value(0.04),
            hurst_h: D::from_value(0.1),
            vol_of_vol_eta: D::from_value(0.4),
            spot_vol_corr_rho: D::from_value(-0.5),
            target_market_vols_3_strikes: [
                D::from_value(0.20),
                D::from_value(0.21),
                D::from_value(0.22),
            ],
            log_moneyness_strikes: [D::from_value(0.0), D::from_value(0.0), D::from_value(0.0)],
        };
        let dual_report = evaluate_jacquier_chebyshev_rough_vol_surrogate(&dual);
        assert!(dual_report.post_calibration_rmse.val().is_finite());
        assert!(
            (dual_report.surrogate_smile_vols[0].val() - report.surrogate_smile_vols[0]).abs()
                < 1e-14
        );

        type D2 = ql_ad::Dual2<1>;
        let dual2 = JacquierDeepRoughVolSurrogateSpec {
            forward: D2::from_value(100.0),
            maturity: D2::from_value(1.0),
            initial_var_xi0: D2::from_value(0.04),
            hurst_h: D2::variable(0.1, 0),
            vol_of_vol_eta: D2::from_value(0.4),
            spot_vol_corr_rho: D2::from_value(-0.5),
            target_market_vols_3_strikes: [
                D2::from_value(0.20),
                D2::from_value(0.21),
                D2::from_value(0.22),
            ],
            log_moneyness_strikes: [
                D2::from_value(0.0),
                D2::from_value(0.0),
                D2::from_value(0.0),
            ],
        };
        let dual2_report = evaluate_jacquier_chebyshev_rough_vol_surrogate(&dual2);
        assert!(dual2_report.post_calibration_rmse.val().is_finite());
        assert!((dual2_report.calibrated_hurst_h.val() - report.calibrated_hurst_h).abs() < 1e-14);

        let guard = ql_ad::TapeScope::guard_with_hessian();
        let tape_spec = ql_ad::TapeScope::with_active(|tape| JacquierDeepRoughVolSurrogateSpec {
            forward: tape.input(100.0),
            maturity: ql_ad::TapeVar::from_f64(1.0),
            initial_var_xi0: ql_ad::TapeVar::from_f64(0.04),
            hurst_h: ql_ad::TapeVar::from_f64(0.1),
            vol_of_vol_eta: ql_ad::TapeVar::from_f64(0.4),
            spot_vol_corr_rho: ql_ad::TapeVar::from_f64(-0.5),
            target_market_vols_3_strikes: [
                ql_ad::TapeVar::from_f64(0.20),
                ql_ad::TapeVar::from_f64(0.21),
                ql_ad::TapeVar::from_f64(0.22),
            ],
            log_moneyness_strikes: [
                ql_ad::TapeVar::from_f64(0.0),
                ql_ad::TapeVar::from_f64(0.0),
                ql_ad::TapeVar::from_f64(0.0),
            ],
        });
        let tape_report = evaluate_jacquier_chebyshev_rough_vol_surrogate(&tape_spec);
        assert!(tape_report.post_calibration_rmse.val().is_finite());
        drop(guard);
    }
}
