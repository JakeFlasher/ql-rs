use crate::cross_asset_model::heston_sv::smooth_sqrt_pos;
use crate::{Complex, CosHestonEngine, HestonParams};
use ql_ad::Real;
use ql_math::PhiloxRng;
use ql_math::scaled_math::forward_gap;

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
/// A common Brownian driver loads each exponential factor. Normalize the
/// kernel at the quoted expiry so its integrated square is T^(2H). This
/// matches the fractional loading sqrt(2H) u^(H-1/2) in variance, while the
/// smile and corrected SSR use the actual finite sum of exponentials.
/// A finite nonpositive volatility signals a breakdown of the local smile.
/// In that case the quote and option price both use the 1e-8 guard.
pub fn evaluate_bayer_friz_gatheral_markovian_rough<T: Real>(
    s: &BayerFrizGatheralMarkovianRoughSpec<T>,
) -> BayerFrizGatheralMarkovianRoughReport<T> {
    use ql_math::ou_moments::{decay_moment2, decay_ratio, exponential_b, integrated_b_product};
    use ql_math::scaled_math::forward_log_ratio;
    use ql_vol::bergomi_bg::{KernelMoments, hurst, positive_or};

    let h = hurst(s.hurst, 0.02);
    let t = positive_or(s.expiry, 1e-8);
    let m = s.num_markov_factors.clamp(2, 16);
    let rm = (1.0 + 3.2 / m as f64).min(2.5);
    let mut gam = Vec::with_capacity(m);
    let mut weights = Vec::with_capacity(m);
    let mut g = rm.powf(1.0 - 0.5 * (m as f64 + 1.0));
    for k in 1..=m {
        gam.push(T::from_f64(g));
        // A common prefactor cancels in the normalization, even at H=1/2.
        weights.push(T::from_f64(g).pow(T::from_f64(0.5) - h));
        if k == m / 2 {
            // Reanchor halfway to bound accumulated multiplication rounding.
            g = rm.powf(k as f64 + 1.0 - 0.5 * (m as f64 + 1.0));
        } else if k < m {
            g *= rm;
        }
    }

    let variance = |w: &[T]| {
        let mut sum = T::zero();
        for i in 0..m {
            for j in 0..m {
                sum += w[i] * w[j] * decay_ratio((gam[i] + gam[j]) * t);
            }
        }
        sum
    };
    let scale = t.pow(h - 0.5) / variance(&weights).sqrt();
    for w in &mut weights {
        *w *= scale;
    }
    let vm = variance(&weights) * t;
    let mut kernel = KernelMoments::<T>::default();
    for i in 0..m {
        let x = gam[i] * t;
        kernel.mass += weights[i] * decay_ratio(x);
        kernel.area += weights[i] * decay_moment2(x);
        for j in i..m {
            let y = gam[j] * t;
            let w = weights[i] * weights[j] * if i == j { 1. } else { 2. };
            kernel.square += w * integrated_b_product(x, y, 1.);
            kernel.cross += w * crate::bergomi::bg_cross(x, y);
            kernel.convolution += w * exponential_b(x, y - x, 1.);
        }
    }
    let sigma = positive_or(s.xi0, 1e-12).sqrt();
    let k = -forward_log_ratio(s.spot, s.strike, (s.rate - s.div_yield) * t);
    let smile = kernel.expansion(sigma, t, s.eta, s.rho, k);
    let imp = positive_or(smile.strike_implied_vol, 1e-8);
    let price =
        ql_vol::black_scholes_price(s.spot, s.strike, imp, t, s.rate, s.div_yield, s.is_call);
    BayerFrizGatheralMarkovianRoughReport {
        option_price: price,
        implied_vol: imp,
        atm_skew: smile.atm_skew_st,
        skew_stickiness_ratio_ssr: smile.second_order_ssr,
        markov_weights: weights,
        markov_gammas: gam,
        kernel_variance_markov: vm,
        kernel_variance_exact: t.pow(h * 2.0),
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
impl<T: Real> LiftedHestonParams<T> {
    fn classical(&self) -> Option<HestonParams<T>> {
        (self.n_factors == 1 || (self.hurst - 0.5).abs() < 1e-8).then(|| self.window_params())
    }
    fn window_params(&self) -> HestonParams<T> {
        HestonParams {
            v0: self.v0,
            kappa: self.lambda,
            theta: self.theta,
            sigma_v: self.nu,
            rho: self.rho,
        }
    }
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
    let log_r = r_n.ln();
    let rn_m1 = ((1. - a) * log_r).exp_m1();
    let c_pref = rn_m1 / den;
    let g_pref = if log_r == 0. {
        1.
    } else {
        (1. - a) / (2. - a) * ((2. - a) * log_r).exp_m1() / rn_m1
    };
    let mut c = Vec::with_capacity(n);
    let mut g = Vec::with_capacity(n);
    for i in 0..n {
        let exponent = i as f64 - n as f64 / 2.;
        c.push(c_pref * r_n.powf((1. - a) * exponent));
        g.push(g_pref * r_n.powf(exponent));
    }
    (c, g)
}

struct LiftedFactor<T: Real> {
    mean_weight: T,
    decay: T,
    forcing: T,
    psi: Complex<T>,
}

/// Exponential updates and step-average weights shared by every COS frequency.
struct LiftedHestonPrecomputed<T: Real> {
    factors: Vec<LiftedFactor<T>>,
    mean_forcing: T,
    steps: usize,
    dt: T,
    expiry: T,
}

impl<T: Real> LiftedHestonPrecomputed<T> {
    fn new(p: &LiftedHestonParams<T>, expiry: T, steps: usize) -> Self {
        use ql_math::ou_moments::{decay_moment2, decay_ratio};
        let (c, gamma) = lifted_heston_kernel(p.hurst, p.n_factors, p.r_n);
        let steps = steps.max(64);
        let dt = expiry / T::from_f64(steps as f64);
        let mut factors = Vec::with_capacity(c.len());
        let mut mean_forcing = T::zero();
        for (weight, rate) in c.into_iter().zip(gamma) {
            let x = dt * rate;
            let ratio = decay_ratio(x);
            mean_forcing += decay_moment2(x) * weight * dt;
            factors.push(LiftedFactor {
                mean_weight: ratio * weight,
                decay: (-x).exp(),
                forcing: dt * ratio,
                psi: Complex::zero(),
            });
        }
        Self {
            factors,
            mean_forcing,
            steps,
            dt,
            expiry,
        }
    }

    fn eval_unit_spot(&mut self, u: T, rate: T, div: T, p: &LiftedHestonParams<T>) -> Complex<T> {
        let z = Complex::new(T::zero(), u);
        for f in &mut self.factors {
            f.psi = Complex::zero();
        }
        let a = (z * z - z) * T::from_f64(0.5);
        let b = z * p.rho * p.nu - p.lambda;
        let c = p.nu * p.nu * 0.5;
        let d = self.mean_forcing;
        let linear = Complex::one() - b * d;
        let linear_sq = linear * linear;
        let mut phi_int = Complex::zero();
        for _ in 0..self.steps {
            // Freeze F(y) = a + by + cy² at the exponential step average y.
            // Solve y = sum_i c_i phi1(gamma_i dt) psi_i + d F(y) on the
            // branch continuous at dt=0, including the linear limit c=0.
            let mut rhs = Complex::zero();
            for f in &self.factors {
                rhs = rhs + f.psi * f.mean_weight;
            }
            rhs = rhs + a * d;
            let root = (linear_sq - rhs * (d * c * 4.)).sqrt();
            let y = (rhs + rhs) / (linear + root);
            let forcing = a + (b + y * c) * y;
            for f in &mut self.factors {
                f.psi = f.psi * f.decay + forcing * f.forcing;
            }
            // Exchanging the g0 convolution integrals gives integral(v0 F + lambda theta y).
            phi_int = phi_int + (forcing * p.v0 + y * (p.lambda * p.theta)) * self.dt;
        }
        (z * (rate - div) * self.expiry + phi_int).exp()
    }
}

/// Unit-spot lifted-Heston characteristic function using exponential factor
/// updates with an implicit step-average Riccati nonlinearity.
#[allow(clippy::too_many_arguments)]
pub fn lifted_heston_char_func_unit_spot<T: Real>(
    u: T,
    expiry: T,
    rate: T,
    div: T,
    p: &LiftedHestonParams<T>,
    steps: usize,
) -> Complex<T> {
    if let Some(h) = p.classical() {
        return h.char_func_unit_spot(Complex::from_real(u), rate, div, expiry);
    }
    LiftedHestonPrecomputed::new(p, expiry, steps).eval_unit_spot(u, rate, div, p)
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
    if let Some(h) = p.classical() {
        return engine.price(&h, spot, strike, rate, div, expiry, is_call);
    }
    let mut precomputed = LiftedHestonPrecomputed::new(p, expiry, ode_steps);
    let market = crate::cos::CosMarket::new(spot, rate, div, expiry, is_call);
    engine.heston_expansion(market, &p.window_params()).single(
        strike,
        |u| precomputed.eval_unit_spot(u.re, T::zero(), T::zero(), p),
        None,
    )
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
    if let Some(h) = p.classical() {
        return engine.price_strikes(&h, spot, rate, div, expiry, strikes, is_call);
    }
    let mut precomputed = LiftedHestonPrecomputed::new(p, expiry, ode_steps);
    let market = crate::cos::CosMarket::new(spot, rate, div, expiry, is_call);
    engine.heston_expansion(market, &p.window_params()).strip(
        strikes,
        |u| precomputed.eval_unit_spot(u.re, T::zero(), T::zero(), p),
        crate::cos::CosStripTermLimit::STANDARD,
    )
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
    if expiry.val() == 0. {
        return (if is_call {
            spot - strike
        } else {
            strike - spot
        })
        .max_val(T::zero());
    }
    let n = n_steps.max(2);
    let dt = expiry / T::from_f64(n as f64);
    let kernel = crate::rbergomi_turbo::BlpKernel::new(params.hurst, n);
    let sqrt_dt = dt.sqrt();
    let dt_h = dt.powf(params.hurst);
    let drift = params.eta * params.eta * dt_h * dt_h * 0.5;
    let unit_variances = kernel.unit_variances();
    let rho_sq = params.rho * params.rho;
    let rho_complement = (T::one() - rho_sq).max_val(T::zero());
    let forward = spot * ((rate - div) * expiry).exp();
    let discount = (-rate * expiry).exp();
    let mut logs = Vec::with_capacity(n_paths.max(2));
    let mut variances = Vec::with_capacity(n_paths.max(2));
    fn nr(s: &mut u64) -> f64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((*s >> 11) as f64 + 0.5) / 9007199254740992.;
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let v = ((*s >> 11) as f64 + 0.5) / 9007199254740992.;
        (-2. * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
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
                if j + 1 < n {
                    convolution[j + 1] = kernel.c_h * u1 + kernel.s_h * u2;
                    for k in 0..j {
                        convolution[j + 1] += kernel.weights[j + 1 - k] * shocks[k];
                    }
                }
            }
        }
        let mut log_s = T::zero();
        let mut qv = T::zero();
        for k in 0..n {
            let conv = dt_h * (convolution[k] * sign);
            let v = params.xi0 * (params.eta * conv - drift * unit_variances[k]).exp();
            log_s += params.rho * smooth_sqrt_pos(v) * (sqrt_dt * (shocks[k] * sign))
                - rho_sq * v * dt * 0.5;
            qv += rho_complement * v * dt;
        }
        logs.push(log_s);
        variances.push(qv);
    }
    let (_, near) = center_returns(&mut logs, true);
    let unit = payoff_unit(forward.val().max(strike.val()), logs.len());
    let gap = forward_gap(spot, strike, (rate - div) * expiry, forward) / unit;
    let (forward, strike) = (forward / unit, strike / unit);
    let mut sum = T::zero();
    for (x, v) in logs.into_iter().zip(variances) {
        let (f, delta) = if near {
            (forward * (T::one() + x), gap + forward * x)
        } else {
            let f = forward * x;
            (f, f - strike)
        };
        sum += ql_vol::black76_price_with_difference(
            f,
            strike,
            delta,
            smooth_sqrt_pos(v),
            T::one(),
            discount,
            is_call,
        );
    }
    sum / n_paths.max(2) as f64 * unit
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct QuadraticRoughHestonParams<T: Real = f64> {
    pub hurst: f64,
    /// Combined diffusion loading on the same Brownian shock as equity.
    /// In Gatheral–Jusselin–Rosenbaum notation this is lambda times eta.
    pub nu: T,
    pub lambda: T,
    pub a: T,
    pub b: T,
    pub c: T,
    pub z0: T,
}

/// Supply VIX strikes as decimal volatility, e.g. 0.20 for 20%.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatheralRosenbaumJointSpxVixQrhSpec<T: Real = f64> {
    pub params: QuadraticRoughHestonParams<T>,
    pub spot: T,
    pub spx_strike: T,
    pub vix_strike: T,
    pub expiry: T,
    pub rate: T,
}

/// Volatilities, VIX futures and discounted VIX premiums use decimal units.
/// Both ATM skews are signed slopes per unit of log strike.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatheralRosenbaumJointSpxVixQrhReport<T: Real = f64> {
    pub spx_implied_vol: T,
    pub spx_atm_skew: T,
    pub vix_futures_fair_value: T,
    /// Square root of the expected squared VIX.
    pub vix_variance_swap_strike: T,
    pub vix_call_option_price: T,
    pub vix_implied_vol: T,
    pub vix_atm_upside_skew: T,
    /// Absolute leading-order asymmetry diagnostic.
    pub zumbach_time_reversal_asymmetry: T,
}

/// Joint approximation using the SPX expansion and a nine-node Gaussian
/// approximation for the factor driving the 30-day VIX. VIX implied vol
/// inverts the smoothed option on that same rule, with zero for no time
/// value and NaN if inversion fails.
pub fn evaluate_gatheral_rosenbaum_joint_spx_vix_qrh<T: Real>(
    s: &GatheralRosenbaumJointSpxVixQrhSpec<T>,
) -> GatheralRosenbaumJointSpxVixQrhReport<T> {
    let p = &s.params;
    let fwd_spx = s.spot * (s.rate * s.expiry).exp();
    let (iv, spx_atm_skew) = qrh_smile(p, fwd_spx, s.spx_strike, s.expiry);
    let zb = p.z0 - p.b;
    let v0 = (p.a * zb * zb + p.c).max_val(T::zero());
    let h = p.hurst.clamp(0.02, 0.49);
    let gh = T::from_f64(libm::tgamma(h + 0.5));
    // At zero expiry the state is deterministic; fractional time derivatives
    // are not identified there. Do not manufacture NaNs in unrelated lanes.
    let t_h = if s.expiry.val() == 0.0 {
        T::zero()
    } else {
        s.expiry.powf(h)
    };
    let scale = v0 / (T::from_f64(2.0 * h) * gh * gh);
    let decay = crate::short_rate::decay_integral_ratio(T::from_f64(2.0) * p.lambda * s.expiry);
    let sqrt_varz = p.nu * t_h * smooth_sqrt_pos(scale * decay);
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
    let mut vv = T::zero();
    let dv_decay = (-p.lambda * dv).exp();
    let dv_var = p.nu * p.nu * scale * dv.powf(2.0 * h) * dv_decay;
    let mut levels = [T::zero(); 9];
    for i in 0..9 {
        let z = muz + sqrt_varz * nodes[i];
        let fwd = p.a * ((z - p.b) * (z - p.b) * dv_decay + dv_var) + p.c;
        levels[i] = smooth_sqrt_pos(fwd);
        vv += fwd * weights[i];
    }
    let quotes = crate::vix::VixQuadrature::new(levels, weights, s.expiry, 1e-6);
    let (call, _, vix_implied_vol) = quotes.option(s.vix_strike);
    let zshock = p.nu * smooth_sqrt_pos(v0) * t_h;
    let asym = T::from_f64(4.0) * p.a * p.b * zshock;
    GatheralRosenbaumJointSpxVixQrhReport {
        spx_implied_vol: iv,
        spx_atm_skew,
        vix_futures_fair_value: quotes.forward,
        vix_variance_swap_strike: smooth_sqrt_pos(vv),
        vix_call_option_price: (-s.rate * s.expiry).exp() * call,
        vix_implied_vol,
        vix_atm_upside_skew: quotes.atm_skew(),
        zumbach_time_reversal_asymmetry: asym.abs(),
    }
}

pub fn qrh_implied_vol_expansion<T: Real>(
    p: &QuadraticRoughHestonParams<T>,
    forward: T,
    strike: T,
    expiry: T,
) -> T {
    qrh_smile(p, forward, strike, expiry).0
}

fn qrh_smile<T: Real>(
    p: &QuadraticRoughHestonParams<T>,
    forward: T,
    strike: T,
    expiry: T,
) -> (T, T) {
    let h = p.hurst.clamp(0.02, 0.49);
    let t = expiry.max_val(T::from_f64(1e-8));
    let zb = p.z0 - p.b;
    let v0 = p.a * zb * zb + p.c;
    if crate::cos::passive_zero(p.a)
        || (v0.val() == 0. && (p.lambda.val() == 0. || p.z0.val() == 0.))
    {
        return (smooth_sqrt_pos(v0), T::zero());
    }
    // At zero initial variance with nonzero drift the smile expansion
    // remains singular. Keep its original regularization only there.
    let v0 = if v0.val() > 0. {
        v0
    } else {
        T::from_f64(1e-10)
    };
    let gh = libm::tgamma(h + 1.5);
    let th = t.powf(h);
    let eta_h = p.nu * th / (T::from_f64(gh) + p.lambda * t.powf(h + 0.5));
    let atm_var = v0 + p.a * eta_h * eta_h * v0 * (2.0 * h / (2.0 * h + 1.0)) * 0.5;
    let atm = atm_var.sqrt();
    let k = (strike / forward).ln();
    let loading = p.a * zb / atm;
    let slope = loading * eta_h / t.sqrt();
    let linear = atm + slope * k;
    let bend = eta_h * k / t.sqrt();
    let curvature = p.a + loading * loading * (2. * (1. - 2. * h) / (1. + 2. * h));
    let variance = linear * linear + bend * bend * curvature / atm;
    (variance.max_val(atm_var * 0.04).sqrt(), slope)
}

// Keep the symmetric delta of the old smoothed payoff at an exact tie.
fn rough_payoff<T: Real>(gap: T, is_call: bool) -> T {
    let x = if is_call { gap } else { -gap };
    if x.val() == 0. {
        x * 0.5
    } else {
        x.max_val(T::zero())
    }
}

// A passive unit avoids overflowing the payoff sum without changing
// ordinary arithmetic, the order of paths, or their weights.
pub(crate) fn payoff_unit(scale: f64, paths: usize) -> f64 {
    if (scale * paths as f64).is_finite() {
        1.
    } else {
        scale
    }
}

// Convert carry-free logs to growth factors in caller order. If the
// sample is concentrated, store displacements from one instead. Matching
// the sample forward can bias small path counts.
pub(crate) fn center_returns<T: Real>(logs: &mut [T], control: bool) -> (T, bool) {
    let n = logs.len() as f64;
    let pivot = if control {
        logs.iter()
            .map(|x| x.val())
            .fold(f64::NEG_INFINITY, f64::max)
    } else {
        0.
    };
    let near = logs.iter().all(|x| (x.val() - pivot).abs() < 0.5);
    let mut mean = T::zero();
    for x in logs.iter_mut() {
        let shifted = *x - pivot;
        *x = if near {
            shifted.exp_m1()
        } else {
            shifted.exp()
        };
        mean += *x;
    }
    mean = mean / n;
    let level = if near { mean + T::one() } else { mean };
    if control {
        for x in logs {
            *x = if near {
                (*x - mean) / level
            } else {
                *x / level
            };
        }
    }
    (level * pivot.exp(), near)
}

fn matched_vanilla<T: Real>(
    mut logs: Vec<T>,
    spot: T,
    strike: T,
    rate: T,
    div: T,
    t: T,
    is_call: bool,
) -> T {
    let n = logs.len();
    let (_, near) = center_returns(&mut logs, true);
    let prepaid = spot * (-div * t).exp();
    let df = (-rate * t).exp();
    let discounted_strike = strike * df;
    let unit = payoff_unit(prepaid.val().max(discounted_strike.val()), n);
    let growth = (rate - div) * t;
    let gap = if growth.val().abs() < 1e-8 {
        forward_gap(spot, strike, growth, spot * growth.exp()) * df / unit
    } else {
        (prepaid - discounted_strike) / unit
    };
    let (prepaid, discounted_strike) = (prepaid / unit, discounted_strike / unit);
    let mut sum = T::zero();
    for x in logs {
        let path_gap = if near {
            gap + prepaid * x
        } else {
            prepaid * x - discounted_strike
        };
        sum += rough_payoff(path_gap, is_call);
    }
    sum / n as f64 * unit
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
    if expiry.val() == 0. {
        return rough_payoff(spot - strike, is_call);
    }
    let h = p.hurst.clamp(0.02, 0.49);
    let steps = n_steps.max(4);
    let paths = n_paths.max(2);
    let dt = expiry / steps as f64;
    let sqrt_dt = dt.sqrt();
    let gh = libm::tgamma(h + 1.5);
    let dt_h = dt.powf(h - 0.5);
    let mut w_k = Vec::with_capacity(steps + 1);
    w_k.push(T::zero());
    for k in 1..=steps {
        let diff = (k as f64).powf(h + 0.5) - ((k - 1) as f64).powf(h + 0.5);
        w_k.push(dt_h * (diff / gh));
    }
    let rng = PhiloxRng::new(seed);
    let mut logs = Vec::with_capacity(paths);
    let mut dz_hist = vec![T::zero(); steps];
    for path in 0..paths {
        let anti = path % 2 == 1;
        let id = (path / 2) as u64;
        let mut log_s = T::zero();
        let mut z = p.z0;
        for i in 0..steps {
            let zb = z - p.b;
            let v = (p.a * zb * zb + p.c).max_val(T::zero());
            let sqrt_v = smooth_sqrt_pos(v);
            let eps = rng.normal4(id, i as u32)[0] * if anti { -1.0 } else { 1.0 };
            let dw = sqrt_dt * eps;
            log_s += sqrt_v * dw - v * 0.5 * dt;
            dz_hist[i] = -p.lambda * z * dt + p.nu * sqrt_v * dw;
            let mut conv = T::zero();
            for (j, &dz_j) in dz_hist.iter().enumerate().take(i + 1) {
                conv += w_k[i + 1 - j] * dz_j;
            }
            z = p.z0 + conv;
        }
        logs.push(log_s);
    }
    matched_vanilla(logs, spot, strike, rate, div, expiry, is_call)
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
    if expiry.val() == 0. {
        return rough_payoff(spot - strike, true);
    }
    let n_paths = paths.max(2);
    let n_steps = 8usize;
    let dt = expiry / n_steps as f64;
    let sqrt_dt = dt.sqrt();
    let vol_floor = vol.abs().min_val(T::from_f64(0.01));
    let [e10, e11, e20, e21] = [8., 1.5, 6., 1.].map(|speed| (-dt * speed).exp_m1());
    let [w10, w11] =
        [8., 1.5].map(|speed| crate::short_rate::decay_integral_ratio(dt * speed) * speed);
    let one_m_theta1 = T::one() - p.theta1;
    let one_m_theta2 = T::one() - p.theta2;
    let rng = PhiloxRng::new(0x5044_5634_u64);

    let mut logs = Vec::with_capacity(n_paths);
    for pth in 0..n_paths {
        let anti = pth % 2 == 1;
        let pair = (pth / 2) as u64;
        let sgn = if anti { -1.0 } else { 1.0 };
        let mut log_s = T::zero();
        let mut r10 = p.r10;
        let mut r11 = p.r11;
        let mut r20 = p.r20.max_val(T::zero());
        let mut r21 = p.r21.max_val(T::zero());

        for step in 0..n_steps {
            let z = rng.normal4(pair, step as u32)[0] * sgn;
            let dw = sqrt_dt * z;
            let r1 = one_m_theta1 * r10 + p.theta1 * r11;
            let r2 = one_m_theta2 * r20 + p.theta2 * r21;
            let sig = (p.beta0 + p.beta1 * r1 + p.beta2 * smooth_sqrt_pos(r2)).max_val(vol_floor);
            let sig_dw = sig * dw;
            let sig2 = sig * sig;
            log_s += sig_dw - sig2 * 0.5 * dt;
            r10 += e10 * r10 + w10 * sig_dw;
            r11 += e11 * r11 + w11 * sig_dw;
            r20 += e20 * (r20 - sig2);
            r21 += e21 * (r21 - sig2);
        }
        logs.push(log_s);
    }
    matched_vanilla(logs, spot, strike, rate, T::zero(), expiry, true)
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
    for path in &s.sample_paths {
        let sg = sig_path(&s.time_grid, path);
        let x0 = path.first().copied().unwrap_or(T::zero());
        let elapsed = sg.0[0];
        let avg = if elapsed.val() > 0. {
            x0 + sg.1[2] / elapsed
        } else {
            x0
        };
        let y = s.discount_factor * ql_ad::smooth_positive_part(avg - s.strike, 1e-4).0;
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

use ql_vol::surface::gamma_real;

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
            if s.forward.all_lanes_finite()
                && s.maturity.all_lanes_finite()
                && s.initial_var_xi0.all_lanes_finite()
                && s.target_market_vols_3_strikes
                    .iter()
                    .all(|x| x.all_lanes_finite())
                && s.log_moneyness_strikes.iter().all(|x| x.all_lanes_finite()) =>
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
    ql_ad::TapeScope::rollback_on_err(|| {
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
    })
}
