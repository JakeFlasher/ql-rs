use ql_ad::Real;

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

fn bergomi_weights<T: Real>(theta: T, rho12: T) -> (T, T) {
    let one_m_theta = T::one() - theta;
    let norm = (one_m_theta * one_m_theta
        + theta * theta
        + T::from_f64(2.0) * rho12 * theta * one_m_theta)
        .max_val(T::from_f64(1e-12))
        .sqrt();
    (one_m_theta / norm, theta / norm)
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
    pub bergomi_skew_stickiness_ratio_ssr: T,
}
pub fn evaluate_bergomi_forward_start_and_var_strip<T: Real>(
    s: &BergomiForwardStartAndVarStripSpec<T>,
) -> BergomiForwardStartAndVarStripReport<T> {
    let t1 = s.forward_start_t1.max_val(T::zero());
    let t2 = s.expiry_t2.max_val(t1 + T::from_f64(1e-8));
    let tau = (t2 - t1).max_val(T::from_f64(1e-8));
    let kap = s.xi_curve_decay.max_val(T::from_f64(1e-12));
    let m1 = s.xi_long_run
        + (s.params.xi0 - s.xi_long_run) * ((-kap * t1).exp() - (-kap * t2).exp()) / (kap * tau);
    let (w1_norm, w2_norm) = bergomi_weights(s.params.theta, s.params.rho12);
    let w1 = s.params.omega * w1_norm;
    let w2 = s.params.omega * w2_norm;
    let sig11 = (T::one() - (-T::from_f64(2.0) * s.params.k1 * t1).exp())
        / (T::from_f64(2.0) * s.params.k1.max_val(T::from_f64(1e-12)));
    let sig22 = (T::one() - (-T::from_f64(2.0) * s.params.k2 * t1).exp())
        / (T::from_f64(2.0) * s.params.k2.max_val(T::from_f64(1e-12)));
    let sig12 = s.params.rho12 * (T::one() - (-(s.params.k1 + s.params.k2) * t1).exp())
        / (s.params.k1 + s.params.k2).max_val(T::from_f64(1e-12));
    let mut xu_arr = [T::zero(); 8];
    let mut e_k1 = [T::zero(); 8];
    let mut e_k2 = [T::zero(); 8];
    for i in 0..8 {
        let u = t1 + tau * (GL8_NODES[i] + 1.0) * 0.5;
        let u_minus_t1 = u - t1;
        xu_arr[i] = s.xi_long_run + (s.params.xi0 - s.xi_long_run) * (-kap * u).exp();
        e_k1[i] = (-s.params.k1 * u_minus_t1).exp();
        e_k2[i] = (-s.params.k2 * u_minus_t1).exp();
    }
    let w1_sq_s11 = w1 * w1 * sig11;
    let w2_sq_s22 = w2 * w2 * sig22;
    let w12_s12 = w1 * w2 * sig12;
    let mut m2 = T::zero();
    let mut m1_q = T::zero();
    for a in 0..8 {
        let xa = xu_arr[a];
        let wa = GL8_WEIGHTS[a] * 0.5;
        m1_q += xa * wa;
        let e1a = e_k1[a];
        let e2a = e_k2[a];
        // Diagonal (a == b)
        let cy_aa = w1_sq_s11 * (e1a * e1a) + w2_sq_s22 * (e2a * e2a) + w12_s12 * (e1a * e2a * 2.0);
        m2 += xa * xa * cy_aa.exp() * (wa * wa);
        // Symmetric off-diagonal (b > a)
        for b in (a + 1)..8 {
            let cy = w1_sq_s11 * (e1a * e_k1[b])
                + w2_sq_s22 * (e2a * e_k2[b])
                + w12_s12 * (e1a * e_k2[b] + e_k1[b] * e2a);
            let w_ab = wa * GL8_WEIGHTS[b];
            m2 += xa * xu_arr[b] * cy.exp() * w_ab;
        }
    }
    let m1_q2 = m1_q * m1_q;
    let nu = (m2 / m1_q2.max_val(T::from_f64(1e-16)))
        .max_val(T::one())
        .ln();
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
    let m1_spot = if (kap * t2).abs().val() < 1e-5 {
        s.xi_long_run + (s.params.xi0 - s.xi_long_run) * (T::one() - T::from_f64(0.5) * kap * t2)
    } else {
        s.xi_long_run + (s.params.xi0 - s.xi_long_run) * (T::one() - (-kap * t2).exp()) / (kap * t2)
    };
    let mut spot_p = s.params;
    spot_p.xi0 = m1_spot;
    let (spot_atm, spot_skew, spot_curv) = bergomi_2f_smile_moments_bg(&spot_p, t2);
    let spot_iv = spot_atm
        + spot_skew * s.log_moneyness_k
        + T::from_f64(0.5) * spot_curv * s.log_moneyness_k * s.log_moneyness_k;
    let fs_iv = fs_raw;
    let fi_1 = crate::short_rate::decay_integral_ratio(s.params.k1 * tau);
    let fi_2 = crate::short_rate::decay_integral_ratio(s.params.k2 * tau);
    let i2_1 = bg_i2(s.params.k1, tau);
    let i2_2 = bg_i2(s.params.k2, tau);
    let numerator =
        (w1 * s.params.rho_s1 * fi_1 * fi_1 + w2 * s.params.rho_s2 * fi_2 * fi_2) * tau * tau;
    let denominator = w1 * s.params.rho_s1 * i2_1 + w2 * s.params.rho_s2 * i2_2;
    let denom_scale =
        (w1.val().abs() * i2_1.val().abs() + w2.val().abs() * i2_2.val().abs()).max(1e-30);
    let ssr_raw = if denominator.val().abs() <= 1e-15 * denom_scale {
        if numerator.val().abs() <= 1e-15 * denom_scale {
            // Symmetric zero-correlation limit rho_s1 = rho_s2 -> 0 avoids 0/0 NaN.
            let w_denom = w1 * i2_1 + w2 * i2_2;
            if w_denom.val().abs() > 1e-30 {
                (w1 * fi_1 * fi_1 + w2 * fi_2 * fi_2) * tau * tau / w_denom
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
        vol_swap_convexity_spread_bps: T::from_f64(10000.0) * (fair - vfair),
        spot_start_atm_skew: spot_skew,
        forward_start_atm_skew: fss,
        bergomi_skew_stickiness_ratio_ssr: ssr,
    }
}
fn bg_j<T: Real>(a: T, t: T) -> T {
    t * crate::short_rate::decay_integral_ratio(a * t)
}
fn bg_i2<T: Real>(a: T, t: T) -> T {
    let x = a * t;
    if x.val().abs() <= 0.5 {
        let mut p = T::one();
        for n in (3..=26).rev() {
            p = T::one() - x * p / n as f64;
        }
        t * t * p * 0.5
    } else {
        t * t * (x + (-x).exp_m1()) / (x * x)
    }
}

/// Computes the 8 strike-independent Bergomi-Guyon temporal kernel integrals
/// `(i2_1, i2_2, k11, k22, k12, cross11, cross22, cross12)` using GL8 symmetry
/// `t - s_i == s_{7 - i}` (16 `bg_j` evaluations instead of 112), evaluating in pure
/// `f64` whenever `(k1, k2, expiry)` carry no active derivative lanes.
#[inline]
fn bg_kernel_integrals_generic<T: Real>(k1: T, k2: T, expiry: T) -> [T; 8] {
    let i2_1 = bg_i2(k1, expiry);
    let i2_2 = bg_i2(k2, expiry);
    let mut j1 = [T::zero(); 8];
    let mut j2 = [T::zero(); 8];
    for i in 0..8 {
        let s = expiry * ((GL8_NODES[i] + 1.0) * 0.5);
        j1[i] = bg_j(k1, s);
        j2[i] = bg_j(k2, s);
    }
    let mut k11 = T::zero();
    let mut k22 = T::zero();
    let mut k12 = T::zero();
    let mut cross11 = T::zero();
    let mut cross22 = T::zero();
    let mut cross12 = T::zero();
    let half_t = expiry * 0.5;
    for i in 0..8 {
        let wt = half_t * GL8_WEIGHTS[i];
        let a1 = j1[i];
        let a2 = j2[i];
        let b1 = j1[7 - i];
        let b2 = j2[7 - i];
        k11 += a1 * a1 * wt;
        k22 += a2 * a2 * wt;
        k12 += a1 * a2 * wt;
        cross11 += b1 * a1 * wt;
        cross22 += b2 * a2 * wt;
        cross12 += b2 * a1 * wt;
    }
    [i2_1, i2_2, k11, k22, k12, cross11, cross22, cross12]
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

pub fn bergomi_2f_smile_moments_bg<T: Real>(p: &Bergomi2FParams<T>, expiry: T) -> (T, T, T) {
    let (w1, w2) = bergomi_weights(p.theta, p.rho12);
    let w0 = p.xi0 * expiry;
    let s0 = p.xi0.max_val(T::from_f64(1e-14)).sqrt();
    if w0.val() <= 1e-14 {
        return (s0, T::zero(), T::zero());
    }
    let [i2_1, i2_2, k11, k22, k12, cross11, cross22, cross12] =
        bg_kernel_integrals(p.k1, p.k2, expiry);
    let xi0_32 = if p.xi0.val() > 1e-14 {
        p.xi0 * s0
    } else {
        p.xi0.powf(1.5)
    };
    let cxi = p.omega * xi0_32 * (w1 * p.rho_s1 * i2_1 + w2 * p.rho_s2 * i2_2);
    let om_xi = p.omega * p.xi0;
    let om2_xi2 = om_xi * om_xi;
    let w1_sq = w1 * w1;
    let w2_sq = w2 * w2;
    let w12 = w1 * w2;
    let cxx = om2_xi2 * (w1_sq * k11 + w2_sq * k22 + w12 * p.rho12 * k12 * 2.0);
    // By GL8 symmetry int_0^T J(k2, T-s) J(k1, s) ds == int_0^T J(k1, T-s) J(k2, s) ds == cross12.
    let cmu = om2_xi2
        * (w1_sq * p.rho_s1 * (cross11 + p.rho_s1 * k11 * 0.5)
            + w2_sq * p.rho_s2 * (cross22 + p.rho_s2 * k22 * 0.5)
            + w12 * ((p.rho_s1 + p.rho_s2) * p.rho12 * cross12 + (p.rho_s1 * p.rho_s2) * k12));
    let w0_sq = w0 * w0;
    let w0_cu = w0_sq * w0;
    let cxi_sq = cxi * cxi;
    let atm = s0
        * (T::one()
            + cxi / (w0 * 4.0)
            + (cxi_sq * 12.0 - w0 * (w0 + 4.0) * cxx + w0 * (w0 - 4.0) * cmu * 4.0)
                / (w0_cu * 32.0));
    let skew = s0 * (cxi / (w0_sq * 2.0) + (w0 * cmu * 4.0 - cxi_sq * 3.0) / (w0_cu * 8.0));
    let curv = s0 * (w0 * cmu * 4.0 + w0 * cxx - cxi_sq * 6.0) / (w0_sq * w0_sq * 4.0);
    (atm, skew, curv)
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
    let k = (strike / forward).ln();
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
    let steps = n_steps.max(1);
    let paths = n_paths.max(1);
    let dt = expiry / steps as f64;
    let (w1, w2) = bergomi_weights(p.theta, p.rho12);
    let e1 = (-p.k1 * dt).exp();
    let e2 = (-p.k2 * dt).exp();
    // Cholesky of the joint OU/spot innovations, not Brownian correlations
    // applied to marginal OU standard deviations.
    let l11 = bg_j(p.k1 * 2.0, dt).sqrt();
    let l21 = p.rho12 * bg_j(p.k1 + p.k2, dt) / l11;
    let l22 = (bg_j(p.k2 * 2.0, dt) - l21 * l21).max_val(T::zero()).sqrt();
    let l31 = p.rho_s1 * bg_j(p.k1, dt) / l11;
    let l32 = (p.rho_s2 * bg_j(p.k2, dt) - l31 * l21) / l22;
    let l33 = (dt - l31 * l31 - l32 * l32).max_val(T::zero()).sqrt();
    let var_y_steps: Vec<T> = (0..steps)
        .map(|j| {
            let t_j = dt * j as f64;
            w1 * w1 * bg_j(p.k1 * 2.0, t_j)
                + w2 * w2 * bg_j(p.k2 * 2.0, t_j)
                + w1 * w2 * p.rho12 * bg_j(p.k1 + p.k2, t_j) * 2.0
        })
        .collect();
    let discount = (-rate * expiry).exp();
    let log_spot = spot.ln();
    let rng = ql_math::PhiloxRng::new(seed);
    let mut total = T::zero();
    for path in 0..paths {
        let anti = path % 2 == 1;
        let id = (path / 2) as u64;
        let mut log_s = log_spot;
        let mut x1 = T::zero();
        let mut x2 = T::zero();
        for (j, &var_y) in var_y_steps.iter().enumerate() {
            let y_j = w1 * x1 + w2 * x2;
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
            x1 = x1 * e1 + l11 * z1;
            x2 = x2 * e2 + l21 * z1 + l22 * z2;
        }
        let s_t = log_s.exp();
        let diff = if is_call { s_t - strike } else { strike - s_t };
        let eps = 1e-4;
        let payoff = (diff + (diff * diff + eps * eps).sqrt()) * 0.5;
        total += payoff * discount;
    }
    total / paths as f64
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
        let dt = expiry.val() / n_steps as f64;
        let v1 = bg_j(p.k1.val() * 2.0, dt);
        let c12 = p.rho12.val() * bg_j(p.k1.val() + p.k2.val(), dt);
        let l11 = v1.sqrt();
        let l21 = c12 / l11;
        let l22 = (bg_j(p.k2.val() * 2.0, dt) - l21 * l21).sqrt();
        let l31 = p.rho_s1.val() * bg_j(p.k1.val(), dt) / l11;
        let l32 = (p.rho_s2.val() * bg_j(p.k2.val(), dt) - l31 * l21) / l22;
        let remainder = dt - l31 * l31 - l32 * l32;
        if ![l11, l22, remainder]
            .iter()
            .all(|x| x.is_finite() && *x > 0.0)
        {
            return Err("singular or indefinite Bergomi innovation covariance");
        }
        let price = bergomi_2f_mc_price(
            p, spot, strike, rate, div, expiry, n_steps, n_paths, is_call, seed,
        );
        if !price.all_lanes_finite() {
            return Err("non-finite Bergomi simulation");
        }
        Ok(price)
    })
}
