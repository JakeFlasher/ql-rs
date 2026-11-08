#![allow(clippy::excessive_precision)]
use ql_ad::Real;
use ql_math::bivariate_normal_cdf;
use ql_vol::black_scholes_price;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RainbowKind {
    CallOnMin,
    CallOnMax,
    PutOnMin,
    PutOnMax,
}

pub struct StulzRainbowEngine;
impl StulzRainbowEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real>(
        s1: T,
        s2: T,
        k: T,
        r: T,
        q1: T,
        q2: T,
        v1: T,
        v2: T,
        rho: T,
        t: T,
        kind: RainbowKind,
    ) -> T {
        let sqrt_t = t.sqrt();
        let df_q1 = (-q1 * t).exp();
        let df_q2 = (-q2 * t).exp();
        let df_r = (-r * t).exp();
        if k.val() <= 0.0 {
            return match kind {
                RainbowKind::CallOnMin => {
                    Self::expected_min(s1, s2, q1, q2, v1, v2, rho, t, sqrt_t, df_q1, df_q2)
                }
                RainbowKind::CallOnMax => {
                    s1 * df_q1 + s2 * df_q2
                        - Self::expected_min(s1, s2, q1, q2, v1, v2, rho, t, sqrt_t, df_q1, df_q2)
                }
                RainbowKind::PutOnMin | RainbowKind::PutOnMax => T::zero(),
            };
        }
        // Stulz (1982) image formula for a call on the minimum.
        let variance = (v1 * v1 + v2 * v2 - rho * v1 * v2 * 2.0).max_val(T::from_f64(1e-16));
        let sig = variance.sqrt();
        let sig_t = (variance * t).sqrt().max_val(T::from_f64(1e-8));
        let d = ((s1 / s2).ln() + (q2 - q1 + variance * 0.5) * t) / sig_t;
        let st1 = v1 * sqrt_t;
        let st2 = v2 * sqrt_t;
        let y1 = ((s1 / k).ln() + (r - q1 + v1 * v1 * 0.5) * t) / st1;
        let y2 = ((s2 / k).ln() + (r - q2 + v2 * v2 * 0.5) * t) / st2;
        let rho1 = (v1 - rho * v2) / sig;
        let rho2 = (v2 - rho * v1) / sig;
        let cmin = s1 * df_q1 * bivariate_normal_cdf(y1, -d, -rho1)
            + s2 * df_q2 * bivariate_normal_cdf(y2, d - sig_t, -rho2)
            - k * df_r * bivariate_normal_cdf(y1 - st1, y2 - st2, rho);
        match kind {
            RainbowKind::CallOnMin => cmin,
            RainbowKind::CallOnMax => {
                let c1 = black_scholes_price(s1, k, v1, t, r, q1, true);
                let c2 = black_scholes_price(s2, k, v2, t, r, q2, true);
                c1 + c2 - cmin
            }
            RainbowKind::PutOnMin => {
                let emin = Self::expected_min(s1, s2, q1, q2, v1, v2, rho, t, sqrt_t, df_q1, df_q2);
                cmin - emin + k * df_r
            }
            RainbowKind::PutOnMax => {
                let c1 = black_scholes_price(s1, k, v1, t, r, q1, true);
                let c2 = black_scholes_price(s2, k, v2, t, r, q2, true);
                let cmax = c1 + c2 - cmin;
                let emin = Self::expected_min(s1, s2, q1, q2, v1, v2, rho, t, sqrt_t, df_q1, df_q2);
                let emax = s1 * df_q1 + s2 * df_q2 - emin;
                cmax - emax + k * df_r
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn expected_min<T: Real>(
        s1: T,
        s2: T,
        q1: T,
        q2: T,
        v1: T,
        v2: T,
        rho: T,
        t: T,
        sqrt_t: T,
        df_q1: T,
        df_q2: T,
    ) -> T {
        let var = (v1 * v1 + v2 * v2 - rho * 2.0 * v1 * v2).max_val(T::from_f64(1e-14));
        let st = var.sqrt() * sqrt_t;
        if st.val() < 1e-8 {
            return (s1 * df_q1).min_val(s2 * df_q2);
        }
        let d = ((s1 / s2).ln() + (q2 - q1 + var * 0.5) * t) / st;
        s1 * df_q1 * (-d).norm_cdf() + s2 * df_q2 * (d - st).norm_cdf()
    }
}

pub struct TwoAssetCorrelationEngine;
impl TwoAssetCorrelationEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real>(
        s1: T,
        s2: T,
        k1: T,
        k2: T,
        r: T,
        q1: T,
        q2: T,
        v1: T,
        v2: T,
        rho: T,
        t: T,
        is_call: bool,
    ) -> T {
        let st1 = v1 * t.sqrt();
        let st2 = v2 * t.sqrt();
        let y1 = ((s1 / k1).ln() + (r - q1 - v1 * v1 * 0.5) * t) / st1;
        let y2 = ((s2 / k2).ln() + (r - q2 - v2 * v2 * 0.5) * t) / st2;
        if is_call {
            (s2 * (-q2 * t).exp() * bivariate_normal_cdf(y2 + st2, y1 + rho * st2, rho)
                - k2 * (-r * t).exp() * bivariate_normal_cdf(y2, y1, rho))
            .max_val(T::zero())
        } else {
            (k2 * (-r * t).exp() * bivariate_normal_cdf(-y2, -y1, rho)
                - s2 * (-q2 * t).exp() * bivariate_normal_cdf(-y2 - st2, -y1 - rho * st2, rho))
            .max_val(T::zero())
        }
    }
}

pub struct DengLiZhouSpreadBasketEngine;
impl DengLiZhouSpreadBasketEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn price_spread<T: Real>(
        s1: T,
        s2: T,
        k: T,
        r: T,
        q1: T,
        q2: T,
        v1: T,
        v2: T,
        rho: T,
        t: T,
        is_call: bool,
    ) -> T {
        let sqrt_t = t.sqrt();
        let df_r = (-r * t).exp();
        let df_q1 = (-q1 * t).exp();
        let df_q2 = (-q2 * t).exp();
        if k.val().abs() < 1e-14 {
            let vv = (v1 * v1 + v2 * v2 - rho * 2.0 * v1 * v2).max_val(T::from_f64(1e-14));
            let st = vv.sqrt() * sqrt_t;
            let d1 = ((s1 / s2).ln() + (q2 - q1 + vv * 0.5) * t) / st;
            let d2 = d1 - st;
            let call = s1 * df_q1 * d1.norm_cdf() - s2 * df_q2 * d2.norm_cdf();
            return if is_call {
                call
            } else {
                call - s1 * df_q1 + s2 * df_q2
            };
        }
        // Li--Deng--Zhou boundary expansion in its equivalent conditional
        // one-dimensional lognormal representation.  Conditioning on the
        // second asset retains the full correlation rather than using Kirk's
        // first-order variance proxy.
        const X: [f64; 8] = [
            -2.930_637_420_257_244,
            -1.981_656_756_695_843,
            -1.157_193_712_446_78,
            -0.381_186_990_207_322_1,
            0.381_186_990_207_322_1,
            1.157_193_712_446_78,
            1.981_656_756_695_843,
            2.930_637_420_257_244,
        ];
        const W: [f64; 8] = [
            0.000_199_604_072_211_367_6,
            0.017_077_983_007_413_48,
            0.207_802_325_814_891_9,
            0.661_147_012_558_241_3,
            0.661_147_012_558_241_3,
            0.207_802_325_814_891_9,
            0.017_077_983_007_413_48,
            0.000_199_604_072_211_367_6,
        ];
        let st = sqrt_t;
        let var_cond = (v1 * v1 * (T::one() - rho * rho) * t).max_val(T::from_f64(1e-16));
        let vol_cond = var_cond.sqrt();
        let ln_s1 = s1.ln();
        let drift1 = (r - q1 - v1 * v1 * 0.5) * t;
        let drift2 = (r - q2 - v2 * v2 * 0.5) * t;
        let exp_half_var = (var_cond * 0.5).exp();
        let v1_st = v1 * st;
        let v2_st = v2 * st;
        let inv_sqrt_pi = T::from_f64(1.0 / std::f64::consts::PI.sqrt());
        let mut call = T::zero();
        for i in 0..X.len() {
            let z = T::from_f64(X[i] * 2.0_f64.sqrt());
            let s2_t = s2 * (drift2 + v2_st * z).exp();
            let f1_cond = (ln_s1 + drift1 + rho * v1_st * z).exp() * exp_half_var;
            let strike_cond = s2_t + k;
            if strike_cond.val() <= 0.0 {
                call += T::from_f64(W[i]) * inv_sqrt_pi * (f1_cond - strike_cond);
                continue;
            }
            let d1 = (f1_cond / strike_cond).ln() / vol_cond + vol_cond * 0.5;
            let d2 = d1 - vol_cond;
            call += T::from_f64(W[i])
                * inv_sqrt_pi
                * (f1_cond * d1.norm_cdf() - strike_cond * d2.norm_cdf());
        }
        call *= df_r;
        if is_call {
            call
        } else {
            call - s1 * df_q1 + s2 * df_q2 + k * df_r
        }
    }
}

pub struct LevyBasketEngine;
impl LevyBasketEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn price_basket<T: Real>(
        spots: &[T],
        weights: &[T],
        vols: &[T],
        divs: &[T],
        corr: &[Vec<T>],
        strike: T,
        rate: T,
        expiry: T,
        is_call: bool,
    ) -> T {
        let n = spots
            .len()
            .min(weights.len())
            .min(vols.len())
            .min(divs.len())
            .min(corr.len());
        if n == 0 {
            return ql_vol::black76_price(
                T::zero(),
                strike,
                T::zero(),
                expiry,
                (-rate * expiry).exp(),
                is_call,
            );
        }
        let mut wf = vec![T::zero(); n];
        let mut forward = T::zero();
        for i in 0..n {
            wf[i] = weights[i] * spots[i] * ((rate - divs[i]) * expiry).exp();
            forward += wf[i];
        }
        let mut var = T::zero();
        for i in 0..n {
            // The covariance matrix is symmetric, so evaluate each off-diagonal
            // contribution once and double it.
            for j in 0..=i {
                let corr_ij =
                    corr[i]
                        .get(j)
                        .copied()
                        .unwrap_or(if i == j { T::one() } else { T::zero() });
                let term =
                    wf[i] * wf[j] * ((corr_ij * vols[i] * vols[j] * expiry).exp() - T::one());
                if i == j {
                    var += term;
                } else {
                    var += T::from_f64(2.0) * term;
                }
            }
        }
        let ratio = (T::one()
            + var.max_val(T::zero()) / (forward * forward).max_val(T::from_f64(1e-24)))
        .ln();
        let vol = (ratio / expiry.max_val(T::from_f64(1e-12)))
            .max_val(T::zero())
            .sqrt();
        ql_vol::black76_price(
            forward,
            strike,
            vol,
            expiry,
            (-rate * expiry).exp(),
            is_call,
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChoiSumOfBsmBasketSpec<T: Real = f64> {
    pub spots: Vec<T>,
    pub weights: Vec<T>,
    pub vols: Vec<T>,
    pub div_yields: Vec<T>,
    pub correlation_matrix: Vec<Vec<T>>,
    pub strike: T,
    pub risk_free_rate: T,
    pub expiry: T,
    pub is_call: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChoiSumOfBsmValuation<T: Real = f64> {
    pub price: T,
    pub raw_quadrature_price: T,
    pub control_variate_correction: T,
    pub deltas: Vec<T>,
    pub first_factor_loadings: Vec<T>,
}

fn cholesky_lower_generic<T: Real>(a: &[T], n: usize) -> Vec<T> {
    let mut l = vec![T::zero(); n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                l[i * n + i] = sum.max_val(T::from_f64(1e-14)).sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j].max_val(T::from_f64(1e-14));
            }
        }
    }
    l
}

/// Choi (2018) "Sum of All Black-Scholes-Merton Models" Householder-rotated factor quadrature
/// for multi-asset basket & spread options (`papers/37_Choi_2018_Sum_of_All_BSM_Models_Basket_Spread_Options.pdf`).
pub fn price_choi_sum_of_bsm_basket_option<T: Real>(
    spec: &ChoiSumOfBsmBasketSpec<T>,
) -> ChoiSumOfBsmValuation<T> {
    let n = spec
        .spots
        .len()
        .min(spec.weights.len())
        .min(spec.vols.len())
        .min(spec.div_yields.len())
        .min(spec.correlation_matrix.len());
    if n == 0 {
        return ChoiSumOfBsmValuation {
            price: T::zero(),
            raw_quadrature_price: T::zero(),
            control_variate_correction: T::zero(),
            deltas: Vec::new(),
            first_factor_loadings: Vec::new(),
        };
    }
    let t = spec.expiry.max_val(T::from_f64(1e-6));
    let df = (-spec.risk_free_rate * t).exp();
    let forwards: Vec<T> = (0..n)
        .map(|k| spec.spots[k] * ((spec.risk_free_rate - spec.div_yields[k]) * t).exp())
        .collect();
    let mut sigma_mat = vec![T::zero(); n * n];
    for i in 0..n {
        for j in 0..n {
            let corr_ij = spec.correlation_matrix[i]
                .get(j)
                .copied()
                .unwrap_or(if i == j { T::one() } else { T::zero() });
            sigma_mat[i * n + j] = corr_ij * spec.vols[i] * spec.vols[j] * t;
        }
    }
    let chol = cholesky_lower_generic(&sigma_mat, n);

    // Steepest-ascent direction g_tilde_k = w_k * F_k (Choi Eqs. 22-24)
    let g_tilde: Vec<T> = (0..n).map(|k| spec.weights[k] * forwards[k]).collect();
    let g_norm = g_tilde
        .iter()
        .fold(T::zero(), |acc, &x| acc + x * x)
        .max_val(T::from_f64(1e-24))
        .sqrt();
    let g: Vec<T> = g_tilde.into_iter().map(|x| x / g_norm).collect();

    let mut sig_g = vec![T::zero(); n];
    let mut g_sig_g = T::zero();
    for i in 0..n {
        let mut s = T::zero();
        for j in 0..n {
            s += sigma_mat[i * n + j] * g[j];
        }
        sig_g[i] = s;
        g_sig_g += g[i] * s;
    }
    let denom_v1 = g_sig_g.max_val(T::from_f64(1e-20)).sqrt();
    let mut v_star1: Vec<T> = sig_g.into_iter().map(|s| s / denom_v1).collect();
    for k in 0..n {
        if (spec.weights[k] * v_star1[k]).val() <= 0.0 {
            let sign_w = if spec.weights[k].val() >= 0.0 {
                1.0
            } else {
                -1.0
            };
            v_star1[k] = sigma_mat[k * n + k].max_val(T::from_f64(1e-14)).sqrt() * (0.01 * sign_w);
        }
    }

    // Solve C * q_tilde = v_star1 by forward substitution
    let mut q_tilde = vec![T::zero(); n];
    for i in 0..n {
        let mut s = v_star1[i];
        for j in 0..i {
            s -= chol[i * n + j] * q_tilde[j];
        }
        q_tilde[i] = s / chol[i * n + i].max_val(T::from_f64(1e-14));
    }
    let q_norm = q_tilde
        .iter()
        .fold(T::zero(), |acc, &x| acc + x * x)
        .max_val(T::from_f64(1e-24))
        .sqrt();
    let q1: Vec<T> = q_tilde.into_iter().map(|x| x / q_norm).collect();

    // Householder reflection R = I - 2 u u^T mapping e_1 to q1 (or -e_1 if q1[0] > 0)
    let mut u_vec = q1.clone();
    u_vec[0] -= T::one();
    let u_norm2 = u_vec.iter().fold(T::zero(), |acc, &x| acc + x * x);
    let mut r_house = vec![T::zero(); n * n];
    if u_norm2.val() < 1e-20 {
        for i in 0..n {
            r_house[i * n + i] = T::one();
        }
    } else {
        for i in 0..n {
            for j in 0..n {
                let diag = if i == j { T::one() } else { T::zero() };
                r_house[i * n + j] = diag - (u_vec[i] * u_vec[j] * 2.0) / u_norm2;
            }
        }
    }
    let mut v_mat = vec![T::zero(); n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = T::zero();
            for k in 0..n {
                s += chol[i * n + k] * r_house[k * n + j];
            }
            v_mat[i * n + j] = s;
        }
    }
    // Ensure w_0 * V_{0, 0} > 0
    if (spec.weights[0] * v_mat[0]).val() < 0.0 {
        for i in 0..n {
            v_mat[i * n] = -v_mat[i * n];
        }
    }

    // 5-point Gauss-Hermite nodes for remaining dimensions (or 3-point if n >= 4)
    const GH5_Z: [f64; 5] = [
        -2.856_970_013_872_805_6,
        -1.355_626_179_974_265_9,
        0.0,
        1.355_626_179_974_265_9,
        2.856_970_013_872_805_6,
    ];
    const GH5_H: [f64; 5] = [
        0.011_257_411_327_720_689,
        0.222_075_922_005_612_64,
        0.533_333_333_333_333_3,
        0.222_075_922_005_612_64,
        0.011_257_411_327_720_689,
    ];
    const GH3_Z: [f64; 3] = [-1.732_050_807_568_877_2, 0.0, 1.732_050_807_568_877_2];
    const GH3_H: [f64; 3] = [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0];

    let rem_dims = n.saturating_sub(1);
    let (nodes, weights): (&[f64], &[f64]) = if rem_dims <= 2 {
        (&GH5_Z, &GH5_H)
    } else {
        (&GH3_Z, &GH3_H)
    };
    let m_pts = nodes.len();
    let total_nodes = m_pts.pow(rem_dims as u32);

    let mut c_raw = T::zero();
    let mut p_raw = T::zero();
    let mut d_vec = vec![T::zero(); n];
    let mut f_bar = vec![T::zero(); n];
    let mut half_v2 = vec![T::zero(); n];
    let w_fwd: Vec<T> = (0..n).map(|k| spec.weights[k] * forwards[k]).collect();
    let vk0_f64: Vec<f64> = (0..n).map(|k| v_mat[k * n].val()).collect();
    let half_vk0_sq_f64: Vec<f64> = vk0_f64.iter().map(|&vk0| 0.5 * vk0 * vk0).collect();
    for k in 0..n {
        let mut h = T::zero();
        for j in 1..n {
            h += v_mat[k * n + j] * v_mat[k * n + j] * 0.5;
        }
        half_v2[k] = h;
    }
    let mut z_rem = vec![0.0_f64; n];
    let mut fk = vec![T::zero(); n];
    let mut w_fwd_fk_f64 = vec![0.0_f64; n];

    for idx in 0..total_nodes {
        let mut rem = idx;
        let mut h_weight = 1.0_f64;
        z_rem.fill(0.0);
        for value in z_rem.iter_mut().take(n).skip(1) {
            let coord = rem % m_pts;
            rem /= m_pts;
            *value = nodes[coord];
            h_weight *= weights[coord];
        }
        for k in 0..n {
            let mut vz = T::zero();
            for j in 1..n {
                vz += v_mat[k * n + j] * z_rem[j];
            }
            fk[k] = (-half_v2[k] + vz).exp();
            f_bar[k] += fk[k] * h_weight;
        }
        for k in 0..n {
            w_fwd_fk_f64[k] = w_fwd[k].val() * fk[k].val();
        }

        // Solve 1D monotonic root sum_k w_k F_k f_k exp(-0.5 V_{k0}^2 + V_{k0} z_1) = K
        let eval_g_f64 = |z1: f64| -> f64 {
            let mut s = -spec.strike.val();
            for k in 0..n {
                s += w_fwd_fk_f64[k] * (-half_vk0_sq_f64[k] + vk0_f64[k] * z1).exp();
            }
            s
        };
        let mut lo = -12.0_f64;
        let mut hi = 12.0_f64;
        for _ in 0..32 {
            let mid = 0.5 * (lo + hi);
            if eval_g_f64(mid) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let mut z1_star = 0.5 * (lo + hi);
        for _ in 0..5 {
            let mut g_val = -spec.strike.val();
            let mut dg_val = 0.0_f64;
            for k in 0..n {
                let term = w_fwd_fk_f64[k] * (-half_vk0_sq_f64[k] + vk0_f64[k] * z1_star).exp();
                g_val += term;
                dg_val += term * vk0_f64[k];
            }
            if dg_val.abs() > 1e-14 {
                z1_star = (z1_star - g_val / dg_val).clamp(-12.0, 12.0);
            }
        }
        // 1-step IFT lift to T: Real
        let z1_t0 = T::from_f64(z1_star);
        let mut g_t = -spec.strike;
        let mut dg_t = T::zero();
        for k in 0..n {
            let vk0 = v_mat[k * n];
            let w_fwd_fk = w_fwd[k] * fk[k];
            let term = w_fwd_fk * (-vk0 * vk0 * 0.5 + vk0 * z1_t0).exp();
            g_t += term;
            dg_t += term * vk0;
        }
        let z1_ad = z1_t0 - g_t / dg_t.max_val(T::from_f64(1e-12));
        let dm = -z1_ad;

        let mut c_node = -spec.strike * dm.norm_cdf();
        let mut p_node = spec.strike * (-dm).norm_cdf();
        for k in 0..n {
            let vk0 = v_mat[k * n];
            let nd_pos = (dm + vk0).norm_cdf();
            let nd_neg = (-dm - vk0).norm_cdf();
            let w_fwd_fk = w_fwd[k] * fk[k];
            c_node += w_fwd_fk * nd_pos;
            p_node -= w_fwd_fk * nd_neg;
            d_vec[k] += spec.weights[k] * fk[k] * nd_pos * h_weight;
        }
        c_raw += c_node * h_weight;
        p_raw += p_node * h_weight;
    }

    let mut cv_call = T::zero();
    let mut cv_put = T::zero();
    for k in 0..n {
        cv_call += d_vec[k] * forwards[k] * (f_bar[k] - T::one());
        cv_put += (d_vec[k] - spec.weights[k]) * forwards[k] * (f_bar[k] - T::one());
    }
    let call_price = df * (c_raw - cv_call);
    let put_price = df * (p_raw - cv_put);
    let (price, raw_quadrature_price, control_variate_correction) = if spec.is_call {
        (call_price, df * c_raw, -df * cv_call)
    } else {
        (put_price, df * p_raw, -df * cv_put)
    };
    let deltas: Vec<T> = (0..n)
        .map(|k| {
            let df_q = (-spec.div_yields[k] * t).exp();
            if spec.is_call {
                df_q * d_vec[k]
            } else {
                df_q * (d_vec[k] - spec.weights[k])
            }
        })
        .collect();
    let first_factor_loadings: Vec<T> = (0..n).map(|k| v_mat[k * n]).collect();

    ChoiSumOfBsmValuation {
        price,
        raw_quadrature_price,
        control_variate_correction,
        deltas,
        first_factor_loadings,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LiDengZhouMultiSpreadSpec<T: Real = f64> {
    pub long_spot: T,
    pub long_div_yield: T,
    pub long_vol: T,
    pub short_spots: Vec<T>,
    pub short_weights: Vec<T>,
    pub short_div_yields: Vec<T>,
    pub short_vols: Vec<T>,
    /// Full (N+1) x (N+1) correlation matrix where index 0 is the long asset and 1..=N are the short legs.
    pub correlation_matrix: Vec<Vec<T>>,
    pub strike: T,
    pub risk_free_rate: T,
    pub expiry: T,
    pub is_call: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LiDengZhouMultiSpreadValuation<T: Real = f64> {
    pub price: T,
    pub first_order_price: T,
    pub second_order_correction: T,
    pub long_delta: T,
    pub short_deltas: Vec<T>,
    pub boundary_intercept_c: T,
}

fn invert_spd_small<T: Real>(a: &[Vec<T>]) -> Vec<Vec<T>> {
    let n = a.len();
    let mut aug = vec![vec![T::zero(); 2 * n]; n];
    for i in 0..n {
        for j in 0..n {
            aug[i][j] = a[i][j];
        }
        aug[i][n + i] = T::one();
    }
    for col in 0..n {
        let mut piv = col;
        let mut max_v = aug[col][col].val().abs();
        for (r, row) in aug.iter().enumerate().take(n).skip(col + 1) {
            if row[col].val().abs() > max_v {
                max_v = row[col].val().abs();
                piv = r;
            }
        }
        if piv != col {
            aug.swap(piv, col);
        }
        let diag = aug[col][col];
        for value in aug[col].iter_mut().take(2 * n).skip(col) {
            *value /= diag;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = aug[r][col];
            for c in col..(2 * n) {
                let v = aug[col][c];
                aug[r][c] -= factor * v;
            }
        }
    }
    let mut inv = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in 0..n {
            inv[i][j] = aug[i][n + j];
        }
    }
    inv
}

fn mat_mul_small<T: Real>(a: &[Vec<T>], b: &[Vec<T>]) -> Vec<Vec<T>> {
    let n = a.len();
    let mut out = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for k in 0..n {
            let aik = a[i][k];
            for j in 0..n {
                out[i][j] += aik * b[k][j];
            }
        }
    }
    out
}

fn spd_sqrt_denman_beavers<T: Real>(a: &[Vec<T>]) -> Vec<Vec<T>> {
    let n = a.len();
    let mut y = a.to_vec();
    let mut z = vec![vec![T::zero(); n]; n];
    for (i, row) in z.iter_mut().enumerate().take(n) {
        row[i] = T::one();
    }
    for _ in 0..8 {
        let y_inv = invert_spd_small(&y);
        let z_inv = invert_spd_small(&z);
        for i in 0..n {
            for j in 0..n {
                y[i][j] = (y[i][j] + z_inv[i][j]) * 0.5;
                z[i][j] = (z[i][j] + y_inv[i][j]) * 0.5;
            }
        }
    }
    y
}

/// Li, Deng & Zhou (2008) Multi-Asset Spread Option ($N \ge 2$ short legs) Second-Order
/// Exercise Boundary Approximation (`papers/36_Li_Deng_Zhou_2008_Multi_Asset_Spread_Option_Pricing.pdf`, Props. 3-6).
pub fn price_li_deng_zhou_multi_spread_option<T: Real>(
    spec: &LiDengZhouMultiSpreadSpec<T>,
) -> LiDengZhouMultiSpreadValuation<T> {
    let n = spec
        .short_spots
        .len()
        .min(spec.short_weights.len())
        .min(spec.short_div_yields.len())
        .min(spec.short_vols.len())
        .min(spec.correlation_matrix.len().saturating_sub(1));
    if n == 0 {
        return LiDengZhouMultiSpreadValuation {
            price: T::zero(),
            first_order_price: T::zero(),
            second_order_correction: T::zero(),
            long_delta: T::zero(),
            short_deltas: Vec::new(),
            boundary_intercept_c: T::zero(),
        };
    }
    let t = spec.expiry.max_val(T::from_f64(1e-6));
    let st = t.sqrt();
    let r = spec.risk_free_rate;

    let s0 = spec.long_spot;
    let q0 = spec.long_div_yield;
    let nu0 = (spec.long_vol * st).max_val(T::from_f64(1e-8));
    let mu0 = s0.ln() + (r - q0 - spec.long_vol * spec.long_vol * 0.5) * t;

    let s_short: Vec<T> = (0..n)
        .map(|k| spec.short_weights[k] * spec.short_spots[k])
        .collect();
    let nu_short: Vec<T> = (0..n)
        .map(|k| (spec.short_vols[k] * st).max_val(T::from_f64(1e-8)))
        .collect();
    let mu_short: Vec<T> = (0..n)
        .map(|k| {
            s_short[k].ln()
                + (r - spec.short_div_yields[k] - spec.short_vols[k] * spec.short_vols[k] * 0.5) * t
        })
        .collect();
    let exp_mu: Vec<T> = mu_short.iter().map(|&m| m.exp()).collect();
    let r_sum = exp_mu.iter().fold(T::zero(), |acc, &x| acc + x);
    let r_plus_k = (r_sum + spec.strike).max_val(T::from_f64(1e-12));

    let mut sig10 = vec![T::zero(); n];
    let mut sig11 = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        sig10[i] = spec.correlation_matrix[i + 1]
            .first()
            .copied()
            .unwrap_or(T::zero());
        for (j, value) in sig11[i].iter_mut().enumerate() {
            *value = spec.correlation_matrix[i + 1]
                .get(j + 1)
                .copied()
                .unwrap_or(if i == j { T::one() } else { T::zero() });
        }
    }
    let sig11_inv = invert_spd_small(&sig11);
    let sig11_sqrt = spd_sqrt_denman_beavers(&sig11);

    let mut z_vec = vec![T::zero(); n];
    let mut quad_corr = T::zero();
    for i in 0..n {
        let mut s = T::zero();
        for j in 0..n {
            s += sig11_inv[i][j] * sig10[j];
        }
        z_vec[i] = s;
        quad_corr += sig10[i] * s;
    }
    let sig_xy = (T::one() - quad_corr).max_val(T::from_f64(1e-8));
    let sqrt_sig_xy = sig_xy.sqrt();

    // Gradient & Hessian of the critical boundary at 0 (Eqs. 14-15 & 29)
    let grad_x: Vec<T> = (0..n)
        .map(|k| exp_mu[k] * nu_short[k] / (nu0 * r_plus_k))
        .collect();
    let mut hess_x = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut h_ij =
                -nu_short[i] * nu_short[j] * exp_mu[i] * exp_mu[j] / (nu0 * r_plus_k * r_plus_k);
            if i == j {
                h_ij += nu_short[j] * nu_short[j] * exp_mu[j] / (nu0 * r_plus_k);
            }
            hess_x[i][j] = h_ij;
        }
    }

    let c_base = -(r_plus_k.ln() - mu0) / (nu0 * sqrt_sig_xy);
    let d_vec: Vec<T> = (0..n)
        .map(|i| (z_vec[i] - grad_x[i]) / sqrt_sig_xy)
        .collect();
    let mut e_mat = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for j in 0..n {
            e_mat[i][j] = -hess_x[i][j] / (sqrt_sig_xy * 2.0);
        }
    }
    let f_mat = mat_mul_small(&mat_mul_small(&sig11_sqrt, &e_mat), &sig11_sqrt);
    let mut tr_f = T::zero();
    let mut tr_f2 = T::zero();
    for (i, row) in f_mat.iter().enumerate().take(n) {
        tr_f += row[i];
        for value in row.iter().take(n) {
            tr_f2 += *value * *value;
        }
    }

    let mut eval_fv = vec![T::zero(); n];
    let mut eval_j012 = |u: T, v: &[T]| -> (T, T) {
        let mut v_norm2 = T::zero();
        for i in 0..n {
            v_norm2 += v[i] * v[i];
            let mut s = T::zero();
            for j in 0..n {
                s += f_mat[i][j] * v[j];
            }
            eval_fv[i] = s;
        }
        let mut q1 = T::zero();
        let mut q2 = T::zero();
        for i in 0..n {
            q1 += v[i] * eval_fv[i];
            q2 += eval_fv[i] * eval_fv[i];
        }
        let psi = T::one() / (T::one() + v_norm2);
        let sqrt_psi = psi.sqrt();
        let psi_32 = psi * sqrt_psi;
        let arg = u * sqrt_psi;
        let phi_arg = arg.norm_pdf();
        let j0 = arg.norm_cdf();
        let u2 = u * u;
        let j1 = psi_32 * (psi * u2 - T::one()) * q1 * phi_arg;
        let j2 = u
            * psi_32
            * phi_arg
            * (tr_f2 * 2.0 - (T::one() - tr_f) * (psi - psi * psi) * q1 * 4.0
                + psi
                    * psi
                    * (T::from_f64(9.0) + (T::from_f64(2.0) - u2 * 3.0) * psi
                        - u2 * (T::from_f64(4.0) - u2) * psi * psi)
                    * q1
                    * q1
                - psi * (T::from_f64(5.0) + (T::one() - u2 * 2.0) * psi) * q2 * 2.0);
        (j0, j0 + j1 - j2 * 0.5)
    };

    // Shifted arguments (c_0, d_0), (c_k, d_k), and (c_{N+1}, d_{N+1}) (Eqs. 23-28)
    let mut sig10_d = T::zero();
    let mut e_sig10 = vec![T::zero(); n];
    for i in 0..n {
        sig10_d += sig10[i] * d_vec[i];
        let mut s = T::zero();
        for j in 0..n {
            s += e_mat[i][j] * sig10[j];
        }
        e_sig10[i] = s;
    }
    let mut sig10_e_sig10 = T::zero();
    for i in 0..n {
        sig10_e_sig10 += sig10[i] * e_sig10[i];
    }
    let c0 = c_base + tr_f + nu0 * sqrt_sig_xy + nu0 * sig10_d + nu0 * nu0 * sig10_e_sig10;
    let sig11_e_sig11 = mat_mul_small(&mat_mul_small(&sig11, &e_mat), &sig11);
    let e_sig11 = mat_mul_small(&e_mat, &sig11);
    let mut ik_first = Vec::with_capacity(n);
    let mut ik_sec = Vec::with_capacity(n);
    let mut dk_in = vec![T::zero(); n];
    let mut dk = vec![T::zero(); n];

    // Reuse the per-k scratch vectors for the c_0 and c_{N+1} transforms as
    // well, avoiding three additional heap-allocated buffers.
    for i in 0..n {
        dk_in[i] = d_vec[i] + e_sig10[i] * (nu0 * 2.0);
    }
    for i in 0..n {
        dk[i] = (0..n).fold(T::zero(), |acc, j| acc + sig11_sqrt[i][j] * dk_in[j]);
    }
    let (i0_first, i0_sec) = eval_j012(c0, &dk);

    for k in 0..n {
        let mut sig11_d_k = T::zero();
        for j in 0..n {
            sig11_d_k += sig11[k][j] * d_vec[j];
        }
        let ck = c_base
            + tr_f
            + nu_short[k] * sig11_d_k
            + nu_short[k] * nu_short[k] * sig11_e_sig11[k][k];
        for i in 0..n {
            dk_in[i] = d_vec[i] + e_sig11[i][k] * (nu_short[k] * 2.0);
        }
        for i in 0..n {
            dk[i] = (0..n).fold(T::zero(), |acc, j| acc + sig11_sqrt[i][j] * dk_in[j]);
        }
        let (f_k, s_k) = eval_j012(ck, &dk);
        ik_first.push(f_k);
        ik_sec.push(s_k);
    }

    let c_last = c_base + tr_f;
    for i in 0..n {
        dk[i] = (0..n).fold(T::zero(), |acc, j| acc + sig11_sqrt[i][j] * d_vec[j]);
    }
    let (il_first, il_sec) = eval_j012(c_last, &dk);

    let df_r = (-r * t).exp();
    let df_q0 = (-q0 * t).exp();
    let mut call_first = s0 * df_q0 * i0_first - spec.strike * df_r * il_first;
    let mut call_sec = s0 * df_q0 * i0_sec - spec.strike * df_r * il_sec;
    let mut short_deltas = Vec::with_capacity(n);
    let mut discounted_short_sum = T::zero();
    for k in 0..n {
        let df_qk = (-spec.short_div_yields[k] * t).exp();
        discounted_short_sum += s_short[k] * df_qk;
        call_first -= s_short[k] * df_qk * ik_first[k];
        call_sec -= s_short[k] * df_qk * ik_sec[k];
        short_deltas.push(if spec.is_call {
            -spec.short_weights[k] * df_qk * ik_sec[k]
        } else {
            spec.short_weights[k] * df_qk * (T::one() - ik_sec[k])
        });
    }
    let long_delta = if spec.is_call {
        df_q0 * i0_sec
    } else {
        df_q0 * (i0_sec - T::one())
    };
    let fwd_spread_pv = s0 * df_q0 - discounted_short_sum - spec.strike * df_r;
    let price = if spec.is_call {
        call_sec.max_val(T::zero())
    } else {
        (call_sec - fwd_spread_pv).max_val(T::zero())
    };
    let first_order_price = if spec.is_call {
        call_first.max_val(T::zero())
    } else {
        (call_first - fwd_spread_pv).max_val(T::zero())
    };

    LiDengZhouMultiSpreadValuation {
        price,
        first_order_price,
        second_order_correction: price - first_order_price,
        long_delta,
        short_deltas,
        boundary_intercept_c: c_base,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChoiLiDengMultiAssetSpreadBasketSpec<T: Real = f64> {
    pub long_leg_forward: T,
    pub long_leg_weight: T,
    pub long_leg_vol: T,
    pub short_leg_forwards: Vec<T>,
    pub short_leg_weights: Vec<T>,
    pub short_leg_vols: Vec<T>,
    pub corr_long_short: Vec<T>,
    pub corr_short_short_equicorr: T,
    pub strike: T,
    pub maturity: T,
    pub risk_free_rate: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChoiLiDengMultiAssetSpreadBasketReport<T: Real = f64> {
    pub choi_gauss_hermite_price: T,
    pub li_deng_zhou_second_order_price: T,
    pub kirk_moment_matching_price: T,
    pub choi_vs_kirk_basis_bps: T,
    pub li_deng_hessian_trace_correction: T,
    pub effective_composite_short_vol: T,
    pub long_leg_delta: T,
    pub composite_short_leg_delta: T,
}

pub fn evaluate_choi_li_deng_multi_asset_spread_basket<T: Real>(
    s: &ChoiLiDengMultiAssetSpreadBasketSpec<T>,
) -> ChoiLiDengMultiAssetSpreadBasketReport<T> {
    let n = s
        .short_leg_forwards
        .len()
        .min(s.short_leg_weights.len())
        .min(s.short_leg_vols.len());
    if n == 0 {
        return ChoiLiDengMultiAssetSpreadBasketReport {
            choi_gauss_hermite_price: T::zero(),
            li_deng_zhou_second_order_price: T::zero(),
            kirk_moment_matching_price: T::zero(),
            choi_vs_kirk_basis_bps: T::zero(),
            li_deng_hessian_trace_correction: T::zero(),
            effective_composite_short_vol: T::zero(),
            long_leg_delta: T::zero(),
            composite_short_leg_delta: T::zero(),
        };
    }
    let wf: Vec<T> = (0..n)
        .map(|i| s.short_leg_weights[i] * s.short_leg_forwards[i])
        .collect();
    let mut short = T::zero();
    let mut var_s = T::zero();
    for &wf_i in &wf {
        short += wf_i;
    }
    for i in 0..n {
        var_s += wf[i] * wf[i] * s.short_leg_vols[i] * s.short_leg_vols[i];
        for j in 0..i {
            var_s += T::from_f64(2.0)
                * wf[i]
                * wf[j]
                * s.corr_short_short_equicorr
                * s.short_leg_vols[i]
                * s.short_leg_vols[j];
        }
    }
    let eff_short_vol =
        var_s.max_val(T::from_f64(1e-12)).sqrt() / short.abs().max_val(T::from_f64(1e-8));
    let cross = (0..n)
        .map(|i| {
            wf[i] * s.corr_long_short.get(i).copied().unwrap_or(T::zero()) * s.short_leg_vols[i]
        })
        .fold(T::zero(), |a, x| a + x);
    let rho_ls =
        cross / (short.abs().max_val(T::from_f64(1e-8)) * eff_short_vol.max_val(T::from_f64(1e-8)));
    let f_long = s.long_leg_weight * s.long_leg_forward;
    let f_short = short;
    let k = s.strike;
    let t = s.maturity.max_val(T::from_f64(1e-8));
    let k_eff = f_short + k;
    let sigma_hat = eff_short_vol * f_short / k_eff.max_val(T::from_f64(1e-8));
    let kirk_vol = (s.long_leg_vol * s.long_leg_vol
        - T::from_f64(2.0) * rho_ls * s.long_leg_vol * sigma_hat
        + sigma_hat * sigma_hat)
        .max_val(T::from_f64(1e-12))
        .sqrt();
    let vsqrt = kirk_vol * t.sqrt();
    let d1 = ((f_long / k_eff.max_val(T::from_f64(1e-8))).ln()
        + T::from_f64(0.5) * kirk_vol * kirk_vol * t)
        / vsqrt.max_val(T::from_f64(1e-8));
    let d2 = d1 - vsqrt;
    let df = (-s.risk_free_rate * t).exp();
    let kirk = df * (f_long * d1.norm_cdf() - k_eff * d2.norm_cdf());
    let mut jyy = f_short * k / (k_eff * k_eff).max_val(T::from_f64(1e-12))
        * eff_short_vol
        * eff_short_vol
        * (T::one() - rho_ls * rho_ls)
        * t;
    for i in 0..n {
        let rho_i = s.corr_long_short.get(i).copied().unwrap_or(T::zero());
        jyy += wf[i]
            * (s.short_leg_vols[i] * s.short_leg_vols[i] - eff_short_vol * eff_short_vol)
            * (T::one() - rho_i * rho_i)
            * t
            / (f_short * f_short).max_val(T::from_f64(1e-12));
    }
    let correction = T::from_f64(0.5) * df * k_eff * d2.norm_pdf() * jyy;
    let ldz = kirk + correction;
    let gh_x = [
        -3.190993201781528,
        -2.266580584531843,
        -1.468553289216668,
        -0.723551018752838,
        0.0,
        0.723551018752838,
        1.468553289216668,
        2.266580584531843,
        3.190993201781528,
    ];
    let gh_w = [
        2.234589323288241e-5,
        2.789141321192726e-3,
        4.991640676224739e-2,
        2.440974511819318e-1,
        4.063492063492064e-1,
        2.440974511819318e-1,
        4.991640676224739e-2,
        2.789141321192726e-3,
        2.234589323288241e-5,
    ];
    let sqrt_t = t.sqrt();
    let short_drift: Vec<T> = (0..n)
        .map(|i| -T::from_f64(0.5) * s.short_leg_vols[i] * s.short_leg_vols[i] * t)
        .collect();
    let short_vol_sqrt_t: Vec<T> = (0..n).map(|i| s.short_leg_vols[i] * sqrt_t).collect();
    let rho_clamped = rho_ls
        .max_val(T::from_f64(-0.999))
        .min_val(T::from_f64(0.999));
    let cond_vol_sqrt_t = (s.long_leg_vol * (T::one() - rho_clamped * rho_clamped).sqrt() * sqrt_t)
        .max_val(T::from_f64(1e-8));
    let long_drift =
        -T::from_f64(0.5) * rho_clamped * rho_clamped * s.long_leg_vol * s.long_leg_vol * t;
    let long_vol_sqrt_t = rho_clamped * s.long_leg_vol * sqrt_t;
    let half_cond_var = T::from_f64(0.5) * cond_vol_sqrt_t * cond_vol_sqrt_t;
    let mut choi = T::zero();
    for q in 0..9 {
        let z = T::from_f64(std::f64::consts::SQRT_2 * gh_x[q]);
        let mut s_short_q = k;
        for i in 0..n {
            s_short_q += wf[i] * (short_drift[i] + short_vol_sqrt_t[i] * z).exp();
        }
        let f_long_q = f_long * (long_drift + long_vol_sqrt_t * z).exp();
        let k_q = s_short_q.max_val(T::from_f64(1e-8));
        let d1_q = ((f_long_q / k_q).ln() + half_cond_var) / cond_vol_sqrt_t;
        let d2_q = d1_q - cond_vol_sqrt_t;
        let bs_q = f_long_q * d1_q.norm_cdf() - k_q * d2_q.norm_cdf();
        choi += T::from_f64(gh_w[q]) * df * bs_q;
    }
    ChoiLiDengMultiAssetSpreadBasketReport {
        choi_gauss_hermite_price: choi,
        li_deng_zhou_second_order_price: ldz,
        kirk_moment_matching_price: kirk,
        choi_vs_kirk_basis_bps: (choi - kirk) / kirk.abs().max_val(T::from_f64(1e-8))
            * T::from_f64(1e4),
        li_deng_hessian_trace_correction: correction,
        effective_composite_short_vol: eff_short_vol,
        long_leg_delta: df * s.long_leg_weight * d1.norm_cdf(),
        composite_short_leg_delta: -df
            * (f_short / k_eff.max_val(T::from_f64(1e-8)))
            * d2.norm_cdf(),
    }
}
// Haug (2007, Ch. 5.1) & Stulz (1982) Two-Asset Minimum & Maximum Rainbow Option
// (`Call-on-Min`, `Call-on-Max`, `Put-on-Min`, `Put-on-Max`) & Margrabe Exchange Parity Engine.

use ql_math::norm_cdf;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StulzTwoAssetRainbowOptionSpec<T: Real = f64> {
    pub spot_asset_1_s1: T,
    pub spot_asset_2_s2: T,
    pub strike_price_k: T,
    pub vol_asset_1_sigma1: T,
    pub vol_asset_2_sigma2: T,
    pub correlation_rho: T,
    pub dividend_yield_1_q1: T,
    pub dividend_yield_2_q2: T,
    pub risk_free_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StulzTwoAssetRainbowOptionReport<T: Real = f64> {
    pub call_on_min_value: T,
    pub call_on_max_value: T,
    pub put_on_min_value: T,
    pub put_on_max_value: T,
    pub margrabe_exchange_option_value: T,
    pub vanilla_call_sum_benchmark: T,
    pub stulz_sum_parity_residual: T,
}

fn evaluate_stulz_two_asset_rainbow_option_bvn_cdf_gl10<T: Real>(a: T, b: T, rho: T) -> T {
    let nodes = [
        -0.973_906_528_517_171_7,
        -0.865_063_366_688_984_5,
        -0.679_409_568_299_024_4,
        -0.433_395_394_129_247_2,
        -0.148_874_338_981_631_2,
        0.148_874_338_981_631_2,
        0.433_395_394_129_247_2,
        0.679_409_568_299_024_4,
        0.865_063_366_688_984_5,
        0.973_906_528_517_171_7,
    ];
    let weights = [
        0.066_671_344_308_688_1,
        0.149_451_349_150_580_6,
        0.219_086_362_515_982,
        0.269_266_719_309_996_3,
        0.295_524_224_714_752_9,
        0.295_524_224_714_752_9,
        0.269_266_719_309_996_3,
        0.219_086_362_515_982,
        0.149_451_349_150_580_6,
        0.066_671_344_308_688_1,
    ];
    let r = rho.max_val(T::from_f64(-0.995)).min_val(T::from_f64(0.995));
    let half_r = T::from_f64(0.5) * r;
    let inv_two_pi = T::from_f64(0.159_154_943_091_895_35);
    let a2_plus_b2 = a * a + b * b;
    let two_ab = T::from_f64(2.0) * a * b;
    let mut integral = T::zero();
    for (&node, &weight) in nodes.iter().zip(weights.iter()) {
        let xi = half_r * (T::from_f64(node) + T::one());
        let omx2 = (T::one() - xi * xi).max_val(T::from_f64(1e-8));
        let num = -(a2_plus_b2 - xi * two_ab) / (T::from_f64(2.0) * omx2);
        integral += T::from_f64(weight) * num.exp() / omx2.sqrt();
    }
    norm_cdf(a) * norm_cdf(b) + half_r * inv_two_pi * integral
}

pub fn evaluate_stulz_two_asset_rainbow_option<T: Real>(
    spec: &StulzTwoAssetRainbowOptionSpec<T>,
) -> StulzTwoAssetRainbowOptionReport<T> {
    let s1 = spec.spot_asset_1_s1.max_val(T::from_f64(1e-4));
    let s2 = spec.spot_asset_2_s2.max_val(T::from_f64(1e-4));
    let k = spec.strike_price_k.max_val(T::from_f64(1e-4));
    let sig1 = spec.vol_asset_1_sigma1.max_val(T::from_f64(1e-4));
    let sig2 = spec.vol_asset_2_sigma2.max_val(T::from_f64(1e-4));
    let rho = spec
        .correlation_rho
        .max_val(T::from_f64(-0.98))
        .min_val(T::from_f64(0.98));
    let q1 = spec.dividend_yield_1_q1;
    let q2 = spec.dividend_yield_2_q2;
    let r = spec.risk_free_rate_r;
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));
    let sqrt_t = t.sqrt();

    let sig_v = (sig1 * sig1 + sig2 * sig2 - T::from_f64(2.0) * rho * sig1 * sig2)
        .max_val(T::from_f64(1e-6))
        .sqrt();
    let y1 = ((s1 / k).ln() + (r - q1 + T::from_f64(0.5) * sig1 * sig1) * t) / (sig1 * sqrt_t);
    let y2 = ((s2 / k).ln() + (r - q2 + T::from_f64(0.5) * sig2 * sig2) * t) / (sig2 * sqrt_t);
    let rho1 = (sig1 - rho * sig2) / sig_v;
    let rho2 = (sig2 - rho * sig1) / sig_v;
    let d = ((s1 / s2).ln() + (q2 - q1 + T::from_f64(0.5) * sig_v * sig_v) * t) / (sig_v * sqrt_t);

    let pv_s1 = s1 * (-q1 * t).exp();
    let pv_s2 = s2 * (-q2 * t).exp();
    let pv_k = k * (-r * t).exp();

    // Stulz (1982, Eq. 12) Call on Minimum:
    let c_min = pv_s1 * evaluate_stulz_two_asset_rainbow_option_bvn_cdf_gl10(y1, -d, -rho1)
        + pv_s2
            * evaluate_stulz_two_asset_rainbow_option_bvn_cdf_gl10(y2, d - sig_v * sqrt_t, -rho2)
        - pv_k
            * evaluate_stulz_two_asset_rainbow_option_bvn_cdf_gl10(
                y1 - sig1 * sqrt_t,
                y2 - sig2 * sqrt_t,
                rho,
            );

    // Stulz (1982, Eq. 14) Call on Maximum (independent bivariate normal evaluation):
    let c_max = pv_s1 * evaluate_stulz_two_asset_rainbow_option_bvn_cdf_gl10(y1, d, rho1)
        + pv_s2
            * evaluate_stulz_two_asset_rainbow_option_bvn_cdf_gl10(y2, -d + sig_v * sqrt_t, rho2)
        - pv_k
            * (T::one()
                - evaluate_stulz_two_asset_rainbow_option_bvn_cdf_gl10(
                    -y1 + sig1 * sqrt_t,
                    -y2 + sig2 * sqrt_t,
                    rho,
                ));

    // Vanilla calls C(S1, K) + C(S2, K):
    let c1 = pv_s1 * norm_cdf(y1) - pv_k * norm_cdf(y1 - sig1 * sqrt_t);
    let c2 = pv_s2 * norm_cdf(y2) - pv_k * norm_cdf(y2 - sig2 * sqrt_t);
    let vanilla_sum = c1 + c2;
    let parity_res = (c_min + c_max) - vanilla_sum;

    // Margrabe (1978) zero-strike exchange option max(S1 - S2, 0) & min/max puts via Stulz parity:
    let margrabe_exch = pv_s1 * norm_cdf(d) - pv_s2 * norm_cdf(d - sig_v * sqrt_t);
    let v_max_zero_k = pv_s2 + margrabe_exch;
    let v_min_zero_k = pv_s1 - margrabe_exch;
    let p_min = pv_k - v_min_zero_k + c_min;
    let p_max = pv_k - v_max_zero_k + c_max;

    StulzTwoAssetRainbowOptionReport {
        call_on_min_value: c_min,
        call_on_max_value: c_max,
        put_on_min_value: p_min,
        put_on_max_value: p_max,
        margrabe_exchange_option_value: margrabe_exch,
        vanilla_call_sum_benchmark: vanilla_sum,
        stulz_sum_parity_residual: parity_res,
    }
}
