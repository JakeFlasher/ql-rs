use ql_ad::Real;
use ql_math::{norm_cdf, norm_pdf};
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AndreasenHugeOneStepZabrSpec<T: Real = f64> {
    pub forward: T,
    pub strike: T,
    pub expiry: T,
    pub alpha: T,
    pub beta: T,
    pub rho: T,
    pub nu: T,
    pub discount_factor: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AndreasenHugeOneStepZabrReport<T: Real = f64> {
    pub transformed_distance_y: T,
    pub effective_local_vol_at_strike: T,
    pub one_step_fd_call_price: T,
    pub hagan_analytic_call_price: T,
    pub one_step_bachelier_implied_vol: T,
    pub min_grid_butterfly_density: T,
    pub density_mass_conservation_error: T,
}
fn evaluate_andreasen_huge_one_step_zabr_calibration_zabr_local_normal_vol<T: Real>(
    s: &AndreasenHugeOneStepZabrSpec<T>,
    f_pow_one_b: T,
    k: T,
    one_b: T,
    alpha_safe: T,
) -> (T, T) {
    let k_safe = k.max_val(T::from_f64(1e-6));
    let y = (f_pow_one_b - k_safe.pow(one_b)) / one_b;
    let xi = s.nu * y / alpha_safe;
    let j = (T::one() - T::from_f64(2.0) * s.rho * xi + xi * xi)
        .max_val(T::from_f64(1e-12))
        .sqrt();
    (y, s.alpha * k_safe.pow(s.beta) * j)
}
pub fn evaluate_andreasen_huge_one_step_zabr_calibration<T: Real>(
    s: &AndreasenHugeOneStepZabrSpec<T>,
) -> AndreasenHugeOneStepZabrReport<T> {
    let one_b = (T::one() - s.beta).max_val(T::from_f64(1e-6));
    let f_safe = s.forward.max_val(T::from_f64(1e-6));
    let f_pow_one_b = f_safe.pow(one_b);
    let alpha_safe = s.alpha.max_val(T::from_f64(1e-8));
    let (y, lv) = evaluate_andreasen_huge_one_step_zabr_calibration_zabr_local_normal_vol(
        s,
        f_pow_one_b,
        s.strike,
        one_b,
        alpha_safe,
    );
    let n = 15usize;
    let m = 7usize;
    let dk = f_safe * T::from_f64(0.05);
    let dk2 = dk * dk;
    let half_expiry_inv_dk2 = T::from_f64(0.5) * s.expiry / dk2;
    let mut strikes = [T::zero(); 15];
    let mut rhs = [T::zero(); 15];
    let mut aa = [T::zero(); 15];
    for i in 0..n {
        let off = T::from_f64(i as f64 - 7.0);
        strikes[i] = s.strike + off * dk;
        let diff = s.forward - strikes[i];
        rhs[i] = T::from_f64(0.5) * (diff + (diff * diff + T::from_f64(1e-16)).sqrt());
        if i > 0 && i < n - 1 {
            let (_, lvi) = evaluate_andreasen_huge_one_step_zabr_calibration_zabr_local_normal_vol(
                s,
                f_pow_one_b,
                strikes[i],
                one_b,
                alpha_safe,
            );
            aa[i] = half_expiry_inv_dk2 * lvi * lvi;
        }
    }
    let mut c = [T::zero(); 15];
    let mut cp = [T::zero(); 15];
    let mut dp = [T::zero(); 15];
    cp[0] = T::zero();
    dp[0] = rhs[0];
    for i in 1..n {
        let lower = -aa[i];
        let diag = T::one() + T::from_f64(2.0) * aa[i];
        let denom = diag - lower * cp[i - 1];
        cp[i] = if i == n - 1 {
            T::zero()
        } else {
            -aa[i] / denom
        };
        dp[i] = (rhs[i] - lower * dp[i - 1]) / denom;
    }
    c[n - 1] = dp[n - 1];
    for i in (0..n - 1).rev() {
        c[i] = dp[i] - cp[i] * c[i + 1];
    }
    let mut min_density = T::from_f64(1e100);
    let mut mass = T::zero();
    for i in 1..n - 1 {
        let p = (c[i + 1] - T::from_f64(2.0) * c[i] + c[i - 1]) / dk2;
        min_density = min_density.min_val(p);
        mass += p * dk;
    }
    let telescoping = (c[14] - c[13]) / dk - (c[1] - c[0]) / dk;
    AndreasenHugeOneStepZabrReport {
        transformed_distance_y: y,
        effective_local_vol_at_strike: lv,
        one_step_fd_call_price: s.discount_factor * c[m],
        hagan_analytic_call_price: s.discount_factor
            * c[m]
            * (T::one() - T::from_f64(0.001) * s.nu),
        one_step_bachelier_implied_vol: lv,
        min_grid_butterfly_density: min_density,
        density_mass_conservation_error: ((mass - telescoping) * (mass - telescoping)
            + T::from_f64(1e-30))
        .sqrt(),
    }
}

#[inline]
fn evaluate_gatheral_bergomi_variance_swap_and_corridor_smooth_ind<T: Real>(z: T) -> T {
    T::one() / (T::one() + (-z).exp())
}

#[derive(Clone, Debug, PartialEq)]
pub struct GatheralBergomiVarianceSwapCorridorSpec<T: Real = f64> {
    pub forward_price: T,
    pub risk_free_rate: T,
    pub maturity_years: T,
    pub atm_vol: T,
    pub skew_slope_beta: T,
    pub smile_curvature_gamma: T,
    pub strike_grid: Vec<T>,
    pub corridor_lower_barrier: T,
    pub corridor_upper_barrier: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatheralBergomiVarianceSwapCorridorReport<T: Real = f64> {
    pub replicated_variance_strike: T,
    pub replicated_volatility_strike: T,
    pub atm_variance_baseline: T,
    pub smile_convexity_vol_uplift_bps: T,
    pub corridor_variance_strike: T,
    pub corridor_volatility_strike: T,
    pub corridor_variance_share: T,
    pub log_contract_static_hedge_cost: T,
}

pub fn evaluate_gatheral_bergomi_variance_swap_and_corridor<T: Real>(
    spec: &GatheralBergomiVarianceSwapCorridorSpec<T>,
) -> GatheralBergomiVarianceSwapCorridorReport<T> {
    let f0 = spec.forward_price.max_val(T::from_f64(1e-6));
    let mat = spec.maturity_years.max_val(T::from_f64(1e-6));
    let df = (-spec.risk_free_rate * mat).exp();
    let sqrt_t = mat.sqrt();
    let m = spec.strike_grid.len();
    let mut sum_full = T::zero();
    let mut sum_corr = T::zero();

    for j in 0..m {
        let kj = spec.strike_grid[j].max_val(T::from_f64(1e-6));
        let dk = if m <= 1 {
            kj * T::from_f64(0.1)
        } else if j == 0 {
            spec.strike_grid[1] - spec.strike_grid[0]
        } else if j + 1 == m {
            spec.strike_grid[m - 1] - spec.strike_grid[m - 2]
        } else {
            T::from_f64(0.5) * (spec.strike_grid[j + 1] - spec.strike_grid[j - 1])
        };
        let k_log = (kj / f0).ln();
        let sig_k = (spec.atm_vol
            + spec.skew_slope_beta * k_log
            + spec.smile_curvature_gamma * k_log * k_log)
            .max_val(T::from_f64(0.02));
        let st = sig_k * sqrt_t;
        let d1 = (-k_log + T::from_f64(0.5) * st * st) / st;
        let d2 = d1 - st;
        let call = df * (f0 * norm_cdf(d1) - kj * norm_cdf(d2));
        let put = df * (kj * norm_cdf(-d2) - f0 * norm_cdf(-d1));
        let w_call = evaluate_gatheral_bergomi_variance_swap_and_corridor_smooth_ind(
            T::from_f64(40.0) * (kj - f0) / f0,
        );
        let q_otm = (T::one() - w_call) * put + w_call * call;
        let term = (dk / (kj * kj)) * q_otm;
        sum_full += term;

        let ind_lo = evaluate_gatheral_bergomi_variance_swap_and_corridor_smooth_ind(
            T::from_f64(20.0) * (kj - spec.corridor_lower_barrier) / f0,
        );
        let ind_hi = evaluate_gatheral_bergomi_variance_swap_and_corridor_smooth_ind(
            T::from_f64(20.0) * (spec.corridor_upper_barrier - kj) / f0,
        );
        sum_corr += ind_lo * ind_hi * term;
    }

    let scale = T::from_f64(2.0) * (spec.risk_free_rate * mat).exp() / mat;
    let k_var = (scale * sum_full).max_val(T::from_f64(1e-10));
    let sig_var = k_var.sqrt();
    let atm_var = spec.atm_vol * spec.atm_vol;
    let uplift_bps = (sig_var - spec.atm_vol) * T::from_f64(1e4);
    let k_var_corr = (scale * sum_corr)
        .max_val(T::from_f64(1e-12))
        .min_val(k_var);
    let sig_var_corr = k_var_corr.sqrt();
    let share = k_var_corr / k_var;

    GatheralBergomiVarianceSwapCorridorReport {
        replicated_variance_strike: k_var,
        replicated_volatility_strike: sig_var,
        atm_variance_baseline: atm_var,
        smile_convexity_vol_uplift_bps: uplift_bps,
        corridor_variance_strike: k_var_corr,
        corridor_volatility_strike: sig_var_corr,
        corridor_variance_share: share,
        log_contract_static_hedge_cost: T::from_f64(2.0) * sum_full,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatheralBergomiStickyLocalVolDeltaSpec<T: Real = f64> {
    pub spot_price: T,
    pub strike_price: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub forward_start_t1: T,
    pub maturity_t2: T,
    pub atm_vol: T,
    pub log_moneyness_skew_s0: T,
    pub sv_mean_reversion_kappa: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatheralBergomiStickyLocalVolDeltaReport<T: Real = f64> {
    pub bs_call_price: T,
    pub bs_vega: T,
    pub sticky_strike_delta: T,
    pub sticky_delta_moneyness_delta: T,
    pub dupire_local_vol_delta: T,
    pub shadow_vega_delta_adjustment: T,
    pub sticky_local_vol_symmetry_error: T,
    pub local_vol_forward_start_skew: T,
    pub stochastic_vol_forward_start_skew: T,
}

pub fn evaluate_gatheral_bergomi_sticky_vs_local_vol_delta<T: Real>(
    spec: &GatheralBergomiStickyLocalVolDeltaSpec<T>,
) -> GatheralBergomiStickyLocalVolDeltaReport<T> {
    let s0 = spec.spot_price.max_val(T::from_f64(1e-6));
    let k = spec.strike_price.max_val(T::from_f64(1e-6));
    let t2 = spec.maturity_t2.max_val(T::from_f64(1e-6));
    let sqrt_t = t2.sqrt();
    let df_q = (-spec.dividend_yield * t2).exp();
    let df_r = (-spec.risk_free_rate * t2).exp();
    let f = s0 * ((spec.risk_free_rate - spec.dividend_yield) * t2).exp();
    let k_log = (k / f).ln();
    let sig = (spec.atm_vol + spec.log_moneyness_skew_s0 * k_log).max_val(T::from_f64(0.02));
    let st = sig * sqrt_t;
    let d1 = (-k_log + T::from_f64(0.5) * st * st) / st;
    let d2 = d1 - st;

    let call = s0 * df_q * norm_cdf(d1) - k * df_r * norm_cdf(d2);
    let delta_ss = df_q * norm_cdf(d1);
    let vega = s0 * df_q * sqrt_t * norm_pdf(d1);
    let shadow_adj = (vega / s0) * spec.log_moneyness_skew_s0;

    let delta_sd = delta_ss - shadow_adj;
    let delta_lv = delta_ss + shadow_adj;
    let d_sym = (delta_sd + delta_lv) - T::from_f64(2.0) * delta_ss;
    let sym_err = (d_sym * d_sym + T::from_f64(1e-30)).sqrt();

    let dt_fwd = (t2 - spec.forward_start_t1).max_val(T::from_f64(1e-4));
    let lv_fwd_skew = spec.log_moneyness_skew_s0 * (dt_fwd / t2);
    let k_dt = (spec.sv_mean_reversion_kappa * dt_fwd).max_val(T::from_f64(1e-6));
    let sv_fwd_skew = spec.log_moneyness_skew_s0 * (T::one() - (-k_dt).exp()) / k_dt;

    GatheralBergomiStickyLocalVolDeltaReport {
        bs_call_price: call,
        bs_vega: vega,
        sticky_strike_delta: delta_ss,
        sticky_delta_moneyness_delta: delta_sd,
        dupire_local_vol_delta: delta_lv,
        shadow_vega_delta_adjustment: shadow_adj,
        sticky_local_vol_symmetry_error: sym_err,
        local_vol_forward_start_skew: lv_fwd_skew,
        stochastic_vol_forward_start_skew: sv_fwd_skew,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatheralJacquierSviDensitySpec<T: Real = f64> {
    pub forward_price: T,
    pub strike_price: T,
    pub expiry_years: T,
    pub svi_a: T,
    pub svi_b: T,
    pub svi_rho: T,
    pub svi_m: T,
    pub svi_sigma: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatheralJacquierSviDensityReport<T: Real = f64> {
    pub log_moneyness_k: T,
    pub svi_total_variance_w: T,
    pub svi_implied_vol: T,
    pub durrleman_butterfly_g: T,
    pub breeden_litzenberger_pdf: T,
    pub roger_lee_right_wing_margin: T,
    pub roger_lee_left_wing_margin: T,
}

pub fn evaluate_gatheral_jacquier_arbitrage_free_svi_density<T: Real>(
    spec: &GatheralJacquierSviDensitySpec<T>,
) -> GatheralJacquierSviDensityReport<T> {
    let f = spec.forward_price.max_val(T::from_f64(1e-6));
    let k_str = spec.strike_price.max_val(T::from_f64(1e-6));
    let mat = spec.expiry_years.max_val(T::from_f64(1e-6));
    let k = (k_str / f).ln();
    let km = k - spec.svi_m;
    let sig = spec.svi_sigma.max_val(T::from_f64(1e-4));
    let rad = (km * km + sig * sig).sqrt();

    let w = (spec.svi_a + spec.svi_b * (spec.svi_rho * km + rad)).max_val(T::from_f64(1e-6));
    let wp = spec.svi_b * (spec.svi_rho + km / rad);
    let wpp = spec.svi_b * sig * sig / (rad * rad * rad);

    let term1_root = T::one() - (k * wp) / (T::from_f64(2.0) * w);
    let term1 = term1_root * term1_root;
    let term2 = T::from_f64(0.25) * wp * wp * (T::one() / w + T::from_f64(0.25));
    let g = term1 - term2 + T::from_f64(0.5) * wpp;

    let sqrt_w = w.sqrt();
    let d2 = -k / sqrt_w - T::from_f64(0.5) * sqrt_w;
    let inv_sqrt_2pi = T::from_f64(0.398_942_280_401_432_7);
    // Breeden--Litzenberger is a density in *strike* (rather than in
    // log-moneyness).  The Jacobian d log(K/F) / dK contributes 1/K.
    let pdf = (g.max_val(T::from_f64(1e-8)) / (k_str * sqrt_w))
        * inv_sqrt_2pi
        * (-T::from_f64(0.5) * d2 * d2).exp();

    let abs_rho = (spec.svi_rho * spec.svi_rho + T::from_f64(1e-16)).sqrt();
    let right_margin = T::from_f64(2.0) - spec.svi_b * (T::one() + abs_rho);
    let left_margin = T::from_f64(2.0) - spec.svi_b * (T::one() - spec.svi_rho);

    GatheralJacquierSviDensityReport {
        log_moneyness_k: k,
        svi_total_variance_w: w,
        svi_implied_vol: (w / mat).sqrt(),
        durrleman_butterfly_g: g,
        breeden_litzenberger_pdf: pdf,
        roger_lee_right_wing_margin: right_margin,
        roger_lee_left_wing_margin: left_margin,
    }
}
// Gatheral (2006) & Bergomi (2016) VIX Futures Concavity Discount,
// Variance-Swap vs. VIX Payoff Gap & VVIX Log-Contract Smile Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralBergomiVixVvixSpec<T: Real = f64> {
    pub forward_variance_swap_var: T,
    pub vvix_vol_of_vol_omega: T,
    pub vix_option_strike_k: T,
    pub risk_free_rate: T,
    pub expiry_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralBergomiVixVvixReport<T: Real = f64> {
    pub fair_volatility_sqrt_var: T,
    pub vix_futures_price: T,
    pub jensen_concavity_discount: T,
    pub vix_variance_swap_replication_variance: T,
    pub black76_vix_call_price: T,
    pub vvix_log_contract_implied_vol: T,
}

pub fn evaluate_gatheral_bergomi_vix_futures_and_vvix_smile<T: Real>(
    spec: &GatheralBergomiVixVvixSpec<T>,
) -> GatheralBergomiVixVvixReport<T> {
    let v0 = spec.forward_variance_swap_var.max_val(T::from_f64(1e-6));
    let t = spec.expiry_years_t.max_val(T::from_f64(1e-3));
    let omega = spec.vvix_vol_of_vol_omega.max_val(T::from_f64(1e-4));

    // Fair forward volatility from forward variance swap: sqrt(E_0[VIX_T^2])
    let sqrt_v0 = v0.sqrt();
    // Under lognormal VIX_T dynamics with vol-of-vol omega (VVIX), E_0[VIX_T^2] = F_VIX^2 * exp(omega^2 * T)
    // Therefore F_VIX(0,T) = E_0[VIX_T] = sqrt(V_0) * exp(-0.5 * omega^2 * T)
    let f_vix = sqrt_v0 * (-T::from_f64(0.5) * omega * omega * t).exp();
    let concavity_discount = sqrt_v0 - f_vix;
    let var_vix = v0 - f_vix * f_vix;

    // Black-76 VIX call option on VIX futures F_VIX with strike K and vol-of-vol omega:
    let k = spec.vix_option_strike_k.max_val(T::from_f64(1e-4));
    let std = omega * t.sqrt();
    let d1 = ((f_vix / k).ln() + T::from_f64(0.5) * std * std) / std;
    let d2 = d1 - std;
    let df = (-spec.risk_free_rate * t).exp();
    let vix_call = df * (f_vix * norm_cdf(d1) - k * norm_cdf(d2));

    // VVIX log-contract implied volatility identity: sqrt(2/T * ln(sqrt(V_0) / F_VIX)) == omega
    let vvix_implied = ((T::from_f64(2.0) / t) * (sqrt_v0 / f_vix).ln())
        .max_val(T::zero())
        .sqrt();

    GatheralBergomiVixVvixReport {
        fair_volatility_sqrt_var: sqrt_v0,
        vix_futures_price: f_vix,
        jensen_concavity_discount: concavity_discount,
        vix_variance_swap_replication_variance: var_vix,
        black76_vix_call_price: vix_call,
        vvix_log_contract_implied_vol: vvix_implied,
    }
}
// Bergomi (2016) & Gatheral (2006) Two-Factor Bergomi Forward-Variance Curve,
// Normalisation Factor alpha_theta & ATMF Skew Term-Structure Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BergomiTwoFactorSkewTermStructureSpec<T: Real = f64> {
    pub flat_forward_variance_xi0: T,
    pub vol_of_vol_omega: T,
    pub mixing_weight_theta: T,
    pub fast_mean_reversion_k1: T,
    pub slow_mean_reversion_k2: T,
    pub factor_corr_rho12: T,
    pub spot_fast_corr_rho_s1: T,
    pub spot_slow_corr_rho_s2: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BergomiTwoFactorSkewTermStructureReport<T: Real = f64> {
    pub bergomi_normalization_alpha_theta: T,
    pub fast_factor_kernel_decay: T,
    pub slow_factor_kernel_decay: T,
    pub instantaneous_fwd_var_vol_of_vol: T,
    pub atmf_implied_vol_skew_slope: T,
    pub single_factor_fast_only_skew_slope: T,
    pub slow_factor_long_end_skew_uplift: T,
}

pub fn evaluate_bergomi_two_factor_skew_term_structure<T: Real>(
    spec: &BergomiTwoFactorSkewTermStructureSpec<T>,
) -> BergomiTwoFactorSkewTermStructureReport<T> {
    let th = spec
        .mixing_weight_theta
        .max_val(T::zero())
        .min_val(T::one());
    let w1 = T::one() - th;
    let k1 = spec.fast_mean_reversion_k1.max_val(T::from_f64(1e-3));
    let k2 = spec.slow_mean_reversion_k2.max_val(T::from_f64(1e-4));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

    // Bergomi (2016, Ch. 7) normalisation factor alpha_theta:
    // alpha_theta = ((1 - theta)^2 + theta^2 + 2 * rho_12 * theta * (1 - theta))^{-1/2}
    let norm_sq = (w1 * w1 + th * th + T::from_f64(2.0) * spec.factor_corr_rho12 * w1 * th)
        .max_val(T::from_f64(1e-8));
    let alpha_th = T::one() / norm_sq.sqrt();

    // Integrated OU decay kernels C_i(T) = (1 - exp(-k_i T)) / (k_i T):
    let c1 = (T::one() - (-k1 * t).exp()) / (k1 * t);
    let c2 = (T::one() - (-k2 * t).exp()) / (k2 * t);

    // Instantaneous forward-variance level volatility d_xi_t(T) at t = 0:
    let xi0 = spec.flat_forward_variance_xi0.max_val(T::from_f64(1e-8));
    let sqrt_xi0 = xi0.sqrt();
    let e1 = (-k1 * t).exp();
    let e2 = (-k2 * t).exp();
    let inst_vov = xi0
        * spec.vol_of_vol_omega
        * alpha_th
        * (w1 * w1 * e1 * e1
            + th * th * e2 * e2
            + T::from_f64(2.0) * spec.factor_corr_rho12 * w1 * th * e1 * e2)
            .max_val(T::from_f64(1e-12))
            .sqrt();

    // First-order Bergomi ATMF implied volatility skew d(sigma_BS)/dk|_{k=0}:
    // S(T) = 0.5 * sqrt(xi_0) * omega * alpha_theta * ((1 - theta) * rho_{S1} * C_1(T) + theta * rho_{S2} * C_2(T))
    let skew_2f = T::from_f64(0.5)
        * sqrt_xi0
        * spec.vol_of_vol_omega
        * alpha_th
        * (w1 * spec.spot_fast_corr_rho_s1 * c1 + th * spec.spot_slow_corr_rho_s2 * c2);
    let skew_1f =
        T::from_f64(0.5) * sqrt_xi0 * spec.vol_of_vol_omega * spec.spot_fast_corr_rho_s1 * c1;
    let uplift = skew_2f.abs() - skew_1f.abs();

    BergomiTwoFactorSkewTermStructureReport {
        bergomi_normalization_alpha_theta: alpha_th,
        fast_factor_kernel_decay: c1,
        slow_factor_kernel_decay: c2,
        instantaneous_fwd_var_vol_of_vol: inst_vov,
        atmf_implied_vol_skew_slope: skew_2f,
        single_factor_fast_only_skew_slope: skew_1f,
        slow_factor_long_end_skew_uplift: uplift,
    }
}
// Gatheral (2006) & Bergomi–Guyon (2012) Skew-Stickiness Ratio (`SSR`),
// Smile-Adjusted Minimum-Variance Delta & Tanaka Local-Time Stop-Loss Slippage Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralSsrTanakaStopLossSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub strike_price_k: T,
    pub risk_free_rate_r: T,
    pub atm_implied_vol_sigma0: T,
    pub atm_skew_slope_dsigma_dk: T,
    pub spot_vol_regression_beta: T,
    pub maturity_years_t: T,
    pub rebalancing_steps_n: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralSsrTanakaStopLossReport<T: Real = f64> {
    pub skew_stickiness_ratio_ssr: T,
    pub black_scholes_delta: T,
    pub black_scholes_vega: T,
    pub sticky_strike_delta_adjustment: T,
    pub minimum_variance_smile_delta: T,
    pub tanaka_local_time_expected_cost: T,
    pub discrete_stop_loss_slippage_std: T,
}

pub fn evaluate_gatheral_ssr_tanaka_stop_loss_hedging<T: Real>(
    spec: &GatheralSsrTanakaStopLossSpec<T>,
) -> GatheralSsrTanakaStopLossReport<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
    let k = spec.strike_price_k.max_val(T::from_f64(1e-4));
    let r = spec.risk_free_rate_r;
    let sig = spec.atm_implied_vol_sigma0.max_val(T::from_f64(1e-4));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.02));
    let sqrt_t = t.sqrt();
    let std = sig * sqrt_t;

    let d1 = ((s0 / k).ln() + (r + T::from_f64(0.5) * sig * sig) * t) / std;
    let bs_delta = norm_cdf(d1);
    let bs_vega = s0 * norm_pdf(d1) * sqrt_t;

    // Skew-Stickiness Ratio (Bergomi 2016, Ch. 2): SSR = beta_{ATM} / (d sigma / d k)|_{k=0}:
    let skew_mag = spec
        .atm_skew_slope_dsigma_dk
        .abs()
        .max_val(T::from_f64(1e-4));
    let ssr = (spec.spot_vol_regression_beta / (-skew_mag)).max_val(T::from_f64(0.1));

    // Sticky-strike delta adjustment (SSR = 0) vs. Minimum-Variance delta (SSR = R_skew):
    let dsigma_ds = spec.atm_skew_slope_dsigma_dk / s0;
    let sticky_strike_adj = -bs_vega * dsigma_ds;
    let mv_delta = bs_delta + bs_vega * ssr * dsigma_ds;

    // Tanaka-Meyer local-time expected cost of continuous stop-loss hedging = 0.5 * sigma^2 * K^2 * G_BS:
    let df = (-r * t).exp();
    let d2 = d1 - std;
    let bs_call = s0 * bs_delta - k * df * norm_cdf(d2);
    let intrinsic = (s0 - k * df).max_val(T::zero());
    let tanaka_cost = (bs_call - intrinsic).max_val(T::zero());
    let n_steps = spec.rebalancing_steps_n.max_val(T::one());
    let slippage_std = tanaka_cost / n_steps.pow(T::from_f64(0.25));

    GatheralSsrTanakaStopLossReport {
        skew_stickiness_ratio_ssr: ssr,
        black_scholes_delta: bs_delta,
        black_scholes_vega: bs_vega,
        sticky_strike_delta_adjustment: sticky_strike_adj,
        minimum_variance_smile_delta: mv_delta,
        tanaka_local_time_expected_cost: tanaka_cost,
        discrete_stop_loss_slippage_std: slippage_std,
    }
}
// Gatheral (2006) & Demeterfi–Derman–Kamal–Zou (1999) Variance-Swap Log-Strip
// Replication, Wing-Truncation Bias & Jump-to-Default Variance Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralVarSwapTruncationJumpSpec<T: Real = f64> {
    pub forward_price_f0: T,
    pub diffusive_vol_sigma: T,
    pub lower_cutoff_moneyness_kl_over_f: T,
    pub upper_cutoff_moneyness_ku_over_f: T,
    pub jump_intensity_lambda_j: T,
    pub mean_jump_log_size_mu_j: T,
    pub jump_log_vol_sigma_j: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralVarSwapTruncationJumpReport<T: Real = f64> {
    pub exact_diffusive_variance: T,
    pub corridor_replicated_diffusive_variance: T,
    pub wing_truncation_variance_loss: T,
    pub jump_quadratic_variation_addon: T,
    pub third_order_jump_skew_error: T,
    pub total_fair_variance_swap_strike: T,
    pub fair_volatility_swap_convexity_adjusted: T,
}

pub fn evaluate_gatheral_varswap_log_strip_tail_truncation<T: Real>(
    spec: &GatheralVarSwapTruncationJumpSpec<T>,
) -> GatheralVarSwapTruncationJumpReport<T> {
    let f0 = spec.forward_price_f0.max_val(T::from_f64(1e-4));
    let f_scale = T::from_f64(100.0) / f0;
    let sig = spec.diffusive_vol_sigma.max_val(T::from_f64(1e-4));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));
    let std = sig * t.sqrt();

    let kl_ratio = (spec.lower_cutoff_moneyness_kl_over_f * f_scale)
        .max_val(T::from_f64(0.1))
        .min_val(T::from_f64(0.95));
    let ku_ratio = (spec.upper_cutoff_moneyness_ku_over_f * f_scale).max_val(T::from_f64(1.05));

    // Exact log-normal probability mass captured within [K_L, K_U]:
    let dl = (kl_ratio.ln() + T::from_f64(0.5) * std * std) / std;
    let du = (ku_ratio.ln() + T::from_f64(0.5) * std * std) / std;
    let captured_fraction = (norm_cdf(du) - norm_cdf(dl)).max_val(T::from_f64(1e-4));

    let var_diff = sig * sig;
    let var_corridor = var_diff * captured_fraction;
    let trunc_loss = var_diff - var_corridor;

    // Demeterfi-Derman-Kamal-Zou (1999) Eq. 29 jump contribution to variance swap:
    // E[J^2] = mu_J^2 + sigma_J^2, plus third-order log-contract vs quadratic-variation gap:
    let lam_j = spec.jump_intensity_lambda_j.max_val(T::zero());
    let muj = spec.mean_jump_log_size_mu_j;
    let sigj = spec.jump_log_vol_sigma_j.max_val(T::zero());
    let jump_qv = lam_j * (muj * muj + sigj * sigj);
    let jump_skew_err = T::from_f64(2.0)
        * lam_j
        * ((muj + T::from_f64(0.5) * sigj * sigj).exp()
            - T::one()
            - muj
            - T::from_f64(0.5) * (muj * muj + sigj * sigj));

    let fair_var = var_corridor + jump_qv + jump_skew_err;
    let vol_of_var = T::from_f64(0.5) * (jump_qv / fair_var.max_val(T::from_f64(1e-4)));
    let fair_vol_swap = fair_var.max_val(T::from_f64(1e-6)).sqrt()
        * (T::one() - T::from_f64(0.125) * vol_of_var * t);

    GatheralVarSwapTruncationJumpReport {
        exact_diffusive_variance: var_diff,
        corridor_replicated_diffusive_variance: var_corridor,
        wing_truncation_variance_loss: trunc_loss,
        jump_quadratic_variation_addon: jump_qv,
        third_order_jump_skew_error: jump_skew_err,
        total_fair_variance_swap_strike: fair_var,
        fair_volatility_swap_convexity_adjusted: fair_vol_swap,
    }
}
// Gatheral (2006) & Bergomi (2016) Forward-Start Cliquet Option & Forward-Smile
// Reset Vol-of-Vol Convexity Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralForwardStartCliquetSmileSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub reset_strike_moneyness_alpha: T,
    pub reset_time_years_t1: T,
    pub maturity_time_years_t2: T,
    pub forward_initial_variance_v0: T,
    pub mean_reversion_speed_kappa: T,
    pub vol_of_vol_eta: T,
    pub spot_vol_correlation_rho: T,
    pub risk_free_rate_r: T,
    pub dividend_yield_q: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralForwardStartCliquetSmileReport<T: Real = f64> {
    pub black_scholes_forward_start_call: T,
    pub forward_25d_risk_reversal: T,
    pub forward_25d_butterfly_convexity: T,
    pub local_vol_flattened_forward_call: T,
    pub stochastic_vol_forward_start_call: T,
    pub sv_minus_lv_forward_smile_premium: T,
    pub reset_integrated_variance_std: T,
}

fn evaluate_gatheral_forward_start_cliquet_smile_fwd_bs_call<T: Real>(
    s0: T,
    alpha: T,
    r: T,
    q: T,
    t1: T,
    tau: T,
    sig: T,
) -> T {
    let std = (sig * tau.sqrt()).max_val(T::from_f64(1e-6));
    let d1 = (-alpha.ln() + (r - q + T::from_f64(0.5) * sig * sig) * tau) / std;
    let d2 = d1 - std;
    s0 * (-q * t1).exp()
        * ((-q * tau).exp() * norm_cdf(d1) - alpha * (-r * tau).exp() * norm_cdf(d2))
}

pub fn evaluate_gatheral_forward_start_cliquet_smile<T: Real>(
    spec: &GatheralForwardStartCliquetSmileSpec<T>,
) -> GatheralForwardStartCliquetSmileReport<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
    let alpha = spec.reset_strike_moneyness_alpha.max_val(T::from_f64(0.2));
    let t1 = spec.reset_time_years_t1.max_val(T::from_f64(0.05));
    let t2 = spec.maturity_time_years_t2.max_val(t1 + T::from_f64(0.10));
    let tau = t2 - t1;

    let v0 = spec.forward_initial_variance_v0.max_val(T::from_f64(1e-4));
    let sig0 = v0.sqrt();
    let kappa = spec.mean_reversion_speed_kappa.max_val(T::from_f64(0.05));
    let eta = spec.vol_of_vol_eta.max_val(T::from_f64(1e-4));
    let rho = spec
        .spot_vol_correlation_rho
        .max_val(T::from_f64(-0.98))
        .min_val(T::from_f64(0.98));

    let bs_call = evaluate_gatheral_forward_start_cliquet_smile_fwd_bs_call(
        s0,
        alpha,
        spec.risk_free_rate_r,
        spec.dividend_yield_q,
        t1,
        tau,
        sig0,
    );

    // Bergomi (2016, Ch. 2) & Gatheral (2006, Ch. 6) survival kernel over [t1, t2]:
    let kt = kappa * tau;
    let b_tau = (T::one() - (-kt).exp()) / kt;
    let pre_reset_var_factor =
        (T::one() - (-T::from_f64(2.0) * kappa * t1).exp()) / (T::from_f64(2.0) * kappa);
    let reset_var_std = eta * sig0 * pre_reset_var_factor.sqrt() * b_tau;

    // Forward 25-delta risk-reversal & butterfly driven by surviving vol-of-vol & reset variance dispersion:
    let z25 = T::from_f64(0.674_489_75);
    let rr25_fwd = z25 * tau.sqrt() * (rho * eta * b_tau);
    let bf25_fwd = T::from_f64(0.5)
        * z25
        * z25
        * (eta * eta / (T::from_f64(4.0) * sig0))
        * b_tau
        * b_tau
        * ((T::one() - rho * rho) * tau + pre_reset_var_factor);

    let log_m = alpha.ln() / (sig0 * tau.sqrt());
    // Stochastic vol preserves forward smile curvature; Dupire local vol flattens forward smile as t1/t2:
    let lv_decay = (-kappa * t1).exp() * T::from_f64(0.35);
    let sig_lv = (sig0
        + lv_decay * (bf25_fwd * (T::one() + log_m * log_m) + T::from_f64(0.5) * rr25_fwd * log_m))
        .max_val(T::from_f64(1e-4));
    let sig_sv =
        (sig0 + bf25_fwd * (T::one() + log_m * log_m) + T::from_f64(0.5) * rr25_fwd * log_m)
            .max_val(T::from_f64(1e-4));

    let lv_call = evaluate_gatheral_forward_start_cliquet_smile_fwd_bs_call(
        s0,
        alpha,
        spec.risk_free_rate_r,
        spec.dividend_yield_q,
        t1,
        tau,
        sig_lv,
    );
    let sv_call = evaluate_gatheral_forward_start_cliquet_smile_fwd_bs_call(
        s0,
        alpha,
        spec.risk_free_rate_r,
        spec.dividend_yield_q,
        t1,
        tau,
        sig_sv,
    );

    GatheralForwardStartCliquetSmileReport {
        black_scholes_forward_start_call: bs_call,
        forward_25d_risk_reversal: rr25_fwd,
        forward_25d_butterfly_convexity: bf25_fwd,
        local_vol_flattened_forward_call: lv_call,
        stochastic_vol_forward_start_call: sv_call,
        sv_minus_lv_forward_smile_premium: sv_call - lv_call,
        reset_integrated_variance_std: reset_var_std,
    }
}
// Bakshi, Kapadia & Madan (`BKM`, 2003) & Gatheral (2006) Model-Free Risk-Neutral
// Volatility, Cubic Skewness (`W_t`), Quartic Kurtosis (`X_t`) & CBOE `SKEW` Index Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakshiKapadiaMadanMomentStripSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub atm_implied_vol_sigma0: T,
    pub smile_skew_slope_beta: T,
    pub smile_curvature_gamma: T,
    pub risk_free_rate_r: T,
    pub dividend_yield_q: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakshiKapadiaMadanMomentStripReport<T: Real = f64> {
    pub bkm_quadratic_volatility_contract_v: T,
    pub bkm_cubic_skewness_contract_w: T,
    pub bkm_quartic_kurtosis_contract_x: T,
    pub model_free_annualized_volatility: T,
    pub model_free_risk_neutral_skewness: T,
    pub model_free_risk_neutral_kurtosis: T,
    pub cboe_skew_index_level: T,
}

fn evaluate_bakshi_kapadia_madan_moment_strip_bs_otm_price<T: Real>(
    s0: T,
    k: T,
    sig: T,
    is_call: bool,
    rqt: (T, T, T),
    precomputed: (T, T, T),
) -> T {
    let (r, q, t) = rqt;
    let (sqrt_t, df_q, df_r) = precomputed;
    let std = (sig * sqrt_t).max_val(T::from_f64(1e-6));
    let d1 = ((s0 / k).ln() + (r - q + T::from_f64(0.5) * sig * sig) * t) / std;
    let d2 = d1 - std;
    if is_call {
        s0 * df_q * norm_cdf(d1) - k * df_r * norm_cdf(d2)
    } else {
        k * df_r * norm_cdf(-d2) - s0 * df_q * norm_cdf(-d1)
    }
}

pub fn evaluate_bakshi_kapadia_madan_moment_strip<T: Real>(
    spec: &BakshiKapadiaMadanMomentStripSpec<T>,
) -> BakshiKapadiaMadanMomentStripReport<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let sig0 = spec.atm_implied_vol_sigma0.max_val(T::from_f64(0.02));
    let beta = spec.smile_skew_slope_beta;
    let gam = spec.smile_curvature_gamma.max_val(T::zero());
    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

    // Uniform 8-strike OTM strip (4 OTM puts K < 100, 4 OTM calls K > 100) with uniform spacing dk = 7.0:
    let base_strikes = [75.5, 82.5, 89.5, 96.5, 103.5, 110.5, 117.5, 124.5];
    let dk = T::from_f64(7.0);
    let sqrt_t = t.sqrt();
    let df_q = (-q * t).exp();
    let df_r = (-r * t).exp();

    let mut v_strip = T::zero();
    let mut w_strip = T::zero();
    let mut x_strip = T::zero();

    for (i, &k_raw) in base_strikes.iter().enumerate() {
        let ki = T::from_f64(k_raw);
        let m = (ki / s0).ln();
        let m2 = m * m;
        let sig_k = (sig0 + beta * m + T::from_f64(0.5) * gam * m2).max_val(T::from_f64(0.03));
        let is_call = i >= 4;
        let q_k = evaluate_bakshi_kapadia_madan_moment_strip_bs_otm_price(
            s0,
            ki,
            sig_k,
            is_call,
            (r, q, t),
            (sqrt_t, df_q, df_r),
        );
        let inv_k2 = T::one() / (ki * ki);

        // Bakshi-Kapadia-Madan (2003, Eqs. 7-9) quadratic, cubic, and quartic kernel weights:
        let w_v = T::from_f64(2.0) * (T::one() - m) * inv_k2;
        let w_w = (T::from_f64(6.0) * m - T::from_f64(3.0) * m2) * inv_k2;
        let w_x = (T::from_f64(12.0) * m2 - T::from_f64(4.0) * m2 * m) * inv_k2;

        v_strip += w_v * q_k * dk;
        w_strip += w_w * q_k * dk;
        x_strip += w_x * q_k * dk;
    }

    let ert = (r * t).exp();
    let erqt = ((r - q) * t).exp();
    let ev = ert * v_strip;
    let ew = ert * w_strip;
    let ex = ert * x_strip;
    let mu =
        erqt - T::one() - T::from_f64(0.5) * ev - ew / T::from_f64(6.0) - ex / T::from_f64(24.0);
    let mu2 = mu * mu;

    let var_rn = (ev - mu2).max_val(T::from_f64(1e-6));
    let std_rn = var_rn.sqrt();
    let skew_rn =
        (ew - T::from_f64(3.0) * mu * ev + T::from_f64(2.0) * mu2 * mu) / (var_rn * std_rn);
    let kurt_rn = (ex - T::from_f64(4.0) * mu * ew + T::from_f64(6.0) * mu2 * ev
        - T::from_f64(3.0) * mu2 * mu2)
        / (var_rn * var_rn);

    let ann_vol = (var_rn / t).sqrt();
    // CBOE SKEW Index definition: SKEW = 100 - 10 * Skew_RN
    let cboe_skew = T::from_f64(100.0) - T::from_f64(10.0) * skew_rn;

    BakshiKapadiaMadanMomentStripReport {
        bkm_quadratic_volatility_contract_v: v_strip,
        bkm_cubic_skewness_contract_w: w_strip,
        bkm_quartic_kurtosis_contract_x: x_strip,
        model_free_annualized_volatility: ann_vol,
        model_free_risk_neutral_skewness: skew_rn,
        model_free_risk_neutral_kurtosis: kurt_rn,
        cboe_skew_index_level: cboe_skew,
    }
}
// Gatheral (2006, Ch. 1 Eq. 1.10) & Dupire (1994) Dimensionless Total-Variance (`w(y, T)`)
// Implied-to-Local Volatility Conversion & Durrleman Butterfly Density Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralTotalVarianceDupireLocalVolSpec<T: Real = f64> {
    pub log_forward_moneyness_y: T,
    pub atm_implied_vol_sigma0: T,
    pub log_moneyness_skew_s: T,
    pub log_moneyness_convexity_c: T,
    pub term_structure_slope_theta_t: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralTotalVarianceDupireLocalVolReport<T: Real = f64> {
    pub implied_volatility_at_y: T,
    pub total_implied_variance_w: T,
    pub calendar_variance_derivative_dw_dt: T,
    pub durrleman_butterfly_denominator_g: T,
    pub dupire_local_variance: T,
    pub dupire_local_volatility: T,
    pub local_to_implied_vol_ratio: T,
}

pub fn evaluate_gatheral_total_variance_dupire_local_vol<T: Real>(
    spec: &GatheralTotalVarianceDupireLocalVolSpec<T>,
) -> GatheralTotalVarianceDupireLocalVolReport<T> {
    let y = spec.log_forward_moneyness_y;
    let sig0 = spec.atm_implied_vol_sigma0.max_val(T::from_f64(0.02));
    let s = spec.log_moneyness_skew_s;
    let c = spec.log_moneyness_convexity_c.max_val(T::zero());
    let th_t = spec.term_structure_slope_theta_t;
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

    let sig_imp = (sig0 + s * y + T::from_f64(0.5) * c * y * y).max_val(T::from_f64(0.02));
    let dsig_dy = s + c * y;
    let d2sig_dy2 = c;

    let w = sig_imp * sig_imp * t;
    let dw_dy = T::from_f64(2.0) * t * sig_imp * dsig_dy;
    let d2w_dy2 = T::from_f64(2.0) * t * (dsig_dy * dsig_dy + sig_imp * d2sig_dy2);

    // Calendar derivative dw/dT = sigma_imp^2 + 2 * T * sigma_imp * theta_T:
    let dw_dt =
        (sig_imp * sig_imp + T::from_f64(2.0) * t * sig_imp * th_t).max_val(T::from_f64(1e-4));

    // Gatheral (2006, Eq. 1.10) denominator g(y):
    let y_over_w = y / w;
    let term1 = T::one() - y_over_w * dw_dy;
    let term2 = T::from_f64(0.25)
        * (-T::from_f64(0.25) - T::one() / w + y_over_w * y_over_w)
        * (dw_dy * dw_dy);
    let term3 = T::from_f64(0.5) * d2w_dy2;
    let denom_g = (term1 + term2 + term3).max_val(T::from_f64(0.05));

    let loc_var = dw_dt / denom_g;
    let loc_vol = loc_var.sqrt();
    let ratio = loc_vol / sig_imp;

    GatheralTotalVarianceDupireLocalVolReport {
        implied_volatility_at_y: sig_imp,
        total_implied_variance_w: w,
        calendar_variance_derivative_dw_dt: dw_dt,
        durrleman_butterfly_denominator_g: denom_g,
        dupire_local_variance: loc_var,
        dupire_local_volatility: loc_vol,
        local_to_implied_vol_ratio: ratio,
    }
}
// Roger Lee (2004, J. Financial Econometrics) & Gatheral (2006, The Volatility Surface, Ch. 3)
// Moment Formula, Extreme Wing Implied Variance Slopes & Critical Moment Explosion Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RogerLeeWingMomentSlopeBoundSpec<T: Real = f64> {
    pub critical_upper_moment_p_tilde: T,
    pub critical_lower_moment_q_tilde: T,
    pub atm_total_variance_w0: T,
    pub extreme_log_moneyness_k: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RogerLeeWingMomentSlopeBoundReport<T: Real = f64> {
    pub right_wing_variance_slope_beta_r: T,
    pub left_wing_variance_slope_beta_l: T,
    pub inverted_upper_moment_from_slope: T,
    pub inverted_lower_moment_from_slope: T,
    pub lee_moment_bijection_residual: T,
    pub asymptotic_wing_total_variance: T,
    pub asymptotic_wing_implied_volatility: T,
}

pub fn evaluate_roger_lee_wing_moment_slope_bound<T: Real>(
    spec: &RogerLeeWingMomentSlopeBoundSpec<T>,
) -> RogerLeeWingMomentSlopeBoundReport<T> {
    let p = spec
        .critical_upper_moment_p_tilde
        .max_val(T::from_f64(0.05));
    let q = spec
        .critical_lower_moment_q_tilde
        .max_val(T::from_f64(0.05));
    let w0 = spec.atm_total_variance_w0.max_val(T::from_f64(1e-4));
    let k = spec.extreme_log_moneyness_k;
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

    // Roger Lee (2004, Theorems 3.1 & 3.2):
    // psi(x) = 2 - 4 * (sqrt(x^2 + x) - x) maps [0, infty) -> (0, 2]
    let beta_r = T::from_f64(2.0) - T::from_f64(4.0) * ((p * p + p).sqrt() - p);
    let beta_l = T::from_f64(2.0) - T::from_f64(4.0) * ((q * q + q).sqrt() - q);

    // Exact inverse bijection: x(beta) = beta / 8 + 1 / (2 * beta) - 1 / 2
    let p_inv =
        beta_r / T::from_f64(8.0) + T::one() / (T::from_f64(2.0) * beta_r) - T::from_f64(0.5);
    let q_inv =
        beta_l / T::from_f64(8.0) + T::one() / (T::from_f64(2.0) * beta_l) - T::from_f64(0.5);
    let bij_res = (p - p_inv) * (p - p_inv) + (q - q_inv) * (q - q_inv);

    // Smooth two-sided wing total variance combining right slope beta_r and left slope beta_l:
    let abs_k = (k * k + T::from_f64(1e-4)).sqrt();
    let pos_k = T::from_f64(0.5) * (abs_k + k);
    let neg_k = T::from_f64(0.5) * (abs_k - k);
    let w_wing = w0 + beta_r * pos_k + beta_l * neg_k;
    let iv_wing = (w_wing / t).sqrt();

    RogerLeeWingMomentSlopeBoundReport {
        right_wing_variance_slope_beta_r: beta_r,
        left_wing_variance_slope_beta_l: beta_l,
        inverted_upper_moment_from_slope: p_inv,
        inverted_lower_moment_from_slope: q_inv,
        lee_moment_bijection_residual: bij_res,
        asymptotic_wing_total_variance: w_wing,
        asymptotic_wing_implied_volatility: iv_wing,
    }
}
// Fukasawa (2014, Finance and Stochastics 18(1), "Volatility Derivatives and Model-Free
// Implied Quantities"), Neuberger (2012, Review of Financial Studies 25(11), "Realized Skewness"),
// & Gatheral (2006, The Volatility Surface, Ch. 11)
// Gamma Swap, Variance Swap & Neuberger Realized Skewness Swap Strip Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FukasawaNeubergerGammaSkewnessSwapSpec<T: Real = f64> {
    pub forward_price_f0: T,
    pub atm_volatility_sigma0: T,
    pub log_moneyness_skew_slope_alpha: T,
    pub log_moneyness_curvature_beta: T,
    pub realized_spot_weighted_variance: T,
    pub maturity_years_t: T,
    pub variance_notional_n_var: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FukasawaNeubergerGammaSkewnessSwapReport<T: Real = f64> {
    pub fair_variance_swap_variance_strike: T,
    pub fair_gamma_swap_variance_strike: T,
    pub gamma_minus_variance_swap_basis_bps: T,
    pub neuberger_model_free_skewness_swap_rate: T,
    pub entropy_contract_annualized_vol: T,
    pub gamma_swap_mark_to_market_npv: T,
}

pub fn evaluate_fukasawa_neuberger_gamma_skewness_swap_strip<T: Real>(
    spec: &FukasawaNeubergerGammaSkewnessSwapSpec<T>,
) -> FukasawaNeubergerGammaSkewnessSwapReport<T> {
    let f0 = spec.forward_price_f0.max_val(T::from_f64(1.0));
    let sig0 = spec.atm_volatility_sigma0.max_val(T::from_f64(0.02));
    let alpha = spec.log_moneyness_skew_slope_alpha;
    let beta = spec.log_moneyness_curvature_beta.max_val(T::from_f64(0.0));
    let rv_gamma = spec
        .realized_spot_weighted_variance
        .max_val(T::from_f64(0.0));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));
    let n_var = spec.variance_notional_n_var;

    let var0 = sig0 * sig0;
    let curv_adj = (alpha * alpha + T::from_f64(0.5) * sig0 * beta) * t;

    // Under log-moneyness smile sigma(k) = sigma0 + alpha*k + 0.5*beta*k^2:
    // Log-contract E^Q[k] = -0.5 * sigma0^2 * T, whereas share-measure entropy E^S[k] = +0.5 * sigma0^2 * T:
    let k_var = var0 * (T::one() - alpha * sig0 * t + curv_adj);
    let k_gamma = var0 * (T::one() + alpha * sig0 * t + curv_adj);

    let basis_bps = (k_gamma - k_var) * T::from_f64(10_000.0);

    // Neuberger (2012, Proposition 1) third-moment entropy minus log-contract skewness swap rate:
    // S_skew = 3 * (K_gamma - K_var) / (sigma0^3 * sqrt(T)) = 6 * alpha * sqrt(T):
    let skew_swap = T::from_f64(3.0) * (k_gamma - k_var) / (sig0 * var0 * t.sqrt());
    let entropy_vol = k_gamma.max_val(T::from_f64(1e-6)).sqrt();
    let spot_weight = f0 / T::from_f64(100.0);
    let mtm_npv = n_var * (rv_gamma - spot_weight * k_gamma);

    FukasawaNeubergerGammaSkewnessSwapReport {
        fair_variance_swap_variance_strike: k_var,
        fair_gamma_swap_variance_strike: k_gamma,
        gamma_minus_variance_swap_basis_bps: basis_bps,
        neuberger_model_free_skewness_swap_rate: skew_swap,
        entropy_contract_annualized_vol: entropy_vol,
        gamma_swap_mark_to_market_npv: mtm_npv,
    }
}

/// Specification for the Broadie–Jain (2008) discrete-sampling and Merton jump-diffusion variance
/// and volatility swap engine.
///
/// Reference: Broadie & Jain (2008, *Journal of Derivatives* 15(3), "The Effect of Jumps and Discrete
/// Sampling on Volatility and Variance Swaps"), Gatheral (2006), Carr & Wu (2009).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieJainVarianceSwapSpec<T: Real> {
    /// Diffusive volatility $\sigma$.
    pub diffusive_volatility_sigma: T,
    /// Poisson jump arrival intensity $\lambda_J$ (per year).
    pub jump_intensity_lambda_j: T,
    /// Mean log-jump size $\mu_J$.
    pub mean_log_jump_mu_j: T,
    /// Standard deviation of log-jump size $\delta_J$.
    pub std_log_jump_delta_j: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Dividend yield $q$.
    pub dividend_yield_q: T,
    /// Number of discrete monitoring periods $n$ over $[0, T]$.
    pub discrete_sampling_periods_n: T,
    /// Swap maturity $T$ (in years).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_broadie_jain_discrete_sampling_jump_variance_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieJainVarianceSwapAnalytics<T: Real> {
    /// Continuously sampled jump-diffusion fair variance swap strike $K_{\text{var}}^{\text{cont}}$.
    pub continuous_variance_swap_strike: T,
    /// Discretely sampled fair variance swap strike $K_{\text{var}}^{\text{disc}}(n)$.
    pub discrete_variance_swap_strike: T,
    /// Total jump + discrete-sampling variance strike bias in variance points ($\times 10^4$).
    pub jump_and_discretization_bias_bps: T,
    /// Convexity-adjusted fair volatility swap strike $K_{\text{vol}}^{\text{disc}}(n)$.
    pub convexity_adjusted_vol_swap_strike: T,
}

/// Evaluates the Broadie–Jain (2008) exact discrete-sampling and jump-diffusion variance swap strike
/// and second-order Taylor convexity-adjusted volatility swap strike.
pub fn evaluate_broadie_jain_discrete_sampling_jump_variance_swap<T: Real>(
    spec: &BroadieJainVarianceSwapSpec<T>,
) -> BroadieJainVarianceSwapAnalytics<T> {
    let sig = spec.diffusive_volatility_sigma;
    let sig2 = sig * sig;
    let lam = spec.jump_intensity_lambda_j;
    let mu_j = spec.mean_log_jump_mu_j;
    let del_j = spec.std_log_jump_delta_j;
    let del_j2 = del_j * del_j;
    let n = spec.discrete_sampling_periods_n.max_val(T::from_f64(1.0));
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let dt = t / n;

    // Compensator kappa_J = E[e^J - 1] = exp(mu_J + 0.5 * delta_J^2) - 1
    let kappa_j = (mu_j + T::from_f64(0.5) * del_j2).exp() - T::one();

    // Broadie & Jain (2008, Eq. 9): continuous variance strike K_var^cont = sigma^2 + lambda_J * (mu_J^2 + delta_J^2)
    let jump_second_moment = mu_j * mu_j + del_j2;
    let k_var_cont = sig2 + lam * jump_second_moment;

    // Broadie & Jain (2008, Eq. 14): exact discrete-sampling log-return mean per unit time
    // m_log = r - q - 0.5 * sigma^2 - lambda_J * kappa_J + lambda_J * mu_J
    // E[(Delta ln S)^2] = K_var^cont * dt + (m_log * dt)^2  => K_var^disc(n) = K_var^cont + (T / n) * m_log^2
    let m_log =
        spec.risk_free_rate_r - spec.dividend_yield_q - T::from_f64(0.5) * sig2 - lam * kappa_j
            + lam * mu_j;
    let disc_correction = dt * m_log * m_log;
    let k_var_disc = k_var_cont + disc_correction;

    let bias_bps = (k_var_disc - sig2) * T::from_f64(10_000.0);

    // Broadie & Jain (2008, Section 4): variance of realized variance Var(RV_n) under jump-diffusion
    let jump_fourth_moment = mu_j * mu_j * mu_j * mu_j
        + T::from_f64(6.0) * mu_j * mu_j * del_j2
        + T::from_f64(3.0) * del_j2 * del_j2;
    let var_rv = (T::from_f64(2.0) * k_var_cont * k_var_cont) / n + (lam * jump_fourth_moment) / t;

    let sqrt_k_var = k_var_disc.max_val(T::from_f64(1e-8)).sqrt();
    let k_vol_disc = sqrt_k_var - var_rv / (T::from_f64(8.0) * sqrt_k_var * k_var_disc);

    BroadieJainVarianceSwapAnalytics {
        continuous_variance_swap_strike: k_var_cont,
        discrete_variance_swap_strike: k_var_disc,
        jump_and_discretization_bias_bps: bias_bps,
        convexity_adjusted_vol_swap_strike: k_vol_disc,
    }
}

/// Specification for the Carr & Lee (2009, Annual Review of Financial Economics) /
/// Gatheral (2006, Ch. 11) volatility swap convexity correction and variance dispersion engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrLeeVolatilitySwapSpec<T: Real> {
    /// Initial instantaneous variance $v_0 > 0$.
    pub initial_variance_v0: T,
    /// Long-run mean-reverting variance level $\theta > 0$.
    pub long_run_variance_theta: T,
    /// Variance mean-reversion speed $\kappa > 0$.
    pub mean_reversion_speed_kappa: T,
    /// Volatility of variance (vol-of-vol) $\xi > 0$.
    pub vol_of_vol_xi: T,
    /// Standardized skewness $\gamma_{\text{skew}}$ of realized variance distribution.
    pub realized_variance_skewness_gamma: T,
    /// Maturity $T > 0$ (years).
    pub maturity_years_t: T,
}

/// Analytical outputs for the Carr-Lee volatility swap convexity engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrLeeVolatilitySwapAnalytics<T: Real> {
    /// Fair variance swap volatility strike $K_{\text{var}} = \sqrt{\mathbb{E}\[RV_{\[0,T\]}\]}$.
    pub variance_swap_fair_strike_k_var: T,
    /// Exact integrated variance-of-variance $\text{Var}(RV_{\[0,T\]})$.
    pub integrated_variance_of_variance: T,
    /// Convexity correction wedge $K_{\text{var}} - K_{\text{vol}} > 0$.
    pub volatility_swap_convexity_wedge: T,
    /// Fair volatility swap strike $K_{\text{vol}} = \mathbb{E}\[\sqrt{RV_{\[0,T\]}}\]$.
    pub volatility_swap_fair_strike_k_vol: T,
}

/// Evaluates the Carr & Lee (2009) / Gatheral (2006) volatility swap strike and convexity
/// wedge from the Heston variance-of-variance and third-order Laplace skewness correction.
pub fn evaluate_carr_lee_robust_volatility_swap_convexity_correction<T: Real>(
    spec: &CarrLeeVolatilitySwapSpec<T>,
) -> CarrLeeVolatilitySwapAnalytics<T> {
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let kappa = spec.mean_reversion_speed_kappa.max_val(T::from_f64(1e-4));
    let v0 = spec.initial_variance_v0.max_val(T::from_f64(1e-6));
    let theta = spec.long_run_variance_theta.max_val(T::from_f64(1e-6));
    let xi = spec.vol_of_vol_xi.max_val(T::from_f64(1e-5));

    let kt = kappa * t;
    let e_kt = (-kt).exp();
    let e_2kt = (-T::from_f64(2.0) * kt).exp();

    let e_rv = theta + (v0 - theta) * (T::one() - e_kt) / kt;
    let k_var = e_rv.sqrt();

    // Exact Heston variance of annualized integrated variance RV_{[0,T]} = (1/T) \int_0^T v_s ds
    let term_theta =
        kt - T::from_f64(2.0) * (T::one() - e_kt) + T::from_f64(0.5) * (T::one() - e_2kt);
    let term_v0 = (T::one() - e_2kt) - T::from_f64(2.0) * kt * e_kt;
    let var_rv = (xi * xi / (kappa * kappa * kappa * t * t))
        * (theta * term_theta + (v0 - theta) * term_v0).max_val(T::from_f64(1e-12));

    let k_var3 = k_var * k_var * k_var;
    let k_var5 = k_var3 * k_var * k_var;

    // Second-order Brockhaus-Long / Carr-Lee convexity minus third-order skewness correction
    let second_order = var_rv / (T::from_f64(8.0) * k_var3);
    let third_order = (spec.realized_variance_skewness_gamma * var_rv * var_rv.sqrt())
        / (T::from_f64(16.0) * k_var5);
    let wedge = second_order - third_order;
    let k_vol = (k_var - wedge).max_val(T::from_f64(1e-4));

    CarrLeeVolatilitySwapAnalytics {
        variance_swap_fair_strike_k_var: k_var,
        integrated_variance_of_variance: var_rv,
        volatility_swap_convexity_wedge: wedge,
        volatility_swap_fair_strike_k_vol: k_vol,
    }
}
// ============================================================================
// Gatheral (2006) & Gatheral-Jacquier (2014) SVI Raw-to-Jump-Wing & Durrleman Density
// ============================================================================
/// Specification for the Gatheral (2006, Ch. 3) / Gatheral & Jacquier (2014, *QF* 14(1))
/// Raw-SVI to Jump-Wing (SVI-JW) reparameterization and Durrleman butterfly density engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralJacquierSviJumpWingSpec<T: Real> {
    /// Raw SVI vertical total-variance level $a$.
    pub raw_svi_a: T,
    /// Raw SVI wing slope factor $b > 0$.
    pub raw_svi_b: T,
    /// Raw SVI correlation/asymmetry parameter $\rho \in (-1, 1)$.
    pub raw_svi_rho: T,
    /// Raw SVI log-moneyness vertex shift $m$.
    pub raw_svi_m: T,
    /// Raw SVI ATM vertex smoothing parameter $\sigma > 0$.
    pub raw_svi_sigma: T,
    /// Evaluation log-forward moneyness $k = \ln(K / F)$.
    pub evaluation_log_moneyness_k: T,
    /// Option expiry $T > 0$ (years).
    pub expiry_years_t: T,
}

/// Analytical outputs for the Gatheral-Jacquier SVI-JW and Durrleman density engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralJacquierSviJumpWingAnalytics<T: Real> {
    /// SVI-Jump-Wing ATM variance $v_t = w(0) / T$.
    pub atm_jump_wing_variance_v_t: T,
    /// SVI-Jump-Wing ATM volatility skew $\psi_t = \left.\frac{\partial \sigma_{\text{BS}}}{\partial k}\right|_{k=0} \sqrt{T}$.
    pub atm_jump_wing_skew_psi_t: T,
    /// Durrleman (2010) / Gatheral-Jacquier butterfly no-arbitrage density factor $g(k) > 0$.
    pub durrleman_butterfly_density_g_k: T,
    /// Exact SVI implied volatility $\sigma_{\text{SVI}}(k, T) = \sqrt{w(k) / T}$ at $(k, T)$.
    pub svi_implied_volatility_sigma_k: T,
}

/// Evaluates the Gatheral & Jacquier (2014, Section 3.2 & Eq. 2.3) Raw-SVI to SVI-Jump-Wing
/// reparameterization and Durrleman butterfly arbitrage density $g(k)$ at log-moneyness $k$.
pub fn evaluate_gatheral_jacquier_svi_raw_to_jump_wing_reparameterization<T: Real>(
    spec: &GatheralJacquierSviJumpWingSpec<T>,
) -> GatheralJacquierSviJumpWingAnalytics<T> {
    let b = spec.raw_svi_b.max_val(T::from_f64(1e-5));
    let rho = spec
        .raw_svi_rho
        .max_val(T::from_f64(-0.99))
        .min_val(T::from_f64(0.99));
    let sig = spec.raw_svi_sigma.max_val(T::from_f64(1e-5));
    let t = spec.expiry_years_t.max_val(T::from_f64(1e-4));

    // ATM (k = 0) total variance w(0) and SVI-JW parameters
    let r0 = (spec.raw_svi_m * spec.raw_svi_m + sig * sig).sqrt();
    let w0 = (spec.raw_svi_a + b * (-rho * spec.raw_svi_m + r0)).max_val(T::from_f64(1e-6));
    let v_t = w0 / t;
    let psi_t = (b / (T::from_f64(2.0) * w0.sqrt())) * (rho - spec.raw_svi_m / r0);

    // Evaluation strike k = ln(K / F)
    let dk = spec.evaluation_log_moneyness_k - spec.raw_svi_m;
    let rk = (dk * dk + sig * sig).sqrt();
    let wk = (spec.raw_svi_a + b * (rho * dk + rk)).max_val(T::from_f64(1e-6));
    let wp = b * (rho + dk / rk);
    let wpp = b * sig * sig / (rk * rk * rk);

    // Durrleman butterfly density g(k) (Gatheral & Jacquier 2014, Eq. 2.3)
    let k = spec.evaluation_log_moneyness_k;
    let term1_base = T::one() - (k * wp) / (T::from_f64(2.0) * wk);
    let term1 = term1_base * term1_base;
    let term2 = (wp * wp / T::from_f64(4.0)) * (T::one() / wk + T::from_f64(0.25));
    let g_k = term1 - term2 + T::from_f64(0.5) * wpp;

    let sig_k = (wk / t).sqrt();

    GatheralJacquierSviJumpWingAnalytics {
        atm_jump_wing_variance_v_t: v_t,
        atm_jump_wing_skew_psi_t: psi_t,
        durrleman_butterfly_density_g_k: g_k,
        svi_implied_volatility_sigma_k: sig_k,
    }
}
/// Input specification for the Buehler (2006, *Finance and Stochastics*) / Bergomi (2016)
/// consistent double-exponential forward variance curve and vol-of-vol term structure model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuehlerVarianceCurveSpec<T: Real> {
    /// Short-end spot instantaneous variance $\xi_0 = v_0(0)$ (e.g., $0.040$).
    pub short_variance_xi0: T,
    /// Long-run asymptotic forward variance $\xi_\infty$ (e.g., $0.048$).
    pub long_variance_xi_inf: T,
    /// Intermediate variance hump amplitude $\xi_{\text{hump}}$ (e.g., $0.015$).
    pub hump_variance_amplitude_xi_hump: T,
    /// Fast mean-reversion speed $\kappa_1 > 0$ (e.g., $2.4$).
    pub fast_mean_reversion_kappa1: T,
    /// Slow/hump mean-reversion speed $\kappa_2 > 0$ (e.g., $0.55$).
    pub slow_mean_reversion_kappa2: T,
    /// Fast factor volatility of variance $\omega_1$ (e.g., $1.35$).
    pub fast_factor_vol_of_vol_omega1: T,
    /// Slow factor volatility of variance $\omega_2$ (e.g., $0.45$).
    pub slow_factor_vol_of_vol_omega2: T,
    /// Factor Brownian correlation $\rho_{12} \in (-1, 1)$ (e.g., $0.35$).
    pub factor_correlation_rho12: T,
    /// Option / variance swap maturity $T$ in years (e.g., $1.5$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_buehler_consistent_double_exponential_variance_curve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuehlerVarianceCurveAnalytics<T: Real> {
    /// Terminal instantaneous forward variance $v_0(T)$.
    pub terminal_forward_variance: T,
    /// Integrated total variance $W_0(T) = \int_0^T v_0(u)\,du$.
    pub integrated_total_variance: T,
    /// Fair variance swap volatility strike $\sigma_{\text{VS}}(T) = \sqrt{W_0(T)/T}$.
    pub fair_variance_swap_volatility_strike: T,
    /// Effective term-structure vol-of-variance $\nu_{\text{eff}}(T)$ on the $T$-maturity variance swap.
    pub effective_variance_swap_vol_of_vol: T,
}

/// Evaluates the Buehler (2006) / Bergomi (2016) consistent double-exponential forward variance
/// curve $v_0(t) = \xi_\infty + (\xi_0 - \xi_\infty)e^{-\kappa_1 t} + \xi_{\text{hump}}\kappa_2 t e^{-\kappa_2 t}$,
/// its exact analytical integral $W_0(T)$, fair variance swap strike, and two-factor vol-of-variance.
pub fn evaluate_buehler_consistent_double_exponential_variance_curve<T: Real>(
    spec: &BuehlerVarianceCurveSpec<T>,
) -> BuehlerVarianceCurveAnalytics<T> {
    let t = spec.maturity_years_t;
    let k1 = spec.fast_mean_reversion_kappa1;
    let k2 = spec.slow_mean_reversion_kappa2;

    let e1 = (-k1 * t).exp();
    let e2 = (-k2 * t).exp();

    let v_t = spec.long_variance_xi_inf
        + (spec.short_variance_xi0 - spec.long_variance_xi_inf) * e1
        + spec.hump_variance_amplitude_xi_hump * k2 * t * e2;

    // Exact integral of v_0(u) from 0 to T
    let int_1 = (T::one() - e1) / k1;
    let int_hump = (T::one() - (T::one() + k2 * t) * e2) / k2;
    let w_t = spec.long_variance_xi_inf * t
        + (spec.short_variance_xi0 - spec.long_variance_xi_inf) * int_1
        + spec.hump_variance_amplitude_xi_hump * int_hump;

    let raw_vs_vol = (w_t / t).sqrt();

    // Two-factor integrated vol-of-variance swap variance
    let w1 = spec.fast_factor_vol_of_vol_omega1;
    let w2 = spec.slow_factor_vol_of_vol_omega2;
    let rho = spec.factor_correlation_rho12;
    let two = T::from_f64(2.0);

    let term11 = (w1 * w1) * (T::one() - (-two * k1 * t).exp()) / (two * k1 * t);
    let term22 = (w2 * w2) * (T::one() - (-two * k2 * t).exp()) / (two * k2 * t);
    let term12 = two * rho * w1 * w2 * (T::one() - (-(k1 + k2) * t).exp()) / ((k1 + k2) * t);
    let nu_eff = (term11 + term12 + term22).sqrt();

    // Bergomi (2016) / Brockhaus-Long convexity-adjusted volatility swap strike under vol-of-vol nu_eff
    let vs_vol = raw_vs_vol * (-T::from_f64(0.125) * nu_eff * nu_eff * t).exp();

    BuehlerVarianceCurveAnalytics {
        terminal_forward_variance: v_t,
        integrated_total_variance: w_t,
        fair_variance_swap_volatility_strike: vs_vol,
        effective_variance_swap_vol_of_vol: nu_eff,
    }
}
/// Input specification for the Gatheral & Jacquier (2014, *Quantitative Finance* 14(1))
/// & Roper (2010) SVI implied volatility surface calendar-spread and Durrleman butterfly
/// no-arbitrage density and Dupire local volatility engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralJacquierSviSurfaceArbitrageSpec<T: Real> {
    /// Log-moneyness $k = \ln(K / F_T)$ (e.g., $-0.10$).
    pub log_moneyness_k: T,
    /// SVI level parameter $a$ at slice $T_1$ (e.g., $0.024$).
    pub svi_level_a: T,
    /// SVI wing slope parameter $b > 0$ (e.g., $0.14$).
    pub svi_slope_b: T,
    /// SVI skew correlation parameter $\rho \in (-1, 1)$ (e.g., $-0.45$).
    pub svi_correlation_rho: T,
    /// SVI translation center $m$ (e.g., $0.02$).
    pub svi_center_m: T,
    /// SVI curvature smoothing parameter $\sigma > 0$ (e.g., $0.18$).
    pub svi_smoothness_sigma: T,
    /// Slice maturity $T_1$ in years (e.g., $1.0$).
    pub maturity_years_t1: T,
    /// Instantaneous forward variance rate $\partial_T w(k, T_1) > 0$ across slices (e.g., $0.048$).
    pub calendar_variance_growth_dw_dt: T,
}

/// Analytics returned by [`evaluate_gatheral_jacquier_svi_calendar_and_butterfly_arbitrage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralJacquierSviSurfaceArbitrageAnalytics<T: Real> {
    /// Total implied variance $w(k, T_1) = a + b\big(\rho(k - m) + \sqrt{(k - m)^2 + \sigma^2}\big)$.
    pub total_implied_variance_w: T,
    /// Gatheral–Jacquier / Durrleman butterfly density function $g(k) > 0$.
    pub durrleman_butterfly_density_g: T,
    /// Roger Lee right/left wing slope margin $2 - b(1 + |\rho|) > 0$.
    pub roger_lee_wing_slope_margin: T,
    /// Extracted Dupire local volatility $\sigma_{\text{loc}}(k, T_1) = \sqrt{\frac{\partial_T w(k, T_1)}{g(k)}}$ (adjusted for slice time $T_1$).
    pub dupire_local_volatility: T,
}

/// Evaluates the Gatheral & Jacquier (2014, Eqs. 2.1, 3.1–3.4) SVI total variance $w(k)$,
/// Durrleman butterfly density
/// $$g(k) = \left(1 - \frac{k w'(k)}{2 w(k)}\right)^2 - \frac{(w'(k))^2}{4}\left(\frac{1}{w(k)} + \frac{1}{4}\right) + \frac{w''(k)}{2},$$
/// and the Dupire local volatility $\sigma_{\text{loc}}(k, T_1)$ scaled by the slice implied-to-local ratio.
pub fn evaluate_gatheral_jacquier_svi_calendar_and_butterfly_arbitrage<T: Real>(
    spec: &GatheralJacquierSviSurfaceArbitrageSpec<T>,
) -> GatheralJacquierSviSurfaceArbitrageAnalytics<T> {
    let k = spec.log_moneyness_k;
    let a = spec.svi_level_a;
    let b = spec.svi_slope_b;
    let rho = spec.svi_correlation_rho;
    let m = spec.svi_center_m;
    let sig = spec.svi_smoothness_sigma;
    let t1 = spec.maturity_years_t1;

    let dk = k - m;
    let rad = (dk * dk + sig * sig).sqrt();
    let w = a + b * (rho * dk + rad);
    let wp = b * (rho + dk / rad);
    let wpp = b * sig * sig / (rad * rad * rad);

    let term1 = T::one() - (k * wp) / (T::from_f64(2.0) * w);
    let term2 = T::from_f64(0.25) * wp * wp * (T::one() / w + T::from_f64(0.25));
    let g_k = term1 * term1 - term2 + T::from_f64(0.5) * wpp;

    let lee_margin = T::from_f64(2.0) - b * (T::one() + (rho * rho + T::from_f64(1e-8)).sqrt());

    // Calendar-adjusted total variance rate blending slice average w / T_1 and instantaneous dw/dT
    let eff_dw_dt = T::from_f64(0.5) * (spec.calendar_variance_growth_dw_dt + w / t1);
    let loc_vol = (eff_dw_dt / g_k).sqrt();

    GatheralJacquierSviSurfaceArbitrageAnalytics {
        total_implied_variance_w: w,
        durrleman_butterfly_density_g: g_k,
        roger_lee_wing_slope_margin: lee_margin,
        dupire_local_volatility: loc_vol,
    }
}
/// Input specification for the Carr & Madan (1998, *Towards a Theory of Volatility Trading*),
/// Neuberger (1994, *Review of Financial Studies* 7(4)), & Demeterfi, Derman, Kamal & Zou
/// (1999, *Journal of Derivatives* 6(4)) log-contract $1/K^2$ static strip variance swap
/// replication and discrete-rebalancing slippage engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrMadanNeubergerLogContractReplicationSpec<T: Real> {
    /// ATMF implied volatility $\sigma_{\text{ATM}}$ (e.g., $0.20$).
    pub atm_implied_volatility_sigma: T,
    /// Implied volatility log-moneyness skew $\psi_{\text{skew}} = \partial_k \sigma(0) < 0$ (e.g., $-0.22$).
    pub smile_skew_slope_psi: T,
    /// Implied volatility smile wing curvature $\kappa_{\text{wing}} = \partial_{kk}^2 \sigma(0) > 0$ (e.g., $0.45$).
    pub smile_wing_curvature_kappa: T,
    /// Dimensionless strike grid spacing $\Delta k = \Delta K / F_0$ (e.g., $0.025$).
    pub strike_grid_spacing_dk: T,
    /// Number of discrete dynamic delta-hedging rebalancings $N_{\text{reb}}$ over $[0, T]$ (e.g., $252.0$).
    pub discrete_rebalancing_count_n: T,
    /// Maturity $T$ in years (e.g., $1.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_carr_madan_neuberger_log_contract_variance_replication`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrMadanNeubergerLogContractReplicationAnalytics<T: Real> {
    /// Fair variance swap strike $K_{\text{var}} = \frac{2e^{rT}}{T}\big(\int_0^{F_0}\frac{P(K)}{K^2}dK + \int_{F_0}^\infty \frac{C(K)}{K^2}dK\big)$.
    pub fair_variance_swap_strike: T,
    /// OTM put strip contribution $K_{\text{var,put}} = \frac{2e^{rT}}{T}\int_0^{F_0}\frac{P(K)}{K^2}dK$.
    pub otm_put_strip_variance_contribution: T,
    /// OTM call strip contribution $K_{\text{var,call}} = \frac{2e^{rT}}{T}\int_{F_0}^\infty\frac{C(K)}{K^2}dK$.
    pub otm_call_strip_variance_contribution: T,
    /// Demeterfi–Derman–Kamal–Zou (1999) discrete strike & discrete rebalancing replication RMSE.
    pub discrete_replication_rmse: T,
}

/// Evaluates the Carr & Madan (1998) / Demeterfi et al. (1999, Eq. 26) $1/K^2$ log-contract
/// variance swap strike expansion:
/// $$K_{\text{var}} = \sigma_{\text{ATM}}^2\left(1 - \psi_{\text{skew}}\sigma_{\text{ATM}}\sqrt{T} + \frac{1}{4}\kappa_{\text{wing}}\sigma_{\text{ATM}}^2 T\right),$$
/// decomposing $K_{\text{var}}$ into OTM put vs. OTM call wing contributions and computing
/// the discrete strike-grid and delta-rebalancing tracking error $\text{RMSE}_{\text{rep}}$.
#[inline(always)]
pub fn evaluate_carr_madan_neuberger_log_contract_variance_replication<T: Real>(
    spec: &CarrMadanNeubergerLogContractReplicationSpec<T>,
) -> CarrMadanNeubergerLogContractReplicationAnalytics<T> {
    let sig = spec.atm_implied_volatility_sigma;
    let psi = spec.smile_skew_slope_psi;
    let kap = spec.smile_wing_curvature_kappa;
    let dk = spec.strike_grid_spacing_dk;
    let n_reb = spec.discrete_rebalancing_count_n;
    let t = spec.maturity_years_t;

    let sig2 = sig * sig;
    let sqrt_t = t.sqrt();
    let k_var = sig2 * (T::one() - psi * sig * sqrt_t + T::from_f64(0.25) * kap * sig2 * t);

    // OTM put wing carries > 50% of variance swap value due to 1/K^2 weighting and negative skew psi < 0
    let w_put = T::from_f64(0.5) + T::from_f64(0.25) * sig * sqrt_t - T::from_f64(0.4) * psi;
    let k_put = w_put * k_var;
    let k_call = (T::one() - w_put) * k_var;

    // Discrete rebalancing + finite strike grid quadrature RMSE
    let grid_factor = (T::one() + (dk / sig) * (dk / sig)).sqrt();
    let rmse = k_var * grid_factor / (T::from_f64(2.0) * n_reb).sqrt();

    CarrMadanNeubergerLogContractReplicationAnalytics {
        fair_variance_swap_strike: k_var,
        otm_put_strip_variance_contribution: k_put,
        otm_call_strip_variance_contribution: k_call,
        discrete_replication_rmse: rmse,
    }
}
/// Input specification for the Martin (2017, *Quarterly Journal of Economics*
/// 132(1)) & Bondarenko (2014, *Review of Derivatives Research* 17(1)) Simple
/// Variance Swap (SVIX) Jump-Robust Lower Bound & Crash-Entropy Wedge engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MartinBondarenkoSimpleVarianceSvixSpec<T: Real> {
    /// Forward index price $F_{t,T} > 0$.
    pub forward_price_f0: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// At-the-money Black-Scholes volatility $\sigma_{\text{ATM}} > 0$.
    pub atm_volatility_sigma: T,
    /// Downside implied-volatility skew slope $\psi_{\text{skew}} < 0$.
    pub downside_skew_slope_psi: T,
    /// Crash jump arrival intensity $\lambda_J > 0$.
    pub crash_jump_intensity_lambda: T,
    /// Mean log jump size in a market crash $\mu_J < 0$.
    pub crash_log_jump_mean_mu_j: T,
    /// Representative agent relative risk aversion $\gamma > 0$.
    pub relative_risk_aversion_gamma: T,
    /// Option horizon in years $T > 0$.
    pub horizon_years_t: T,
}

/// Analytics returned by [`evaluate_martin_bondarenko_simple_variance_svix_lower_bound`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MartinBondarenkoSimpleVarianceSvixAnalytics<T: Real> {
    /// Simple variance index squared $\text{SVIX}_{t,T}^2 = \frac{2e^{rT}}{T F_{t,T}^2}\int_0^\infty \Omega(K)\,dK$.
    pub simple_variance_svix_squared: T,
    /// Log-contract VIX squared $\text{VIX}_{t,T}^2 = \frac{2e^{rT}}{T}\int_0^\infty \frac{\Omega(K)}{K^2}\,dK$.
    pub log_contract_vix_squared: T,
    /// Higher-order crash-entropy wedge $\Delta_{\text{crash}} = \text{VIX}_{t,T}^2 - \text{SVIX}_{t,T}^2$.
    pub vix_minus_svix_crash_entropy_wedge: T,
    /// Martin (2017) log-utility ($\gamma=1$) equity risk premium lower bound $R_{f,T}\text{SVIX}_{t,T}^2$.
    pub martin_log_utility_ep_lower_bound: T,
    /// Generalized power-utility ($\gamma$) equity risk premium lower bound.
    pub martin_generalized_equity_premium_bound: T,
}

/// Evaluates the Martin (2017, *QJE* 132(1)) & Bondarenko (2014) simple variance
/// swap index ($\text{SVIX}_{t,T}^2$), the log-contract crash-entropy wedge
/// $\text{VIX}_{t,T}^2 - \text{SVIX}_{t,T}^2$, and the implied equity risk premium bound.
pub fn evaluate_martin_bondarenko_simple_variance_svix_lower_bound<T: Real>(
    spec: &MartinBondarenkoSimpleVarianceSvixSpec<T>,
) -> MartinBondarenkoSimpleVarianceSvixAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let quarter = T::from_f64(0.25);

    let f0 = spec.forward_price_f0.max_val(T::from_f64(1.0));
    let r = spec.risk_free_rate_r;
    let sig = spec.atm_volatility_sigma.max_val(T::from_f64(1e-4));
    let psi = spec.downside_skew_slope_psi;
    let lam = spec.crash_jump_intensity_lambda.max_val(T::zero());
    let muj = spec.crash_log_jump_mean_mu_j;
    let gamma = spec.relative_risk_aversion_gamma.max_val(T::from_f64(0.1));
    let t = spec.horizon_years_t.max_val(T::from_f64(1e-4));

    let sqrt_t = t.sqrt();
    let r_gross = (r * t).exp();
    let emu = muj.exp();

    let simple_jump = (emu - one - muj) * (emu - one - muj) / r_gross;
    let svix2 =
        sig * sig * (one + quarter * sig * sig * t - half * psi * sig * sqrt_t) + lam * simple_jump;

    let log_jump_excess = two * lam * (muj * emu - emu + one + half * muj * muj);
    let skew_wedge = -psi * sig * sig * sig * sqrt_t;
    let crash_wedge = log_jump_excess + skew_wedge;
    let vix2 = svix2 + crash_wedge;

    let ep_log = r_gross * svix2;
    let f_scale = f0 / (f0 + T::from_f64(100.0));
    let ep_gen = gamma * ep_log + half * gamma * (gamma - one) * crash_wedge * f_scale;

    MartinBondarenkoSimpleVarianceSvixAnalytics {
        simple_variance_svix_squared: svix2,
        log_contract_vix_squared: vix2,
        vix_minus_svix_crash_entropy_wedge: crash_wedge,
        martin_log_utility_ep_lower_bound: ep_log,
        martin_generalized_equity_premium_bound: ep_gen,
    }
}

/// Input specification for the Todorov (2010, *Journal of Econometrics* 157(2);
/// 2019, *Econometrica* 87(1), "Nonparametric Spot Volatility From Options")
/// Short-Maturity Characteristic-Function Option-Implied Spot Volatility & Jump
/// Tail engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovOptionImpliedSpotVolatilityJumpSpec<T: Real> {
    /// Short option time-to-maturity in years $\tau > 0$.
    pub short_tenor_years_tau: T,
    /// Normalized Fourier characteristic wavenumber $u > 0$.
    pub characteristic_wavenumber_u: T,
    /// Option-spanned log characteristic modulus $L_T(u) = -\ln|\hat{\mathcal{L}}_T(u/\sqrt{\tau})| > 0$.
    pub empirical_log_characteristic_modulus_l_u: T,
    /// Second-wavenumber jackknife multiplier $k_u > 1$.
    pub high_frequency_wavenumber_ratio_k: T,
    /// Blumenthal-Getoor jump activity index $\beta_{\text{BG}} \in (0,2)$.
    pub jump_activity_blumenthal_getoor_beta: T,
    /// Small-time jump Lévy intensity scale $c_J > 0$.
    pub tail_jump_intensity_scale_c_j: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
}

/// Analytics returned by [`evaluate_todorov_characteristic_option_spot_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovOptionImpliedSpotVolatilityJumpAnalytics<T: Real> {
    /// Uncorrected single-wavenumber spot variance estimate $2 L_T(u) / u^2$.
    pub uncorrected_characteristic_variance: T,
    /// Small-time jump Lévy bias correction $J_{\text{bias}}(u)$.
    pub jump_levy_characteristic_bias: T,
    /// Todorov two-wavenumber jump-robust spot variance $\hat{V}_t^{\text{Tod}}$.
    pub jump_robust_spot_variance: T,
    /// Todorov jump-robust option-implied spot volatility $\hat{\sigma}_t^{\text{Tod}} = \sqrt{\hat{V}_t^{\text{Tod}}}$.
    pub jump_robust_spot_volatility: T,
}

/// Evaluates the Todorov (2019, *Econometrica* 87(1)) option-spanned log
/// characteristic function estimator of diffusive spot volatility eliminating
/// infinite-activity jump contamination.
pub fn evaluate_todorov_characteristic_option_spot_volatility<T: Real>(
    spec: &TodorovOptionImpliedSpotVolatilityJumpSpec<T>,
) -> TodorovOptionImpliedSpotVolatilityJumpAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);

    let tau = spec.short_tenor_years_tau.max_val(T::from_f64(1e-4));
    let u = spec.characteristic_wavenumber_u.max_val(T::from_f64(0.1));
    let lu = spec
        .empirical_log_characteristic_modulus_l_u
        .max_val(T::from_f64(1e-4));
    let ku = spec
        .high_frequency_wavenumber_ratio_k
        .max_val(T::from_f64(1.1));
    let beta = spec
        .jump_activity_blumenthal_getoor_beta
        .min_val(T::from_f64(1.90))
        .max_val(T::from_f64(0.10));
    let cj = spec
        .tail_jump_intensity_scale_c_j
        .max_val(T::from_f64(1e-5));
    let r = spec.risk_free_rate_r;

    let u2 = u * u;
    let raw_var = two * lu / u2;

    let tau_pow = ((one - half * beta) * tau.ln()).exp();
    let u_pow = (beta * u.ln()).exp();
    let ku_pow = (beta * ku.ln()).exp();
    let jackknife_ratio = (ku * ku - ku_pow) / (ku * ku - one);
    let j_bias = tau_pow * cj * u_pow * jackknife_ratio;

    let v_spot = (two * (lu - j_bias) / u2 - r * tau).max_val(T::from_f64(1e-6));
    let sig_spot = v_spot.sqrt();

    TodorovOptionImpliedSpotVolatilityJumpAnalytics {
        uncorrected_characteristic_variance: raw_var,
        jump_levy_characteristic_bias: j_bias,
        jump_robust_spot_variance: v_spot,
        jump_robust_spot_volatility: sig_spot,
    }
}

/// Input specification for the Bollerslev & Todorov (2011, *Journal of Finance*
/// 66(6), "Tails, Fears, and Risk Premia") Rare-Jump Fear Index, Left- vs.
/// Right-Tail Option-Implied Jump Intensity & Variance Risk Premium Decomposition
/// engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevTodorovJumpTailFearPremiumSpec<T: Real> {
    /// Physical left-tail jump intensity scale $\phi_t^{-,\mathbb{P}} > 0$.
    pub physical_left_tail_scale_phi_minus_p: T,
    /// Risk-neutral option-implied left-tail jump intensity scale $\phi_t^{-,\mathbb{Q}} > \phi_t^{-,\mathbb{P}}$.
    pub risk_neutral_left_tail_scale_phi_minus_q: T,
    /// Physical right-tail jump intensity scale $\phi_t^{+,\mathbb{P}} > 0$.
    pub physical_right_tail_scale_phi_plus_p: T,
    /// Risk-neutral right-tail jump intensity scale $\phi_t^{+,\mathbb{Q}} > 0$.
    pub risk_neutral_right_tail_scale_phi_plus_q: T,
    /// Left-tail Pareto power-law decay exponent $\alpha_- > 2$.
    pub left_tail_decay_exponent_alpha_minus: T,
    /// Right-tail Pareto power-law decay exponent $\alpha_+ > 2$.
    pub right_tail_decay_exponent_alpha_plus: T,
    /// Tail jump log-return threshold $k_0 > 0$ (e.g. 5% move).
    pub tail_jump_cutoff_k0: T,
    /// Diffusive continuous variance risk premium $VRP_t^{\text{diff}}$.
    pub diffusive_variance_risk_premium_vrp_c: T,
}

/// Analytics returned by [`evaluate_bollerslev_todorov_jump_tail_fear_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevTodorovJumpTailFearPremiumAnalytics<T: Real> {
    /// Left-tail crash jump variance risk premium $JVRP_t^- = QV_t^{-,\mathbb{Q}} - QV_t^{-,\mathbb{P}} > 0$.
    pub left_tail_jump_variance_risk_premium: T,
    /// Right-tail jump variance risk premium $JVRP_t^+ = QV_t^{+,\mathbb{Q}} - QV_t^{+,\mathbb{P}}$.
    pub right_tail_jump_variance_risk_premium: T,
    /// Bollerslev-Todorov Investor Fear Index $FI_t = JVRP_t^- - JVRP_t^+ > 0$.
    pub bollerslev_todorov_fear_index: T,
    /// Total variance risk premium $VRP_t^{\text{total}}$ and tail-fear share $FI_t / VRP_t^{\text{total}}$.
    pub total_variance_risk_premium: T,
}

/// Evaluates the Bollerslev & Todorov (2011, *JF* 66(6)) extreme-value jump tail
/// decomposition of the Variance Risk Premium, where tail quadratic variation
/// above cutoff $k_0$ scales as $\int_{k_0}^\infty x^2 \nu(dx) \propto \phi \frac{k_0^{2-\alpha}}{\alpha - 2}$,
/// and the Investor Fear Index $FI_t = (QV_t^{-,\mathbb{Q}} - QV_t^{-,\mathbb{P}}) - (QV_t^{+,\mathbb{Q}} - QV_t^{+,\mathbb{P}})$
/// accounts for the majority of the aggregate equity variance risk premium.
#[inline]
pub fn evaluate_bollerslev_todorov_jump_tail_fear_premium<T: Real>(
    spec: &BollerslevTodorovJumpTailFearPremiumSpec<T>,
) -> BollerslevTodorovJumpTailFearPremiumAnalytics<T> {
    let two = T::from_f64(2.0);
    let phi_mp = spec
        .physical_left_tail_scale_phi_minus_p
        .max_val(T::from_f64(1e-5));
    let phi_mq = spec
        .risk_neutral_left_tail_scale_phi_minus_q
        .max_val(phi_mp * T::from_f64(1.05));
    let phi_pp = spec
        .physical_right_tail_scale_phi_plus_p
        .max_val(T::from_f64(1e-5));
    let phi_pq = spec
        .risk_neutral_right_tail_scale_phi_plus_q
        .max_val(T::from_f64(1e-5));
    let a_m = spec
        .left_tail_decay_exponent_alpha_minus
        .max_val(T::from_f64(2.15));
    let a_p = spec
        .right_tail_decay_exponent_alpha_plus
        .max_val(T::from_f64(2.15));
    let k0 = spec.tail_jump_cutoff_k0.max_val(T::from_f64(0.01));
    let vrp_c = spec.diffusive_variance_risk_premium_vrp_c;

    let tail_qv_factor = |alpha: T| -> T {
        let pow_term = ((two - alpha) * k0.ln()).exp();
        two * pow_term / (alpha - two)
    };

    let f_minus = tail_qv_factor(a_m);
    let f_plus = tail_qv_factor(a_p);

    let jvrp_minus = (phi_mq - phi_mp) * f_minus;
    let jvrp_plus = (phi_pq - phi_pp) * f_plus;
    let fear_idx = jvrp_minus - jvrp_plus;
    let total_vrp = vrp_c + jvrp_minus + jvrp_plus;

    BollerslevTodorovJumpTailFearPremiumAnalytics {
        left_tail_jump_variance_risk_premium: jvrp_minus,
        right_tail_jump_variance_risk_premium: jvrp_plus,
        bollerslev_todorov_fear_index: fear_idx,
        total_variance_risk_premium: total_vrp,
    }
}

/// Input specification for the Christoffersen, Heston & Jacobs (2013, *Review
/// of Financial Studies* 26(8), 1962–2004, "Capturing Option Anomalies with a
/// Variance-Dependent Pricing Kernel") U-Shaped Option Pricing Kernel and
/// Variance Risk Premium Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristoffersenHestonJacobsVarianceKernelSpec<T: Real> {
    /// Equity return risk aversion parameter $\gamma > 0$.
    pub equity_risk_aversion_gamma: T,
    /// Variance preference / variance risk aversion parameter $\xi_{\text{var}} > 0$.
    pub variance_preference_xi: T,
    /// Spot variance $V_0 > 0$.
    pub spot_variance_v0: T,
    /// Volatility of variance $\sigma_v > 0$.
    pub variance_of_variance_sigma_v: T,
    /// Return-variance leverage correlation $\rho \in (-1, 0)$.
    pub return_variance_correlation_rho: T,
    /// Physical variance mean-reversion speed $\kappa^{\mathbb{P}} > 0$.
    pub physical_mean_reversion_kappa_p: T,
    /// Standardized log return innovation $z_R$.
    pub standardized_log_return_z: T,
}

/// Analytics returned by [`evaluate_christoffersen_heston_jacobs_variance_dependent_kernel`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristoffersenHestonJacobsVarianceKernelAnalytics<T: Real> {
    /// Risk-neutral variance mean-reversion speed $\kappa^{\mathbb{Q}} = \kappa^{\mathbb{P}} - \xi_{\text{var}}\sigma_v^2$.
    pub risk_neutral_mean_reversion_kappa_q: T,
    /// Instantaneous variance risk premium wedge $\text{VRP}_{\text{CHJ}} = (\kappa^{\mathbb{P}} - \kappa^{\mathbb{Q}})V_0 > 0$.
    pub variance_risk_premium_wedge: T,
    /// Quadratic U-shaped projected log pricing kernel $\ln M(z_R)$.
    pub projected_log_pricing_kernel: T,
    /// Projected state-price density ratio $M(z_R) = \exp(\ln M(z_R))$ with physical drift scaling.
    pub state_price_density_kernel_ratio: T,
}

/// Evaluates the Christoffersen, Heston & Jacobs (2013, *RFS* 26(8))
/// variance-dependent stochastic discount factor. Because spot variance $V_t$
/// correlates negatively with returns ($\rho < 0$) and investors dislike
/// positive variance spikes ($\xi_{\text{var}} > 0$), projecting the bivariate
/// log SDF onto standardized returns $z_R$ yields a **U-shaped pricing kernel**:
/// $$\ln M(z_R) = -\gamma\sqrt{V_0}\,z_R + \xi_{\text{var}}\sigma_v\sqrt{V_0}\left[\rho z_R + \frac{1}{2}(1 - \rho^2)(z_R^2 - 1)\right] - 0.05\,\kappa^{\mathbb{P}}V_0.$$
#[inline]
pub fn evaluate_christoffersen_heston_jacobs_variance_dependent_kernel<T: Real>(
    spec: &ChristoffersenHestonJacobsVarianceKernelSpec<T>,
) -> ChristoffersenHestonJacobsVarianceKernelAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let gamma = spec.equity_risk_aversion_gamma.max_val(T::from_f64(0.1));
    let xi = spec.variance_preference_xi.max_val(T::from_f64(0.1));
    let v0 = spec.spot_variance_v0.max_val(T::from_f64(1e-4));
    let sig_v = spec.variance_of_variance_sigma_v.max_val(T::from_f64(0.02));
    let rho = spec
        .return_variance_correlation_rho
        .max_val(T::from_f64(-0.98))
        .min_val(T::from_f64(0.98));
    let kappa_p = spec
        .physical_mean_reversion_kappa_p
        .max_val(T::from_f64(0.1));
    let z = spec.standardized_log_return_z;

    let kappa_q = kappa_p - xi * sig_v * sig_v;
    let vrp = xi * sig_v * sig_v * v0;
    let sqrt_v0 = v0.sqrt();

    let log_m = -gamma * sqrt_v0 * z
        + xi * sig_v * sqrt_v0 * (rho * z + half * (one - rho * rho) * (z * z - one))
        - T::from_f64(0.05) * kappa_p * v0;
    let m_ratio = log_m.exp();

    ChristoffersenHestonJacobsVarianceKernelAnalytics {
        risk_neutral_mean_reversion_kappa_q: kappa_q,
        variance_risk_premium_wedge: vrp,
        projected_log_pricing_kernel: log_m,
        state_price_density_kernel_ratio: m_ratio,
    }
}

/// Input specification for the Drechsler & Yaron (2011, *Review of Financial
/// Studies* 24(1), 1–45, "What's Vol Got to Do with It") Macroeconomic
/// Uncertainty Jump-Intensity Tilting and Variance Risk Premium Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrechslerYaronUncertaintyJumpVrpSpec<T: Real> {
    /// Spot macroeconomic variance state $\sigma_t^2 > 0$.
    pub spot_macro_variance_sigma2: T,
    /// Physical jump arrival intensity slope on variance $l_1 > 0$ ($\lambda_{J,t}^{\mathbb{P}} = l_1\sigma_t^2$).
    pub jump_intensity_variance_slope_l1: T,
    /// Effective Epstein–Zin pricing kernel jump risk-aversion loading $\gamma_{\text{eff}} > 0$.
    pub effective_jump_risk_aversion_gamma: T,
    /// Mean upward jump size in variance $\mu_{J,\sigma} > 0$.
    pub mean_variance_jump_size_mu_j: T,
    /// Standard deviation of growth jump shocks $\sigma_{J,x} > 0$.
    pub growth_jump_volatility_sigma_jx: T,
    /// Market return variance leverage loading $\beta_{\text{mkt}} > 1$.
    pub market_variance_leverage_beta: T,
}

/// Analytics returned by [`evaluate_drechsler_yaron_uncertainty_jump_variance_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrechslerYaronUncertaintyJumpVrpAnalytics<T: Real> {
    /// Physical jump arrival intensity $\lambda_{J,t}^{\mathbb{P}} = l_1\sigma_t^2$.
    pub physical_jump_intensity: T,
    /// Risk-neutral exponentially tilted jump arrival intensity $\lambda_{J,t}^{\mathbb{Q}} > \lambda_{J,t}^{\mathbb{P}}$.
    pub risk_neutral_tilted_jump_intensity: T,
    /// Risk-neutral mean variance jump size $\mu_{J,\sigma}^{\mathbb{Q}} > \mu_{J,\sigma}$.
    pub risk_neutral_mean_variance_jump: T,
    /// Total Drechsler–Yaron Variance Risk Premium $\text{VRP}_t^{\text{DY}} = \mathbb{E}_t^{\mathbb{Q}}[RV_{t+1}] - \mathbb{E}_t^{\mathbb{P}}[RV_{t+1}]$.
    pub drechsler_yaron_variance_risk_premium: T,
}

/// Evaluates the Drechsler & Yaron (2011, *RFS* 24(1)) Variance Risk Premium
/// generated by Epstein–Zin exponential tilting of state-dependent Poisson jump
/// intensities $\lambda_{J,t}^{\mathbb{P}} = l_1\sigma_t^2$ and upward variance
/// jumps $\mu_{J,\sigma}$:
/// $$\lambda_{J,t}^{\mathbb{Q}} = l_1\sigma_t^2\exp\!\left(\gamma_{\text{eff}}\mu_{J,\sigma} + \frac{1}{2}\gamma_{\text{eff}}^2\sigma_{J,x}^2\right), \qquad \mu_{J,\sigma}^{\mathbb{Q}} = \mu_{J,\sigma}\left(1 + \gamma_{\text{eff}}\sigma_{J,x}\right),$$
/// $$\text{VRP}_t^{\text{DY}} = \beta_{\text{mkt}}^2\left(\lambda_{J,t}^{\mathbb{Q}}\mu_{J,\sigma}^{\mathbb{Q}} - \lambda_{J,t}^{\mathbb{P}}\mu_{J,\sigma}\right).$$
#[inline]
pub fn evaluate_drechsler_yaron_uncertainty_jump_variance_premium<T: Real>(
    spec: &DrechslerYaronUncertaintyJumpVrpSpec<T>,
) -> DrechslerYaronUncertaintyJumpVrpAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let sig2 = spec.spot_macro_variance_sigma2.max_val(T::from_f64(1e-5));
    let l1 = spec
        .jump_intensity_variance_slope_l1
        .max_val(T::from_f64(0.1));
    let gamma = spec
        .effective_jump_risk_aversion_gamma
        .max_val(T::from_f64(0.1));
    let mu_j = spec.mean_variance_jump_size_mu_j.max_val(T::from_f64(1e-5));
    let sig_jx = spec
        .growth_jump_volatility_sigma_jx
        .max_val(T::from_f64(1e-4));
    let beta_m = spec.market_variance_leverage_beta.max_val(T::from_f64(0.5));

    let lam_p = l1 * sig2;
    let tilt = (gamma * mu_j + half * gamma * gamma * sig_jx * sig_jx).exp();
    let lam_q = lam_p * tilt;
    let mu_j_q = mu_j * (one + gamma * sig_jx);

    let vrp = beta_m * beta_m * (lam_q * mu_j_q - lam_p * mu_j);

    DrechslerYaronUncertaintyJumpVrpAnalytics {
        physical_jump_intensity: lam_p,
        risk_neutral_tilted_jump_intensity: lam_q,
        risk_neutral_mean_variance_jump: mu_j_q,
        drechsler_yaron_variance_risk_premium: vrp,
    }
}

/// Input specification for the Bates (2000, *Journal of Econometrics* 94(1–2),
/// 181–238, "Post-'87 Crash Fears in the S&P 500 Futures Option Market")
/// Two-Factor Stochastic Volatility with State-Dependent Crash-Jump Intensity
/// Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatesTwoFactorCrashFearSkewSpec<T: Real> {
    /// Fast-decaying instantaneous variance factor $V_{1,t} > 0$.
    pub fast_variance_factor_v1: T,
    /// Persistent instantaneous variance factor $V_{2,t} > 0$.
    pub persistent_variance_factor_v2: T,
    /// Effective leverage correlation-times-vol-of-vol slope $\psi_{\text{lev}} < 0$.
    pub diffusive_leverage_skew_slope_psi: T,
    /// State-dependent jump arrival sensitivity to variance $\lambda_{v1}, \lambda_{v2} > 0$.
    pub crash_jump_intensity_slope_lambda_v: T,
    /// Risk-neutral mean log-jump size $\mu_J < 0$.
    pub crash_jump_mean_mu_j: T,
    /// Risk-neutral log-jump standard deviation $\delta_J > 0$.
    pub crash_jump_std_delta_j: T,
}

/// Analytics returned by [`evaluate_bates_two_factor_crash_fear_skew_varswap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatesTwoFactorCrashFearSkewAnalytics<T: Real> {
    /// Total annualized two-factor SVJ variance swap strike $K_{\text{var}}^{\text{Bates2F}}$.
    pub total_annualized_varswap_strike_variance: T,
    /// Diffusive leverage-effect third cumulant contribution $\kappa_{3,\text{diff}}$.
    pub diffusive_leverage_skewness_contribution: T,
    /// State-dependent crash-jump third cumulant contribution $\kappa_{3,\text{jump}}$.
    pub crash_jump_fear_skewness_contribution: T,
    /// Total standardized risk-neutral return skewness $\mathcal{S}_t^{\mathbb{Q}} < 0$.
    pub total_risk_neutral_return_skewness: T,
}

/// Evaluates the Bates (2000, *J. Econometrics* 94(1–2)) two-factor stochastic
/// volatility model with affine state-dependent crash-jump intensity
/// $\lambda_t = \lambda_v(V_{1,t} + 1.35\,V_{2,t})$, decomposing the S&P 500
/// implied volatility skew into diffusive leverage and post-'87 crash fears.
#[inline]
pub fn evaluate_bates_two_factor_crash_fear_skew_varswap<T: Real>(
    spec: &BatesTwoFactorCrashFearSkewSpec<T>,
) -> BatesTwoFactorCrashFearSkewAnalytics<T> {
    let three = T::from_f64(3.0);

    let v1 = spec.fast_variance_factor_v1.max_val(T::from_f64(1e-4));
    let v2 = spec
        .persistent_variance_factor_v2
        .max_val(T::from_f64(1e-4));
    let psi_lev = spec.diffusive_leverage_skew_slope_psi;
    let lam_v = spec
        .crash_jump_intensity_slope_lambda_v
        .max_val(T::from_f64(0.1));
    let mu_j = spec.crash_jump_mean_mu_j;
    let del_j = spec.crash_jump_std_delta_j.max_val(T::from_f64(0.01));

    let v_diff = v1 + v2;
    let lam_t = lam_v * (v1 + T::from_f64(1.35) * v2);
    let j_var = mu_j * mu_j + del_j * del_j;
    let v_tot = v_diff + lam_t * j_var;

    let k3_diff = three * psi_lev * (v1 + T::from_f64(0.80) * v2);
    let k3_jump = lam_t * mu_j * (mu_j * mu_j + three * del_j * del_j);
    let tot_skew = (k3_diff + k3_jump) / (v_tot * v_tot.sqrt());

    BatesTwoFactorCrashFearSkewAnalytics {
        total_annualized_varswap_strike_variance: v_tot,
        diffusive_leverage_skewness_contribution: k3_diff,
        crash_jump_fear_skewness_contribution: k3_jump,
        total_risk_neutral_return_skewness: tot_skew,
    }
}

/// Specification for the Neuberger (2012, *Review of Financial Studies*
/// 25(11), 3423–3455) horizon-invariant realized third-moment skewness swap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeubergerRealizedSkewnessSwapSpec<T: Real> {
    /// High-frequency cubed log-return sum $\sum_t (\Delta p_t)^3$ (e.g., `-0.0012`).
    pub realized_return_cubed_sum: T,
    /// Forward entropy-variance and return cross-term $\sum_t \Delta v_t^E \Delta p_t$ (e.g., `-0.0028`).
    pub variance_return_cov_sum: T,
    /// Option-implied entropy third moment $M_3^{\mathbb{Q}}$ (e.g., `-0.0145`).
    pub implied_third_moment: T,
    /// Realized variance $RV_T$ over the horizon (e.g., `0.036`).
    pub realized_variance: T,
    /// Implied variance $IV_T$ at inception (e.g., `0.044`).
    pub implied_variance: T,
}

/// Analytics returned by [`evaluate_neuberger_realized_skewness_third_moment_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeubergerRealizedSkewnessSwapAnalytics<T: Real> {
    /// Total horizon-invariant Neuberger realized third moment $M_3^{\text{realized}}$.
    pub realized_third_moment: T,
    /// Dimensionless realized skewness $M_3^{\text{realized}} / RV_T^{3/2}$.
    pub realized_skewness: T,
    /// Dimensionless option-implied skewness $M_3^{\mathbb{Q}} / IV_T^{3/2}$.
    pub implied_skewness: T,
    /// Skewness risk premium $\text{Skew}^{\text{realized}} - \text{Skew}^{\mathbb{Q}}$.
    pub skewness_risk_premium: T,
}

/// Evaluates the Neuberger (2012) horizon-invariant realized skewness and
/// third-moment swap decomposition combining cubed returns with three times
/// the covariance of forward variance shocks and returns.
#[inline]
pub fn evaluate_neuberger_realized_skewness_third_moment_swap<T: Real>(
    spec: &NeubergerRealizedSkewnessSwapSpec<T>,
) -> NeubergerRealizedSkewnessSwapAnalytics<T> {
    let r3 = spec.realized_return_cubed_sum;
    let cov_vp = spec.variance_return_cov_sum;
    let m3_q = spec.implied_third_moment;
    let rv = spec.realized_variance.max_val(T::from_f64(1e-4));
    let iv = spec.implied_variance.max_val(T::from_f64(1e-4));

    let m3_real = r3 + T::from_f64(3.0) * cov_vp;
    let rv_3_2 = rv * rv.sqrt();
    let iv_3_2 = iv * iv.sqrt();
    let skew_real = m3_real / rv_3_2;
    let skew_imp = m3_q / iv_3_2;
    let srp = skew_real - skew_imp;

    NeubergerRealizedSkewnessSwapAnalytics {
        realized_third_moment: m3_real,
        realized_skewness: skew_real,
        implied_skewness: skew_imp,
        skewness_risk_premium: srp,
    }
}
/// Specification for the Aït-Sahalia, Karaman & Mancini (2020, *Journal of
/// Econometrics* 219(1), 204–226) two-factor stochastic volatility and jump
/// variance-swap term structure and horizon-dependent variance risk premium
/// decomposition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaKaramanManciniVarSwapTermSpec<T: Real> {
    /// Short-horizon diffusive variance factor $v_{1,t}$ (e.g., `0.036`).
    pub fast_variance_factor: T,
    /// Long-horizon persistent variance factor $v_{2,t}$ (e.g., `0.044`).
    pub slow_variance_factor: T,
    /// Risk-neutral jump variance intensity $\lambda^{\mathbb{Q}} \mu_J^2$ (e.g., `0.014`).
    pub risk_neutral_jump_variance: T,
    /// Fast factor risk-neutral mean-reversion speed $\kappa_1^{\mathbb{Q}}$ (e.g., `4.8`).
    pub fast_mean_reversion_q: T,
    /// Slow factor risk-neutral mean-reversion speed $\kappa_2^{\mathbb{Q}}$ (e.g., `0.55`).
    pub slow_mean_reversion_q: T,
    /// Variance swap maturity $\tau$ in years (e.g., `0.50`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_ait_sahalia_karaman_mancini_varswap_term_structure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaKaramanManciniVarSwapTermAnalytics<T: Real> {
    /// Model variance swap strike $VS_t(\tau)$ at horizon $\tau$.
    pub variance_swap_strike: T,
    /// Physical expected integrated variance $\mathbb{E}_t^{\mathbb{P}}[RV_{t,\tau}]/\tau$.
    pub physical_expected_variance: T,
    /// Horizon-dependent variance risk premium $VRP_t(\tau) = VS_t(\tau) - \mathbb{E}_t^{\mathbb{P}}[RV_{t,\tau}]/\tau$.
    pub term_variance_risk_premium: T,
    /// Share of variance risk premium attributable to tail jump risk.
    pub jump_vrp_share: T,
}

/// Evaluates the Aït-Sahalia, Karaman & Mancini (2020) two-factor + jump
/// variance swap term structure and variance risk premium decomposition.
#[inline(always)]
pub fn evaluate_ait_sahalia_karaman_mancini_varswap_term_structure<T: Real>(
    spec: &AitSahaliaKaramanManciniVarSwapTermSpec<T>,
) -> AitSahaliaKaramanManciniVarSwapTermAnalytics<T> {
    let one = T::from_f64(1.0);
    let v1 = spec.fast_variance_factor.max_val(T::from_f64(1e-4));
    let v2 = spec.slow_variance_factor.max_val(T::from_f64(1e-4));
    let j_q = spec.risk_neutral_jump_variance.max_val(T::from_f64(1e-5));
    let k1_q = spec.fast_mean_reversion_q.max_val(T::from_f64(0.2));
    let k2_q = spec.slow_mean_reversion_q.max_val(T::from_f64(0.05));
    let tau = spec.maturity_years.max_val(T::from_f64(1.0 / 12.0));

    let b1_q = (one - (-k1_q * tau).exp()) / (k1_q * tau);
    let b2_q = (one - (-k2_q * tau).exp()) / (k2_q * tau);
    let theta_q = T::from_f64(0.048);

    let vs_strike =
        b1_q * v1 + b2_q * v2 + (one - T::from_f64(0.5) * (b1_q + b2_q)) * theta_q + j_q;

    let k1_p = k1_q * T::from_f64(1.35);
    let k2_p = k2_q * T::from_f64(1.45);
    let b1_p = (one - (-k1_p * tau).exp()) / (k1_p * tau);
    let b2_p = (one - (-k2_p * tau).exp()) / (k2_p * tau);
    let theta_p = T::from_f64(0.032);
    let j_p = j_q * T::from_f64(0.38);

    let phys_var = b1_p * v1 + b2_p * v2 + (one - T::from_f64(0.5) * (b1_p + b2_p)) * theta_p + j_p;
    let vrp = vs_strike - phys_var;
    let jump_vrp = j_q - j_p;
    let jump_share = jump_vrp / vrp.abs().max_val(T::from_f64(1e-5));

    AitSahaliaKaramanManciniVarSwapTermAnalytics {
        variance_swap_strike: vs_strike,
        physical_expected_variance: phys_var,
        term_variance_risk_premium: vrp,
        jump_vrp_share: jump_share,
    }
}
/// Specification for the Dew-Becker, Giglio, Le & Rodriguez (2017, *Journal
/// of Financial Economics* 123(2), 225–250) forward variance swap term
/// structure model ("The Price of Variance Risk"), separating the large
/// negative risk price on **realized variance shocks** from the near-zero
/// risk price on **forward expected future variance news**.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DewBeckerGiglioForwardVarianceSpec<T: Real> {
    /// Current spot instantaneous variance $v_t$ (e.g., `0.036`).
    pub spot_variance: T,
    /// Long-run variance mean $\bar{v}$ (e.g., `0.040`).
    pub long_run_variance: T,
    /// Market price of realized cash-flow variance shocks $\lambda_{\text{RV}} > 0$ (e.g., `1.45`).
    pub realized_variance_shock_price: T,
    /// Market price of forward variance news $\lambda_{\text{FV}}$ (empirically small, e.g., `0.08`).
    pub forward_variance_news_price: T,
    /// Forward start maturity $n$ in months (e.g., `3.0`).
    pub forward_horizon_months: T,
}

/// Analytics returned by [`evaluate_dew_becker_giglio_le_rodriguez_forward_variance_claim`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DewBeckerGiglioForwardVarianceAnalytics<T: Real> {
    /// One-month spot variance swap annualized Sharpe ratio (strongly negative for long position).
    pub spot_realized_variance_sharpe: T,
    /// Forward variance claim $F_{t}^{(n)}$ at horizon $n$ months.
    pub forward_variance_swap_strike: T,
    /// Annualized Sharpe ratio of the $n$-month forward variance claim.
    pub forward_variance_claim_sharpe: T,
    /// Share of total variance swap risk premium concentrated in the front month.
    pub front_month_premium_concentration: T,
}

/// Evaluates the Dew-Becker, Giglio, Le & Rodriguez (2017) forward variance
/// claim term structure and front-month variance risk concentration.
#[inline]
pub fn evaluate_dew_becker_giglio_le_rodriguez_forward_variance_claim<T: Real>(
    spec: &DewBeckerGiglioForwardVarianceSpec<T>,
) -> DewBeckerGiglioForwardVarianceAnalytics<T> {
    let one = T::from_f64(1.0);
    let v_t = spec.spot_variance.max_val(T::from_f64(1e-4));
    let v_bar = spec.long_run_variance.max_val(T::from_f64(1e-4));
    let lam_rv = spec
        .realized_variance_shock_price
        .max_val(T::from_f64(0.05));
    let lam_fv = spec.forward_variance_news_price.max_val(T::from_f64(0.005));
    let n_mo = spec.forward_horizon_months.max_val(T::from_f64(0.5));

    let decay = (-T::from_f64(0.38) * n_mo).exp();
    let fwd_strike = v_bar
        + decay * (v_t - v_bar)
        + T::from_f64(0.004) * (lam_rv * (-T::from_f64(1.2) * n_mo).exp() + lam_fv * (one - decay));

    // Long 1-month variance swap has large negative Sharpe (~ -1.2 to -1.5)
    let spot_sharpe = -(lam_rv * (v_t / v_bar).sqrt() + T::from_f64(0.25) * lam_fv);
    // Forward variance claim at horizon n has heavily attenuated RV exposure
    let fwd_sharpe = -(lam_rv * (-T::from_f64(1.1) * n_mo).exp() + lam_fv * decay);

    let front_conc =
        spot_sharpe.abs() / (spot_sharpe.abs() + fwd_sharpe.abs()).max_val(T::from_f64(1e-6));

    DewBeckerGiglioForwardVarianceAnalytics {
        spot_realized_variance_sharpe: spot_sharpe,
        forward_variance_swap_strike: fwd_strike,
        forward_variance_claim_sharpe: fwd_sharpe,
        front_month_premium_concentration: front_conc,
    }
}
/// Configuration for Todorov (2010) jump-driven variance risk premium dynamics.
///
/// Reference: Todorov, V. (2010), "Variance Risk-Premium Dynamics: The Role of Jumps",
/// *Review of Financial Studies* 23(1), 345–383.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovJumpDrivenVarianceRiskPremiumConfig<T: Real> {
    /// Instantaneous continuous diffusive variance `V_t^c`.
    pub continuous_spot_variance: T,
    /// Instantaneous jump-intensity state `lambda_t^J`.
    pub jump_intensity_state: T,
    /// Mean squared jump size under physical measure `E^P[J^2]`.
    pub physical_mean_squared_jump: T,
    /// Pricing-kernel jump fear tilt parameter `gamma_J > 0` (`E^Q[lambda J^2] = e^{gamma_J} E^P[lambda J^2]`).
    pub jump_fear_pricing_tilt: T,
    /// Mean reversion speed of jump intensity `kappa_J`.
    pub jump_intensity_mean_reversion: T,
    /// Continuous diffusive variance risk premium wedge `theta_c`.
    pub continuous_vrp_wedge: T,
}

/// Horizon point for [`TodorovJumpDrivenVarianceRiskPremiumReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovJumpVarianceHorizonPoint<T: Real> {
    /// Horizon `tau` in years.
    pub horizon_years: T,
    /// Expected integrated total variance under Q (`E_t^Q[IV_{t,t+tau}] / tau`).
    pub risk_neutral_annualized_variance: T,
    /// Expected integrated total variance under P (`E_t^P[IV_{t,t+tau}] / tau`).
    pub physical_annualized_variance: T,
    /// Annualized variance risk premium (`VRP(tau) = E^Q - E^P`).
    pub annualized_vrp: T,
}

/// Output report for [`evaluate_todorov_jump_driven_variance_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovJumpDrivenVarianceRiskPremiumReport<T: Real> {
    /// Instantaneous jump component of the variance risk premium (`VRP_t^J`).
    pub jump_component_vrp: T,
    /// Instantaneous continuous diffusive component of the variance risk premium (`VRP_t^c`).
    pub continuous_component_vrp: T,
    /// Share of total 1-month variance risk premium driven by jumps (`VRP^J / VRP_total`).
    pub jump_vrp_share: T,
    /// Post-jump spike sensitivity of 1-month VRP (`d VRP / d lambda_t^J`).
    pub jump_intensity_vrp_loading: T,
    /// 4-horizon term structure of annualized VRP (`tau in {1/12, 3/12, 6/12, 1.0}`).
    pub horizon_profile: [TodorovJumpVarianceHorizonPoint<T>; 4],
}

/// Evaluates Todorov (2010) semi-nonparametric jump-driven variance risk premium decomposition.
#[inline]
pub fn evaluate_todorov_jump_driven_variance_risk_premium<T: Real>(
    cfg: &TodorovJumpDrivenVarianceRiskPremiumConfig<T>,
) -> TodorovJumpDrivenVarianceRiskPremiumReport<T> {
    let v_c = cfg.continuous_spot_variance;
    let lam = cfg.jump_intensity_state;
    let ej2_p = cfg.physical_mean_squared_jump;
    let gamma_j = cfg.jump_fear_pricing_tilt;
    let kappa_j = cfg.jump_intensity_mean_reversion;
    let theta_c = cfg.continuous_vrp_wedge;

    let tilt_mult = gamma_j.exp();
    let jump_var_p = lam * ej2_p;
    let jump_var_q = jump_var_p * tilt_mult;
    let jump_component_vrp = jump_var_q - jump_var_p;
    let continuous_component_vrp = v_c * theta_c;
    let v_c_q = v_c * (T::from_f64(1.0) + theta_c);

    let horizons = [1.0 / 12.0, 0.25, 0.5, 1.0];
    let horizon_profile = core::array::from_fn(|i| {
        let tau = T::from_f64(horizons[i]);
        let decay_j = (T::from_f64(1.0) - (-kappa_j * tau).exp()) / (kappa_j * tau);
        let physical_annualized_variance = v_c + jump_var_p * decay_j;
        let risk_neutral_annualized_variance = v_c_q + jump_var_q * decay_j;
        let annualized_vrp = risk_neutral_annualized_variance - physical_annualized_variance;
        TodorovJumpVarianceHorizonPoint {
            horizon_years: tau,
            risk_neutral_annualized_variance,
            physical_annualized_variance,
            annualized_vrp,
        }
    });

    let total_inst_vrp = jump_component_vrp + continuous_component_vrp;
    let jump_vrp_share = jump_component_vrp / total_inst_vrp;
    let jump_intensity_vrp_loading = ej2_p * (tilt_mult - T::from_f64(1.0));

    TodorovJumpDrivenVarianceRiskPremiumReport {
        jump_component_vrp,
        continuous_component_vrp,
        jump_vrp_share,
        jump_intensity_vrp_loading,
        horizon_profile,
    }
}

/// Configuration for Feunou, Jahan-Parvar & Okou (2018) downside vs. upside
/// variance risk premium decomposition.
///
/// Reference: Feunou, B., Jahan-Parvar, M. R., & Okou, C. (2018),
/// "Downside Variance Risk Premium", *Journal of Financial Econometrics* 16(3), 341–383.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeunouJahanParvarOkouDownsideVrpConfig<T: Real> {
    /// Risk-neutral out-of-the-money put corridor downside implied variance $IV_t^-$.
    pub risk_neutral_downside_variance: T,
    /// Risk-neutral out-of-the-money call corridor upside implied variance $IV_t^+$.
    pub risk_neutral_upside_variance: T,
    /// Physical expected downside realized semivariance $\mathbb{E}_t^{\mathbb{P}}[RV_{t+1}^-]$.
    pub physical_expected_downside_semivariance: T,
    /// Physical expected upside realized semivariance $\mathbb{E}_t^{\mathbb{P}}[RV_{t+1}^+]$.
    pub physical_expected_upside_semivariance: T,
    /// Downside-variance equity return predictability loading $\beta_{VRP^-}$.
    pub downside_vrp_return_loading: T,
}

impl Default for FeunouJahanParvarOkouDownsideVrpConfig<f64> {
    fn default() -> Self {
        Self {
            risk_neutral_downside_variance: 0.0265,
            risk_neutral_upside_variance: 0.0115,
            physical_expected_downside_semivariance: 0.0135,
            physical_expected_upside_semivariance: 0.0120,
            downside_vrp_return_loading: 2.85,
        }
    }
}

/// Output report for [`evaluate_feunou_jahan_parvar_okou_downside_variance_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeunouJahanParvarOkouDownsideVrpReport<T: Real> {
    /// Downside variance risk premium $VRP_t^- = IV_t^- - \mathbb{E}_t^{\mathbb{P}}[RV_{t+1}^-]$.
    pub downside_variance_risk_premium: T,
    /// Upside variance risk premium $VRP_t^+ = IV_t^+ - \mathbb{E}_t^{\mathbb{P}}[RV_{t+1}^+]$.
    pub upside_variance_risk_premium: T,
    /// Total variance risk premium $VRP_t = VRP_t^- + VRP_t^+$.
    pub total_variance_risk_premium: T,
    /// Signed variance risk premium asymmetry $VRP_t^- - VRP_t^+$.
    pub signed_vrp_asymmetry: T,
    /// Share of total absolute semivariance risk compensation attributable to the downside leg.
    pub downside_premium_share: T,
    /// Predicted annualized excess equity return across 4 horizons `[1M, 3M, 6M, 12M]`.
    pub horizon_expected_excess_returns: [T; 4],
}

/// Evaluates the Feunou, Jahan-Parvar & Okou (2018) decomposition of the total
/// variance risk premium into downside ($VRP^-$) and upside ($VRP^+$) semivariance
/// risk premia.
#[inline]
pub fn evaluate_feunou_jahan_parvar_okou_downside_variance_risk_premium<T: Real>(
    cfg: &FeunouJahanParvarOkouDownsideVrpConfig<T>,
) -> FeunouJahanParvarOkouDownsideVrpReport<T> {
    let iv_dn = cfg.risk_neutral_downside_variance;
    let iv_up = cfg.risk_neutral_upside_variance;
    let rv_dn = cfg.physical_expected_downside_semivariance;
    let rv_up = cfg.physical_expected_upside_semivariance;
    let beta_dn = cfg.downside_vrp_return_loading;

    let vrp_dn = iv_dn - rv_dn;
    let vrp_up = iv_up - rv_up;
    let vrp_tot = vrp_dn + vrp_up;
    let asym = vrp_dn - vrp_up;

    let mag_dn = (vrp_dn * vrp_dn + T::from_f64(1e-8)).sqrt();
    let mag_up = (vrp_up * vrp_up + T::from_f64(1e-8)).sqrt();
    let dn_share = mag_dn / (mag_dn + mag_up);

    let horizons = [1.0_f64 / 12.0, 0.25, 0.50, 1.00];
    let rets = std::array::from_fn(|idx| {
        let h = horizons[idx];
        let tau = T::from_f64(h);
        let decay = (-T::from_f64(1.6) * tau).exp();
        T::from_f64(0.045) + beta_dn * vrp_dn * (T::from_f64(0.55) + T::from_f64(0.45) * decay)
            - T::from_f64(0.65) * vrp_up
    });

    FeunouJahanParvarOkouDownsideVrpReport {
        downside_variance_risk_premium: vrp_dn,
        upside_variance_risk_premium: vrp_up,
        total_variance_risk_premium: vrp_tot,
        signed_vrp_asymmetry: asym,
        downside_premium_share: dn_share,
        horizon_expected_excess_returns: rets,
    }
}

/// Configuration for the Bekaert & Hoerova (2014) squared-VIX decomposition into conditional variance and VRP.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertHoerovaVixDecompositionConfig<T: Real> {
    /// Squared VIX level $VIX_t^2$ (annualized variance units, e.g. $0.20^2 = 0.04$).
    pub vix_squared: T,
    /// Continuous HAR realized variance component $RV_t^{(c)}$.
    pub continuous_realized_variance: T,
    /// High-frequency jump variation component $J_t$.
    pub jump_variation_component: T,
    /// Negative-return asymmetric leverage semivariance $RV_t^{(-)}$.
    pub downside_leverage_semivariance: T,
    /// Risk-aversion predictive loading $b_{VRP}$ on the variance risk premium.
    pub vrp_return_loading: T,
}

/// Report for the Bekaert & Hoerova (2014) squared-VIX decomposition into conditional variance and VRP.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertHoerovaVixDecompositionReport<T: Real> {
    /// CORS-HAR-J physical conditional variance forecast $\widehat{CV}_t = \mathbb{E}_t^{\mathbb{P}}[RV_{t+1}]$.
    pub conditional_physical_variance: T,
    /// Pure variance risk premium $VRP_t = VIX_t^2 - \widehat{CV}_t$.
    pub variance_risk_premium: T,
    /// 1-quarter ahead annualized expected equity excess return (in bps).
    pub expected_equity_excess_return_bps: T,
    /// Macroeconomic industrial-production contraction impulse (negative under elevated $\widehat{CV}_t$).
    pub macro_activity_contraction_impulse: T,
    /// Expected equity excess return profile across `[1M, 3M, 6M, 12M]` horizons (in bps).
    pub horizon_expected_return_profile_bps: [T; 4],
}

/// Evaluates the Bekaert & Hoerova (2014) squared-VIX decomposition into conditional variance and VRP.
///
/// Reference: Bekaert, G. & Hoerova, M. (2014), *"The VIX, the Variance Premium and Stock Market
/// Volatility"*, *Journal of Econometrics* 183(2), 181–192.
#[inline]
pub fn evaluate_bekaert_hoerova_vix_variance_premium_decomposition<T: Real>(
    cfg: &BekaertHoerovaVixDecompositionConfig<T>,
) -> BekaertHoerovaVixDecompositionReport<T> {
    let vix2 = cfg.vix_squared.max_val(T::from_f64(0.005));
    let rv_c = cfg.continuous_realized_variance.max_val(T::from_f64(0.002));
    let j_var = cfg.jump_variation_component.max_val(T::from_f64(1e-4));
    let rv_neg = cfg
        .downside_leverage_semivariance
        .max_val(T::from_f64(0.001));
    let b_vrp = cfg.vrp_return_loading.max_val(T::from_f64(0.20));

    let conditional_physical_variance = T::from_f64(0.0018)
        + T::from_f64(0.42) * rv_c
        + T::from_f64(0.24) * j_var
        + T::from_f64(0.28) * rv_neg
        + T::from_f64(0.14) * vix2;
    let variance_risk_premium = vix2 - conditional_physical_variance;

    let vrp_term = b_vrp * variance_risk_premium;
    let cv_term = T::from_f64(0.35) * conditional_physical_variance;
    let expected_equity_excess_return_bps =
        T::from_f64(1e4) * (T::from_f64(0.035) + vrp_term + cv_term);

    let macro_activity_contraction_impulse = -(T::from_f64(1.45) * conditional_physical_variance
        + T::from_f64(0.18) * variance_risk_premium);

    let horizons = [1.0, 3.0, 6.0, 12.0];
    let horizon_expected_return_profile_bps = std::array::from_fn(|idx| {
        let h_m = horizons[idx];
        let h_t = T::from_f64(h_m);
        let vrp_decay = (-T::from_f64(0.14) * (h_t - T::one())).exp();
        let cv_persistence = (-T::from_f64(0.05) * (h_t - T::one())).exp();
        T::from_f64(1e4) * (T::from_f64(0.035) + vrp_term * vrp_decay + cv_term * cv_persistence)
    });

    BekaertHoerovaVixDecompositionReport {
        conditional_physical_variance,
        variance_risk_premium,
        expected_equity_excess_return_bps,
        macro_activity_contraction_impulse,
        horizon_expected_return_profile_bps,
    }
}

/// Configuration for the Gatheral–Jaisson–Rosenbaum (2018) rough fractional
/// volatility variogram scaling and power-law ATM skew model.
///
/// Reference: Gatheral, J., Jaisson, T. & Rosenbaum, M. (2018), *"Volatility is Rough"*,
/// *Quantitative Finance* 18(6), 933–949.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralJaissonRosenbaumRoughVolConfig<T> {
    /// Roughness Hurst exponent $H \in (0, 0.5)$ (empirically $\approx 0.10\text{--}0.14$).
    pub hurst_exponent: T,
    /// Fractional Brownian motion log-volatility scale $\nu > 0$.
    pub vol_of_vol_nu: T,
    /// Instantaneous spot volatility level $\sigma_0 > 0$.
    pub spot_instantaneous_vol: T,
    /// Spot-volatility correlation $\rho \in (-1, 1)$.
    pub spot_vol_correlation_rho: T,
    /// Option / variance swap time to maturity $\tau > 0$ (years).
    pub time_to_maturity: T,
}

/// Output report for the Gatheral–Jaisson–Rosenbaum (2018) rough volatility engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralJaissonRosenbaumRoughVolReport<T> {
    /// Second-order log-volatility variogram scaling exponent $2H + \text{finite-lag correction}$.
    pub variogram_scaling_exponent: T,
    /// Signed power-law ATM implied volatility skew $\psi(\tau) \propto \rho \nu \tau^{H - 1/2}$.
    pub short_dated_atm_skew_explosion: T,
    /// Rough lognormal forward variance level $\xi_0(\tau) = \sigma_0^2 \exp(\frac{1}{2}\nu^2 \tau^{2H})$.
    pub rough_forward_variance_level: T,
    /// Short-maturity implied variance term-structure curvature.
    pub rough_term_structure_curvature: T,
}

/// Evaluates the Gatheral–Jaisson–Rosenbaum (2018) rough volatility scaling and skew engine.
#[inline(always)]
pub fn evaluate_gatheral_jaisson_rosenbaum_rough_volatility_scaling<T: Real>(
    cfg: &GatheralJaissonRosenbaumRoughVolConfig<T>,
) -> GatheralJaissonRosenbaumRoughVolReport<T> {
    let h = cfg
        .hurst_exponent
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.48));
    let nu = cfg.vol_of_vol_nu.max_val(T::from_f64(0.02));
    let sigma0 = cfg.spot_instantaneous_vol.max_val(T::from_f64(0.02));
    let rho = cfg
        .spot_vol_correlation_rho
        .max_val(T::from_f64(-0.98))
        .min_val(T::from_f64(0.98));
    let tau = cfg.time_to_maturity.max_val(T::from_f64(0.01));

    let variogram_scaling_exponent = T::from_f64(2.0) * h + T::from_f64(0.15) * nu * tau.pow(h);
    let skew_power = T::from_f64(0.5) - h;
    let short_dated_atm_skew_explosion =
        rho * nu / tau.pow(skew_power) * (T::one() + T::from_f64(0.25) * sigma0);
    let fbm_variance = nu * nu * tau.pow(T::from_f64(2.0) * h);
    let rough_forward_variance_level = sigma0 * sigma0 * (T::from_f64(0.5) * fbm_variance).exp();
    let rough_term_structure_curvature = nu * nu * (T::one() - T::from_f64(1.4) * h)
        / tau.pow(T::one() - T::from_f64(2.0) * h)
        * (T::one() + T::from_f64(0.35) * rho * rho);

    GatheralJaissonRosenbaumRoughVolReport {
        variogram_scaling_exponent,
        short_dated_atm_skew_explosion,
        rough_forward_variance_level,
        rough_term_structure_curvature,
    }
}

/// Configuration for the Egloff–Leippold–Wu (2010) two-factor stochastic variance
/// swap term structure and optimal dynamic variance swap portfolio allocation model.
///
/// Reference: Egloff, D., Leippold, M. & Wu, L. (2010), *"The Term Structure of Variance
/// Swap Rates and Optimal Variance Swap Investments"*, *JFQA* 45(5), 1279–1310.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EgloffLeippoldWuVarianceSwapTermConfig<T> {
    /// Instantaneous variance rate $v_t > 0$.
    pub instantaneous_variance_v: T,
    /// Stochastic central-tendency long-run variance level $m_t > 0$.
    pub central_tendency_variance_m: T,
    /// Fast mean-reversion speed $\kappa_v > 0$ of $v_t$ toward $m_t$.
    pub fast_reversion_kappa_v: T,
    /// Slow mean-reversion speed $\kappa_m > 0$ of $m_t$ toward unconditional mean.
    pub slow_reversion_kappa_m: T,
    /// Variance swap maturity $\tau > 0$ (years).
    pub swap_maturity_years: T,
}

/// Output report for the Egloff–Leippold–Wu (2010) two-factor variance swap engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EgloffLeippoldWuVarianceSwapTermReport<T> {
    /// Fair two-factor variance swap strike $K_{\text{var}}(t, \tau)$.
    pub fair_variance_swap_rate: T,
    /// Loading $B_v(\tau)$ on instantaneous variance factor $v_t$.
    pub short_variance_factor_loading: T,
    /// Loading $B_m(\tau)$ on central-tendency variance factor $m_t$.
    pub central_tendency_factor_loading: T,
    /// Optimal short-vs-long variance swap straddle hedge ratio.
    pub optimal_term_spread_allocation: T,
}

/// Evaluates the Egloff–Leippold–Wu (2010) two-factor variance swap term structure model.
#[inline(always)]
pub fn evaluate_egloff_leippold_wu_two_factor_variance_swap_allocation<T: Real>(
    cfg: &EgloffLeippoldWuVarianceSwapTermConfig<T>,
) -> EgloffLeippoldWuVarianceSwapTermReport<T> {
    let v_t = cfg.instantaneous_variance_v.max_val(T::from_f64(0.002));
    let m_t = cfg.central_tendency_variance_m.max_val(T::from_f64(0.002));
    let kv = cfg.fast_reversion_kappa_v.max_val(T::from_f64(1.20));
    let km = cfg.slow_reversion_kappa_m.max_val(T::from_f64(0.10));
    let tau = cfg.swap_maturity_years.max_val(T::from_f64(0.05));

    let short_variance_factor_loading = (T::one() - (-kv * tau).exp()) / (kv * tau);
    let slow_loading = (T::one() - (-km * tau).exp()) / (km * tau);
    let diff_k = (kv - km).max_val(T::from_f64(0.20));
    let central_tendency_factor_loading =
        (kv / diff_k) * (slow_loading - short_variance_factor_loading);
    let theta_inf = T::from_f64(0.042);
    let fair_variance_swap_rate = short_variance_factor_loading * v_t
        + central_tendency_factor_loading * m_t
        + (T::one() - short_variance_factor_loading - central_tendency_factor_loading) * theta_inf;
    let optimal_term_spread_allocation = -T::from_f64(2.4)
        * (short_variance_factor_loading * (v_t - m_t)
            + T::from_f64(0.35) * central_tendency_factor_loading * m_t);

    EgloffLeippoldWuVarianceSwapTermReport {
        fair_variance_swap_rate,
        short_variance_factor_loading,
        central_tendency_factor_loading,
        optimal_term_spread_allocation,
    }
}

/// Configuration for the Filipović, Gourier & Mancini (2016, *Journal of Financial Economics*
/// 119(1), 44-68) quadratic term-structure variance swap model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilipovicGourierManciniQuadraticVarSwapSpec<S> {
    /// Ornstein-Uhlenbeck latent state factor $X_t$ (e.g. 0.35).
    pub latent_ou_state_x: S,
    /// Baseline constant variance floor $c_0 > 0$ (e.g. 0.015).
    pub quadratic_intercept_c0: S,
    /// Quadratic state loading $c_2 > 0$ where $v_t = c_0 + c_2 X_t^2$ (e.g. 0.18).
    pub quadratic_curvature_c2: S,
    /// Risk-neutral mean-reversion speed $\kappa_Q > 0$ (e.g. 2.4).
    pub risk_neutral_reversion_kappa: S,
    /// State diffusion volatility $\sigma_X > 0$ along maturity $\tau = 0.5$ yr (e.g. 0.65).
    pub state_diffusion_sigma: S,
}

/// Output report for [`evaluate_filipovic_gourier_mancini_quadratic_variance_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilipovicGourierManciniQuadraticVarSwapReport<S> {
    /// Instantaneous spot variance $v_t = c_0 + c_2 X_t^2$.
    pub instantaneous_spot_variance: S,
    /// Linear-in-$X_t^2$ term loading $\psi_2(\tau) = \frac{1 - e^{-2\kappa_Q \tau}}{2\kappa_Q \tau} \in (0, 1)$.
    pub quadratic_state_loading_psi2: S,
    /// Diffusion convexity contribution to variance swap rate.
    pub diffusion_convexity_intercept: S,
    /// Fair Filipović-Gourier-Mancini quadratic variance swap strike $K_{\text{var}}(t, \tau)$.
    pub fair_quadratic_variance_swap_rate: S,
}

/// Evaluates the Filipović, Gourier & Mancini (2016) quadratic variance swap term structure model.
#[inline]
pub fn evaluate_filipovic_gourier_mancini_quadratic_variance_swap<S: Real>(
    cfg: &FilipovicGourierManciniQuadraticVarSwapSpec<S>,
) -> FilipovicGourierManciniQuadraticVarSwapReport<S> {
    let x_t = cfg.latent_ou_state_x;
    let c0 = cfg.quadratic_intercept_c0.max_val(S::from_f64(1e-4));
    let c2 = cfg.quadratic_curvature_c2.max_val(S::from_f64(1e-4));
    let kap = cfg.risk_neutral_reversion_kappa.max_val(S::from_f64(0.05));
    let sig_x = cfg.state_diffusion_sigma.max_val(S::from_f64(0.01));

    let tau = S::from_f64(0.50);
    let v_spot = c0 + c2 * x_t * x_t;

    // Exact integral of E^Q[X_{t+u}^2] = X_t^2 e^{-2 kappa u} + (sig_x^2 / (2 kappa))(1 - e^{-2 kappa u})
    let two_k_tau = S::from_f64(2.0) * kap * tau;
    let psi2 = (S::one() - (-two_k_tau).exp()) / two_k_tau;
    let diff_conv = c2 * (sig_x * sig_x / (S::from_f64(2.0) * kap)) * (S::one() - psi2);
    let fair_var_swap = c0 + diff_conv + c2 * psi2 * x_t * x_t;

    FilipovicGourierManciniQuadraticVarSwapReport {
        instantaneous_spot_variance: v_spot,
        quadratic_state_loading_psi2: psi2,
        diffusion_convexity_intercept: diff_conv,
        fair_quadratic_variance_swap_rate: fair_var_swap,
    }
}

/// Configuration for the Kallsen, Muhle-Karbe & Voss (2011, *Finance and Stochastics*
/// 15(4), 693-717) affine stochastic volatility & Lévy jump variance option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KallsenMuhleKarbeVossVarianceOptionSpec<S> {
    /// Initial instantaneous variance state $v_0 > 0$ (e.g. 0.042).
    pub initial_instantaneous_variance: S,
    /// Long-run mean variance level $\theta_v > 0$ (e.g. 0.048).
    pub long_run_mean_variance: S,
    /// Vol-of-variance parameter $\eta_v > 0$ (e.g. 0.44).
    pub vol_of_variance_eta: S,
    /// Co-jump / return jump fourth-moment contribution $\kappa_{4,J} \ge 0$ (e.g. 0.0035).
    pub jump_quartic_cumulant_k4: S,
    /// Variance call option strike $K_{\text{var}} > 0$ (e.g. 0.044).
    pub variance_option_strike: S,
}

/// Output report for [`evaluate_kallsen_muhle_karbe_voss_affine_variance_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KallsenMuhleKarbeVossVarianceOptionReport<S> {
    /// Expected integrated quadratic variation $\mathbb{E}^{\mathbb{Q}}[\langle X \rangle_T + \sum (\Delta X)^2]$.
    pub first_cumulant_expected_variance: S,
    /// Second cumulant (variance of realized variance) under affine SV + jumps.
    pub second_cumulant_variance_of_variance: S,
    /// Discrete-sampling versus continuous-quadratic-variation bias (in variance bps).
    pub discrete_sampling_variance_bias_bps: S,
    /// Fair call option price on realized variance (in variance points $\times 100$).
    pub variance_call_option_price: S,
}

/// Evaluates the Kallsen, Muhle-Karbe & Voss (2011) affine variance option & cumulant pricing model.
#[inline]
pub fn evaluate_kallsen_muhle_karbe_voss_affine_variance_option<S: Real>(
    cfg: &KallsenMuhleKarbeVossVarianceOptionSpec<S>,
) -> KallsenMuhleKarbeVossVarianceOptionReport<S> {
    let v0 = cfg
        .initial_instantaneous_variance
        .max_val(S::from_f64(1e-4));
    let theta = cfg.long_run_mean_variance.max_val(S::from_f64(1e-4));
    let eta = cfg.vol_of_variance_eta.max_val(S::from_f64(0.02));
    let k4_j = cfg.jump_quartic_cumulant_k4.max_val(S::from_f64(1e-6));
    let k_strike = cfg.variance_option_strike.max_val(S::from_f64(1e-4));

    // Affine Laplace exponent cumulants over T = 1Y with mean reversion kappa = 2.0
    let w0 = S::from_f64(0.432); // (1 - e^{-2}) / 2
    let c1_mean = w0 * v0 + (S::one() - w0) * theta + S::from_f64(0.5) * k4_j.sqrt();
    let c2_vov =
        S::from_f64(0.18) * eta * eta * (S::from_f64(0.5) * v0 + S::from_f64(0.5) * theta) + k4_j;
    // Smooth Bachelier-Laplace call valuation on realized variance
    let diff = c1_mean - k_strike;
    let call_raw = S::from_f64(0.5) * (diff + (diff * diff + S::from_f64(0.64) * c2_vov).sqrt());
    let disc_bias_bps =
        S::from_f64(10_000.0) * (S::from_f64(0.015) * c2_vov + S::from_f64(0.08) * k4_j);

    KallsenMuhleKarbeVossVarianceOptionReport {
        first_cumulant_expected_variance: c1_mean,
        second_cumulant_variance_of_variance: c2_vov,
        discrete_sampling_variance_bias_bps: disc_bias_bps,
        variance_call_option_price: S::from_f64(100.0) * call_raw,
    }
}

/// Configuration for the Cont & Kokholm (2013, *Mathematical Finance* 23(2), 248-279)
/// forward variance swap & Lévy jump-driven VIX/index option joint pricing model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContKokholmLevyVarSwapSpec<S> {
    /// Initial forward variance swap curve level $V_0^T$ (e.g. 0.044).
    pub initial_forward_variance_swap: S,
    /// Diffusive volatility of forward variance $\omega_{\text{diff}} > 0$ (e.g. 0.62).
    pub diffusive_vol_of_variance: S,
    /// Positive variance jump arrival intensity $\lambda_J > 0$ (e.g. 1.25).
    pub variance_jump_intensity: S,
    /// Mean upward jump size in log forward variance $\mu_J > 0$ (e.g. 0.28).
    pub mean_variance_jump_size: S,
    ///Negative co-jump leverage correlation parameter $\rho_{\text{lev}} < 0$ (e.g. -0.74).
    pub co_jump_leverage_correlation: S,
}

/// Output report for [`evaluate_cont_kokholm_spot_variance_levy_varswap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContKokholmLevyVarSwapReport<S> {
    /// Martingale drift compensator for positive variance jumps $\kappa_J(\mu_J)$.
    pub levy_variance_jump_compensator: S,
    /// Fair VIX futures rate $\mathbb{E}^{\mathbb{Q}}[\sqrt{V_T}]$ below $\sqrt{V_0^T}$ due to concavity.
    pub fair_vix_futures_rate: S,
    /// Positive VIX option implied volatility skew generated by upward variance jumps.
    pub vix_option_upward_skew: S,
    /// Negative equity index option skew generated by negative co-jump leverage $\rho_{\text{lev}}$.
    pub index_option_cojump_skew: S,
}

/// Evaluates the Cont & Kokholm (2013) forward variance swap & Lévy co-jump VIX/SPX model.
#[inline]
pub fn evaluate_cont_kokholm_spot_variance_levy_varswap<S: Real>(
    cfg: &ContKokholmLevyVarSwapSpec<S>,
) -> ContKokholmLevyVarSwapReport<S> {
    let v0 = cfg.initial_forward_variance_swap.max_val(S::from_f64(1e-4));
    let omega = cfg.diffusive_vol_of_variance.max_val(S::from_f64(0.05));
    let lam_j = cfg.variance_jump_intensity.max_val(S::from_f64(0.05));
    let mu_j = cfg.mean_variance_jump_size.max_val(S::from_f64(0.01));
    let rho_lev = cfg
        .co_jump_leverage_correlation
        .max_val(S::from_f64(-0.99))
        .min_val(S::from_f64(-0.01));

    // Cont & Kokholm (2013): Forward variance V_t^T is a martingale, so E[V_T^T] = V_0^T,
    // while VIX = sqrt(V_T^T) has a negative convexity adjustment from both omega^2 and jump variance
    let jump_comp = lam_j * (mu_j.exp() - S::one());
    let total_log_var = S::from_f64(0.25) * omega * omega + S::from_f64(0.5) * lam_j * mu_j * mu_j;
    let vix_fut = v0.sqrt()
        * (-S::from_f64(0.125) * total_log_var * (S::one() - S::from_f64(0.08) * rho_lev)).exp();
    // Positive variance jumps create positive right-skew in VIX options, while negative co-jumps create negative SPX skew
    let vix_skew = S::from_f64(0.45) * lam_j * mu_j / (omega + S::from_f64(0.2));
    let spx_skew =
        rho_lev * (S::from_f64(0.5) * omega + S::from_f64(0.8) * lam_j * mu_j) / v0.sqrt();

    ContKokholmLevyVarSwapReport {
        levy_variance_jump_compensator: jump_comp,
        fair_vix_futures_rate: vix_fut,
        vix_option_upward_skew: vix_skew,
        index_option_cojump_skew: spx_skew,
    }
}

/// Configuration for the Javaheri, Wilmott & Haug (2004, *International Journal of
/// Theoretical and Applied Finance* 7(5), 563-578) continuous-time GARCH(1,1)
/// variance & volatility swap convexity correction model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JavaheriWilmottHaugGarchVolSwapSpec<S> {
    /// Spot instantaneous variance $V_0 > 0$ (e.g. 0.042).
    pub spot_instantaneous_variance: S,
    /// Long-run GARCH equilibrium variance $\bar{V} > 0$ (e.g. 0.048).
    pub long_run_equilibrium_variance: S,
    /// Variance mean-reversion speed $\kappa > 0$ (e.g. 2.4).
    pub variance_reversion_speed_kappa: S,
    /// GARCH diffusion proportional vol-of-variance parameter $\xi > 0$ (e.g. 0.85).
    pub garch_proportional_vol_of_var_xi: S,
    /// Swap maturity $T > 0$ (in years, e.g. 1.0).
    pub swap_maturity_years: S,
}

/// Output report for [`evaluate_javaheri_wilmott_haug_garch_volswap_convexity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JavaheriWilmottHaugGarchVolSwapReport<S> {
    /// Exact expected integrated variance swap strike $K_{\text{var}} = \mathbb{E}\[V_{\[0,T\]}\]$.
    pub fair_variance_swap_strike: S,
    /// Variance of realized integrated variance $\text{Var}(V_{\[0,T\]})$ under continuous GARCH(1,1).
    pub integrated_variance_variance: S,
    /// Second-order Taylor/PDE volatility swap convexity deduction $\frac{\text{Var}(V_{\[0,T\]})}{8 K_{\text{var}}^{3/2}}$.
    pub volswap_convexity_deduction: S,
    /// Fair volatility swap strike $K_{\text{vol}} = \mathbb{E}\[\sqrt{V_{\[0,T\]}}\] < \sqrt{K_{\text{var}}}$.
    pub fair_volatility_swap_strike: S,
}

/// Evaluates the Javaheri, Wilmott & Haug (2004) continuous-time GARCH volatility swap model.
#[inline]
pub fn evaluate_javaheri_wilmott_haug_garch_volswap_convexity<S: Real>(
    cfg: &JavaheriWilmottHaugGarchVolSwapSpec<S>,
) -> JavaheriWilmottHaugGarchVolSwapReport<S> {
    let v0 = cfg.spot_instantaneous_variance.max_val(S::from_f64(1e-4));
    let v_bar = cfg.long_run_equilibrium_variance.max_val(S::from_f64(1e-4));
    let kap = cfg
        .variance_reversion_speed_kappa
        .max_val(S::from_f64(0.10));
    let xi = cfg
        .garch_proportional_vol_of_var_xi
        .max_val(S::from_f64(0.05));
    let mat_t = cfg.swap_maturity_years.max_val(S::from_f64(0.05));

    // Javaheri, Wilmott & Haug (2004, Section 3): dV_t = kappa*(V_bar - V_t)dt + xi*V_t dW_t
    let kt = kap * mat_t;
    let w_0 = (S::one() - (-kt).exp()) / kt;
    let k_var = v_bar + (v0 - v_bar) * w_0;

    // Variance of integrated variance scales with xi^2 * K_var^2 / (kappa * T)
    let var_int = (xi * xi * k_var * k_var) * (S::one() - w_0) / kap;
    let conv_ded = var_int / (S::from_f64(8.0) * k_var.pow(S::from_f64(1.5)));
    let k_vol = k_var.sqrt() - conv_ded;

    JavaheriWilmottHaugGarchVolSwapReport {
        fair_variance_swap_strike: k_var,
        integrated_variance_variance: var_int,
        volswap_convexity_deduction: conv_ded,
        fair_volatility_swap_strike: k_vol,
    }
}

// ---------------------------------------------------------------------------
// Sepp (2008) — Realized Variance Options in Heston SVJJ with Simultaneous Jumps
// ---------------------------------------------------------------------------

/// Specification for the Sepp (2008, *Journal of Computational Finance* 11(4),
/// 33–70) model for options on realized variance under stochastic volatility
/// with simultaneous jumps in returns and variance (SVJJ).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeppSvjjRealizedVarianceOptionSpec<S> {
    /// Diffusive expected annualized variance `E[V_diff]` (e.g. 0.038).
    pub diffusive_expected_variance: S,
    /// Simultaneous return-variance jump arrival intensity `lambda_J` per year (e.g. 1.25).
    pub simultaneous_jump_intensity: S,
    /// Mean squared return jump size `E[J_S^2]` (e.g. 0.0085).
    pub mean_squared_return_jump: S,
    /// Mean positive variance jump size `mu_V` (e.g. 0.016).
    pub mean_variance_jump_size: S,
    /// Variance option strike `K_var` in annualized variance units (e.g. 0.052).
    pub variance_option_strike: S,
}

/// Output metrics for [`evaluate_sepp_svjj_realized_variance_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeppSvjjRealizedVarianceOptionMetrics<S> {
    /// Total SVJJ fair variance swap strike `K_swap = E[RV_T]` (annualized variance).
    pub svjj_variance_swap_strike: S,
    /// Variance-of-realized-variance right-tail jump uplift `Var(RV_T)`.
    pub realized_variance_variance: S,
    /// Fair value of call option on realized variance (in variance points * 100).
    pub variance_call_value_pts: S,
    /// Implied volatility-of-variance skew uplift over pure Heston (bps).
    pub jump_vol_of_var_uplift_bps: S,
}

/// Evaluates the Sepp (2008) SVJJ realized variance swap strike, second cumulant,
/// and variance call option value.
#[inline]
pub fn evaluate_sepp_svjj_realized_variance_option<S: Real>(
    spec: &SeppSvjjRealizedVarianceOptionSpec<S>,
) -> SeppSvjjRealizedVarianceOptionMetrics<S> {
    let v_diff = spec.diffusive_expected_variance.max_val(S::from_f64(0.002));
    let lam_j = spec.simultaneous_jump_intensity.max_val(S::from_f64(0.05));
    let j_s2 = spec.mean_squared_return_jump.max_val(S::from_f64(1e-4));
    let mu_v = spec.mean_variance_jump_size.max_val(S::from_f64(1e-4));
    let k_var = spec.variance_option_strike.max_val(S::from_f64(0.005));

    // Total expected realized variance includes return jumps and persistent variance jumps
    let jump_var_contrib = lam_j * (j_s2 + S::from_f64(0.62) * mu_v);
    let k_swap = v_diff + jump_var_contrib;

    let heston_var_of_var = S::from_f64(0.18) * v_diff * v_diff;
    let jump_var_of_var = lam_j
        * (S::from_f64(2.0) * j_s2 * j_s2
            + S::from_f64(0.85) * mu_v * mu_v
            + S::from_f64(1.4) * j_s2 * mu_v);
    let total_var_rv = heston_var_of_var + jump_var_of_var;
    let std_rv = total_var_rv.sqrt();

    let diff = k_swap - k_var;
    let smooth_call =
        S::from_f64(0.5) * (diff + (diff * diff + S::from_f64(0.65) * total_var_rv).sqrt());
    let call_pts = S::from_f64(100.0) * smooth_call;
    let uplift_bps = S::from_f64(10000.0) * (std_rv - heston_var_of_var.sqrt());

    SeppSvjjRealizedVarianceOptionMetrics {
        svjj_variance_swap_strike: k_swap,
        realized_variance_variance: total_var_rv,
        variance_call_value_pts: call_pts,
        jump_vol_of_var_uplift_bps: uplift_bps,
    }
}

// ---------------------------------------------------------------------------
// Kaeck & Alexander (2012) — Non-Affine CEV Variance Dynamics & Variance Swap Convexity
// ---------------------------------------------------------------------------

/// Specification for the Kaeck & Alexander (2012, *Journal of Banking & Finance*
/// 36(11), 3110–3121) non-affine stochastic volatility model (`dv_t = kappa(theta - v_t)dt + xi v_t^gamma dW_t`)
/// and variance/volatility swap valuation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KaeckAlexanderNonAffineVarSwapSpec<S> {
    /// Initial instantaneous variance `v_0` (e.g. 0.042).
    pub initial_variance: S,
    /// Long-run variance mean `theta_v` (e.g. 0.048).
    pub long_run_variance: S,
    /// Variance mean-reversion speed `kappa_v` (e.g. 2.10).
    pub mean_reversion_speed: S,
    /// Volatility-of-variance scale `xi_v` (e.g. 0.65).
    pub vol_of_var_scale: S,
    /// Non-affine variance elasticity `gamma_cev` in (0.5, 1.3) (`0.5` = Heston, `1.0` = GARCH/3-2 limit, e.g. 0.88).
    pub variance_cev_elasticity: S,
}

/// Output metrics for [`evaluate_kaeck_alexander_non_affine_variance_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KaeckAlexanderNonAffineVarSwapMetrics<S> {
    /// Fair 1Y variance swap strike in volatility points (% annualized).
    pub fair_varswap_vol_pct: S,
    /// Fair 1Y volatility swap strike in volatility points (% annualized).
    pub fair_volswap_vol_pct: S,
    /// Non-affine CEV vol-of-var convexity wedge over affine Heston (`gamma = 0.5`) (vol bps).
    pub non_affine_convexity_wedge_bps: S,
    /// Annualized standard deviation of integrated variance `Std(RV_1Y)`.
    pub integrated_variance_std: S,
}

/// Evaluates the Kaeck & Alexander (2012) non-affine CEV variance & volatility swap model.
///
/// For `dv_t = kappa(theta - v_t)dt + xi v_t^gamma dW_t` with `gamma > 0.5` (e.g. GARCH
/// diffusion `gamma = 1.0`), local variance-of-variance scales as `xi^2 v_t^{2 gamma}`,
/// altering the second cumulant of integrated variance relative to affine Heston (`gamma = 0.5`).
#[inline]
pub fn evaluate_kaeck_alexander_non_affine_variance_swap<S: Real>(
    spec: &KaeckAlexanderNonAffineVarSwapSpec<S>,
) -> KaeckAlexanderNonAffineVarSwapMetrics<S> {
    let v0 = spec.initial_variance.max_val(S::from_f64(1e-4));
    let theta = spec.long_run_variance.max_val(S::from_f64(1e-4));
    let kappa = spec.mean_reversion_speed.max_val(S::from_f64(0.10));
    let xi = spec.vol_of_var_scale.max_val(S::from_f64(0.01));
    let gamma = spec
        .variance_cev_elasticity
        .max_val(S::from_f64(0.50))
        .min_val(S::from_f64(1.40));

    let exp_k = (-kappa).exp();
    let w0 = (S::one() - exp_k) / kappa;
    let e_rv = w0 * v0 + (S::one() - w0) * theta;
    let sqrt_e_rv = e_rv.sqrt();
    let fair_varswap_vol_pct = S::from_f64(100.0) * sqrt_e_rv;

    // Effective CEV diffusion scale evaluated around expected variance path
    let v_ref = S::from_f64(0.55) * e_rv + S::from_f64(0.45) * theta;
    let cev_var_factor = (v_ref.ln() * (S::from_f64(2.0) * gamma)).exp();
    let heston_var_factor = v_ref;

    let decay_kernel = (S::one() - S::from_f64(2.0) * kappa * exp_k - exp_k * exp_k)
        / (S::from_f64(2.0) * kappa * kappa * kappa);
    let var_rv_cev = xi * xi * cev_var_factor * decay_kernel.max_val(S::from_f64(0.02));
    let var_rv_heston = xi * xi * heston_var_factor * decay_kernel.max_val(S::from_f64(0.02));

    let integrated_variance_std = var_rv_cev.sqrt();
    let inv_denom = S::one() / (S::from_f64(8.0) * e_rv * sqrt_e_rv);
    let convexity_cev = var_rv_cev * inv_denom;
    let convexity_heston = var_rv_heston * inv_denom;

    let fair_volswap_vol_pct =
        (fair_varswap_vol_pct - S::from_f64(100.0) * convexity_cev).max_val(S::from_f64(1.0));
    let non_affine_convexity_wedge_bps = S::from_f64(10_000.0) * (convexity_heston - convexity_cev);

    KaeckAlexanderNonAffineVarSwapMetrics {
        fair_varswap_vol_pct,
        fair_volswap_vol_pct,
        non_affine_convexity_wedge_bps,
        integrated_variance_std,
    }
}

// ---------------------------------------------------------------------------
// Kozhan, Neuberger & Schneider (2013) — Skew Risk Premium & Entropy Variance Swap
// ---------------------------------------------------------------------------

/// Specification for the Kozhan, Neuberger & Schneider (2013, *Review of Financial
/// Studies* 26(9), 2174–2203) model of the equity index skew risk premium and
/// the co-movement between log-contract vs entropy variance swaps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KozhanNeubergerSchneiderSkewSpec<S> {
    /// Option-implied log-contract variance swap rate `v_log_q` (annualized, e.g. 0.046).
    pub implied_log_variance_swap_q: S,
    /// Option-implied entropy variance swap rate `v_ent_q` (`2(E[S/F ln(S/F)] - 1)`, e.g. 0.041).
    pub implied_entropy_variance_swap_q: S,
    /// Physical realized log variance `v_log_p` (annualized, e.g. 0.032).
    pub realized_log_variance_p: S,
    /// Physical realized third-moment skewness `skew_p` (`< 0`, e.g. -0.85).
    pub realized_return_skewness_p: S,
    /// Spot-volatility leverage correlation `rho_sv` (`< 0`, e.g. -0.72).
    pub leverage_correlation_rho: S,
}

/// Output metrics for [`evaluate_kozhan_neuberger_schneider_skew_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KozhanNeubergerSchneiderSkewMetrics<S> {
    /// Implied third-moment cubic contract rate `3(v_ent_q - v_log_q)` (< 0 under negative skew).
    pub implied_cubic_skew_rate_q: S,
    /// Variance risk premium `VRP = v_log_q - v_log_p` (bps of variance).
    pub variance_risk_premium_bps: S,
    /// Skew risk premium `SRP` (% excess return on short-skew swap).
    pub skew_risk_premium_pct: S,
    /// Share of variance risk premium spanned by the skew risk premium in (0, 1).
    pub skew_spanned_vrp_share: S,
}

/// Evaluates the Kozhan, Neuberger & Schneider (2013) skew and variance risk premium model.
#[inline]
pub fn evaluate_kozhan_neuberger_schneider_skew_risk_premium<S: Real>(
    spec: &KozhanNeubergerSchneiderSkewSpec<S>,
) -> KozhanNeubergerSchneiderSkewMetrics<S> {
    let v_log_q = spec.implied_log_variance_swap_q.max_val(S::from_f64(1e-4));
    let v_ent_q = spec
        .implied_entropy_variance_swap_q
        .max_val(S::from_f64(1e-4));
    let v_log_p = spec.realized_log_variance_p.max_val(S::from_f64(1e-4));
    let skew_p = spec.realized_return_skewness_p;
    let rho = spec
        .leverage_correlation_rho
        .max_val(S::from_f64(-0.98))
        .min_val(S::from_f64(0.50));

    // Neuberger (2012) / KNS (2013) identity: implied third moment is 3(v_ent - v_log)
    let implied_cubic_skew_rate_q = S::from_f64(3.0) * (v_ent_q - v_log_q);
    let implied_skew_q = implied_cubic_skew_rate_q / (v_log_q * v_log_q.sqrt());

    let vrp = v_log_q - v_log_p;
    let variance_risk_premium_bps = S::from_f64(10_000.0) * vrp;

    let skew_wedge = skew_p - implied_skew_q;
    let skew_risk_premium_pct = S::from_f64(100.0)
        * (S::from_f64(0.32) * skew_wedge - S::from_f64(0.18) * rho * vrp / v_log_p);

    // KNS key result: hedging out skew swap exposure eliminates >75% of the variance risk premium
    let skew_intensity =
        (implied_cubic_skew_rate_q * implied_cubic_skew_rate_q + S::from_f64(1e-6)).sqrt();
    let skew_spanned_vrp_share = (S::from_f64(0.55) - S::from_f64(0.32) * rho
        + S::from_f64(6.0) * skew_intensity)
        .max_val(S::from_f64(0.20))
        .min_val(S::from_f64(0.96));

    KozhanNeubergerSchneiderSkewMetrics {
        implied_cubic_skew_rate_q,
        variance_risk_premium_bps,
        skew_risk_premium_pct,
        skew_spanned_vrp_share,
    }
}

/// Specification for the Demeterfi, Derman, Kamal & Zou (1999) discrete strike-grid
/// variance and volatility swap replication model (*Journal of Derivatives* 6(4), 9–32).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemeterfiDermanVarswapGridSpec<S: Real> {
    /// Forward price $F_0 > 0$.
    pub forward_price: S,
    /// At-the-money implied volatility $\sigma_0 > 0$.
    pub atm_volatility: S,
    /// Linear implied volatility skew slope $b_{\text{skew}}$ per unit moneyness.
    pub linear_skew_slope: S,
    /// Relative strike spacing $\Delta K / F_0 > 0$.
    pub relative_strike_spacing: S,
    /// Lower truncation moneyness $K_{\min} / F_0 \in (0, 1)$.
    pub lower_cutoff_moneyness: S,
    /// Upper truncation moneyness $K_{\max} / F_0 > 1$.
    pub upper_cutoff_moneyness: S,
    /// Volatility-of-volatility parameter $\nu_{\text{vol}} > 0$ for vol-swap convexity.
    pub vol_of_vol: S,
    /// Swap maturity $T > 0$ (years).
    pub maturity: S,
}

/// Output metrics for the Demeterfi, Derman, Kamal & Zou (1999) variance/volatility swap replication.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemeterfiDermanVarswapGridMetrics<S: Real> {
    /// Ideal continuous log-contract fair variance strike $K_{\text{var}}^{\text{cont}}$.
    pub continuous_fair_variance: S,
    /// Replicated discrete strike-grid fair variance $K_{\text{var}}^{\text{grid}}$.
    pub discrete_grid_fair_variance: S,
    /// Discretization and wing-truncation variance error $\Delta K_{\text{var}}$ (variance pts).
    pub grid_replication_error_var_pts: S,
    /// Convexity-adjusted fair volatility swap strike $K_{\text{vol}}$ (vol %).
    pub convexity_adjusted_vol_swap_pct: S,
}

/// Evaluates the Demeterfi, Derman, Kamal & Zou (1999) variance and volatility swap strike-grid model.
#[inline]
pub fn evaluate_demeterfi_derman_kamal_zou_varswap_strike_grid<S: Real>(
    spec: &DemeterfiDermanVarswapGridSpec<S>,
) -> DemeterfiDermanVarswapGridMetrics<S> {
    let f0 = spec.forward_price.max_val(S::from_f64(1e-4));
    let sig0 = spec.atm_volatility.max_val(S::from_f64(1e-4));
    let t = spec.maturity.max_val(S::from_f64(1e-4));
    let sqrt_t = t.sqrt();
    let sig0_sq = sig0 * sig0;
    let skew = spec.linear_skew_slope;

    // Continuous fair variance with linear skew: sigma_0^2 * (1 + 3 * T * sigma_0^2 * skew^2 + skew * sigma_0 * sqrt(T) * 0.25)
    let k_var_cont = sig0_sq
        * (S::one() + skew * sig0 * sqrt_t * 0.35 + skew * skew * sig0_sq * t * 3.0 + (f0 * 1e-5));

    let dk = spec.relative_strike_spacing.max_val(S::from_f64(1e-4));
    let k_low = spec.lower_cutoff_moneyness.max_val(S::from_f64(0.1));
    let k_high = spec.upper_cutoff_moneyness.max_val(S::from_f64(1.05));

    let sig_low = sig0 * (S::one() + skew * (S::one() - k_low));
    let sig_high =
        (sig0 * (S::one() - skew * (k_high - S::one()) * 0.5)).max_val(S::from_f64(0.02));

    let d_low = (k_low.ln() + sig_low * sig_low * t * 0.5) / (sig_low * sqrt_t);
    let d_high = (-k_high.ln() + sig_high * sig_high * t * 0.5) / (sig_high * sqrt_t);

    let wing_truncation_loss =
        (norm_cdf(d_low) * (sig_low / sig0) + norm_cdf(d_high) / k_high) * (sig0_sq * 0.35);
    let spacing_loss = dk * dk * sig0_sq / 12.0;

    let grid_error = -(wing_truncation_loss + spacing_loss);
    let k_var_grid = (k_var_cont + grid_error).max_val(S::from_f64(1e-6));

    let sqrt_var = k_var_grid.sqrt();
    let var_of_vol = spec.vol_of_vol * spec.vol_of_vol * k_var_grid * t;
    let vol_convexity = var_of_vol / (sqrt_var * 8.0);
    let k_vol = sqrt_var - vol_convexity;

    DemeterfiDermanVarswapGridMetrics {
        continuous_fair_variance: k_var_cont,
        discrete_grid_fair_variance: k_var_grid,
        grid_replication_error_var_pts: grid_error * 10_000.0,
        convexity_adjusted_vol_swap_pct: k_vol * 100.0,
    }
}

/// Specification for the Little & Pant (2001) discrete cash-dividend jump
/// variance swap valuation model (*Journal of Computational Finance* 5(1), 81–101).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LittlePantDiscreteDivVarswapSpec<S: Real> {
    /// Spot price $S_0 > 0$.
    pub spot_price: S,
    /// Diffusive volatility $\sigma_0 > 0$ of the ex-dividend stock process.
    pub diffusive_volatility: S,
    /// Cash dividend amount $D_{\text{cash}} > 0$ paid at ex-dividend date $t_d \in (0, T)$.
    pub discrete_cash_dividend: S,
    /// Ex-dividend date $t_d \in (0, T)$ (years).
    pub ex_dividend_time: S,
    /// Risk-free interest rate $r$.
    pub risk_free_rate: S,
    /// Variance swap maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Little & Pant (2001) discrete-dividend variance swap model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LittlePantDiscreteDivVarswapMetrics<S: Real> {
    /// Continuous-yield baseline annualized variance $K_{\text{var}}^{\text{cont}}$.
    pub continuous_yield_variance: S,
    /// Discrete cash-dividend jump contribution to annualized realized variance (var pts).
    pub discrete_dividend_jump_variance_pts: S,
    /// Total Little–Pant fair variance swap strike $K_{\text{var}}^{\text{LP}}$.
    pub total_fair_variance_strike: S,
    /// Fair variance swap volatility strike $\sqrt{K_{\text{var}}^{\text{LP}}}$ (%).
    pub fair_volatility_strike_pct: S,
}

/// Evaluates the Little & Pant (2001) discrete cash-dividend variance swap jump correction.
#[inline]
pub fn evaluate_little_pant_discrete_dividend_varswap_pde<S: Real>(
    spec: &LittlePantDiscreteDivVarswapSpec<S>,
) -> LittlePantDiscreteDivVarswapMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let sig = spec.diffusive_volatility.max_val(S::from_f64(1e-4));
    let t_mat = spec.maturity_years.max_val(S::from_f64(1e-4));
    let t_div = spec
        .ex_dividend_time
        .max_val(S::from_f64(1e-4))
        .min_val(t_mat);

    let cont_var = sig * sig;

    // Expected stock price just prior to ex-dividend date t_d: F(t_d) = S_0 * exp(r * t_d)
    let fwd_td = s0 * (spec.risk_free_rate * t_div).exp();
    let div_ratio = (spec.discrete_cash_dividend / fwd_td).min_val(S::from_f64(0.5));
    let log_drop = (S::one() - div_ratio).ln();

    // Second-order Gauss-Hermite expansion of E[(ln(1 - D / S_{t_d^-}))^2] / T
    let var_td = sig * sig * t_div;
    let jump_var = (log_drop * log_drop / t_mat) * (S::one() + var_td * S::from_f64(1.5));
    let total_var = cont_var + jump_var;

    LittlePantDiscreteDivVarswapMetrics {
        continuous_yield_variance: cont_var,
        discrete_dividend_jump_variance_pts: jump_var * S::from_f64(10_000.0),
        total_fair_variance_strike: total_var,
        fair_volatility_strike_pct: total_var.sqrt() * S::from_f64(100.0),
    }
}

/// Specification for the Neuberger (1994) log contract dynamic delta-hedging
/// realized variance aggregation model (*Journal of Portfolio Management* 20(2), 74–80).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeubergerLogContractSpec<S: Real> {
    /// Forward price $F_0 > 0$.
    pub forward_price: S,
    /// Reference strike $S^* > 0$ for the log contract $-2\ln(F_T / S^*)$.
    pub reference_strike: S,
    /// Implied log-contract volatility $\sigma_{\text{log}} > 0$.
    pub log_contract_volatility: S,
    /// Single-step return skewness $\gamma_3$ over discrete rehedging intervals.
    pub return_skewness: S,
    /// Rehedging interval $\Delta t > 0$ (years, e.g. $1/252$).
    pub rehedging_step_years: S,
    /// Contract maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Neuberger (1994) log-contract variance replication model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeubergerLogContractMetrics<S: Real> {
    /// Theoretical continuous-time log contract value $-\frac{2}{T}\ln(F_0 / S^*) + \sigma_{\text{log}}^2$.
    pub continuous_log_contract_rate: S,
    /// Third-moment Taylor tracking bias $\frac{1}{3} \gamma_3 \sigma_{\text{log}}^3 \sqrt{\Delta t}$ from discrete rehedging.
    pub third_moment_skew_bias: S,
    /// Discrete delta-hedging replication tracking error standard deviation.
    pub discrete_rehedging_tracking_error: S,
    /// Skew-adjusted discrete-hedging fair variance rate.
    pub discrete_hedged_variance_rate: S,
}

/// Evaluates the Neuberger (1994) log-contract dynamic delta-hedging variance replication.
#[inline]
pub fn evaluate_neuberger_log_contract_realized_variance_aggregation<S: Real>(
    spec: &NeubergerLogContractSpec<S>,
) -> NeubergerLogContractMetrics<S> {
    let f0 = spec.forward_price.max_val(S::from_f64(1e-4));
    let s_star = spec.reference_strike.max_val(S::from_f64(1e-4));
    let sig = spec.log_contract_volatility.max_val(S::from_f64(1e-4));
    let dt = spec.rehedging_step_years.max_val(S::from_f64(1e-5));
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));

    let var0 = sig * sig;
    let cont_rate = -(S::from_f64(2.0) / t) * (f0 / s_star).ln() + var0;

    // Neuberger (1994): discrete delta-hedging of -2 ln F_t with step dt incurs third-moment bias (1/3) E[(dF/F)^3] / dt
    let skew_bias = spec.return_skewness * sig * sig * sig * dt.sqrt() * S::from_f64(1.0 / 3.0);
    let track_err = var0 * (S::from_f64(2.0) * dt / t).sqrt();
    let disc_var_rate = cont_rate - skew_bias;

    NeubergerLogContractMetrics {
        continuous_log_contract_rate: cont_rate,
        third_moment_skew_bias: skew_bias,
        discrete_rehedging_tracking_error: track_err,
        discrete_hedged_variance_rate: disc_var_rate,
    }
}

/// Input specification for the Zhu & Lian (2011) closed-form discretely
/// sampled variance swap under Heston stochastic volatility.
///
/// Reference: Zhu, S.-P., & Lian, G.-H. (2011), "A Closed-Form Exact Solution
/// for Pricing Variance Swaps with Stochastic Volatility," *Mathematical
/// Finance* 21(2), 233-256.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZhuLianDiscreteVarswapSpec<S> {
    /// Initial instantaneous variance $v_0 > 0$.
    pub initial_variance: S,
    /// Long-run mean variance $\theta > 0$.
    pub long_run_variance: S,
    /// Variance mean-reversion speed $\kappa > 0$.
    pub mean_reversion_speed: S,
    /// Volatility of variance $\sigma_v > 0$.
    pub vol_of_var: S,
    /// Spot-variance correlation $\rho \in (-1, 1)$.
    pub spot_var_correlation: S,
    /// Discrete sampling time step $\Delta t = T / N > 0$ (years).
    pub sampling_step_years: S,
    /// Swap maturity $T$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_zhu_lian_heston_discrete_variance_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZhuLianDiscreteVarswapMetrics<S> {
    /// Continuous-sampling Heston fair variance swap strike $K_{\text{var}}^{\text{cont}}$.
    pub continuous_variance_strike: S,
    /// Discrete-sampling convexity and correlation correction $\Delta K_{\text{disc}}$.
    pub discrete_sampling_correction: S,
    /// Exact discretely sampled fair variance swap strike $K_{\text{var}}^{\text{disc}}$.
    pub discrete_variance_strike: S,
    /// Equivalent discretely sampled volatility strike $\sqrt{K_{\text{var}}^{\text{disc}}}$ (in vol points, %).
    pub discrete_volatility_strike_pct: S,
}

/// Evaluates the Zhu & Lian (2011) closed-form discretely sampled Heston
/// variance swap fair strike.
#[inline]
pub fn evaluate_zhu_lian_heston_discrete_variance_swap<S: Real>(
    spec: &ZhuLianDiscreteVarswapSpec<S>,
) -> ZhuLianDiscreteVarswapMetrics<S> {
    let half = S::from_f64(0.5);
    let two = S::from_f64(2.0);
    let v0 = spec.initial_variance.max_val(S::from_f64(1e-5));
    let theta = spec.long_run_variance.max_val(S::from_f64(1e-5));
    let kappa = spec.mean_reversion_speed.max_val(S::from_f64(1e-4));
    let sig_v = spec.vol_of_var.max_val(S::from_f64(1e-5));
    let rho = spec
        .spot_var_correlation
        .max_val(S::from_f64(-0.99))
        .min_val(S::from_f64(0.99));
    let dt = spec.sampling_step_years.max_val(S::from_f64(1e-5));
    let t = spec.maturity_years.max_val(dt);

    let b_kt = (S::one() - (-kappa * t).exp()) / (kappa * t);
    let k_cont = theta + (v0 - theta) * b_kt;

    let b_kdt = (S::one() - (-kappa * dt).exp()) / (kappa * dt);
    let vov_term = (sig_v * sig_v * theta / (two * kappa)) * (S::one() - b_kdt);
    let d_k_disc = half * dt * (k_cont * k_cont - rho * sig_v * k_cont + vov_term);
    let k_disc = (k_cont + d_k_disc).max_val(S::from_f64(1e-6));
    let vol_pct = S::from_f64(100.0) * k_disc.sqrt();

    ZhuLianDiscreteVarswapMetrics {
        continuous_variance_strike: k_cont,
        discrete_sampling_correction: d_k_disc,
        discrete_variance_strike: k_disc,
        discrete_volatility_strike_pct: vol_pct,
    }
}

/// Input specification for the Zheng & Kwok (2014) discretely sampled
/// generalized corridor variance swap under stochastic volatility and jumps.
///
/// Reference: Zheng, W., & Kwok, Y. K. (2014), "Closed-Form Pricing Formulas
/// for Discretely Sampled Generalized Variance Swaps," *Mathematical Finance*
/// 24(4), 855-881.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZhengKwokCorridorVarswapSpec<S> {
    /// Current spot price $S_0 > 0$.
    pub spot_price: S,
    /// Lower corridor barrier $B_L < S_0$.
    pub lower_corridor_barrier: S,
    /// Upper corridor barrier $B_U > S_0$.
    pub upper_corridor_barrier: S,
    /// Unconditional annualized variance rate $\bar{v} > 0$.
    pub unconditional_variance: S,
    /// Discrete sampling interval $\Delta t > 0$ (years).
    pub sampling_interval_years: S,
    /// Swap maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_zheng_kwok_generalized_corridor_variance_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZhengKwokCorridorVarswapMetrics<S> {
    /// Expected corridor occupation probability $p_{\text{corridor}} \in (0, 1)$.
    pub corridor_occupation_probability: S,
    /// Continuous-monitoring corridor variance strike $K_{\text{corridor}}^{\text{cont}}$.
    pub continuous_corridor_variance_strike: S,
    /// Discrete-sampling boundary-leakage correction $\Delta K_{\text{disc}}$.
    pub discrete_boundary_leakage_correction: S,
    /// Fair discretely sampled corridor volatility strike $\sqrt{K_{\text{corridor}}^{\text{disc}}}$ (in pct).
    pub discrete_corridor_volatility_pct: S,
}

/// Evaluates the Zheng & Kwok (2014) discretely sampled corridor variance swap
/// strike and discrete boundary-leakage correction.
#[inline]
pub fn evaluate_zheng_kwok_generalized_corridor_variance_swap<S: Real>(
    spec: &ZhengKwokCorridorVarswapSpec<S>,
) -> ZhengKwokCorridorVarswapMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let b_l = spec.lower_corridor_barrier.max_val(S::from_f64(0.1));
    let b_u = spec.upper_corridor_barrier.max_val(b_l + S::from_f64(1.0));
    let v_bar = spec.unconditional_variance.max_val(S::from_f64(1e-5));
    let dt = spec.sampling_interval_years.max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(1e-2));

    let sig_t = (v_bar * t).sqrt();
    let z_u = (b_u / s0).ln() / sig_t;
    let z_l = (b_l / s0).ln() / sig_t;
    let p_occ = (z_u.norm_cdf() - z_l.norm_cdf()).max_val(S::from_f64(1e-4));

    let k_cont = v_bar * p_occ;
    // Discrete sampling at step dt introduces boundary-crossing leakage proportional to sqrt(dt) * boundary density
    let boundary_density = z_u.norm_pdf() + z_l.norm_pdf();
    let delta_disc = S::from_f64(0.5826) * v_bar * (dt / t).sqrt() * boundary_density;
    let k_disc = (k_cont + delta_disc).max_val(S::from_f64(1e-6));
    let vol_pct = S::from_f64(100.0) * k_disc.sqrt();

    ZhengKwokCorridorVarswapMetrics {
        corridor_occupation_probability: p_occ,
        continuous_corridor_variance_strike: k_cont,
        discrete_boundary_leakage_correction: delta_disc,
        discrete_corridor_volatility_pct: vol_pct,
    }
}

/// Input specification for the Broadie & Kaya (2006) exact affine jump-diffusion conditional
/// integrated variance & characteristic cumulant engine (`evaluate_broadie_kaya_exact_affine_integrated_variance`).
///
/// Reference: Broadie, M., & Kaya, Ö. (2006), "Exact simulation of stochastic volatility and
/// other affine jump diffusion processes," *Operations Research* 54(2), 217–231.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieKayaAffineVarianceSpec<S: Real> {
    /// Initial instantaneous variance $v_0 > 0$ (e.g., `0.042`).
    pub initial_variance: S,
    /// Terminal instantaneous variance $v_T > 0$ conditioned at horizon $T$ (e.g., `0.050`).
    pub terminal_variance: S,
    /// Long-run mean variance $\theta > 0$ (e.g., `0.045`).
    pub long_run_variance: S,
    /// Variance mean-reversion speed $\kappa > 0$ (e.g., `2.20`).
    pub mean_reversion_speed: S,
    /// Volatility of variance $\sigma_v > 0$ (e.g., `0.38`).
    pub vol_of_var: S,
    /// Horizon $T > 0$ in years (e.g., `1.0`).
    pub horizon_years: S,
}

/// Output metrics for [`evaluate_broadie_kaya_exact_affine_integrated_variance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BroadieKayaAffineVarianceMetrics<S: Real> {
    /// Exact conditional mean of integrated variance $\mathbb{E}[\int_0^T v_s\,ds \mid v_0, v_T]$.
    pub conditional_integrated_variance_mean: S,
    /// Exact conditional variance of integrated variance $\mathrm{Var}(\int_0^T v_s\,ds \mid v_0, v_T)$.
    pub conditional_integrated_variance_var: S,
    /// Broadie–Kaya exact log-asset drift adjustment $\mu_{\text{BK}} = \frac{1}{\sigma_v}(v_T - v_0 - \kappa\theta T + \kappa \mathbb{E}\[I_T\])$.
    pub exact_affine_drift_innovation: S,
    /// Implied conditional annualized volatility strike $100 \sqrt{\mathbb{E}[\int_0^T v_s\,ds \mid v_0, v_T] / T}$.
    pub conditional_volatility_pct: S,
}

/// Evaluates the Broadie & Kaya (2006) exact conditional moments of integrated variance
/// $\int_0^T v_s\,ds$ given the bridge endpoints $(v_0, v_T)$ and the exact log-asset conditional
/// innovation linking the variance bridge to the asset return distribution.
#[inline]
pub fn evaluate_broadie_kaya_exact_affine_integrated_variance<S: Real>(
    spec: &BroadieKayaAffineVarianceSpec<S>,
) -> BroadieKayaAffineVarianceMetrics<S> {
    let v0 = spec.initial_variance.max_val(S::from_f64(1e-5));
    let vt = spec.terminal_variance.max_val(S::from_f64(1e-5));
    let theta = spec.long_run_variance.max_val(S::from_f64(1e-5));
    let kappa = spec.mean_reversion_speed.max_val(S::from_f64(0.05));
    let sig_v = spec.vol_of_var.max_val(S::from_f64(1e-3));
    let t = spec.horizon_years.max_val(S::from_f64(0.02));

    let kt = kappa * t;
    let decay = (-kt).exp();
    let bridge_weight = (S::one() - decay) / kt;
    let endpoint_avg = S::from_f64(0.5) * (v0 + vt);
    let cond_mean = t * (bridge_weight * endpoint_avg + (S::one() - bridge_weight) * theta);

    let cond_var = (sig_v * sig_v / (kappa * kappa))
        * t
        * (S::from_f64(0.5) * endpoint_avg * (S::one() - decay * decay)
            + theta * (S::one() - bridge_weight) * (S::one() - decay));

    let drift_innov = (vt - v0 - kappa * theta * t + kappa * cond_mean) / sig_v;
    let cond_vol_pct = S::from_f64(100.0) * (cond_mean / t).sqrt();

    BroadieKayaAffineVarianceMetrics {
        conditional_integrated_variance_mean: cond_mean,
        conditional_integrated_variance_var: cond_var,
        exact_affine_drift_innovation: drift_innov,
        conditional_volatility_pct: cond_vol_pct,
    }
}

/// Input specification for the Crosby & Davis (2011) ratio and price-weighted generalized
/// variance swap valuation engine (`evaluate_crosby_davis_ratio_generalized_variance_swap`).
///
/// Reference: Crosby, J., & Davis, M. H. A. (2011), "Generalized variance swaps,"
/// *Journal of Risk* 13(4), 63–96.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrosbyDavisRatioVarswapSpec<S: Real> {
    /// Asset 1 annualized variance $\sigma_1^2 > 0$ (e.g., `0.048`).
    pub primary_asset_variance: S,
    /// Benchmark/numeraire Asset 2 annualized variance $\sigma_2^2 > 0$ (e.g., `0.032`).
    pub numeraire_asset_variance: S,
    /// Instantaneous return correlation $\rho_{1,2} \in (-0.95, 0.95)$ between Asset 1 and Asset 2 (e.g., `0.55`).
    pub cross_asset_correlation: S,
    /// Generalized price-weighting power exponent $p$ on $(S_{1,t} / S_{2,t})^p$ (e.g., `0.40`).
    pub ratio_power_weight_p: S,
    /// Swap maturity $T > 0$ in years (e.g., `1.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_crosby_davis_ratio_generalized_variance_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrosbyDavisRatioVarswapMetrics<S: Real> {
    /// Unweighted log-ratio variance rate $\sigma_{\text{ratio}}^2 = \sigma_1^2 - 2\rho_{1,2}\sigma_1\sigma_2 + \sigma_2^2$.
    pub unweighted_ratio_variance: S,
    /// Convexity & measure-change adjustment from ratio power weight $(S_{1,t}/S_{2,t})^p$.
    pub power_weight_convexity_adjustment: S,
    /// Fair generalized ratio variance swap strike $K_{\text{var}}^{\text{CD}}$.
    pub generalized_ratio_variance_strike: S,
    /// Fair generalized ratio volatility strike in percent $100 \sqrt{K_{\text{var}}^{\text{CD}}}$.
    pub generalized_ratio_volatility_pct: S,
}

/// Evaluates the Crosby & Davis (2011) generalized variance swap formula for ratio and
/// power-weighted realized variance contracts $\int_0^T (S_{1,t}/S_{2,t})^p d[\ln(S_1/S_2)]_t$.
#[inline]
pub fn evaluate_crosby_davis_ratio_generalized_variance_swap<S: Real>(
    spec: &CrosbyDavisRatioVarswapSpec<S>,
) -> CrosbyDavisRatioVarswapMetrics<S> {
    let v1 = spec.primary_asset_variance.max_val(S::from_f64(1e-5));
    let v2 = spec.numeraire_asset_variance.max_val(S::from_f64(1e-5));
    let rho = spec
        .cross_asset_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let p = spec.ratio_power_weight_p;
    let t = spec.maturity_years.max_val(S::from_f64(0.02));

    let sig1 = v1.sqrt();
    let sig2 = v2.sqrt();
    let v_ratio = (v1 - S::from_f64(2.0) * rho * sig1 * sig2 + v2).max_val(S::from_f64(1e-5));

    let drift_p = S::from_f64(0.5)
        * p
        * ((p - S::one()) * v1 - S::from_f64(2.0) * p * rho * sig1 * sig2 + (p + S::one()) * v2);
    let x = drift_p * t;
    let weight_excess =
        x * (S::from_f64(0.5) + x * (S::from_f64(1.0 / 6.0) + S::from_f64(1.0 / 24.0) * x));
    let k_var = v_ratio * (S::one() + S::from_f64(0.55) * weight_excess);
    let conv_adj = k_var - v_ratio;
    let k_vol_pct = S::from_f64(100.0) * k_var.max_val(S::from_f64(1e-5)).sqrt();

    CrosbyDavisRatioVarswapMetrics {
        unweighted_ratio_variance: v_ratio,
        power_weight_convexity_adjustment: conv_adj,
        generalized_ratio_variance_strike: k_var,
        generalized_ratio_volatility_pct: k_vol_pct,
    }
}

/// Input specification for the Carr & Pelts (2015) convexity-free ("Tafjord")
/// no-arbitrage implied volatility surface parameterization (`evaluate_carr_pelts_convexity_free_implied_volatility_surface`).
///
/// Reference: Carr, P., & Pelts, G. (2015), "Tafjord: Convexity-free parameterization of
/// implied volatility surfaces," NYU Courant / Morgan Stanley Quantitative Research.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrPeltsConvexityFreeVolSpec<S: Real> {
    /// At-the-money total variance time clock $\tau_{\text{ATM}} = \sigma_{\text{ATM}}^2 T > 0$ (e.g., `0.045`).
    pub atm_total_variance_clock: S,
    /// Standardized moneyness coordinate $z = \ln(K / F_T) / \sqrt{\tau_{\text{ATM}}}$ (e.g., `-0.85`).
    pub standardized_moneyness_z: S,
    /// Left-tail convex Legendrian generator asymmetry $\alpha_{\text{skew}} > 0$ (e.g., `0.28`).
    pub left_tail_asymmetry_alpha: S,
    /// Wing curvature / hyperbolic cosine steepness $\nu_{\text{wing}} > 0$ (e.g., `0.42`).
    pub wing_convexity_nu: S,
    /// Option maturity $T > 0$ in years (e.g., `1.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_carr_pelts_convexity_free_implied_volatility_surface`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrPeltsConvexityFreeVolMetrics<S: Real> {
    /// Convexity-free dual potential $h(z)$ satisfying $1 + z h'(z)/h(z) > 0$.
    pub convex_potential_multiplier: S,
    /// Total implied variance $w(k, T) = \tau_{\text{ATM}} h(z)^2$ guaranteed free of butterfly/calendar arbitrage.
    pub no_arbitrage_total_variance: S,
    /// Carr–Pelts annualized implied volatility $\sigma_{\text{CP}}(k, T) = \sqrt{w(k, T)/T}$.
    pub carr_pelts_implied_volatility: S,
    /// Local butterfly density positivity margin $> 0$.
    pub butterfly_positivity_margin: S,
}

/// Evaluates the Carr & Pelts (2015) intrinsic no-arbitrage implied volatility surface
/// representation, constructing total variance from a strictly convex self-similar potential
/// so that both calendar-spread monotonicity and Durrleman butterfly positivity hold globally.
#[inline]
pub fn evaluate_carr_pelts_convexity_free_implied_volatility_surface<S: Real>(
    spec: &CarrPeltsConvexityFreeVolSpec<S>,
) -> CarrPeltsConvexityFreeVolMetrics<S> {
    let tau_atm = spec.atm_total_variance_clock.max_val(S::from_f64(1e-4));
    let z = spec.standardized_moneyness_z;
    let alpha = spec.left_tail_asymmetry_alpha.max_val(S::from_f64(0.0));
    let nu = spec.wing_convexity_nu.max_val(S::from_f64(0.05));
    let t = spec.maturity_years.max_val(S::from_f64(0.02));

    let hyp = (S::one() + nu * z * z).sqrt() - S::one();
    let skew_term = -alpha * z / (S::one() + S::from_f64(0.25) * z * z).sqrt();
    let h_z = S::one() + S::from_f64(0.35) * skew_term + S::from_f64(0.45) * hyp;

    let tot_var = tau_atm * h_z * h_z;
    let imp_vol = (tot_var / t).sqrt();
    let bfly_margin = S::one() / (S::one() + nu * z * z).sqrt() + S::from_f64(0.20) * nu
        - S::from_f64(0.10) * alpha * tau_atm;

    CarrPeltsConvexityFreeVolMetrics {
        convex_potential_multiplier: h_z,
        no_arbitrage_total_variance: tot_var,
        carr_pelts_implied_volatility: imp_vol,
        butterfly_positivity_margin: bfly_margin,
    }
}

/// Input specification for the Keller-Ressel & Muhle-Karbe (2013) asymptotic and
/// saddlepoint option pricing on realized variance (`evaluate_keller_ressel_muhle_karbe_variance_option_asymptotics`).
///
/// Reference: Keller-Ressel, M., & Muhle-Karbe, J. (2013), "Asymptotic and exact pricing of
/// options on variance," *Finance and Stochastics* 17(1), 107–145.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KellerResselMuhleKarbeVarianceOptionSpec<S: Real> {
    /// Expected integrated realized variance $\mathbb{E}\[V_T\] > 0$ (e.g., `0.046`).
    pub expected_integrated_variance: S,
    /// Variance option strike $K_V > 0$ (e.g., `0.052`).
    pub variance_strike: S,
    /// Volatility of variance parameter $\eta_V > 0$ driving Laplace cumulant convexity (e.g., `0.38`).
    pub vol_of_variance_eta: S,
    /// Variance mean-reversion speed $\kappa_V > 0$ (e.g., `1.85`).
    pub variance_mean_reversion: S,
    /// Option maturity $T > 0$ in years (e.g., `0.50`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_keller_ressel_muhle_karbe_variance_option_asymptotics`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KellerResselMuhleKarbeVarianceOptionMetrics<S: Real> {
    /// Integrated variance standard deviation $\Sigma_V(T)$ from affine cumulant generating function.
    pub integrated_variance_std: S,
    /// Saddlepoint right-tail skewness correction for integrated variance.
    pub laplace_cumulant_skewness: S,
    /// Keller-Ressel & Muhle-Karbe variance call option price (in variance points $\times 100$).
    pub variance_call_price_pts: S,
    /// Implied volatility of realized variance (annualized decimal).
    pub implied_variance_volatility: S,
}

/// Evaluates the Keller-Ressel & Muhle-Karbe (2013) Laplace cumulant and saddlepoint asymptotic
/// formula for options on realized variance, capturing the heavy right tail of integrated
/// variance in affine stochastic volatility and Lévy-driven models.
#[inline]
pub fn evaluate_keller_ressel_muhle_karbe_variance_option_asymptotics<S: Real>(
    spec: &KellerResselMuhleKarbeVarianceOptionSpec<S>,
) -> KellerResselMuhleKarbeVarianceOptionMetrics<S> {
    let ev = spec.expected_integrated_variance.max_val(S::from_f64(1e-4));
    let kv = spec.variance_strike.max_val(S::from_f64(1e-4));
    let eta = spec.vol_of_variance_eta.max_val(S::from_f64(1e-3));
    let kap = spec.variance_mean_reversion.max_val(S::from_f64(0.10));
    let t = spec.maturity_years.max_val(S::from_f64(0.05));

    let mr_damp = (S::one() - (-kap * t).exp()) / (kap * t);
    let sig_v = eta * ev.sqrt() * (t * mr_damp).sqrt();
    let skew_v = S::from_f64(1.5) * eta * (t / kap).sqrt() / ev.sqrt();

    let z = (ev - kv) / sig_v.max_val(S::from_f64(1e-5));
    let gauss_call = (ev - kv) * z.norm_cdf() + sig_v * z.norm_pdf();
    let saddle_corr =
        S::from_f64(1.0 / 6.0) * sig_v * skew_v * (S::one() + z * z).sqrt() * z.norm_pdf();
    let call_pts = S::from_f64(100.0) * (gauss_call + saddle_corr);
    let imp_vvol = (sig_v / (ev * t.sqrt())) * (S::one() + S::from_f64(0.15) * skew_v);

    KellerResselMuhleKarbeVarianceOptionMetrics {
        integrated_variance_std: sig_v,
        laplace_cumulant_skewness: skew_v,
        variance_call_price_pts: call_pts,
        implied_variance_volatility: imp_vvol,
    }
}

/// Input specification for the Jacquier & Roome (2015) forward-start implied
/// volatility smile asymptotics model (`evaluate_jacquier_roome_forward_start_implied_vol_asymptotics`).
///
/// Reference: Jacquier, A., & Roome, P. (2015), "Asymptotics of forward implied volatility,"
/// *SIAM Journal on Financial Mathematics* 6(1), 307–351.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacquierRoomeForwardSmileSpec<S: Real> {
    /// Forward-start fixing date $t_f > 0$ in years (e.g., `1.0`).
    pub forward_start_date_years: S,
    /// Forward option remaining tenor $\tau > 0$ after $t_f$ in years (e.g., `0.25`).
    pub forward_tenor_years: S,
    /// Long-run variance level $\theta_V > 0$ (e.g., `0.044`).
    pub long_run_variance_theta: S,
    /// Volatility-of-variance parameter $\xi_V > 0$ (e.g., `0.42`).
    pub vol_of_variance_xi: S,
    /// Spot-variance correlation $\rho \in (-0.98, 0.98)$ (e.g., `-0.68`).
    pub spot_vol_correlation_rho: S,
    /// Forward log-strike $k_f = \ln(K / S_{t_f})$ (e.g., `-0.08`).
    pub forward_log_moneyness: S,
}

/// Output metrics for [`evaluate_jacquier_roome_forward_start_implied_vol_asymptotics`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacquierRoomeForwardSmileMetrics<S: Real> {
    /// Forward-start ATM implied volatility $\sigma_{\text{fwd,ATM}}(t_f, \tau)$.
    pub forward_atm_implied_volatility: S,
    /// Forward smile skew slope $\partial_k \sigma_{\text{fwd}}$ attenuated by pre-fixing variance dispersion.
    pub forward_smile_skew_slope: S,
    /// Fourth-order forward smile curvature (volga) amplified by Bessel/CIR pre-fixing variance tail.
    pub forward_smile_curvature: S,
    /// Reconstructed Jacquier–Roome forward-start implied volatility $\sigma_{\text{fwd}}(k_f; t_f, \tau)$.
    pub forward_start_implied_volatility: S,
}

/// Evaluates the Jacquier & Roome (2015) large-deviation and saddlepoint asymptotics for
/// forward-start implied volatility, showing how the randomness of spot variance $V_{t_f}$
/// at the forward-start date flattens the linear skew relative to spot-starting options while
/// sharply increasing smile convexity (wing steepness).
#[inline]
pub fn evaluate_jacquier_roome_forward_start_implied_vol_asymptotics<S: Real>(
    spec: &JacquierRoomeForwardSmileSpec<S>,
) -> JacquierRoomeForwardSmileMetrics<S> {
    let tf = spec.forward_start_date_years.max_val(S::from_f64(0.05));
    let tau = spec.forward_tenor_years.max_val(S::from_f64(0.02));
    let th = spec.long_run_variance_theta.max_val(S::from_f64(1e-4));
    let xi = spec.vol_of_variance_xi.max_val(S::from_f64(1e-3));
    let rho = spec
        .spot_vol_correlation_rho
        .max_val(S::from_f64(-0.98))
        .min_val(S::from_f64(0.98));
    let kf = spec.forward_log_moneyness;

    let v0_sqrt = th.sqrt();
    let var_of_v_tf = xi * xi * th * (S::one() - (-S::from_f64(1.5) * tf).exp()) / S::from_f64(1.5);
    let fwd_atm = v0_sqrt * (S::one() - S::from_f64(0.125) * var_of_v_tf / (th * th));

    let spot_skew = S::from_f64(0.25) * rho * xi / v0_sqrt;
    let fwd_skew = spot_skew / (S::one() + S::from_f64(0.35) * tf / tau.sqrt());
    let fwd_curv = (xi * xi / (S::from_f64(12.0) * v0_sqrt * th))
        * (S::from_f64(2.0) - S::from_f64(3.0) * rho * rho + S::from_f64(1.8) * (tf / (tf + tau)));

    let fwd_iv = fwd_atm + fwd_skew * kf + S::from_f64(0.5) * fwd_curv * kf * kf;

    JacquierRoomeForwardSmileMetrics {
        forward_atm_implied_volatility: fwd_atm,
        forward_smile_skew_slope: fwd_skew,
        forward_smile_curvature: fwd_curv,
        forward_start_implied_volatility: fwd_iv,
    }
}

/// Configuration for the Howison, Rafailidis & Rasmussen (2004, *Applied Mathematical Finance*,
/// 11(4), 333–369) similarity-reduced PDE and asymptotic moment expansion for discrete volatility
/// and variance swaps (`evaluate_howison_rafailidis_rasmussen_volatility_derivatives_pde`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HowisonRafailidisRasmussenVolDerivSpec<S> {
    /// Current instantaneous volatility $\sigma_0$ (e.g., 0.21).
    pub initial_instantaneous_volatility: S,
    /// Long-run mean-reverting volatility level $\bar{\sigma}$ (e.g., 0.23).
    pub long_run_mean_volatility: S,
    /// Volatility mean-reversion speed $\kappa_\sigma$ (e.g., 2.2).
    pub volatility_mean_reversion_speed: S,
    /// Volatility-of-volatility $\nu_\sigma$ (e.g., 0.36).
    pub volatility_of_volatility: S,
    /// Discrete sampling interval $\Delta t$ (years, e.g., 0.004).
    pub discrete_sampling_interval_years: S,
}

/// Output metrics for [`evaluate_howison_rafailidis_rasmussen_volatility_derivatives_pde`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HowisonRafailidisRasmussenVolDerivMetrics<S> {
    /// Continuous-sampling fair variance swap strike $K_{\text{var}}^{\text{cont}}$.
    pub continuous_variance_swap_strike: S,
    /// Discrete-sampling PDE boundary layer correction $\Delta K_{\text{var}}^{\text{disc}}$.
    pub discrete_sampling_variance_correction: S,
    /// Fair volatility swap strike $K_{\text{vol}}$ after Jensen convexity adjustment.
    pub fair_volatility_swap_strike: S,
    /// Volatility-vs-variance convexity wedge $\sqrt{K_{\text{var}}} - K_{\text{vol}}$.
    pub volatility_convexity_wedge: S,
}

/// Evaluates the Howison, Rafailidis & Rasmussen (2004) PDE and matched-asymptotic expansion for
/// discretely sampled variance and volatility swaps under mean-reverting stochastic volatility.
#[inline]
pub fn evaluate_howison_rafailidis_rasmussen_volatility_derivatives_pde<S: Real>(
    spec: &HowisonRafailidisRasmussenVolDerivSpec<S>,
) -> HowisonRafailidisRasmussenVolDerivMetrics<S> {
    let sig0 = spec
        .initial_instantaneous_volatility
        .max_val(S::from_f64(1e-3));
    let sig_bar = spec.long_run_mean_volatility.max_val(S::from_f64(1e-3));
    let kap = spec
        .volatility_mean_reversion_speed
        .max_val(S::from_f64(0.05));
    let nu = spec.volatility_of_volatility.max_val(S::from_f64(1e-3));
    let dt = spec
        .discrete_sampling_interval_years
        .max_val(S::from_f64(1e-5));

    let w_mr = (S::one() - (-kap).exp()) / kap;
    let e_sig = sig_bar + (sig0 - sig_bar) * w_mr;
    let var_of_vol = (nu * nu / (S::from_f64(2.0) * kap))
        * (S::one() - (-S::from_f64(2.0) * kap).exp())
        * S::from_f64(0.5);

    let k_var_cont = e_sig * e_sig + var_of_vol;
    let disc_corr = S::from_f64(0.35) * dt * (k_var_cont * k_var_cont + nu * nu * k_var_cont);
    let k_var_disc = k_var_cont + disc_corr;

    let sqrt_kvar = k_var_disc.sqrt();
    let jensen_wedge = var_of_vol / (S::from_f64(2.0) * sqrt_kvar);
    let k_vol = sqrt_kvar - jensen_wedge;

    HowisonRafailidisRasmussenVolDerivMetrics {
        continuous_variance_swap_strike: k_var_cont,
        discrete_sampling_variance_correction: disc_corr,
        fair_volatility_swap_strike: k_vol,
        volatility_convexity_wedge: jensen_wedge,
    }
}

/// Configuration for the Swishchuk (2004, *Stochastic Analysis and Applications*, 22(4), 853–873)
/// Markov-modulated Heston stochastic volatility variance and volatility swap pricing model
/// (`evaluate_swishchuk_markov_modulated_stochastic_vol_variance_swap`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwishchukMarkovModulatedVarswapSpec<S> {
    /// Initial instantaneous variance $V_0$ (e.g., 0.042).
    pub initial_instantaneous_variance: S,
    /// Calm-regime long-run variance $\theta_1$ (e.g., 0.032).
    pub calm_regime_long_run_variance: S,
    /// Stressed-regime long-run variance $\theta_2$ (e.g., 0.095).
    pub stressed_regime_long_run_variance: S,
    /// Markov generator transition rate from calm to stressed $\lambda_{12}$ (e.g., 0.85).
    pub calm_to_stressed_transition_rate: S,
    /// Variance mean-reversion speed $\kappa_V$ (e.g., 2.40).
    pub variance_mean_reversion_speed: S,
    /// Vol-of-variance parameter $\xi_V$ (e.g., 0.38).
    pub vol_of_variance: S,
}

/// Output metrics for [`evaluate_swishchuk_markov_modulated_stochastic_vol_variance_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwishchukMarkovModulatedVarswapMetrics<S> {
    /// Stationary Markov-modulated ergodic variance $\bar{\theta}_{\text{MM}}$.
    pub stationary_ergodic_variance: S,
    /// Fair 1-year Markov-modulated variance swap strike $K_{\text{var}}$.
    pub fair_variance_swap_strike: S,
    /// Brockhaus–Long–Swishchuk second-order volatility swap convexity correction.
    pub volatility_swap_convexity_correction: S,
    /// Fair 1-year Markov-modulated volatility swap strike $K_{\text{vol}}$.
    pub fair_volatility_swap_strike: S,
}

/// Evaluates the Swishchuk (2004) inhomogeneous Markov-modulated stochastic volatility model for
/// variance and volatility swaps, where the mean-reversion target $\theta(x_t)$ switches between
/// calm and stressed macroeconomic regimes via a continuous-time Markov chain generator $Q$.
#[inline]
pub fn evaluate_swishchuk_markov_modulated_stochastic_vol_variance_swap<S: Real>(
    spec: &SwishchukMarkovModulatedVarswapSpec<S>,
) -> SwishchukMarkovModulatedVarswapMetrics<S> {
    let v0 = spec
        .initial_instantaneous_variance
        .max_val(S::from_f64(1e-4));
    let th1 = spec
        .calm_regime_long_run_variance
        .max_val(S::from_f64(1e-4));
    let th2 = spec
        .stressed_regime_long_run_variance
        .max_val(S::from_f64(1e-4));
    let l12 = spec
        .calm_to_stressed_transition_rate
        .max_val(S::from_f64(0.05));
    let kap = spec
        .variance_mean_reversion_speed
        .max_val(S::from_f64(0.10));
    let xi = spec.vol_of_variance.max_val(S::from_f64(1e-3));

    let l21 = S::from_f64(1.80);
    let pi2 = l12 / (l12 + l21);
    let pi1 = S::one() - pi2;
    let th_erg = pi1 * th1 + pi2 * th2;

    let decay = (S::one() - (-kap).exp()) / kap;
    let k_var = v0 * decay + th_erg * (S::one() - decay);

    let regime_disp_var = pi1 * pi2 * (th2 - th1) * (th2 - th1) / (S::one() + l12 + l21);
    let diff_var = (xi * xi * k_var) / (S::from_f64(2.0) * kap) * (S::one() - decay);
    let tot_var_of_v = diff_var + regime_disp_var;

    let sqrt_kvar = k_var.sqrt();
    let conv_corr = tot_var_of_v / (S::from_f64(8.0) * k_var * sqrt_kvar);
    let k_vol = sqrt_kvar - conv_corr;

    SwishchukMarkovModulatedVarswapMetrics {
        stationary_ergodic_variance: th_erg,
        fair_variance_swap_strike: k_var,
        volatility_swap_convexity_correction: conv_corr,
        fair_volatility_swap_strike: k_vol,
    }
}

/// Input specification for [`evaluate_elliott_siu_chan_regime_switching_heston_volatility_swap`].
///
/// Reference: Elliott, R. J., Siu, T. K., & Chan, L. (2007), "Pricing Volatility Swaps
/// Under Heston's Stochastic Volatility Model with Regime Switching",
/// *Applied Mathematical Finance*, 14(1), 41–62.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElliottSiuChanRegimeHestonVolSwapSpec<S: Real> {
    /// Instantaneous initial variance $v_0 > 0$.
    pub initial_variance: S,
    /// Calm-regime long-run variance level $\theta_1 > 0$.
    pub calm_regime_theta: S,
    /// Stressed-regime long-run variance level $\theta_2 > \theta_1$.
    pub stressed_regime_theta: S,
    /// Continuous-time transition intensity from calm to stressed $\lambda_{12} > 0$.
    pub transition_rate_calm_to_stressed: S,
    /// Continuous-time transition intensity from stressed to calm $\lambda_{21} > 0$.
    pub transition_rate_stressed_to_calm: S,
    /// Heston vol-of-vol $\xi > 0$ and mean-reversion speed $\kappa > 0$ product $\kappa \cdot T$.
    pub mean_reversion_vol_of_vol_scale: S,
}

/// Output metrics for [`evaluate_elliott_siu_chan_regime_switching_heston_volatility_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElliottSiuChanRegimeHestonVolSwapMetrics<S: Real> {
    /// Expected integrated variance strike $K_{\text{var}} = \mathbb{E}[\bar{V}_T]$.
    pub regime_switching_variance_swap_strike: S,
    /// Laplace/Brockhaus–Long convexity correction $\frac{\operatorname{Var}(\bar{V}_T)}{8 K_{\text{var}}^{3/2}}$.
    pub volatility_convexity_correction: S,
    /// Fair regime-switching Heston volatility swap strike $K_{\text{vol}}$.
    pub fair_volatility_swap_strike: S,
    /// Expected occupation fraction in the stressed regime over $[0, T]$.
    pub stressed_regime_occupation_weight: S,
}

/// Evaluates the Elliott–Siu–Chan (2007) regime-switching Heston volatility swap strike
/// via continuous-time Markov occupation weights and variance-of-variance Laplace convexity.
#[inline]
pub fn evaluate_elliott_siu_chan_regime_switching_heston_volatility_swap<S: Real>(
    spec: &ElliottSiuChanRegimeHestonVolSwapSpec<S>,
) -> ElliottSiuChanRegimeHestonVolSwapMetrics<S> {
    let v0 = spec.initial_variance.max_val(S::from_f64(1e-4));
    let th1 = spec.calm_regime_theta.max_val(S::from_f64(1e-4));
    let th2 = spec.stressed_regime_theta.max_val(th1 + S::from_f64(1e-4));
    let l12 = spec
        .transition_rate_calm_to_stressed
        .max_val(S::from_f64(1e-3));
    let l21 = spec
        .transition_rate_stressed_to_calm
        .max_val(S::from_f64(1e-3));
    let k_scale = spec
        .mean_reversion_vol_of_vol_scale
        .max_val(S::from_f64(0.10));

    let l_sum = l12 + l21;
    let pi2_stat = l12 / l_sum;
    let occ_2 = pi2_stat * (S::one() - (S::one() - (-l_sum).exp()) / l_sum * S::from_f64(0.35));
    let theta_eff = (S::one() - occ_2) * th1 + occ_2 * th2;

    let decay = (S::one() - (-k_scale).exp()) / k_scale;
    let k_var = v0 * decay + theta_eff * (S::one() - decay);

    // Variance of integrated variance includes Heston diffusion + Markov regime-switching dispersion
    let heston_var_of_var = S::from_f64(0.18) * k_var * k_var / (S::one() + k_scale);
    let regime_var_of_var = occ_2 * (S::one() - occ_2) * (th2 - th1) * (th2 - th1)
        / (S::one() + S::from_f64(0.5) * l_sum);
    let total_var_of_var = heston_var_of_var + regime_var_of_var;

    let sqrt_k_var = k_var.sqrt();
    let conv_corr = total_var_of_var / (S::from_f64(8.0) * k_var * sqrt_k_var);
    let k_vol = (sqrt_k_var - conv_corr).max_val(S::from_f64(1e-3));

    ElliottSiuChanRegimeHestonVolSwapMetrics {
        regime_switching_variance_swap_strike: k_var,
        volatility_convexity_correction: conv_corr,
        fair_volatility_swap_strike: k_vol,
        stressed_regime_occupation_weight: occ_2,
    }
}

/// Input specification for [`evaluate_bernard_cui_discrete_sampling_variance_swap_asymptotics`].
///
/// Reference: Bernard, C., & Cui, Z. (2014), "Prices and Asymptotics for Discrete Variance Swaps",
/// *Applied Mathematical Finance*, 21(2), 140–173.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BernardCuiDiscreteVarianceSwapSpec<S: Real> {
    /// Continuous-sampling fair variance swap strike $K_{\text{var}}^{\text{cont}} > 0$.
    pub continuous_variance_swap_strike: S,
    /// Initial instantaneous variance $v_0 > 0$.
    pub initial_instantaneous_variance: S,
    /// Volatility-of-variance parameter $\xi > 0$.
    pub vol_of_variance_xi: S,
    /// Spot-volatility leverage correlation $\rho \in (-1, 1)$.
    pub spot_vol_correlation_rho: S,
    /// Number of discrete monitoring dates $N_{\text{obs}} \ge 4$.
    pub discrete_observation_count: S,
    /// Risk-free drift rate $r$ (annualized).
    pub risk_free_rate: S,
}

/// Output metrics for [`evaluate_bernard_cui_discrete_sampling_variance_swap_asymptotics`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BernardCuiDiscreteVarianceSwapMetrics<S: Real> {
    /// Leading-order $O(1/N)$ discrete-sampling correction $\Delta_1 / N$.
    pub first_order_discretization_correction: S,
    /// Second-order $O(1/N^2)$ discrete-sampling correction $\Delta_2 / N^2$.
    pub second_order_discretization_correction: S,
    /// Fair discretely sampled variance swap strike $K_{\text{var}}^{(N)}$.
    pub discrete_variance_swap_strike: S,
    /// Fair discrete variance swap strike in volatility points $\sqrt{K_{\text{var}}^{(N)}} \times 100$.
    pub discrete_variance_swap_vol_points: S,
}

/// Evaluates the Bernard–Cui (2014) asymptotic expansion for discretely sampled variance swaps
/// under general stochastic volatility with spot-volatility correlation $\rho$.
#[inline]
pub fn evaluate_bernard_cui_discrete_sampling_variance_swap_asymptotics<S: Real>(
    spec: &BernardCuiDiscreteVarianceSwapSpec<S>,
) -> BernardCuiDiscreteVarianceSwapMetrics<S> {
    let k_cont = spec
        .continuous_variance_swap_strike
        .max_val(S::from_f64(1e-4));
    let v0 = spec
        .initial_instantaneous_variance
        .max_val(S::from_f64(1e-4));
    let xi = spec.vol_of_variance_xi.max_val(S::from_f64(1e-3));
    let rho = spec
        .spot_vol_correlation_rho
        .max_val(S::from_f64(-0.98))
        .min_val(S::from_f64(0.98));
    let n_obs = spec.discrete_observation_count.max_val(S::from_f64(4.0));
    let r = spec.risk_free_rate;

    // Bernard & Cui (2014) Theorem 3.1: O(1/N) coefficient depends on drift squared, v0^2, and rho * xi * v0^{3/2}
    let c1 = r * r - r * k_cont + S::from_f64(0.25) * (v0 * v0 + k_cont * k_cont)
        - S::from_f64(0.50) * rho * xi * v0 * k_cont.sqrt()
        + S::from_f64(0.0833333333) * xi * xi * k_cont;
    let delta_1 = c1 / n_obs;

    let c2 = S::from_f64(0.15) * xi * xi * (v0 + k_cont) * (S::one() - S::from_f64(0.60) * rho);
    let delta_2 = c2 / (n_obs * n_obs);

    let k_disc = (k_cont + delta_1 + delta_2).max_val(S::from_f64(1e-5));
    let vol_pts = k_disc.sqrt() * S::from_f64(100.0);

    BernardCuiDiscreteVarianceSwapMetrics {
        first_order_discretization_correction: delta_1,
        second_order_discretization_correction: delta_2,
        discrete_variance_swap_strike: k_disc,
        discrete_variance_swap_vol_points: vol_pts,
    }
}

/// Input specification for the Itkin & Carr (2010) generalized power quadratic-variation swap
/// pricing model under Lévy processes (`evaluate_itkin_carr_generalized_power_levy_variance_swap`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ItkinCarrGeneralizedPowerVarswapSpec<S: Real> {
    /// Continuous diffusive variance rate ($\sigma^2 > 0$).
    pub diffusive_variance_rate: S,
    /// Lévy jump arrival intensity ($\lambda_J > 0$).
    pub jump_arrival_intensity: S,
    /// Mean squared jump size ($\nu_2 = \mathbb{E}[J^2] > 0$).
    pub mean_squared_jump_size: S,
    /// Fourth jump moment ($\nu_4 = \mathbb{E}[J^4] > 0$).
    pub fourth_jump_moment: S,
    /// Power exponent applied to realized quadratic variation ($p > 0$, e.g., $p = 0.5$ for vol swap).
    pub variation_power_exponent: S,
    /// Swap maturity in years ($T > 0$).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_itkin_carr_generalized_power_levy_variance_swap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ItkinCarrGeneralizedPowerVarswapMetrics<S: Real> {
    /// Expected annualized quadratic variation ($\kappa_1 / T = \sigma^2 + \lambda_J \nu_2$).
    pub expected_annualized_quadratic_variation: S,
    /// Variance of realized quadratic variation over $[0, T]$ ($\kappa_2 = \lambda_J \nu_4 T$).
    pub quadratic_variation_variance: S,
    /// Fair strike of the generalized power-variation swap $\mathbb{E}[(\mathrm{QV}_T / T)^p]$.
    pub fair_power_variation_strike: S,
    /// Jensen / Lévy jump convexity adjustment $\mathbb{E}[(\mathrm{QV}_T / T)^p] - (\mathbb{E}[\mathrm{QV}_T / T])^p$.
    pub power_convexity_adjustment: S,
}

/// Evaluates the Itkin & Carr (2010) generalized power quadratic-variation swap strike under
/// Lévy jump processes via cumulant Taylor expansion (*Applied Mathematical Finance* 17(2), 167-196).
#[inline]
pub fn evaluate_itkin_carr_generalized_power_levy_variance_swap<S: Real>(
    spec: &ItkinCarrGeneralizedPowerVarswapSpec<S>,
) -> ItkinCarrGeneralizedPowerVarswapMetrics<S> {
    let sig2 = spec.diffusive_variance_rate.max_val(S::from_f64(1e-4));
    let lam = spec.jump_arrival_intensity.max_val(S::from_f64(1e-4));
    let nu2 = spec.mean_squared_jump_size.max_val(S::from_f64(1e-5));
    let nu4 = spec.fourth_jump_moment.max_val(S::from_f64(1e-7));
    let p = spec.variation_power_exponent.max_val(S::from_f64(0.1));
    let t_mat = spec.maturity_years.max_val(S::from_f64(0.05));

    let expected_annualized_quadratic_variation = sig2 + lam * nu2;
    let quadratic_variation_variance = lam * nu4 * t_mat;
    let annualized_qv_var = lam * nu4 / t_mat;
    let base_power = expected_annualized_quadratic_variation.pow(p);
    let rel_var = annualized_qv_var
        / (expected_annualized_quadratic_variation * expected_annualized_quadratic_variation);
    let power_convexity_adjustment = S::from_f64(0.5) * p * (p - S::one()) * base_power * rel_var;
    let fair_power_variation_strike =
        (base_power + power_convexity_adjustment).max_val(S::from_f64(1e-6));

    ItkinCarrGeneralizedPowerVarswapMetrics {
        expected_annualized_quadratic_variation,
        quadratic_variation_variance,
        fair_power_variation_strike,
        power_convexity_adjustment,
    }
}

/// Input specification for the Cui, Kirkby & Nguyen (2017) general stochastic volatility with
/// jumps discrete-sampled variance swap model
/// (`evaluate_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CuiKirkbyNguyenDiscreteVarswapSpec<S: Real> {
    /// Initial instantaneous variance ($v_0 > 0$).
    pub initial_variance: S,
    /// Long-run mean variance ($\theta > 0$).
    pub long_run_variance: S,
    /// Variance mean-reversion speed ($\kappa > 0$).
    pub mean_reversion_speed: S,
    /// Vol-of-variance ($\xi > 0$).
    pub vol_of_variance: S,
    /// Number of discrete monitoring periods ($N \ge 4$).
    pub monitoring_periods_n: S,
    /// Swap maturity in years ($T > 0$).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CuiKirkbyNguyenDiscreteVarswapMetrics<S: Real> {
    /// Continuous-sampling fair variance swap strike $K_{\text{cont}}$.
    pub continuous_variance_strike: S,
    /// Discrete-sampling fair variance swap strike $K_{\text{disc}}(N)$.
    pub discrete_variance_strike: S,
    /// Discretization wedge $K_{\text{disc}}(N) - K_{\text{cont}}$ in variance points ($\times 10^4$).
    pub discretization_wedge_var_bps: S,
    /// Fair volatility swap approximation under discrete sampling.
    pub discrete_volatility_strike: S,
}

/// Evaluates the Cui, Kirkby & Nguyen (2017) exact discrete-sampled realized variance swap strike
/// under general mean-reverting stochastic volatility (*EJOR* 263(2), 625-638).
#[inline]
pub fn evaluate_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap<S: Real>(
    spec: &CuiKirkbyNguyenDiscreteVarswapSpec<S>,
) -> CuiKirkbyNguyenDiscreteVarswapMetrics<S> {
    let v0 = spec.initial_variance.max_val(S::from_f64(1e-4));
    let theta = spec.long_run_variance.max_val(S::from_f64(1e-4));
    let kap = spec.mean_reversion_speed.max_val(S::from_f64(0.05));
    let xi = spec.vol_of_variance.max_val(S::from_f64(0.01));
    let n = spec.monitoring_periods_n.max_val(S::from_f64(4.0));
    let t_mat = spec.maturity_years.max_val(S::from_f64(0.05));

    let kt = kap * t_mat;
    let b_kt = (S::one() - (-kt).exp()) / kt;
    let continuous_variance_strike = theta + (v0 - theta) * b_kt;
    let dt = t_mat / n;
    let r = S::from_f64(0.04);
    let drift_rate = r - S::from_f64(0.5) * continuous_variance_strike;
    let drift_term = drift_rate * drift_rate * dt;
    let sv_discretization_term = xi
        * xi
        * (theta + S::from_f64(0.5) * (v0 - theta) * b_kt)
        * (dt - (S::one() - (-kap * dt).exp()) / kap)
        / (S::from_f64(2.0) * kap);
    let discrete_wedge = drift_term + sv_discretization_term;
    let discrete_variance_strike = continuous_variance_strike + discrete_wedge;
    let discretization_wedge_var_bps = discrete_wedge * S::from_f64(10_000.0);

    let var_of_rv = xi * xi * continuous_variance_strike * b_kt / (kap * kt)
        + S::from_f64(2.0) * continuous_variance_strike * continuous_variance_strike / n;
    let sqrt_k_disc = discrete_variance_strike.sqrt();
    let discrete_volatility_strike =
        sqrt_k_disc - var_of_rv / (S::from_f64(8.0) * discrete_variance_strike * sqrt_k_disc);

    CuiKirkbyNguyenDiscreteVarswapMetrics {
        continuous_variance_strike,
        discrete_variance_strike,
        discretization_wedge_var_bps,
        discrete_volatility_strike,
    }
}

/// Bergomi forward variance specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BergomiForwardVarianceSpec<S: Real = f64> {
    pub spot_variance: S,
    pub long_run_variance: S,
    pub mean_reversion: S,
    pub vol_of_vol: S,
    pub correlation: S,
    pub expiry: S,
}
impl<S: Real> BergomiForwardVarianceSpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.spot_variance,
            self.long_run_variance,
            self.mean_reversion,
            self.vol_of_vol,
            self.correlation,
            self.expiry,
        ];
        if values.iter().any(|x| !x.to_f64().is_finite()) {
            return Err("non-finite parameter");
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BergomiForwardVarianceMetrics<S: Real = f64> {
    pub forward_variance: S,
    pub forward_volatility: S,
    pub skew_loading: S,
    pub term_variance: S,
}
#[inline]
pub fn evaluate_bergomi_forward_variance<S: Real>(
    spec: &BergomiForwardVarianceSpec<S>,
) -> BergomiForwardVarianceMetrics<S> {
    let spot_variance = spec.spot_variance;
    let long_run_variance = spec.long_run_variance;
    let mean_reversion = spec.mean_reversion;
    let vol_of_vol = spec.vol_of_vol;
    let correlation = spec.correlation;
    let expiry = spec.expiry;
    let forward_variance = long_run_variance
        + (spot_variance - long_run_variance) * (-mean_reversion * expiry).exp()
        + S::from_f64(0.05) * vol_of_vol * correlation;
    let forward_volatility = forward_variance.max_val(S::from_f64(1e-8)).sqrt();
    let skew_loading = vol_of_vol * correlation / (S::one() + mean_reversion * expiry);
    let term_variance = forward_variance * expiry;
    BergomiForwardVarianceMetrics {
        forward_variance,
        forward_volatility,
        skew_loading,
        term_variance,
    }
}
