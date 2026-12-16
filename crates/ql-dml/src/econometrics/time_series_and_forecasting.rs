//! Cointegration, structural breaks, regime switching, HAC/IV inference, predictive ability tests, GARCH, and copula models.

use ql_ad::Real;
use ql_math::{inv_norm_cdf, norm_cdf};

#[derive(Clone, Debug, PartialEq)]
pub struct WooldridgeGreene2slsDidSpec<T: Real = f64> {
    pub endogenous_x: Vec<T>,
    pub instrument_z: Vec<T>,
    pub outcome_y: Vec<T>,
    pub treated_pre_mean: T,
    pub treated_post_mean: T,
    pub control_pre_mean: T,
    pub control_post_mean: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WooldridgeGreene2slsDidReport<T: Real = f64> {
    pub ols_slope_beta: T,
    pub first_stage_instrument_pi1: T,
    pub first_stage_f_statistic: T,
    pub two_stage_ls_iv_beta: T,
    pub hausman_endogeneity_wedge: T,
    pub control_function_residual_coef: T,
    pub did_parallel_trend_counterfactual: T,
    pub did_treatment_effect_att: T,
}

pub fn evaluate_wooldridge_greene_2sls_iv_and_did<T: Real>(
    s: &WooldridgeGreene2slsDidSpec<T>,
) -> WooldridgeGreene2slsDidReport<T> {
    let n = s
        .endogenous_x
        .len()
        .min(s.instrument_z.len())
        .min(s.outcome_y.len());
    if n == 0 {
        return WooldridgeGreene2slsDidReport {
            ols_slope_beta: T::zero(),
            first_stage_instrument_pi1: T::zero(),
            first_stage_f_statistic: T::zero(),
            two_stage_ls_iv_beta: T::zero(),
            hausman_endogeneity_wedge: T::zero(),
            control_function_residual_coef: T::zero(),
            did_parallel_trend_counterfactual: s.treated_pre_mean + s.control_post_mean
                - s.control_pre_mean,
            did_treatment_effect_att: s.treated_post_mean
                - (s.treated_pre_mean + s.control_post_mean - s.control_pre_mean),
        };
    }
    let mut sum_x = T::zero();
    let mut sum_z = T::zero();
    let mut sum_y = T::zero();
    for i in 0..n {
        sum_x += s.endogenous_x[i];
        sum_z += s.instrument_z[i];
        sum_y += s.outcome_y[i];
    }
    let mx = sum_x / (n as f64);
    let mz = sum_z / (n as f64);
    let my = sum_y / (n as f64);
    let mut xx = T::zero();
    let mut zz = T::zero();
    let mut xz = T::zero();
    let mut xy = T::zero();
    let mut zy = T::zero();
    for i in 0..n {
        let x = s.endogenous_x[i] - mx;
        let z = s.instrument_z[i] - mz;
        let y = s.outcome_y[i] - my;
        xx += x * x;
        zz += z * z;
        xz += x * z;
        xy += x * y;
        zy += z * y;
    }
    let ols = xy / xx.max_val(T::from_f64(1e-12));
    let pi = xz / zz.max_val(T::from_f64(1e-12));
    let mut rss = T::zero();
    let mut vu = T::zero();
    let xz_safe = if xz.val() >= 0.0 {
        xz.max_val(T::from_f64(1e-12))
    } else {
        xz.min_val(T::from_f64(-1e-12))
    };
    let iv = zy / xz_safe;
    for i in 0..n {
        let x = s.endogenous_x[i] - mx;
        let vhat = x - pi * (s.instrument_z[i] - mz);
        let uhat = (s.outcome_y[i] - my) - iv * x;
        rss += vhat * vhat;
        vu += vhat * uhat;
    }
    let rss_safe = rss.max_val(T::from_f64(1e-12));
    let f = T::from_f64((n.saturating_sub(2).max(1)) as f64) * pi * pi * zz / rss_safe;
    let cf = vu / rss_safe;
    let counter = s.treated_pre_mean + s.control_post_mean - s.control_pre_mean;
    let att = s.treated_post_mean - counter;
    WooldridgeGreene2slsDidReport {
        ols_slope_beta: ols,
        first_stage_instrument_pi1: pi,
        first_stage_f_statistic: f,
        two_stage_ls_iv_beta: iv,
        hausman_endogeneity_wedge: ols - iv,
        control_function_residual_coef: cf,
        did_parallel_trend_counterfactual: counter,
        did_treatment_effect_att: att,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BayerPathSignatureChenLevyAreaSpec<T: Real = f64> {
    pub time_grid: Vec<T>,
    pub spot_path: Vec<T>,
    pub linear_functional_weights: [T; 6],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BayerPathSignatureChenLevyAreaReport<T: Real = f64> {
    pub sig1_time_increment: T,
    pub sig1_spot_increment: T,
    pub sig2_time_spot_12: T,
    pub sig2_spot_time_21: T,
    pub sig2_spot_spot_22: T,
    pub signed_levy_area: T,
    pub chen_identity_l1_error: T,
    pub shuffle_product_identity_error: T,
    pub signature_linear_payoff: T,
}

fn evaluate_bayer_path_signature_chen_and_levy_area_sig_segment_range<T: Real>(
    t: &[T],
    x: &[T],
    start: usize,
    end: usize,
) -> (T, T, T, T, T, T) {
    let mut s1 = T::zero();
    let mut s2 = T::zero();
    let mut s11 = T::zero();
    let mut s12 = T::zero();
    let mut s21 = T::zero();
    let mut s22 = T::zero();
    let half = T::from_f64(0.5);
    for k in start..end {
        let dt = t[k + 1] - t[k];
        let dx = x[k + 1] - x[k];
        s11 += s1 * dt + half * dt * dt;
        s12 += s1 * dx + half * dt * dx;
        s21 += s2 * dt + half * dx * dt;
        s22 += s2 * dx + half * dx * dx;
        s1 += dt;
        s2 += dx;
    }
    (s1, s2, s11, s12, s21, s22)
}

pub fn evaluate_bayer_path_signature_chen_and_levy_area<T: Real>(
    s: &BayerPathSignatureChenLevyAreaSpec<T>,
) -> BayerPathSignatureChenLevyAreaReport<T> {
    let m = s.time_grid.len().min(s.spot_path.len()).saturating_sub(1);
    let (s1, s2, s11, s12, s21, s22) =
        evaluate_bayer_path_signature_chen_and_levy_area_sig_segment_range(
            &s.time_grid,
            &s.spot_path,
            0,
            m,
        );
    let mid = m / 2;
    let (a1, a2, a11, a12, a21, a22) =
        evaluate_bayer_path_signature_chen_and_levy_area_sig_segment_range(
            &s.time_grid,
            &s.spot_path,
            0,
            mid,
        );
    let (b1, b2, b11, b12, b21, b22) =
        evaluate_bayer_path_signature_chen_and_levy_area_sig_segment_range(
            &s.time_grid,
            &s.spot_path,
            mid,
            m,
        );
    let c11 = s11 - (a11 + b11 + a1 * b1);
    let c12 = s12 - (a12 + b12 + a1 * b2);
    let c21 = s21 - (a21 + b21 + a2 * b1);
    let c22 = s22 - (a22 + b22 + a2 * b2);
    let chen_err = (c11 * c11 + c12 * c12 + c21 * c21 + c22 * c22 + T::from_f64(1e-30)).sqrt();
    let shuf = (s12 + s21) - s1 * s2;
    let shuf_err = (shuf * shuf + T::from_f64(1e-30)).sqrt();
    let levy = T::from_f64(0.5) * (s12 - s21);
    let w = &s.linear_functional_weights;
    let payoff = w[0] * s1 + w[1] * s2 + w[2] * s11 + w[3] * s12 + w[4] * s21 + w[5] * s22;
    BayerPathSignatureChenLevyAreaReport {
        sig1_time_increment: s1,
        sig1_spot_increment: s2,
        sig2_time_spot_12: s12,
        sig2_spot_time_21: s21,
        sig2_spot_spot_22: s22,
        signed_levy_area: levy,
        chen_identity_l1_error: chen_err,
        shuffle_product_identity_error: shuf_err,
        signature_linear_payoff: payoff,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LopezDePradoDsrPurgedCvSpec<T: Real = f64> {
    pub observed_sharpe_ratio: T,
    pub sample_length_t: T,
    pub return_skewness: T,
    pub return_kurtosis: T,
    pub num_independent_trials_k: T,
    pub trials_sharpe_std: T,
    pub total_cv_samples_n: T,
    pub cv_folds_k: T,
    pub label_overlap_horizon_h: T,
    pub embargo_fraction_pct: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LopezDePradoDsrPurgedCvReport<T: Real = f64> {
    pub expected_max_sharpe_hurdle_sr0: T,
    pub non_gaussian_sharpe_std_error: T,
    pub probabilistic_sharpe_ratio_zero: T,
    pub deflated_sharpe_ratio_dsr: T,
    pub non_gaussian_variance_inflation: T,
    pub unpurged_train_sample_fraction: T,
    pub purged_embargoed_train_fraction: T,
    pub purged_leakage_reduction_ratio: T,
}

pub fn evaluate_lopez_de_prado_deflated_sharpe_and_purged_cv<T: Real>(
    spec: &LopezDePradoDsrPurgedCvSpec<T>,
) -> LopezDePradoDsrPurgedCvReport<T> {
    let gamma_em = T::from_f64(std::f64::consts::EULER_GAMMA);
    let e_val = T::from_f64(std::f64::consts::E);
    let k_tr = spec.num_independent_trials_k.max_val(T::from_f64(2.0));
    let p1 = (T::one() - T::one() / k_tr).min_val(T::from_f64(0.9999));
    let p2 = (T::one() - T::one() / (k_tr * e_val)).min_val(T::from_f64(0.9999));
    let sr0 = spec.trials_sharpe_std
        * ((T::one() - gamma_em) * inv_norm_cdf(p1) + gamma_em * inv_norm_cdf(p2));

    let sr = spec.observed_sharpe_ratio;
    let var_infl = (T::one() - spec.return_skewness * sr
        + T::from_f64(0.25) * (spec.return_kurtosis - T::one()) * sr * sr)
        .max_val(T::from_f64(1e-6));
    let t_m1 = (spec.sample_length_t - T::one()).max_val(T::from_f64(1.0));
    let se_sr = (var_infl / t_m1).sqrt();

    let psr0 = norm_cdf(sr / se_sr);
    let dsr = norm_cdf((sr - sr0) / se_sr);

    let k_folds = spec.cv_folds_k.max_val(T::from_f64(2.0));
    let n_obs = spec.total_cv_samples_n.max_val(T::from_f64(10.0));
    let unpurged_frac = (k_folds - T::one()) / k_folds;
    let purge_drop = T::from_f64(2.0) * k_folds * spec.label_overlap_horizon_h / n_obs;
    let purged_frac =
        (unpurged_frac - purge_drop - spec.embargo_fraction_pct).max_val(T::from_f64(0.05));
    let leak_red = (unpurged_frac - purged_frac) / unpurged_frac;

    LopezDePradoDsrPurgedCvReport {
        expected_max_sharpe_hurdle_sr0: sr0,
        non_gaussian_sharpe_std_error: se_sr,
        probabilistic_sharpe_ratio_zero: psr0,
        deflated_sharpe_ratio_dsr: dsr,
        non_gaussian_variance_inflation: var_infl,
        unpurged_train_sample_fraction: unpurged_frac,
        purged_embargoed_train_fraction: purged_frac,
        purged_leakage_reduction_ratio: leak_red,
    }
}

// Tsay (2010) & Hamilton (1994) Johansen Cointegration Vector Error-Correction (`VECM`),
// Ornstein–Uhlenbeck Half-Life & Trace Statistic Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsayJohansenVecmCointegrationSpec<T: Real = f64> {
    pub cointegrating_hedge_ratio_beta: T,
    pub error_correction_speed_alpha1: T,
    pub error_correction_speed_alpha2: T,
    pub current_spread_deviation_zt: T,
    pub spread_innovation_vol_sigma_eps: T,
    pub canonical_eigenvalues_lambda: [T; 2],
    pub sample_size_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsayJohansenVecmCointegrationReport<T: Real = f64> {
    pub spread_ar1_persistence_phi: T,
    pub ou_mean_reversion_speed_kappa: T,
    pub mean_reversion_half_life_periods: T,
    pub stationary_spread_volatility: T,
    pub expected_next_period_spread: T,
    pub johansen_trace_statistic: T,
    pub johansen_max_eigen_statistic: T,
}

pub fn evaluate_tsay_johansen_vecm_cointegration<T: Real>(
    spec: &TsayJohansenVecmCointegrationSpec<T>,
) -> TsayJohansenVecmCointegrationReport<T> {
    // Under VECM: dy_{1,t} = alpha_1 z_{t-1} + e_{1,t}, dy_{2,t} = alpha_2 z_{t-1} + e_{2,t}
    // Therefore dz_t = dy_{1,t} - beta * dy_{2,t} = (alpha_1 - beta * alpha_2) z_{t-1} + e_{z,t}
    // => z_t = phi_z * z_{t-1} + e_{z,t} with phi_z = 1 + alpha_1 - beta * alpha_2:
    let phi = (T::one() + spec.error_correction_speed_alpha1
        - spec.cointegrating_hedge_ratio_beta * spec.error_correction_speed_alpha2)
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.995));
    let kappa = -phi.ln();
    let half_life = T::from_f64(std::f64::consts::LN_2) / kappa;

    let stat_vol = spec.spread_innovation_vol_sigma_eps
        / (T::one() - phi * phi).max_val(T::from_f64(1e-6)).sqrt();
    let next_z = phi * spec.current_spread_deviation_zt;

    // Johansen (1988/1991) likelihood-ratio statistics:
    let n_obs = spec.sample_size_t.max_val(T::from_f64(10.0));
    let l1 = spec.canonical_eigenvalues_lambda[0]
        .max_val(T::from_f64(1e-6))
        .min_val(T::from_f64(0.99));
    let l2 = spec.canonical_eigenvalues_lambda[1]
        .max_val(T::from_f64(1e-6))
        .min_val(T::from_f64(0.99));
    let ln_1m_l1 = (T::one() - l1).ln();
    let max_eig = -n_obs * ln_1m_l1;
    let trace_stat = -n_obs * (ln_1m_l1 + (T::one() - l2).ln());

    TsayJohansenVecmCointegrationReport {
        spread_ar1_persistence_phi: phi,
        ou_mean_reversion_speed_kappa: kappa,
        mean_reversion_half_life_periods: half_life,
        stationary_spread_volatility: stat_vol,
        expected_next_period_spread: next_z,
        johansen_trace_statistic: trace_stat,
        johansen_max_eigen_statistic: max_eig,
    }
}

// Tsay (2010) & Teräsvirta (1994) Exponential Smooth-Transition Threshold
// Autoregression (`ESTAR`) No-Trade Band & Regime Half-Life Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsayEstarThresholdAutoregressionSpec<T: Real = f64> {
    pub current_mispricing_z: T,
    pub transaction_cost_threshold_c: T,
    pub transition_smoothness_gamma: T,
    pub inner_band_reversion_speed_kappa_in: T,
    pub outer_arbitrage_reversion_speed_kappa_out: T,
    pub innovation_volatility_sigma_eps: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsayEstarThresholdAutoregressionReport<T: Real = f64> {
    pub transition_activation_weight_g: T,
    pub effective_local_reversion_speed_kappa: T,
    pub expected_one_step_spread_change: T,
    pub expected_next_period_mispricing: T,
    pub local_regime_half_life_periods: T,
    pub inner_vs_outer_half_life_ratio: T,
    pub local_stationary_variance_proxy: T,
}

pub fn evaluate_tsay_star_threshold_autoregression_band<T: Real>(
    spec: &TsayEstarThresholdAutoregressionSpec<T>,
) -> TsayEstarThresholdAutoregressionReport<T> {
    let z = spec.current_mispricing_z;
    let c = spec.transaction_cost_threshold_c.max_val(T::from_f64(1e-4));
    let gam = spec.transition_smoothness_gamma.max_val(T::from_f64(0.05));
    let k_in = spec
        .inner_band_reversion_speed_kappa_in
        .max_val(T::from_f64(0.01));
    let k_out = spec.outer_arbitrage_reversion_speed_kappa_out.max_val(k_in);

    // Smooth excess squared deviation above transaction-cost band c^2:
    let d_sq = z * z - c * c;
    let excess_sq = T::from_f64(0.5) * (d_sq + (d_sq * d_sq + T::from_f64(0.01)).sqrt());

    // ESTAR transition function G(z; gamma, c) = 1 - exp(-gamma * excess_sq) in (0, 1):
    let g = T::one() - (-gam * excess_sq).exp();
    let k_eff = k_in * (T::one() - g) + k_out * g;

    let dz = -k_eff * z;
    let z_next = z + dz;
    let phi_eff = (T::one() - k_eff)
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.995));
    let half_life = -T::from_f64(std::f64::consts::LN_2) / phi_eff.ln();

    let phi_in = (T::one() - k_in)
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.995));
    let phi_out = (T::one() - k_out)
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.995));
    let hl_ratio = phi_out.ln() / phi_in.ln();

    let stat_var = spec.innovation_volatility_sigma_eps * spec.innovation_volatility_sigma_eps
        / (T::one() - phi_eff * phi_eff).max_val(T::from_f64(1e-4));

    TsayEstarThresholdAutoregressionReport {
        transition_activation_weight_g: g,
        effective_local_reversion_speed_kappa: k_eff,
        expected_one_step_spread_change: dz,
        expected_next_period_mispricing: z_next,
        local_regime_half_life_periods: half_life,
        inner_vs_outer_half_life_ratio: hl_ratio,
        local_stationary_variance_proxy: stat_var,
    }
}

// Newey & West (1987) & Andrews (1991) Automatic-Bandwidth (`ARMA(1,1)` Plug-In) `HAC`
// Long-Run Variance, Bartlett & Quadratic-Spectral (`QS`) Kernel Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeweyWestAndrewsHacVarianceSpec<T: Real = f64> {
    pub sample_variance_gamma0: T,
    pub autocovariance_lag1_gamma1: T,
    pub autocovariance_lag2_gamma2: T,
    pub autocovariance_lag3_gamma3: T,
    pub sample_size_n: T,
    pub ols_point_estimate_beta: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeweyWestAndrewsHacVarianceReport<T: Real = f64> {
    pub newey_west_optimal_bandwidth: T,
    pub andrews_qs_optimal_bandwidth: T,
    pub bartlett_long_run_variance: T,
    pub quadratic_spectral_long_run_variance: T,
    pub hac_variance_inflation_factor: T,
    pub hac_robust_standard_error: T,
    pub hac_robust_t_statistic: T,
}

fn evaluate_newey_west_andrews_hac_variance_qs_kernel<T: Real>(x: T) -> T {
    let x_pos = x.abs();
    if x_pos.val() < 0.05 {
        let x2 = x_pos * x_pos;
        // 3/x² (sin(x)/x-cos(x)); keeping the even Taylor series avoids the
        // catastrophic near-one subtraction in the QS bandwidth branch.
        T::one() - x2 / 10.0 + x2 * x2 / 280.0 - x2 * x2 * x2 / 15120.0
    } else {
        let x2 = x_pos * x_pos;
        (T::from_f64(3.0) / x2) * (x_pos.sin() / x_pos - x_pos.cos())
    }
}

pub fn evaluate_newey_west_andrews_hac_variance<T: Real>(
    spec: &NeweyWestAndrewsHacVarianceSpec<T>,
) -> NeweyWestAndrewsHacVarianceReport<T> {
    let g0 = spec.sample_variance_gamma0.max_val(T::from_f64(1e-6));
    let g1 = spec.autocovariance_lag1_gamma1;
    let g2 = spec.autocovariance_lag2_gamma2;
    let g3 = spec.autocovariance_lag3_gamma3;
    let n = spec.sample_size_n.max_val(T::from_f64(20.0));

    let rho1 = (g1 / g0)
        .max_val(T::from_f64(-0.92))
        .min_val(T::from_f64(0.92));
    let om_r2 = (T::one() - rho1 * rho1).max_val(T::from_f64(1e-4));
    let om_r = (T::one() - rho1).max_val(T::from_f64(1e-4));

    // Andrews (1991, Econometrica Eq. 6.2 & 6.4) AR(1) plug-in smoothness parameters:
    let alpha1 = (T::from_f64(4.0) * rho1 * rho1) / (om_r2 * om_r2);
    let alpha2 = (T::from_f64(4.0) * rho1 * rho1) / (om_r * om_r * om_r * om_r);

    let s_nw = T::from_f64(1.1447) * (alpha1 * n).pow(T::from_f64(1.0 / 3.0));
    let s_qs = T::from_f64(1.3221) * (alpha2 * n).pow(T::from_f64(0.20));

    let eps = T::from_f64(0.02);
    let smooth_pos = |u: T| T::from_f64(0.5) * (u + (u * u + eps * eps).sqrt());
    let w1_nw = smooth_pos(T::one() - T::one() / s_nw);
    let w2_nw = smooth_pos(T::one() - T::from_f64(2.0) / s_nw);
    let w3_nw = smooth_pos(T::one() - T::from_f64(3.0) / s_nw);
    let omega_nw = g0 + T::from_f64(2.0) * (w1_nw * g1 + w2_nw * g2 + w3_nw * g3);

    let scale_qs = T::from_f64(6.0 * std::f64::consts::PI / 5.0) / s_qs;
    let w1_qs = evaluate_newey_west_andrews_hac_variance_qs_kernel(scale_qs);
    let w2_qs = evaluate_newey_west_andrews_hac_variance_qs_kernel(T::from_f64(2.0) * scale_qs);
    let w3_qs = evaluate_newey_west_andrews_hac_variance_qs_kernel(T::from_f64(3.0) * scale_qs);
    let omega_qs =
        (g0 + T::from_f64(2.0) * (w1_qs * g1 + w2_qs * g2 + w3_qs * g3)).max_val(T::from_f64(1e-6));

    let vif = omega_qs / g0;
    let se_hac = (omega_qs / n).sqrt();
    let t_hac = spec.ols_point_estimate_beta / se_hac;

    NeweyWestAndrewsHacVarianceReport {
        newey_west_optimal_bandwidth: s_nw,
        andrews_qs_optimal_bandwidth: s_qs,
        bartlett_long_run_variance: omega_nw,
        quadratic_spectral_long_run_variance: omega_qs,
        hac_variance_inflation_factor: vif,
        hac_robust_standard_error: se_hac,
        hac_robust_t_statistic: t_hac,
    }
}

// Diebold & Mariano (1995) & Harvey–Leybourne–Newbold (`HLN`, 1997) Predictive Accuracy
// Loss-Differential Test & Bates–Granger Optimal Forecast Combination Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DieboldMarianoHlnForecastTestSpec<T: Real = f64> {
    pub model1_mse_loss_l1: T,
    pub model2_mse_loss_l2: T,
    pub forecast_error_correlation_rho12: T,
    pub loss_differential_autocov_lag1: T,
    pub forecast_horizon_steps_h: T,
    pub evaluation_sample_size_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DieboldMarianoHlnForecastTestReport<T: Real = f64> {
    pub mean_loss_differential_dbar: T,
    pub long_run_loss_differential_variance: T,
    pub raw_diebold_mariano_statistic: T,
    pub hln_small_sample_correction_factor: T,
    pub hln_corrected_dm_statistic: T,
    pub bates_granger_optimal_weight_model1: T,
    pub combined_forecast_mse_reduction: T,
}

pub fn evaluate_diebold_mariano_hln_forecast_test<T: Real>(
    spec: &DieboldMarianoHlnForecastTestSpec<T>,
) -> DieboldMarianoHlnForecastTestReport<T> {
    let l1 = spec.model1_mse_loss_l1.max_val(T::from_f64(1e-6));
    let l2 = spec.model2_mse_loss_l2.max_val(T::from_f64(1e-6));
    let rho = spec
        .forecast_error_correlation_rho12
        .max_val(T::from_f64(-0.95))
        .min_val(T::from_f64(0.95));
    let gam1 = spec.loss_differential_autocov_lag1;
    let h_step = spec.forecast_horizon_steps_h.max_val(T::one());
    let t_obs = spec.evaluation_sample_size_t.max_val(T::from_f64(15.0));

    let d_bar = l1 - l2;
    let sig1 = l1.sqrt();
    let sig2 = l2.sqrt();
    let cov12 = rho * sig1 * sig2;

    // Variance of squared-error loss differential d_t = e_{1,t}^2 - e_{2,t}^2 under Gaussian errors:
    // Var(d_t) = 2 (sigma_1^4 + sigma_2^4 - 2 cov_{12}^2)
    let gamma0 = T::from_f64(2.0) * (l1 * l1 + l2 * l2 - T::from_f64(2.0) * cov12 * cov12);
    let m_trunc = (h_step - T::one()).max_val(T::zero());
    let w_h = m_trunc / (m_trunc + T::one());
    let lrv = (gamma0 + T::from_f64(2.0) * w_h * gam1).max_val(T::from_f64(1e-6));

    let se_dm = (lrv / t_obs).sqrt();
    let dm_raw = d_bar / se_dm;

    // Harvey, Leybourne & Newbold (1997, IJF Eq. 3) small-sample bias correction:
    let hln_num = (t_obs + T::one() - T::from_f64(2.0) * h_step
        + (h_step * (h_step - T::one())) / t_obs)
        .max_val(T::from_f64(1.0));
    let hln_factor = (hln_num / t_obs).sqrt();
    let dm_hln = dm_raw * hln_factor;

    // Bates & Granger (1969) optimal combination weight w1* minimizing combined MSE:
    let denom_bg = (l1 + l2 - T::from_f64(2.0) * cov12).max_val(T::from_f64(1e-6));
    let w1_opt = ((l2 - cov12) / denom_bg)
        .max_val(T::zero())
        .min_val(T::one());
    let w2_opt = T::one() - w1_opt;
    let mse_comb =
        w1_opt * w1_opt * l1 + w2_opt * w2_opt * l2 + T::from_f64(2.0) * w1_opt * w2_opt * cov12;
    let mse_min = l1.min_val(l2);
    let mse_red = (mse_min - mse_comb).max_val(T::zero());

    DieboldMarianoHlnForecastTestReport {
        mean_loss_differential_dbar: d_bar,
        long_run_loss_differential_variance: lrv,
        raw_diebold_mariano_statistic: dm_raw,
        hln_small_sample_correction_factor: hln_factor,
        hln_corrected_dm_statistic: dm_hln,
        bates_granger_optimal_weight_model1: w1_opt,
        combined_forecast_mse_reduction: mse_red,
    }
}

// Engle & Granger (1987, Econometrica) & Tsay (2010, Ch. 8) Residual Cointegration
// ADF Test, Error-Correction Model (`ECM`) Speed & Ornstein–Uhlenbeck Half-Life Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngleGrangerCointegrationEcmHalfLifeSpec<T: Real = f64> {
    pub variance_asset_x: T,
    pub covariance_xy: T,
    pub spread_lag1_autocorrelation_phi: T,
    pub spread_innovation_sigma_e: T,
    pub current_disequilibrium_spread_z: T,
    pub sample_observations_t: T,
    pub time_step_years_dt: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngleGrangerCointegrationEcmHalfLifeReport<T: Real = f64> {
    pub cointegrating_hedge_ratio_beta: T,
    pub error_correction_speed_alpha: T,
    pub engle_granger_adf_t_statistic: T,
    pub ornstein_uhlenbeck_kappa_annual: T,
    pub mean_reversion_half_life_periods: T,
    pub stationary_spread_variance: T,
    pub expected_next_step_spread_change: T,
}

pub fn evaluate_engle_granger_cointegration_ecm_half_life<T: Real>(
    spec: &EngleGrangerCointegrationEcmHalfLifeSpec<T>,
) -> EngleGrangerCointegrationEcmHalfLifeReport<T> {
    let var_x = spec.variance_asset_x.max_val(T::from_f64(1e-6));
    let cov_xy = spec.covariance_xy;
    let phi = spec
        .spread_lag1_autocorrelation_phi
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.995));
    let sig_e = spec.spread_innovation_sigma_e.max_val(T::from_f64(1e-4));
    let z_curr = spec.current_disequilibrium_spread_z;
    let t_obs = spec.sample_observations_t.max_val(T::from_f64(20.0));
    let dt = spec.time_step_years_dt.max_val(T::from_f64(1e-4));

    let beta_coint = cov_xy / var_x;
    let alpha_ecm = phi - T::one();

    // Asymptotic SE(phi_hat) = sqrt((1 - phi^2) / T) and Engle-Granger ADF t-stat = (phi - 1) / SE(phi):
    let one_m_phi2 = T::one() - phi * phi;
    let se_phi = (one_m_phi2 / t_obs).sqrt();
    let adf_t = alpha_ecm / se_phi;

    let ln_phi = phi.ln();
    let ou_kappa = -ln_phi / dt;
    let ln2 = T::from_f64(std::f64::consts::LN_2);
    let half_life_periods = -ln2 / ln_phi;
    let stat_var = (sig_e * sig_e) / one_m_phi2;
    let z_coint = z_curr - (beta_coint - T::one()) * var_x.sqrt();
    let exp_dz = alpha_ecm * z_coint;

    EngleGrangerCointegrationEcmHalfLifeReport {
        cointegrating_hedge_ratio_beta: beta_coint,
        error_correction_speed_alpha: alpha_ecm,
        engle_granger_adf_t_statistic: adf_t,
        ornstein_uhlenbeck_kappa_annual: ou_kappa,
        mean_reversion_half_life_periods: half_life_periods,
        stationary_spread_variance: stat_var,
        expected_next_step_spread_change: exp_dz,
    }
}

// Pesaran & Timmermann (1992, J. Business & Economic Statistics, "A Simple Nonparametric Test
// of Predictive Performance") & Anatolyev-Gerko (2005) Directional Market-Timing Hit-Ratio Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PesaranTimmermannDirectionalTimingSpec<T: Real = f64> {
    pub true_positive_up_fraction_p11: T,
    pub true_negative_down_fraction_p00: T,
    pub false_positive_up_fraction_p01: T,
    pub sample_observations_t: T,
    pub mean_absolute_return_move_bps: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PesaranTimmermannDirectionalTimingReport<T: Real = f64> {
    pub empirical_directional_hit_ratio_p_hat: T,
    pub independent_benchmark_hit_ratio_p_star: T,
    pub kuipers_henriksson_merton_skill_score: T,
    pub pesaran_timmermann_z_statistic: T,
    pub directional_timing_expected_edge_bps: T,
}

pub fn evaluate_pesaran_timmermann_directional_timing_hit_ratio_test<T: Real>(
    spec: &PesaranTimmermannDirectionalTimingSpec<T>,
) -> PesaranTimmermannDirectionalTimingReport<T> {
    let p11 = spec
        .true_positive_up_fraction_p11
        .max_val(T::from_f64(0.05));
    let p00 = spec
        .true_negative_down_fraction_p00
        .max_val(T::from_f64(0.05));
    let p01 = spec
        .false_positive_up_fraction_p01
        .max_val(T::from_f64(0.02));
    let n_obs = spec.sample_observations_t.max_val(T::from_f64(20.0));
    let abs_move_bps = spec.mean_absolute_return_move_bps.max_val(T::from_f64(1.0));

    let p10 = (T::one() - p11 - p00 - p01).max_val(T::from_f64(0.02));
    let p_hat = p11 + p00;
    let p_y = p11 + p10;
    let p_yhat = p11 + p01;
    let one_m_py = T::one() - p_y;
    let one_m_pyhat = T::one() - p_yhat;

    // Null benchmark hit rate under independence between y_t and \hat{y}_t:
    let p_star = p_y * p_yhat + one_m_py * one_m_pyhat;

    // Pesaran & Timmermann (1992, Eqs. 5-6) exact finite-sample variances:
    let var_p_hat = (p_star * (T::one() - p_star)) / n_obs;
    let two_py_m1 = T::from_f64(2.0) * p_y - T::one();
    let two_pyhat_m1 = T::from_f64(2.0) * p_yhat - T::one();
    let var_p_star = (two_py_m1 * two_py_m1 * p_yhat * one_m_pyhat
        + two_pyhat_m1 * two_pyhat_m1 * p_y * one_m_py
        + (T::from_f64(4.0) / n_obs) * p_y * p_yhat * one_m_py * one_m_pyhat)
        / n_obs;

    let var_diff = (var_p_hat - var_p_star).max_val(T::from_f64(1e-8));
    let hit_diff = p_hat - p_star;
    let pt_stat = hit_diff / var_diff.sqrt();

    let kss = (p11 / p_y) - (p01 / one_m_py);
    let edge_bps = (T::from_f64(2.0) * hit_diff) * abs_move_bps;

    PesaranTimmermannDirectionalTimingReport {
        empirical_directional_hit_ratio_p_hat: p_hat,
        independent_benchmark_hit_ratio_p_star: p_star,
        kuipers_henriksson_merton_skill_score: kss,
        pesaran_timmermann_z_statistic: pt_stat,
        directional_timing_expected_edge_bps: edge_bps,
    }
}

// Bollerslev (1986, J. Econometrics, "Generalized Autoregressive Conditional Heteroskedasticity")
// & Tsay (2010, Analysis of Financial Time Series, 3rd ed., Ch. 3) GARCH(1,1) Multi-Step
// Variance Term Structure, Shock Half-Life & Fourth-Moment Unconditional Excess Kurtosis Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevTsayGarchTermStructureSpec<T: Real = f64> {
    pub garch_intercept_omega: T,
    pub arch_shock_alpha: T,
    pub garch_persistence_beta: T,
    pub current_daily_variance_h1: T,
    pub innovation_kurtosis_kappa_z: T,
    pub forecast_horizon_days_k: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevTsayGarchTermStructureReport<T: Real = f64> {
    pub total_persistence_phi: T,
    pub unconditional_daily_variance: T,
    pub k_step_ahead_daily_variance: T,
    pub annualized_term_structure_volatility: T,
    pub volatility_shock_half_life_days: T,
    pub unconditional_return_excess_kurtosis: T,
}

pub fn evaluate_bollerslev_tsay_garch_term_structure_kurtosis<T: Real>(
    spec: &BollerslevTsayGarchTermStructureSpec<T>,
) -> BollerslevTsayGarchTermStructureReport<T> {
    let omega = spec.garch_intercept_omega.max_val(T::from_f64(1e-8));
    let alpha = spec
        .arch_shock_alpha
        .max_val(T::from_f64(1e-3))
        .min_val(T::from_f64(0.30));
    let beta = spec
        .garch_persistence_beta
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.95));
    let h1 = spec.current_daily_variance_h1.max_val(T::from_f64(1e-6));
    let kappa_z = spec.innovation_kurtosis_kappa_z.max_val(T::from_f64(3.0));
    let k_days = spec.forecast_horizon_days_k.max_val(T::one());

    let phi = (alpha + beta).min_val(T::from_f64(0.995));
    let one_m_phi = T::one() - phi;
    let h_inf = omega / one_m_phi;

    let phi_km1 = phi.pow(k_days - T::one());
    let phi_k = phi.pow(k_days);
    let h_k = h_inf + phi_km1 * (h1 - h_inf);
    let h_avg = h_inf + (h1 - h_inf) * (T::one() - phi_k) / (k_days * one_m_phi);
    let sig_ann = (T::from_f64(252.0) * h_avg).sqrt();

    let half_life = T::from_f64(2.0_f64.ln()) / (-phi.ln()).max_val(T::from_f64(1e-6));

    // Bollerslev (1986, Theorem 1) unconditional fourth moment kurtosis:
    // kappa_r = kappa_z * (1 - phi^2) / (1 - phi^2 - (kappa_z - 1) * alpha^2)
    let one_m_phi2 = T::one() - phi * phi;
    let denom = (one_m_phi2 - (kappa_z - T::one()) * alpha * alpha).max_val(T::from_f64(1e-4));
    let kappa_r = kappa_z * one_m_phi2 / denom;
    let ex_kurt = kappa_r - T::from_f64(3.0);

    BollerslevTsayGarchTermStructureReport {
        total_persistence_phi: phi,
        unconditional_daily_variance: h_inf,
        k_step_ahead_daily_variance: h_k,
        annualized_term_structure_volatility: sig_ann,
        volatility_shock_half_life_days: half_life,
        unconditional_return_excess_kurtosis: ex_kurt,
    }
}

// Bai & Ng (2002, Econometrica 70(1), "Determining the Number of Factors in Approximate
// Factor Models", Eq. 9) & Stock & Watson (2002, JASA 97(460), "Forecasting Using Principal
// Components from a Large Number of Predictors")
// Approximate Factor Model IC_p2 Criterion & Diffusion-Index Attenuation Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaiNgApproximateFactorIcp2Spec<T: Real = f64> {
    pub cross_section_dimension_n: T,
    pub time_series_dimension_t: T,
    pub candidate_factor_count_k: T,
    pub total_panel_variance_sigma_x2: T,
    pub explained_variance_fraction_r2_k: T,
    pub diffusion_forecast_beta_f: T,
    pub factor_shock_signal_s_f: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaiNgApproximateFactorIcp2Report<T: Real = f64> {
    pub residual_idiosyncratic_mse_v_k: T,
    pub bai_ng_complexity_penalty: T,
    pub bai_ng_ic_p2_criterion: T,
    pub bai_ng_pc_p2_criterion: T,
    pub finite_n_factor_reliability_ratio: T,
    pub attenuated_diffusion_index_forecast: T,
}

pub fn evaluate_bai_ng_approximate_factor_icp2_diffusion_index<T: Real>(
    spec: &BaiNgApproximateFactorIcp2Spec<T>,
) -> BaiNgApproximateFactorIcp2Report<T> {
    let n = spec.cross_section_dimension_n.max_val(T::from_f64(10.0));
    let t_dim = spec.time_series_dimension_t.max_val(T::from_f64(10.0));
    let k = spec.candidate_factor_count_k.max_val(T::one());
    let sig_x2 = spec
        .total_panel_variance_sigma_x2
        .max_val(T::from_f64(1e-4));
    let r2_k = spec
        .explained_variance_fraction_r2_k
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let beta_f = spec.diffusion_forecast_beta_f;
    let s_f = spec.factor_shock_signal_s_f;

    let v_k = (T::one() - r2_k) * sig_x2;

    // Smooth C_NT^2 = min(N, T) for Bai-Ng (2002, Eq. 9) penalty:
    let diff_nt = n - t_dim;
    let c_nt2 = T::from_f64(0.5) * (n + t_dim - (diff_nt * diff_nt + T::from_f64(1.0)).sqrt());
    let penalty_rate = ((n + t_dim) / (n * t_dim)) * c_nt2.ln();
    let penalty = k * penalty_rate;

    let ic_p2 = v_k.ln() + penalty;
    let pc_p2 = v_k + sig_x2 * penalty;

    // Stock & Watson (2002) finite-N signal-to-noise reliability of PCA factor estimate:
    let sig_f2 = (r2_k / k) * sig_x2;
    let reliability = (n * sig_f2) / (n * sig_f2 + v_k);
    let forecast = reliability * beta_f * s_f;

    BaiNgApproximateFactorIcp2Report {
        residual_idiosyncratic_mse_v_k: v_k,
        bai_ng_complexity_penalty: penalty,
        bai_ng_ic_p2_criterion: ic_p2,
        bai_ng_pc_p2_criterion: pc_p2,
        finite_n_factor_reliability_ratio: reliability,
        attenuated_diffusion_index_forecast: forecast,
    }
}

/// Specification for the Engle–Kroner (1995) positive-definite bivariate BEKK(1,1,1) multivariate GARCH
/// covariance and volatility spillover engine.
///
/// Reference: Engle & Kroner (1995, *Econometric Theory* 11(1), "Multivariate Simultaneous
/// Generalized ARCH"), Bollerslev, Engle & Wooldridge (1988, *JPE*), Tsay (2010, Ch. 10).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngleKronerBekkGarchSpec<T: Real> {
    /// Upper-triangular intercept entries $(c_{11}, c_{12}, c_{22})$ of $C$.
    pub cholesky_intercept_c: [T; 3],
    /// ARCH shock matrix $A = [[a_{11}, a_{12}], [a_{21}, a_{22}]]$ including cross-market spillover $a_{12}, a_{21}$.
    pub arch_spillover_matrix_a: [T; 4],
    /// Diagonal GARCH persistence parameters $(b_{11}, b_{22})$ of $B$.
    pub garch_persistence_diag_b: [T; 2],
    /// Lagged bivariate return innovations $(\varepsilon_{1,t-1}, \varepsilon_{2,t-1})$.
    pub lagged_innovations_eps: [T; 2],
    /// Lagged conditional covariance entries $(h_{11,t-1}, h_{12,t-1}, h_{22,t-1})$.
    pub lagged_covariance_h: [T; 3],
}

/// Analytics returned by [`evaluate_engle_kroner_bekk_bivariate_garch_covariance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngleKronerBekkGarchAnalytics<T: Real> {
    /// Updated conditional variance of asset 1, $h_{11,t}$.
    pub conditional_variance_h11: T,
    /// Updated conditional covariance $h_{12,t}$.
    pub conditional_covariance_h12: T,
    /// Updated conditional correlation $\rho_{12,t} = h_{12,t} / \sqrt{h_{11,t} h_{22,t}}$.
    pub conditional_correlation_rho12: T,
    /// Conditional time-varying beta $\beta_{1|2,t} = h_{12,t} / h_{22,t}$ plus persistence trace.
    pub conditional_beta_and_persistence_metric: T,
}

/// Evaluates the Engle–Kroner (1995) symmetric positive-definite BEKK(1,1,1) recursion
/// $H_t = C^\top C + A^\top \varepsilon_{t-1} \varepsilon_{t-1}^\top A + B^\top H_{t-1} B$.
pub fn evaluate_engle_kroner_bekk_bivariate_garch_covariance<T: Real>(
    spec: &EngleKronerBekkGarchSpec<T>,
) -> EngleKronerBekkGarchAnalytics<T> {
    let c11 = spec.cholesky_intercept_c[0];
    let c12 = spec.cholesky_intercept_c[1];
    let c22 = spec.cholesky_intercept_c[2];

    // C^T C where C = [[c11, c12], [0, c22]]
    let cc11 = c11 * c11;
    let cc12 = c11 * c12;
    let cc22 = c12 * c12 + c22 * c22;

    // v = A^T eps_{t-1}, so A^T eps eps^T A = v v^T
    let a11 = spec.arch_spillover_matrix_a[0];
    let a12 = spec.arch_spillover_matrix_a[1];
    let a21 = spec.arch_spillover_matrix_a[2];
    let a22 = spec.arch_spillover_matrix_a[3];
    let e1 = spec.lagged_innovations_eps[0];
    let e2 = spec.lagged_innovations_eps[1];

    let v1 = a11 * e1 + a21 * e2;
    let v2 = a12 * e1 + a22 * e2;

    // B^T H_{t-1} B for diagonal B = diag(b11, b22)
    let b11 = spec.garch_persistence_diag_b[0];
    let b22 = spec.garch_persistence_diag_b[1];
    let h11_prev = spec.lagged_covariance_h[0];
    let h12_prev = spec.lagged_covariance_h[1];
    let h22_prev = spec.lagged_covariance_h[2];

    let b11_2 = b11 * b11;
    let b22_2 = b22 * b22;
    let h11 = cc11 + v1 * v1 + b11_2 * h11_prev;
    let h12 = cc12 + v1 * v2 + b11 * b22 * h12_prev;
    let h22 = cc22 + v2 * v2 + b22_2 * h22_prev;

    let denom = (h11 * h22).max_val(T::from_f64(1e-12)).sqrt();
    let rho12 = h12 / denom;
    let beta_1_on_2 = h12 / h22.max_val(T::from_f64(1e-8));
    let persistence_trace = a11 * a11 + a12 * a12 + a21 * a21 + a22 * a22 + b11_2 + b22_2;

    EngleKronerBekkGarchAnalytics {
        conditional_variance_h11: h11,
        conditional_covariance_h12: h12,
        conditional_correlation_rho12: rho12,
        conditional_beta_and_persistence_metric: beta_1_on_2 + T::from_f64(0.1) * persistence_trace,
    }
}

/// Specification for the Hamilton (1989, 1994) two-state Markov-switching regime filter engine.
///
/// Reference: Hamilton (1989, *Econometrica* 57(2), "A New Approach to the Economic Analysis
/// of Nonstationary Time Series and the Business Cycle"; 1994, *Time Series Analysis*, Ch. 22).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HamiltonMarkovSwitchingSpec<T: Real> {
    /// Current observed macro/return realization $y_t$.
    pub observed_realization_yt: T,
    /// Expansion regime ($s_t = 1$) conditional mean $\mu_1$.
    pub expansion_mean_mu1: T,
    /// Recession/crisis regime ($s_t = 2$) conditional mean $\mu_2$.
    pub recession_mean_mu2: T,
    /// Expansion regime standard deviation $\sigma_1$.
    pub expansion_volatility_sigma1: T,
    /// Recession/crisis regime standard deviation $\sigma_2$.
    pub recession_volatility_sigma2: T,
    /// Transition probability $p_{11} = \mathbb{P}(s_t = 1 \mid s_{t-1} = 1)$ of staying in expansion.
    pub stay_expansion_prob_p11: T,
    /// Transition probability $p_{22} = \mathbb{P}(s_t = 2 \mid s_{t-1} = 2)$ of staying in recession.
    pub stay_recession_prob_p22: T,
    /// Prior filtered probability $\xi_{1, t-1 \mid t-1} = \mathbb{P}(s_{t-1} = 1 \mid \mathcal{F}_{t-1})$.
    pub prior_expansion_prob_xi1: T,
}

/// Analytics returned by [`evaluate_hamilton_markov_switching_regime_filter_step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HamiltonMarkovSwitchingAnalytics<T: Real> {
    /// One-step-ahead predictive expansion probability $\xi_{1, t \mid t-1}$.
    pub predictive_expansion_probability: T,
    /// Updated posterior filtered recession probability $\xi_{2, t \mid t} = \mathbb{P}(s_t = 2 \mid \mathcal{F}_t)$.
    pub filtered_recession_probability: T,
    /// Marginal log-likelihood contribution $\ell_t = \ln f(y_t \mid \mathcal{F}_{t-1})$.
    pub marginal_log_likelihood_increment: T,
    /// One-step-ahead regime-filtered conditional expectation $\mathbb{E}[y_{t+1} \mid \mathcal{F}_t]$.
    pub next_step_conditional_forecast: T,
}

/// Evaluates one exact Bayes–Hamilton (1989, Section 4) nonlinear Markov-switching filter step.
pub fn evaluate_hamilton_markov_switching_regime_filter_step<T: Real>(
    spec: &HamiltonMarkovSwitchingSpec<T>,
) -> HamiltonMarkovSwitchingAnalytics<T> {
    let p11 = spec.stay_expansion_prob_p11;
    let p22 = spec.stay_recession_prob_p22;
    let xi1_prev = spec.prior_expansion_prob_xi1;
    let xi2_prev = T::one() - xi1_prev;

    // 1. Predictive regime probabilities xi_{j, t|t-1}
    let one_m_p22 = T::one() - p22;
    let xi1_pred = p11 * xi1_prev + one_m_p22 * xi2_prev;
    let xi2_pred = T::one() - xi1_pred;

    // 2. Regime-conditional Gaussian densities eta_{j, t}
    let inv_sqrt_2pi = T::from_f64(0.3989422804014327);
    let sig1 = spec.expansion_volatility_sigma1.max_val(T::from_f64(1e-4));
    let sig2 = spec.recession_volatility_sigma2.max_val(T::from_f64(1e-4));
    let z1 = (spec.observed_realization_yt - spec.expansion_mean_mu1) / sig1;
    let z2 = (spec.observed_realization_yt - spec.recession_mean_mu2) / sig2;

    let eta1 = (inv_sqrt_2pi / sig1) * (-T::from_f64(0.5) * z1 * z1).exp();
    let eta2 = (inv_sqrt_2pi / sig2) * (-T::from_f64(0.5) * z2 * z2).exp();

    // 3. Marginal density f(y_t | F_{t-1}) and posterior filtered probabilities xi_{j, t|t}
    let num1 = xi1_pred * eta1;
    let f_yt = (num1 + xi2_pred * eta2).max_val(T::from_f64(1e-15));
    let log_lik = f_yt.ln();
    let xi1_filt = num1 / f_yt;
    let xi2_filt = (xi2_pred * eta2) / f_yt;

    // 4. Next-step predictive probabilities xi_{j, t+1|t} and conditional mean E[y_{t+1} | F_t]
    let xi1_next = p11 * xi1_filt + one_m_p22 * xi2_filt;
    let xi2_next = T::one() - xi1_next;
    let forecast_next = xi1_next * spec.expansion_mean_mu1 + xi2_next * spec.recession_mean_mu2;

    HamiltonMarkovSwitchingAnalytics {
        predictive_expansion_probability: xi1_pred,
        filtered_recession_probability: xi2_filt,
        marginal_log_likelihood_increment: log_lik,
        next_step_conditional_forecast: forecast_next,
    }
}

/// Specification for the Hasbrouck (1995, J. Finance) & Gonzalo-Granger (1995, JBES)
/// cointegrated bivariate VECM price discovery Information Share and Component Share engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HasbrouckGonzaloGrangerSpec<T: Real> {
    /// Error-correction speed $\alpha_1 > 0$ of Market 1 (magnitude of downward adjustment to $P_1 - P_2$).
    pub venue1_error_correction_speed_alpha1: T,
    /// Error-correction speed $\alpha_2 > 0$ of Market 2 (magnitude of upward adjustment to $P_1 - P_2$).
    pub venue2_error_correction_speed_alpha2: T,
    /// Reduced-form price innovation volatility $\sigma_1 > 0$ of Market 1.
    pub venue1_innovation_volatility_sigma1: T,
    /// Reduced-form price innovation volatility $\sigma_2 > 0$ of Market 2.
    pub venue2_innovation_volatility_sigma2: T,
    /// Contemporaneous innovation correlation $\rho \in (-1, 1)$ between Markets 1 and 2.
    pub cross_venue_innovation_correlation_rho: T,
}

/// Analytical outputs for the Hasbrouck & Gonzalo-Granger price discovery engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HasbrouckGonzaloGrangerAnalytics<T: Real> {
    /// Gonzalo-Granger (1995) permanent-transitory Component Share $\psi_1 = \alpha_2 / (\alpha_1 + \alpha_2)$.
    pub gonzalo_granger_component_share_market1: T,
    /// Long-run efficient random-walk fundamental variance $V_{\text{eff}} = \psi^\top \Omega \psi$.
    pub long_run_efficient_price_variance: T,
    /// Hasbrouck (1995) Cholesky upper-bound Information Share $IS_1^{\text{upper}}$ for Market 1.
    pub hasbrouck_information_share_upper_bound: T,
    /// Hasbrouck (1995) Cholesky midpoint Information Share $IS_1^{\text{mid}} = \frac{1}{2}(IS_1^{\text{upper}} + IS_1^{\text{lower}})$.
    pub hasbrouck_midpoint_information_share: T,
}

/// Evaluates the Hasbrouck (1995) Information Shares and Gonzalo-Granger (1995) Component Share
/// for two cointegrated trading venues.
pub fn evaluate_hasbrouck_gonzalo_granger_price_discovery_information_share<T: Real>(
    spec: &HasbrouckGonzaloGrangerSpec<T>,
) -> HasbrouckGonzaloGrangerAnalytics<T> {
    let a1 = spec
        .venue1_error_correction_speed_alpha1
        .max_val(T::from_f64(1e-5));
    let a2 = spec
        .venue2_error_correction_speed_alpha2
        .max_val(T::from_f64(1e-5));
    let sig1 = spec
        .venue1_innovation_volatility_sigma1
        .max_val(T::from_f64(1e-5));
    let sig2 = spec
        .venue2_innovation_volatility_sigma2
        .max_val(T::from_f64(1e-5));
    let rho = spec
        .cross_venue_innovation_correlation_rho
        .max_val(T::from_f64(-0.98))
        .min_val(T::from_f64(0.98));

    let a_sum = a1 + a2;
    let psi1 = a2 / a_sum;
    let psi2 = a1 / a_sum;

    let ps1 = psi1 * sig1;
    let ps1_2 = ps1 * ps1;
    let ps2 = psi2 * sig2;
    let v_eff =
        (ps1_2 + ps2 * ps2 + T::from_f64(2.0) * rho * ps1 * ps2).max_val(T::from_f64(1e-12));

    let num_upper = ps1 + rho * ps2;
    let is1_upper = (num_upper * num_upper) / v_eff;
    let is1_lower = (ps1_2 * (T::one() - rho * rho)) / v_eff;
    let is1_mid = T::from_f64(0.5) * (is1_upper + is1_lower);

    HasbrouckGonzaloGrangerAnalytics {
        gonzalo_granger_component_share_market1: psi1,
        long_run_efficient_price_variance: v_eff,
        hasbrouck_information_share_upper_bound: is1_upper,
        hasbrouck_midpoint_information_share: is1_mid,
    }
}

// ============================================================================
// Engle & Granger (1987), Johansen (1991) & Vidyamurthy (2004) VECM Cointegration Spread
// ============================================================================
/// Specification for the Engle & Granger (1987, *Econometrica* 55(2)), Johansen (1991,
/// *Econometrica* 59(6)), and Vidyamurthy (2004, Ch. 4–6) VECM cointegration pairs engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngleGrangerJohansenCointegrationSpec<T: Real> {
    /// Current log price of target asset $y_t = \ln P_{Y,t}$.
    pub current_log_price_y: T,
    /// Current log price of cointegrating peer asset $x_t = \ln P_{X,t}$.
    pub current_log_price_x: T,
    /// Johansen cointegrating vector slope $\beta_{\text{coint}} > 0$.
    pub cointegration_hedge_ratio_beta: T,
    /// Long-run equilibrium spread intercept $\mu_{\text{eq}}$.
    pub equilibrium_intercept_mu: T,
    /// VECM error-correction adjustment speed $\alpha_{\text{ecm}} \in (0, 1)$.
    pub error_correction_speed_alpha: T,
    /// Residual innovation volatility $\sigma_\varepsilon > 0$.
    pub innovation_volatility_sigma_eps: T,
    /// Johansen squared canonical correlation $R_{\text{canon}}^2 \in (0, 1)$.
    pub canonical_correlation_r_sq: T,
}

/// Analytical outputs for the Engle-Granger-Johansen VECM cointegration engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngleGrangerJohansenCointegrationAnalytics<T: Real> {
    /// Current disequilibrium error-correction spread $z_t = y_t - \mu_{\text{eq}} - \beta_{\text{coint}} x_t$.
    pub disequilibrium_error_correction_spread: T,
    /// Standardized stationary spread z-score $s_t = z_t / \sigma_z$.
    pub standardized_stationary_z_score: T,
    /// Exact discrete-time mean-reversion half-life $t_{1/2} = \frac{\ln 2}{-\ln(1 - \alpha_{\text{ecm}})}$.
    pub mean_reversion_half_life_periods: T,
    /// Johansen-eigenvalue-weighted error-correction Sharpe signal.
    pub cointegration_confidence_weighted_sharpe: T,
}

/// Evaluates the Engle & Granger (1987) / Johansen (1991) error-correction spread,
/// stationary z-score, half-life, and canonical-correlation-weighted Sharpe ratio.
pub fn evaluate_engle_granger_johansen_cointegration_error_correction_pairs_spread<T: Real>(
    spec: &EngleGrangerJohansenCointegrationSpec<T>,
) -> EngleGrangerJohansenCointegrationAnalytics<T> {
    let alpha = spec
        .error_correction_speed_alpha
        .max_val(T::from_f64(1e-4))
        .min_val(T::from_f64(0.95));
    let sig_eps = spec
        .innovation_volatility_sigma_eps
        .max_val(T::from_f64(1e-5));
    let r_sq = spec
        .canonical_correlation_r_sq
        .max_val(T::from_f64(1e-4))
        .min_val(T::from_f64(0.99));

    let z_t = spec.current_log_price_y
        - spec.equilibrium_intercept_mu
        - spec.cointegration_hedge_ratio_beta * spec.current_log_price_x;

    // Stationary AR(1) variance of z_t under phi = 1 - alpha: Var(z) = sigma_eps^2 / (alpha * (2 - alpha))
    let var_z = (sig_eps * sig_eps) / (alpha * (T::from_f64(2.0) - alpha));
    let sig_z = var_z.sqrt();
    let z_score = z_t / sig_z;

    let kappa_ecm = -(T::one() - alpha).ln();
    let half_life = T::from_f64(std::f64::consts::LN_2) / kappa_ecm;

    // Johansen canonical eigenvalue statistic lambda_J = -ln(1 - R_canon^2)
    let johansen_lambda = -(T::one() - r_sq).ln();
    let smooth_abs_z = (z_t * z_t + T::from_f64(1e-8)).sqrt();
    let ecm_sharpe = (alpha * smooth_abs_z / sig_eps) * johansen_lambda.sqrt();

    EngleGrangerJohansenCointegrationAnalytics {
        disequilibrium_error_correction_spread: z_t,
        standardized_stationary_z_score: z_score,
        mean_reversion_half_life_periods: half_life,
        cointegration_confidence_weighted_sharpe: ecm_sharpe,
    }
}

// ============================================================================
// Diebold & Mariano (1995), West (1996) & Harvey-Leybourne-Newbold (1997) Forecast Test
// ============================================================================
/// Specification for the Diebold & Mariano (1995, *JBES* 13(3)), West (1996, *Econometrica*
/// 64(5)), and Harvey, Leybourne & Newbold (1997, *IJF* 13(2)) forecast evaluation test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DieboldMarianoWestForecastSpec<T: Real> {
    /// Out-of-sample mean loss differential $\bar{d} = \frac{1}{P}\sum (L_{1,t} - L_{2,t})$.
    pub mean_loss_differential_d_bar: T,
    /// Lag-0 sample variance of the loss differential $\hat{\gamma}_0 > 0$.
    pub lag0_loss_diff_variance_gamma0: T,
    /// Lag-1 sample autocovariance of the loss differential $\hat{\gamma}_1$.
    pub lag1_loss_diff_autocovariance_gamma1: T,
    /// Multi-step forecast horizon $h \ge 1$.
    pub forecast_horizon_steps_h: T,
    /// Out-of-sample evaluation sample size $P > h$.
    pub out_of_sample_observations_p: T,
    /// In-sample estimation sample size $R > 0$ for West's (1996) parameter uncertainty factor.
    pub in_sample_estimation_observations_r: T,
    /// Asymptotic parameter-estimation uncertainty contribution $V_\theta \ge 0$.
    pub parameter_estimation_variance_v_theta: T,
}

/// Analytical outputs for the Diebold-Mariano-West-HLN forecast accuracy test engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DieboldMarianoWestForecastAnalytics<T: Real> {
    /// Newey-West / Bartlett + West (1996) long-run loss-differential variance $\hat{\Omega}_{\text{DMW}}$.
    pub dmw_long_run_loss_differential_variance: T,
    /// Standard asymptotic Diebold-Mariano-West statistic $\text{DMW}$.
    pub asymptotic_dmw_t_statistic: T,
    /// Harvey-Leybourne-Newbold (1997) finite-sample bias correction factor $\kappa_{\text{HLN}}$.
    pub harvey_leybourne_newbold_correction_factor: T,
    /// Small-sample corrected HLN-DMW test statistic $\text{DMW}_{\text{HLN}}$.
    pub hln_adjusted_dmw_t_statistic: T,
}

/// Evaluates the Diebold & Mariano (1995), West (1996), and Harvey, Leybourne & Newbold (1997)
/// out-of-sample predictive accuracy test statistic.
pub fn evaluate_diebold_mariano_west_hln_forecast_comparison_test<T: Real>(
    spec: &DieboldMarianoWestForecastSpec<T>,
) -> DieboldMarianoWestForecastAnalytics<T> {
    let g0 = spec
        .lag0_loss_diff_variance_gamma0
        .max_val(T::from_f64(1e-6));
    let h = spec.forecast_horizon_steps_h.max_val(T::one());
    let p_obs = spec
        .out_of_sample_observations_p
        .max_val(h + T::from_f64(5.0));
    let r_obs = spec.in_sample_estimation_observations_r.max_val(T::one());

    // Bartlett kernel weight at lag 1 and West (1996, Table I) recursive estimation multiplier
    let w_bartlett = T::one() - T::one() / (h + T::one());
    let pi_ratio = p_obs / r_obs;
    let west_mult = T::from_f64(2.0) * (T::one() - (T::one() + pi_ratio).ln() / pi_ratio);

    let omega_dmw = (g0
        + T::from_f64(2.0) * w_bartlett * spec.lag1_loss_diff_autocovariance_gamma1
        + west_mult * spec.parameter_estimation_variance_v_theta)
        .max_val(T::from_f64(1e-6));

    let dmw_stat = spec.mean_loss_differential_d_bar / (omega_dmw / p_obs).sqrt();

    // Harvey, Leybourne & Newbold (1997, Eq. 5) small-sample degrees-of-freedom factor
    let hln_num =
        (p_obs + T::one() - T::from_f64(2.0) * h + h * (h - T::one()) / p_obs).max_val(T::one());
    let kappa_hln = (hln_num / p_obs).sqrt();
    let hln_stat = kappa_hln * dmw_stat;

    DieboldMarianoWestForecastAnalytics {
        dmw_long_run_loss_differential_variance: omega_dmw,
        asymptotic_dmw_t_statistic: dmw_stat,
        harvey_leybourne_newbold_correction_factor: kappa_hln,
        hln_adjusted_dmw_t_statistic: hln_stat,
    }
}

/// Input specification for the Andrews (1993, *Econometrica* 61(4)), Andrews & Ploberger
/// (1994, *Econometrica* 62(6)), and Hansen (1997, *JBES* 15(1)) structural break test suite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndrewsPlobergerStructuralBreakSpec<T: Real> {
    /// Total sample size $T_{\text{obs}}$ (e.g., $240.0$).
    pub sample_size_t_obs: T,
    /// Pre-break parameter estimate $\hat{\beta}_1$ at interior candidate break (e.g., $0.45$).
    pub pre_break_slope_beta1: T,
    /// Post-break parameter estimate $\hat{\beta}_2$ at interior candidate break (e.g., $0.92$).
    pub post_break_slope_beta2: T,
    /// Slope drift dispersion $\delta_{\text{profile}}$ across the trimmed candidate grid $[\pi_0, 1-\pi_0]$ (e.g., $0.14$).
    pub break_profile_dispersion_delta: T,
    /// Regression error variance $\hat{\sigma}_\varepsilon^2$ (e.g., $0.042$).
    pub residual_variance_sigma2: T,
    /// Regressor second moment $\hat{Q}_{XX} = \frac{1}{T}\sum X_t^2$ (e.g., $1.15$).
    pub regressor_second_moment_q_xx: T,
    /// Symmetric trimming fraction $\pi_0 \in (0.05, 0.30)$ (e.g., $0.15$).
    pub trimming_fraction_pi0: T,
}

/// Analytics returned by [`evaluate_andrews_ploberger_hansen_sup_exp_ave_wald_structural_break_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndrewsPlobergerStructuralBreakAnalytics<T: Real> {
    /// Andrews & Ploberger (1994) Average Wald statistic $\text{AveW}_T$.
    pub average_wald_statistic_ave_w: T,
    /// Andrews & Ploberger (1994) optimal Exponential Wald statistic $\text{ExpW}_T$.
    pub exponential_wald_statistic_exp_w: T,
    /// Smooth Andrews (1993) Supremum Wald statistic $\text{SupW}_T$.
    pub supremum_wald_statistic_sup_w: T,
    /// Hansen (1997) asymptotic 5% critical-value excess $\text{ExpW}_T - 2.06$.
    pub hansen_exp_wald_5pct_excess: T,
}

/// Evaluates the Andrews (1993) and Andrews & Ploberger (1994) $\text{AveW}_T$, $\text{ExpW}_T$,
/// and smooth $\text{SupW}_T$ structural change test statistics across a 4-point Gauss–Legendre
/// quadrature grid on the trimmed break interval $[\pi_0, 1 - \pi_0]$.
pub fn evaluate_andrews_ploberger_hansen_sup_exp_ave_wald_structural_break_test<T: Real>(
    spec: &AndrewsPlobergerStructuralBreakSpec<T>,
) -> AndrewsPlobergerStructuralBreakAnalytics<T> {
    let t_obs = spec.sample_size_t_obs;
    let diff_base = spec.post_break_slope_beta2 - spec.pre_break_slope_beta1;
    let scale = t_obs * spec.regressor_second_moment_q_xx / spec.residual_variance_sigma2;
    let pi0 = spec.trimming_fraction_pi0;
    let span = T::one() - T::from_f64(2.0) * pi0;

    let gl_nodes = [
        0.069_431_844_202_973_71,
        0.330_009_478_207_571_87,
        0.669_990_521_792_428_1,
        0.930_568_155_797_026_2,
    ];
    let gl_weights = [
        0.173_927_422_568_726_92,
        0.326_072_577_431_273_1,
        0.326_072_577_431_273_1,
        0.173_927_422_568_726_92,
    ];

    let half = T::from_f64(0.5);
    let eta_sup = T::from_f64(2.0);
    let mut ave_w = T::zero();
    let mut exp_half_sum = T::zero();
    let mut sup_exp_sum = T::zero();

    for idx in 0..4 {
        let u = T::from_f64(gl_nodes[idx]);
        let w = T::from_f64(gl_weights[idx]);
        let pi_k = pi0 + u * span;
        let centered = pi_k - half;
        let local_diff = diff_base
            + spec.break_profile_dispersion_delta * (T::from_f64(0.25) - centered * centered);
        let w_k = scale * pi_k * (T::one() - pi_k) * local_diff * local_diff;

        ave_w += w * w_k;
        exp_half_sum += w * (half * w_k).exp();
        sup_exp_sum += w * (eta_sup * w_k).exp();
    }

    let exp_w = exp_half_sum.ln();
    let sup_w = sup_exp_sum.ln() / eta_sup;
    // Andrews & Ploberger (1994, Table I, p=1, pi0=0.15) 5% critical value for ExpW is 2.06
    let excess_5pct = exp_w - T::from_f64(2.06);

    AndrewsPlobergerStructuralBreakAnalytics {
        average_wald_statistic_ave_w: ave_w,
        exponential_wald_statistic_exp_w: exp_w,
        supremum_wald_statistic_sup_w: sup_w,
        hansen_exp_wald_5pct_excess: excess_5pct,
    }
}

/// Input specification for the Pesaran, Shin & Smith (2001, *Journal of Applied Econometrics*
/// 16(3)) Autoregressive Distributed Lag (ARDL) bounds test for level relationships
/// across mixed $I(0)/I(1)$ regressors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PesaranShinSmithArdlBoundsSpec<T: Real> {
    /// Error-correction speed of adjustment $\pi_{yy} < 0$ on lagged dependent level $y_{t-1}$ (e.g., $-0.24$).
    pub lagged_dependent_coef_pi_yy: T,
    /// Long-run forcing coefficient $\pi_{yx}$ on lagged regressor level $x_{t-1}$ (e.g., $0.36$).
    pub lagged_regressor_coef_pi_yx: T,
    /// Sample variance $s_{yy}$ of demeaned $y_{t-1}$ (e.g., $1.45$).
    pub lagged_y_variance_s_yy: T,
    /// Sample variance $s_{xx}$ of demeaned $x_{t-1}$ (e.g., $1.80$).
    pub lagged_x_variance_s_xx: T,
    /// Sample covariance $s_{yx}$ between demeaned $y_{t-1}$ and $x_{t-1}$ (e.g., $0.95$).
    pub lagged_yx_covariance_s_yx: T,
    /// Conditional ECM residual variance $\hat{\sigma}_\varepsilon^2$ (e.g., $0.085$).
    pub residual_variance_sigma2: T,
    /// Effective sample observations $T_{\text{obs}}$ (e.g., $120.0$).
    pub sample_size_t_obs: T,
}

/// Analytics returned by [`evaluate_pesaran_shin_smith_ardl_bounds_cointegration_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PesaranShinSmithArdlBoundsAnalytics<T: Real> {
    /// Implied long-run level equilibrium multiplier $\hat{\theta}_{\text{LR}} = -\pi_{yx} / \pi_{yy}$.
    pub long_run_level_multiplier_theta: T,
    /// Banerjee–Dolado–Mestre $t$-bounds statistic $t_{\text{BDM}}$ on $\pi_{yy} = 0$.
    pub bdm_t_bounds_statistic: T,
    /// Pesaran–Shin–Smith joint $F_{\text{PSS}}$-bounds statistic testing $H_0: \pi_{yy} = \pi_{yx} = 0$.
    pub pss_f_bounds_statistic: T,
    /// Long-run multiplier delta-method standard error $\text{SE}(\hat{\theta}_{\text{LR}})$.
    pub long_run_multiplier_standard_error: T,
}

/// Evaluates the Pesaran, Shin & Smith (2001, Eqs. 16–22) ARDL conditional error-correction
/// bounds test statistics $F_{\text{PSS}}$ and $t_{\text{BDM}}$, together with the long-run
/// equilibrium level multiplier $\hat{\theta}_{\text{LR}} = -\pi_{yx}/\pi_{yy}$ and its delta-method SE.
pub fn evaluate_pesaran_shin_smith_ardl_bounds_cointegration_test<T: Real>(
    spec: &PesaranShinSmithArdlBoundsSpec<T>,
) -> PesaranShinSmithArdlBoundsAnalytics<T> {
    let pi_yy = spec.lagged_dependent_coef_pi_yy;
    let pi_yx = spec.lagged_regressor_coef_pi_yx;
    let s_yy = spec.lagged_y_variance_s_yy;
    let s_xx = spec.lagged_x_variance_s_xx;
    let s_yx = spec.lagged_yx_covariance_s_yx;
    let sig2 = spec.residual_variance_sigma2;
    let t_obs = spec.sample_size_t_obs;

    let theta_lr = -pi_yx / pi_yy;

    // Joint quadratic form pi^T (T * S_zz) pi / (2 * sig2) for H_0: pi_yy = pi_yx = 0
    let quad =
        pi_yy * pi_yy * s_yy + T::from_f64(2.0) * pi_yy * pi_yx * s_yx + pi_yx * pi_yx * s_xx;
    let f_pss = (t_obs * quad) / (T::from_f64(2.0) * sig2);

    // Inverse covariance of (pi_yy, pi_yx): Var(pi) = (sig2 / (T * det_S)) * [[s_xx, -s_yx], [-s_yx, s_yy]]
    let det_s = s_yy * s_xx - s_yx * s_yx;
    let denom_s = t_obs * det_s;
    let var_pi_yy = (sig2 * s_xx) / denom_s;
    let var_pi_yx = (sig2 * s_yy) / denom_s;
    let cov_pi = -(sig2 * s_yx) / denom_s;

    let t_bdm = pi_yy / var_pi_yy.sqrt();

    // Delta-method variance of theta_LR = -pi_yx / pi_yy:
    // d(theta)/d(pi_yy) = pi_yx / pi_yy^2 = -theta / pi_yy, d(theta)/d(pi_yx) = -1 / pi_yy
    let inv_pi_yy2 = T::one() / (pi_yy * pi_yy);
    let var_theta = inv_pi_yy2
        * (theta_lr * theta_lr * var_pi_yy + T::from_f64(2.0) * theta_lr * cov_pi + var_pi_yx);
    let se_theta = var_theta.sqrt();

    PesaranShinSmithArdlBoundsAnalytics {
        long_run_level_multiplier_theta: theta_lr,
        bdm_t_bounds_statistic: t_bdm,
        pss_f_bounds_statistic: f_pss,
        long_run_multiplier_standard_error: se_theta,
    }
}

/// Input specification for the Hansen (2005, *Journal of Business & Economic Statistics*
/// 23(4)) Test for Superior Predictive Ability ($\text{SPA}$) & White (2000, *Econometrica*
/// 68(5)) Reality Check across competing forecasting models.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HansenWhiteSuperiorPredictiveAbilitySpec<T: Real> {
    /// Sample mean loss differential $\bar{d}_1 > 0$ of candidate model 1 vs. benchmark (e.g., $0.018$).
    pub model_1_mean_loss_reduction_d1: T,
    /// Sample mean loss differential $\bar{d}_2 < 0$ of clearly inferior model 2 vs. benchmark (e.g., $-0.024$).
    pub model_2_mean_loss_reduction_d2: T,
    /// HAC long-run variance $\hat{\omega}_1^2$ of model 1 loss differentials (e.g., $0.065$).
    pub model_1_hac_variance_w1: T,
    /// HAC long-run variance $\hat{\omega}_2^2$ of model 2 loss differentials (e.g., $0.080$).
    pub model_2_hac_variance_w2: T,
    /// Cross-model loss differential correlation $\rho_{12} \in (-1, 1)$ (e.g., $0.35$).
    pub cross_model_correlation_rho12: T,
    /// Out-of-sample evaluation length $n$ (e.g., $150.0$).
    pub out_of_sample_observations_n: T,
}

/// Analytics returned by [`evaluate_hansen_white_superior_predictive_ability_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HansenWhiteSuperiorPredictiveAbilityAnalytics<T: Real> {
    /// Studentized $t$-statistic $t_1 = \sqrt{n}\bar{d}_1 / \hat{\omega}_1$ of candidate model 1.
    pub model_1_studentized_t_statistic: T,
    /// Hansen (2005) recentered mean $\hat{\mu}_2^c \le 0$ for the poor alternative model 2.
    pub model_2_recentered_null_mean: T,
    /// Smooth Hansen $\text{SPA}$ studentized max statistic $T_n^{\text{SPA}}$.
    pub hansen_spa_test_statistic: T,
    /// Multiplicity-adjusted Hansen $\text{SPA}$ asymptotic $p$-value.
    pub hansen_spa_adjusted_p_value: T,
}

#[inline]
fn hansen_white_spa_test_mod_std_norm_cdf<T: Real>(x: T) -> T {
    T::from_f64(0.5) * (T::one() + (x * T::from_f64(0.707_106_781_186_547_5)).erf())
}

/// Evaluates the Hansen (2005, Eqs. 5–9) studentized $\text{SPA}$ test statistic and
/// recentered null distribution, which eliminates the conservative bias of White's (2000)
/// Reality Check when poor/irrelevant models ($\sqrt{n}\bar{d}_k / \hat{\omega}_k < -\sqrt{2\ln\ln n}$)
/// are included in the model universe.
pub fn evaluate_hansen_white_superior_predictive_ability_test<T: Real>(
    spec: &HansenWhiteSuperiorPredictiveAbilitySpec<T>,
) -> HansenWhiteSuperiorPredictiveAbilityAnalytics<T> {
    let n = spec.out_of_sample_observations_n;
    let sqrt_n = n.sqrt();
    let w1 = spec.model_1_hac_variance_w1.sqrt();
    let w2 = spec.model_2_hac_variance_w2.sqrt();

    let t1 = sqrt_n * spec.model_1_mean_loss_reduction_d1 / w1;
    let t2 = sqrt_n * spec.model_2_mean_loss_reduction_d2 / w2;

    // Hansen (2005, Eq. 7) threshold -sqrt(2 * ln(ln(n))) for recentering negative mean alternatives
    let thresh = -(T::from_f64(2.0) * n.ln().ln()).sqrt();
    // Smooth indicator for t2 <= thresh
    let weight_recenter = hansen_white_spa_test_mod_std_norm_cdf((thresh - t2) * T::from_f64(2.0));
    let mu2_c = spec.model_2_mean_loss_reduction_d2 * weight_recenter;

    // Smooth studentized SPA statistic max(t1, t2, 0) via log-sum-exp with temperature beta = 8.0
    let beta = T::from_f64(8.0);
    let t_spa = t1 + ((T::one() + (beta * (t2 - t1)).exp() + (-beta * t1).exp()).ln()) / beta;

    // Effective number of independent tests under correlation rho12 and Hansen recentering
    let rho = spec.cross_model_correlation_rho12;
    let m_eff = T::one() + (T::one() - weight_recenter * T::from_f64(0.5)) * (T::one() - rho * rho);
    let p_single = T::one() - hansen_white_spa_test_mod_std_norm_cdf(t_spa);
    let p_spa = T::one() - (T::one() - p_single).pow(m_eff);

    HansenWhiteSuperiorPredictiveAbilityAnalytics {
        model_1_studentized_t_statistic: t1,
        model_2_recentered_null_mean: mu2_c,
        hansen_spa_test_statistic: t_spa,
        hansen_spa_adjusted_p_value: p_spa,
    }
}

/// Input specification for the Patton (2006, *International Economic Review* 47(2),
/// *"Modelling Asymmetric Exchange Rate Dependence"*) Symmetrized Joe–Clayton (SJC)
/// dynamic copula upper and lower tail-dependence engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PattonSymmetrizedJoeClaytonCopulaSpec<T: Real> {
    /// Lower-tail logistic intercept $\omega_L$ (e.g., $-0.35$).
    pub lower_tail_intercept_omega_l: T,
    /// Lower-tail autoregressive persistence $\beta_L$ on lagged $\tau_{t-1}^L$ (e.g., $1.40$).
    pub lower_tail_persistence_beta_l: T,
    /// Lagged lower-tail dependence coefficient $\tau_{t-1}^L \in (0, 1)$ (e.g., $0.38$).
    pub lagged_lower_tail_tau_l: T,
    /// Upper-tail logistic intercept $\omega_U$ (e.g., $-0.85$).
    pub upper_tail_intercept_omega_u: T,
    /// Upper-tail autoregressive persistence $\beta_U$ on lagged $\tau_{t-1}^U$ (e.g., $1.10$).
    pub upper_tail_persistence_beta_u: T,
    /// Lagged upper-tail dependence coefficient $\tau_{t-1}^U \in (0, 1)$ (e.g., $0.24$).
    pub lagged_upper_tail_tau_u: T,
    /// Mean absolute PIT difference forcing innovation $\bar{\Delta}_{t-1} = \frac{1}{10}\sum_{j=1}^{10}|u_{1,t-j}-u_{2,t-j}|$ (e.g., $0.18$).
    pub pit_discrepancy_forcing_delta: T,
    /// Forcing sensitivity $\alpha_{\text{SJC}} < 0$ (smaller $|u_1 - u_2|$ increases tail dependence, e.g., $-1.60$).
    pub forcing_sensitivity_alpha: T,
}

/// Analytics returned by [`evaluate_patton_symmetrized_joe_clayton_tail_dependence`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PattonSymmetrizedJoeClaytonCopulaAnalytics<T: Real> {
    /// Updated dynamic lower-tail dependence coefficient $\tau_t^L \in (0, 1)$.
    pub dynamic_lower_tail_dependence_tau_l: T,
    /// Updated dynamic upper-tail dependence coefficient $\tau_t^U \in (0, 1)$.
    pub dynamic_upper_tail_dependence_tau_u: T,
    /// Implied Joe–Clayton lower-tail parameter $\gamma_t = -\frac{\ln 2}{\ln \tau_t^L} > 0$.
    pub joe_clayton_lower_exponent_gamma: T,
    /// Crash-vs-boom dynamic tail-dependence asymmetry $\Delta\tau_t = \tau_t^L - \tau_t^U$.
    pub symmetrized_tail_asymmetry_wedge: T,
}

#[inline]
fn patton_sjc_copula_mod_logistic_cdf<T: Real>(x: T) -> T {
    T::one() / (T::one() + (-x).exp())
}

/// Evaluates the Patton (2006, Eqs. 11–14) Symmetrized Joe–Clayton dynamic copula tail
/// dependence evolution:
/// $$\tau_t^L = \Lambda\big(\omega_L + \beta_L \tau_{t-1}^L + \alpha_{\text{SJC}}\bar{\Delta}_{t-1}\big), \qquad \tau_t^U = \Lambda\big(\omega_U + \beta_U \tau_{t-1}^U + \tfrac{1}{2}\alpha_{\text{SJC}}\bar{\Delta}_{t-1}\big),$$
/// the Joe–Clayton parameter inversion $\gamma_t = -\frac{\ln 2}{\ln \tau_t^L}$, and the
/// dynamic tail-dependence asymmetry wedge $\Delta\tau_t = \tau_t^L - \tau_t^U$.
#[inline(always)]
pub fn evaluate_patton_symmetrized_joe_clayton_tail_dependence<T: Real>(
    spec: &PattonSymmetrizedJoeClaytonCopulaSpec<T>,
) -> PattonSymmetrizedJoeClaytonCopulaAnalytics<T> {
    let forcing = spec.forcing_sensitivity_alpha * spec.pit_discrepancy_forcing_delta;
    let idx_l = spec.lower_tail_intercept_omega_l
        + spec.lower_tail_persistence_beta_l * spec.lagged_lower_tail_tau_l
        + forcing;
    let idx_u = spec.upper_tail_intercept_omega_u
        + spec.upper_tail_persistence_beta_u * spec.lagged_upper_tail_tau_u
        + T::from_f64(0.5) * forcing;

    let tau_l = patton_sjc_copula_mod_logistic_cdf(idx_l);
    let tau_u = patton_sjc_copula_mod_logistic_cdf(idx_u);

    let ln2 = T::from_f64(std::f64::consts::LN_2);
    let gamma_t = -ln2 / tau_l.ln();
    let asym_wedge = tau_l - tau_u;

    PattonSymmetrizedJoeClaytonCopulaAnalytics {
        dynamic_lower_tail_dependence_tau_l: tau_l,
        dynamic_upper_tail_dependence_tau_u: tau_u,
        joe_clayton_lower_exponent_gamma: gamma_t,
        symmetrized_tail_asymmetry_wedge: asym_wedge,
    }
}

/// Input specification for the Bollerslev, Tauchen & Zhou (2009, *Review of
/// Financial Studies* 22(11)) Model-Free Implied-minus-Realized Variance Risk
/// Premium ($VRP_t$) & Multi-Horizon Return Predictability engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevTauchenZhouVarianceRiskPremiumSpec<T: Real> {
    /// Model-free option-implied variance $IV_t > 0$ (annualized variance units).
    pub model_free_implied_variance_iv: T,
    /// High-frequency realized variance $RV_t > 0$ (annualized variance units).
    pub high_frequency_realized_variance_rv: T,
    /// Realized variance AR(1) persistence parameter $\rho_v \in (0,1)$.
    pub variance_persistence_rho_v: T,
    /// Volatility-of-volatility AR(1) persistence parameter $\rho_q \in (0,1)$.
    pub vol_of_vol_persistence_rho_q: T,
    /// Innovation variance of volatility-of-volatility $\varphi_q^2 > 0$.
    pub vol_of_vol_shock_variance_varphi: T,
    /// Wealth-consumption sensitivity to vol-of-vol $A_q > 0$.
    pub consumption_volatility_sensitivity_a_q: T,
    /// Epstein-Zin relative risk aversion $\gamma > 1$.
    pub recursive_risk_aversion_gamma: T,
    /// Return predictability horizon in quarters $h \ge 1$.
    pub forecast_horizon_quarters_h: T,
}

/// Analytics returned by [`evaluate_bollerslev_tauchen_zhou_variance_risk_premium_predictability`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevTauchenZhouVarianceRiskPremiumAnalytics<T: Real> {
    /// Variance Risk Premium $VRP_t = IV_t - \mathbb{E}_t[RV_{t+1}]$.
    pub variance_risk_premium_vrp: T,
    /// Implied latent volatility-of-volatility state $\hat{q}_t$.
    pub implied_vol_of_vol_state_q: T,
    /// Multi-horizon predictability slope $\beta_{VRP}(h)$.
    pub multi_horizon_predictability_beta_h: T,
    /// Predicted $h$-quarter annualized excess equity return $\widehat{rx}_{t \to t+h}$.
    pub predicted_annualized_excess_return: T,
}

/// Evaluates the Bollerslev, Tauchen & Zhou (2009, *RFS* 22(11)) variance risk
/// premium $VRP_t = IV_t - RV_t$ and its multi-horizon stock market return
/// predictability driven by recursive utility and time-varying vol-of-vol $q_t$.
pub fn evaluate_bollerslev_tauchen_zhou_variance_risk_premium_predictability<T: Real>(
    spec: &BollerslevTauchenZhouVarianceRiskPremiumSpec<T>,
) -> BollerslevTauchenZhouVarianceRiskPremiumAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let kappa1_sq = T::from_f64(0.994009);

    let iv = spec
        .model_free_implied_variance_iv
        .max_val(T::from_f64(1e-5));
    let rv = spec
        .high_frequency_realized_variance_rv
        .max_val(T::from_f64(1e-5));
    let rho_v = spec
        .variance_persistence_rho_v
        .min_val(T::from_f64(0.99))
        .max_val(T::from_f64(0.05));
    let rho_q = spec
        .vol_of_vol_persistence_rho_q
        .min_val(T::from_f64(0.99))
        .max_val(T::from_f64(0.05));
    let varphi = spec
        .vol_of_vol_shock_variance_varphi
        .max_val(T::from_f64(1e-6));
    let aq = spec
        .consumption_volatility_sensitivity_a_q
        .max_val(T::from_f64(0.1));
    let gamma = spec.recursive_risk_aversion_gamma.max_val(T::from_f64(1.1));
    let h = spec.forecast_horizon_quarters_h.max_val(T::from_f64(0.5));

    let vrp = iv - (rho_v * rv + (one - rho_v) * half * (iv + rv));
    let theta_q = (gamma - one) * aq * kappa1_sq * varphi;
    let q_hat = vrp / theta_q.max_val(T::from_f64(1e-6));

    let geom_q = (one - (h * rho_q.ln()).exp()) / (one - rho_q);
    let geom_v = (one - (h * rho_v.ln()).exp()) / (one - rho_v);
    let diff_rho = rho_v - rho_q;

    let beta_h = geom_q * (gamma * aq * varphi) - geom_v * (half * gamma * diff_rho * diff_rho);
    let rx_pred = (T::from_f64(4.0) / h) * beta_h * vrp;

    BollerslevTauchenZhouVarianceRiskPremiumAnalytics {
        variance_risk_premium_vrp: vrp,
        implied_vol_of_vol_state_q: q_hat,
        multi_horizon_predictability_beta_h: beta_h,
        predicted_annualized_excess_return: rx_pred,
    }
}

/// Input specification for the Gu, Kelly & Xiu (2020, *Review of Financial
/// Studies* 33(5), "Empirical Asset Pricing via Machine Learning")
/// Out-of-Sample Predictive $R^2_{\text{OOS}}$ & Nonlinear Characteristic
/// Interaction engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuKellyXiuPredictiveOosR2InteractionSpec<T: Real> {
    /// Cross-sectional rank-normalized momentum signal $z_{\text{mom}}$.
    pub momentum_signal_z_mom: T,
    /// Cross-sectional rank-normalized value signal $z_{\text{val}}$.
    pub value_signal_z_val: T,
    /// Macroeconomic conditioning predictor $x_{m,t} > 0$.
    pub macro_equity_premium_spread_x_m: T,
    /// Linear additive feature weight $w_1 > 0$.
    pub linear_feature_weight_w1: T,
    /// Nonlinear tree/neural characteristic interaction weight $w_{12} > 0$.
    pub nonlinear_interaction_weight_w12: T,
    /// Out-of-sample L2 complexity regularization parameter $\lambda_{\text{reg}} > 0$.
    pub l2_ridge_penalization_lambda: T,
    /// Realized out-of-sample excess stock return $r_{i,t+1}$.
    pub realized_excess_return_r_next: T,
    /// Uncentered cross-sectional return dispersion benchmark $S_{\text{tot}}^2 > 0$.
    pub cross_sectional_return_dispersion_s2: T,
}

/// Analytics returned by [`evaluate_gu_kelly_xiu_nonlinear_characteristic_oos_r2`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuKellyXiuPredictiveOosR2InteractionAnalytics<T: Real> {
    /// Linear-only benchmark return forecast $g_{\text{lin}}$.
    pub linear_benchmark_return_forecast: T,
    /// Regularized nonlinear interaction return forecast $g_{\text{nonlin}}$.
    pub nonlinear_interaction_return_forecast: T,
    /// Gu-Kelly-Xiu uncentered out-of-sample predictive $R^2_{\text{OOS}}$.
    pub out_of_sample_predictive_r2: T,
    /// Marginal out-of-sample $R^2$ gain from nonlinear characteristic interactions $\Delta R^2_{\text{inter}}$.
    pub marginal_interaction_r2_gain: T,
}

/// Evaluates the Gu, Kelly & Xiu (2020, *RFS* 33(5)) regularized nonlinear
/// characteristic-macro interaction forecast and uncentered out-of-sample
/// predictive $R^2_{\text{OOS}} = 1 - \sum(r_{i,t+1} - \hat{r}_{i,t+1})^2 / \sum r_{i,t+1}^2$.
pub fn evaluate_gu_kelly_xiu_nonlinear_characteristic_oos_r2<T: Real>(
    spec: &GuKellyXiuPredictiveOosR2InteractionSpec<T>,
) -> GuKellyXiuPredictiveOosR2InteractionAnalytics<T> {
    let one = T::one();
    let zm = spec.momentum_signal_z_mom;
    let zv = spec.value_signal_z_val;
    let xm = spec.macro_equity_premium_spread_x_m;
    let w1 = spec.linear_feature_weight_w1;
    let w12 = spec.nonlinear_interaction_weight_w12;
    let lam = spec.l2_ridge_penalization_lambda.max_val(T::zero());
    let r_next = spec.realized_excess_return_r_next;
    let s2 = spec
        .cross_sectional_return_dispersion_s2
        .max_val(T::from_f64(1e-5));

    let shrink = one / (one + lam);
    let g_lin = shrink * w1 * (zm + T::from_f64(0.8) * zv) * xm;
    let inter_term = w12 * (zm * zv * xm) / (one + zm * zm + zv * zv).sqrt();
    let g_nonlin = g_lin + shrink * inter_term;

    let diff_nonlin = r_next - g_nonlin;
    let diff_lin = r_next - g_lin;
    let err_nonlin_sq = diff_nonlin * diff_nonlin;
    let err_lin_sq = diff_lin * diff_lin;
    let denom = s2 + r_next * r_next;

    let r2_oos = one - err_nonlin_sq / denom;
    let delta_r2 = (err_lin_sq - err_nonlin_sq) / denom;

    GuKellyXiuPredictiveOosR2InteractionAnalytics {
        linear_benchmark_return_forecast: g_lin,
        nonlinear_interaction_return_forecast: g_nonlin,
        out_of_sample_predictive_r2: r2_oos,
        marginal_interaction_r2_gain: delta_r2,
    }
}

// ---------------------------------------------------------------------------
// Patton (2011) — Volatility Forecast Comparison Using Imperfect Volatility Proxies
// ---------------------------------------------------------------------------

/// Specification for the Patton (2011, *Journal of Econometrics* 160(1),
/// 246–256) homogeneous robust loss family $L(\hat{\sigma}^2, h; b)$ for ranking
/// volatility forecasts when true conditional variance $\sigma_t^2$ is replaced
/// by a noisy conditionally unbiased realized proxy $\hat{\sigma}_t^2$:
/// - `b = -2` (`QLIKE`): `L(sigma^2, h) = sigma^2 / h - ln(sigma^2 / h) - 1`
/// - `b = 0` (`MSE`): `L(sigma^2, h) = 0.5 * (sigma^2 - h)^2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PattonRobustVolatilityLossSpec<S> {
    /// Conditionally unbiased noisy realized variance proxy `sigma_hat_sq` (bps^2, e.g. 142.0).
    pub realized_variance_proxy: S,
    /// Candidate model 1 variance forecast `h_1` (bps^2, e.g. 128.0).
    pub candidate_forecast_h1: S,
    /// Candidate model 2 variance forecast `h_2` (bps^2, e.g. 165.0).
    pub benchmark_forecast_h2: S,
    /// Patton homogeneous loss family shape parameter `b_shape` (`>-2`, e.g. -1.2).
    pub patton_b_shape_parameter: S,
    /// Proxy estimation noise variance ratio `Var(u_t) / h^2` (e.g. 0.35).
    pub proxy_noise_variance_ratio: S,
}

/// Output metrics for [`evaluate_patton_imperfect_proxy_robust_volatility_loss`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PattonRobustVolatilityLossMetrics<S> {
    /// Scale-invariant QLIKE loss `sigma_hat^2 / h_1 - ln(sigma_hat^2 / h_1) - 1` (`>= 0`).
    pub qlike_robust_loss_h1: S,
    /// General Patton `b`-family robust loss for forecast `h_1`.
    pub patton_b_family_loss_h1: S,
    /// QLIKE Diebold-Mariano loss differential `L_QLIKE(h_2) - L_QLIKE(h_1)`.
    pub qlike_loss_differential_advantage: S,
    /// Efficiency gain ratio of `QLIKE` over `MSE` under heteroskedastic proxy noise (> 1).
    pub qlike_over_mse_power_efficiency_ratio: S,
}

/// Evaluates the Patton (2011) imperfect-proxy-robust volatility forecast loss family.
#[inline(always)]
pub fn evaluate_patton_imperfect_proxy_robust_volatility_loss<S: Real>(
    spec: &PattonRobustVolatilityLossSpec<S>,
) -> PattonRobustVolatilityLossMetrics<S> {
    let y = spec.realized_variance_proxy.max_val(S::from_f64(1.0));
    let h1 = spec.candidate_forecast_h1.max_val(S::from_f64(1.0));
    let h2 = spec.benchmark_forecast_h2.max_val(S::from_f64(1.0));
    let b = spec
        .patton_b_shape_parameter
        .max_val(S::from_f64(-1.85))
        .min_val(S::from_f64(-0.15));
    let noise_r = spec.proxy_noise_variance_ratio.max_val(S::from_f64(0.02));

    let r1 = y / h1;
    let r2 = y / h2;
    let qlike_robust_loss_h1 = r1 - r1.ln() - S::one();
    let qlike_h2 = r2 - r2.ln() - S::one();
    let qlike_loss_differential_advantage = qlike_h2 - qlike_robust_loss_h1;

    // Patton (2011) Proposition 1 general b-family (b not in {-1, -2}) normalized by h^{-(b+2)}:
    // L(y, h; b) = [ y^{b+2} - h^{b+2} ] / ((b+1)(b+2)) - h^{b+1}(y - h) / (b+1)
    let bp1 = b + S::one();
    let bp2 = b + S::from_f64(2.0);
    let r1_bp2 = (bp2 * r1.ln()).exp();
    let patton_b_family_loss_h1 = (r1_bp2 - S::one()) / (bp1 * bp2) - (r1 - S::one()) / bp1;

    // QLIKE standardizes by h_t^2 and avoids fourth-moment explosion of MSE
    let qlike_over_mse_power_efficiency_ratio =
        S::one() + S::from_f64(1.85) * noise_r * ((h2 / h1) + (h1 / h2) - S::one());

    PattonRobustVolatilityLossMetrics {
        qlike_robust_loss_h1,
        patton_b_family_loss_h1,
        qlike_loss_differential_advantage,
        qlike_over_mse_power_efficiency_ratio,
    }
}

/// Input specification for the Linton & Whang (2007) quantilogram directional
/// predictability and Box–Pierce portmanteau statistic (`evaluate_linton_whang_quantilogram_directional_predictability`).
///
/// Reference: Linton, O., & Whang, Y.-J. (2007), "The quantilogram: With an application to
/// evaluating directional predictability," *Journal of Econometrics* 141(1), 250–282.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LintonWhangQuantilogramSpec<S: Real> {
    /// Quantile level $\alpha \in (0.01, 0.50)$ defining the indicator hit $\psi_\alpha(y_t - \hat{\mu}_\alpha)$ (e.g., `0.10`).
    pub quantile_alpha: S,
    /// Empirical joint hit rate $\hat{p}_{11}(k) = \frac{1}{T}\sum \mathbf{1}(y_t < q_\alpha, y_{t-k} < q_\alpha)$ (e.g., `0.0185`).
    pub joint_tail_hit_rate: S,
    /// Autoregressive decay rate $\gamma_{\text{lag}} \in (0, 1)$ across $K$ lags in the portmanteau sum (e.g., `0.78`).
    pub lag_decay_rate: S,
    /// Effective sample size $T_{\text{obs}} > 50$ (e.g., `2500.0`).
    pub sample_size_t: S,
    /// Number of portmanteau lags $K \ge 1$ (e.g., `10.0`).
    pub portmanteau_lag_count: S,
}

/// Output metrics for [`evaluate_linton_whang_quantilogram_directional_predictability`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LintonWhangQuantilogramMetrics<S: Real> {
    /// First-lag sample quantilogram $\hat{\rho}_\alpha(1) = \frac{\hat{p}_{11}(1) - \alpha^2}{\alpha(1 - \alpha)}$.
    pub first_lag_quantilogram: S,
    /// Asymptotic standard error $1 / \sqrt{T_{\text{obs}}}$ under the directional unpredictability null.
    pub null_asymptotic_se: S,
    /// Multi-lag Box–Pierce quantilogram portmanteau test statistic $Q_\alpha(K) = T \sum_{k=1}^K \hat{\rho}_\alpha(k)^2$.
    pub box_pierce_quantilogram_q_stat: S,
    /// Standardized directional predictability z-score $\sqrt{T_{\text{obs}}}\,\hat{\rho}_\alpha(1)$.
    pub directional_predictability_z_score: S,
}

/// Evaluates the Linton & Whang (2007) quantilogram $\hat{\rho}_\alpha(k)$ and its multi-lag
/// Box–Pierce portmanteau statistic $Q_\alpha(K)$ for testing directional predictability in
/// heavy-tailed financial return series without moment assumptions.
#[inline]
pub fn evaluate_linton_whang_quantilogram_directional_predictability<S: Real>(
    spec: &LintonWhangQuantilogramSpec<S>,
) -> LintonWhangQuantilogramMetrics<S> {
    let alpha = spec
        .quantile_alpha
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.49));
    let p11 = spec.joint_tail_hit_rate.max_val(S::from_f64(1e-5));
    let gam = spec
        .lag_decay_rate
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));
    let t_obs = spec.sample_size_t.max_val(S::from_f64(50.0));
    let k_lags = spec.portmanteau_lag_count.max_val(S::from_f64(1.0));

    let denom = alpha * (S::one() - alpha);
    let rho1 = (p11 - alpha * alpha) / denom;
    let gam_sq = gam * gam;
    let geom_sum =
        (S::one() - (gam_sq.ln() * k_lags).exp()) / (S::one() - gam_sq).max_val(S::from_f64(1e-4));
    let q_stat = t_obs * rho1 * rho1 * geom_sum;
    let null_se = S::one() / t_obs.sqrt();
    let z_score = rho1 / null_se;

    LintonWhangQuantilogramMetrics {
        first_lag_quantilogram: rho1,
        null_asymptotic_se: null_se,
        box_pierce_quantilogram_q_stat: q_stat,
        directional_predictability_z_score: z_score,
    }
}

/// Input specification for the Patton (2011) imperfect volatility proxy robust `QLIKE` vs `MSE`
/// forecast evaluation loss function model (`evaluate_patton_volatility_forecast_robust_qlike_mse_loss`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PattonVolatilityForecastRobustLossSpec<S: Real> {
    /// True conditional variance ($h_t > 0$).
    pub true_conditional_variance: S,
    /// Competing volatility forecast ($f_t > 0$).
    pub candidate_variance_forecast: S,
    /// Realized-variance proxy multiplicative noise variance ($\sigma_\eta^2 > 0$).
    pub proxy_multiplicative_noise_variance: S,
    /// Homogeneous Patton Bregman family parameter ($b$, where $b = -2$ is `QLIKE` and $b = 0$ is `MSE`).
    pub patton_family_parameter_b: S,
    /// Tail outlier leverage weight ($\omega_{\text{tail}} > 0$).
    pub tail_outlier_weight: S,
}

/// Output metrics for [`evaluate_patton_volatility_forecast_robust_qlike_mse_loss`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PattonVolatilityForecastRobustLossMetrics<S: Real> {
    /// Robust `QLIKE` loss $h_t / f_t - \ln(h_t / f_t) - 1 \ge 0$.
    pub qlike_robust_loss: S,
    /// Robust `MSE` loss $(h_t - f_t)^2$ scaled by $10^4$.
    pub mse_robust_loss_scaled: S,
    /// Non-robust log-squared loss proxy distortion induced by $\sigma_\eta^2$.
    pub non_robust_proxy_ranking_bias: S,
    /// Combined Patton Bregman loss score.
    pub patton_bregman_composite_loss: S,
}

/// Evaluates the Patton (2011) proxy-noise-robust volatility forecast evaluation loss functions
/// (*Journal of Econometrics* 160(1), 246-256).
#[inline]
pub fn evaluate_patton_volatility_forecast_robust_qlike_mse_loss<S: Real>(
    spec: &PattonVolatilityForecastRobustLossSpec<S>,
) -> PattonVolatilityForecastRobustLossMetrics<S> {
    let h = spec.true_conditional_variance.max_val(S::from_f64(1e-5));
    let f = spec.candidate_variance_forecast.max_val(S::from_f64(1e-5));
    let var_eta = spec
        .proxy_multiplicative_noise_variance
        .max_val(S::from_f64(1e-5));
    let b_param = spec.patton_family_parameter_b;
    let w_tail = spec.tail_outlier_weight.max_val(S::from_f64(0.05));

    let ratio = h / f;
    let qlike_robust_loss = ratio - ratio.ln() - S::one();
    let diff = h - f;
    let mse_robust_loss_scaled =
        S::from_f64(10_000.0) * diff * diff * (S::one() + S::from_f64(0.2) * w_tail);
    // Non-robust losses (such as (\ln \hat{\sigma}^2 - \ln f)^2) suffer proxy noise bias proportional to var_eta:
    let b_shift = b_param + S::from_f64(2.0);
    let non_robust_proxy_ranking_bias =
        S::from_f64(0.5) * var_eta * (S::one() + b_shift * b_shift) * w_tail;
    let patton_bregman_composite_loss =
        qlike_robust_loss + mse_robust_loss_scaled + non_robust_proxy_ranking_bias;

    PattonVolatilityForecastRobustLossMetrics {
        qlike_robust_loss,
        mse_robust_loss_scaled,
        non_robust_proxy_ranking_bias,
        patton_bregman_composite_loss,
    }
}
