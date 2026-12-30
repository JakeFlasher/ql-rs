//! Cointegration, structural breaks, regime switching, HAC/IV inference, predictive ability tests, GARCH, and copula models.

use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_math::{
    bivariate_normal_cdf, inv_norm_cdf, norm_cdf,
    quadrature::gauss_legendre,
    scaled_bivariate_normal_cdf,
    scaled_math::{log_ratio, mul_ratio, scaled_mul_ratio, scaled_normal_tail},
};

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

/// Uses the common observation prefix for the three regression series.
/// The four DiD means are independent of their length or rank.
pub fn evaluate_wooldridge_greene_2sls_iv_and_did<T: Real>(
    s: &WooldridgeGreene2slsDidSpec<T>,
) -> WooldridgeGreene2slsDidReport<T> {
    let n = s
        .endogenous_x
        .len()
        .min(s.instrument_z.len())
        .min(s.outcome_y.len());
    let one = Wide::from_f64(1.);
    let counter = T::sum_products(&[
        (one, [s.treated_pre_mean]),
        (one, [s.control_post_mean]),
        (-one, [s.control_pre_mean]),
    ]);
    // Keep an unrounded counterfactual when computing the effect.
    let att = T::sum_products(&[
        (one, [s.treated_post_mean]),
        (-one, [s.treated_pre_mean]),
        (-one, [s.control_post_mean]),
        (one, [s.control_pre_mean]),
    ]);
    if n == 0 {
        return WooldridgeGreene2slsDidReport {
            ols_slope_beta: T::zero(),
            first_stage_instrument_pi1: T::zero(),
            first_stage_f_statistic: T::zero(),
            two_stage_ls_iv_beta: T::zero(),
            hausman_endogeneity_wedge: T::zero(),
            control_function_residual_coef: T::zero(),
            did_parallel_trend_counterfactual: counter,
            did_treatment_effect_att: att,
        };
    }
    let (x, _, sx) = crate::regression::centered_column(&s.endogenous_x[..n]);
    let (y, _, sy) = crate::regression::centered_column(&s.outcome_y[..n]);
    let (z, _, sz) = crate::regression::centered_column(&s.instrument_z[..n]);
    let mut xx = T::zero();
    let mut zz = T::zero();
    let mut xz = T::zero();
    let mut xy = T::zero();
    let mut zy = T::zero();
    for i in 0..n {
        xx += x[i] * x[i];
        zz += z[i] * z[i];
        xz += x[i] * z[i];
        xy += x[i] * y[i];
        zy += z[i] * y[i];
    }
    // A zero first stage does not identify an IV coefficient. Retain the
    // other estimands, including DiD, independently of this rank condition.
    let nan = T::from_f64(f64::NAN);
    let y_per_x = Wide::from_f64(sy) / sx;
    let ols = if xx.val() > 0. {
        scaled_mul_ratio(T::one(), xy, xx, y_per_x)
    } else {
        nan
    };
    let pi_scaled = if zz.val() > 0. { xz / zz } else { nan };
    let iv_scaled = if xz.val() != 0. { zy / xz } else { nan };
    let pi = if zz.val() > 0. {
        scaled_mul_ratio(T::one(), xz, zz, Wide::from_f64(sx) / sz)
    } else {
        nan
    };
    let iv = if xz.val() != 0. {
        scaled_mul_ratio(T::one(), zy, xz, y_per_x)
    } else {
        nan
    };
    let mut rss = T::zero();
    let mut vu = T::zero();
    for i in 0..n {
        let vhat = (-pi_scaled).mul_add(z[i], x[i]);
        let uhat = (-iv_scaled).mul_add(x[i], y[i]);
        rss += vhat * vhat;
        vu += vhat * uhat;
    }
    let f = if n <= 2 || xx.val() == 0. {
        nan
    } else if rss.val() == 0. {
        T::from_f64(f64::INFINITY)
    } else {
        pi_scaled * pi_scaled * zz * ((n - 2) as f64) / rss
    };
    let cf = if rss.val() > 0. {
        scaled_mul_ratio(T::one(), vu, rss, y_per_x)
    } else {
        nan
    };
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
    let chen_err = c11.abs() + c12.abs() + c21.abs() + c22.abs();
    let shuf_err = ((s12 + s21) - s1 * s2).abs();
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

/// Average retained training fraction over contiguous, equal-width folds.
/// The overlap horizon counts neighbors on either side of the test block.
/// Embargo is an additional fraction of the full sample after the test block.
/// These counts presume equally spaced observations and fixed label horizons.
pub fn evaluate_lopez_de_prado_deflated_sharpe_and_purged_cv<T: Real>(
    spec: &LopezDePradoDsrPurgedCvSpec<T>,
) -> LopezDePradoDsrPurgedCvReport<T> {
    let gamma_em = T::from_f64(std::f64::consts::EULER_GAMMA);
    let k_tr = spec.num_independent_trials_k;
    let sr0 = if k_tr.val() == 1. {
        T::zero()
    } else {
        // Use lower-tail probabilities so many trials do not round 1-1/k to 1.
        let tail = T::one() / k_tr;
        -spec.trials_sharpe_std
            * ((T::one() - gamma_em) * inv_norm_cdf(tail)
                + gamma_em * inv_norm_cdf(tail / std::f64::consts::E))
    };

    let sr = spec.observed_sharpe_ratio;
    let one = Wide::from_f64(1.);
    let u = T::one();
    let var_infl = T::sum_products(&[
        (one, [u, u, u]),
        (-one, [spec.return_skewness, sr, u]),
        (one * 0.25, [spec.return_kurtosis, sr, sr]),
        (one * -0.25, [sr, sr, u]),
    ]);
    let se_sr = if spec.sample_length_t.val() > 1. && var_infl.val() >= 0. {
        var_infl.sqrt() / (spec.sample_length_t - u).sqrt()
    } else {
        T::from_f64(f64::NAN)
    };
    let psr0 = norm_cdf(sr / se_sr);
    let dsr = norm_cdf((sr - sr0) / se_sr);

    let k_folds = spec.cv_folds_k;
    let unpurged_frac = (k_folds - T::one()) / k_folds;
    // Average min(distance to sample edge, blocked fraction) over
    // distances 0, 1/K, ..., (K-1)/K without looping over the folds.
    let blocked = |q: T| {
        let whole = (q.val() * k_folds.val()).floor().min(k_folds.val() - 1.);
        let edges = T::from_f64(whole * (whole + 1.) * 0.5) / k_folds;
        (edges + q * (k_folds - (whole + 1.))) / k_folds
    };
    let overlap = spec.label_overlap_horizon_h / spec.total_cv_samples_n;
    let purged_frac =
        (unpurged_frac - blocked(overlap) - blocked(overlap + spec.embargo_fraction_pct))
            .max_val(T::zero());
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

// A negative discrete root has a half-life for the magnitude of the
// response but cannot be embedded in a scalar continuous-time OU model.
fn spread_decay<T: Real>(change: T) -> (T, T) {
    let phi = T::one() + change;
    let nan = T::from_f64(f64::NAN);
    if phi.val() < 0. {
        let decay = -(-phi).ln();
        return (
            nan,
            if decay.val() > 0. {
                T::from_f64(std::f64::consts::LN_2) / decay
            } else {
                nan
            },
        );
    }
    if change.val() == 0. {
        return (-change.ln_1p(), T::from_f64(f64::INFINITY));
    }
    if phi.val() == 0. {
        return (T::from_f64(f64::INFINITY), T::zero());
    }
    let k = -change.ln_1p();
    (
        k,
        if k.val() > 0. {
            T::from_f64(std::f64::consts::LN_2) / k
        } else {
            nan
        },
    )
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
    let change = (-spec.cointegrating_hedge_ratio_beta).mul_add(
        spec.error_correction_speed_alpha2,
        spec.error_correction_speed_alpha1,
    );
    let phi = T::one() + change;
    let (kappa, half_life) = spread_decay(change);
    let sigma = spec.spread_innovation_vol_sigma_eps;
    let stat_vol = if change.val() > -2. && change.val() < 0. && sigma.val() >= 0. {
        mul_ratio(T::one(), sigma, (-change).sqrt() * (change + 2.).sqrt())
    } else {
        T::from_f64(f64::NAN)
    };
    let next_z = phi * spec.current_spread_deviation_zt;

    let [l1, l2] = spec.canonical_eigenvalues_lambda;
    let max_eig = -spec.sample_size_t * (-l1.max_val(l2)).ln_1p();
    let trace_stat = -spec.sample_size_t * ((-l1).ln_1p() + (-l2).ln_1p());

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

/// Exponential transition in the positive part of z²−c². The process
/// follows the inner regime throughout the symmetric transaction-cost band.
/// The half-life and variance hold the current coefficient fixed.
pub fn evaluate_tsay_star_threshold_autoregression_band<T: Real>(
    spec: &TsayEstarThresholdAutoregressionSpec<T>,
) -> TsayEstarThresholdAutoregressionReport<T> {
    let z = spec.current_mispricing_z;
    let c = spec.transaction_cost_threshold_c;
    let gam = spec.transition_smoothness_gamma;
    let k_in = spec.inner_band_reversion_speed_kappa_in;
    let k_out = spec.outer_arbitrage_reversion_speed_kappa_out;
    let g = if !(c.val() >= 0. && gam.val() >= 0.) {
        T::from_f64(f64::NAN)
    } else if c.val() == 0. && z.val() == 0. {
        -(-(gam * z * z)).exp_m1()
    } else if z.val().abs() <= c.val() {
        T::zero()
    } else {
        let distance = z.abs();
        let q = T::sum_products(&[(Wide::from_f64(1.), [gam, distance - c, distance + c])]);
        -(-q).exp_m1()
    };
    let k_eff = k_in * (T::one() - g) + k_out * g;
    let dz = -k_eff * z;
    let z_next = (T::one() - k_eff) * z;
    let half_life = spread_decay(-k_eff).1;
    let hl_ratio = spread_decay(-k_in).1 / spread_decay(-k_out).1;
    let sigma = spec.innovation_volatility_sigma_eps;
    let stat_var = if k_eff.val() > 0. && k_eff.val() < 2. && sigma.val() >= 0. {
        mul_ratio(sigma, sigma, k_eff * (T::from_f64(2.) - k_eff))
    } else {
        T::from_f64(f64::NAN)
    };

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

// Newey & West (1987) & Andrews (1991) Automatic-Bandwidth (`AR(1)` Plug-In) `HAC`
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

/// Andrews AR(1) plug-in bandwidths and kernel sums restricted to the
/// supplied three lags. The autocovariances refer to the scalar influence
/// series for beta. Additional lags are assumed to vanish.
pub fn evaluate_newey_west_andrews_hac_variance<T: Real>(
    spec: &NeweyWestAndrewsHacVarianceSpec<T>,
) -> NeweyWestAndrewsHacVarianceReport<T> {
    let g0 = spec.sample_variance_gamma0;
    let n = spec.sample_size_n;
    let lags = [
        spec.autocovariance_lag1_gamma1,
        spec.autocovariance_lag2_gamma2,
        spec.autocovariance_lag3_gamma3,
    ];
    let rho = lags[0] / g0;
    let nan = T::from_f64(f64::NAN);
    if !(g0.val() > 0. && rho.val().abs() < 1. && n.val() > 0.) {
        return NeweyWestAndrewsHacVarianceReport {
            newey_west_optimal_bandwidth: nan,
            andrews_qs_optimal_bandwidth: nan,
            bartlett_long_run_variance: nan,
            quadratic_spectral_long_run_variance: nan,
            hac_variance_inflation_factor: nan,
            hac_robust_standard_error: nan,
            hac_robust_t_statistic: nan,
        };
    }

    // Andrews (1991), equations 6.2 and 6.4. At zero bandwidth the only
    // nonzero kernel weight is the unit weight on lag zero.
    let (s_nw, s_qs) = if rho.val() == 0. {
        (T::zero(), T::zero())
    } else {
        let a = rho * 2. / ((T::one() - rho) * (T::one() + rho));
        let b = rho * 2. / ((T::one() - rho) * (T::one() - rho));
        (
            a.abs().powf(2. / 3.) * n.powf(1. / 3.) * 1.1447,
            b.abs().powf(0.4) * n.powf(0.2) * 1.3221,
        )
    };
    let mut omega_nw = g0;
    let mut omega_qs = g0;
    for (i, g) in lags.into_iter().enumerate() {
        let lag = (i + 1) as f64;
        if s_nw.val() > lag {
            omega_nw += (T::one() - T::from_f64(lag) / s_nw) * g * 2.;
        }
        if s_qs.val() > 0. {
            let x = T::from_f64(lag * 6. * std::f64::consts::PI / 5.) / s_qs;
            omega_qs += evaluate_newey_west_andrews_hac_variance_qs_kernel(x) * g * 2.;
        }
    }

    let vif = omega_qs / g0;
    let se_hac = omega_qs.sqrt() / n.sqrt();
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

// Bartlett truncation at h-1 and the Harvey–Leybourne–Newbold correction.
// The factored form also handles an evaluation window only one step longer than h.
fn forecast_test_factors<T: Real>(h: T, n: T) -> (T, T) {
    if !(h.val() >= 1. && n.val() > h.val()) {
        let nan = T::from_f64(f64::NAN);
        return (nan, nan);
    }
    let remaining = n - h;
    (
        (h - T::one()) / h,
        ((remaining / n) * ((remaining + T::one()) / n)).sqrt(),
    )
}

/// Squared losses under centered Gaussian errors. Only the supplied lag
/// enters the Bartlett correction. Combination weights lie in `[0, 1]`.
pub fn evaluate_diebold_mariano_hln_forecast_test<T: Real>(
    spec: &DieboldMarianoHlnForecastTestSpec<T>,
) -> DieboldMarianoHlnForecastTestReport<T> {
    let l1 = spec.model1_mse_loss_l1;
    let l2 = spec.model2_mse_loss_l2;
    let rho = spec.forecast_error_correlation_rho12;
    let t_obs = spec.evaluation_sample_size_t;
    let h = spec.forecast_horizon_steps_h;
    let d_bar = l1 - l2;
    let nan = T::from_f64(f64::NAN);
    if !(l1.val() >= 0.
        && l2.val() >= 0.
        && l1.val().is_finite()
        && l2.val().is_finite()
        && rho.val().abs() <= 1.
        && h.val() >= 1.
        && t_obs.val() > h.val())
    {
        return DieboldMarianoHlnForecastTestReport {
            mean_loss_differential_dbar: d_bar,
            long_run_loss_differential_variance: nan,
            raw_diebold_mariano_statistic: nan,
            hln_small_sample_correction_factor: nan,
            hln_corrected_dm_statistic: nan,
            bates_granger_optimal_weight_model1: nan,
            combined_forecast_mse_reduction: nan,
        };
    }

    let (w_h, hln_factor) = forecast_test_factors(h, t_obs);
    let unit = l1.val().max(l2.val());
    let lag_zero = w_h.val() == 0. && !w_h.has_nonzero_derivative_lanes();
    let (lrv, dm_raw, w1_opt, mse_red) = if unit == 0. {
        let lrv = if lag_zero {
            T::zero()
        } else {
            w_h * spec.loss_differential_autocov_lag1 * 2.
        };
        let dm_raw = if lrv.val() > 0. {
            mul_ratio(d_bar, t_obs.sqrt(), lrv.sqrt())
        } else {
            nan
        };
        (lrv, dm_raw, T::from_f64(0.5), T::zero())
    } else {
        // Work in relative squared-loss units. The reported long-run variance
        // can overflow or underflow while the studentized statistic stays finite.
        let a = l1 / unit;
        let b = l2 / unit;
        let gap = d_bar / unit;
        let lag = if lag_zero {
            T::zero()
        } else {
            w_h * spec.loss_differential_autocov_lag1 / unit / unit
        };
        let lrv_relative =
            (gap * gap + (T::one() - rho) * (T::one() + rho) * a * b * 2. + lag) * 2.;
        let lrv = lrv_relative * unit * unit;
        let dm_raw = if lrv_relative.val() > 0. {
            mul_ratio(gap, t_obs.sqrt(), lrv_relative.sqrt())
        } else {
            nan
        };
        // For the better forecast m the reduction from the optimal blend
        // equals (m−Cov)²/Var(e1−e2) whenever the optimum is interior.
        let (w1_opt, mse_red) = if d_bar.val() == 0. && rho.val() == 1. {
            (T::from_f64(0.5), T::zero())
        } else if l1.val() == 0. || l2.val() == 0. {
            (if l1.val() == 0. { T::one() } else { T::zero() }, T::zero())
        } else {
            let (s1, s2) = (a.sqrt(), b.sqrt());
            let delta = gap / (s1 + s2);
            let independent = (T::one() - rho) * s1 * s2;
            let denom = delta * delta + independent * 2.;
            let first = l1.val() <= l2.val();
            let saving = if first {
                s1.mul_add(delta, independent)
            } else {
                (-s2).mul_add(delta, independent)
            }
            .max_val(T::zero());
            let other = saving / denom;
            let w = if first { T::one() - other } else { other };
            (w, saving * unit * other)
        };
        (lrv, dm_raw, w1_opt, mse_red)
    };
    let dm_hln = dm_raw * hln_factor;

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
    /// Asymptotic AR(1) t-ratio. An empirical ADF requires the lag regression.
    pub engle_granger_adf_t_statistic: T,
    pub ornstein_uhlenbeck_kappa_annual: T,
    pub mean_reversion_half_life_periods: T,
    pub stationary_spread_variance: T,
    pub expected_next_step_spread_change: T,
}

pub fn evaluate_engle_granger_cointegration_ecm_half_life<T: Real>(
    spec: &EngleGrangerCointegrationEcmHalfLifeSpec<T>,
) -> EngleGrangerCointegrationEcmHalfLifeReport<T> {
    let var_x = spec.variance_asset_x;
    let cov_xy = spec.covariance_xy;
    let phi = spec.spread_lag1_autocorrelation_phi;
    let sig_e = spec.spread_innovation_sigma_e;
    let t_obs = spec.sample_observations_t;
    let dt = spec.time_step_years_dt;

    let beta_coint = cov_xy / var_x;
    let alpha_ecm = phi - T::one();

    // Asymptotic SE(phi_hat) = sqrt((1 - phi^2) / T) and Engle-Granger ADF t-stat = (phi - 1) / SE(phi):
    let one_m_phi2 = (T::one() - phi) * (T::one() + phi);
    let se_phi = (one_m_phi2 / t_obs).sqrt();
    let adf_t = alpha_ecm / se_phi;

    let (decay, half_life_periods) = if phi.val() > 0. {
        let k = -phi.ln();
        (
            k,
            if phi.val() == 1. {
                T::from_f64(f64::INFINITY)
            } else if phi.val() < 1. {
                T::from_f64(std::f64::consts::LN_2) / k
            } else {
                T::from_f64(f64::NAN)
            },
        )
    } else {
        spread_decay(alpha_ecm)
    };
    let ou_kappa = decay / dt;
    let stat_var = if one_m_phi2.val() > 0. {
        mul_ratio(sig_e, sig_e, one_m_phi2)
    } else {
        T::from_f64(f64::NAN)
    };
    let exp_dz = alpha_ecm * spec.current_disequilibrium_spread_z;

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
    let p11 = spec.true_positive_up_fraction_p11;
    let p00 = spec.true_negative_down_fraction_p00;
    let p01 = spec.false_positive_up_fraction_p01;
    let n_obs = spec.sample_observations_t;
    let abs_move_bps = spec.mean_absolute_return_move_bps;
    let w = Wide::from_f64(1.);
    let p10 = T::sum_products(&[(w, [T::one()]), (-w, [p11]), (-w, [p00]), (-w, [p01])]);
    let p_hat = p11 + p00;
    let (py, qy) = (p11 + p10, p00 + p01);
    let (pf, qf) = (p11 + p01, p00 + p10);
    let p_star = py * pf + qy * qf;
    // P_hat − P_star = 2 det(P). Keep the small cell products until
    // subtraction, even when both hit rates round to the same float.
    let det = T::sum_products(&[(w, [p11, p00]), (-w, [p01, p10])]);
    let se = py.sqrt() * qy.sqrt() * pf.sqrt() * qf.sqrt() * (T::one() - T::one() / n_obs).sqrt();
    let pt_stat = mul_ratio(det, n_obs.sqrt(), se);
    let kss = (det / py) / qy;
    let edge_bps = det * 4. * abs_move_bps;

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

/// Last and average forecast over days 1..=k under h_j = ω + φ h_(j−1).
pub(super) fn affine_forecast<T: Real>(h1: T, omega: T, phi: T, k: T) -> (T, T) {
    let delta = phi - T::one();
    // Nonpositive persistence requires a discrete horizon.
    let decay = if phi.val() <= 0. {
        phi.powf(k.val() - 1.)
    } else {
        ((k - T::one()) * phi.ln()).exp()
    };
    // Near a unit root, expand (S_k/k − 1)/(φ − 1) for the geometric sum S.
    let (prior_sum, avg_decay, avg_sum) = if delta.val().abs() * k.val().max(4.) < 0.25 {
        let mut term = (k - T::one()) * 0.5;
        let mut avg = term;
        for j in 2..=14 {
            term *= delta * (k - j as f64) / ((j + 1) as f64);
            avg += term;
        }
        let avg_decay = T::one() + delta * avg;
        ((k * avg_decay - T::one()) / phi, avg_decay, avg)
    } else {
        let avg_decay = (decay * phi - T::one()) / delta / k;
        (
            (decay - T::one()) / delta,
            avg_decay,
            (avg_decay - T::one()) / delta,
        )
    };
    (
        decay * h1 + omega * prior_sum,
        h1 * avg_decay + omega * avg_sum,
    )
}

pub fn evaluate_bollerslev_tsay_garch_term_structure_kurtosis<T: Real>(
    spec: &BollerslevTsayGarchTermStructureSpec<T>,
) -> BollerslevTsayGarchTermStructureReport<T> {
    let omega = spec.garch_intercept_omega;
    let alpha = spec.arch_shock_alpha;
    let phi = alpha + spec.garch_persistence_beta;
    let h1 = spec.current_daily_variance_h1;
    let kappa_z = spec.innovation_kurtosis_kappa_z;
    let k = spec.forecast_horizon_days_k;
    let delta = phi - T::one();
    let infinity = T::from_f64(f64::INFINITY);
    let h_inf = if phi.val() < 1. {
        omega / (-delta)
    } else {
        infinity
    };

    let (h_k, h_avg) = affine_forecast(h1, omega, phi, k);
    let sig_ann = (h_avg * 252.).sqrt();
    let half_life = if phi.val() == 0. {
        T::zero()
    } else if phi.val() < 1. {
        T::from_f64(std::f64::consts::LN_2) / (-phi.ln())
    } else {
        infinity
    };

    // Bollerslev's fourth moment exists only when E[(αZ² + β)²] < 1.
    let one_m_phi2 = -delta * (T::one() + phi);
    let denom = one_m_phi2 - (kappa_z - T::one()) * alpha * alpha;
    let ex_kurt = if denom.val() > 0. {
        kappa_z * one_m_phi2 / denom - 3.
    } else {
        infinity
    };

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
    let n = spec.cross_section_dimension_n;
    let t_dim = spec.time_series_dimension_t;
    let k = spec.candidate_factor_count_k;
    let sig_x2 = spec.total_panel_variance_sigma_x2;
    let r2_k = spec.explained_variance_fraction_r2_k;
    let beta_f = spec.diffusion_forecast_beta_f;
    let s_f = spec.factor_shock_signal_s_f;
    let nan = T::from_f64(f64::NAN);
    if !(n.val() >= 1.
        && n.val().is_finite()
        && t_dim.val() >= 1.
        && t_dim.val().is_finite()
        && k.val() >= 0.
        && k.val().is_finite()
        && sig_x2.val() > 0.
        && sig_x2.val().is_finite()
        && (0.0..=1.0).contains(&r2_k.val()))
    {
        return BaiNgApproximateFactorIcp2Report {
            residual_idiosyncratic_mse_v_k: nan,
            bai_ng_complexity_penalty: nan,
            bai_ng_ic_p2_criterion: nan,
            bai_ng_pc_p2_criterion: nan,
            finite_n_factor_reliability_ratio: nan,
            attenuated_diffusion_index_forecast: nan,
        };
    }

    let v_k = (T::one() - r2_k) * sig_x2;

    // Bai & Ng (2002, Section 5, Eq. 9): exact C_NT^2 = min(N, T) penalty.
    let c_nt2 = n.min_val(t_dim);
    let penalty_rate = (T::one() / n + T::one() / t_dim) * c_nt2.ln();
    let penalty = k * penalty_rate;

    let ic_p2 = v_k.ln() + penalty;
    // PC_p2(k) = V(k) + k * sigma_hat^2 * penalty_rate requires a consistent
    // residual variance estimate V(k_max) for k > 0; at k = 0 the penalty vanishes.
    let (pc_p2, reliability, forecast) = if k.val() == 0. {
        (v_k, T::zero(), T::zero())
    } else {
        // Stock & Watson (2002) finite-N signal-to-noise reliability of PCA factor estimate:
        let signal = n * r2_k;
        let reliability = signal / (signal + k * (T::one() - r2_k));
        (nan, reliability, reliability * beta_f * s_f)
    };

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

    let rho12 = (h12 / h11.sqrt()) / h22.sqrt();
    let beta_1_on_2 = h12 / h22;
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
    let xi2_pred = (T::one() - p11) * xi1_prev + p22 * xi2_prev;

    // Shift both log densities on the support of the prior before normalizing.
    // The common Gaussian constant cancels from the posterior.
    let log_density = |mu: T, sigma: T| {
        let z = (spec.observed_realization_yt - mu) / sigma;
        -sigma.ln() - z * 0.5 * z
    };
    let l1 = log_density(spec.expansion_mean_mu1, spec.expansion_volatility_sigma1);
    let l2 = log_density(spec.recession_mean_mu2, spec.recession_volatility_sigma2);
    let shift = if xi1_pred.val() == 0. {
        l2
    } else if xi2_pred.val() == 0. {
        l1
    } else {
        l1.max_val(l2)
    };
    let weight = |prior: T, l: T| {
        // A zero state probability can still have a nonzero derivative.
        // Skip the excluded density only when its ratio is unrepresentable.
        if prior.val() == 0. {
            let log_ratio = l.val() - shift.val();
            if !log_ratio.is_finite() || log_ratio > f64::MAX.ln() {
                return T::zero();
            }
        }
        prior * (l - shift).exp()
    };
    let w1 = weight(xi1_pred, l1);
    let w2 = weight(xi2_pred, l2);
    let sum = w1 + w2;
    let log_lik = sum.ln() + shift - 0.5 * std::f64::consts::TAU.ln();
    let xi1_filt = w1 / sum;
    let xi2_filt = w2 / sum;

    // 4. Next-step predictive probabilities xi_{j, t+1|t} and conditional mean E[y_{t+1} | F_t]
    let xi1_next = p11 * xi1_filt + one_m_p22 * xi2_filt;
    let xi2_next = (T::one() - p11) * xi1_filt + p22 * xi2_filt;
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
    /// Largest Market 1 information share across both Cholesky orderings.
    pub hasbrouck_information_share_upper_bound: T,
    /// Hasbrouck (1995) Cholesky midpoint Information Share $IS_1^{\text{mid}} = \frac{1}{2}(IS_1^{\text{upper}} + IS_1^{\text{lower}})$.
    pub hasbrouck_midpoint_information_share: T,
}

/// Evaluates the Hasbrouck (1995) Information Shares and Gonzalo-Granger (1995) Component Share
/// for two cointegrated trading venues.
pub fn evaluate_hasbrouck_gonzalo_granger_price_discovery_information_share<T: Real>(
    spec: &HasbrouckGonzaloGrangerSpec<T>,
) -> HasbrouckGonzaloGrangerAnalytics<T> {
    let a1 = spec.venue1_error_correction_speed_alpha1;
    let a2 = spec.venue2_error_correction_speed_alpha2;
    let rho = spec.cross_venue_innovation_correlation_rho;
    let psi1 = a2 / (a1 + a2);
    let psi2 = a1 / (a1 + a2);
    let p1 = psi1 * spec.venue1_innovation_volatility_sigma1;
    let p2 = psi2 * spec.venue2_innovation_volatility_sigma2;
    let orthogonal = (T::one() - rho) * (T::one() + rho);
    let shared = p1 + rho * p2;
    let v_eff = shared * shared + orthogonal * p2 * p2;

    // Hasbrouck (1995), Eq. 16. For negatively correlated innovations
    // ordering Market 1 last can give it the larger share.
    let first = shared * shared / v_eff;
    let last = orthogonal * p1 * p1 / v_eff;
    let is1_upper = first.max_val(last);
    let is1_mid = (first + last) * 0.5;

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
    let alpha = spec.error_correction_speed_alpha;
    let sig_eps = spec.innovation_volatility_sigma_eps;
    let r_sq = spec.canonical_correlation_r_sq;

    let z_t = spec.current_log_price_y
        - spec.equilibrium_intercept_mu
        - spec.cointegration_hedge_ratio_beta * spec.current_log_price_x;

    // Stationary AR(1) variance of z_t under phi = 1 - alpha: Var(z) = sigma_eps^2 / (alpha * (2 - alpha))
    let sig_z = sig_eps / (alpha * (T::from_f64(2.0) - alpha)).sqrt();
    let z_score = z_t / sig_z;

    let kappa_ecm = -(-alpha).ln_1p();
    let half_life = T::from_f64(std::f64::consts::LN_2) / kappa_ecm;

    // Johansen canonical eigenvalue statistic lambda_J = -ln(1 - R_canon^2)
    let johansen_lambda = -(-r_sq).ln_1p();
    let ecm_sharpe = (alpha * z_t.abs() / sig_eps) * johansen_lambda.sqrt();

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
    let p_obs = spec.out_of_sample_observations_p;
    let r_obs = spec.in_sample_estimation_observations_r;
    let h = spec.forecast_horizon_steps_h;
    let v_theta = spec.parameter_estimation_variance_v_theta;
    let nan = T::from_f64(f64::NAN);
    if !(h.val() >= 1.
        && p_obs.val() > h.val()
        && r_obs.val() > 0.
        && spec.lag0_loss_diff_variance_gamma0.val() >= 0.
        && v_theta.val() >= 0.)
    {
        return DieboldMarianoWestForecastAnalytics {
            dmw_long_run_loss_differential_variance: nan,
            asymptotic_dmw_t_statistic: nan,
            harvey_leybourne_newbold_correction_factor: nan,
            hln_adjusted_dmw_t_statistic: nan,
        };
    }

    let (w_bartlett, kappa_hln) = forecast_test_factors(h, p_obs);
    let lag1_term = if w_bartlett.val() == 0. && !w_bartlett.has_nonzero_derivative_lanes() {
        T::zero()
    } else {
        w_bartlett * spec.lag1_loss_diff_autocovariance_gamma1 * 2.
    };
    // West (1996), Table I, recursive estimation multiplier.
    let west_term = if v_theta.val() == 0. && !v_theta.has_nonzero_derivative_lanes() {
        T::zero()
    } else {
        let pi_ratio = p_obs / r_obs;
        let west_mult = if pi_ratio.val().abs() < 1e-4 {
            pi_ratio
                * (T::one()
                    - pi_ratio
                        * (T::from_f64(2. / 3.) - pi_ratio * (T::from_f64(0.5) - pi_ratio * 0.4)))
        } else {
            (T::one() - pi_ratio.ln_1p() / pi_ratio) * 2.
        };
        west_mult * v_theta
    };
    let omega_dmw = spec.lag0_loss_diff_variance_gamma0 + lag1_term + west_term;
    let dmw_stat = if omega_dmw.val() > 0. {
        mul_ratio(
            spec.mean_loss_differential_d_bar,
            p_obs.sqrt(),
            omega_dmw.sqrt(),
        )
    } else {
        nan
    };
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
    /// Exact Andrews (1993) Supremum Wald statistic $\text{SupW}_T$ of the stylized profile.
    pub supremum_wald_statistic_sup_w: T,
    /// One-slope Hansen 5% excess at 15% trim. Other trims have different critical values and return `NaN`.
    pub hansen_exp_wald_5pct_excess: T,
}

/// Hansen (1997) / `strucchange` 15%-trim, one-slope 5% critical value for `ExpW`.
const HANSEN_1997_EXP_W_5PCT_CRIT_PI15: f64 = 2.042_416_692_331_36;

/// Evaluates the Andrews (1993) and Andrews & Ploberger (1994) $\text{AveW}_T$, $\text{ExpW}_T$,
/// and exact $\text{SupW}_T$ structural change test statistics for the stylized break profile
/// on the continuous trimmed interval $[\pi_0, 1 - \pi_0]$.
/// With $q = p(1-p)$, the slope difference at break fraction $p$ is
/// $\hat\beta_2-\hat\beta_1 + \delta_{\text{profile}} q$.
/// Only the 15% trim has a calibrated critical value.
pub fn evaluate_andrews_ploberger_hansen_sup_exp_ave_wald_structural_break_test<T: Real>(
    spec: &AndrewsPlobergerStructuralBreakSpec<T>,
) -> AndrewsPlobergerStructuralBreakAnalytics<T> {
    let t_obs = spec.sample_size_t_obs;
    let sig2 = spec.residual_variance_sigma2;
    let q_xx = spec.regressor_second_moment_q_xx;
    let pi0 = spec.trimming_fraction_pi0;
    let nan = T::from_f64(f64::NAN);
    if !(t_obs.val() >= 0.
        && t_obs.val().is_finite()
        && sig2.val() > 0.
        && sig2.val().is_finite()
        && q_xx.val() >= 0.
        && q_xx.val().is_finite()
        && (0.0..0.5).contains(&pi0.val())
        && spec.pre_break_slope_beta1.val().is_finite()
        && spec.post_break_slope_beta2.val().is_finite()
        && spec.break_profile_dispersion_delta.val().is_finite())
    {
        return AndrewsPlobergerStructuralBreakAnalytics {
            average_wald_statistic_ave_w: nan,
            exponential_wald_statistic_exp_w: nan,
            supremum_wald_statistic_sup_w: nan,
            hansen_exp_wald_5pct_excess: nan,
        };
    }

    // Express the slope gap and dispersion in residual standard deviations
    // before forming squares, so a change of response units cancels.
    let sigma = sig2.sqrt();
    let diff_base = (spec.post_break_slope_beta2 - spec.pre_break_slope_beta1) / sigma;
    let delta = spec.break_profile_dispersion_delta / sigma;
    let scale = t_obs * q_xx;
    let half_span = T::from_f64(0.5) - pi0;
    let q0 = pi0 * (T::one() - pi0);
    let q_mid = T::from_f64(0.25);

    let wald_at_q = |q: T| {
        let d = delta.mul_add(q, diff_base);
        scale * q * d * d
    };

    // q = 1/4 − t² on the symmetric half interval 0 ≤ t ≤ 1/2 − π₀.
    // The average integrates a sextic, so the cached 8-point rule is exact.
    let mut ave_w = T::zero();
    for (u, w) in gauss_legendre(8).unit_interval() {
        let t = half_span * u;
        ave_w += wald_at_q((-t).mul_add(t, q_mid)) * w;
    }

    // Split at both stationary points of q (b + δq)². Keep the active
    // endpoints so a narrow interior maximum moves with the quadrature.
    let mut knots = [(T::zero(), q_mid); 4];
    let mut count = 1;
    let mut sup_w = wald_at_q(q_mid).max_val(wald_at_q(q0));
    if delta.val() != 0. {
        let root = -diff_base.val() / delta.val();
        for divisor in [1., 3.] {
            let q = root / divisor;
            if q > q0.val() && q < 0.25 && (0.25 - q).sqrt() < half_span.val() {
                let q = (-diff_base / delta) / divisor;
                knots[count] = ((q_mid - q).sqrt(), q);
                count += 1;
                if divisor == 3. {
                    sup_w = sup_w.max_val(wald_at_q(q));
                }
            }
        }
    }
    knots[count] = (half_span, q0);

    // Expand W(q) exactly around the higher endpoint of each monotone
    // panel. Directly subtracting two large Wald values erases narrow peaks.
    fn log_drop<T: Real>(x: T, origin: T, scale: T, delta: T, slope: T, linear: T) -> T {
        let dq = -x * (origin * 2. + x);
        let y = delta * dq;
        scale * dq * y.mul_add(linear + y, slope) * -0.5
    }
    let rule = gauss_legendre(24);
    let small = sup_w.val() < 1.;
    let mut exp_acc = T::zero();
    for pair in knots[..=count].windows(2) {
        let (mut near, mut far) = (pair[0], pair[1]);
        if wald_at_q(near.1).val() < wald_at_q(far.1).val() {
            std::mem::swap(&mut near, &mut far);
        }
        let (origin, q) = near;
        let width = far.0 - origin;
        let mass = width.abs() / half_span;
        let shift = (wald_at_q(q) - sup_w) * 0.5;
        let d = delta.mul_add(q, diff_base);
        let slope = if q.val() == q_mid.val() || q.val() == q0.val() {
            d * (delta * 3.).mul_add(q, diff_base)
        } else {
            T::zero()
        };
        let linear = delta.mul_add(q, d * 2.);
        let drop_at = |s: f64| {
            log_drop(
                width.val() * s,
                origin.val(),
                scale.val(),
                delta.val(),
                slope.val(),
                linear.val(),
            )
        };
        // Locate the mass of exp(W/2) before recording the accepted quadrature.
        let mut a = 0.;
        for cutoff in [4., 20., 64., f64::INFINITY] {
            let mut b = 1.;
            if drop_at(1.) > cutoff {
                let mut left = a;
                loop {
                    let mid = f64::midpoint(left, b);
                    if mid == left || mid == b {
                        break;
                    }
                    if drop_at(mid) < cutoff {
                        left = mid;
                    } else {
                        b = mid;
                    }
                }
            }
            for (u, w) in rule.unit_interval() {
                let x = width * (b - a).mul_add(u, a);
                let term = if small {
                    let t = origin + x;
                    (wald_at_q((-t).mul_add(t, q_mid)) * 0.5).exp_m1()
                } else {
                    (shift - log_drop(x, origin, scale, delta, slope, linear)).exp()
                };
                exp_acc += mass * term * ((b - a) * w);
            }
            a = b;
            if a == 1. {
                break;
            }
        }
    }
    let exp_w = if small {
        exp_acc.ln_1p()
    } else {
        sup_w * 0.5 + exp_acc.ln()
    };
    let excess_5pct = if pi0.val() == 0.15 {
        exp_w - T::from_f64(HANSEN_1997_EXP_W_5PCT_CRIT_PI15)
    } else {
        nan
    };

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
    /// Long-run correlation of the two loss differentials, consistent with the HAC variances.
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
    /// Exact Hansen $\text{SPA}$ studentized max statistic $T_n^{\text{SPA}} = \max(t_1, t_2, 0)$.
    pub hansen_spa_test_statistic: T,
    /// Multiplicity-adjusted Hansen $\text{SPA}$ asymptotic $p$-value under the recentered bivariate Gaussian null.
    pub hansen_spa_adjusted_p_value: T,
}

/// Hansen (2005) studentized maximum under the recentered bivariate Gaussian
/// approximation. At or below the threshold $-\sqrt{2 \ln \ln n}$ the null
/// mean retains the observed loss differential. The report uses a strict
/// upper tail for positive maxima and sets p to one when neither model improves.
pub fn evaluate_hansen_white_superior_predictive_ability_test<T: Real>(
    spec: &HansenWhiteSuperiorPredictiveAbilitySpec<T>,
) -> HansenWhiteSuperiorPredictiveAbilityAnalytics<T> {
    let n = spec.out_of_sample_observations_n;
    let d1 = spec.model_1_mean_loss_reduction_d1;
    let d2 = spec.model_2_mean_loss_reduction_d2;
    let w1_sq = spec.model_1_hac_variance_w1;
    let w2_sq = spec.model_2_hac_variance_w2;
    let rho = spec.cross_model_correlation_rho12;
    let nan = T::from_f64(f64::NAN);
    if !(n.val() > std::f64::consts::E
        && n.val().is_finite()
        && d1.val().is_finite()
        && d2.val().is_finite()
        && w1_sq.val() > 0.
        && w1_sq.val().is_finite()
        && w2_sq.val() > 0.
        && w2_sq.val().is_finite()
        && rho.val().abs() <= 1.)
    {
        return HansenWhiteSuperiorPredictiveAbilityAnalytics {
            model_1_studentized_t_statistic: nan,
            model_2_recentered_null_mean: nan,
            hansen_spa_test_statistic: nan,
            hansen_spa_adjusted_p_value: nan,
        };
    }

    let sqrt_n = n.sqrt();
    let t1 = mul_ratio(sqrt_n, d1, w1_sq.sqrt());
    let t2 = mul_ratio(sqrt_n, d2, w2_sq.sqrt());

    // Hansen (2005, p. 368), Gaussian null mean estimator.
    let thresh = -(n.ln().ln() * 2.).sqrt();
    let c1 = if t1.val() <= thresh.val() {
        t1
    } else {
        T::zero()
    };
    let (mu2_c, c2) = if t2.val() <= thresh.val() {
        (d2, t2)
    } else {
        (T::zero(), T::zero())
    };

    let t_spa = t1.max_val(t2).max_val(T::zero());
    // Check improvement before studentization can round a positive t to zero.
    let p_spa = if d1.val() <= 0. && d2.val() <= 0. {
        T::one()
    } else {
        let (a, b) = (t_spa - c1, t_spa - c2);
        // P(max(Z1*, Z2*) > t_spa) = Phi(-a) + Phi_2(a, -b; -rho), both terms >= 0.
        let (lo, hi) = if a.val() <= b.val() { (a, b) } else { (b, a) };
        let tail = norm_cdf(-lo) + bivariate_normal_cdf(lo, -hi, -rho);
        if tail.val() < f64::MIN_POSITIVE && hi.val() < 40. {
            // Sum both probabilities before subnormal rounding. The CDF
            // jets above already evaluate the derivatives analytically.
            let marginal = |x: T| scaled_normal_tail(Wide::from_f64(x.val())).0;
            let r = rho.val();
            let joint = if r == -1. {
                marginal(hi)
            } else if r == 1. {
                Wide::ZERO
            } else {
                let shift = -f64::MIN_POSITIVE.ln();
                let complement = ((1. - r) * (1. + r)).sqrt();
                Wide::from_f64(scaled_bivariate_normal_cdf(
                    shift,
                    lo.val(),
                    -hi.val(),
                    -r,
                    complement,
                )) * f64::MIN_POSITIVE
            };
            (tail - tail.val()) + (marginal(lo) + joint).to_f64()
        } else {
            tail
        }
    };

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
fn patton_sjc_logistic<T: Real>(x: T) -> T {
    if x.val() >= 0. {
        T::one() / (T::one() + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (T::one() + ex)
    }
}

/// Evaluates the Patton (2006, Eqs. 15–17) Symmetrized Joe–Clayton dynamic copula tail
/// dependence evolution under common forcing sensitivity $\alpha_{\text{SJC}}$:
/// $$\tau_t^L = \Lambda\big(\omega_L + \beta_L \tau_{t-1}^L + \alpha_{\text{SJC}}\bar{\Delta}_{t-1}\big), \qquad \tau_t^U = \Lambda\big(\omega_U + \beta_U \tau_{t-1}^U + \alpha_{\text{SJC}}\bar{\Delta}_{t-1}\big),$$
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
        + forcing;

    let tau_l = patton_sjc_logistic(idx_l);
    let tau_u = patton_sjc_logistic(idx_u);

    // -ln(tau_l) = ln(1 + exp(-idx_l)) = softplus(-idx_l), avoiding ln(1) = 0
    // for large positive idx_l and exp(-idx_l) = +inf for large negative idx_l.
    let neg_ln_tau_l = if idx_l.val() >= 0. {
        (-idx_l).exp().ln_1p()
    } else {
        -idx_l + idx_l.exp().ln_1p()
    };
    let gamma_t = T::from_f64(std::f64::consts::LN_2) / neg_ln_tau_l;

    // Lambda(idx_l) - Lambda(idx_u) via an exponential difference so large
    // finite indices do not cancel to zero when both tails saturate.
    let asym_wedge = if idx_u.val() <= idx_l.val() {
        -tau_l * patton_sjc_logistic(-idx_u) * (idx_u - idx_l).exp_m1()
    } else {
        patton_sjc_logistic(-idx_l) * tau_u * (idx_l - idx_u).exp_m1()
    };

    PattonSymmetrizedJoeClaytonCopulaAnalytics {
        dynamic_lower_tail_dependence_tau_l: tau_l,
        dynamic_upper_tail_dependence_tau_u: tau_u,
        joe_clayton_lower_exponent_gamma: gamma_t,
        symmetrized_tail_asymmetry_wedge: asym_wedge,
    }
}

/// Input specification for the Bollerslev, Tauchen & Zhou (2009, *Review of
/// Financial Studies* 22(11)) Model-Free Implied-minus-Realized Variance Risk
/// Premium ($VRP_t$). The legacy calibration fields cannot identify a
/// structural state or a predictive regression from this one observation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevTauchenZhouVarianceRiskPremiumSpec<T: Real> {
    /// Nonnegative model-free option-implied variance in annualized variance units.
    pub model_free_implied_variance_iv: T,
    /// Nonnegative high-frequency realized variance in annualized variance units.
    pub high_frequency_realized_variance_rv: T,
    /// Realized variance AR(1) persistence parameter $\rho_v \in (0,1)$.
    pub variance_persistence_rho_v: T,
    /// Volatility-of-volatility AR(1) persistence parameter $\rho_q \in (0,1)$.
    pub vol_of_vol_persistence_rho_q: T,
    /// Innovation variance of volatility-of-volatility $\varphi_q^2 > 0$.
    pub vol_of_vol_shock_variance_varphi: T,
    /// Legacy wealth-consumption loading. The empirical premium does not use this parameter.
    pub consumption_volatility_sensitivity_a_q: T,
    /// Epstein-Zin relative risk aversion $\gamma > 1$.
    pub recursive_risk_aversion_gamma: T,
    /// Return predictability horizon in quarters $h \ge 1$.
    pub forecast_horizon_quarters_h: T,
}

/// Analytics returned by [`evaluate_bollerslev_tauchen_zhou_variance_risk_premium_predictability`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevTauchenZhouVarianceRiskPremiumAnalytics<T: Real> {
    /// Model-free Variance Risk Premium $VRP_t = IV_t - RV_t$.
    pub variance_risk_premium_vrp: T,
    /// Unidentified latent volatility-of-volatility state (`NaN`).
    pub implied_vol_of_vol_state_q: T,
    /// Unidentified multi-horizon slope (`NaN`).
    pub multi_horizon_predictability_beta_h: T,
    /// Unidentified without a fitted horizon-specific intercept and empirical slope (`NaN`).
    pub predicted_annualized_excess_return: T,
}

/// Observed variance premium $IV_t - RV_t$ in matching annualized units
/// (Bollerslev, Tauchen & Zhou, Eq. 22). The structural premium in Eq. 16
/// uses physical expected future variance, which the realized observation
/// does not supply. Eq. 18 additionally needs return and premium moments.
pub fn evaluate_bollerslev_tauchen_zhou_variance_risk_premium_predictability<T: Real>(
    spec: &BollerslevTauchenZhouVarianceRiskPremiumSpec<T>,
) -> BollerslevTauchenZhouVarianceRiskPremiumAnalytics<T> {
    let iv = spec.model_free_implied_variance_iv;
    let rv = spec.high_frequency_realized_variance_rv;
    let nan = T::from_f64(f64::NAN);
    let vrp = if iv.val() >= 0. && rv.val() >= 0. && iv.val().is_finite() && rv.val().is_finite() {
        iv - rv
    } else {
        nan
    };
    BollerslevTauchenZhouVarianceRiskPremiumAnalytics {
        variance_risk_premium_vrp: vrp,
        implied_vol_of_vol_state_q: nan,
        multi_horizon_predictability_beta_h: nan,
        predicted_annualized_excess_return: nan,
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

/// Evaluates an illustrative Gu, Kelly & Xiu (2020, *RFS* 33(5), Eq. 19) regularized
/// nonlinear characteristic-macro interaction forecast and its single-observation
/// contribution $(r_{i,t+1}^2 - (r_{i,t+1} - \hat{r}_{i,t+1})^2) / S_{\text{tot}}^2$
/// to pooled uncentered out-of-sample predictive $R^2_{\text{OOS}}$ against a zero forecast.
pub fn evaluate_gu_kelly_xiu_nonlinear_characteristic_oos_r2<T: Real>(
    spec: &GuKellyXiuPredictiveOosR2InteractionSpec<T>,
) -> GuKellyXiuPredictiveOosR2InteractionAnalytics<T> {
    let one = T::one();
    let zm = spec.momentum_signal_z_mom;
    let zv = spec.value_signal_z_val;
    let xm = spec.macro_equity_premium_spread_x_m;
    let w1 = spec.linear_feature_weight_w1;
    let w12 = spec.nonlinear_interaction_weight_w12;
    let lam = spec.l2_ridge_penalization_lambda;
    let r_next = spec.realized_excess_return_r_next;
    let s2 = spec.cross_sectional_return_dispersion_s2;
    let nan = T::from_f64(f64::NAN);
    if !(lam.val() >= 0. && s2.val() > 0. && s2.val().is_finite()) {
        return GuKellyXiuPredictiveOosR2InteractionAnalytics {
            linear_benchmark_return_forecast: nan,
            nonlinear_interaction_return_forecast: nan,
            out_of_sample_predictive_r2: nan,
            marginal_interaction_r2_gain: nan,
        };
    }

    let shrink = one / (one + lam);
    let g_lin = shrink * w1 * (zm + zv * 0.8) * xm;
    let inter_gain = shrink * w12 * (zm * zv * xm) / (one + zm * zm + zv * zv).sqrt();
    let g_nonlin = g_lin + inter_gain;

    // Gu, Kelly & Xiu (2020, Eq. 19) single-observation contribution against the
    // zero-forecast baseline using the supplied panel total S_tot^2 = sum r^2 once:
    // (r^2 - (r - g)^2) / S_tot^2 = g * (2r - g) / S_tot^2.
    let r2_oos = mul_ratio(g_nonlin, r_next * 2. - g_nonlin, s2);
    let delta_r2 = mul_ratio(inter_gain, r_next * 2. - (g_lin + g_nonlin), s2);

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
    /// Patton `b`-family loss for forecast `h_1`, normalized by `h_1^(b+2)`.
    pub patton_b_family_loss_h1: S,
    /// QLIKE Diebold-Mariano loss differential `L_QLIKE(h_2) - L_QLIKE(h_1)`.
    pub qlike_loss_differential_advantage: S,
    /// Test power depends on the joint time-series law and sample size (`NaN` here).
    pub qlike_over_mse_power_efficiency_ratio: S,
}

fn valid_patton_variances<T: Real>(y: T, h: T) -> bool {
    y.val() >= 0. && y.val().is_finite() && h.val() > 0. && h.val().is_finite()
}

// Patton (2011), Proposition 4, normalized by h^(b+2). The limits
// at b = -1 and -2 are smooth in the shape parameter as well as y and h.
fn patton_normalized_loss<T: Real>(y: T, h: T, b: T) -> T {
    if !valid_patton_variances(y, h) || !b.val().is_finite() {
        return T::from_f64(f64::NAN);
    }
    if b.val() == 0. && !b.has_nonzero_derivative_lanes() {
        let d = (y - h) / h;
        return d * 0.5 * d;
    }
    if y.val() == 0. {
        return if b.val() > -2. {
            T::one() / (b + 2.)
        } else {
            T::from_f64(f64::INFINITY)
        };
    }
    let d = (y - h) / h;
    if d.val().abs() < 0.01 && (b.val() * d.val()).abs() < 0.01 {
        let mut term = d * d * 0.5;
        let mut loss = term;
        for k in 3..=10 {
            term *= d * (b - (k - 3) as f64) / (k as f64);
            loss += term;
        }
        return loss;
    }
    let u = log_ratio(y, h);
    if b.val() == -2. && !b.has_nonzero_derivative_lanes() {
        return d - u;
    }
    let ratio = y / h;
    let exprel = |x: T| {
        if x.val().abs() < 0.01 {
            (2..=9)
                .rev()
                .fold(T::one(), |acc, k| T::one() + x * acc / (k as f64))
        } else {
            x.exp_m1() / x
        }
    };
    let p = b + 1.;
    if p.val().abs() < 0.5 {
        (ratio * u * exprel(p * u) - d) / (p + 1.)
    } else {
        (u * exprel((p + 1.) * u) - d) / p
    }
}

/// Evaluates the Patton (2011) imperfect-proxy-robust volatility forecast loss family.
/// At zero proxy, individual QLIKE losses diverge but their difference has
/// the finite limit $\ln(h_2/h_1)$. A noise variance alone cannot determine test power.
#[inline(always)]
pub fn evaluate_patton_imperfect_proxy_robust_volatility_loss<S: Real>(
    spec: &PattonRobustVolatilityLossSpec<S>,
) -> PattonRobustVolatilityLossMetrics<S> {
    let y = spec.realized_variance_proxy;
    let h1 = spec.candidate_forecast_h1;
    let h2 = spec.benchmark_forecast_h2;
    let qlike = S::from_f64(-2.);
    let qlike_robust_loss_h1 = patton_normalized_loss(y, h1, qlike);
    let patton_b_family_loss_h1 = patton_normalized_loss(y, h1, spec.patton_b_shape_parameter);

    // L(y,b) − L(y,a) = L(a,b) − (y−a)(b−a)/(ab). Use a ≤ b so the
    // relative forecast gap stays bounded even for very different scales.
    let (a, b, sign) = if h1.val() <= h2.val() {
        (h1, h2, 1.)
    } else {
        (h2, h1, -1.)
    };
    let qlike_loss_differential_advantage = if valid_patton_variances(y, a) && b.val().is_finite() {
        (patton_normalized_loss(a, b, qlike) - mul_ratio(y - a, (b - a) / b, a)) * sign
    } else {
        S::from_f64(f64::NAN)
    };

    PattonRobustVolatilityLossMetrics {
        qlike_robust_loss_h1,
        patton_b_family_loss_h1,
        qlike_loss_differential_advantage,
        qlike_over_mse_power_efficiency_ratio: S::from_f64(f64::NAN),
    }
}

/// Input specification for the Linton & Whang (2007) quantilogram directional
/// predictability and Box–Pierce portmanteau statistic (`evaluate_linton_whang_quantilogram_directional_predictability`).
///
/// Reference: Linton, O., & Whang, Y.-J. (2007), "The quantilogram: With an application to
/// evaluating directional predictability," *Journal of Econometrics* 141(1), 250–282.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LintonWhangQuantilogramSpec<S: Real> {
    /// Quantile level $\alpha \in (0, 1)$ defining the indicator hit $\psi_\alpha(y_t - \hat{\mu}_\alpha)$ (e.g., `0.10`).
    pub quantile_alpha: S,
    /// Empirical joint hit rate $\hat{p}_{11}(k) = \frac{1}{T}\sum \mathbf{1}(y_t < q_\alpha, y_{t-k} < q_\alpha)$ (e.g., `0.0185`).
    pub joint_tail_hit_rate: S,
    /// Autoregressive decay rate $\gamma_{\text{lag}}$ across $K$ lags in the portmanteau sum (e.g., `0.78`).
    pub lag_decay_rate: S,
    /// Effective sample size $T_{\text{obs}} > 0$ (e.g., `2500.0`).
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
    let alpha = spec.quantile_alpha;
    let p11 = spec.joint_tail_hit_rate;
    let gam = spec.lag_decay_rate;
    let t_obs = spec.sample_size_t;
    let k_lags = spec.portmanteau_lag_count;
    let nan = S::from_f64(f64::NAN);
    if !(alpha.val() > 0.
        && alpha.val() < 1.
        && (0.0..=1.0).contains(&p11.val())
        && gam.val().is_finite()
        && t_obs.val() > 0.
        && t_obs.val().is_finite()
        && k_lags.val() >= 1.
        && k_lags.val().is_finite())
    {
        return LintonWhangQuantilogramMetrics {
            first_lag_quantilogram: nan,
            null_asymptotic_se: nan,
            box_pierce_quantilogram_q_stat: nan,
            directional_predictability_z_score: nan,
        };
    }

    let denom = alpha * (S::one() - alpha);
    let rho1 = mul_ratio(S::one(), p11 - alpha * alpha, denom);
    let gam_sq = gam * gam;
    let delta = (gam - S::one()) * (gam + S::one());
    let geom_sum = if k_lags.val() == 1. {
        S::one()
    } else if delta.val().abs() * k_lags.val().max(4.) < 0.25 {
        let mut term = k_lags;
        let mut sum = term;
        for j in 2..=18 {
            term *= delta * (k_lags - f64::from(j - 1)) / f64::from(j);
            sum += term;
        }
        sum
    } else if gam_sq.val() == 0. {
        S::one() + gam_sq
    } else {
        -(k_lags * gam_sq.ln()).exp_m1() / (-delta)
    };
    let q_stat = t_obs * rho1 * rho1 * geom_sum;
    let sqrt_t = t_obs.sqrt();
    let null_se = S::one() / sqrt_t;
    let z_score = rho1 * sqrt_t;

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
    /// Log-loss ranking distortion requires a log moment of the proxy noise (`NaN` here).
    pub non_robust_proxy_ranking_bias: S,
    /// Illustrative sum of QLIKE and the scaled MSE, with unit weights.
    pub patton_bregman_composite_loss: S,
}

/// Evaluates the Patton (2011) proxy-noise-robust volatility forecast evaluation loss functions
/// (*Journal of Econometrics* 160(1), 246-256). The fixed QLIKE and MSE losses
/// are independent of proxy noise, shape and tail parameters. The noise variance
/// does not identify the expected log noise in a log-squared loss differential.
#[inline]
pub fn evaluate_patton_volatility_forecast_robust_qlike_mse_loss<S: Real>(
    spec: &PattonVolatilityForecastRobustLossSpec<S>,
) -> PattonVolatilityForecastRobustLossMetrics<S> {
    let h = spec.true_conditional_variance;
    let f = spec.candidate_variance_forecast;
    let qlike_robust_loss = patton_normalized_loss(h, f, S::from_f64(-2.));
    let mse_robust_loss_scaled = if valid_patton_variances(h, f) {
        let diff = h - f;
        diff * 10_000. * diff
    } else {
        S::from_f64(f64::NAN)
    };
    let patton_bregman_composite_loss = qlike_robust_loss + mse_robust_loss_scaled;

    PattonVolatilityForecastRobustLossMetrics {
        qlike_robust_loss,
        mse_robust_loss_scaled,
        non_robust_proxy_ranking_bias: S::from_f64(f64::NAN),
        patton_bregman_composite_loss,
    }
}
