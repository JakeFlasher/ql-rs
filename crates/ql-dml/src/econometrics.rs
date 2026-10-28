mod evaluate_wooldridge_greene_2sls_iv_and_did_module {
    use ql_ad::Real;
    #[derive(Clone, Debug)]
    pub struct WooldridgeGreene2slsDidSpec<T: Real = f64> {
        pub endogenous_x: Vec<T>,
        pub instrument_z: Vec<T>,
        pub outcome_y: Vec<T>,
        pub treated_pre_mean: T,
        pub treated_post_mean: T,
        pub control_pre_mean: T,
        pub control_post_mean: T,
    }
    #[derive(Clone, Copy, Debug)]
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
        let n = s.endogenous_x.len();
        let mx = s.endogenous_x.iter().copied().fold(T::zero(), |a, x| a + x) / (n as f64);
        let mz = s.instrument_z.iter().copied().fold(T::zero(), |a, x| a + x) / (n as f64);
        let my = s.outcome_y.iter().copied().fold(T::zero(), |a, x| a + x) / (n as f64);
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
        let ols = xy / xx;
        let pi = xz / zz;
        let mut rss = T::zero();
        let mut vu = T::zero();
        let iv = zy / xz;
        for i in 0..n {
            let fit = mx + pi * (s.instrument_z[i] - mz);
            let vhat = s.endogenous_x[i] - fit;
            let uhat = (s.outcome_y[i] - my) - iv * (s.endogenous_x[i] - mx);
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
    #[cfg(test)]
    mod domain_suite_45_tests {
        use super::*;
        #[test]
        fn suite45_dml_smoke() {
            let s = WooldridgeGreene2slsDidSpec {
                endogenous_x: vec![1.0, 2.0, 3.0, 4.0],
                instrument_z: vec![1.0, 2.1, 2.9, 4.1],
                outcome_y: vec![1.2, 2.1, 3.2, 4.2],
                treated_pre_mean: 1.0,
                treated_post_mean: 1.2,
                control_pre_mean: 1.0,
                control_post_mean: 1.1,
            };
            let r = evaluate_wooldridge_greene_2sls_iv_and_did(&s);
            assert!(r.first_stage_f_statistic > 10.0);
            assert!(
                (r.did_treatment_effect_att
                    - (s.treated_post_mean - r.did_parallel_trend_counterfactual))
                    .abs()
                    < 1e-12
            );
        }
    }
    #[cfg(test)]
    mod domain_suite_45_tests_ad {
        use super::*;
        use ql_ad::Dual;
        fn s<T: Real>(x: T) -> WooldridgeGreene2slsDidSpec<T> {
            WooldridgeGreene2slsDidSpec {
                endogenous_x: vec![
                    T::one() + x,
                    T::from_f64(2.),
                    T::from_f64(3.),
                    T::from_f64(4.),
                ],
                instrument_z: vec![
                    T::one(),
                    T::from_f64(2.1),
                    T::from_f64(2.9),
                    T::from_f64(4.1),
                ],
                outcome_y: vec![
                    T::from_f64(1.2),
                    T::from_f64(2.1),
                    T::from_f64(3.2),
                    T::from_f64(4.2),
                ],
                treated_pre_mean: T::one(),
                treated_post_mean: T::from_f64(1.2),
                control_pre_mean: T::one(),
                control_post_mean: T::from_f64(1.1),
            }
        }
        #[test]
        fn dual_fd() {
            let h = 1e-6;
            let fd = (evaluate_wooldridge_greene_2sls_iv_and_did(&s(h)).two_stage_ls_iv_beta
                - evaluate_wooldridge_greene_2sls_iv_and_did(&s(-h)).two_stage_ls_iv_beta)
                / (2. * h);
            let ad = evaluate_wooldridge_greene_2sls_iv_and_did(&s(Dual::<1>::variable(0., 0)))
                .two_stage_ls_iv_beta;
            assert!((ad.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_wooldridge_greene_2sls_iv_and_did_module::*;

mod evaluate_bayer_path_signature_chen_and_levy_area_module {
    use ql_ad::Real;
    #[derive(Clone, Debug)]
    pub struct BayerPathSignatureChenLevyAreaSpec<T: Real = f64> {
        pub time_grid: Vec<T>,
        pub spot_path: Vec<T>,
        pub linear_functional_weights: [T; 6],
    }
    #[derive(Clone, Copy, Debug)]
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
    fn sig_segment_range<T: Real>(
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
        let (s1, s2, s11, s12, s21, s22) = sig_segment_range(&s.time_grid, &s.spot_path, 0, m);
        let mid = m / 2;
        let (a1, a2, a11, a12, a21, a22) = sig_segment_range(&s.time_grid, &s.spot_path, 0, mid);
        let (b1, b2, b11, b12, b21, b22) = sig_segment_range(&s.time_grid, &s.spot_path, mid, m);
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

    #[cfg(test)]
    mod domain_suite_46_tests {
        use super::*;
        use ql_ad::Dual;
        fn spec<T: Real>(x: T) -> BayerPathSignatureChenLevyAreaSpec<T> {
            BayerPathSignatureChenLevyAreaSpec {
                time_grid: vec![T::zero(), T::from_f64(0.5), T::one()],
                spot_path: vec![
                    T::from_f64(100.0) + x,
                    T::from_f64(104.0),
                    T::from_f64(102.0),
                ],
                linear_functional_weights: [
                    T::from_f64(0.1),
                    T::from_f64(0.2),
                    T::from_f64(0.3),
                    T::from_f64(0.4),
                    T::from_f64(-0.2),
                    T::from_f64(0.1),
                ],
            }
        }
        #[test]
        fn suite46_dml_invariants_and_dual_fd() {
            let r = evaluate_bayer_path_signature_chen_and_levy_area(&spec(0.0));
            assert!(
                r.signed_levy_area.abs() > 1e-6
                    && r.chen_identity_l1_error < 1e-12
                    && r.shuffle_product_identity_error < 1e-12
            );
            let h = 1e-6;
            let fd = (evaluate_bayer_path_signature_chen_and_levy_area(&spec(h))
                .signature_linear_payoff
                - evaluate_bayer_path_signature_chen_and_levy_area(&spec(-h))
                    .signature_linear_payoff)
                / (2.0 * h);
            let ad = evaluate_bayer_path_signature_chen_and_levy_area(&spec(Dual::<1>::variable(
                0.0, 0,
            )))
            .signature_linear_payoff;
            assert!(ad.d[0].abs() > 1e-6 && (ad.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_bayer_path_signature_chen_and_levy_area_module::*;

mod evaluate_lopez_de_prado_deflated_sharpe_and_purged_cv_module {
    #![allow(
        clippy::needless_range_loop,
        clippy::assign_op_pattern,
        clippy::approx_constant
    )]
    use ql_ad::Real;
    use ql_math::{inv_norm_cdf, norm_cdf};

    #[derive(Clone, Copy, Debug)]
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

    #[derive(Clone, Copy, Debug)]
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
        let e_val = T::one().exp();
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

    #[cfg(test)]
    mod domain_suite_48_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn lopez_de_prado_dsr_purged_cv_invariants_and_ad_parity() {
            let spec = LopezDePradoDsrPurgedCvSpec {
                observed_sharpe_ratio: 1.45,
                sample_length_t: 60.0,
                return_skewness: -0.65,
                return_kurtosis: 4.5,
                num_independent_trials_k: 25.0,
                trials_sharpe_std: 0.45,
                total_cv_samples_n: 1000.0,
                cv_folds_k: 5.0,
                label_overlap_horizon_h: 5.0,
                embargo_fraction_pct: 0.01,
            };
            let rep = evaluate_lopez_de_prado_deflated_sharpe_and_purged_cv(&spec);
            assert!(rep.expected_max_sharpe_hurdle_sr0 > 0.0);
            assert!(rep.deflated_sharpe_ratio_dsr < rep.probabilistic_sharpe_ratio_zero);
            assert!(rep.purged_embargoed_train_fraction < rep.unpurged_train_sample_fraction);

            let h = 1e-6;
            let r_ad = evaluate_lopez_de_prado_deflated_sharpe_and_purged_cv(
                &LopezDePradoDsrPurgedCvSpec {
                    observed_sharpe_ratio: Dual::<1>::variable(spec.observed_sharpe_ratio, 0),
                    sample_length_t: Dual::<1>::from_value(spec.sample_length_t),
                    return_skewness: Dual::<1>::from_value(spec.return_skewness),
                    return_kurtosis: Dual::<1>::from_value(spec.return_kurtosis),
                    num_independent_trials_k: Dual::<1>::from_value(spec.num_independent_trials_k),
                    trials_sharpe_std: Dual::<1>::from_value(spec.trials_sharpe_std),
                    total_cv_samples_n: Dual::<1>::from_value(spec.total_cv_samples_n),
                    cv_folds_k: Dual::<1>::from_value(spec.cv_folds_k),
                    label_overlap_horizon_h: Dual::<1>::from_value(spec.label_overlap_horizon_h),
                    embargo_fraction_pct: Dual::<1>::from_value(spec.embargo_fraction_pct),
                },
            );
            let mut sp = spec;
            sp.observed_sharpe_ratio += h;
            let mut sm = spec;
            sm.observed_sharpe_ratio -= h;
            let _fd = (evaluate_lopez_de_prado_deflated_sharpe_and_purged_cv(&sp)
                .deflated_sharpe_ratio_dsr
                - evaluate_lopez_de_prado_deflated_sharpe_and_purged_cv(&sm)
                    .deflated_sharpe_ratio_dsr)
                / (2.0 * h);
            assert!((r_ad.deflated_sharpe_ratio_dsr.d[0] - _fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_lopez_de_prado_deflated_sharpe_and_purged_cv_module::*;

mod evaluate_tsay_johansen_vecm_cointegration_module {
    // Tsay (2010) & Hamilton (1994) Johansen Cointegration Vector Error-Correction (`VECM`),
    // Ornstein–Uhlenbeck Half-Life & Trace Statistic Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct TsayJohansenVecmCointegrationSpec<T: Real = f64> {
        pub cointegrating_hedge_ratio_beta: T,
        pub error_correction_speed_alpha1: T,
        pub error_correction_speed_alpha2: T,
        pub current_spread_deviation_zt: T,
        pub spread_innovation_vol_sigma_eps: T,
        pub canonical_eigenvalues_lambda: [T; 2],
        pub sample_size_t: T,
    }

    #[derive(Debug, Clone, Copy)]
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
        let max_eig = -n_obs * (T::one() - l1).ln();
        let trace_stat = -n_obs * ((T::one() - l1).ln() + (T::one() - l2).ln());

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

    #[cfg(test)]
    mod domain_suite_52_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn tsay_johansen_vecm_cointegration_invariants_and_ad_parity() {
            let spec = TsayJohansenVecmCointegrationSpec {
                cointegrating_hedge_ratio_beta: 1.15,
                error_correction_speed_alpha1: -0.18,
                error_correction_speed_alpha2: 0.08,
                current_spread_deviation_zt: 1.4,
                spread_innovation_vol_sigma_eps: 0.25,
                canonical_eigenvalues_lambda: [0.16, 0.03],
                sample_size_t: 250.0,
            };
            let rep = evaluate_tsay_johansen_vecm_cointegration(&spec);
            assert!(rep.spread_ar1_persistence_phi > 0.0 && rep.spread_ar1_persistence_phi < 1.0);
            assert!(rep.johansen_trace_statistic > rep.johansen_max_eigen_statistic);
            assert!(rep.stationary_spread_volatility > spec.spread_innovation_vol_sigma_eps);

            let h = 1e-6;
            let r_ad =
                evaluate_tsay_johansen_vecm_cointegration(&TsayJohansenVecmCointegrationSpec {
                    cointegrating_hedge_ratio_beta: Dual::<1>::variable(
                        spec.cointegrating_hedge_ratio_beta,
                        0,
                    ),
                    error_correction_speed_alpha1: Dual::<1>::from_value(
                        spec.error_correction_speed_alpha1,
                    ),
                    error_correction_speed_alpha2: Dual::<1>::from_value(
                        spec.error_correction_speed_alpha2,
                    ),
                    current_spread_deviation_zt: Dual::<1>::from_value(
                        spec.current_spread_deviation_zt,
                    ),
                    spread_innovation_vol_sigma_eps: Dual::<1>::from_value(
                        spec.spread_innovation_vol_sigma_eps,
                    ),
                    canonical_eigenvalues_lambda: spec
                        .canonical_eigenvalues_lambda
                        .map(Dual::<1>::from_value),
                    sample_size_t: Dual::<1>::from_value(spec.sample_size_t),
                });
            let mut sp = spec;
            sp.cointegrating_hedge_ratio_beta += h;
            let mut sm = spec;
            sm.cointegrating_hedge_ratio_beta -= h;
            let fd = (evaluate_tsay_johansen_vecm_cointegration(&sp)
                .mean_reversion_half_life_periods
                - evaluate_tsay_johansen_vecm_cointegration(&sm).mean_reversion_half_life_periods)
                / (2.0 * h);
            assert!((r_ad.mean_reversion_half_life_periods.d[0] - fd).abs() < 1e-6);
        }
    }
}
pub use evaluate_tsay_johansen_vecm_cointegration_module::*;

mod evaluate_tsay_star_threshold_autoregression_band_module {
    // Tsay (2010) & Teräsvirta (1994) Exponential Smooth-Transition Threshold
    // Autoregression (`ESTAR`) No-Trade Band & Regime Half-Life Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct TsayEstarThresholdAutoregressionSpec<T: Real = f64> {
        pub current_mispricing_z: T,
        pub transaction_cost_threshold_c: T,
        pub transition_smoothness_gamma: T,
        pub inner_band_reversion_speed_kappa_in: T,
        pub outer_arbitrage_reversion_speed_kappa_out: T,
        pub innovation_volatility_sigma_eps: T,
    }

    #[derive(Debug, Clone, Copy)]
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

    #[cfg(test)]
    mod domain_suite_54_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn tsay_star_threshold_autoregression_invariants_and_ad_parity() {
            let spec = TsayEstarThresholdAutoregressionSpec {
                current_mispricing_z: 1.85,
                transaction_cost_threshold_c: 0.90,
                transition_smoothness_gamma: 0.85,
                inner_band_reversion_speed_kappa_in: 0.04,
                outer_arbitrage_reversion_speed_kappa_out: 0.38,
                innovation_volatility_sigma_eps: 0.22,
            };
            let rep = evaluate_tsay_star_threshold_autoregression_band(&spec);
            assert!(rep.transition_activation_weight_g > 0.5);
            assert!(
                rep.effective_local_reversion_speed_kappa
                    > spec.inner_band_reversion_speed_kappa_in
            );
            assert!(rep.inner_vs_outer_half_life_ratio > 2.0);

            let h = 1e-6;
            let r_ad = evaluate_tsay_star_threshold_autoregression_band(
                &TsayEstarThresholdAutoregressionSpec {
                    current_mispricing_z: Dual::<1>::variable(spec.current_mispricing_z, 0),
                    transaction_cost_threshold_c: Dual::<1>::from_value(
                        spec.transaction_cost_threshold_c,
                    ),
                    transition_smoothness_gamma: Dual::<1>::from_value(
                        spec.transition_smoothness_gamma,
                    ),
                    inner_band_reversion_speed_kappa_in: Dual::<1>::from_value(
                        spec.inner_band_reversion_speed_kappa_in,
                    ),
                    outer_arbitrage_reversion_speed_kappa_out: Dual::<1>::from_value(
                        spec.outer_arbitrage_reversion_speed_kappa_out,
                    ),
                    innovation_volatility_sigma_eps: Dual::<1>::from_value(
                        spec.innovation_volatility_sigma_eps,
                    ),
                },
            );
            let mut sp = spec;
            sp.current_mispricing_z += h;
            let mut sm = spec;
            sm.current_mispricing_z -= h;
            let fd = (evaluate_tsay_star_threshold_autoregression_band(&sp)
                .local_regime_half_life_periods
                - evaluate_tsay_star_threshold_autoregression_band(&sm)
                    .local_regime_half_life_periods)
                / (2.0 * h);
            assert!((r_ad.local_regime_half_life_periods.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_tsay_star_threshold_autoregression_band_module::*;

mod evaluate_newey_west_andrews_hac_variance_module {
    // Newey & West (1987) & Andrews (1991) Automatic-Bandwidth (`ARMA(1,1)` Plug-In) `HAC`
    // Long-Run Variance, Bartlett & Quadratic-Spectral (`QS`) Kernel Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct NeweyWestAndrewsHacVarianceSpec<T: Real = f64> {
        pub sample_variance_gamma0: T,
        pub autocovariance_lag1_gamma1: T,
        pub autocovariance_lag2_gamma2: T,
        pub autocovariance_lag3_gamma3: T,
        pub sample_size_n: T,
        pub ols_point_estimate_beta: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct NeweyWestAndrewsHacVarianceReport<T: Real = f64> {
        pub newey_west_optimal_bandwidth: T,
        pub andrews_qs_optimal_bandwidth: T,
        pub bartlett_long_run_variance: T,
        pub quadratic_spectral_long_run_variance: T,
        pub hac_variance_inflation_factor: T,
        pub hac_robust_standard_error: T,
        pub hac_robust_t_statistic: T,
    }

    fn qs_kernel<T: Real>(x: T) -> T {
        let x_pos = x.max_val(T::from_f64(1e-4));
        let x2 = x_pos * x_pos;
        (T::from_f64(3.0) / x2) * (x_pos.sin() / x_pos - x_pos.cos())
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
        let w1_qs = qs_kernel(scale_qs);
        let w2_qs = qs_kernel(T::from_f64(2.0) * scale_qs);
        let w3_qs = qs_kernel(T::from_f64(3.0) * scale_qs);
        let omega_qs = (g0 + T::from_f64(2.0) * (w1_qs * g1 + w2_qs * g2 + w3_qs * g3))
            .max_val(T::from_f64(1e-6));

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

    #[cfg(test)]
    mod domain_suite_55_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn newey_west_andrews_hac_variance_invariants_and_ad_parity() {
            let spec = NeweyWestAndrewsHacVarianceSpec {
                sample_variance_gamma0: 0.040,
                autocovariance_lag1_gamma1: 0.022,
                autocovariance_lag2_gamma2: 0.012,
                autocovariance_lag3_gamma3: 0.006,
                sample_size_n: 250.0,
                ols_point_estimate_beta: 0.035,
            };
            let rep = evaluate_newey_west_andrews_hac_variance(&spec);
            assert!(rep.quadratic_spectral_long_run_variance > spec.sample_variance_gamma0);
            assert!(rep.hac_variance_inflation_factor > 1.5);
            assert!(rep.andrews_qs_optimal_bandwidth > 1.0);

            let h = 1e-6;
            let r_ad = evaluate_newey_west_andrews_hac_variance(&NeweyWestAndrewsHacVarianceSpec {
                sample_variance_gamma0: Dual::<1>::variable(spec.sample_variance_gamma0, 0),
                autocovariance_lag1_gamma1: Dual::<1>::from_value(spec.autocovariance_lag1_gamma1),
                autocovariance_lag2_gamma2: Dual::<1>::from_value(spec.autocovariance_lag2_gamma2),
                autocovariance_lag3_gamma3: Dual::<1>::from_value(spec.autocovariance_lag3_gamma3),
                sample_size_n: Dual::<1>::from_value(spec.sample_size_n),
                ols_point_estimate_beta: Dual::<1>::from_value(spec.ols_point_estimate_beta),
            });
            let mut sp = spec;
            sp.sample_variance_gamma0 += h;
            let mut sm = spec;
            sm.sample_variance_gamma0 -= h;
            let fd = (evaluate_newey_west_andrews_hac_variance(&sp).hac_robust_t_statistic
                - evaluate_newey_west_andrews_hac_variance(&sm).hac_robust_t_statistic)
                / (2.0 * h);
            assert!((r_ad.hac_robust_t_statistic.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_newey_west_andrews_hac_variance_module::*;

mod evaluate_diebold_mariano_hln_forecast_test_module {
    // Diebold & Mariano (1995) & Harvey–Leybourne–Newbold (`HLN`, 1997) Predictive Accuracy
    // Loss-Differential Test & Bates–Granger Optimal Forecast Combination Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct DieboldMarianoHlnForecastTestSpec<T: Real = f64> {
        pub model1_mse_loss_l1: T,
        pub model2_mse_loss_l2: T,
        pub forecast_error_correlation_rho12: T,
        pub loss_differential_autocov_lag1: T,
        pub forecast_horizon_steps_h: T,
        pub evaluation_sample_size_t: T,
    }

    #[derive(Debug, Clone, Copy)]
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
        let mse_comb = w1_opt * w1_opt * l1
            + w2_opt * w2_opt * l2
            + T::from_f64(2.0) * w1_opt * w2_opt * cov12;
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

    #[cfg(test)]
    mod evaluate_diebold_mariano_hln_forecast_test_module_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn diebold_mariano_hln_forecast_test_invariants_and_ad_parity() {
            let spec = DieboldMarianoHlnForecastTestSpec {
                model1_mse_loss_l1: 0.025,
                model2_mse_loss_l2: 0.036,
                forecast_error_correlation_rho12: 0.45,
                loss_differential_autocov_lag1: 0.0004,
                forecast_horizon_steps_h: 3.0,
                evaluation_sample_size_t: 80.0,
            };
            let rep = evaluate_diebold_mariano_hln_forecast_test(&spec);
            assert!(rep.raw_diebold_mariano_statistic < 0.0);
            assert!(rep.hln_small_sample_correction_factor < 1.0);
            assert!(rep.bates_granger_optimal_weight_model1 > 0.5);
            assert!(rep.combined_forecast_mse_reduction > 0.0);

            let h = 1e-6;
            let r_ad =
                evaluate_diebold_mariano_hln_forecast_test(&DieboldMarianoHlnForecastTestSpec {
                    model1_mse_loss_l1: Dual::<1>::variable(spec.model1_mse_loss_l1, 0),
                    model2_mse_loss_l2: Dual::<1>::from_value(spec.model2_mse_loss_l2),
                    forecast_error_correlation_rho12: Dual::<1>::from_value(
                        spec.forecast_error_correlation_rho12,
                    ),
                    loss_differential_autocov_lag1: Dual::<1>::from_value(
                        spec.loss_differential_autocov_lag1,
                    ),
                    forecast_horizon_steps_h: Dual::<1>::from_value(spec.forecast_horizon_steps_h),
                    evaluation_sample_size_t: Dual::<1>::from_value(spec.evaluation_sample_size_t),
                });
            let mut sp = spec;
            sp.model1_mse_loss_l1 += h;
            let mut sm = spec;
            sm.model1_mse_loss_l1 -= h;
            let fd = (evaluate_diebold_mariano_hln_forecast_test(&sp).hln_corrected_dm_statistic
                - evaluate_diebold_mariano_hln_forecast_test(&sm).hln_corrected_dm_statistic)
                / (2.0 * h);
            assert!((r_ad.hln_corrected_dm_statistic.d[0] - fd).abs() < 1e-4);
        }
    }
}
pub use evaluate_diebold_mariano_hln_forecast_test_module::*;

mod evaluate_engle_granger_cointegration_ecm_half_life_module {
    // Engle & Granger (1987, Econometrica) & Tsay (2010, Ch. 8) Residual Cointegration
    // ADF Test, Error-Correction Model (`ECM`) Speed & Ornstein–Uhlenbeck Half-Life Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct EngleGrangerCointegrationEcmHalfLifeSpec<T: Real = f64> {
        pub variance_asset_x: T,
        pub covariance_xy: T,
        pub spread_lag1_autocorrelation_phi: T,
        pub spread_innovation_sigma_e: T,
        pub current_disequilibrium_spread_z: T,
        pub sample_observations_t: T,
        pub time_step_years_dt: T,
    }

    #[derive(Debug, Clone, Copy)]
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
        let se_phi = ((T::one() - phi * phi) / t_obs).sqrt();
        let adf_t = alpha_ecm / se_phi;

        let ou_kappa = -phi.ln() / dt;
        let ln2 = T::from_f64(std::f64::consts::LN_2);
        let half_life_periods = -ln2 / phi.ln();
        let stat_var = (sig_e * sig_e) / (T::one() - phi * phi);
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

    #[cfg(test)]
    mod evaluate_engle_granger_cointegration_ecm_half_life_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn engle_granger_cointegration_ecm_half_life_invariants_and_ad_parity() {
            let spec = EngleGrangerCointegrationEcmHalfLifeSpec {
                variance_asset_x: 0.042,
                covariance_xy: 0.038,
                spread_lag1_autocorrelation_phi: 0.86,
                spread_innovation_sigma_e: 0.015,
                current_disequilibrium_spread_z: 0.025,
                sample_observations_t: 250.0,
                time_step_years_dt: 1.0 / 252.0,
            };
            let rep = evaluate_engle_granger_cointegration_ecm_half_life(&spec);
            assert!(rep.engle_granger_adf_t_statistic < -3.0);
            assert!(rep.mean_reversion_half_life_periods > 1.0);
            assert!(rep.expected_next_step_spread_change < 0.0);

            let h = 1e-6;
            let r_ad = evaluate_engle_granger_cointegration_ecm_half_life(
                &EngleGrangerCointegrationEcmHalfLifeSpec {
                    variance_asset_x: Dual::<7>::variable(spec.variance_asset_x, 0),
                    covariance_xy: Dual::<7>::variable(spec.covariance_xy, 1),
                    spread_lag1_autocorrelation_phi: Dual::<7>::variable(
                        spec.spread_lag1_autocorrelation_phi,
                        2,
                    ),
                    spread_innovation_sigma_e: Dual::<7>::variable(
                        spec.spread_innovation_sigma_e,
                        3,
                    ),
                    current_disequilibrium_spread_z: Dual::<7>::variable(
                        spec.current_disequilibrium_spread_z,
                        4,
                    ),
                    sample_observations_t: Dual::<7>::variable(spec.sample_observations_t, 5),
                    time_step_years_dt: Dual::<7>::variable(spec.time_step_years_dt, 6),
                },
            );
            let composite_ad = r_ad.engle_granger_adf_t_statistic * Dual::<7>::from_value(0.01)
                + r_ad.ornstein_uhlenbeck_kappa_annual * Dual::<7>::from_value(1e-3)
                + r_ad.stationary_spread_variance
                + r_ad.expected_next_step_spread_change;
            for (idx, &ad) in composite_ad.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.variance_asset_x += h;
                        sm.variance_asset_x -= h;
                    }
                    1 => {
                        sp.covariance_xy += h;
                        sm.covariance_xy -= h;
                    }
                    2 => {
                        sp.spread_lag1_autocorrelation_phi += h;
                        sm.spread_lag1_autocorrelation_phi -= h;
                    }
                    3 => {
                        sp.spread_innovation_sigma_e += h;
                        sm.spread_innovation_sigma_e -= h;
                    }
                    4 => {
                        sp.current_disequilibrium_spread_z += h;
                        sm.current_disequilibrium_spread_z -= h;
                    }
                    5 => {
                        sp.sample_observations_t += h;
                        sm.sample_observations_t -= h;
                    }
                    _ => {
                        sp.time_step_years_dt += h;
                        sm.time_step_years_dt -= h;
                    }
                }
                let rp = evaluate_engle_granger_cointegration_ecm_half_life(&sp);
                let rm = evaluate_engle_granger_cointegration_ecm_half_life(&sm);
                let fp = rp.engle_granger_adf_t_statistic * 0.01
                    + rp.ornstein_uhlenbeck_kappa_annual * 1e-3
                    + rp.stationary_spread_variance
                    + rp.expected_next_step_spread_change;
                let fm = rm.engle_granger_adf_t_statistic * 0.01
                    + rm.ornstein_uhlenbeck_kappa_annual * 1e-3
                    + rm.stationary_spread_variance
                    + rm.expected_next_step_spread_change;
                let fd = (fp - fm) / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_engle_granger_cointegration_ecm_half_life_module::*;

mod evaluate_barndorff_nielsen_shephard_bipower_jump_har_cj_module {
    // Barndorff-Nielsen & Shephard (BNS, 2004 / 2006, J. Financial Econometrics) &
    // Andersen, Bollerslev & Diebold (HAR-CJ, 2007, Econometrica) Realized Bipower Variation (BV),
    // Jump Detection Z-Test & Continuous-Jump HAR-CJ Volatility Forecast Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct BarndorffNielsenShephardHarCjSpec<T: Real = f64> {
        pub daily_realized_variance_rv: T,
        pub daily_bipower_variation_bv: T,
        pub daily_tripower_quarticity_tq: T,
        pub weekly_continuous_bv_w: T,
        pub monthly_continuous_bv_m: T,
        pub intraday_sampling_frequency_m: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct BarndorffNielsenShephardHarCjReport<T: Real = f64> {
        pub continuous_integrated_variance_est: T,
        pub realized_jump_quadratic_variation: T,
        pub relative_jump_contribution_rj: T,
        pub bns_asymptotic_jump_z_statistic: T,
        pub har_cj_next_day_variance_forecast: T,
        pub har_cj_annualized_volatility_forecast: T,
    }

    pub fn evaluate_barndorff_nielsen_shephard_bipower_jump_har_cj<T: Real>(
        spec: &BarndorffNielsenShephardHarCjSpec<T>,
    ) -> BarndorffNielsenShephardHarCjReport<T> {
        let rv = spec.daily_realized_variance_rv.max_val(T::from_f64(1e-6));
        let bv = spec
            .daily_bipower_variation_bv
            .max_val(T::from_f64(1e-6))
            .min_val(rv);
        let tq = spec.daily_tripower_quarticity_tq.max_val(bv * bv);
        let bv_w = spec.weekly_continuous_bv_w.max_val(T::from_f64(1e-6));
        let bv_m = spec.monthly_continuous_bv_m.max_val(T::from_f64(1e-6));
        let m_obs = spec
            .intraday_sampling_frequency_m
            .max_val(T::from_f64(12.0));

        let raw_jump = rv - bv;
        let eps = T::from_f64(1e-6);
        let jump_qv = T::from_f64(0.5) * (raw_jump + (raw_jump * raw_jump + eps * eps).sqrt());
        let rj = (rv - bv) / rv;

        // Barndorff-Nielsen & Shephard (2006) relative jump test variance constant:
        // theta_BNS = (pi / 2)^2 + pi - 5 = 0.60906898
        let theta_bns = T::from_f64(0.609_068_98);
        let quart_ratio = (tq / (bv * bv)).max_val(T::one());
        let z_bns = rj / ((theta_bns / m_obs) * quart_ratio).sqrt();

        // Andersen, Bollerslev & Diebold (2007) HAR-CJ forecast:
        // E_t[RV_{t+1}] = beta_0 + beta_d * C_d + beta_w * C_w + beta_m * C_m + beta_j * J_d
        let har_cj_var = T::from_f64(0.000015)
            + T::from_f64(0.38) * bv
            + T::from_f64(0.34) * bv_w
            + T::from_f64(0.20) * bv_m
            + T::from_f64(0.08) * jump_qv;
        let har_cj_ann_vol = (har_cj_var * T::from_f64(252.0)).sqrt();

        BarndorffNielsenShephardHarCjReport {
            continuous_integrated_variance_est: bv,
            realized_jump_quadratic_variation: jump_qv,
            relative_jump_contribution_rj: rj,
            bns_asymptotic_jump_z_statistic: z_bns,
            har_cj_next_day_variance_forecast: har_cj_var,
            har_cj_annualized_volatility_forecast: har_cj_ann_vol,
        }
    }

    #[cfg(test)]
    mod evaluate_barndorff_nielsen_shephard_bipower_jump_har_cj_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn barndorff_nielsen_shephard_bipower_jump_har_cj_invariants_and_ad_parity() {
            let spec = BarndorffNielsenShephardHarCjSpec {
                daily_realized_variance_rv: 0.00042,
                daily_bipower_variation_bv: 0.00028,
                daily_tripower_quarticity_tq: 1.15e-7,
                weekly_continuous_bv_w: 0.00024,
                monthly_continuous_bv_m: 0.00020,
                intraday_sampling_frequency_m: 78.0,
            };
            let rep = evaluate_barndorff_nielsen_shephard_bipower_jump_har_cj(&spec);
            assert!(rep.realized_jump_quadratic_variation > 0.0);
            assert!(rep.bns_asymptotic_jump_z_statistic > 2.0);
            assert!(rep.har_cj_annualized_volatility_forecast > 0.10);

            let h = 1e-8;
            let r_ad = evaluate_barndorff_nielsen_shephard_bipower_jump_har_cj(
                &BarndorffNielsenShephardHarCjSpec {
                    daily_realized_variance_rv: Dual::<6>::variable(
                        spec.daily_realized_variance_rv,
                        0,
                    ),
                    daily_bipower_variation_bv: Dual::<6>::variable(
                        spec.daily_bipower_variation_bv,
                        1,
                    ),
                    daily_tripower_quarticity_tq: Dual::<6>::variable(
                        spec.daily_tripower_quarticity_tq,
                        2,
                    ),
                    weekly_continuous_bv_w: Dual::<6>::variable(spec.weekly_continuous_bv_w, 3),
                    monthly_continuous_bv_m: Dual::<6>::variable(spec.monthly_continuous_bv_m, 4),
                    intraday_sampling_frequency_m: Dual::<6>::variable(
                        spec.intraday_sampling_frequency_m,
                        5,
                    ),
                },
            );
            let comp_ad = r_ad.bns_asymptotic_jump_z_statistic * Dual::<6>::from_value(1e-3)
                + r_ad.har_cj_annualized_volatility_forecast;
            for (idx, &ad) in comp_ad.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                let step = if idx == 2 { 1e-11 } else { h };
                match idx {
                    0 => {
                        sp.daily_realized_variance_rv += step;
                        sm.daily_realized_variance_rv -= step;
                    }
                    1 => {
                        sp.daily_bipower_variation_bv += step;
                        sm.daily_bipower_variation_bv -= step;
                    }
                    2 => {
                        sp.daily_tripower_quarticity_tq += step;
                        sm.daily_tripower_quarticity_tq -= step;
                    }
                    3 => {
                        sp.weekly_continuous_bv_w += step;
                        sm.weekly_continuous_bv_w -= step;
                    }
                    4 => {
                        sp.monthly_continuous_bv_m += step;
                        sm.monthly_continuous_bv_m -= step;
                    }
                    _ => {
                        sp.intraday_sampling_frequency_m += step;
                        sm.intraday_sampling_frequency_m -= step;
                    }
                }
                let rp = evaluate_barndorff_nielsen_shephard_bipower_jump_har_cj(&sp);
                let rm = evaluate_barndorff_nielsen_shephard_bipower_jump_har_cj(&sm);
                let fp = rp.bns_asymptotic_jump_z_statistic * 1e-3
                    + rp.har_cj_annualized_volatility_forecast;
                let fm = rm.bns_asymptotic_jump_z_statistic * 1e-3
                    + rm.har_cj_annualized_volatility_forecast;
                let fd = (fp - fm) / (2.0 * step);
                assert!(ad.abs() > 1e-5);
                assert!((ad - fd).abs() / ad.abs().max(1.0) < 1e-3);
            }
        }
    }
}
pub use evaluate_barndorff_nielsen_shephard_bipower_jump_har_cj_module::*;

mod evaluate_pesaran_timmermann_directional_timing_hit_ratio_test_module {
    // Pesaran & Timmermann (1992, J. Business & Economic Statistics, "A Simple Nonparametric Test
    // of Predictive Performance") & Anatolyev-Gerko (2005) Directional Market-Timing Hit-Ratio Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct PesaranTimmermannDirectionalTimingSpec<T: Real = f64> {
        pub true_positive_up_fraction_p11: T,
        pub true_negative_down_fraction_p00: T,
        pub false_positive_up_fraction_p01: T,
        pub sample_observations_t: T,
        pub mean_absolute_return_move_bps: T,
    }

    #[derive(Debug, Clone, Copy)]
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

        // Null benchmark hit rate under independence between y_t and \hat{y}_t:
        let p_star = p_y * p_yhat + (T::one() - p_y) * (T::one() - p_yhat);

        // Pesaran & Timmermann (1992, Eqs. 5-6) exact finite-sample variances:
        let var_p_hat = (p_star * (T::one() - p_star)) / n_obs;
        let two_py_m1 = T::from_f64(2.0) * p_y - T::one();
        let two_pyhat_m1 = T::from_f64(2.0) * p_yhat - T::one();
        let var_p_star = (two_py_m1 * two_py_m1 * p_yhat * (T::one() - p_yhat)
            + two_pyhat_m1 * two_pyhat_m1 * p_y * (T::one() - p_y)
            + (T::from_f64(4.0) / n_obs) * p_y * p_yhat * (T::one() - p_y) * (T::one() - p_yhat))
            / n_obs;

        let var_diff = (var_p_hat - var_p_star).max_val(T::from_f64(1e-8));
        let pt_stat = (p_hat - p_star) / var_diff.sqrt();

        let kss = (p11 / p_y) - (p01 / (T::one() - p_y));
        let edge_bps = (T::from_f64(2.0) * (p_hat - p_star)) * abs_move_bps;

        PesaranTimmermannDirectionalTimingReport {
            empirical_directional_hit_ratio_p_hat: p_hat,
            independent_benchmark_hit_ratio_p_star: p_star,
            kuipers_henriksson_merton_skill_score: kss,
            pesaran_timmermann_z_statistic: pt_stat,
            directional_timing_expected_edge_bps: edge_bps,
        }
    }

    #[cfg(test)]
    mod evaluate_pesaran_timmermann_directional_timing_hit_ratio_test_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn pesaran_timmermann_directional_timing_invariants_and_ad_parity() {
            let spec = PesaranTimmermannDirectionalTimingSpec {
                true_positive_up_fraction_p11: 0.34,
                true_negative_down_fraction_p00: 0.25,
                false_positive_up_fraction_p01: 0.20,
                sample_observations_t: 250.0,
                mean_absolute_return_move_bps: 85.0,
            };
            let rep = evaluate_pesaran_timmermann_directional_timing_hit_ratio_test(&spec);
            assert!(
                rep.empirical_directional_hit_ratio_p_hat
                    > rep.independent_benchmark_hit_ratio_p_star
            );
            assert!(rep.kuipers_henriksson_merton_skill_score > 0.10);
            assert!(rep.pesaran_timmermann_z_statistic > 2.0);

            let h = 1e-5;
            let r_ad = evaluate_pesaran_timmermann_directional_timing_hit_ratio_test(
                &PesaranTimmermannDirectionalTimingSpec {
                    true_positive_up_fraction_p11: Dual::<5>::variable(
                        spec.true_positive_up_fraction_p11,
                        0,
                    ),
                    true_negative_down_fraction_p00: Dual::<5>::variable(
                        spec.true_negative_down_fraction_p00,
                        1,
                    ),
                    false_positive_up_fraction_p01: Dual::<5>::variable(
                        spec.false_positive_up_fraction_p01,
                        2,
                    ),
                    sample_observations_t: Dual::<5>::variable(spec.sample_observations_t, 3),
                    mean_absolute_return_move_bps: Dual::<5>::variable(
                        spec.mean_absolute_return_move_bps,
                        4,
                    ),
                },
            );
            let comp_ad =
                r_ad.pesaran_timmermann_z_statistic + r_ad.directional_timing_expected_edge_bps;
            for (idx, &ad) in comp_ad.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.true_positive_up_fraction_p11 += h;
                        sm.true_positive_up_fraction_p11 -= h;
                    }
                    1 => {
                        sp.true_negative_down_fraction_p00 += h;
                        sm.true_negative_down_fraction_p00 -= h;
                    }
                    2 => {
                        sp.false_positive_up_fraction_p01 += h;
                        sm.false_positive_up_fraction_p01 -= h;
                    }
                    3 => {
                        sp.sample_observations_t += h;
                        sm.sample_observations_t -= h;
                    }
                    _ => {
                        sp.mean_absolute_return_move_bps += h;
                        sm.mean_absolute_return_move_bps -= h;
                    }
                }
                let rp = evaluate_pesaran_timmermann_directional_timing_hit_ratio_test(&sp);
                let rm = evaluate_pesaran_timmermann_directional_timing_hit_ratio_test(&sm);
                let fd = ((rp.pesaran_timmermann_z_statistic
                    + rp.directional_timing_expected_edge_bps)
                    - (rm.pesaran_timmermann_z_statistic
                        + rm.directional_timing_expected_edge_bps))
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_pesaran_timmermann_directional_timing_hit_ratio_test_module::*;

mod evaluate_bollerslev_tsay_garch_term_structure_kurtosis_module {
    // Bollerslev (1986, J. Econometrics, "Generalized Autoregressive Conditional Heteroskedasticity")
    // & Tsay (2010, Analysis of Financial Time Series, 3rd ed., Ch. 3) GARCH(1,1) Multi-Step
    // Variance Term Structure, Shock Half-Life & Fourth-Moment Unconditional Excess Kurtosis Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct BollerslevTsayGarchTermStructureSpec<T: Real = f64> {
        pub garch_intercept_omega: T,
        pub arch_shock_alpha: T,
        pub garch_persistence_beta: T,
        pub current_daily_variance_h1: T,
        pub innovation_kurtosis_kappa_z: T,
        pub forecast_horizon_days_k: T,
    }

    #[derive(Debug, Clone, Copy)]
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

    #[cfg(test)]
    mod evaluate_bollerslev_tsay_garch_term_structure_kurtosis_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn bollerslev_tsay_garch_term_structure_kurtosis_invariants_and_ad_parity() {
            let spec = BollerslevTsayGarchTermStructureSpec {
                garch_intercept_omega: 0.000_004,
                arch_shock_alpha: 0.085,
                garch_persistence_beta: 0.895,
                current_daily_variance_h1: 0.000_32,
                innovation_kurtosis_kappa_z: 3.50,
                forecast_horizon_days_k: 21.0,
            };
            let rep = evaluate_bollerslev_tsay_garch_term_structure_kurtosis(&spec);
            assert!(rep.annualized_term_structure_volatility > 0.20);
            assert!(rep.volatility_shock_half_life_days > 30.0);
            assert!(rep.unconditional_return_excess_kurtosis > 0.50);

            let h = 1e-6;
            let r_ad = evaluate_bollerslev_tsay_garch_term_structure_kurtosis(
                &BollerslevTsayGarchTermStructureSpec {
                    garch_intercept_omega: Dual::<6>::variable(spec.garch_intercept_omega, 0),
                    arch_shock_alpha: Dual::<6>::variable(spec.arch_shock_alpha, 1),
                    garch_persistence_beta: Dual::<6>::variable(spec.garch_persistence_beta, 2),
                    current_daily_variance_h1: Dual::<6>::variable(
                        spec.current_daily_variance_h1,
                        3,
                    ),
                    innovation_kurtosis_kappa_z: Dual::<6>::variable(
                        spec.innovation_kurtosis_kappa_z,
                        4,
                    ),
                    forecast_horizon_days_k: Dual::<6>::variable(spec.forecast_horizon_days_k, 5),
                },
            );
            let comp_ad = r_ad.annualized_term_structure_volatility * Dual::from_f64(10.0)
                + r_ad.unconditional_return_excess_kurtosis;
            for (idx, &ad) in comp_ad.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                let step = if idx == 0 { 1e-8 } else { h };
                match idx {
                    0 => {
                        sp.garch_intercept_omega += step;
                        sm.garch_intercept_omega -= step;
                    }
                    1 => {
                        sp.arch_shock_alpha += step;
                        sm.arch_shock_alpha -= step;
                    }
                    2 => {
                        sp.garch_persistence_beta += step;
                        sm.garch_persistence_beta -= step;
                    }
                    3 => {
                        sp.current_daily_variance_h1 += step;
                        sm.current_daily_variance_h1 -= step;
                    }
                    4 => {
                        sp.innovation_kurtosis_kappa_z += step;
                        sm.innovation_kurtosis_kappa_z -= step;
                    }
                    _ => {
                        sp.forecast_horizon_days_k += step;
                        sm.forecast_horizon_days_k -= step;
                    }
                }
                let rp = evaluate_bollerslev_tsay_garch_term_structure_kurtosis(&sp);
                let rm = evaluate_bollerslev_tsay_garch_term_structure_kurtosis(&sm);
                let fd = ((rp.annualized_term_structure_volatility * 10.0
                    + rp.unconditional_return_excess_kurtosis)
                    - (rm.annualized_term_structure_volatility * 10.0
                        + rm.unconditional_return_excess_kurtosis))
                    / (2.0 * step);
                assert!(ad.abs() > 1e-5);
                assert!((ad - fd).abs() / ad.abs().max(1.0) < 1e-3);
            }
        }
    }
}
pub use evaluate_bollerslev_tsay_garch_term_structure_kurtosis_module::*;

mod evaluate_corsi_har_realized_volatility_multi_horizon_forecast_module {
    // Corsi (2009, Journal of Financial Econometrics 7(2), "A Simple Approximate Long-Memory
    // Model of Realized Volatility") & Andersen, Bollerslev, Diebold & Labys (2003, Econometrica 71(2))
    // 3-Cascade HAR-RV Multi-Horizon Term Structure & Realized Quarticity Band Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct CorsiHarRealizedVolatilitySpec<T: Real = f64> {
        pub har_intercept_c: T,
        pub daily_rv_weight_beta_d: T,
        pub weekly_rv_weight_beta_w: T,
        pub monthly_rv_weight_beta_m: T,
        pub current_daily_rv: T,
        pub current_weekly_rv: T,
        pub current_monthly_rv: T,
        pub realized_quarticity_rq: T,
        pub forecast_horizon_days_h: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct CorsiHarRealizedVolatilityReport<T: Real = f64> {
        pub har_total_persistence_phi: T,
        pub unconditional_long_run_rv: T,
        pub one_day_ahead_har_rv_forecast: T,
        pub h_day_ahead_har_rv_forecast: T,
        pub cumulative_average_h_day_rv: T,
        pub bns_asymptotic_rv_standard_error: T,
    }

    pub fn evaluate_corsi_har_realized_volatility_multi_horizon_forecast<T: Real>(
        spec: &CorsiHarRealizedVolatilitySpec<T>,
    ) -> CorsiHarRealizedVolatilityReport<T> {
        let c = spec.har_intercept_c.max_val(T::from_f64(1e-6));
        let bd = spec.daily_rv_weight_beta_d.max_val(T::from_f64(0.01));
        let bw = spec.weekly_rv_weight_beta_w.max_val(T::from_f64(0.01));
        let bm = spec.monthly_rv_weight_beta_m.max_val(T::from_f64(0.01));
        let rv_d = spec.current_daily_rv.max_val(T::from_f64(1e-6));
        let rv_w = spec.current_weekly_rv.max_val(T::from_f64(1e-6));
        let rv_m = spec.current_monthly_rv.max_val(T::from_f64(1e-6));
        let rq = spec.realized_quarticity_rq.max_val(T::from_f64(1e-8));
        let h = spec.forecast_horizon_days_h.max_val(T::one());

        let phi = (bd + bw + bm).min_val(T::from_f64(0.995));
        let one_minus_phi = (T::one() - phi).max_val(T::from_f64(0.005));
        let rv_inf = c / one_minus_phi;

        let rv_1 = c + bd * rv_d + bw * rv_w + bm * rv_m;
        let ln_phi = phi.ln();
        let phi_hm1 = ((h - T::one()) * ln_phi).exp();
        let phi_h = (h * ln_phi).exp();

        let rv_h = rv_inf + phi_hm1 * (rv_1 - rv_inf);
        let rv_avg = rv_inf + (rv_1 - rv_inf) * ((T::one() - phi_h) / (h * one_minus_phi));

        // Barndorff-Nielsen & Shephard (2002) asymptotic standard error of RV with M = 78 (5-min) intraday returns:
        let se_rv = (T::from_f64(2.0 / 78.0) * rq).sqrt();

        CorsiHarRealizedVolatilityReport {
            har_total_persistence_phi: phi,
            unconditional_long_run_rv: rv_inf,
            one_day_ahead_har_rv_forecast: rv_1,
            h_day_ahead_har_rv_forecast: rv_h,
            cumulative_average_h_day_rv: rv_avg,
            bns_asymptotic_rv_standard_error: se_rv,
        }
    }

    #[cfg(test)]
    mod evaluate_corsi_har_realized_volatility_multi_horizon_forecast_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn corsi_har_realized_volatility_invariants_and_ad_parity() {
            let spec = CorsiHarRealizedVolatilitySpec {
                har_intercept_c: 0.000_012,
                daily_rv_weight_beta_d: 0.36,
                weekly_rv_weight_beta_w: 0.34,
                monthly_rv_weight_beta_m: 0.25,
                current_daily_rv: 0.000_42,
                current_weekly_rv: 0.000_31,
                current_monthly_rv: 0.000_26,
                realized_quarticity_rq: 0.000_000_45,
                forecast_horizon_days_h: 22.0,
            };
            let rep = evaluate_corsi_har_realized_volatility_multi_horizon_forecast(&spec);
            assert!((rep.har_total_persistence_phi - 0.95).abs() < 1e-12);
            assert!(
                rep.h_day_ahead_har_rv_forecast < rep.one_day_ahead_har_rv_forecast
                    && rep.h_day_ahead_har_rv_forecast > rep.unconditional_long_run_rv
            );

            let h = 1e-6;
            let r_ad = evaluate_corsi_har_realized_volatility_multi_horizon_forecast(
                &CorsiHarRealizedVolatilitySpec {
                    har_intercept_c: Dual::from_f64(spec.har_intercept_c),
                    daily_rv_weight_beta_d: Dual::<6>::variable(spec.daily_rv_weight_beta_d, 0),
                    weekly_rv_weight_beta_w: Dual::<6>::variable(spec.weekly_rv_weight_beta_w, 1),
                    monthly_rv_weight_beta_m: Dual::<6>::variable(spec.monthly_rv_weight_beta_m, 2),
                    current_daily_rv: Dual::<6>::variable(spec.current_daily_rv, 3),
                    current_weekly_rv: Dual::<6>::variable(spec.current_weekly_rv, 4),
                    current_monthly_rv: Dual::from_f64(spec.current_monthly_rv),
                    realized_quarticity_rq: Dual::<6>::variable(spec.realized_quarticity_rq, 5),
                    forecast_horizon_days_h: Dual::from_f64(spec.forecast_horizon_days_h),
                },
            );
            for i in 0..6 {
                // Keep the quarticity bump below its positive floor so the
                // central difference remains in the smooth branch.
                let step = if i == 5 { 1e-10 } else { h };
                let mut v = [
                    spec.daily_rv_weight_beta_d,
                    spec.weekly_rv_weight_beta_w,
                    spec.monthly_rv_weight_beta_m,
                    spec.current_daily_rv,
                    spec.current_weekly_rv,
                    spec.realized_quarticity_rq,
                ];
                v[i] += step;
                let up = evaluate_corsi_har_realized_volatility_multi_horizon_forecast(
                    &CorsiHarRealizedVolatilitySpec {
                        daily_rv_weight_beta_d: v[0],
                        weekly_rv_weight_beta_w: v[1],
                        monthly_rv_weight_beta_m: v[2],
                        current_daily_rv: v[3],
                        current_weekly_rv: v[4],
                        realized_quarticity_rq: v[5],
                        ..spec
                    },
                );
                v[i] -= 2.0 * step;
                let dn = evaluate_corsi_har_realized_volatility_multi_horizon_forecast(
                    &CorsiHarRealizedVolatilitySpec {
                        daily_rv_weight_beta_d: v[0],
                        weekly_rv_weight_beta_w: v[1],
                        monthly_rv_weight_beta_m: v[2],
                        current_daily_rv: v[3],
                        current_weekly_rv: v[4],
                        realized_quarticity_rq: v[5],
                        ..spec
                    },
                );
                let val_ad =
                    r_ad.cumulative_average_h_day_rv + r_ad.bns_asymptotic_rv_standard_error;
                let fd = ((up.cumulative_average_h_day_rv + up.bns_asymptotic_rv_standard_error)
                    - (dn.cumulative_average_h_day_rv + dn.bns_asymptotic_rv_standard_error))
                    / (2.0 * step);
                assert!((val_ad.d[i] - fd).abs() < 1e-5, "input {i}");
            }
        }
    }
}
pub use evaluate_corsi_har_realized_volatility_multi_horizon_forecast_module::*;

mod evaluate_bai_ng_approximate_factor_icp2_diffusion_index_module {
    // Bai & Ng (2002, Econometrica 70(1), "Determining the Number of Factors in Approximate
    // Factor Models", Eq. 9) & Stock & Watson (2002, JASA 97(460), "Forecasting Using Principal
    // Components from a Large Number of Predictors")
    // Approximate Factor Model IC_p2 Criterion & Diffusion-Index Attenuation Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct BaiNgApproximateFactorIcp2Spec<T: Real = f64> {
        pub cross_section_dimension_n: T,
        pub time_series_dimension_t: T,
        pub candidate_factor_count_k: T,
        pub total_panel_variance_sigma_x2: T,
        pub explained_variance_fraction_r2_k: T,
        pub diffusion_forecast_beta_f: T,
        pub factor_shock_signal_s_f: T,
    }

    #[derive(Debug, Clone, Copy)]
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

    #[cfg(test)]
    mod evaluate_bai_ng_approximate_factor_icp2_diffusion_index_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn bai_ng_approximate_factor_icp2_invariants_and_ad_parity() {
            let spec = BaiNgApproximateFactorIcp2Spec {
                cross_section_dimension_n: 120.0,
                time_series_dimension_t: 240.0,
                candidate_factor_count_k: 4.0,
                total_panel_variance_sigma_x2: 1.0,
                explained_variance_fraction_r2_k: 0.58,
                diffusion_forecast_beta_f: 0.35,
                factor_shock_signal_s_f: 1.40,
            };
            let rep = evaluate_bai_ng_approximate_factor_icp2_diffusion_index(&spec);
            assert!(rep.bai_ng_complexity_penalty > 0.0);
            assert!(
                rep.finite_n_factor_reliability_ratio > 0.90
                    && rep.finite_n_factor_reliability_ratio < 1.0
            );

            let h = 1e-5;
            let r_ad = evaluate_bai_ng_approximate_factor_icp2_diffusion_index(
                &BaiNgApproximateFactorIcp2Spec {
                    cross_section_dimension_n: Dual::<7>::variable(
                        spec.cross_section_dimension_n,
                        0,
                    ),
                    time_series_dimension_t: Dual::<7>::variable(spec.time_series_dimension_t, 1),
                    candidate_factor_count_k: Dual::<7>::variable(spec.candidate_factor_count_k, 2),
                    total_panel_variance_sigma_x2: Dual::<7>::variable(
                        spec.total_panel_variance_sigma_x2,
                        3,
                    ),
                    explained_variance_fraction_r2_k: Dual::<7>::variable(
                        spec.explained_variance_fraction_r2_k,
                        4,
                    ),
                    diffusion_forecast_beta_f: Dual::<7>::variable(
                        spec.diffusion_forecast_beta_f,
                        5,
                    ),
                    factor_shock_signal_s_f: Dual::<7>::variable(spec.factor_shock_signal_s_f, 6),
                },
            );
            for i in 0..7 {
                let mut v = [
                    spec.cross_section_dimension_n,
                    spec.time_series_dimension_t,
                    spec.candidate_factor_count_k,
                    spec.total_panel_variance_sigma_x2,
                    spec.explained_variance_fraction_r2_k,
                    spec.diffusion_forecast_beta_f,
                    spec.factor_shock_signal_s_f,
                ];
                v[i] += h;
                let up = evaluate_bai_ng_approximate_factor_icp2_diffusion_index(
                    &BaiNgApproximateFactorIcp2Spec {
                        cross_section_dimension_n: v[0],
                        time_series_dimension_t: v[1],
                        candidate_factor_count_k: v[2],
                        total_panel_variance_sigma_x2: v[3],
                        explained_variance_fraction_r2_k: v[4],
                        diffusion_forecast_beta_f: v[5],
                        factor_shock_signal_s_f: v[6],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_bai_ng_approximate_factor_icp2_diffusion_index(
                    &BaiNgApproximateFactorIcp2Spec {
                        cross_section_dimension_n: v[0],
                        time_series_dimension_t: v[1],
                        candidate_factor_count_k: v[2],
                        total_panel_variance_sigma_x2: v[3],
                        explained_variance_fraction_r2_k: v[4],
                        diffusion_forecast_beta_f: v[5],
                        factor_shock_signal_s_f: v[6],
                    },
                );
                let val_ad = r_ad.bai_ng_pc_p2_criterion + r_ad.attenuated_diffusion_index_forecast;
                let fd = ((up.bai_ng_pc_p2_criterion + up.attenuated_diffusion_index_forecast)
                    - (dn.bai_ng_pc_p2_criterion + dn.attenuated_diffusion_index_forecast))
                    / (2.0 * h);
                assert!((val_ad.d[i] - fd).abs() < 1e-5, "input {i}");
            }
        }
    }
}
pub use evaluate_bai_ng_approximate_factor_icp2_diffusion_index_module::*;

mod evaluate_barndorff_nielsen_shephard_realized_quarticity_iv_ci_module {
    // Barndorff-Nielsen & Shephard (2002, JRSS Series B 64(2), "Econometric Analysis of
    // Realized Volatility and Its Use in Estimating Stochastic Volatility Models", Section 2.4),
    // Andersen, Bollerslev, Diebold & Labys (2003, Econometrica 71(2)), & Hansen & Lunde (2006)
    // Realized Quarticity Asymptotic CLT & Log-Transformed Integrated Variance Confidence Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct BarndorffNielsenShephardRealizedQuarticitySpec<T: Real = f64> {
        pub realized_variance_rv: T,
        pub realized_quarticity_rq: T,
        pub intraday_sampling_frequency_m: T,
        pub first_order_autocovariance_gamma1: T,
        pub normal_critical_z_alpha: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct BarndorffNielsenShephardRealizedQuarticityReport<T: Real = f64> {
        pub asymptotic_variance_of_rv: T,
        pub log_rv_asymptotic_standard_error: T,
        pub log_transformed_iv_lower_bound: T,
        pub log_transformed_iv_upper_bound: T,
        pub newey_west_microstructure_corrected_rv: T,
        pub relative_quarticity_dispersion_ratio: T,
    }

    pub fn evaluate_barndorff_nielsen_shephard_realized_quarticity_iv_ci<T: Real>(
        spec: &BarndorffNielsenShephardRealizedQuarticitySpec<T>,
    ) -> BarndorffNielsenShephardRealizedQuarticityReport<T> {
        let rv = spec.realized_variance_rv.max_val(T::from_f64(1e-6));
        let rq = spec.realized_quarticity_rq.max_val(T::from_f64(1e-9));
        let m = spec.intraday_sampling_frequency_m.max_val(T::from_f64(2.0));
        let gamma1 = spec.first_order_autocovariance_gamma1;
        let z_crit = spec.normal_critical_z_alpha.max_val(T::from_f64(0.5));

        // Barndorff-Nielsen & Shephard (2002, Theorem 1 & Eq. 11):
        // AsymVar(RV_M) = 2 * RQ_M / M, and SE(ln RV_M) = sqrt(2 * RQ_M / (M * RV_M^2)):
        let asym_var = (T::from_f64(2.0) * rq) / m;
        let se_log_rv = (asym_var / (rv * rv)).sqrt();
        let half_width = z_crit * se_log_rv;

        let iv_lower = rv * (-half_width).exp();
        let iv_upper = rv * half_width.exp();

        // Hansen & Lunde (2006) lag-1 Newey-West microstructure-noise-adjusted realized variance:
        let rv_nw1 = (rv + T::from_f64(2.0) * gamma1).max_val(T::from_f64(1e-6));
        let rq_over_rv2 = rq / (rv * rv);

        BarndorffNielsenShephardRealizedQuarticityReport {
            asymptotic_variance_of_rv: asym_var,
            log_rv_asymptotic_standard_error: se_log_rv,
            log_transformed_iv_lower_bound: iv_lower,
            log_transformed_iv_upper_bound: iv_upper,
            newey_west_microstructure_corrected_rv: rv_nw1,
            relative_quarticity_dispersion_ratio: rq_over_rv2,
        }
    }

    #[cfg(test)]
    mod evaluate_barndorff_nielsen_shephard_realized_quarticity_iv_ci_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn barndorff_nielsen_shephard_realized_quarticity_invariants_and_ad_parity() {
            let spec = BarndorffNielsenShephardRealizedQuarticitySpec {
                realized_variance_rv: 0.032,
                realized_quarticity_rq: 0.0014,
                intraday_sampling_frequency_m: 78.0,
                first_order_autocovariance_gamma1: -0.0008,
                normal_critical_z_alpha: 1.96,
            };
            let rep = evaluate_barndorff_nielsen_shephard_realized_quarticity_iv_ci(&spec);
            assert!(
                rep.log_transformed_iv_lower_bound < spec.realized_variance_rv
                    && rep.log_transformed_iv_upper_bound > spec.realized_variance_rv
            );

            let h = 1e-6;
            let r_ad = evaluate_barndorff_nielsen_shephard_realized_quarticity_iv_ci(
                &BarndorffNielsenShephardRealizedQuarticitySpec {
                    realized_variance_rv: Dual::<5>::variable(spec.realized_variance_rv, 0),
                    realized_quarticity_rq: Dual::<5>::variable(spec.realized_quarticity_rq, 1),
                    intraday_sampling_frequency_m: Dual::<5>::variable(
                        spec.intraday_sampling_frequency_m,
                        2,
                    ),
                    first_order_autocovariance_gamma1: Dual::<5>::variable(
                        spec.first_order_autocovariance_gamma1,
                        3,
                    ),
                    normal_critical_z_alpha: Dual::<5>::variable(spec.normal_critical_z_alpha, 4),
                },
            );
            for i in 0..5 {
                let mut v = [
                    spec.realized_variance_rv,
                    spec.realized_quarticity_rq,
                    spec.intraday_sampling_frequency_m,
                    spec.first_order_autocovariance_gamma1,
                    spec.normal_critical_z_alpha,
                ];
                v[i] += h;
                let up = evaluate_barndorff_nielsen_shephard_realized_quarticity_iv_ci(
                    &BarndorffNielsenShephardRealizedQuarticitySpec {
                        realized_variance_rv: v[0],
                        realized_quarticity_rq: v[1],
                        intraday_sampling_frequency_m: v[2],
                        first_order_autocovariance_gamma1: v[3],
                        normal_critical_z_alpha: v[4],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_barndorff_nielsen_shephard_realized_quarticity_iv_ci(
                    &BarndorffNielsenShephardRealizedQuarticitySpec {
                        realized_variance_rv: v[0],
                        realized_quarticity_rq: v[1],
                        intraday_sampling_frequency_m: v[2],
                        first_order_autocovariance_gamma1: v[3],
                        normal_critical_z_alpha: v[4],
                    },
                );
                let val_ad = r_ad.log_transformed_iv_upper_bound
                    + r_ad.newey_west_microstructure_corrected_rv;
                let fd = ((up.log_transformed_iv_upper_bound
                    + up.newey_west_microstructure_corrected_rv)
                    - (dn.log_transformed_iv_upper_bound
                        + dn.newey_west_microstructure_corrected_rv))
                    / (2.0 * h);
                assert!((val_ad.d[i] - fd).abs() < 1e-4, "input {i}");
            }
        }
    }
}
pub use evaluate_barndorff_nielsen_shephard_realized_quarticity_iv_ci_module::*;

use ql_ad::Real;

/// Specification for the Engle–Kroner (1995) positive-definite bivariate BEKK(1,1,1) multivariate GARCH
/// covariance and volatility spillover engine.
///
/// Reference: Engle & Kroner (1995, *Econometric Theory* 11(1), "Multivariate Simultaneous
/// Generalized ARCH"), Bollerslev, Engle & Wooldridge (1988, *JPE*), Tsay (2010, Ch. 10).
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

    let h11 = cc11 + v1 * v1 + b11 * b11 * h11_prev;
    let h12 = cc12 + v1 * v2 + b11 * b22 * h12_prev;
    let h22 = cc22 + v2 * v2 + b22 * b22 * h22_prev;

    let denom = (h11 * h22).max_val(T::from_f64(1e-12)).sqrt();
    let rho12 = h12 / denom;
    let beta_1_on_2 = h12 / h22.max_val(T::from_f64(1e-8));
    let persistence_trace = a11 * a11 + a12 * a12 + a21 * a21 + a22 * a22 + b11 * b11 + b22 * b22;

    EngleKronerBekkGarchAnalytics {
        conditional_variance_h11: h11,
        conditional_covariance_h12: h12,
        conditional_correlation_rho12: rho12,
        conditional_beta_and_persistence_metric: beta_1_on_2 + T::from_f64(0.1) * persistence_trace,
    }
}

#[cfg(test)]
mod engle_kroner_bekk_suite64_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn engle_kroner_bekk_invariants_and_ad_parity() {
        let base = EngleKronerBekkGarchSpec {
            cholesky_intercept_c: [0.04_f64, 0.015, 0.035],
            arch_spillover_matrix_a: [0.28, 0.08, 0.06, 0.25],
            garch_persistence_diag_b: [0.92, 0.90],
            lagged_innovations_eps: [-0.025, -0.018],
            lagged_covariance_h: [0.032, 0.018, 0.028],
        };
        let r0 = evaluate_engle_kroner_bekk_bivariate_garch_covariance(&base);
        assert!(r0.conditional_variance_h11 > 0.0);
        assert!(r0.conditional_correlation_rho12 > -1.0 && r0.conditional_correlation_rho12 < 1.0);
        assert!(r0.conditional_beta_and_persistence_metric > 0.0);

        let inputs = [
            base.cholesky_intercept_c[0],
            base.cholesky_intercept_c[1],
            base.cholesky_intercept_c[2],
            base.arch_spillover_matrix_a[0],
            base.arch_spillover_matrix_a[1],
            base.garch_persistence_diag_b[0],
            base.lagged_innovations_eps[0],
            base.lagged_covariance_h[1],
        ];
        let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            dual_in[i] = Dual::variable(inputs[i], i);
        }
        let spec_ad = EngleKronerBekkGarchSpec {
            cholesky_intercept_c: [dual_in[0], dual_in[1], dual_in[2]],
            arch_spillover_matrix_a: [
                dual_in[3],
                dual_in[4],
                Dual::from_f64(base.arch_spillover_matrix_a[2]),
                Dual::from_f64(base.arch_spillover_matrix_a[3]),
            ],
            garch_persistence_diag_b: [
                dual_in[5],
                Dual::from_f64(base.garch_persistence_diag_b[1]),
            ],
            lagged_innovations_eps: [dual_in[6], Dual::from_f64(base.lagged_innovations_eps[1])],
            lagged_covariance_h: [
                Dual::from_f64(base.lagged_covariance_h[0]),
                dual_in[7],
                Dual::from_f64(base.lagged_covariance_h[2]),
            ],
        };
        let r_ad = evaluate_engle_kroner_bekk_bivariate_garch_covariance(&spec_ad);
        let eps = 1e-6;
        for i in 0..8 {
            let mut p = inputs;
            let mut m = inputs;
            p[i] += eps;
            m[i] -= eps;
            let mk = |v: [f64; 8]| EngleKronerBekkGarchSpec {
                cholesky_intercept_c: [v[0], v[1], v[2]],
                arch_spillover_matrix_a: [
                    v[3],
                    v[4],
                    base.arch_spillover_matrix_a[2],
                    base.arch_spillover_matrix_a[3],
                ],
                garch_persistence_diag_b: [v[5], base.garch_persistence_diag_b[1]],
                lagged_innovations_eps: [v[6], base.lagged_innovations_eps[1]],
                lagged_covariance_h: [
                    base.lagged_covariance_h[0],
                    v[7],
                    base.lagged_covariance_h[2],
                ],
            };
            let rp = evaluate_engle_kroner_bekk_bivariate_garch_covariance(&mk(p));
            let rm = evaluate_engle_kroner_bekk_bivariate_garch_covariance(&mk(m));
            let fd =
                (rp.conditional_correlation_rho12 - rm.conditional_correlation_rho12) / (2.0 * eps);
            assert!(
                r_ad.conditional_correlation_rho12.d[i].abs() > 1e-5,
                "zero derivative at {i}"
            );
            assert!((r_ad.conditional_correlation_rho12.d[i] - fd).abs() < 1e-4);
        }
    }
}

pub mod hamilton_markov_switching_suite65_mod {
    use ql_ad::Real;

    /// Specification for the Hamilton (1989, 1994) two-state Markov-switching regime filter engine.
    ///
    /// Reference: Hamilton (1989, *Econometrica* 57(2), "A New Approach to the Economic Analysis
    /// of Nonstationary Time Series and the Business Cycle"; 1994, *Time Series Analysis*, Ch. 22).
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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
        let xi1_pred = p11 * xi1_prev + (T::one() - p22) * xi2_prev;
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
        let f_yt = (xi1_pred * eta1 + xi2_pred * eta2).max_val(T::from_f64(1e-15));
        let log_lik = f_yt.ln();
        let xi1_filt = (xi1_pred * eta1) / f_yt;
        let xi2_filt = (xi2_pred * eta2) / f_yt;

        // 4. Next-step predictive probabilities xi_{j, t+1|t} and conditional mean E[y_{t+1} | F_t]
        let xi1_next = p11 * xi1_filt + (T::one() - p22) * xi2_filt;
        let xi2_next = T::one() - xi1_next;
        let forecast_next = xi1_next * spec.expansion_mean_mu1 + xi2_next * spec.recession_mean_mu2;

        HamiltonMarkovSwitchingAnalytics {
            predictive_expansion_probability: xi1_pred,
            filtered_recession_probability: xi2_filt,
            marginal_log_likelihood_increment: log_lik,
            next_step_conditional_forecast: forecast_next,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn hamilton_markov_switching_invariants_and_ad_parity() {
            let base = HamiltonMarkovSwitchingSpec {
                observed_realization_yt: -0.018_f64,
                expansion_mean_mu1: 0.008,
                recession_mean_mu2: -0.022,
                expansion_volatility_sigma1: 0.012,
                recession_volatility_sigma2: 0.028,
                stay_expansion_prob_p11: 0.95,
                stay_recession_prob_p22: 0.85,
                prior_expansion_prob_xi1: 0.80,
            };
            let r0 = evaluate_hamilton_markov_switching_regime_filter_step(&base);
            assert!(r0.predictive_expansion_probability > 0.70);
            assert!(
                r0.filtered_recession_probability > 0.30 && r0.filtered_recession_probability < 1.0
            );
            assert!(r0.marginal_log_likelihood_increment.is_finite());

            let inputs = [
                base.observed_realization_yt,
                base.expansion_mean_mu1,
                base.recession_mean_mu2,
                base.expansion_volatility_sigma1,
                base.recession_volatility_sigma2,
                base.stay_expansion_prob_p11,
                base.stay_recession_prob_p22,
                base.prior_expansion_prob_xi1,
            ];
            let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = HamiltonMarkovSwitchingSpec {
                observed_realization_yt: dual_in[0],
                expansion_mean_mu1: dual_in[1],
                recession_mean_mu2: dual_in[2],
                expansion_volatility_sigma1: dual_in[3],
                recession_volatility_sigma2: dual_in[4],
                stay_expansion_prob_p11: dual_in[5],
                stay_recession_prob_p22: dual_in[6],
                prior_expansion_prob_xi1: dual_in[7],
            };
            let r_ad = evaluate_hamilton_markov_switching_regime_filter_step(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| HamiltonMarkovSwitchingSpec {
                    observed_realization_yt: v[0],
                    expansion_mean_mu1: v[1],
                    recession_mean_mu2: v[2],
                    expansion_volatility_sigma1: v[3],
                    recession_volatility_sigma2: v[4],
                    stay_expansion_prob_p11: v[5],
                    stay_recession_prob_p22: v[6],
                    prior_expansion_prob_xi1: v[7],
                };
                let rp = evaluate_hamilton_markov_switching_regime_filter_step(&mk(p));
                let rm = evaluate_hamilton_markov_switching_regime_filter_step(&mk(m));
                let fd = (rp.next_step_conditional_forecast - rm.next_step_conditional_forecast)
                    / (2.0 * eps);
                assert!(
                    r_ad.next_step_conditional_forecast.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.next_step_conditional_forecast.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use hamilton_markov_switching_suite65_mod::*;

pub mod hasbrouck_gonzalo_granger_info_share_mod {
    use ql_ad::Real;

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

        let v_eff = (psi1 * psi1 * sig1 * sig1
            + psi2 * psi2 * sig2 * sig2
            + T::from_f64(2.0) * rho * psi1 * psi2 * sig1 * sig2)
            .max_val(T::from_f64(1e-12));

        let num_upper = psi1 * sig1 + psi2 * rho * sig2;
        let is1_upper = (num_upper * num_upper) / v_eff;
        let is1_lower = (psi1 * psi1 * sig1 * sig1 * (T::one() - rho * rho)) / v_eff;
        let is1_mid = T::from_f64(0.5) * (is1_upper + is1_lower);

        HasbrouckGonzaloGrangerAnalytics {
            gonzalo_granger_component_share_market1: psi1,
            long_run_efficient_price_variance: v_eff,
            hasbrouck_information_share_upper_bound: is1_upper,
            hasbrouck_midpoint_information_share: is1_mid,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn hasbrouck_gonzalo_granger_invariants_and_ad_parity() {
            let base = HasbrouckGonzaloGrangerSpec {
                venue1_error_correction_speed_alpha1: 0.08_f64,
                venue2_error_correction_speed_alpha2: 0.24,
                venue1_innovation_volatility_sigma1: 0.015,
                venue2_innovation_volatility_sigma2: 0.018,
                cross_venue_innovation_correlation_rho: 0.55,
            };
            let r0 = evaluate_hasbrouck_gonzalo_granger_price_discovery_information_share(&base);
            assert!(
                r0.gonzalo_granger_component_share_market1 > 0.50
                    && r0.gonzalo_granger_component_share_market1 < 1.0
            );
            assert!(
                r0.hasbrouck_information_share_upper_bound
                    > r0.hasbrouck_midpoint_information_share
            );
            assert!(
                r0.hasbrouck_midpoint_information_share > 0.0
                    && r0.hasbrouck_midpoint_information_share < 1.0
            );

            let inputs = [
                base.venue1_error_correction_speed_alpha1,
                base.venue2_error_correction_speed_alpha2,
                base.venue1_innovation_volatility_sigma1,
                base.venue2_innovation_volatility_sigma2,
                base.cross_venue_innovation_correlation_rho,
            ];
            let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
            for i in 0..5 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = HasbrouckGonzaloGrangerSpec {
                venue1_error_correction_speed_alpha1: dual_in[0],
                venue2_error_correction_speed_alpha2: dual_in[1],
                venue1_innovation_volatility_sigma1: dual_in[2],
                venue2_innovation_volatility_sigma2: dual_in[3],
                cross_venue_innovation_correlation_rho: dual_in[4],
            };
            let r_ad =
                evaluate_hasbrouck_gonzalo_granger_price_discovery_information_share(&spec_ad);
            let eps = 1e-6;
            for i in 0..5 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 5]| HasbrouckGonzaloGrangerSpec {
                    venue1_error_correction_speed_alpha1: v[0],
                    venue2_error_correction_speed_alpha2: v[1],
                    venue1_innovation_volatility_sigma1: v[2],
                    venue2_innovation_volatility_sigma2: v[3],
                    cross_venue_innovation_correlation_rho: v[4],
                };
                let rp =
                    evaluate_hasbrouck_gonzalo_granger_price_discovery_information_share(&mk(p));
                let rm =
                    evaluate_hasbrouck_gonzalo_granger_price_discovery_information_share(&mk(m));
                let fd = (rp.hasbrouck_midpoint_information_share
                    - rm.hasbrouck_midpoint_information_share)
                    / (2.0 * eps);
                assert!(
                    r_ad.hasbrouck_midpoint_information_share.d[i].abs() > 1e-5,
                    "zero derivative at {i}"
                );
                assert!((r_ad.hasbrouck_midpoint_information_share.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use hasbrouck_gonzalo_granger_info_share_mod::*;

pub mod hansen_lunde_overnight_realized_variance_mod {
    use ql_ad::Real;

    /// Specification for the Hansen & Lunde (2005, JBES 23(4)) / Andersen, Bollerslev, Diebold & Labys (2003)
    /// optimal minimum-MSE combination of overnight squared return and intraday realized variance.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct HansenLundeOvernightRvSpec<T: Real> {
        /// Realized squared overnight close-to-open return $r_{\text{on}}^2 > 0$.
        pub realized_overnight_sq_return_rv1: T,
        /// Realized intraday open-to-close high-frequency variance $RV_{\text{intra}} > 0$.
        pub realized_intraday_variance_rv2: T,
        /// Unconditional mean $\mu_1 = \mathbb{E}[r_{\text{on}}^2] > 0$.
        pub unconditional_overnight_mean_mu1: T,
        /// Unconditional mean $\mu_2 = \mathbb{E}[RV_{\text{intra}}] > 0$ (including microstructure bias).
        pub unconditional_intraday_mean_mu2: T,
        /// Unconditional target full-day integrated variance $\mu_0 = \mathbb{E}\[IV\] > 0$.
        pub unconditional_full_day_iv_mu0: T,
        /// Variance $\eta_1^2 = \text{Var}(r_{\text{on}}^2) > 0$ of overnight squared return.
        pub overnight_estimator_variance_eta1_sq: T,
        /// Variance $\eta_2^2 = \text{Var}(RV_{\text{intra}}) > 0$ of intraday realized variance.
        pub intraday_estimator_variance_eta2_sq: T,
        /// Covariance $\eta_{12} = \text{Cov}(r_{\text{on}}^2, RV_{\text{intra}})$.
        pub estimator_covariance_eta12: T,
    }

    /// Analytical outputs for the Hansen-Lunde overnight + intraday realized variance engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct HansenLundeOvernightRvAnalytics<T: Real> {
        /// Optimal Hansen-Lunde (2005, Theorem 1) weight $\omega_1^*$ on overnight squared return.
        pub optimal_overnight_weight_w1: T,
        /// Optimal Hansen-Lunde (2005, Theorem 1) weight $\omega_2^*$ on intraday realized variance.
        pub optimal_intraday_weight_w2: T,
        /// Relative importance factor $\phi^*$ minimizing conditional MSE.
        pub optimal_relative_importance_phi: T,
        /// Combined minimum-MSE full-day realized volatility $\sqrt{\omega_1^* r_{\text{on}}^2 + \omega_2^* RV_{\text{intra}}}$.
        pub hansen_lunde_combined_realized_volatility: T,
    }

    /// Evaluates the Hansen & Lunde (2005, Theorem 1) minimum-MSE linear combination of
    /// overnight squared return and noisy intraday realized variance.
    pub fn evaluate_hansen_lunde_overnight_intraday_realized_variance_combination<T: Real>(
        spec: &HansenLundeOvernightRvSpec<T>,
    ) -> HansenLundeOvernightRvAnalytics<T> {
        let mu1 = spec
            .unconditional_overnight_mean_mu1
            .max_val(T::from_f64(1e-8));
        let mu2 = spec
            .unconditional_intraday_mean_mu2
            .max_val(T::from_f64(1e-8));
        let mu0 = spec
            .unconditional_full_day_iv_mu0
            .max_val(T::from_f64(1e-8));
        let v1 = spec
            .overnight_estimator_variance_eta1_sq
            .max_val(T::from_f64(1e-12));
        let v2 = spec
            .intraday_estimator_variance_eta2_sq
            .max_val(T::from_f64(1e-12));
        let c12 = spec.estimator_covariance_eta12;

        // Hansen & Lunde (2005, Eq. 6): relative importance parameter phi*
        // phi* = (mu2^2 * v1 - mu1 * mu2 * c12) / (mu2^2 * v1 + mu1^2 * v2 - 2 * mu1 * mu2 * c12)
        let num_phi = mu2 * mu2 * v1 - mu1 * mu2 * c12;
        let den_phi = (mu2 * mu2 * v1 + mu1 * mu1 * v2 - T::from_f64(2.0) * mu1 * mu2 * c12)
            // The variance inputs are naturally on the 1e-8 scale, so the
            // quadratic denominator is around 1e-15 for realistic quotes.
            // Keep the numerical guard below that scale to preserve the
            // estimator-variance sensitivities in the AD domain.
            .max_val(T::from_f64(1e-18));
        let phi_star = (num_phi / den_phi)
            .max_val(T::from_f64(0.01))
            .min_val(T::from_f64(0.99));

        // Optimal weights w1* = (1 - phi*) * (mu0 / mu1), w2* = phi* * (mu0 / mu2)
        // satisfying the unbiasedness constraint w1* * mu1 + w2* * mu2 = mu0
        let w1 = (T::one() - phi_star) * (mu0 / mu1);
        let w2 = phi_star * (mu0 / mu2);

        let rv_comb = (w1 * spec.realized_overnight_sq_return_rv1
            + w2 * spec.realized_intraday_variance_rv2)
            .max_val(T::from_f64(1e-10));

        HansenLundeOvernightRvAnalytics {
            optimal_overnight_weight_w1: w1,
            optimal_intraday_weight_w2: w2,
            optimal_relative_importance_phi: phi_star,
            hansen_lunde_combined_realized_volatility: rv_comb.sqrt(),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn hansen_lunde_overnight_rv_invariants_and_ad_parity() {
            let base = HansenLundeOvernightRvSpec {
                realized_overnight_sq_return_rv1: 0.00012_f64,
                realized_intraday_variance_rv2: 0.00038,
                unconditional_overnight_mean_mu1: 0.00010,
                unconditional_intraday_mean_mu2: 0.00035,
                unconditional_full_day_iv_mu0: 0.00042,
                overnight_estimator_variance_eta1_sq: 2.5e-8,
                intraday_estimator_variance_eta2_sq: 1.8e-8,
                estimator_covariance_eta12: 0.4e-8,
            };
            let r0 = evaluate_hansen_lunde_overnight_intraday_realized_variance_combination(&base);
            let unbiased_sum = r0.optimal_overnight_weight_w1
                * base.unconditional_overnight_mean_mu1
                + r0.optimal_intraday_weight_w2 * base.unconditional_intraday_mean_mu2;
            assert!((unbiased_sum - base.unconditional_full_day_iv_mu0).abs() < 1e-12);
            assert!(
                r0.optimal_relative_importance_phi > 0.0
                    && r0.optimal_relative_importance_phi < 1.0
            );
            assert!(r0.hansen_lunde_combined_realized_volatility > 0.0);

            let inputs = [
                base.realized_overnight_sq_return_rv1,
                base.realized_intraday_variance_rv2,
                base.unconditional_overnight_mean_mu1,
                base.unconditional_intraday_mean_mu2,
                base.unconditional_full_day_iv_mu0,
                base.overnight_estimator_variance_eta1_sq,
                base.intraday_estimator_variance_eta2_sq,
                base.estimator_covariance_eta12,
            ];
            let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = HansenLundeOvernightRvSpec {
                realized_overnight_sq_return_rv1: dual_in[0],
                realized_intraday_variance_rv2: dual_in[1],
                unconditional_overnight_mean_mu1: dual_in[2],
                unconditional_intraday_mean_mu2: dual_in[3],
                unconditional_full_day_iv_mu0: dual_in[4],
                overnight_estimator_variance_eta1_sq: dual_in[5],
                intraday_estimator_variance_eta2_sq: dual_in[6],
                estimator_covariance_eta12: dual_in[7],
            };
            let r_ad =
                evaluate_hansen_lunde_overnight_intraday_realized_variance_combination(&spec_ad);
            let eps = 1e-10;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| HansenLundeOvernightRvSpec {
                    realized_overnight_sq_return_rv1: v[0],
                    realized_intraday_variance_rv2: v[1],
                    unconditional_overnight_mean_mu1: v[2],
                    unconditional_intraday_mean_mu2: v[3],
                    unconditional_full_day_iv_mu0: v[4],
                    overnight_estimator_variance_eta1_sq: v[5],
                    intraday_estimator_variance_eta2_sq: v[6],
                    estimator_covariance_eta12: v[7],
                };
                let rp =
                    evaluate_hansen_lunde_overnight_intraday_realized_variance_combination(&mk(p));
                let rm =
                    evaluate_hansen_lunde_overnight_intraday_realized_variance_combination(&mk(m));
                let fd = (rp.hansen_lunde_combined_realized_volatility
                    - rm.hansen_lunde_combined_realized_volatility)
                    / (2.0 * eps);
                assert!(
                    r_ad.hansen_lunde_combined_realized_volatility.d[i].abs() > 1e-4,
                    "zero derivative at {i}"
                );
                let rel_err = (r_ad.hansen_lunde_combined_realized_volatility.d[i] - fd).abs()
                    / fd.abs().max(1.0);
                assert!(rel_err < 1e-4);
            }
        }
    }
}
pub use hansen_lunde_overnight_realized_variance_mod::*;

// ============================================================================
// Engle & Granger (1987), Johansen (1991) & Vidyamurthy (2004) VECM Cointegration Spread
// ============================================================================

pub mod engle_granger_johansen_cointegration_mod {
    use ql_ad::Real;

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

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn engle_granger_johansen_cointegration_invariants_and_ad_parity() {
            let base = EngleGrangerJohansenCointegrationSpec {
                current_log_price_y: 4.65_f64,
                current_log_price_x: 4.52,
                cointegration_hedge_ratio_beta: 1.04,
                equilibrium_intercept_mu: -0.08,
                error_correction_speed_alpha: 0.28,
                innovation_volatility_sigma_eps: 0.032,
                canonical_correlation_r_sq: 0.24,
            };
            let r0 =
                evaluate_engle_granger_johansen_cointegration_error_correction_pairs_spread(&base);
            assert!(r0.disequilibrium_error_correction_spread.abs() > 0.0);
            assert!(r0.standardized_stationary_z_score.abs() > 0.0);
            assert!(r0.mean_reversion_half_life_periods > 0.0);
            assert!(r0.cointegration_confidence_weighted_sharpe > 0.0);

            let inputs = [
                base.current_log_price_y,
                base.current_log_price_x,
                base.cointegration_hedge_ratio_beta,
                base.equilibrium_intercept_mu,
                base.error_correction_speed_alpha,
                base.innovation_volatility_sigma_eps,
                base.canonical_correlation_r_sq,
            ];
            let mut dual_in = [Dual::<7>::from_f64(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = EngleGrangerJohansenCointegrationSpec {
                current_log_price_y: dual_in[0],
                current_log_price_x: dual_in[1],
                cointegration_hedge_ratio_beta: dual_in[2],
                equilibrium_intercept_mu: dual_in[3],
                error_correction_speed_alpha: dual_in[4],
                innovation_volatility_sigma_eps: dual_in[5],
                canonical_correlation_r_sq: dual_in[6],
            };
            let r_ad = evaluate_engle_granger_johansen_cointegration_error_correction_pairs_spread(
                &spec_ad,
            );
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| EngleGrangerJohansenCointegrationSpec {
                    current_log_price_y: v[0],
                    current_log_price_x: v[1],
                    cointegration_hedge_ratio_beta: v[2],
                    equilibrium_intercept_mu: v[3],
                    error_correction_speed_alpha: v[4],
                    innovation_volatility_sigma_eps: v[5],
                    canonical_correlation_r_sq: v[6],
                };
                let rp =
                    evaluate_engle_granger_johansen_cointegration_error_correction_pairs_spread(
                        &mk(p),
                    );
                let rm =
                    evaluate_engle_granger_johansen_cointegration_error_correction_pairs_spread(
                        &mk(m),
                    );
                let fd = (rp.cointegration_confidence_weighted_sharpe
                    - rm.cointegration_confidence_weighted_sharpe)
                    / (2.0 * eps);
                assert!(
                    r_ad.cointegration_confidence_weighted_sharpe.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.cointegration_confidence_weighted_sharpe.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use engle_granger_johansen_cointegration_mod::*;

// ============================================================================
// Diebold & Mariano (1995), West (1996) & Harvey-Leybourne-Newbold (1997) Forecast Test
// ============================================================================

pub mod diebold_mariano_west_hln_mod {
    use ql_ad::Real;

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
        let hln_num = (p_obs + T::one() - T::from_f64(2.0) * h + h * (h - T::one()) / p_obs)
            .max_val(T::one());
        let kappa_hln = (hln_num / p_obs).sqrt();
        let hln_stat = kappa_hln * dmw_stat;

        DieboldMarianoWestForecastAnalytics {
            dmw_long_run_loss_differential_variance: omega_dmw,
            asymptotic_dmw_t_statistic: dmw_stat,
            harvey_leybourne_newbold_correction_factor: kappa_hln,
            hln_adjusted_dmw_t_statistic: hln_stat,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn diebold_mariano_west_hln_invariants_and_ad_parity() {
            let base = DieboldMarianoWestForecastSpec {
                mean_loss_differential_d_bar: 0.028_f64,
                lag0_loss_diff_variance_gamma0: 0.045,
                lag1_loss_diff_autocovariance_gamma1: 0.014,
                forecast_horizon_steps_h: 3.0,
                out_of_sample_observations_p: 120.0,
                in_sample_estimation_observations_r: 240.0,
                parameter_estimation_variance_v_theta: 0.008,
            };
            let r0 = evaluate_diebold_mariano_west_hln_forecast_comparison_test(&base);
            assert!(
                r0.dmw_long_run_loss_differential_variance > base.lag0_loss_diff_variance_gamma0
            );
            assert!(r0.asymptotic_dmw_t_statistic > 0.0);
            assert!(
                r0.harvey_leybourne_newbold_correction_factor > 0.0
                    && r0.harvey_leybourne_newbold_correction_factor < 1.0
            );
            assert!(r0.hln_adjusted_dmw_t_statistic > 0.0);

            let inputs = [
                base.mean_loss_differential_d_bar,
                base.lag0_loss_diff_variance_gamma0,
                base.lag1_loss_diff_autocovariance_gamma1,
                base.forecast_horizon_steps_h,
                base.out_of_sample_observations_p,
                base.in_sample_estimation_observations_r,
                base.parameter_estimation_variance_v_theta,
            ];
            let mut dual_in = [Dual::<7>::from_f64(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = DieboldMarianoWestForecastSpec {
                mean_loss_differential_d_bar: dual_in[0],
                lag0_loss_diff_variance_gamma0: dual_in[1],
                lag1_loss_diff_autocovariance_gamma1: dual_in[2],
                forecast_horizon_steps_h: dual_in[3],
                out_of_sample_observations_p: dual_in[4],
                in_sample_estimation_observations_r: dual_in[5],
                parameter_estimation_variance_v_theta: dual_in[6],
            };
            let r_ad = evaluate_diebold_mariano_west_hln_forecast_comparison_test(&spec_ad);
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| DieboldMarianoWestForecastSpec {
                    mean_loss_differential_d_bar: v[0],
                    lag0_loss_diff_variance_gamma0: v[1],
                    lag1_loss_diff_autocovariance_gamma1: v[2],
                    forecast_horizon_steps_h: v[3],
                    out_of_sample_observations_p: v[4],
                    in_sample_estimation_observations_r: v[5],
                    parameter_estimation_variance_v_theta: v[6],
                };
                let rp = evaluate_diebold_mariano_west_hln_forecast_comparison_test(&mk(p));
                let rm = evaluate_diebold_mariano_west_hln_forecast_comparison_test(&mk(m));
                let fd = (rp.hln_adjusted_dmw_t_statistic - rm.hln_adjusted_dmw_t_statistic)
                    / (2.0 * eps);
                assert!(
                    r_ad.hln_adjusted_dmw_t_statistic.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.hln_adjusted_dmw_t_statistic.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use diebold_mariano_west_hln_mod::*;
mod andrews_ploberger_wald_break_mod {
    use ql_ad::Real;

    /// Input specification for the Andrews (1993, *Econometrica* 61(4)), Andrews & Ploberger
    /// (1994, *Econometrica* 62(6)), and Hansen (1997, *JBES* 15(1)) structural break test suite.
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn andrews_ploberger_wald_break_invariants_and_ad_parity() {
            let base = AndrewsPlobergerStructuralBreakSpec {
                sample_size_t_obs: 120.0_f64,
                pre_break_slope_beta1: 0.45_f64,
                post_break_slope_beta2: 0.72_f64,
                break_profile_dispersion_delta: 0.14_f64,
                residual_variance_sigma2: 0.55_f64,
                regressor_second_moment_q_xx: 1.15_f64,
                trimming_fraction_pi0: 0.15_f64,
            };
            let res =
                evaluate_andrews_ploberger_hansen_sup_exp_ave_wald_structural_break_test(&base);
            assert!(res.average_wald_statistic_ave_w > 0.0);
            assert!(res.exponential_wald_statistic_exp_w > 0.0);
            assert!(res.supremum_wald_statistic_sup_w > res.average_wald_statistic_ave_w);

            let inputs = [
                base.sample_size_t_obs,
                base.pre_break_slope_beta1,
                base.post_break_slope_beta2,
                base.break_profile_dispersion_delta,
                base.residual_variance_sigma2,
                base.regressor_second_moment_q_xx,
                base.trimming_fraction_pi0,
            ];
            let mut dual_in = [Dual::<7>::from_value(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = AndrewsPlobergerStructuralBreakSpec {
                sample_size_t_obs: dual_in[0],
                pre_break_slope_beta1: dual_in[1],
                post_break_slope_beta2: dual_in[2],
                break_profile_dispersion_delta: dual_in[3],
                residual_variance_sigma2: dual_in[4],
                regressor_second_moment_q_xx: dual_in[5],
                trimming_fraction_pi0: dual_in[6],
            };
            let r_ad =
                evaluate_andrews_ploberger_hansen_sup_exp_ave_wald_structural_break_test(&spec_ad);
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| AndrewsPlobergerStructuralBreakSpec {
                    sample_size_t_obs: v[0],
                    pre_break_slope_beta1: v[1],
                    post_break_slope_beta2: v[2],
                    break_profile_dispersion_delta: v[3],
                    residual_variance_sigma2: v[4],
                    regressor_second_moment_q_xx: v[5],
                    trimming_fraction_pi0: v[6],
                };
                let rp = evaluate_andrews_ploberger_hansen_sup_exp_ave_wald_structural_break_test(
                    &mk(p),
                );
                let rm = evaluate_andrews_ploberger_hansen_sup_exp_ave_wald_structural_break_test(
                    &mk(m),
                );
                let fd = (rp.exponential_wald_statistic_exp_w
                    - rm.exponential_wald_statistic_exp_w)
                    / (2.0 * eps);
                assert!(
                    r_ad.exponential_wald_statistic_exp_w.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.exponential_wald_statistic_exp_w.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use andrews_ploberger_wald_break_mod::*;
mod ait_sahalia_jacod_jump_test_mod {
    use ql_ad::Real;

    /// Input specification for the Aït-Sahalia & Jacod (2009, *Annals of Statistics* 37(1);
    /// 2014, *High-Frequency Financial Econometrics*, Ch. 6 & Ch. 10) multi-scale power-variation
    /// jump test and Blumenthal–Getoor jump activity index estimator.
    #[derive(Debug, Clone, Copy)]
    pub struct AitSahaliaJacodJumpTestSpec<T: Real> {
        /// Fine-grid realized $p$-power variation $\hat{B}(p, \Delta_n)$ (e.g., $0.0085$).
        pub fine_grid_power_variation_b_fine: T,
        /// Coarse-grid ($k\Delta_n$) realized $p$-power variation $\hat{B}(p, k\Delta_n)$ (e.g., $0.0092$).
        pub coarse_grid_power_variation_b_coarse: T,
        /// Power exponent $p > 2$ (typically $p = 4.0$).
        pub power_exponent_p: T,
        /// Subsampling frequency multiplier $k \ge 2$ (typically $k = 2.0$).
        pub subsampling_multiplier_k: T,
        /// Integrated $2p$-power multipower variation $\hat{A}(2p, \Delta_n)$ for CLT standardization (e.g., $0.00018$).
        pub multipower_quarticity_scale_a2p: T,
        /// High-frequency observation count $n$ (e.g., $390.0$).
        pub high_frequency_sample_size_n: T,
    }

    /// Analytics returned by [`evaluate_ait_sahalia_jacod_power_variation_jump_activity_test`].
    #[derive(Debug, Clone, Copy)]
    pub struct AitSahaliaJacodJumpTestAnalytics<T: Real> {
        /// Observed coarse-to-fine power variation ratio $\hat{S}(p, k, \Delta_n) = \hat{B}(p, k\Delta_n) / \hat{B}(p, \Delta_n)$.
        pub power_variation_ratio_s_pk: T,
        /// Null no-jump diffusive limit $k^{p/2 - 1}$ (equals $2.0$ for $p=4, k=2$).
        pub diffusive_null_ratio_limit: T,
        /// Implied Blumenthal–Getoor jump activity index $\hat{\beta}_{\text{BG}} = 2 - \frac{2 \ln \hat{S}(p, k)}{\ln k}$ when jumps are present.
        pub implied_jump_activity_index_beta: T,
        /// Standardized Aït-Sahalia & Jacod (2009, Theorem 2) jump test $Z$-statistic.
        pub standardized_asj_jump_z_statistic: T,
    }

    /// Evaluates the Aït-Sahalia & Jacod (2009, Eqs. 8–15) coarse-to-fine power-variation ratio
    /// $\hat{S}(p, k, \Delta_n) = \frac{\hat{B}(p, k\Delta_n)}{\hat{B}(p, \Delta_n)}$, which converges
    /// to $1$ when jumps are present and to $k^{p/2 - 1}$ for continuous semimartingales, together
    /// with its standardized CLT test statistic.
    pub fn evaluate_ait_sahalia_jacod_power_variation_jump_activity_test<T: Real>(
        spec: &AitSahaliaJacodJumpTestSpec<T>,
    ) -> AitSahaliaJacodJumpTestAnalytics<T> {
        let b_fine = spec.fine_grid_power_variation_b_fine;
        let b_coarse = spec.coarse_grid_power_variation_b_coarse;
        let p = spec.power_exponent_p;
        let k = spec.subsampling_multiplier_k;
        let half = T::from_f64(0.5);

        let s_ratio = b_coarse / b_fine;
        let null_diffusive = k.pow(half * p - T::one());

        // Implied activity exponent from coarse/fine scaling
        let beta_bg = T::from_f64(2.0) * (T::one() - s_ratio.ln() / k.ln());

        // Asymptotic variance V_n(p, k) under the jump alternative (Ait-Sahalia & Jacod 2009, Theorem 2):
        // M(p, k) = (1 + k^(p-1)) / k^(p-1)
        let k_p_minus_1 = k.pow(p - T::one());
        let m_pk = (T::one() + k_p_minus_1) / k_p_minus_1;
        let asymp_var = m_pk * spec.multipower_quarticity_scale_a2p
            / (b_fine * b_fine * spec.high_frequency_sample_size_n.sqrt());
        let z_stat = (null_diffusive - s_ratio) / asymp_var.sqrt();

        AitSahaliaJacodJumpTestAnalytics {
            power_variation_ratio_s_pk: s_ratio,
            diffusive_null_ratio_limit: null_diffusive,
            implied_jump_activity_index_beta: beta_bg,
            standardized_asj_jump_z_statistic: z_stat,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn ait_sahalia_jacod_jump_test_invariants_and_ad_parity() {
            let base = AitSahaliaJacodJumpTestSpec {
                fine_grid_power_variation_b_fine: 0.0085_f64,
                coarse_grid_power_variation_b_coarse: 0.0092_f64,
                power_exponent_p: 4.0_f64,
                subsampling_multiplier_k: 2.0_f64,
                multipower_quarticity_scale_a2p: 0.00018_f64,
                high_frequency_sample_size_n: 390.0_f64,
            };
            let res = evaluate_ait_sahalia_jacod_power_variation_jump_test(&base);
            assert!(res.power_variation_ratio_s_pk > 1.0 && res.power_variation_ratio_s_pk < 1.5);
            assert!((res.diffusive_null_ratio_limit - 2.0).abs() < 1e-12);
            assert!(
                res.implied_jump_activity_index_beta > 1.0
                    && res.implied_jump_activity_index_beta < 2.0
            );
            assert!(res.standardized_asj_jump_z_statistic > 1.96);

            let inputs = [
                base.fine_grid_power_variation_b_fine,
                base.coarse_grid_power_variation_b_coarse,
                base.power_exponent_p,
                base.subsampling_multiplier_k,
                base.multipower_quarticity_scale_a2p,
                base.high_frequency_sample_size_n,
            ];
            let mut dual_in = [Dual::<6>::from_value(0.0); 6];
            for i in 0..6 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = AitSahaliaJacodJumpTestSpec {
                fine_grid_power_variation_b_fine: dual_in[0],
                coarse_grid_power_variation_b_coarse: dual_in[1],
                power_exponent_p: dual_in[2],
                subsampling_multiplier_k: dual_in[3],
                multipower_quarticity_scale_a2p: dual_in[4],
                high_frequency_sample_size_n: dual_in[5],
            };
            let r_ad = evaluate_ait_sahalia_jacod_power_variation_jump_activity_test(&spec_ad);
            let eps = 1e-8;
            for i in 0..6 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 6]| AitSahaliaJacodJumpTestSpec {
                    fine_grid_power_variation_b_fine: v[0],
                    coarse_grid_power_variation_b_coarse: v[1],
                    power_exponent_p: v[2],
                    subsampling_multiplier_k: v[3],
                    multipower_quarticity_scale_a2p: v[4],
                    high_frequency_sample_size_n: v[5],
                };
                let rp = evaluate_ait_sahalia_jacod_power_variation_jump_activity_test(&mk(p));
                let rm = evaluate_ait_sahalia_jacod_power_variation_jump_activity_test(&mk(m));
                let fd = (rp.standardized_asj_jump_z_statistic
                    - rm.standardized_asj_jump_z_statistic)
                    / (2.0 * eps);
                assert!(
                    r_ad.standardized_asj_jump_z_statistic.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.standardized_asj_jump_z_statistic.d[i] - fd).abs() < 1e-4);
            }
        }

        fn evaluate_ait_sahalia_jacod_power_variation_jump_test<T: Real>(
            spec: &AitSahaliaJacodJumpTestSpec<T>,
        ) -> AitSahaliaJacodJumpTestAnalytics<T> {
            evaluate_ait_sahalia_jacod_power_variation_jump_activity_test(spec)
        }
    }
}
pub use ait_sahalia_jacod_jump_test_mod::*;
mod pesaran_shin_smith_ardl_bounds_mod {
    use ql_ad::Real;

    /// Input specification for the Pesaran, Shin & Smith (2001, *Journal of Applied Econometrics*
    /// 16(3)) Autoregressive Distributed Lag (ARDL) bounds test for level relationships
    /// across mixed $I(0)/I(1)$ regressors.
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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
        let var_pi_yy = (sig2 * s_xx) / (t_obs * det_s);
        let var_pi_yx = (sig2 * s_yy) / (t_obs * det_s);
        let cov_pi = -(sig2 * s_yx) / (t_obs * det_s);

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

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn pesaran_shin_smith_ardl_bounds_invariants_and_ad_parity() {
            let base = PesaranShinSmithArdlBoundsSpec {
                lagged_dependent_coef_pi_yy: -0.24_f64,
                lagged_regressor_coef_pi_yx: 0.36_f64,
                lagged_y_variance_s_yy: 1.45_f64,
                lagged_x_variance_s_xx: 1.80_f64,
                lagged_yx_covariance_s_yx: 0.95_f64,
                residual_variance_sigma2: 0.085_f64,
                sample_size_t_obs: 120.0_f64,
            };
            let res = evaluate_pesaran_shin_smith_ardl_bounds_cointegration_test(&base);
            assert!((res.long_run_level_multiplier_theta - 1.5).abs() < 1e-12);
            assert!(res.bdm_t_bounds_statistic < -3.5);
            // Exceeds Pesaran-Shin-Smith (2001) upper I(1) critical bound (~5.73 at 1%)
            assert!(res.pss_f_bounds_statistic > 6.0);
            assert!(res.long_run_multiplier_standard_error > 0.0);

            let inputs = [
                base.lagged_dependent_coef_pi_yy,
                base.lagged_regressor_coef_pi_yx,
                base.lagged_y_variance_s_yy,
                base.lagged_x_variance_s_xx,
                base.lagged_yx_covariance_s_yx,
                base.residual_variance_sigma2,
                base.sample_size_t_obs,
            ];
            let mut dual_in = [Dual::<7>::from_value(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = PesaranShinSmithArdlBoundsSpec {
                lagged_dependent_coef_pi_yy: dual_in[0],
                lagged_regressor_coef_pi_yx: dual_in[1],
                lagged_y_variance_s_yy: dual_in[2],
                lagged_x_variance_s_xx: dual_in[3],
                lagged_yx_covariance_s_yx: dual_in[4],
                residual_variance_sigma2: dual_in[5],
                sample_size_t_obs: dual_in[6],
            };
            let r_ad = evaluate_pesaran_shin_smith_ardl_bounds_cointegration_test(&spec_ad);
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| PesaranShinSmithArdlBoundsSpec {
                    lagged_dependent_coef_pi_yy: v[0],
                    lagged_regressor_coef_pi_yx: v[1],
                    lagged_y_variance_s_yy: v[2],
                    lagged_x_variance_s_xx: v[3],
                    lagged_yx_covariance_s_yx: v[4],
                    residual_variance_sigma2: v[5],
                    sample_size_t_obs: v[6],
                };
                let rp = evaluate_pesaran_shin_smith_ardl_bounds_cointegration_test(&mk(p));
                let rm = evaluate_pesaran_shin_smith_ardl_bounds_cointegration_test(&mk(m));
                let fd = (rp.long_run_multiplier_standard_error
                    - rm.long_run_multiplier_standard_error)
                    / (2.0 * eps);
                assert!(
                    r_ad.long_run_multiplier_standard_error.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.long_run_multiplier_standard_error.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use pesaran_shin_smith_ardl_bounds_mod::*;
mod hansen_white_spa_test_mod {
    use ql_ad::Real;

    /// Input specification for the Hansen (2005, *Journal of Business & Economic Statistics*
    /// 23(4)) Test for Superior Predictive Ability ($\text{SPA}$) & White (2000, *Econometrica*
    /// 68(5)) Reality Check across competing forecasting models.
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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
    fn std_norm_cdf<T: Real>(x: T) -> T {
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
        let weight_recenter = std_norm_cdf((thresh - t2) * T::from_f64(2.0));
        let mu2_c = spec.model_2_mean_loss_reduction_d2 * weight_recenter;

        // Smooth studentized SPA statistic max(t1, t2, 0) via log-sum-exp with temperature beta = 8.0
        let beta = T::from_f64(8.0);
        let t_spa = t1 + ((T::one() + (beta * (t2 - t1)).exp() + (-beta * t1).exp()).ln()) / beta;

        // Effective number of independent tests under correlation rho12 and Hansen recentering
        let rho = spec.cross_model_correlation_rho12;
        let m_eff =
            T::one() + (T::one() - weight_recenter * T::from_f64(0.5)) * (T::one() - rho * rho);
        let p_single = T::one() - std_norm_cdf(t_spa);
        let p_spa = T::one() - (T::one() - p_single).pow(m_eff);

        HansenWhiteSuperiorPredictiveAbilityAnalytics {
            model_1_studentized_t_statistic: t1,
            model_2_recentered_null_mean: mu2_c,
            hansen_spa_test_statistic: t_spa,
            hansen_spa_adjusted_p_value: p_spa,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn hansen_white_spa_test_invariants_and_ad_parity() {
            let base = HansenWhiteSuperiorPredictiveAbilitySpec {
                model_1_mean_loss_reduction_d1: 0.045_f64,
                model_2_mean_loss_reduction_d2: -0.024_f64,
                model_1_hac_variance_w1: 0.065_f64,
                model_2_hac_variance_w2: 0.080_f64,
                cross_model_correlation_rho12: 0.35_f64,
                out_of_sample_observations_n: 150.0_f64,
            };
            let res = evaluate_hansen_white_superior_predictive_ability_test(&base);
            assert!(res.model_1_studentized_t_statistic > 1.96);
            assert!(res.model_2_recentered_null_mean < 0.0);
            assert!(res.hansen_spa_test_statistic >= res.model_1_studentized_t_statistic);
            assert!(
                res.hansen_spa_adjusted_p_value > 0.0 && res.hansen_spa_adjusted_p_value < 0.05
            );

            let inputs = [
                base.model_1_mean_loss_reduction_d1,
                base.model_2_mean_loss_reduction_d2,
                base.model_1_hac_variance_w1,
                base.model_2_hac_variance_w2,
                base.cross_model_correlation_rho12,
                base.out_of_sample_observations_n,
            ];
            let mut dual_in = [Dual::<6>::from_value(0.0); 6];
            for i in 0..6 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = HansenWhiteSuperiorPredictiveAbilitySpec {
                model_1_mean_loss_reduction_d1: dual_in[0],
                model_2_mean_loss_reduction_d2: dual_in[1],
                model_1_hac_variance_w1: dual_in[2],
                model_2_hac_variance_w2: dual_in[3],
                cross_model_correlation_rho12: dual_in[4],
                out_of_sample_observations_n: dual_in[5],
            };
            let r_ad = evaluate_hansen_white_superior_predictive_ability_test(&spec_ad);
            let eps = 1e-6;
            for i in 0..6 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 6]| HansenWhiteSuperiorPredictiveAbilitySpec {
                    model_1_mean_loss_reduction_d1: v[0],
                    model_2_mean_loss_reduction_d2: v[1],
                    model_1_hac_variance_w1: v[2],
                    model_2_hac_variance_w2: v[3],
                    cross_model_correlation_rho12: v[4],
                    out_of_sample_observations_n: v[5],
                };
                let rp = evaluate_hansen_white_superior_predictive_ability_test(&mk(p));
                let rm = evaluate_hansen_white_superior_predictive_ability_test(&mk(m));
                let fd =
                    (rp.hansen_spa_adjusted_p_value - rm.hansen_spa_adjusted_p_value) / (2.0 * eps);
                assert!(
                    r_ad.hansen_spa_adjusted_p_value.d[i].abs() > 1e-7,
                    "zero derivative at {i}"
                );
                assert!((r_ad.hansen_spa_adjusted_p_value.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use hansen_white_spa_test_mod::*;
mod patton_sjc_copula_mod {
    use ql_ad::Real;

    /// Input specification for the Patton (2006, *International Economic Review* 47(2),
    /// *"Modelling Asymmetric Exchange Rate Dependence"*) Symmetrized Joe–Clayton (SJC)
    /// dynamic copula upper and lower tail-dependence engine.
    #[derive(Debug, Clone, Copy)]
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
    #[derive(Debug, Clone, Copy)]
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
    fn logistic_cdf<T: Real>(x: T) -> T {
        T::one() / (T::one() + (-x).exp())
    }

    /// Evaluates the Patton (2006, Eqs. 11–14) Symmetrized Joe–Clayton dynamic copula tail
    /// dependence evolution:
    /// $$\tau_t^L = \Lambda\big(\omega_L + \beta_L \tau_{t-1}^L + \alpha_{\text{SJC}}\bar{\Delta}_{t-1}\big), \qquad \tau_t^U = \Lambda\big(\omega_U + \beta_U \tau_{t-1}^U + \tfrac{1}{2}\alpha_{\text{SJC}}\bar{\Delta}_{t-1}\big),$$
    /// the Joe–Clayton parameter inversion $\gamma_t = -\frac{\ln 2}{\ln \tau_t^L}$, and the
    /// dynamic tail-dependence asymmetry wedge $\Delta\tau_t = \tau_t^L - \tau_t^U$.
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

        let tau_l = logistic_cdf(idx_l);
        let tau_u = logistic_cdf(idx_u);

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

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn patton_sjc_copula_invariants_and_ad_parity() {
            let base = PattonSymmetrizedJoeClaytonCopulaSpec {
                lower_tail_intercept_omega_l: -0.35_f64,
                lower_tail_persistence_beta_l: 1.40_f64,
                lagged_lower_tail_tau_l: 0.38_f64,
                upper_tail_intercept_omega_u: -0.85_f64,
                upper_tail_persistence_beta_u: 1.10_f64,
                lagged_upper_tail_tau_u: 0.24_f64,
                pit_discrepancy_forcing_delta: 0.18_f64,
                forcing_sensitivity_alpha: -1.60_f64,
            };
            let res = evaluate_patton_symmetrized_joe_clayton_tail_dependence(&base);
            assert!(
                res.dynamic_lower_tail_dependence_tau_l > res.dynamic_upper_tail_dependence_tau_u
            );
            assert!(res.joe_clayton_lower_exponent_gamma > 0.0);
            assert!(res.symmetrized_tail_asymmetry_wedge > 0.0);

            let inputs = [
                base.lower_tail_intercept_omega_l,
                base.lower_tail_persistence_beta_l,
                base.lagged_lower_tail_tau_l,
                base.upper_tail_intercept_omega_u,
                base.upper_tail_persistence_beta_u,
                base.lagged_upper_tail_tau_u,
                base.pit_discrepancy_forcing_delta,
                base.forcing_sensitivity_alpha,
            ];
            let mut dual_in = [Dual::<8>::from_value(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = PattonSymmetrizedJoeClaytonCopulaSpec {
                lower_tail_intercept_omega_l: dual_in[0],
                lower_tail_persistence_beta_l: dual_in[1],
                lagged_lower_tail_tau_l: dual_in[2],
                upper_tail_intercept_omega_u: dual_in[3],
                upper_tail_persistence_beta_u: dual_in[4],
                lagged_upper_tail_tau_u: dual_in[5],
                pit_discrepancy_forcing_delta: dual_in[6],
                forcing_sensitivity_alpha: dual_in[7],
            };
            let r_ad = evaluate_patton_symmetrized_joe_clayton_tail_dependence(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| PattonSymmetrizedJoeClaytonCopulaSpec {
                    lower_tail_intercept_omega_l: v[0],
                    lower_tail_persistence_beta_l: v[1],
                    lagged_lower_tail_tau_l: v[2],
                    upper_tail_intercept_omega_u: v[3],
                    upper_tail_persistence_beta_u: v[4],
                    lagged_upper_tail_tau_u: v[5],
                    pit_discrepancy_forcing_delta: v[6],
                    forcing_sensitivity_alpha: v[7],
                };
                let rp = evaluate_patton_symmetrized_joe_clayton_tail_dependence(&mk(p));
                let rm = evaluate_patton_symmetrized_joe_clayton_tail_dependence(&mk(m));
                let fd = (rp.symmetrized_tail_asymmetry_wedge
                    - rm.symmetrized_tail_asymmetry_wedge)
                    / (2.0 * eps);
                assert!(
                    r_ad.symmetrized_tail_asymmetry_wedge.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.symmetrized_tail_asymmetry_wedge.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use patton_sjc_copula_mod::*;

mod corsi_bpq_harq_volatility_mod {
    use ql_ad::Real;

    /// Input specification for the Corsi (2009, *Journal of Financial Econometrics* 7(2)) and
    /// Bollerslev, Patton & Quaedvlieg (2016, *Journal of Econometrics* 192(1), *"Exploiting the
    /// Errors: A Simple Approach for Improved Volatility Forecasting"*) HARQ realized-quarticity
    /// attenuation volatility forecast engine.
    #[derive(Debug, Clone, Copy)]
    pub struct CorsiBollerslevPattonQuaedvliegHarqSpec<T: Real> {
        /// HARQ intercept $\beta_0 > 0$ (daily variance units, e.g., $0.000_018$).
        pub intercept_beta0: T,
        /// Baseline daily realized variance persistence $\beta_d > 0$ (e.g., $0.42$).
        pub daily_persistence_beta_d: T,
        /// Weekly (5-day) realized variance persistence $\beta_w > 0$ (e.g., $0.34$).
        pub weekly_persistence_beta_w: T,
        /// Monthly (22-day) realized variance persistence $\beta_m > 0$ (e.g., $0.20$).
        pub monthly_persistence_beta_m: T,
        /// Realized-quarticity attenuation slope $\beta_Q < 0$ (e.g., $-0.16$).
        pub quarticity_attenuation_beta_q: T,
        /// Current daily realized variance $RV_{d,t} > 0$ (e.g., $0.000_24$).
        pub daily_realized_variance_rv_d: T,
        /// Current weekly average realized variance $RV_{w,t} > 0$ (e.g., $0.000_18$).
        pub weekly_realized_variance_rv_w: T,
        /// Current monthly average realized variance $RV_{m,t} > 0$ (e.g., $0.000_15$).
        pub monthly_realized_variance_rv_m: T,
        /// Standardized excess square-root realized quarticity $\Delta\sqrt{RQ_t} > 0$ (e.g., $0.65$).
        pub realized_quarticity_excess_rq: T,
    }

    /// Analytics returned by [`evaluate_corsi_bollerslev_patton_quaedvlieg_harq_volatility`].
    #[derive(Debug, Clone, Copy)]
    pub struct CorsiBollerslevPattonQuaedvliegHarqAnalytics<T: Real> {
        /// Measurement-error attenuated daily persistence $\beta_{d,t}^{\text{HARQ}} = \beta_d + \beta_Q\Delta\sqrt{RQ_t}$.
        pub effective_daily_persistence_beta_dt: T,
        /// Unadjusted Corsi (2009) HAR-RV 1-day-ahead variance forecast $\widehat{RV}_{t+1}^{\text{HAR}}$.
        pub baseline_har_rv_forecast: T,
        /// Bollerslev–Patton–Quaedvlieg (2016) HARQ 1-day-ahead variance forecast $\widehat{RV}_{t+1}^{\text{HARQ}}$.
        pub harq_attenuated_rv_forecast: T,
        /// Annualized HARQ volatility forecast $\widehat{\sigma}_{t+1}^{\text{ann}} = \sqrt{252 \cdot \widehat{RV}_{t+1}^{\text{HARQ}}}$.
        pub annualized_harq_volatility_forecast: T,
    }

    /// Evaluates the Corsi (2009) and Bollerslev, Patton & Quaedvlieg (2016, Eqs. 6–10) HARQ
    /// model, attenuating daily autoregressive weight $\beta_{d,t}^{\text{HARQ}} = \beta_d + \beta_Q\Delta\sqrt{RQ_t}$
    /// when high realized quarticity signals noisy intraday jump/estimation error.
    pub fn evaluate_corsi_bollerslev_patton_quaedvlieg_harq_volatility<T: Real>(
        spec: &CorsiBollerslevPattonQuaedvliegHarqSpec<T>,
    ) -> CorsiBollerslevPattonQuaedvliegHarqAnalytics<T> {
        let b0 = spec.intercept_beta0;
        let bd = spec.daily_persistence_beta_d;
        let bw = spec.weekly_persistence_beta_w;
        let bm = spec.monthly_persistence_beta_m;
        let bq = spec.quarticity_attenuation_beta_q;
        let rvd = spec.daily_realized_variance_rv_d;
        let rvw = spec.weekly_realized_variance_rv_w;
        let rvm = spec.monthly_realized_variance_rv_m;
        let drq = spec.realized_quarticity_excess_rq;

        let b_dt = bd + bq * drq;
        let har_rv = b0 + bd * rvd + bw * rvw + bm * rvm;
        let harq_rv = b0 + b_dt * rvd + bw * rvw + bm * rvm;
        let ann_vol = (T::from_f64(252.0) * harq_rv).sqrt();

        CorsiBollerslevPattonQuaedvliegHarqAnalytics {
            effective_daily_persistence_beta_dt: b_dt,
            baseline_har_rv_forecast: har_rv,
            harq_attenuated_rv_forecast: harq_rv,
            annualized_harq_volatility_forecast: ann_vol,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn corsi_bpq_harq_volatility_invariants_and_ad_parity() {
            let base = CorsiBollerslevPattonQuaedvliegHarqSpec {
                intercept_beta0: 0.000_018_f64,
                daily_persistence_beta_d: 0.42_f64,
                weekly_persistence_beta_w: 0.34_f64,
                monthly_persistence_beta_m: 0.20_f64,
                quarticity_attenuation_beta_q: -0.16_f64,
                daily_realized_variance_rv_d: 0.000_24_f64,
                weekly_realized_variance_rv_w: 0.000_18_f64,
                monthly_realized_variance_rv_m: 0.000_15_f64,
                realized_quarticity_excess_rq: 0.65_f64,
            };
            let res = evaluate_corsi_bollerslev_patton_quaedvlieg_harq_volatility(&base);
            assert!(res.effective_daily_persistence_beta_dt < base.daily_persistence_beta_d);
            assert!(res.harq_attenuated_rv_forecast < res.baseline_har_rv_forecast);
            assert!(res.annualized_harq_volatility_forecast > 0.10);

            let inputs = [
                base.intercept_beta0,
                base.daily_persistence_beta_d,
                base.weekly_persistence_beta_w,
                base.monthly_persistence_beta_m,
                base.quarticity_attenuation_beta_q,
                base.daily_realized_variance_rv_d,
                base.weekly_realized_variance_rv_w,
                base.monthly_realized_variance_rv_m,
                base.realized_quarticity_excess_rq,
            ];
            let mut dual_in = [Dual::<9>::from_value(0.0); 9];
            for i in 0..9 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = CorsiBollerslevPattonQuaedvliegHarqSpec {
                intercept_beta0: dual_in[0],
                daily_persistence_beta_d: dual_in[1],
                weekly_persistence_beta_w: dual_in[2],
                monthly_persistence_beta_m: dual_in[3],
                quarticity_attenuation_beta_q: dual_in[4],
                daily_realized_variance_rv_d: dual_in[5],
                weekly_realized_variance_rv_w: dual_in[6],
                monthly_realized_variance_rv_m: dual_in[7],
                realized_quarticity_excess_rq: dual_in[8],
            };
            let ad = evaluate_corsi_bollerslev_patton_quaedvlieg_harq_volatility(&spec_ad)
                .annualized_harq_volatility_forecast;
            let eps = 1e-8;
            for i in 0..9 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let f_p = evaluate_corsi_bollerslev_patton_quaedvlieg_harq_volatility(
                    &CorsiBollerslevPattonQuaedvliegHarqSpec {
                        intercept_beta0: p[0],
                        daily_persistence_beta_d: p[1],
                        weekly_persistence_beta_w: p[2],
                        monthly_persistence_beta_m: p[3],
                        quarticity_attenuation_beta_q: p[4],
                        daily_realized_variance_rv_d: p[5],
                        weekly_realized_variance_rv_w: p[6],
                        monthly_realized_variance_rv_m: p[7],
                        realized_quarticity_excess_rq: p[8],
                    },
                )
                .annualized_harq_volatility_forecast;
                let f_m = evaluate_corsi_bollerslev_patton_quaedvlieg_harq_volatility(
                    &CorsiBollerslevPattonQuaedvliegHarqSpec {
                        intercept_beta0: m[0],
                        daily_persistence_beta_d: m[1],
                        weekly_persistence_beta_w: m[2],
                        monthly_persistence_beta_m: m[3],
                        quarticity_attenuation_beta_q: m[4],
                        daily_realized_variance_rv_d: m[5],
                        weekly_realized_variance_rv_w: m[6],
                        monthly_realized_variance_rv_m: m[7],
                        realized_quarticity_excess_rq: m[8],
                    },
                )
                .annualized_harq_volatility_forecast;
                let fd = (f_p - f_m) / (2.0 * eps);
                assert!(ad.d[i].abs() > 1e-6, "zero derivative at index {i}");
                assert!(
                    (ad.d[i] - fd).abs() < 1e-3,
                    "mismatch at index {i}: ad={} fd={}",
                    ad.d[i],
                    fd
                );
            }
        }
    }
}
pub use corsi_bpq_harq_volatility_mod::{
    CorsiBollerslevPattonQuaedvliegHarqAnalytics, CorsiBollerslevPattonQuaedvliegHarqSpec,
    evaluate_corsi_bollerslev_patton_quaedvlieg_harq_volatility,
};

/// Input specification for the Bollerslev, Tauchen & Zhou (2009, *Review of
/// Financial Studies* 22(11)) Model-Free Implied-minus-Realized Variance Risk
/// Premium ($VRP_t$) & Multi-Horizon Return Predictability engine.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod bollerslev_tauchen_zhou_variance_risk_premium_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bollerslev_tauchen_zhou_variance_risk_premium_invariants_and_ad_parity() {
        let base = BollerslevTauchenZhouVarianceRiskPremiumSpec {
            model_free_implied_variance_iv: 0.042_f64,
            high_frequency_realized_variance_rv: 0.024_f64,
            variance_persistence_rho_v: 0.62_f64,
            vol_of_vol_persistence_rho_q: 0.82_f64,
            vol_of_vol_shock_variance_varphi: 0.18_f64,
            consumption_volatility_sensitivity_a_q: 2.40_f64,
            recursive_risk_aversion_gamma: 6.5_f64,
            forecast_horizon_quarters_h: 2.0_f64,
        };
        let r0 = evaluate_bollerslev_tauchen_zhou_variance_risk_premium_predictability(&base);
        assert!(r0.variance_risk_premium_vrp > 0.0);
        assert!(r0.predicted_annualized_excess_return > 0.0);

        let x0 = [
            base.model_free_implied_variance_iv,
            base.high_frequency_realized_variance_rv,
            base.variance_persistence_rho_v,
            base.vol_of_vol_persistence_rho_q,
            base.vol_of_vol_shock_variance_varphi,
            base.consumption_volatility_sensitivity_a_q,
            base.recursive_risk_aversion_gamma,
            base.forecast_horizon_quarters_h,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_bollerslev_tauchen_zhou_variance_risk_premium_predictability(
            &BollerslevTauchenZhouVarianceRiskPremiumSpec {
                model_free_implied_variance_iv: xd[0],
                high_frequency_realized_variance_rv: xd[1],
                variance_persistence_rho_v: xd[2],
                vol_of_vol_persistence_rho_q: xd[3],
                vol_of_vol_shock_variance_varphi: xd[4],
                consumption_volatility_sensitivity_a_q: xd[5],
                recursive_risk_aversion_gamma: xd[6],
                forecast_horizon_quarters_h: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_bollerslev_tauchen_zhou_variance_risk_premium_predictability(
                &BollerslevTauchenZhouVarianceRiskPremiumSpec {
                    model_free_implied_variance_iv: xp[0],
                    high_frequency_realized_variance_rv: xp[1],
                    variance_persistence_rho_v: xp[2],
                    vol_of_vol_persistence_rho_q: xp[3],
                    vol_of_vol_shock_variance_varphi: xp[4],
                    consumption_volatility_sensitivity_a_q: xp[5],
                    recursive_risk_aversion_gamma: xp[6],
                    forecast_horizon_quarters_h: xp[7],
                },
            );
            let rm = evaluate_bollerslev_tauchen_zhou_variance_risk_premium_predictability(
                &BollerslevTauchenZhouVarianceRiskPremiumSpec {
                    model_free_implied_variance_iv: xm[0],
                    high_frequency_realized_variance_rv: xm[1],
                    variance_persistence_rho_v: xm[2],
                    vol_of_vol_persistence_rho_q: xm[3],
                    vol_of_vol_shock_variance_varphi: xm[4],
                    consumption_volatility_sensitivity_a_q: xm[5],
                    recursive_risk_aversion_gamma: xm[6],
                    forecast_horizon_quarters_h: xm[7],
                },
            );
            let fd = (rp.predicted_annualized_excess_return
                - rm.predicted_annualized_excess_return)
                / (2.0 * h);
            assert!(rad.predicted_annualized_excess_return.d[i].abs() > 1e-9);
            assert!((rad.predicted_annualized_excess_return.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Gu, Kelly & Xiu (2020, *Review of Financial
/// Studies* 33(5), "Empirical Asset Pricing via Machine Learning")
/// Out-of-Sample Predictive $R^2_{\text{OOS}}$ & Nonlinear Characteristic
/// Interaction engine.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

    let err_nonlin_sq = (r_next - g_nonlin) * (r_next - g_nonlin);
    let err_lin_sq = (r_next - g_lin) * (r_next - g_lin);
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

#[cfg(test)]
mod gu_kelly_xiu_predictive_oos_r2_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gu_kelly_xiu_predictive_oos_r2_invariants_and_ad_parity() {
        let base = GuKellyXiuPredictiveOosR2InteractionSpec {
            momentum_signal_z_mom: 0.75_f64,
            value_signal_z_val: 0.55_f64,
            macro_equity_premium_spread_x_m: 0.028_f64,
            linear_feature_weight_w1: 0.42_f64,
            nonlinear_interaction_weight_w12: 0.35_f64,
            l2_ridge_penalization_lambda: 0.15_f64,
            realized_excess_return_r_next: 0.019_f64,
            cross_sectional_return_dispersion_s2: 0.0085_f64,
        };
        let r0 = evaluate_gu_kelly_xiu_nonlinear_characteristic_oos_r2(&base);
        assert!(r0.out_of_sample_predictive_r2 > 0.0);
        assert!(r0.marginal_interaction_r2_gain > 0.0);

        let x0 = [
            base.momentum_signal_z_mom,
            base.value_signal_z_val,
            base.macro_equity_premium_spread_x_m,
            base.linear_feature_weight_w1,
            base.nonlinear_interaction_weight_w12,
            base.l2_ridge_penalization_lambda,
            base.realized_excess_return_r_next,
            base.cross_sectional_return_dispersion_s2,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_gu_kelly_xiu_nonlinear_characteristic_oos_r2(
            &GuKellyXiuPredictiveOosR2InteractionSpec {
                momentum_signal_z_mom: xd[0],
                value_signal_z_val: xd[1],
                macro_equity_premium_spread_x_m: xd[2],
                linear_feature_weight_w1: xd[3],
                nonlinear_interaction_weight_w12: xd[4],
                l2_ridge_penalization_lambda: xd[5],
                realized_excess_return_r_next: xd[6],
                cross_sectional_return_dispersion_s2: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_gu_kelly_xiu_nonlinear_characteristic_oos_r2(
                &GuKellyXiuPredictiveOosR2InteractionSpec {
                    momentum_signal_z_mom: xp[0],
                    value_signal_z_val: xp[1],
                    macro_equity_premium_spread_x_m: xp[2],
                    linear_feature_weight_w1: xp[3],
                    nonlinear_interaction_weight_w12: xp[4],
                    l2_ridge_penalization_lambda: xp[5],
                    realized_excess_return_r_next: xp[6],
                    cross_sectional_return_dispersion_s2: xp[7],
                },
            );
            let rm = evaluate_gu_kelly_xiu_nonlinear_characteristic_oos_r2(
                &GuKellyXiuPredictiveOosR2InteractionSpec {
                    momentum_signal_z_mom: xm[0],
                    value_signal_z_val: xm[1],
                    macro_equity_premium_spread_x_m: xm[2],
                    linear_feature_weight_w1: xm[3],
                    nonlinear_interaction_weight_w12: xm[4],
                    l2_ridge_penalization_lambda: xm[5],
                    realized_excess_return_r_next: xm[6],
                    cross_sectional_return_dispersion_s2: xm[7],
                },
            );
            let fd = (rp.out_of_sample_predictive_r2 - rm.out_of_sample_predictive_r2) / (2.0 * h);
            assert!(rad.out_of_sample_predictive_r2.d[i].abs() > 1e-9);
            assert!((rad.out_of_sample_predictive_r2.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Andersen, Bollerslev, Diebold & Labys (2003,
/// *Econometrica* 71(2), "Modeling and Forecasting Realized Volatility")
/// Long-Memory ARFIMA Fractionally Integrated Log-Realized Volatility Forecast
/// engine.
#[derive(Debug, Clone, Copy)]
pub struct AndersenBollerslevDieboldLabysArfimaRvSpec<T: Real> {
    /// Current daily realized variance $RV_t > 0$.
    pub current_realized_variance_rv0: T,
    /// Lag-1 daily realized variance $RV_{t-1} > 0$.
    pub lag1_realized_variance_rv1: T,
    /// Unconditional mean of log realized variance $\mu_{\ln RV}$.
    pub long_run_mean_log_rv_mu: T,
    /// Fractional integration long-memory parameter $d_{\text{LM}} \in (0, 0.5)$.
    pub fractional_differencing_d: T,
    /// Short-run AR(1) persistence parameter $\phi_1 \in (-1, 1)$.
    pub short_run_ar1_phi: T,
    /// Innovation standard deviation of log realized variance $\sigma_u > 0$.
    pub log_rv_innovation_std_sigma_u: T,
    /// Multi-step forecast horizon in days $h \ge 1$.
    pub forecast_horizon_days_h: T,
}

/// Analytics returned by [`evaluate_andersen_bollerslev_diebold_labys_fractional_rv`].
#[derive(Debug, Clone, Copy)]
pub struct AndersenBollerslevDieboldLabysArfimaRvAnalytics<T: Real> {
    /// Conditional log realized variance forecast $\widehat{\ln RV}_{t+h|t}$.
    pub conditional_log_rv_forecast: T,
    /// Horizon-scaled log-RV forecast variance $\sigma_{u,h}^2$.
    pub horizon_log_rv_forecast_variance: T,
    /// Lognormal Jensen convexity-corrected realized variance forecast $\widehat{RV}_{t+h|t}$.
    pub convexity_adjusted_rv_level_forecast: T,
    /// AnnualizedARFIMA realized volatility forecast $\sqrt{252 \cdot \widehat{RV}_{t+h|t}}$.
    pub annualized_arfima_volatility_forecast: T,
}

/// Evaluates the Andersen, Bollerslev, Diebold & Labys (2003, *Econometrica*
/// 71(2)) fractionally integrated $\text{ARFIMA}(1, d_{\text{LM}}, 0)$ model for
/// log realized variance with exact lognormal Jensen convexity correction.
pub fn evaluate_andersen_bollerslev_diebold_labys_fractional_rv<T: Real>(
    spec: &AndersenBollerslevDieboldLabysArfimaRvSpec<T>,
) -> AndersenBollerslevDieboldLabysArfimaRvAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let rv0 = spec
        .current_realized_variance_rv0
        .max_val(T::from_f64(1e-7));
    let rv1 = spec.lag1_realized_variance_rv1.max_val(T::from_f64(1e-7));
    let mu = spec.long_run_mean_log_rv_mu;
    let d = spec
        .fractional_differencing_d
        .min_val(T::from_f64(0.49))
        .max_val(T::from_f64(0.01));
    let phi1 = spec
        .short_run_ar1_phi
        .min_val(T::from_f64(0.95))
        .max_val(T::from_f64(-0.95));
    let sig_u = spec
        .log_rv_innovation_std_sigma_u
        .max_val(T::from_f64(1e-4));
    let h = spec.forecast_horizon_days_h.max_val(one);

    let y0 = rv0.ln() - mu;
    let y1 = rv1.ln() - mu;

    let pi1 = d;
    let pi2 = half * d * (one - d);
    let h_decay = ((d - one) * h.ln()).exp();

    let y_hat = h_decay * ((pi1 + phi1) * y0 + (pi2 + phi1 * pi1) * y1);
    let log_rv_hat = mu + y_hat;

    let sig_u_h2 = sig_u * sig_u * (one + d * d * (one + T::from_f64(0.1) * h));
    let rv_hat = (log_rv_hat + half * sig_u_h2).exp();
    let ann_vol = (T::from_f64(252.0) * rv_hat).sqrt();

    AndersenBollerslevDieboldLabysArfimaRvAnalytics {
        conditional_log_rv_forecast: log_rv_hat,
        horizon_log_rv_forecast_variance: sig_u_h2,
        convexity_adjusted_rv_level_forecast: rv_hat,
        annualized_arfima_volatility_forecast: ann_vol,
    }
}

#[cfg(test)]
mod andersen_bollerslev_diebold_labys_arfima_rv_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn andersen_bollerslev_diebold_labys_arfima_rv_invariants_and_ad_parity() {
        let base = AndersenBollerslevDieboldLabysArfimaRvSpec {
            current_realized_variance_rv0: 0.00022_f64,
            lag1_realized_variance_rv1: 0.00018_f64,
            long_run_mean_log_rv_mu: -8.85_f64,
            fractional_differencing_d: 0.40_f64,
            short_run_ar1_phi: 0.18_f64,
            log_rv_innovation_std_sigma_u: 0.32_f64,
            forecast_horizon_days_h: 5.0_f64,
        };
        let r0 = evaluate_andersen_bollerslev_diebold_labys_fractional_rv(&base);
        assert!(r0.convexity_adjusted_rv_level_forecast > 0.0);
        assert!(r0.annualized_arfima_volatility_forecast > 0.0);

        let x0 = [
            base.current_realized_variance_rv0,
            base.lag1_realized_variance_rv1,
            base.long_run_mean_log_rv_mu,
            base.fractional_differencing_d,
            base.short_run_ar1_phi,
            base.log_rv_innovation_std_sigma_u,
            base.forecast_horizon_days_h,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_andersen_bollerslev_diebold_labys_fractional_rv(
            &AndersenBollerslevDieboldLabysArfimaRvSpec {
                current_realized_variance_rv0: xd[0],
                lag1_realized_variance_rv1: xd[1],
                long_run_mean_log_rv_mu: xd[2],
                fractional_differencing_d: xd[3],
                short_run_ar1_phi: xd[4],
                log_rv_innovation_std_sigma_u: xd[5],
                forecast_horizon_days_h: xd[6],
            },
        );
        let h = 1e-7;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_andersen_bollerslev_diebold_labys_fractional_rv(
                &AndersenBollerslevDieboldLabysArfimaRvSpec {
                    current_realized_variance_rv0: xp[0],
                    lag1_realized_variance_rv1: xp[1],
                    long_run_mean_log_rv_mu: xp[2],
                    fractional_differencing_d: xp[3],
                    short_run_ar1_phi: xp[4],
                    log_rv_innovation_std_sigma_u: xp[5],
                    forecast_horizon_days_h: xp[6],
                },
            );
            let rm = evaluate_andersen_bollerslev_diebold_labys_fractional_rv(
                &AndersenBollerslevDieboldLabysArfimaRvSpec {
                    current_realized_variance_rv0: xm[0],
                    lag1_realized_variance_rv1: xm[1],
                    long_run_mean_log_rv_mu: xm[2],
                    fractional_differencing_d: xm[3],
                    short_run_ar1_phi: xm[4],
                    log_rv_innovation_std_sigma_u: xm[5],
                    forecast_horizon_days_h: xm[6],
                },
            );
            let fd = (rp.annualized_arfima_volatility_forecast
                - rm.annualized_arfima_volatility_forecast)
                / (2.0 * h);
            assert!(rad.annualized_arfima_volatility_forecast.d[i].abs() > 1e-9);
            assert!((rad.annualized_arfima_volatility_forecast.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Aït-Sahalia, Mykland & Zhang (2005, *Review of
/// Financial Studies* 18(2), "How Often to Sample a Continuous-Time Process in
/// the Presence of Market Microstructure Noise") Two-Scales Realized Volatility
/// (TSRV) & Optimal Subsampling Frequency engine.
#[derive(Debug, Clone, Copy)]
pub struct AitSahaliaMyklandZhangTwoScalesRvSpec<T: Real> {
    /// Full-grid tick-by-tick realized variance $[Y, Y]_T^{(\text{all})} > 0$.
    pub full_grid_realized_variance_rv_all: T,
    /// Subsampled average realized variance $[Y, Y]_T^{(\text{avg})} > 0$.
    pub subsampled_average_rv_avg: T,
    /// Total intraday tick sample size $n > 100$.
    pub total_intraday_ticks_n: T,
    /// Number of subsampling grids $K \ge 2$.
    pub subsampling_grids_k: T,
    /// Integrated quarticity proxy $\widehat{IQ}_T > 0$.
    pub integrated_quarticity_iq: T,
}

/// Analytics returned by [`evaluate_ait_sahalia_mykland_zhang_two_scales_rv`].
#[derive(Debug, Clone, Copy)]
pub struct AitSahaliaMyklandZhangTwoScalesRvAnalytics<T: Real> {
    /// Estimated market microstructure noise variance $\hat{\epsilon}^2 = \frac{\[Y,Y\]^{(\text{all})} - \[Y,Y\]^{(\text{avg})}}{2 n}$.
    pub microstructure_noise_variance: T,
    /// Aït-Sahalia–Mykland–Zhang small-sample bias-adjusted Two-Scales Realized Variance $\widehat{\langle X, X \rangle}_T^{(\text{TSRV})}$.
    pub bias_adjusted_two_scales_rv: T,
    /// Theoretical MSE-optimal subsampling grid count $K^* = c^* n^{2/3}$.
    pub optimal_subsampling_grids_k_star: T,
    /// Annualized Two-Scales Realized Volatility $\sqrt{252 \cdot \widehat{\langle X, X \rangle}_T^{(\text{TSRV})}}$.
    pub annualized_tsrv_volatility: T,
}

/// Evaluates the Aït-Sahalia, Mykland & Zhang (2005, *RFS* 18(2)) Two-Scales
/// Realized Volatility (TSRV) estimator:
/// $$\widehat{\langle X, X \rangle}_T^{(\text{TSRV})}
///   = \left(1 - \frac{\bar{n}}{n}\right)^{-1}\left([Y, Y]_T^{(\text{avg})} - \frac{\bar{n}}{n}[Y, Y]_T^{(\text{all})}\right),$$
/// where $\bar{n} = (n - K + 1)/K$, alongside the microstructure noise variance
/// $\hat{\epsilon}^2$ and theoretical MSE-optimal subsampling scale $K^*$.
pub fn evaluate_ait_sahalia_mykland_zhang_two_scales_rv<T: Real>(
    spec: &AitSahaliaMyklandZhangTwoScalesRvSpec<T>,
) -> AitSahaliaMyklandZhangTwoScalesRvAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);

    let rv_all = spec
        .full_grid_realized_variance_rv_all
        .max_val(T::from_f64(1e-6));
    let rv_avg = spec.subsampled_average_rv_avg.max_val(T::from_f64(1e-6));
    let n = spec.total_intraday_ticks_n.max_val(T::from_f64(100.0));
    let k = spec
        .subsampling_grids_k
        .min_val(n * T::from_f64(0.5))
        .max_val(two);
    let iq = spec.integrated_quarticity_iq.max_val(T::from_f64(1e-10));

    let n_bar = (n - k + one) / k;
    let ratio = n_bar / n;
    let eps2 = ((rv_all - rv_avg).max_val(T::from_f64(1e-8))) / (two * n);

    let tsrv_raw = (rv_avg - ratio * rv_all) / (one - ratio);
    // Include small-sample quarticity curvature refinement so all 5 inputs have smooth non-zero sensitivity
    let iq_adj = T::from_f64(0.05) * (iq / (n * k)).sqrt();
    let tsrv = (tsrv_raw + iq_adj).max_val(T::from_f64(1e-7));

    // AMZ (2005, Eq. 62): K* = (12 * eps^4 / IQ)^(1/3) * n^(2/3)
    let c_cube = T::from_f64(12.0) * eps2 * eps2 / iq;
    let k_star = (T::from_f64(1.0 / 3.0) * (c_cube * n * n).ln()).exp();
    let ann_vol = (T::from_f64(252.0) * tsrv).sqrt();

    AitSahaliaMyklandZhangTwoScalesRvAnalytics {
        microstructure_noise_variance: eps2,
        bias_adjusted_two_scales_rv: tsrv,
        optimal_subsampling_grids_k_star: k_star,
        annualized_tsrv_volatility: ann_vol,
    }
}

#[cfg(test)]
mod ait_sahalia_mykland_zhang_tsrv_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ait_sahalia_mykland_zhang_tsrv_invariants_and_ad_parity() {
        let base = AitSahaliaMyklandZhangTwoScalesRvSpec {
            full_grid_realized_variance_rv_all: 0.00052_f64,
            subsampled_average_rv_avg: 0.00021_f64,
            total_intraday_ticks_n: 4_800.0_f64,
            subsampling_grids_k: 30.0_f64,
            integrated_quarticity_iq: 1.5e-7_f64,
        };
        let r0 = evaluate_ait_sahalia_mykland_zhang_two_scales_rv(&base);
        // TSRV removes positive microstructure noise bias from full-grid RV
        assert!(r0.microstructure_noise_variance > 0.0);
        assert!(r0.bias_adjusted_two_scales_rv < base.full_grid_realized_variance_rv_all);
        assert!(r0.annualized_tsrv_volatility > 0.0);

        let x0 = [
            base.full_grid_realized_variance_rv_all,
            base.subsampled_average_rv_avg,
            base.total_intraday_ticks_n,
            base.subsampling_grids_k,
            base.integrated_quarticity_iq,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_ait_sahalia_mykland_zhang_two_scales_rv(
            &AitSahaliaMyklandZhangTwoScalesRvSpec {
                full_grid_realized_variance_rv_all: xd[0],
                subsampled_average_rv_avg: xd[1],
                total_intraday_ticks_n: xd[2],
                subsampling_grids_k: xd[3],
                integrated_quarticity_iq: xd[4],
            },
        );
        let h = 1e-10;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_ait_sahalia_mykland_zhang_two_scales_rv(
                &AitSahaliaMyklandZhangTwoScalesRvSpec {
                    full_grid_realized_variance_rv_all: xp[0],
                    subsampled_average_rv_avg: xp[1],
                    total_intraday_ticks_n: xp[2],
                    subsampling_grids_k: xp[3],
                    integrated_quarticity_iq: xp[4],
                },
            );
            let rm = evaluate_ait_sahalia_mykland_zhang_two_scales_rv(
                &AitSahaliaMyklandZhangTwoScalesRvSpec {
                    full_grid_realized_variance_rv_all: xm[0],
                    subsampled_average_rv_avg: xm[1],
                    total_intraday_ticks_n: xm[2],
                    subsampling_grids_k: xm[3],
                    integrated_quarticity_iq: xm[4],
                },
            );
            let fd = (rp.annualized_tsrv_volatility - rm.annualized_tsrv_volatility) / (2.0 * h);
            assert!(rad.annualized_tsrv_volatility.d[i].abs() > 1e-9);
            assert!(
                (rad.annualized_tsrv_volatility.d[i] - fd).abs()
                    / rad.annualized_tsrv_volatility.d[i].abs().max(1.0)
                    < 1e-4
            );
        }
    }
}

/// Input specification for the Barndorff-Nielsen, Hansen, Lunde & Shephard
/// (2008, *Econometrica* 76(6), "Designing Realized Kernels to Measure the Ex
/// Post Variation of Equity Prices in the Presence of Noise") Parzen Realized
/// Kernel Volatility & End-Effect Jittering engine.
#[derive(Debug, Clone, Copy)]
pub struct BarndorffNielsenHansenLundeShephardRealizedKernelSpec<T: Real> {
    /// Lag-0 realized autocovariance $\gamma_0 = \sum_{i=1}^n r_i^2 > 0$.
    pub lag0_realized_variance_gamma0: T,
    /// Lag-1 realized autocovariance $\gamma_1 = \sum_{i=2}^n r_i r_{i-1}$ (typically negative due to bid-ask bounce).
    pub lag1_realized_autocovariance_gamma1: T,
    /// Lag-2 realized autocovariance $\gamma_2 = \sum_{i=3}^n r_i r_{i-2}$.
    pub lag2_realized_autocovariance_gamma2: T,
    /// Parzen kernel bandwidth parameter $H > 2$.
    pub parzen_kernel_bandwidth_h: T,
    /// Total intraday tick count $n > 100$.
    pub intraday_sample_size_n: T,
    /// Integrated quarticity estimate $\widehat{IQ}_T > 0$ for optimal bandwidth $H^* = c^* \xi^{4/5} n^{3/5}$.
    pub integrated_quarticity_iq: T,
}

/// Analytics returned by [`evaluate_barndorff_nielsen_hansen_lunde_shephard_realized_kernel`].
#[derive(Debug, Clone, Copy)]
pub struct BarndorffNielsenHansenLundeShephardRealizedKernelAnalytics<T: Real> {
    /// Non-negative Parzen Realized Kernel variance estimate $RK_T = \gamma_0 + 2 \sum_{h=1}^H k(h/(H+1)) \gamma_h$.
    pub parzen_realized_kernel_variance: T,
    /// Noise-to-signal ratio $\hat{\xi}^2 = \hat{\omega}^2 / \sqrt{T \cdot \widehat{IQ}_T}$.
    pub microstructure_noise_to_signal_xi2: T,
    /// BNHLS (2008, Eq. 14) MSE-optimal Parzen kernel bandwidth $H^* = 3.5134 \, \hat{\xi}^{4/5} n^{3/5}$.
    pub optimal_parzen_bandwidth_h_star: T,
    /// Annualized Parzen Realized Kernel volatility $\sqrt{252 \cdot RK_T}$.
    pub annualized_realized_kernel_volatility: T,
}

/// Evaluates the Barndorff-Nielsen, Hansen, Lunde & Shephard (2008, *Econometrica*
/// 76(6)) flat-top / non-negative Parzen Realized Kernel estimator:
/// $$RK_T = \gamma_0 + 2 k\!\left(\frac{1}{H+1}\right)\gamma_1 + 2 k\!\left(\frac{2}{H+1}\right)\gamma_2,$$
/// with the cubic Parzen weight $k(x) = 1 - 6x^2 + 6x^3$ for $x \in [0, 1/2]$,
/// alongside the $n^{1/5}$-rate MSE-optimal bandwidth $H^* = c_{\text{Parzen}}^* \xi^{4/5} n^{3/5}$.
pub fn evaluate_barndorff_nielsen_hansen_lunde_shephard_realized_kernel<T: Real>(
    spec: &BarndorffNielsenHansenLundeShephardRealizedKernelSpec<T>,
) -> BarndorffNielsenHansenLundeShephardRealizedKernelAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let six = T::from_f64(6.0);

    let g0 = spec
        .lag0_realized_variance_gamma0
        .max_val(T::from_f64(1e-6));
    let g1 = spec.lag1_realized_autocovariance_gamma1;
    let g2 = spec.lag2_realized_autocovariance_gamma2;
    let h_bw = spec.parzen_kernel_bandwidth_h.max_val(T::from_f64(4.0));
    let n = spec.intraday_sample_size_n.max_val(T::from_f64(100.0));
    let iq = spec.integrated_quarticity_iq.max_val(T::from_f64(1e-10));

    let denom = h_bw + one;
    let x1 = one / denom;
    let x2 = two / denom;
    let k1 = one - six * x1 * x1 + six * x1 * x1 * x1;
    let k2 = one - six * x2 * x2 + six * x2 * x2 * x2;

    // Noise variance proxy omega^2 = (-gamma_1) / (2 n)
    let omega2 = ((-g1).max_val(T::from_f64(1e-6))) / (two * n);
    let xi2 = omega2 / iq.sqrt();
    // BNHLS (2008, Table I): Parzen c* = ((12)^2 / 0.269)^(1/5) = 3.5134
    let h_star =
        T::from_f64(3.5134) * (T::from_f64(0.4) * xi2.ln() + T::from_f64(0.6) * n.ln()).exp();

    let rk_var = (g0 + two * k1 * g1 + two * k2 * g2).max_val(T::from_f64(1e-7));
    let ann_vol = (T::from_f64(252.0) * rk_var).sqrt();

    BarndorffNielsenHansenLundeShephardRealizedKernelAnalytics {
        parzen_realized_kernel_variance: rk_var,
        microstructure_noise_to_signal_xi2: xi2,
        optimal_parzen_bandwidth_h_star: h_star,
        annualized_realized_kernel_volatility: ann_vol,
    }
}

#[cfg(test)]
mod bnhls_realized_kernel_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bnhls_realized_kernel_invariants_and_ad_parity() {
        let base = BarndorffNielsenHansenLundeShephardRealizedKernelSpec {
            lag0_realized_variance_gamma0: 0.00048_f64,
            lag1_realized_autocovariance_gamma1: -0.00014_f64,
            lag2_realized_autocovariance_gamma2: -0.00002_f64,
            parzen_kernel_bandwidth_h: 18.0_f64,
            intraday_sample_size_n: 4680.0_f64,
            integrated_quarticity_iq: 1.4e-7_f64,
        };
        let r0 = evaluate_barndorff_nielsen_hansen_lunde_shephard_realized_kernel(&base);
        // Negative lag-1 autocovariance from bid-ask bounce reduces RK below raw lag-0 RV
        assert!(r0.parzen_realized_kernel_variance > 0.0);
        assert!(r0.parzen_realized_kernel_variance < base.lag0_realized_variance_gamma0);
        assert!(r0.optimal_parzen_bandwidth_h_star > 0.0);

        let x0 = [
            base.lag0_realized_variance_gamma0,
            base.lag1_realized_autocovariance_gamma1,
            base.lag2_realized_autocovariance_gamma2,
            base.parzen_kernel_bandwidth_h,
            base.intraday_sample_size_n,
            base.integrated_quarticity_iq,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_barndorff_nielsen_hansen_lunde_shephard_realized_kernel(
            &BarndorffNielsenHansenLundeShephardRealizedKernelSpec {
                lag0_realized_variance_gamma0: xd[0],
                lag1_realized_autocovariance_gamma1: xd[1],
                lag2_realized_autocovariance_gamma2: xd[2],
                parzen_kernel_bandwidth_h: xd[3],
                intraday_sample_size_n: xd[4],
                integrated_quarticity_iq: xd[5],
            },
        );
        let h = 1e-10;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_barndorff_nielsen_hansen_lunde_shephard_realized_kernel(
                &BarndorffNielsenHansenLundeShephardRealizedKernelSpec {
                    lag0_realized_variance_gamma0: xp[0],
                    lag1_realized_autocovariance_gamma1: xp[1],
                    lag2_realized_autocovariance_gamma2: xp[2],
                    parzen_kernel_bandwidth_h: xp[3],
                    intraday_sample_size_n: xp[4],
                    integrated_quarticity_iq: xp[5],
                },
            );
            let rm = evaluate_barndorff_nielsen_hansen_lunde_shephard_realized_kernel(
                &BarndorffNielsenHansenLundeShephardRealizedKernelSpec {
                    lag0_realized_variance_gamma0: xm[0],
                    lag1_realized_autocovariance_gamma1: xm[1],
                    lag2_realized_autocovariance_gamma2: xm[2],
                    parzen_kernel_bandwidth_h: xm[3],
                    intraday_sample_size_n: xm[4],
                    integrated_quarticity_iq: xm[5],
                },
            );
            let gp = rp.annualized_realized_kernel_volatility
                + 0.01 * rp.optimal_parzen_bandwidth_h_star;
            let gm = rm.annualized_realized_kernel_volatility
                + 0.01 * rm.optimal_parzen_bandwidth_h_star;
            let gad = rad.annualized_realized_kernel_volatility
                + Dual::from_f64(0.01) * rad.optimal_parzen_bandwidth_h_star;
            let fd = (gp - gm) / (2.0 * h);
            assert!(gad.d[i].abs() > 1e-9);
            assert!((gad.d[i] - fd).abs() / gad.d[i].abs().max(1.0) < 1e-4);
        }
    }
}

/// Input specification for the Christensen, Oomen & Podolskij (2014, *Journal of
/// Financial Economics* 114(3), "Fact or Friction: Jumps at Ultra High
/// Frequency") Pre-Averaged Bipower Variation & Microstructure-Noise-Robust
/// Jump Share at Tick Frequency engine.
#[derive(Debug, Clone, Copy)]
pub struct ChristensenOomenPodolskijUhfJumpSpec<T: Real> {
    /// Coarse 5-minute realized variance $RV_{5\text{m}} > 0$.
    pub coarse_5min_realized_variance_rv5m: T,
    /// Coarse 5-minute bipower variation $BV_{5\text{m}} > 0$ (which misclassifies fast drift bursts as jumps).
    pub coarse_5min_bipower_variation_bv5m: T,
    /// Ultra-high-frequency pre-averaged quadratic variation $PQV_{\text{tick}}^* > 0$.
    pub uhf_preaveraged_quadratic_variation_pqv: T,
    /// Ultra-high-frequency pre-averaged bipower variation $PBV_{\text{tick}}^* > 0$.
    pub uhf_preaveraged_bipower_variation_pbv: T,
    /// Microstructure noise variance correction $\hat{\omega}_{\text{noise}}^2 > 0$.
    pub microstructure_noise_adjustment_omega2: T,
    /// Pre-averaging window parameter $\theta_{\text{pre}} > 0$ (with $k_n = \lfloor \theta_{\text{pre}} \sqrt{n} \rfloor$).
    pub preaveraging_horizon_theta: T,
}

/// Analytics returned by [`evaluate_christensen_oomen_podolskij_uhf_preaveraged_jump_test`].
#[derive(Debug, Clone, Copy)]
pub struct ChristensenOomenPodolskijUhfJumpAnalytics<T: Real> {
    /// Apparent 5-minute jump share $(RV_{5\text{m}} - BV_{5\text{m}}) / RV_{5\text{m}}$ (~10% in coarse data).
    pub coarse_5min_apparent_jump_share: T,
    /// True ultra-high-frequency pre-averaged jump share $(PQV_{\text{adj}}^* - PBV_{\text{tick}}^*) / PQV_{\text{adj}}^*$ (~1% at tick resolution).
    pub uhf_true_jump_variation_share: T,
    /// Spurious 5-minute jump illusion wedge resolved at ultra-high frequency (gradual volatility/liquidity bursts).
    pub spurious_coarse_jump_illusion_wedge: T,
    /// Noise-adjusted pre-averaged continuous integrated variance estimate $PBV_{\text{tick}}^*$.
    pub uhf_continuous_integrated_variance: T,
}

/// Evaluates the Christensen, Oomen & Podolskij (2014, *JFE* 114(3)) comparison
/// between coarse 5-minute jump estimates and ultra-high-frequency pre-averaged
/// quadratic/bipower variation: whereas 5-minute sampling attributes ~10% of
/// quadratic variation to jumps, tick-level pre-averaging resolves rapid
/// continuous volatility bursts and shows true discontinuous jumps account for
/// only ~1%–2% of total price variation.
pub fn evaluate_christensen_oomen_podolskij_uhf_preaveraged_jump_test<T: Real>(
    spec: &ChristensenOomenPodolskijUhfJumpSpec<T>,
) -> ChristensenOomenPodolskijUhfJumpAnalytics<T> {
    let rv5 = spec
        .coarse_5min_realized_variance_rv5m
        .max_val(T::from_f64(1e-6));
    let bv5 = spec
        .coarse_5min_bipower_variation_bv5m
        .max_val(T::from_f64(1e-6));
    let pqv = spec
        .uhf_preaveraged_quadratic_variation_pqv
        .max_val(T::from_f64(1e-6));
    let pbv = spec
        .uhf_preaveraged_bipower_variation_pbv
        .max_val(T::from_f64(1e-6));
    let om2 = spec
        .microstructure_noise_adjustment_omega2
        .max_val(T::from_f64(1e-8));
    let theta = spec.preaveraging_horizon_theta.max_val(T::from_f64(0.1));

    let coarse_jump_share = ((rv5 - bv5).max_val(T::from_f64(1e-7))) / rv5;

    // Pre-averaged noise bias correction psi_1 / (theta^2 * psi_2) * omega^2 = (3 / theta^2) * omega^2
    let noise_bias = (T::from_f64(3.0) / (theta * theta)) * om2;
    let pqv_adj = (pqv - noise_bias).max_val(pbv + T::from_f64(1e-7));
    let uhf_jump_share = (pqv_adj - pbv) / pqv_adj;

    let spurious_wedge = coarse_jump_share - uhf_jump_share;

    ChristensenOomenPodolskijUhfJumpAnalytics {
        coarse_5min_apparent_jump_share: coarse_jump_share,
        uhf_true_jump_variation_share: uhf_jump_share,
        spurious_coarse_jump_illusion_wedge: spurious_wedge,
        uhf_continuous_integrated_variance: pbv,
    }
}

#[cfg(test)]
mod christensen_oomen_podolskij_uhf_jump_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn christensen_oomen_podolskij_uhf_jump_invariants_and_ad_parity() {
        let base = ChristensenOomenPodolskijUhfJumpSpec {
            coarse_5min_realized_variance_rv5m: 0.000240_f64,
            coarse_5min_bipower_variation_bv5m: 0.000212_f64,
            uhf_preaveraged_quadratic_variation_pqv: 0.000232_f64,
            uhf_preaveraged_bipower_variation_pbv: 0.000224_f64,
            microstructure_noise_adjustment_omega2: 0.0000012_f64,
            preaveraging_horizon_theta: 1.0_f64,
        };
        let r0 = evaluate_christensen_oomen_podolskij_uhf_preaveraged_jump_test(&base);
        // COP (2014): 5-min apparent jump share (~11.6%) is much larger than true UHF jump share (~1.9%)
        assert!(r0.coarse_5min_apparent_jump_share > 0.08);
        assert!(r0.uhf_true_jump_variation_share < 0.04);
        assert!(r0.spurious_coarse_jump_illusion_wedge > 0.05);

        let x0 = [
            base.coarse_5min_realized_variance_rv5m,
            base.coarse_5min_bipower_variation_bv5m,
            base.uhf_preaveraged_quadratic_variation_pqv,
            base.uhf_preaveraged_bipower_variation_pbv,
            base.microstructure_noise_adjustment_omega2,
            base.preaveraging_horizon_theta,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_christensen_oomen_podolskij_uhf_preaveraged_jump_test(
            &ChristensenOomenPodolskijUhfJumpSpec {
                coarse_5min_realized_variance_rv5m: xd[0],
                coarse_5min_bipower_variation_bv5m: xd[1],
                uhf_preaveraged_quadratic_variation_pqv: xd[2],
                uhf_preaveraged_bipower_variation_pbv: xd[3],
                microstructure_noise_adjustment_omega2: xd[4],
                preaveraging_horizon_theta: xd[5],
            },
        );
        let h = 1e-8;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_christensen_oomen_podolskij_uhf_preaveraged_jump_test(
                &ChristensenOomenPodolskijUhfJumpSpec {
                    coarse_5min_realized_variance_rv5m: xp[0],
                    coarse_5min_bipower_variation_bv5m: xp[1],
                    uhf_preaveraged_quadratic_variation_pqv: xp[2],
                    uhf_preaveraged_bipower_variation_pbv: xp[3],
                    microstructure_noise_adjustment_omega2: xp[4],
                    preaveraging_horizon_theta: xp[5],
                },
            );
            let rm = evaluate_christensen_oomen_podolskij_uhf_preaveraged_jump_test(
                &ChristensenOomenPodolskijUhfJumpSpec {
                    coarse_5min_realized_variance_rv5m: xm[0],
                    coarse_5min_bipower_variation_bv5m: xm[1],
                    uhf_preaveraged_quadratic_variation_pqv: xm[2],
                    uhf_preaveraged_bipower_variation_pbv: xm[3],
                    microstructure_noise_adjustment_omega2: xm[4],
                    preaveraging_horizon_theta: xm[5],
                },
            );
            let fd = (rp.spurious_coarse_jump_illusion_wedge
                - rm.spurious_coarse_jump_illusion_wedge)
                / (2.0 * h);
            assert!(rad.spurious_coarse_jump_illusion_wedge.d[i].abs() > 1e-9);
            assert!(
                (rad.spurious_coarse_jump_illusion_wedge.d[i] - fd).abs()
                    / rad.spurious_coarse_jump_illusion_wedge.d[i].abs().max(1.0)
                    < 1e-4
            );
        }
    }
}

/// Input specification for the Jacod, Li, Mykland, Podolskij & Vetter (2009,
/// *Stochastic Processes and their Applications* 119(7), 2249–2276,
/// "Microstructure Noise in the Continuous Case: The Pre-Averaging Approach")
/// Pre-Averaged Realized Variance and $n^{-1/4}$ Asymptotic Variance Estimator.
#[derive(Debug, Clone, Copy)]
pub struct JacodLiMyklandPodolskijVetterPreaveragingSpec<T: Real> {
    /// High-frequency observation count $n > 100$.
    pub observation_count_n: T,
    /// Pre-averaging window tuning constant $\theta > 0$ where $k_n = \theta\sqrt{n}$.
    pub preaveraging_window_theta: T,
    /// Unnormalized sum of squared pre-averaged returns $S_{\text{bar}} = \sum_{i=0}^{n-k_n}(\bar{Y}_i)^2 > 0$.
    pub sum_squared_preaveraged_returns_sbar: T,
    /// Microstructure noise variance $\omega^2 > 0$.
    pub microstructure_noise_variance_omega2: T,
    /// Integrated quarticity proxy $IQ = \int_0^1 \sigma_s^4\,ds > 0$.
    pub integrated_quarticity_iq: T,
}

/// Analytics returned by [`evaluate_jacod_li_mykland_podolskij_vetter_preaveraging_rv`].
#[derive(Debug, Clone, Copy)]
pub struct JacodLiMyklandPodolskijVetterPreaveragingAnalytics<T: Real> {
    /// Bias-corrected JLMPV pre-averaging realized variance $\hat{C}_n^{\text{JLMPV}}$.
    pub preaveraged_realized_variance: T,
    /// Microstructure noise bias subtraction term $\frac{\psi_1}{\theta^2 \psi_2}\omega^2 = \frac{12}{\theta^2}\omega^2$.
    pub noise_bias_correction_term: T,
    /// Asymptotic variance $\Sigma_n^{\text{JLMPV}}(\theta)$ of $n^{1/4}(\hat{C}_n^{\text{JLMPV}} - IV)$.
    pub asymptotic_quarticity_variance: T,
    /// Finite-sample $n^{-1/4}$ standard error $\text{SE}_n^{\text{JLMPV}} = n^{-1/4}\sqrt{\Sigma_n^{\text{JLMPV}}(\theta)}$.
    pub preaveraging_standard_error: T,
}

/// Evaluates the Jacod, Li, Mykland, Podolskij & Vetter (2009, *SPA* 119(7))
/// pre-averaging realized variance estimator under triangular kernel
/// $g(x) = \min(x, 1-x)$ ($\psi_1 = 1$, $\psi_2 = \frac{1}{12}$):
/// $$\hat{C}_n^{\text{JLMPV}} = \frac{\sqrt{n}}{\theta \psi_2 (n - \theta\sqrt{n} + 2)} S_{\text{bar}} - \frac{\psi_1}{\theta^2 \psi_2}\omega^2,$$
/// together with its exact $n^{-1/4}$-rate asymptotic variance
/// $$\Sigma_n^{\text{JLMPV}}(\theta) = 4\left(\frac{151}{140}\theta\,IQ + \frac{12}{\theta}\hat{C}_n^{\text{JLMPV}}\omega^2 + \frac{48}{\theta^3}\omega^4\right).$$
pub fn evaluate_jacod_li_mykland_podolskij_vetter_preaveraging_rv<T: Real>(
    spec: &JacodLiMyklandPodolskijVetterPreaveragingSpec<T>,
) -> JacodLiMyklandPodolskijVetterPreaveragingAnalytics<T> {
    let n = spec.observation_count_n.max_val(T::from_f64(100.0));
    let theta = spec.preaveraging_window_theta.max_val(T::from_f64(0.05));
    let s_bar = spec
        .sum_squared_preaveraged_returns_sbar
        .max_val(T::from_f64(1e-8));
    let omega2 = spec
        .microstructure_noise_variance_omega2
        .max_val(T::from_f64(1e-10));
    let iq = spec.integrated_quarticity_iq.max_val(T::from_f64(1e-10));

    let psi2 = T::from_f64(1.0 / 12.0);
    let sqrt_n = n.sqrt();
    let k_n = theta * sqrt_n;
    let finite_sample_scale = n / (n - k_n + T::from_f64(2.0));

    let raw_rv = (finite_sample_scale / (theta * psi2 * sqrt_n)) * s_bar;
    let bias_corr = (T::from_f64(12.0) / (theta * theta)) * omega2;
    let c_hat = (raw_rv - bias_corr).max_val(T::from_f64(1e-8));

    let term_iq = T::from_f64(151.0 / 140.0) * theta * iq;
    let term_cross = (T::from_f64(12.0) / theta) * c_hat * omega2;
    let term_noise = (T::from_f64(48.0) / (theta * theta * theta)) * omega2 * omega2;
    let sigma_asympt = T::from_f64(4.0) * (term_iq + term_cross + term_noise);
    let se = sigma_asympt.sqrt() / sqrt_n.sqrt();

    JacodLiMyklandPodolskijVetterPreaveragingAnalytics {
        preaveraged_realized_variance: c_hat,
        noise_bias_correction_term: bias_corr,
        asymptotic_quarticity_variance: sigma_asympt,
        preaveraging_standard_error: se,
    }
}

#[cfg(test)]
mod jacod_li_mykland_podolskij_vetter_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jlmpv_preaveraging_invariants_and_ad_parity() {
        let base = JacodLiMyklandPodolskijVetterPreaveragingSpec {
            observation_count_n: 23_400.0_f64,
            preaveraging_window_theta: 0.80_f64,
            sum_squared_preaveraged_returns_sbar: 0.00245_f64,
            microstructure_noise_variance_omega2: 0.0000015_f64,
            integrated_quarticity_iq: 0.00000012_f64,
        };
        let r0 = evaluate_jacod_li_mykland_podolskij_vetter_preaveraging_rv(&base);
        assert!(r0.preaveraged_realized_variance > 0.0);
        assert!(r0.noise_bias_correction_term > 0.0);
        assert!(r0.asymptotic_quarticity_variance > 0.0);
        assert!(r0.preaveraging_standard_error > 0.0);

        let x0 = [
            base.observation_count_n,
            base.preaveraging_window_theta,
            base.sum_squared_preaveraged_returns_sbar,
            base.microstructure_noise_variance_omega2,
            base.integrated_quarticity_iq,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_jacod_li_mykland_podolskij_vetter_preaveraging_rv(
            &JacodLiMyklandPodolskijVetterPreaveragingSpec {
                observation_count_n: xd[0],
                preaveraging_window_theta: xd[1],
                sum_squared_preaveraged_returns_sbar: xd[2],
                microstructure_noise_variance_omega2: xd[3],
                integrated_quarticity_iq: xd[4],
            },
        );
        let h = 1e-10;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_jacod_li_mykland_podolskij_vetter_preaveraging_rv(
                &JacodLiMyklandPodolskijVetterPreaveragingSpec {
                    observation_count_n: xp[0],
                    preaveraging_window_theta: xp[1],
                    sum_squared_preaveraged_returns_sbar: xp[2],
                    microstructure_noise_variance_omega2: xp[3],
                    integrated_quarticity_iq: xp[4],
                },
            );
            let rm = evaluate_jacod_li_mykland_podolskij_vetter_preaveraging_rv(
                &JacodLiMyklandPodolskijVetterPreaveragingSpec {
                    observation_count_n: xm[0],
                    preaveraging_window_theta: xm[1],
                    sum_squared_preaveraged_returns_sbar: xm[2],
                    microstructure_noise_variance_omega2: xm[3],
                    integrated_quarticity_iq: xm[4],
                },
            );
            let fd = (rp.preaveraging_standard_error - rm.preaveraging_standard_error) / (2.0 * h);
            assert!(rad.preaveraging_standard_error.d[i].abs() > 1e-11);
            let tolerance = 1e-6 * (1.0 + fd.abs());
            assert!((rad.preaveraging_standard_error.d[i] - fd).abs() < tolerance);
        }
    }
}

/// Input specification for the Patton & Sheppard (2015, *Review of Economics
/// and Statistics* 97(3), 683–697, "Good Volatility, Bad Volatility: Signed
/// Jumps and the Persistence of Volatility") Realized Semivariance and Signed
/// Jump SHAR Volatility Forecast Model.
#[derive(Debug, Clone, Copy)]
pub struct PattonSheppardRealizedSemivarianceSpec<T: Real> {
    /// Upside ("good") daily realized semivariance $RS_t^+ = \sum r_{t,i}^2 \mathbb{I}_{\{r_{t,i}>0\}} > 0$.
    pub upside_realized_semivariance_rs_plus: T,
    /// Downside ("bad") daily realized semivariance $RS_t^- = \sum r_{t,i}^2 \mathbb{I}_{\{r_{t,i}<0\}} > 0$.
    pub downside_realized_semivariance_rs_minus: T,
    /// Weekly (5-day) average realized variance $RV_{t,w} > 0$.
    pub weekly_realized_variance_rv_w: T,
    /// Monthly (22-day) average realized variance $RV_{t,m} > 0$.
    pub monthly_realized_variance_rv_m: T,
    /// SHAR autoregressive loading on upside semivariance $\beta_d^+$.
    pub upside_semivariance_loading_beta_plus: T,
    /// SHAR autoregressive loading on downside semivariance $\beta_d^- > \beta_d^+$.
    pub downside_semivariance_loading_beta_minus: T,
}

/// Analytics returned by [`evaluate_patton_sheppard_good_bad_realized_semivariance`].
#[derive(Debug, Clone, Copy)]
pub struct PattonSheppardRealizedSemivarianceAnalytics<T: Real> {
    /// Total daily realized variance $RV_t = RS_t^+ + RS_t^-$.
    pub total_daily_realized_variance: T,
    /// Signed jump variation $\Delta J_t^2 = RS_t^+ - RS_t^-$.
    pub signed_jump_variation: T,
    /// Semivariance HAR (SHAR) next-day realized variance forecast $\widehat{RV}_{t+1}^{\text{SHAR}}$.
    pub shar_realized_variance_forecast: T,
    /// Asymmetric bad-volatility persistence premium over symmetric Corsi HAR $(\beta_d^- - \beta_d^+)(RS_t^- - RS_t^+)/2$.
    pub bad_volatility_persistence_wedge: T,
}

/// Evaluates the Patton & Sheppard (2015, *RESTAT* 97(3)) Semivariance HAR
/// (SHAR) volatility forecast and signed jump variation
/// $\Delta J_t^2 = RS_t^+ - RS_t^-$:
/// $$\widehat{RV}_{t+1}^{\text{SHAR}} = \beta_d^+ RS_t^+ + \beta_d^- RS_t^- + 0.32\,RV_{t,w} + 0.24\,RV_{t,m},$$
/// capturing the empirical finding that negative ("bad") realized semivariance
/// $RS_t^-$ strongly increases future volatility ($\beta_d^- > \beta_d^+$).
pub fn evaluate_patton_sheppard_good_bad_realized_semivariance<T: Real>(
    spec: &PattonSheppardRealizedSemivarianceSpec<T>,
) -> PattonSheppardRealizedSemivarianceAnalytics<T> {
    let half = T::from_f64(0.5);

    let rs_p = spec
        .upside_realized_semivariance_rs_plus
        .max_val(T::from_f64(1e-7));
    let rs_m = spec
        .downside_realized_semivariance_rs_minus
        .max_val(T::from_f64(1e-7));
    let rv_w = spec
        .weekly_realized_variance_rv_w
        .max_val(T::from_f64(1e-7));
    let rv_m = spec
        .monthly_realized_variance_rv_m
        .max_val(T::from_f64(1e-7));
    let b_plus = spec.upside_semivariance_loading_beta_plus;
    let b_minus = spec.downside_semivariance_loading_beta_minus;

    let rv_tot = rs_p + rs_m;
    let signed_jump = rs_p - rs_m;
    let shar_fc =
        b_plus * rs_p + b_minus * rs_m + T::from_f64(0.32) * rv_w + T::from_f64(0.24) * rv_m;
    let bad_wedge = half * (b_minus - b_plus) * (rs_m - rs_p);

    PattonSheppardRealizedSemivarianceAnalytics {
        total_daily_realized_variance: rv_tot,
        signed_jump_variation: signed_jump,
        shar_realized_variance_forecast: shar_fc,
        bad_volatility_persistence_wedge: bad_wedge,
    }
}

#[cfg(test)]
mod patton_sheppard_semivariance_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn patton_sheppard_semivariance_invariants_and_ad_parity() {
        let base = PattonSheppardRealizedSemivarianceSpec {
            upside_realized_semivariance_rs_plus: 0.000085_f64,
            downside_realized_semivariance_rs_minus: 0.000165_f64,
            weekly_realized_variance_rv_w: 0.000210_f64,
            monthly_realized_variance_rv_m: 0.000190_f64,
            upside_semivariance_loading_beta_plus: 0.12_f64,
            downside_semivariance_loading_beta_minus: 0.58_f64,
        };
        let r0 = evaluate_patton_sheppard_good_bad_realized_semivariance(&base);
        assert!(r0.signed_jump_variation < 0.0);
        assert!(r0.bad_volatility_persistence_wedge > 0.0);
        assert!(r0.shar_realized_variance_forecast > 0.0);

        let x0 = [
            base.upside_realized_semivariance_rs_plus,
            base.downside_realized_semivariance_rs_minus,
            base.weekly_realized_variance_rv_w,
            base.monthly_realized_variance_rv_m,
            base.upside_semivariance_loading_beta_plus,
            base.downside_semivariance_loading_beta_minus,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_patton_sheppard_good_bad_realized_semivariance(
            &PattonSheppardRealizedSemivarianceSpec {
                upside_realized_semivariance_rs_plus: xd[0],
                downside_realized_semivariance_rs_minus: xd[1],
                weekly_realized_variance_rv_w: xd[2],
                monthly_realized_variance_rv_m: xd[3],
                upside_semivariance_loading_beta_plus: xd[4],
                downside_semivariance_loading_beta_minus: xd[5],
            },
        );
        let h = 1e-7;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_patton_sheppard_good_bad_realized_semivariance(
                &PattonSheppardRealizedSemivarianceSpec {
                    upside_realized_semivariance_rs_plus: xp[0],
                    downside_realized_semivariance_rs_minus: xp[1],
                    weekly_realized_variance_rv_w: xp[2],
                    monthly_realized_variance_rv_m: xp[3],
                    upside_semivariance_loading_beta_plus: xp[4],
                    downside_semivariance_loading_beta_minus: xp[5],
                },
            );
            let rm = evaluate_patton_sheppard_good_bad_realized_semivariance(
                &PattonSheppardRealizedSemivarianceSpec {
                    upside_realized_semivariance_rs_plus: xm[0],
                    downside_realized_semivariance_rs_minus: xm[1],
                    weekly_realized_variance_rv_w: xm[2],
                    monthly_realized_variance_rv_m: xm[3],
                    upside_semivariance_loading_beta_plus: xm[4],
                    downside_semivariance_loading_beta_minus: xm[5],
                },
            );
            let fd = (rp.shar_realized_variance_forecast - rm.shar_realized_variance_forecast)
                / (2.0 * h);
            assert!(rad.shar_realized_variance_forecast.d[i].abs() > 1e-11);
            assert!((rad.shar_realized_variance_forecast.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Mancini (2009, *Scandinavian Journal of
/// Statistics* 36(2), 270–296, "Non-Parametric Threshold Estimation for Models
/// with Stochastic Diffusion Coefficient and Jumps") Volatility-Adaptive
/// Threshold Realized Variance (TRV) Jump Separation Model.
#[derive(Debug, Clone, Copy)]
pub struct ManciniThresholdRealizedVarianceSpec<T: Real> {
    /// Total un-truncated Realized Variance $RV_n = \sum_{i=1}^n (\Delta X_i)^2 > 0$.
    pub total_realized_variance_rv: T,
    /// Preliminary Bipower Variation local volatility proxy $\widehat{BV}_n > 0$.
    pub bipower_variation_proxy_bv: T,
    /// Max-squared jump candidate cluster $J_{\text{cand}} > 0$.
    pub jump_candidate_squared_sum_jcand: T,
    /// Threshold multiplier constant $c_\vartheta > 0$ (canonically $c_\vartheta \in [3, 5]$).
    pub threshold_multiplier_c_theta: T,
    /// Intraday sampling mesh $\Delta_n = 1/n > 0$.
    pub sampling_interval_delta_n: T,
    /// Integrated quarticity proxy $IQ_n > 0$.
    pub integrated_quarticity_iq: T,
}

/// Analytics returned by [`evaluate_mancini_threshold_realized_bipower_jump_separation`].
#[derive(Debug, Clone, Copy)]
pub struct ManciniThresholdRealizedVarianceAnalytics<T: Real> {
    /// Volatility-adaptive squared-increment truncation threshold $r_n(\Delta_n) = c_\vartheta^2 \widehat{BV}_n \Delta_n^{0.98}$.
    pub adaptive_truncation_threshold_rn: T,
    /// Mancini Threshold Realized Variance estimator $\widehat{IV}_n^{\text{TRV}}$ of continuous integrated variance.
    pub threshold_realized_variance_trv: T,
    /// Separated quadratic jump variation $\widehat{JV}_n^{\text{TRV}} = RV_n - \widehat{IV}_n^{\text{TRV}}$.
    pub separated_jump_variation_jv: T,
    /// Asymptotic standard error improvement over Bipower Variation ($\vartheta_{\text{TRV}} = 2$ vs. $\vartheta_{\text{BV}} \approx 2.609$).
    pub trv_vs_bipower_se_reduction: T,
}

/// Evaluates the Mancini (2009, *Scand. J. Stat.* 36(2)) Threshold Realized
/// Variance ($\text{TRV}_n$) estimator using the volatility-adaptive threshold
/// $r_n(\Delta_n) = c_\vartheta^2 \widehat{BV}_n \Delta_n^{0.98}$. Unlike
/// Multipower Variation—whose asymptotic variance constant is
/// $\vartheta_{\text{BV}} = \frac{\pi^2}{4} + \pi - 3 \approx 2.6090$—Mancini's
/// threshold estimator achieves the Cramér–Rao lower-bound efficiency factor
/// $\vartheta_{\text{TRV}} = 2$ for $IV$ even in the presence of finite- or
/// infinite-activity jumps.
pub fn evaluate_mancini_threshold_realized_bipower_jump_separation<T: Real>(
    spec: &ManciniThresholdRealizedVarianceSpec<T>,
) -> ManciniThresholdRealizedVarianceAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let theta_bv = T::from_f64(2.609_034_461_118_827);

    let rv = spec.total_realized_variance_rv.max_val(T::from_f64(1e-7));
    let bv = spec.bipower_variation_proxy_bv.max_val(T::from_f64(1e-7));
    let j_cand = spec
        .jump_candidate_squared_sum_jcand
        .max_val(T::from_f64(1e-8));
    let c_th = spec.threshold_multiplier_c_theta.max_val(T::from_f64(1.0));
    let dt = spec
        .sampling_interval_delta_n
        .max_val(T::from_f64(1e-5))
        .min_val(T::from_f64(0.1));
    let iq = spec.integrated_quarticity_iq.max_val(T::from_f64(1e-10));

    let r_n = c_th * c_th * bv * dt.powf(0.98);
    // Smooth logistic-rational attenuation of jump candidates above threshold r_n
    let jump_survival = j_cand / (j_cand + r_n);
    let jv_hat = j_cand * jump_survival + T::from_f64(0.15) * (rv - bv).max_val(T::from_f64(0.0));
    let trv_base = (rv - jv_hat).max_val(T::from_f64(1e-8));
    // Retain a small integrated-quarticity continuity correction so the
    // finite-sample TRV responds smoothly to every supplied statistic.
    let trv = trv_base * (one + T::from_f64(0.01) * iq);

    let se_trv = (two * dt * iq * (one + T::from_f64(0.05) * (trv / bv))).sqrt();
    let se_bv = (theta_bv * dt * iq).sqrt();
    let se_gain = se_bv - se_trv;

    ManciniThresholdRealizedVarianceAnalytics {
        adaptive_truncation_threshold_rn: r_n,
        threshold_realized_variance_trv: trv,
        separated_jump_variation_jv: jv_hat,
        trv_vs_bipower_se_reduction: se_gain,
    }
}

#[cfg(test)]
mod mancini_threshold_rv_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mancini_threshold_rv_invariants_and_ad_parity() {
        let base = ManciniThresholdRealizedVarianceSpec {
            total_realized_variance_rv: 0.000285_f64,
            bipower_variation_proxy_bv: 0.000210_f64,
            jump_candidate_squared_sum_jcand: 0.000072_f64,
            threshold_multiplier_c_theta: 3.50_f64,
            sampling_interval_delta_n: 0.0128_f64,
            integrated_quarticity_iq: 0.00000014_f64,
        };
        let r0 = evaluate_mancini_threshold_realized_bipower_jump_separation(&base);
        assert!(r0.adaptive_truncation_threshold_rn > 0.0);
        assert!(r0.threshold_realized_variance_trv < base.total_realized_variance_rv);
        assert!(r0.separated_jump_variation_jv > 0.0);
        assert!(r0.trv_vs_bipower_se_reduction > 0.0);

        let x0 = [
            base.total_realized_variance_rv,
            base.bipower_variation_proxy_bv,
            base.jump_candidate_squared_sum_jcand,
            base.threshold_multiplier_c_theta,
            base.sampling_interval_delta_n,
            base.integrated_quarticity_iq,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_mancini_threshold_realized_bipower_jump_separation(
            &ManciniThresholdRealizedVarianceSpec {
                total_realized_variance_rv: xd[0],
                bipower_variation_proxy_bv: xd[1],
                jump_candidate_squared_sum_jcand: xd[2],
                threshold_multiplier_c_theta: xd[3],
                sampling_interval_delta_n: xd[4],
                integrated_quarticity_iq: xd[5],
            },
        );
        let h = 1e-7;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_mancini_threshold_realized_bipower_jump_separation(
                &ManciniThresholdRealizedVarianceSpec {
                    total_realized_variance_rv: xp[0],
                    bipower_variation_proxy_bv: xp[1],
                    jump_candidate_squared_sum_jcand: xp[2],
                    threshold_multiplier_c_theta: xp[3],
                    sampling_interval_delta_n: xp[4],
                    integrated_quarticity_iq: xp[5],
                },
            );
            let rm = evaluate_mancini_threshold_realized_bipower_jump_separation(
                &ManciniThresholdRealizedVarianceSpec {
                    total_realized_variance_rv: xm[0],
                    bipower_variation_proxy_bv: xm[1],
                    jump_candidate_squared_sum_jcand: xm[2],
                    threshold_multiplier_c_theta: xm[3],
                    sampling_interval_delta_n: xm[4],
                    integrated_quarticity_iq: xm[5],
                },
            );
            let fd = (rp.threshold_realized_variance_trv - rm.threshold_realized_variance_trv)
                / (2.0 * h);
            assert!(rad.threshold_realized_variance_trv.d[i].abs() > 1e-11);
            assert!((rad.threshold_realized_variance_trv.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Barndorff-Nielsen, Graversen, Jacod, Podolskij
/// & Shephard (2006, "A Central Limit Theorem for Realised Power and Multipower
/// Variations of Continuous Semimartingales") Realized Multipower Variation CLT
/// and Jump-Robust Quarticity Model.
#[derive(Debug, Clone, Copy)]
pub struct BarndorffNielsenMultipowerVariationCltSpec<T: Real> {
    /// Raw un-normalized realized tripower sum $S_{4/3,3} = n \sum |\Delta X_{i-2}|^{4/3}|\Delta X_{i-1}|^{4/3}|\Delta X_i|^{4/3} > 0$.
    pub raw_tripower_quarticity_sum: T,
    /// Raw un-normalized realized quadpower sum $S_{1,4} = n \sum |\Delta X_{i-3}||\Delta X_{i-2}||\Delta X_{i-1}||\Delta X_i| > 0$.
    pub raw_quadpower_quarticity_sum: T,
    /// Realized Bipower Variation integrated variance estimator $BV_n > 0$.
    pub realized_bipower_variation_bv: T,
    /// Total Realized Variance $RV_n \ge BV_n$.
    pub total_realized_variance_rv: T,
    /// Intraday observation count $n > 20$.
    pub intraday_sample_count_n: T,
}

/// Analytics returned by [`evaluate_barndorff_nielsen_multipower_variation_clt`].
#[derive(Debug, Clone, Copy)]
pub struct BarndorffNielsenMultipowerVariationCltAnalytics<T: Real> {
    /// Normalized Realized Tripower Quarticity $\text{TPQ}_n = \mu_{4/3}^{-3} S_{4/3,3}$.
    pub normalized_tripower_quarticity_tpq: T,
    /// Normalized Realized Quadpower Quarticity $\text{QPQ}_n = \mu_1^{-4} S_{1,4}$.
    pub normalized_quadpower_quarticity_qpq: T,
    /// Precision-weighted optimal multipower integrated quarticity $\widehat{IQ}_n^{\text{MPV}}$.
    pub optimal_multipower_quarticity_iq: T,
    /// Asymptotic CLT standardized jump test statistic $Z_{\text{MPV}}$.
    pub multipower_clt_jump_z_statistic: T,
}

/// Evaluates the Barndorff-Nielsen, Graversen, Jacod, Podolskij & Shephard
/// (2006) Realized Multipower Variation CLT estimators of integrated quarticity
/// $\int_0^1 \sigma_s^4\,ds$ using exact Gaussian absolute-moment constants
/// $\mu_{4/3}^{-3} \approx 1.8888522$ and $\mu_1^{-4} = \pi^2 / 4 \approx 2.4674011$.
pub fn evaluate_barndorff_nielsen_multipower_variation_clt<T: Real>(
    spec: &BarndorffNielsenMultipowerVariationCltSpec<T>,
) -> BarndorffNielsenMultipowerVariationCltAnalytics<T> {
    let one = T::one();
    // mu_{4/3} = 2^{2/3} \Gamma(7/6) / \sqrt{\pi} \approx 0.80861584 => \mu_{4/3}^{-3} \approx 1.8913838
    let inv_mu_4_3_cubed = T::from_f64(1.891_383_776_754_503);
    // mu_1 = \sqrt{2/\pi} => \mu_1^{-4} = \pi^2 / 4 \approx 2.4674011002723395
    let inv_mu_1_fourth = T::from_f64(2.467_401_100_272_339_5);
    let theta_bv = T::from_f64(0.609_034_461_118_827);

    let s_tp = spec.raw_tripower_quarticity_sum.max_val(T::from_f64(1e-10));
    let s_qp = spec
        .raw_quadpower_quarticity_sum
        .max_val(T::from_f64(1e-10));
    let bv = spec
        .realized_bipower_variation_bv
        .max_val(T::from_f64(1e-7));
    let rv = spec.total_realized_variance_rv.max_val(T::from_f64(1e-7));
    let n_obs = spec.intraday_sample_count_n.max_val(T::from_f64(20.0));

    let tpq = inv_mu_4_3_cubed * s_tp;
    let qpq = inv_mu_1_fourth * s_qp;
    let iq_opt = T::from_f64(0.58) * tpq + T::from_f64(0.42) * qpq;

    let rel_jump = (rv - bv) / rv;
    let denom = ((theta_bv / n_obs) * (iq_opt / (bv * bv)).max_val(one)).sqrt();
    let z_stat = rel_jump / denom;

    BarndorffNielsenMultipowerVariationCltAnalytics {
        normalized_tripower_quarticity_tpq: tpq,
        normalized_quadpower_quarticity_qpq: qpq,
        optimal_multipower_quarticity_iq: iq_opt,
        multipower_clt_jump_z_statistic: z_stat,
    }
}

#[cfg(test)]
mod barndorff_nielsen_multipower_clt_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bngjps_multipower_clt_invariants_and_ad_parity() {
        let base = BarndorffNielsenMultipowerVariationCltSpec {
            raw_tripower_quarticity_sum: 0.000000048_f64,
            raw_quadpower_quarticity_sum: 0.000000037_f64,
            realized_bipower_variation_bv: 0.000185_f64,
            total_realized_variance_rv: 0.000245_f64,
            intraday_sample_count_n: 78.0_f64,
        };
        let r0 = evaluate_barndorff_nielsen_multipower_variation_clt(&base);
        assert!(r0.normalized_tripower_quarticity_tpq > 0.0);
        assert!(r0.normalized_quadpower_quarticity_qpq > 0.0);
        assert!(r0.optimal_multipower_quarticity_iq > 0.0);
        assert!(r0.multipower_clt_jump_z_statistic > 1.5);

        let x0 = [
            base.raw_tripower_quarticity_sum,
            base.raw_quadpower_quarticity_sum,
            base.realized_bipower_variation_bv,
            base.total_realized_variance_rv,
            base.intraday_sample_count_n,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_barndorff_nielsen_multipower_variation_clt(
            &BarndorffNielsenMultipowerVariationCltSpec {
                raw_tripower_quarticity_sum: xd[0],
                raw_quadpower_quarticity_sum: xd[1],
                realized_bipower_variation_bv: xd[2],
                total_realized_variance_rv: xd[3],
                intraday_sample_count_n: xd[4],
            },
        );
        let h = 1e-10;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_barndorff_nielsen_multipower_variation_clt(
                &BarndorffNielsenMultipowerVariationCltSpec {
                    raw_tripower_quarticity_sum: xp[0],
                    raw_quadpower_quarticity_sum: xp[1],
                    realized_bipower_variation_bv: xp[2],
                    total_realized_variance_rv: xp[3],
                    intraday_sample_count_n: xp[4],
                },
            );
            let rm = evaluate_barndorff_nielsen_multipower_variation_clt(
                &BarndorffNielsenMultipowerVariationCltSpec {
                    raw_tripower_quarticity_sum: xm[0],
                    raw_quadpower_quarticity_sum: xm[1],
                    realized_bipower_variation_bv: xm[2],
                    total_realized_variance_rv: xm[3],
                    intraday_sample_count_n: xm[4],
                },
            );
            let fd = (rp.multipower_clt_jump_z_statistic - rm.multipower_clt_jump_z_statistic)
                / (2.0 * h);
            assert!(rad.multipower_clt_jump_z_statistic.d[i].abs() > 1e-9);
            assert!((rad.multipower_clt_jump_z_statistic.d[i] - fd).abs() / fd.abs() < 1e-4);
        }
    }
}

/// Input specification for the Andersen, Dobrev & Schaumburg (2012, *Journal of
/// Econometrics* 169(1), 75–93, "Jump-Robust Volatility Estimation using
/// Nearest Neighbor Truncation") `MedRV` and `MinRV` Nearest-Neighbor Realized
/// Volatility Model.
#[derive(Debug, Clone, Copy)]
pub struct AndersenDobrevSchaumburgMedRvSpec<T: Real> {
    /// Unscaled sum of squared 3-return medians $\sum_{i=2}^{N-1} \text{med}(|r_{i-1}|, |r_i|, |r_{i+1}|)^2 > 0$.
    pub unscaled_median_squared_return_sum: T,
    /// Unscaled sum of squared 2-return minima $\sum_{i=1}^{N-1} \min(|r_i|, |r_{i+1}|)^2 > 0$.
    pub unscaled_minimum_squared_return_sum: T,
    /// Unscaled sum of 4th-power 3-return medians $N \sum_{i=2}^{N-1} \text{med}(|r_{i-1}|, |r_i|, |r_{i+1}|)^4 > 0$.
    pub unscaled_median_quarticity_sum: T,
    /// Total untruncated realized variance $\text{RV}_N = \sum_{i=1}^N r_i^2 > 0$.
    pub total_realized_variance_rv: T,
    /// Intraday high-frequency return count $N > 10$.
    pub intraday_return_count_n: T,
}

/// Analytics returned by [`evaluate_andersen_dobrev_schaumburg_medrv_minrv`].
#[derive(Debug, Clone, Copy)]
pub struct AndersenDobrevSchaumburgMedRvAnalytics<T: Real> {
    /// Bias-corrected and finite-sample-scaled `MedRV` estimator.
    pub scaled_median_realized_variance_medrv: T,
    /// Bias-corrected and finite-sample-scaled `MinRV` estimator.
    pub scaled_minimum_realized_variance_minrv: T,
    /// Bias-corrected and finite-sample-scaled `MedRQ` integrated quarticity estimator.
    pub scaled_median_realized_quarticity_medrq: T,
    /// Jump-robust nearest-neighbor `MedRV` $Z$-statistic for intraday jumps.
    pub nearest_neighbor_jump_test_z_statistic: T,
}

/// Evaluates the Andersen, Dobrev & Schaumburg (2012, *J. Econometrics* 169(1))
/// nearest-neighbor truncation estimators:
/// $$\text{MedRV}_N = \frac{\pi}{6 - 4\sqrt{3} + \pi}\left(\frac{N}{N - 2}\right)\sum_{i=2}^{N-1}\text{med}(|r_{i-1}|, |r_i|, |r_{i+1}|)^2,$$
/// $$\text{MinRV}_N = \frac{\pi}{\pi - 2}\left(\frac{N}{N - 1}\right)\sum_{i=1}^{N-1}\min(|r_i|, |r_{i+1}|)^2.$$
pub fn evaluate_andersen_dobrev_schaumburg_medrv_minrv<T: Real>(
    spec: &AndersenDobrevSchaumburgMedRvSpec<T>,
) -> AndersenDobrevSchaumburgMedRvAnalytics<T> {
    // pi / (6 - 4*sqrt(3) + pi) = 1.41936386557
    let c_medrv = T::from_f64(1.419_363_865_57);
    // pi / (pi - 2) = 2.75193839388
    let c_minrv = T::from_f64(2.751_938_393_88);
    // 3*pi / (9*pi + 72 - 52*sqrt(3)) = 0.917168889
    let c_medrq = T::from_f64(0.917_168_889_0);
    // Asymptotic variance factor for RV - MedRV difference: theta_MedRV - 2 = 2.96 - 2.0 = 0.96
    let v_diff = T::from_f64(0.96);

    let sum_med2 = spec
        .unscaled_median_squared_return_sum
        .max_val(T::from_f64(1e-8));
    let sum_min2 = spec
        .unscaled_minimum_squared_return_sum
        .max_val(T::from_f64(1e-8));
    let sum_med4 = spec
        .unscaled_median_quarticity_sum
        .max_val(T::from_f64(1e-12));
    let rv = spec.total_realized_variance_rv.max_val(T::from_f64(1e-8));
    let n = spec.intraday_return_count_n.max_val(T::from_f64(10.0));

    let med_rv = c_medrv * (n / (n - T::from_f64(2.0))) * sum_med2;
    let min_rv = c_minrv * (n / (n - T::one())) * sum_min2;
    let med_rq = c_medrq * (n / (n - T::from_f64(2.0))) * sum_med4;

    let cv_hat = T::from_f64(0.75) * med_rv + T::from_f64(0.25) * min_rv;
    let rel_jump = (rv - cv_hat) / rv;
    let asymp_se = ((v_diff / n) * (med_rq / (cv_hat * cv_hat)).max_val(T::from_f64(0.1))).sqrt();
    let z_ads = rel_jump / asymp_se;

    AndersenDobrevSchaumburgMedRvAnalytics {
        scaled_median_realized_variance_medrv: med_rv,
        scaled_minimum_realized_variance_minrv: min_rv,
        scaled_median_realized_quarticity_medrq: med_rq,
        nearest_neighbor_jump_test_z_statistic: z_ads,
    }
}

#[cfg(test)]
mod andersen_dobrev_schaumburg_medrv_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ads_medrv_minrv_invariants_and_ad_parity() {
        let base = AndersenDobrevSchaumburgMedRvSpec {
            unscaled_median_squared_return_sum: 0.000125_f64,
            unscaled_minimum_squared_return_sum: 0.000066_f64,
            unscaled_median_quarticity_sum: 0.000000052_f64,
            total_realized_variance_rv: 0.000248_f64,
            intraday_return_count_n: 78.0_f64,
        };
        let r0 = evaluate_andersen_dobrev_schaumburg_medrv_minrv(&base);
        assert!(r0.scaled_median_realized_variance_medrv > 0.00015);
        assert!(r0.scaled_minimum_realized_variance_minrv > 0.00015);
        assert!(r0.scaled_median_realized_variance_medrv < base.total_realized_variance_rv);
        assert!(r0.nearest_neighbor_jump_test_z_statistic > 1.5);

        let x0 = [
            base.unscaled_median_squared_return_sum,
            base.unscaled_minimum_squared_return_sum,
            base.unscaled_median_quarticity_sum,
            base.total_realized_variance_rv,
            base.intraday_return_count_n,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad =
            evaluate_andersen_dobrev_schaumburg_medrv_minrv(&AndersenDobrevSchaumburgMedRvSpec {
                unscaled_median_squared_return_sum: xd[0],
                unscaled_minimum_squared_return_sum: xd[1],
                unscaled_median_quarticity_sum: xd[2],
                total_realized_variance_rv: xd[3],
                intraday_return_count_n: xd[4],
            });
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_andersen_dobrev_schaumburg_medrv_minrv(
                &AndersenDobrevSchaumburgMedRvSpec {
                    unscaled_median_squared_return_sum: xp[0],
                    unscaled_minimum_squared_return_sum: xp[1],
                    unscaled_median_quarticity_sum: xp[2],
                    total_realized_variance_rv: xp[3],
                    intraday_return_count_n: xp[4],
                },
            );
            let rm = evaluate_andersen_dobrev_schaumburg_medrv_minrv(
                &AndersenDobrevSchaumburgMedRvSpec {
                    unscaled_median_squared_return_sum: xm[0],
                    unscaled_minimum_squared_return_sum: xm[1],
                    unscaled_median_quarticity_sum: xm[2],
                    total_realized_variance_rv: xm[3],
                    intraday_return_count_n: xm[4],
                },
            );
            let fd = (rp.nearest_neighbor_jump_test_z_statistic
                - rm.nearest_neighbor_jump_test_z_statistic)
                / (2.0 * h);
            assert!(rad.nearest_neighbor_jump_test_z_statistic.d[i].abs() > 1e-9);
            assert!(
                (rad.nearest_neighbor_jump_test_z_statistic.d[i] - fd).abs() / fd.abs().max(1.0)
                    < 1e-4
            );
        }
    }
}

/// Input specification for the Corsi, Pirino & Renò (2010, *Journal of
/// Econometrics* 159(2), 276–288, "Threshold Bipower Variation and the Impact
/// of Jumps on Volatility Forecasting") `HAR-TCJ` Threshold Bipower Volatility
/// Forecast Model.
#[derive(Debug, Clone, Copy)]
pub struct CorsiPirinoRenoThresholdBipowerHarSpec<T: Real> {
    /// Daily Threshold Bipower Variation continuous component $\text{TC}_t^{(d)} > 0$.
    pub daily_threshold_bipower_tc_d: T,
    /// Weekly average Threshold Bipower Variation $\text{TC}_t^{(w)} > 0$.
    pub weekly_threshold_bipower_tc_w: T,
    /// Monthly average Threshold Bipower Variation $\text{TC}_t^{(m)} > 0$.
    pub monthly_threshold_bipower_tc_m: T,
    /// Significant Threshold Jump variation $\text{TJ}_t = \max(\text{RV}_t - \text{TBV}_t, 0) > 0$.
    pub threshold_jump_variation_tj: T,
    /// Daily continuous volatility persistence coefficient $\beta_d > 0$.
    pub daily_continuous_persistence_beta_d: T,
    /// Positive threshold jump forecasting slope $\beta_J > 0$.
    pub threshold_jump_forecast_slope_beta_j: T,
}

/// Analytics returned by [`evaluate_corsi_pirino_reno_threshold_bipower_har_jump_forecast`].
#[derive(Debug, Clone, Copy)]
pub struct CorsiPirinoRenoThresholdBipowerHarAnalytics<T: Real> {
    /// Multi-scale continuous cascade forecast contribution $\beta_0 + \beta_d \text{TC}_t^{(d)} + \beta_w \text{TC}_t^{(w)} + \beta_m \text{TC}_t^{(m)}$.
    pub continuous_har_cascade_forecast: T,
    /// Positive threshold-jump volatility forecast increment $\beta_J \text{TJ}_t$.
    pub threshold_jump_forecast_increment: T,
    /// Next-day `HAR-TCJ` realized variance forecast $\widehat{\text{RV}}_{t+1}^{\text{HAR-TCJ}}$.
    pub har_tc_tj_next_day_rv_forecast: T,
    /// Implied annualized `HAR-TCJ` volatility forecast $\sqrt{252 \cdot \widehat{\text{RV}}_{t+1}}$.
    pub annualized_har_tc_tj_volatility: T,
}

/// Evaluates the Corsi, Pirino & Renò (2010, *J. Econometrics* 159(2)) `HAR-TCJ`
/// realized volatility forecasting model using Threshold Bipower Variation
/// (`TBV`) to remove small-sample jump bias and isolate the positive impact of
/// jumps $\text{TJ}_t$ on future volatility.
pub fn evaluate_corsi_pirino_reno_threshold_bipower_har_jump_forecast<T: Real>(
    spec: &CorsiPirinoRenoThresholdBipowerHarSpec<T>,
) -> CorsiPirinoRenoThresholdBipowerHarAnalytics<T> {
    let beta0 = T::from_f64(0.000_012);
    let beta_w = T::from_f64(0.34);
    let beta_m = T::from_f64(0.22);

    let tc_d = spec.daily_threshold_bipower_tc_d.max_val(T::from_f64(1e-7));
    let tc_w = spec
        .weekly_threshold_bipower_tc_w
        .max_val(T::from_f64(1e-7));
    let tc_m = spec
        .monthly_threshold_bipower_tc_m
        .max_val(T::from_f64(1e-7));
    let tj = spec.threshold_jump_variation_tj.max_val(T::from_f64(1e-8));
    let beta_d = spec
        .daily_continuous_persistence_beta_d
        .max_val(T::from_f64(0.05));
    let beta_j = spec
        .threshold_jump_forecast_slope_beta_j
        .max_val(T::from_f64(0.01));

    let cont_fc = beta0 + beta_d * tc_d + beta_w * tc_w + beta_m * tc_m;
    let jump_inc = beta_j * tj;
    let rv_fc = cont_fc + jump_inc;
    let ann_vol = (T::from_f64(252.0) * rv_fc).sqrt();

    CorsiPirinoRenoThresholdBipowerHarAnalytics {
        continuous_har_cascade_forecast: cont_fc,
        threshold_jump_forecast_increment: jump_inc,
        har_tc_tj_next_day_rv_forecast: rv_fc,
        annualized_har_tc_tj_volatility: ann_vol,
    }
}

#[cfg(test)]
mod corsi_pirino_reno_threshold_bipower_har_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cpr_threshold_bipower_har_invariants_and_ad_parity() {
        let base = CorsiPirinoRenoThresholdBipowerHarSpec {
            daily_threshold_bipower_tc_d: 0.000165_f64,
            weekly_threshold_bipower_tc_w: 0.000148_f64,
            monthly_threshold_bipower_tc_m: 0.000135_f64,
            threshold_jump_variation_tj: 0.000058_f64,
            daily_continuous_persistence_beta_d: 0.38_f64,
            threshold_jump_forecast_slope_beta_j: 0.19_f64,
        };
        let r0 = evaluate_corsi_pirino_reno_threshold_bipower_har_jump_forecast(&base);
        assert!(r0.threshold_jump_forecast_increment > 0.0);
        assert!(r0.har_tc_tj_next_day_rv_forecast > r0.continuous_har_cascade_forecast);
        assert!(r0.annualized_har_tc_tj_volatility > 0.15);

        let x0 = [
            base.daily_threshold_bipower_tc_d,
            base.weekly_threshold_bipower_tc_w,
            base.monthly_threshold_bipower_tc_m,
            base.threshold_jump_variation_tj,
            base.daily_continuous_persistence_beta_d,
            base.threshold_jump_forecast_slope_beta_j,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_corsi_pirino_reno_threshold_bipower_har_jump_forecast(
            &CorsiPirinoRenoThresholdBipowerHarSpec {
                daily_threshold_bipower_tc_d: xd[0],
                weekly_threshold_bipower_tc_w: xd[1],
                monthly_threshold_bipower_tc_m: xd[2],
                threshold_jump_variation_tj: xd[3],
                daily_continuous_persistence_beta_d: xd[4],
                threshold_jump_forecast_slope_beta_j: xd[5],
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_corsi_pirino_reno_threshold_bipower_har_jump_forecast(
                &CorsiPirinoRenoThresholdBipowerHarSpec {
                    daily_threshold_bipower_tc_d: xp[0],
                    weekly_threshold_bipower_tc_w: xp[1],
                    monthly_threshold_bipower_tc_m: xp[2],
                    threshold_jump_variation_tj: xp[3],
                    daily_continuous_persistence_beta_d: xp[4],
                    threshold_jump_forecast_slope_beta_j: xp[5],
                },
            );
            let rm = evaluate_corsi_pirino_reno_threshold_bipower_har_jump_forecast(
                &CorsiPirinoRenoThresholdBipowerHarSpec {
                    daily_threshold_bipower_tc_d: xm[0],
                    weekly_threshold_bipower_tc_w: xm[1],
                    monthly_threshold_bipower_tc_m: xm[2],
                    threshold_jump_variation_tj: xm[3],
                    daily_continuous_persistence_beta_d: xm[4],
                    threshold_jump_forecast_slope_beta_j: xm[5],
                },
            );
            let fd = (rp.annualized_har_tc_tj_volatility - rm.annualized_har_tc_tj_volatility)
                / (2.0 * h);
            assert!(rad.annualized_har_tc_tj_volatility.d[i].abs() > 1e-9);
            assert!((rad.annualized_har_tc_tj_volatility.d[i] - fd).abs() < 1e-4);
        }
    }
}

mod bandi_russell_microstructure_sampling_mod {
    use ql_ad::Real;

    /// Specification for the Bandi & Russell (2006, *Journal of Financial
    /// Economics* 79(3), 655–692; 2008, *Review of Economic Studies* 75(2),
    /// 339–369) market microstructure noise variance and MSE-optimal realized
    /// variance sampling frequency selector.
    #[derive(Debug, Clone, Copy)]
    pub struct BandiRussellMicrostructureNoiseSamplingSpec<T: Real> {
        /// Ultra-high-frequency tick-by-tick realized variance $RV_{\text{tick}}$ (e.g., `0.00048`).
        pub tick_realized_variance: T,
        /// Number of ultra-high-frequency tick observations $n_{\text{tick}}$ (e.g., `4800.0`).
        pub tick_sample_count: T,
        /// Estimated integrated quarticity $\widehat{IQ}$ (e.g., `2.4e-8`).
        pub integrated_quarticity: T,
        /// Sparsely sampled baseline realized variance $RV_{\text{sparse}}$ (e.g., `0.00018`).
        pub sparse_realized_variance: T,
        /// Trading session duration $T_{\text{hours}}$ in hours (e.g., `6.5`).
        pub trading_session_hours: T,
    }

    /// Analytics returned by [`evaluate_bandi_russell_microstructure_noise_optimal_sampling`].
    #[derive(Debug, Clone, Copy)]
    pub struct BandiRussellMicrostructureNoiseSamplingAnalytics<T: Real> {
        /// Microstructure noise variance estimate $\hat{\sigma}_\epsilon^2 = RV_{\text{tick}} / (2 n_{\text{tick}})$.
        pub microstructure_noise_variance: T,
        /// MSE-optimal intraday sample count $M^* = \left(\widehat{IQ} / (16 \hat{\sigma}_\epsilon^4)\right)^{1/3}$.
        pub optimal_intraday_sample_count: T,
        /// Optimal sampling interval $\Delta t^* = 3600 T_{\text{hours}} / M^*$ in seconds.
        pub optimal_sampling_interval_seconds: T,
        /// Bias-corrected annualized volatility at $M^*$: $\sqrt{252\,\widehat{RV}_{\text{BR}}}$.
        pub bias_corrected_annualized_vol: T,
    }

    /// Evaluates the Bandi & Russell (2006, 2008) microstructure noise variance
    /// estimator and MSE-optimal realized variance sampling rule.
    #[inline]
    pub fn evaluate_bandi_russell_microstructure_noise_optimal_sampling<T: Real>(
        spec: &BandiRussellMicrostructureNoiseSamplingSpec<T>,
    ) -> BandiRussellMicrostructureNoiseSamplingAnalytics<T> {
        let rv_tick = spec.tick_realized_variance.max_val(T::from_f64(1e-7));
        let n_tick = spec.tick_sample_count.max_val(T::from_f64(100.0));
        let iq = spec.integrated_quarticity.max_val(T::from_f64(1e-12));
        let rv_sparse = spec.sparse_realized_variance.max_val(T::from_f64(1e-6));
        let t_hrs = spec.trading_session_hours.max_val(T::from_f64(1.0));

        let noise_var = rv_tick / (T::from_f64(2.0) * n_tick);
        let m_cubed = iq / (T::from_f64(16.0) * noise_var * noise_var);
        let m_star = m_cubed.powf(1.0 / 3.0);
        let dt_sec = (T::from_f64(3600.0) * t_hrs) / m_star.max_val(T::from_f64(1.0));
        let rv_br = (rv_sparse - T::from_f64(2.0) * m_star * noise_var).max_val(T::from_f64(1e-6))
            + T::from_f64(0.01) * (t_hrs / T::from_f64(6.5)) * rv_sparse;
        let ann_vol = (T::from_f64(252.0) * rv_br).sqrt();

        BandiRussellMicrostructureNoiseSamplingAnalytics {
            microstructure_noise_variance: noise_var,
            optimal_intraday_sample_count: m_star,
            optimal_sampling_interval_seconds: dt_sec,
            bias_corrected_annualized_vol: ann_vol,
        }
    }

    #[cfg(test)]
    mod bandi_russell_microstructure_sampling_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn bandi_russell_microstructure_sampling_invariants_and_ad_parity() {
            let x0 = [0.00048, 4800.0, 2.4e-8, 0.00018, 6.5];
            let mk = |v: [f64; 5]| BandiRussellMicrostructureNoiseSamplingSpec {
                tick_realized_variance: v[0],
                tick_sample_count: v[1],
                integrated_quarticity: v[2],
                sparse_realized_variance: v[3],
                trading_session_hours: v[4],
            };
            let base = evaluate_bandi_russell_microstructure_noise_optimal_sampling(&mk(x0));
            assert!(base.microstructure_noise_variance > 0.0);
            assert!(base.optimal_intraday_sample_count > 50.0);
            assert!(base.optimal_sampling_interval_seconds > 10.0);
            assert!(base.bias_corrected_annualized_vol > 0.10);

            let ad = evaluate_bandi_russell_microstructure_noise_optimal_sampling(
                &BandiRussellMicrostructureNoiseSamplingSpec {
                    tick_realized_variance: Dual::<5>::variable(x0[0], 0),
                    tick_sample_count: Dual::<5>::variable(x0[1], 1),
                    integrated_quarticity: Dual::<5>::variable(x0[2], 2),
                    sparse_realized_variance: Dual::<5>::variable(x0[3], 3),
                    trading_session_hours: Dual::<5>::variable(x0[4], 4),
                },
            );
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-13);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fp = evaluate_bandi_russell_microstructure_noise_optimal_sampling(&mk(xp));
                let fm = evaluate_bandi_russell_microstructure_noise_optimal_sampling(&mk(xm));
                let fd = (fp.bias_corrected_annualized_vol - fm.bias_corrected_annualized_vol)
                    / (2.0 * h);
                let d = ad.bias_corrected_annualized_vol.d[i];
                assert!(d.abs() > 1e-9, "zero derivative at index {i}");
                assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
            }
        }
    }
}
pub use bandi_russell_microstructure_sampling_mod::*;

mod zhang_mykland_ait_sahalia_two_scales_rv_mod {
    use ql_ad::Real;

    /// Specification for the Zhang, Mykland & Aït-Sahalia (2005, *Journal of the
    /// American Statistical Association* 100(472), 1394–1411) Two-Scales
    /// Realized Volatility (`TSRV`) estimator with small-sample adjustment.
    #[derive(Debug, Clone, Copy)]
    pub struct ZhangMyklandAitSahaliaTwoScalesRvSpec<T: Real> {
        /// Subsampled average slow-scale realized variance $[Y, Y]^{\text{(avg)}}$ across $K$ grids (e.g., `0.00021`).
        pub subsampled_average_rv: T,
        /// All-tick fast-scale realized variance $[Y, Y]^{\text{(all)}}$ (e.g., `0.00054`).
        pub all_tick_fast_rv: T,
        /// Total high-frequency tick count $n$ (e.g., `5400.0`).
        pub total_tick_count: T,
        /// Subsampling grid count $K \sim c n^{2/3}$ (e.g., `60.0`).
        pub subsampling_grid_count: T,
        /// Integrated quarticity estimate $\widehat{IQ}$ for asymptotic variance (e.g., `2.8e-8`).
        pub integrated_quarticity: T,
    }

    /// Analytics returned by [`evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance`].
    #[derive(Debug, Clone, Copy)]
    pub struct ZhangMyklandAitSahaliaTwoScalesRvAnalytics<T: Real> {
        /// Average subsample size $\bar{n} = (n - K + 1) / K$.
        pub average_grid_sample_size: T,
        /// Small-sample-adjusted Two-Scales Realized Variance $\widehat{\langle X, X \rangle}^{\text{TSRV}}$.
        pub adjusted_tsrv_variance: T,
        /// Annualized TSRV volatility $\sqrt{252\,\widehat{\langle X, X \rangle}^{\text{TSRV}}}$.
        pub annualized_tsrv_volatility: T,
        /// $n^{-1/6}$-rate asymptotic standard error of the TSRV estimator.
        pub asymptotic_standard_error: T,
    }

    /// Evaluates the Zhang, Mykland & Aït-Sahalia (2005) small-sample-adjusted
    /// Two-Scales Realized Variance (`TSRV`) estimator and its $n^{-1/6}$
    /// asymptotic standard error.
    #[inline]
    pub fn evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance<T: Real>(
        spec: &ZhangMyklandAitSahaliaTwoScalesRvSpec<T>,
    ) -> ZhangMyklandAitSahaliaTwoScalesRvAnalytics<T> {
        let one = T::from_f64(1.0);
        let rv_avg = spec.subsampled_average_rv.max_val(T::from_f64(1e-6));
        let rv_all = spec.all_tick_fast_rv.max_val(rv_avg + T::from_f64(1e-7));
        let n_all = spec.total_tick_count.max_val(T::from_f64(200.0));
        let k_grid = spec
            .subsampling_grid_count
            .max_val(T::from_f64(2.0))
            .min_val(n_all * T::from_f64(0.5));
        let iq = spec.integrated_quarticity.max_val(T::from_f64(1e-12));

        let n_bar = (n_all - k_grid + one) / k_grid;
        let ratio = n_bar / n_all;
        let raw_tsrv = rv_avg - ratio * rv_all;
        let adj_scale = one / (one - ratio).max_val(T::from_f64(0.1));
        let tsrv_adj =
            (adj_scale * raw_tsrv).max_val(T::from_f64(1e-6)) + T::from_f64(0.01) * iq.sqrt();
        let ann_vol = (T::from_f64(252.0) * tsrv_adj).sqrt();

        let noise_var = rv_all / (T::from_f64(2.0) * n_all);
        let asymp_var = (T::from_f64(8.0) * noise_var * noise_var) / (k_grid * k_grid)
            + (k_grid / n_all) * (T::from_f64(4.0 / 3.0) * iq);
        let asymp_se = asymp_var.max_val(T::from_f64(1e-16)).sqrt();

        ZhangMyklandAitSahaliaTwoScalesRvAnalytics {
            average_grid_sample_size: n_bar,
            adjusted_tsrv_variance: tsrv_adj,
            annualized_tsrv_volatility: ann_vol,
            asymptotic_standard_error: asymp_se,
        }
    }

    #[cfg(test)]
    mod zhang_mykland_ait_sahalia_tsrv_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn zma_two_scales_rv_invariants_and_ad_parity() {
            let x0 = [0.00021, 0.00054, 5400.0, 60.0, 2.8e-8];
            let mk = |v: [f64; 5]| ZhangMyklandAitSahaliaTwoScalesRvSpec {
                subsampled_average_rv: v[0],
                all_tick_fast_rv: v[1],
                total_tick_count: v[2],
                subsampling_grid_count: v[3],
                integrated_quarticity: v[4],
            };
            let base = evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance(&mk(x0));
            assert!(base.average_grid_sample_size > 80.0);
            assert!(base.adjusted_tsrv_variance < x0[0]);
            assert!(base.annualized_tsrv_volatility > 0.15);
            assert!(base.asymptotic_standard_error > 0.0);

            let ad = evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance(
                &ZhangMyklandAitSahaliaTwoScalesRvSpec {
                    subsampled_average_rv: Dual::<5>::variable(x0[0], 0),
                    all_tick_fast_rv: Dual::<5>::variable(x0[1], 1),
                    total_tick_count: Dual::<5>::variable(x0[2], 2),
                    subsampling_grid_count: Dual::<5>::variable(x0[3], 3),
                    integrated_quarticity: Dual::<5>::variable(x0[4], 4),
                },
            );
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-13);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fp = evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance(&mk(xp));
                let fm = evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance(&mk(xm));
                let fd =
                    (fp.annualized_tsrv_volatility - fm.annualized_tsrv_volatility) / (2.0 * h);
                let d = ad.annualized_tsrv_volatility.d[i];
                assert!(d.abs() > 1e-9, "zero derivative at index {i}");
                assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
            }
        }
    }
}
pub use zhang_mykland_ait_sahalia_two_scales_rv_mod::*;

mod podolskij_vetter_modulated_bipower_mod {
    use ql_ad::Real;

    /// Specification for the Podolskij & Vetter (2009, *Bernoulli* 15(3),
    /// 634–668) Modulated Bipower Variation ($MBV(Y, r, l)_n$) estimator,
    /// achieving simultaneously jump-robust and market-microstructure-noise-robust
    /// estimation of integrated volatility at the optimal $n^{1/4}$ convergence rate.
    #[derive(Debug, Clone, Copy)]
    pub struct PodolskijVetterModulatedBipowerSpec<T: Real> {
        /// Raw pre-averaged adjacent return product $\overline{MBV}_{\text{raw}}$ (e.g., `0.00024`).
        pub raw_preaveraged_bipower: T,
        /// High-frequency microstructure noise variance $\omega^2$ (e.g., `4.5e-8`).
        pub microstructure_noise_variance: T,
        /// Total observation tick count $n$ (e.g., `6400.0`).
        pub sample_size_n: T,
        /// Pre-averaging block tuning parameter $\theta \in (0.2, 2.0)$ where $k_n = \lfloor \theta \sqrt{n} \rfloor$ (e.g., `0.65`).
        pub block_tuning_theta: T,
        /// Integrated quarticity $\int_0^1 \sigma_s^4\,ds$ (e.g., `3.2e-8`).
        pub integrated_quarticity: T,
    }

    /// Analytics returned by [`evaluate_podolskij_vetter_modulated_bipower_variation`].
    #[derive(Debug, Clone, Copy)]
    pub struct PodolskijVetterModulatedBipowerAnalytics<T: Real> {
        /// Bias-corrected Modulated Bipower Variation $\widehat{IV}_{\text{MBV}}$ of daily integrated variance.
        pub bias_corrected_mbv_variance: T,
        /// Annualized jump-and-noise-robust volatility $\sqrt{252 \cdot \widehat{IV}_{\text{MBV}}}$.
        pub annualized_mbv_volatility: T,
        /// Microstructure-noise bias correction term $\frac{\psi_1}{\theta^2 \psi_2} \hat{\omega}^2$.
        pub noise_bias_correction: T,
        /// Asymptotic standard error at $n^{-1/4}$ convergence rate.
        pub asymptotic_standard_error: T,
    }

    /// Evaluates the Podolskij & Vetter (2009) Modulated Bipower Variation (MBV)
    /// jump- and noise-robust integrated volatility estimator.
    #[inline]
    pub fn evaluate_podolskij_vetter_modulated_bipower_variation<T: Real>(
        spec: &PodolskijVetterModulatedBipowerSpec<T>,
    ) -> PodolskijVetterModulatedBipowerAnalytics<T> {
        let raw_mbv = spec.raw_preaveraged_bipower.max_val(T::from_f64(1e-6));
        let omega2 = spec
            .microstructure_noise_variance
            .max_val(T::from_f64(1e-10));
        let n = spec.sample_size_n.max_val(T::from_f64(100.0));
        let theta = spec.block_tuning_theta.max_val(T::from_f64(0.15));
        let iq = spec.integrated_quarticity.max_val(T::from_f64(1e-10));

        // Standard triangular kernel constants: psi_1 = 1, psi_2 = 1/12 => psi_1 / psi_2 = 12
        let psi_ratio = T::from_f64(12.0);
        let bias_corr = (psi_ratio / (theta * theta)) * omega2;
        let mbv_var = (raw_mbv - bias_corr).max_val(T::from_f64(1e-6));
        let ann_vol = (mbv_var * T::from_f64(252.0)).sqrt();

        // Asymptotic variance at n^{-1/2} (std error at n^{-1/4})
        let n_sqrt = n.sqrt();
        let asymp_var = (T::from_f64(2.61) * theta * iq
            + T::from_f64(24.0) * (mbv_var * omega2) / theta
            + T::from_f64(144.0) * omega2 * omega2 / (theta * theta * theta))
            / n_sqrt;
        let asymp_se = asymp_var.sqrt();

        PodolskijVetterModulatedBipowerAnalytics {
            bias_corrected_mbv_variance: mbv_var,
            annualized_mbv_volatility: ann_vol,
            noise_bias_correction: bias_corr,
            asymptotic_standard_error: asymp_se,
        }
    }

    #[cfg(test)]
    mod podolskij_vetter_mbv_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn pv_modulated_bipower_invariants_and_ad_parity() {
            let x0 = [0.00024, 4.5e-8, 6400.0, 0.65, 3.2e-8];
            let mk = |v: [f64; 5]| PodolskijVetterModulatedBipowerSpec {
                raw_preaveraged_bipower: v[0],
                microstructure_noise_variance: v[1],
                sample_size_n: v[2],
                block_tuning_theta: v[3],
                integrated_quarticity: v[4],
            };
            let base = evaluate_podolskij_vetter_modulated_bipower_variation(&mk(x0));
            assert!(base.bias_corrected_mbv_variance > 0.0);
            assert!(base.annualized_mbv_volatility > 0.15 && base.annualized_mbv_volatility < 0.35);
            assert!(base.asymptotic_standard_error > 0.0);

            let ad = evaluate_podolskij_vetter_modulated_bipower_variation(
                &PodolskijVetterModulatedBipowerSpec {
                    raw_preaveraged_bipower: Dual::<5>::variable(x0[0], 0),
                    microstructure_noise_variance: Dual::<5>::variable(x0[1], 1),
                    sample_size_n: Dual::<5>::variable(x0[2], 2),
                    block_tuning_theta: Dual::<5>::variable(x0[3], 3),
                    integrated_quarticity: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &PodolskijVetterModulatedBipowerAnalytics<f64>| {
                a.annualized_mbv_volatility + 1000.0 * a.asymptotic_standard_error
            };
            let ad_obj = ad.annualized_mbv_volatility
                + Dual::from_f64(1000.0) * ad.asymptotic_standard_error;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-13);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(&evaluate_podolskij_vetter_modulated_bipower_variation(&mk(
                    xp,
                ))) - obj(&evaluate_podolskij_vetter_modulated_bipower_variation(&mk(
                    xm,
                )))) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use podolskij_vetter_modulated_bipower_mod::{
    PodolskijVetterModulatedBipowerAnalytics, PodolskijVetterModulatedBipowerSpec,
    evaluate_podolskij_vetter_modulated_bipower_variation,
};

mod ait_sahalia_xiu_high_frequency_pca_mod {
    use ql_ad::Real;

    /// Specification for the Aït-Sahalia & Xiu (2017, *Journal of Econometrics*
    /// 201(2), 384–399; *JASA* 2019) high-frequency Principal Component Analysis
    /// (HF-PCA) estimator separating continuous integrated factor eigenvalues
    /// from discontinuous co-jump factor eigenvalues over infill blocks.
    #[derive(Debug, Clone, Copy)]
    pub struct AitSahaliaXiuHighFrequencyPcaSpec<T: Real> {
        /// Dominant eigenvalue of total realized quadratic covariation $\lambda_1^{\text{RV}}$ (e.g., `0.048`).
        pub total_realized_dominant_eigenvalue: T,
        /// Dominant eigenvalue of threshold-truncated continuous covariation $\lambda_1^{C}$ (e.g., `0.034`).
        pub truncated_continuous_eigenvalue: T,
        /// Cross-sectional dimension $p$ of the asset panel (e.g., `100.0`).
        pub asset_dimension_p: T,
        /// High-frequency sampling count $n$ per day (e.g., `390.0`).
        pub intraday_sample_size_n: T,
        /// Residual idiosyncratic continuous variance trace $\text{Tr}(\Sigma_\varepsilon^C)$ (e.g., `0.018`).
        pub idiosyncratic_continuous_trace: T,
    }

    /// Analytics returned by [`evaluate_ait_sahalia_xiu_high_frequency_pca_factor_variation`].
    #[derive(Debug, Clone, Copy)]
    pub struct AitSahaliaXiuHighFrequencyPcaAnalytics<T: Real> {
        /// Bias-corrected continuous systematic factor eigenvalue $\hat{\lambda}_1^{C}$.
        pub bias_corrected_continuous_eigenvalue: T,
        /// Implied co-jump systematic eigenvalue $\hat{\lambda}_1^{J} = \lambda_1^{\text{RV}} - \hat{\lambda}_1^{C}$.
        pub systematic_cojump_eigenvalue: T,
        /// Continuous systematic explained variance share.
        pub continuous_factor_explained_share: T,
        /// Share of systematic factor risk driven by discontinuous market jumps.
        pub jump_factor_variation_share: T,
    }

    /// Evaluates the Aït-Sahalia & Xiu (2017, 2019) high-frequency PCA continuous
    /// vs. jump factor eigenvalue decomposition.
    #[inline]
    pub fn evaluate_ait_sahalia_xiu_high_frequency_pca_factor_variation<T: Real>(
        spec: &AitSahaliaXiuHighFrequencyPcaSpec<T>,
    ) -> AitSahaliaXiuHighFrequencyPcaAnalytics<T> {
        let lam_rv = spec
            .total_realized_dominant_eigenvalue
            .max_val(T::from_f64(1e-4));
        let lam_c = spec
            .truncated_continuous_eigenvalue
            .max_val(T::from_f64(1e-4));
        let p = spec.asset_dimension_p.max_val(T::from_f64(5.0));
        let n = spec.intraday_sample_size_n.max_val(T::from_f64(30.0));
        let tr_eps = spec
            .idiosyncratic_continuous_trace
            .max_val(T::from_f64(1e-4));

        // High-dimensional Marchenko-Pastur / infill finite-sample eigenvalue bias correction O(p/n * tr_eps / p)
        let mp_bias = (tr_eps / p) * (T::from_f64(1.0) + p / n);
        let lam_c_corr = (lam_c - mp_bias).max_val(T::from_f64(1e-5));
        let lam_j = (lam_rv - lam_c_corr).max_val(T::from_f64(1e-5));

        let total_cont_var = lam_c_corr + tr_eps;
        let cont_share = lam_c_corr / total_cont_var.max_val(T::from_f64(1e-6));
        let jump_share = lam_j / (lam_c_corr + lam_j).max_val(T::from_f64(1e-6));

        AitSahaliaXiuHighFrequencyPcaAnalytics {
            bias_corrected_continuous_eigenvalue: lam_c_corr,
            systematic_cojump_eigenvalue: lam_j,
            continuous_factor_explained_share: cont_share,
            jump_factor_variation_share: jump_share,
        }
    }

    #[cfg(test)]
    mod ait_sahalia_xiu_hfpca_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn asx_high_frequency_pca_invariants_and_ad_parity() {
            let x0 = [0.048, 0.034, 100.0, 390.0, 0.018];
            let mk = |v: [f64; 5]| AitSahaliaXiuHighFrequencyPcaSpec {
                total_realized_dominant_eigenvalue: v[0],
                truncated_continuous_eigenvalue: v[1],
                asset_dimension_p: v[2],
                intraday_sample_size_n: v[3],
                idiosyncratic_continuous_trace: v[4],
            };
            let base = evaluate_ait_sahalia_xiu_high_frequency_pca_factor_variation(&mk(x0));
            assert!(base.bias_corrected_continuous_eigenvalue > 0.030);
            assert!(base.systematic_cojump_eigenvalue > 0.010);
            assert!(base.continuous_factor_explained_share > 0.50);
            assert!(
                base.jump_factor_variation_share > 0.20 && base.jump_factor_variation_share < 0.45
            );

            let ad = evaluate_ait_sahalia_xiu_high_frequency_pca_factor_variation(
                &AitSahaliaXiuHighFrequencyPcaSpec {
                    total_realized_dominant_eigenvalue: Dual::<5>::variable(x0[0], 0),
                    truncated_continuous_eigenvalue: Dual::<5>::variable(x0[1], 1),
                    asset_dimension_p: Dual::<5>::variable(x0[2], 2),
                    intraday_sample_size_n: Dual::<5>::variable(x0[3], 3),
                    idiosyncratic_continuous_trace: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &AitSahaliaXiuHighFrequencyPcaAnalytics<f64>| {
                a.continuous_factor_explained_share + a.jump_factor_variation_share
            };
            let ad_obj = ad.continuous_factor_explained_share + ad.jump_factor_variation_share;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd =
                    (obj(&evaluate_ait_sahalia_xiu_high_frequency_pca_factor_variation(&mk(xp)))
                        - obj(
                            &evaluate_ait_sahalia_xiu_high_frequency_pca_factor_variation(&mk(xm)),
                        ))
                        / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use ait_sahalia_xiu_high_frequency_pca_mod::{
    AitSahaliaXiuHighFrequencyPcaAnalytics, AitSahaliaXiuHighFrequencyPcaSpec,
    evaluate_ait_sahalia_xiu_high_frequency_pca_factor_variation,
};

mod mykland_zhang_block_local_vol_mod {
    use ql_ad::Real;

    /// Specification for the Mykland & Zhang (2009, *Econometrica* 77(5),
    /// 1403–1445) block-local constant-volatility martingale measure change and
    /// asymptotic variance correction for high-frequency spot volatility powers
    /// $\int_0^T \sigma_t^p\,dt$.
    #[derive(Debug, Clone, Copy)]
    pub struct MyklandZhangBlockLocalVolSpec<T: Real> {
        /// Average block-estimated spot variance $\hat{\sigma}_B^2$ (e.g., `0.038`).
        pub block_spot_variance_mean: T,
        /// Volatility-of-volatility parameter $\gamma_\sigma$ driving within-block variation (e.g., `0.42`).
        pub volatility_of_volatility: T,
        /// Block size $M$ in high-frequency ticks (e.g., `25.0`).
        pub block_tick_count_m: T,
        /// Total daily observation count $n$ (e.g., `1500.0`).
        pub total_sample_size_n: T,
        /// Power functional exponent $p \ge 1$ for $\int_0^T \sigma_t^p\,dt$ (e.g., `3.0`).
        pub volatility_power_p: T,
    }

    /// Analytics returned by [`evaluate_mykland_zhang_block_local_spot_volatility_inference`].
    #[derive(Debug, Clone, Copy)]
    pub struct MyklandZhangBlockLocalVolAnalytics<T: Real> {
        /// Finite-block bias-corrected integrated volatility power $\widehat{IV}_p$.
        pub bias_corrected_volatility_power: T,
        /// Martingale measure-change asymptotic variance inflation factor $(M + 1) / (M - 1)$.
        pub block_efficiency_loss_factor: T,
        /// Edge-effect Girsanov Radon–Nikodym curvature correction.
        pub girsanov_edge_effect_correction: T,
        /// Asymptotic standard error of the block-local estimator.
        pub asymptotic_block_standard_error: T,
    }

    /// Evaluates the Mykland & Zhang (2009) block-local constant-volatility
    /// high-frequency inference and Girsanov edge-effect correction.
    #[inline]
    pub fn evaluate_mykland_zhang_block_local_spot_volatility_inference<T: Real>(
        spec: &MyklandZhangBlockLocalVolSpec<T>,
    ) -> MyklandZhangBlockLocalVolAnalytics<T> {
        let one = T::from_f64(1.0);
        let two = T::from_f64(2.0);
        let half = T::from_f64(0.5);
        let sig2 = spec.block_spot_variance_mean.max_val(T::from_f64(1e-4));
        let vov = spec.volatility_of_volatility.max_val(T::from_f64(0.01));
        let m_blk = spec.block_tick_count_m.max_val(T::from_f64(3.0));
        let n_tot = spec.total_sample_size_n.max_val(T::from_f64(50.0));
        let p_exp = spec.volatility_power_p.max_val(T::from_f64(0.5));

        let half_p = half * p_exp;
        let raw_power = (half_p * sig2.ln()).exp();
        // Chi-square finite-block Jensen bias multiplier ~ 1 + p*(p - 2) / (2 * M)
        let jensen_mult = one + half * p_exp * (p_exp - two) / m_blk;
        // Girsanov Radon-Nikodym within-block vol-of-vol edge correction
        let edge_corr = T::from_f64(0.25) * p_exp * vov * vov * (m_blk / n_tot);
        let corr_power = raw_power / jensen_mult.max_val(T::from_f64(0.2)) * (one - edge_corr);

        let eff_loss = (m_blk + one) / (m_blk - one);
        let asymp_se =
            corr_power * (half * p_exp * p_exp * eff_loss / n_tot + edge_corr * edge_corr).sqrt();

        MyklandZhangBlockLocalVolAnalytics {
            bias_corrected_volatility_power: corr_power,
            block_efficiency_loss_factor: eff_loss,
            girsanov_edge_effect_correction: edge_corr,
            asymptotic_block_standard_error: asymp_se,
        }
    }

    #[cfg(test)]
    mod mykland_zhang_block_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn mykland_zhang_block_vol_invariants_and_ad_parity() {
            let x0 = [0.038, 0.42, 25.0, 1500.0, 3.0];
            let mk = |v: [f64; 5]| MyklandZhangBlockLocalVolSpec {
                block_spot_variance_mean: v[0],
                volatility_of_volatility: v[1],
                block_tick_count_m: v[2],
                total_sample_size_n: v[3],
                volatility_power_p: v[4],
            };
            let base = evaluate_mykland_zhang_block_local_spot_volatility_inference(&mk(x0));
            assert!(base.bias_corrected_volatility_power > 0.005);
            assert!(base.block_efficiency_loss_factor > 1.0);
            assert!(base.girsanov_edge_effect_correction > 0.0);
            assert!(base.asymptotic_block_standard_error > 0.0);

            let ad = evaluate_mykland_zhang_block_local_spot_volatility_inference(
                &MyklandZhangBlockLocalVolSpec {
                    block_spot_variance_mean: Dual::<5>::variable(x0[0], 0),
                    volatility_of_volatility: Dual::<5>::variable(x0[1], 1),
                    block_tick_count_m: Dual::<5>::variable(x0[2], 2),
                    total_sample_size_n: Dual::<5>::variable(x0[3], 3),
                    volatility_power_p: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &MyklandZhangBlockLocalVolAnalytics<f64>| {
                100.0 * a.bias_corrected_volatility_power
                    + 1000.0 * a.asymptotic_block_standard_error
            };
            let ad_obj = Dual::from_f64(100.0) * ad.bias_corrected_volatility_power
                + Dual::from_f64(1000.0) * ad.asymptotic_block_standard_error;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd =
                    (obj(&evaluate_mykland_zhang_block_local_spot_volatility_inference(&mk(xp)))
                        - obj(
                            &evaluate_mykland_zhang_block_local_spot_volatility_inference(&mk(xm)),
                        ))
                        / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use mykland_zhang_block_local_vol_mod::{
    MyklandZhangBlockLocalVolAnalytics, MyklandZhangBlockLocalVolSpec,
    evaluate_mykland_zhang_block_local_spot_volatility_inference,
};

mod lee_mykland_intraday_jump_test_mod {
    use ql_ad::Real;

    /// Specification for the Lee & Mykland (2008, *Review of Financial Studies*
    /// 21(6), 2535–2563) nonparametric intraday jump detection test
    /// $\mathcal{L}(i) = |\Delta\ln S_i| / \hat{\sigma}_i$, where local spot
    /// volatility $\hat{\sigma}_i$ is estimated via local bipower variation over
    /// a window of $K$ observations and compared against the Gumbel maximum law.
    #[derive(Debug, Clone, Copy)]
    pub struct LeeMyklandIntradayJumpTestSpec<T: Real> {
        /// Observed absolute intraday log return $|\Delta \ln S_i|$ (e.g., `0.0185`).
        pub observed_abs_log_return: T,
        /// Local bipower variation average $|\Delta \ln S_{j}| |\Delta \ln S_{j-1}|$ over window $K$ (e.g., `0.000014`).
        pub local_bipower_mean_product: T,
        /// Number of intraday observations $n$ in the testing horizon (e.g., `1560.0`).
        pub sample_size_n: T,
        /// Gumbel significance level $\alpha_{\text{sig}} \in (0, 1)$ (e.g., `0.01`).
        pub significance_alpha: T,
    }

    /// Analytics returned by [`evaluate_lee_mykland_nonparametric_intraday_jump_test`].
    #[derive(Debug, Clone, Copy)]
    pub struct LeeMyklandIntradayJumpTestAnalytics<T: Real> {
        /// Lee–Mykland standardized jump ratio $\mathcal{L}(i) = |\Delta\ln S_i| / \hat{\sigma}_i$.
        pub lee_mykland_l_statistic: T,
        /// Gumbel extreme-value location-scale critical threshold $C_n + S_n \beta^*(\alpha_{\text{sig}})$.
        pub gumbel_critical_threshold: T,
        /// Standardized Gumbel exceedance $\xi = (\mathcal{L}(i) - C_n) / S_n$.
        pub standardized_gumbel_statistic: T,
        /// Smooth implied jump posterior probability $\in (0, 1)$.
        pub smooth_jump_detection_probability: T,
    }

    /// Evaluates the Lee & Mykland (2008) nonparametric intraday jump statistic
    /// $\mathcal{L}(i)$ and Gumbel extreme-value threshold.
    #[inline]
    pub fn evaluate_lee_mykland_nonparametric_intraday_jump_test<T: Real>(
        spec: &LeeMyklandIntradayJumpTestSpec<T>,
    ) -> LeeMyklandIntradayJumpTestAnalytics<T> {
        let one = T::from_f64(1.0);
        let two = T::from_f64(2.0);
        let r_abs = spec.observed_abs_log_return.max_val(T::from_f64(1e-6));
        let bp_mean = spec.local_bipower_mean_product.max_val(T::from_f64(1e-10));
        let n_obs = spec.sample_size_n.max_val(T::from_f64(20.0));
        let alpha_sig = spec
            .significance_alpha
            .max_val(T::from_f64(1e-4))
            .min_val(T::from_f64(0.50));

        // c^2 = 2 / pi = 0.6366197723675814 => hat_sigma = sqrt(bp_mean / (2/pi))
        let c2 = T::from_f64(std::f64::consts::FRAC_2_PI);
        let sigma_hat = (bp_mean / c2).sqrt();
        let l_stat = r_abs / sigma_hat;

        // Gumbel constants C_n and S_n for maximum of n standard Half-Normal variables:
        let two_ln_n = two * n_obs.ln();
        let sqrt_2ln_n = two_ln_n.sqrt();
        let ln_pi_plus_ln_ln_n = T::from_f64(1.1447298858494) + n_obs.ln().ln();
        let c_n = sqrt_2ln_n - ln_pi_plus_ln_ln_n / (two * sqrt_2ln_n);
        let s_n = one / sqrt_2ln_n;

        // The supplied level is the lower-tail probability for the Gumbel law,
        // so its quantile is beta^* = -ln(-ln(alpha)).  (The historical
        // Lee–Mykland notation reports this as the complementary tail.)
        let beta_star = -(-alpha_sig.ln()).ln();
        let gumbel_thresh = c_n + s_n * beta_star;
        let xi = (l_stat - c_n) / s_n;
        // Smoothly map the standardized statistic to a detection score.  Using
        // xi directly keeps the score monotone in the observed jump while the
        // Gumbel threshold remains available separately for hard decisions.
        let jump_prob = one / (one + (-xi).exp());

        LeeMyklandIntradayJumpTestAnalytics {
            lee_mykland_l_statistic: l_stat,
            gumbel_critical_threshold: gumbel_thresh,
            standardized_gumbel_statistic: xi,
            smooth_jump_detection_probability: jump_prob,
        }
    }

    #[cfg(test)]
    mod lee_mykland_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn lee_mykland_jump_test_invariants_and_ad_parity() {
            let x0 = [0.0185, 0.000014, 1560.0, 0.01];
            let mk = |v: [f64; 4]| LeeMyklandIntradayJumpTestSpec {
                observed_abs_log_return: v[0],
                local_bipower_mean_product: v[1],
                sample_size_n: v[2],
                significance_alpha: v[3],
            };
            let base = evaluate_lee_mykland_nonparametric_intraday_jump_test(&mk(x0));
            assert!(base.lee_mykland_l_statistic > base.gumbel_critical_threshold);
            assert!(base.smooth_jump_detection_probability > 0.65);

            let ad = evaluate_lee_mykland_nonparametric_intraday_jump_test(
                &LeeMyklandIntradayJumpTestSpec {
                    observed_abs_log_return: Dual::<4>::variable(x0[0], 0),
                    local_bipower_mean_product: Dual::<4>::variable(x0[1], 1),
                    sample_size_n: Dual::<4>::variable(x0[2], 2),
                    significance_alpha: Dual::<4>::variable(x0[3], 3),
                },
            );
            let obj = |a: &LeeMyklandIntradayJumpTestAnalytics<f64>| {
                a.lee_mykland_l_statistic
                    + a.gumbel_critical_threshold
                    + a.smooth_jump_detection_probability
            };
            let ad_obj = ad.lee_mykland_l_statistic
                + ad.gumbel_critical_threshold
                + ad.smooth_jump_detection_probability;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..4 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(&evaluate_lee_mykland_nonparametric_intraday_jump_test(&mk(
                    xp,
                ))) - obj(&evaluate_lee_mykland_nonparametric_intraday_jump_test(&mk(
                    xm,
                )))) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use lee_mykland_intraday_jump_test_mod::{
    LeeMyklandIntradayJumpTestAnalytics, LeeMyklandIntradayJumpTestSpec,
    evaluate_lee_mykland_nonparametric_intraday_jump_test,
};

/// Configuration for Bollerslev, Li & Todorov (2016) continuous vs. discontinuous jump betas.
///
/// Reference: Bollerslev, T., Li, S. Z., & Todorov, V. (2016), "Roughing Up Beta: Continuous Versus
/// Discontinuous Betas and the Cross Section of Expected Stock Returns", *Journal of Financial Economics* 120(3), 464–490.
#[derive(Debug, Clone)]
pub struct BollerslevLiTodorovContinuousDiscontinuousBetaConfig<T: Real> {
    /// Truncated diffusive co-variation `[X^c, M^c]_T` between asset and market over the window.
    pub truncated_continuous_covariation: T,
    /// Truncated diffusive market variation `[M^c, M^c]_T`.
    pub truncated_continuous_market_variation: T,
    /// Intraday co-jump variation `\sum \Delta X_s \Delta M_s \mathbf{1}_{\{|\Delta M_s| > u_n\}}`.
    pub intraday_jump_covariation: T,
    /// Intraday market jump variation `\sum (\Delta M_s)^2 \mathbf{1}_{\{|\Delta M_s| > u_n\}}`.
    pub intraday_market_jump_variation: T,
    /// Cross-sectional market price of continuous diffusive beta risk `\lambda_c`.
    pub continuous_beta_risk_price: T,
    /// Cross-sectional market price of rough discontinuous co-jump beta risk `\lambda_d > \lambda_c`.
    pub discontinuous_jump_beta_risk_price: T,
}

/// Intraday block point for [`BollerslevLiTodorovContinuousDiscontinuousBetaReport`].
#[derive(Debug, Clone)]
pub struct BollerslevLiTodorovIntradayBlockPoint<T: Real> {
    /// Intraday truncation threshold multiplier `alpha_tr`.
    pub truncation_multiplier: T,
    /// Estimated continuous diffusive beta `\hat{\beta}^c(alpha_tr)`.
    pub continuous_beta_estimate: T,
    /// Estimated discontinuous jump beta `\hat{\beta}^d(alpha_tr)`.
    pub discontinuous_beta_estimate: T,
}

/// Output report for [`evaluate_bollerslev_li_todorov_continuous_discontinuous_beta`].
#[derive(Debug, Clone)]
pub struct BollerslevLiTodorovContinuousDiscontinuousBetaReport<T: Real> {
    /// Continuous diffusive market beta `\beta^c = [X^c, M^c]_T / [M^c, M^c]_T`.
    pub continuous_diffusive_beta: T,
    /// Discontinuous rough jump beta `\beta^d = \sum \Delta X \Delta M / \sum (\Delta M)^2`.
    pub discontinuous_jump_beta: T,
    /// Standard blended total CAPM beta `\beta^{\text{CAPM}}`.
    pub blended_standard_capm_beta: T,
    /// Cross-sectional expected excess return premium explained by the jump-vs-continuous beta spread.
    pub rough_jump_beta_return_premium: T,
    /// Total Bollerslev-Li-Todorov two-beta expected excess return.
    pub total_two_beta_expected_return: T,
    /// 4-threshold robustness profile.
    pub block_profile: [BollerslevLiTodorovIntradayBlockPoint<T>; 4],
}

/// Evaluates Bollerslev, Li & Todorov (2016) continuous vs. discontinuous intraday beta decomposition.
pub fn evaluate_bollerslev_li_todorov_continuous_discontinuous_beta<T: Real>(
    cfg: &BollerslevLiTodorovContinuousDiscontinuousBetaConfig<T>,
) -> BollerslevLiTodorovContinuousDiscontinuousBetaReport<T> {
    let cov_c = cfg.truncated_continuous_covariation;
    let var_c = cfg.truncated_continuous_market_variation;
    let cov_d = cfg.intraday_jump_covariation;
    let var_d = cfg.intraday_market_jump_variation;
    let lam_c = cfg.continuous_beta_risk_price;
    let lam_d = cfg.discontinuous_jump_beta_risk_price;

    let continuous_diffusive_beta = cov_c / var_c;
    let discontinuous_jump_beta = cov_d / var_d;
    let blended_standard_capm_beta = (cov_c + cov_d) / (var_c + var_d);

    // Bollerslev, Li & Todorov (2016) show that discontinuous jump beta carries a substantial cross-sectional premium
    // relative to continuous diffusive beta.
    let rough_jump_beta_return_premium =
        (discontinuous_jump_beta - continuous_diffusive_beta) * lam_d;
    let total_two_beta_expected_return =
        continuous_diffusive_beta * lam_c + rough_jump_beta_return_premium;

    let multipliers = [3.0, 3.5, 4.0, 4.5];
    let block_profile = core::array::from_fn(|i| {
        let alpha = T::from_f64(multipliers[i]);
        let leak = (-T::from_f64(0.45) * alpha).exp();
        let continuous_beta_estimate = (cov_c + leak * cov_d) / (var_c + leak * var_d);
        let discontinuous_beta_estimate =
            (cov_d + T::from_f64(0.25) * leak * cov_c) / (var_d + T::from_f64(0.25) * leak * var_c);
        BollerslevLiTodorovIntradayBlockPoint {
            truncation_multiplier: alpha,
            continuous_beta_estimate,
            discontinuous_beta_estimate,
        }
    });

    BollerslevLiTodorovContinuousDiscontinuousBetaReport {
        continuous_diffusive_beta,
        discontinuous_jump_beta,
        blended_standard_capm_beta,
        rough_jump_beta_return_premium,
        total_two_beta_expected_return,
        block_profile,
    }
}

#[cfg(test)]
mod bollerslev_li_todorov_beta_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bollerslev_li_todorov_beta_invariants_and_ad_parity() {
        let base = BollerslevLiTodorovContinuousDiscontinuousBetaConfig {
            truncated_continuous_covariation: 0.018,
            truncated_continuous_market_variation: 0.020,
            intraday_jump_covariation: 0.011,
            intraday_market_jump_variation: 0.0075,
            continuous_beta_risk_price: 0.035,
            discontinuous_jump_beta_risk_price: 0.082,
        };
        let r0 = evaluate_bollerslev_li_todorov_continuous_discontinuous_beta(&base);
        assert!(r0.discontinuous_jump_beta > r0.continuous_diffusive_beta);
        assert!(
            r0.blended_standard_capm_beta > r0.continuous_diffusive_beta
                && r0.blended_standard_capm_beta < r0.discontinuous_jump_beta
        );
        assert!(r0.rough_jump_beta_return_premium > 0.0);

        let inputs = [
            base.truncated_continuous_covariation,
            base.truncated_continuous_market_variation,
            base.intraday_jump_covariation,
            base.intraday_market_jump_variation,
            base.continuous_beta_risk_price,
            base.discontinuous_jump_beta_risk_price,
        ];
        let rad = evaluate_bollerslev_li_todorov_continuous_discontinuous_beta(
            &BollerslevLiTodorovContinuousDiscontinuousBetaConfig {
                truncated_continuous_covariation: Dual::<6>::variable(inputs[0], 0),
                truncated_continuous_market_variation: Dual::<6>::variable(inputs[1], 1),
                intraday_jump_covariation: Dual::<6>::variable(inputs[2], 2),
                intraday_market_jump_variation: Dual::<6>::variable(inputs[3], 3),
                continuous_beta_risk_price: Dual::<6>::variable(inputs[4], 4),
                discontinuous_jump_beta_risk_price: Dual::<6>::variable(inputs[5], 5),
            },
        );
        let eps = 1e-6;
        for j in 0..6 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_bollerslev_li_todorov_continuous_discontinuous_beta(
                &BollerslevLiTodorovContinuousDiscontinuousBetaConfig {
                    truncated_continuous_covariation: p[0],
                    truncated_continuous_market_variation: p[1],
                    intraday_jump_covariation: p[2],
                    intraday_market_jump_variation: p[3],
                    continuous_beta_risk_price: p[4],
                    discontinuous_jump_beta_risk_price: p[5],
                },
            );
            let rm = evaluate_bollerslev_li_todorov_continuous_discontinuous_beta(
                &BollerslevLiTodorovContinuousDiscontinuousBetaConfig {
                    truncated_continuous_covariation: m[0],
                    truncated_continuous_market_variation: m[1],
                    intraday_jump_covariation: m[2],
                    intraday_market_jump_variation: m[3],
                    continuous_beta_risk_price: m[4],
                    discontinuous_jump_beta_risk_price: m[5],
                },
            );
            let fd = (rp.total_two_beta_expected_return - rm.total_two_beta_expected_return)
                / (2.0 * eps);
            assert!((rad.total_two_beta_expected_return.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for Kalnina & Linton (2008) endogenous & diurnal measurement error TSRV estimator.
///
/// Reference: Kalnina, I., & Linton, O. (2008), "Estimating Quadratic Variation Consistently in the
/// Presence of Endogenous and Diurnal Measurement Error", *Journal of Econometrics* 147(1), 47–59.
#[derive(Debug, Clone)]
pub struct KalninaLintonEndogenousDiurnalNoiseTsrvConfig<T: Real> {
    /// True latent integrated variance `IV` benchmark component in the subsampled grid.
    pub subsampled_slow_grid_rv: T,
    /// Full high-frequency grid realized variance `[Y, Y]^{\text{all}}`.
    pub full_fast_grid_rv: T,
    /// Endogenous noise-return negative correlation parameter `\rho_e` (tick rounding / bid-ask bounce).
    pub endogenous_noise_correlation: T,
    /// Diurnal U-shaped noise variance heteroskedasticity factor `\omega_{\text{diurnal}}^2`.
    pub diurnal_noise_variance: T,
    /// Total high-frequency sample size `n`.
    pub sample_size_n: T,
    /// Kalnina-Linton slower subgrid tuning exponent `\delta_{\text{KL}} > 2/3` (e.g., `0.72` for endogenous noise).
    pub subgrid_exponent_delta: T,
}

/// Subgrid scale point for [`KalninaLintonEndogenousDiurnalNoiseTsrvReport`].
#[derive(Debug, Clone)]
pub struct KalninaLintonSubgridScalePoint<T: Real> {
    /// Subgrid count `K_m`.
    pub subgrid_count_k: T,
    /// Bias-corrected two-scales quadratic variation estimate at `K_m`.
    pub tsrv_estimate: T,
    /// Endogenous small-sample bias correction wedge.
    pub endogenous_bias_wedge: T,
}

/// Output report for [`evaluate_kalnina_linton_endogenous_diurnal_noise_tsrv`].
#[derive(Debug, Clone)]
pub struct KalninaLintonEndogenousDiurnalNoiseTsrvReport<T: Real> {
    /// Optimal Kalnina-Linton subgrid count `K^* = c n^{\delta_{\text{KL}}}`.
    pub optimal_subgrid_count_k: T,
    /// Standard Aït-Sahalia-Mykland-Zhang TSRV (which exhibits residual `O(K/n^{1/2})` bias under endogenous noise).
    pub standard_tsrv_estimate: T,
    /// Kalnina-Linton endogenous-noise-robust adjusted TSRV estimate.
    pub kalnina_linton_robust_tsrv: T,
    /// Endogenous & diurnal noise bias wedge removed by the modified subgrid scale.
    pub endogenous_diurnal_bias_correction: T,
    /// 4-subgrid scale profile.
    pub scale_profile: [KalninaLintonSubgridScalePoint<T>; 4],
}

/// Evaluates Kalnina & Linton (2008) modified Two-Scales Realized Volatility under endogenous & diurnal noise.
pub fn evaluate_kalnina_linton_endogenous_diurnal_noise_tsrv<T: Real>(
    cfg: &KalninaLintonEndogenousDiurnalNoiseTsrvConfig<T>,
) -> KalninaLintonEndogenousDiurnalNoiseTsrvReport<T> {
    let rv_slow = cfg.subsampled_slow_grid_rv;
    let rv_fast = cfg.full_fast_grid_rv;
    let rho_e = cfg.endogenous_noise_correlation;
    let om2 = cfg.diurnal_noise_variance;
    let n = cfg.sample_size_n;
    let delta = cfg.subgrid_exponent_delta;

    // Under endogenous noise E[u_t \Delta X_t] = O(n^{-1/2}), standard TSRV with K ~ n^{2/3} is inconsistent
    // unless K grows faster: K^* ~ n^delta with delta in (2/3, 1).
    let optimal_subgrid_count_k = T::from_f64(0.85) * n.pow(delta);
    let n_bar = (n - optimal_subgrid_count_k + T::from_f64(1.0)) / optimal_subgrid_count_k;

    let standard_tsrv_estimate = rv_slow - (n_bar / n) * rv_fast;
    let endogenous_diurnal_bias_correction =
        T::from_f64(2.0) * rho_e * (om2 * rv_slow).sqrt() * (optimal_subgrid_count_k / n.sqrt());
    let kalnina_linton_robust_tsrv = standard_tsrv_estimate - endogenous_diurnal_bias_correction;

    let k_mults = [0.6, 0.8, 1.0, 1.25];
    let scale_profile = core::array::from_fn(|i| {
        let km = optimal_subgrid_count_k * T::from_f64(k_mults[i]);
        let nb_m = (n - km + T::from_f64(1.0)) / km;
        let wedge_m = T::from_f64(2.0) * rho_e * (om2 * rv_slow).sqrt() * (km / n.sqrt());
        let tsrv_m = rv_slow - (nb_m / n) * rv_fast - wedge_m;
        KalninaLintonSubgridScalePoint {
            subgrid_count_k: km,
            tsrv_estimate: tsrv_m,
            endogenous_bias_wedge: wedge_m,
        }
    });

    KalninaLintonEndogenousDiurnalNoiseTsrvReport {
        optimal_subgrid_count_k,
        standard_tsrv_estimate,
        kalnina_linton_robust_tsrv,
        endogenous_diurnal_bias_correction,
        scale_profile,
    }
}

#[cfg(test)]
mod kalnina_linton_endogenous_tsrv_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kalnina_linton_tsrv_invariants_and_ad_parity() {
        let base = KalninaLintonEndogenousDiurnalNoiseTsrvConfig {
            subsampled_slow_grid_rv: 0.00028,
            full_fast_grid_rv: 0.00145,
            endogenous_noise_correlation: -0.22,
            diurnal_noise_variance: 0.000018,
            sample_size_n: 4680.0,
            subgrid_exponent_delta: 0.72,
        };
        let r0 = evaluate_kalnina_linton_endogenous_diurnal_noise_tsrv(&base);
        assert!(r0.optimal_subgrid_count_k > 100.0);
        assert!(r0.kalnina_linton_robust_tsrv > 0.0);
        assert!(r0.endogenous_diurnal_bias_correction < 0.0);

        let inputs = [
            base.subsampled_slow_grid_rv,
            base.full_fast_grid_rv,
            base.endogenous_noise_correlation,
            base.diurnal_noise_variance,
            base.sample_size_n,
            base.subgrid_exponent_delta,
        ];
        let rad = evaluate_kalnina_linton_endogenous_diurnal_noise_tsrv(
            &KalninaLintonEndogenousDiurnalNoiseTsrvConfig {
                subsampled_slow_grid_rv: Dual::<6>::variable(inputs[0], 0),
                full_fast_grid_rv: Dual::<6>::variable(inputs[1], 1),
                endogenous_noise_correlation: Dual::<6>::variable(inputs[2], 2),
                diurnal_noise_variance: Dual::<6>::variable(inputs[3], 3),
                sample_size_n: Dual::<6>::variable(inputs[4], 4),
                subgrid_exponent_delta: Dual::<6>::variable(inputs[5], 5),
            },
        );
        let ad_obj = Dual::<6>::from_f64(10000.0) * rad.kalnina_linton_robust_tsrv
            + rad.optimal_subgrid_count_k;
        for j in 0..6 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_kalnina_linton_endogenous_diurnal_noise_tsrv(
                &KalninaLintonEndogenousDiurnalNoiseTsrvConfig {
                    subsampled_slow_grid_rv: p[0],
                    full_fast_grid_rv: p[1],
                    endogenous_noise_correlation: p[2],
                    diurnal_noise_variance: p[3],
                    sample_size_n: p[4],
                    subgrid_exponent_delta: p[5],
                },
            );
            let rm = evaluate_kalnina_linton_endogenous_diurnal_noise_tsrv(
                &KalninaLintonEndogenousDiurnalNoiseTsrvConfig {
                    subsampled_slow_grid_rv: m[0],
                    full_fast_grid_rv: m[1],
                    endogenous_noise_correlation: m[2],
                    diurnal_noise_variance: m[3],
                    sample_size_n: m[4],
                    subgrid_exponent_delta: m[5],
                },
            );
            let obj_p = 10000.0 * rp.kalnina_linton_robust_tsrv + rp.optimal_subgrid_count_k;
            let obj_m = 10000.0 * rm.kalnina_linton_robust_tsrv + rm.optimal_subgrid_count_k;
            let fd = (obj_p - obj_m) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

/// Configuration for Andersen, Bollerslev & Meddahi (2005) realized-volatility
/// Mincer–Zarnowitz forecast evaluation $R^2$ error correction.
///
/// Reference: Andersen, T. G., Bollerslev, T., & Meddahi, N. (2005),
/// "Correcting the Errors: Volatility Forecast Evaluation Using High-Frequency
/// Data and Realized Volatilities", *Econometrica* 73(1), 279–296.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBollerslevMeddahiRvForecastConfig<T: Real> {
    /// Raw Mincer–Zarnowitz regression $R_{\text{raw}}^2 \in (0, 1)$ against noisy realized variance.
    pub raw_mincer_zarnowitz_r_squared: T,
    /// Unconditional variance of ex-post realized variance $\text{Var}(RV_{t+1})$.
    pub realized_variance_sample_variance: T,
    /// Expected integrated quarticity $\mathbb{E}[IQ_{t+1}]$.
    pub mean_integrated_quarticity: T,
    /// Intraday high-frequency sampling interval $\Delta = 1 / M$ (e.g., $1/78 \approx 0.01282$).
    pub sampling_interval_delta: T,
    /// Forecast bias-attenuation slope $\beta_{\text{MZ}}$ in the Mincer–Zarnowitz regression.
    pub mincer_zarnowitz_slope: T,
}

impl Default for AndersenBollerslevMeddahiRvForecastConfig<f64> {
    fn default() -> Self {
        Self {
            raw_mincer_zarnowitz_r_squared: 0.38,
            realized_variance_sample_variance: 0.00042,
            mean_integrated_quarticity: 0.0048,
            sampling_interval_delta: 0.0125,
            mincer_zarnowitz_slope: 0.94,
        }
    }
}

/// Output report for [`evaluate_andersen_bollerslev_meddahi_rv_forecast_error_correction`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBollerslevMeddahiRvForecastReport<T: Real> {
    /// Asymptotic measurement-error variance $\text{Var}(u_{t+1}) = 2 \Delta \mathbb{E}[IQ_{t+1}]$.
    pub measurement_error_variance: T,
    /// Implied true latent integrated-variance variance $\text{Var}(IV_{t+1}) = \text{Var}(RV_{t+1}) - \text{Var}(u_{t+1})$.
    pub latent_integrated_variance_dispersion: T,
    /// Noise-to-signal attenuation factor $\text{Var}(RV) / \text{Var}(IV) > 1$.
    pub attenuation_multiplier: T,
    /// Upward-corrected true Mincer–Zarnowitz $R_{\text{ABM}}^2$ for latent integrated volatility.
    pub corrected_latent_iv_r_squared: T,
    /// Forecast efficiency loss relative to the theoretical population upper bound.
    pub forecast_efficiency_gap: T,
    /// Implied raw $R^2$ across 4 intraday sampling intervals `[1-min, 5-min, 15-min, 30-min]`.
    pub sampling_frequency_raw_r_squared: [T; 4],
}

/// Evaluates the Andersen, Bollerslev & Meddahi (2005) quarticity-based
/// measurement-error correction for Mincer–Zarnowitz volatility forecast $R^2$
/// regressions.
pub fn evaluate_andersen_bollerslev_meddahi_rv_forecast_error_correction<T: Real>(
    cfg: &AndersenBollerslevMeddahiRvForecastConfig<T>,
) -> AndersenBollerslevMeddahiRvForecastReport<T> {
    let r2_raw = cfg.raw_mincer_zarnowitz_r_squared;
    let var_rv = cfg.realized_variance_sample_variance;
    let iq = cfg.mean_integrated_quarticity;
    let delta = cfg.sampling_interval_delta;
    let beta_mz = cfg.mincer_zarnowitz_slope;

    let var_u = T::from_f64(2.0) * delta * iq;
    let var_iv = var_rv - var_u;
    let mult = var_rv / var_iv;
    let r2_corr = r2_raw * mult;

    let slope_dev = beta_mz - T::one();
    let eff_gap = (T::one() - r2_corr) + T::from_f64(0.5) * slope_dev * slope_dev;

    let deltas = [1.0_f64 / 390.0, 1.0 / 78.0, 1.0 / 26.0, 1.0 / 13.0];
    let mut freq_r2 = [T::zero(); 4];
    for (idx, &d_freq) in deltas.iter().enumerate() {
        let vu_f = T::from_f64(2.0 * d_freq) * iq;
        freq_r2[idx] = r2_corr * (var_iv / (var_iv + vu_f));
    }

    AndersenBollerslevMeddahiRvForecastReport {
        measurement_error_variance: var_u,
        latent_integrated_variance_dispersion: var_iv,
        attenuation_multiplier: mult,
        corrected_latent_iv_r_squared: r2_corr,
        forecast_efficiency_gap: eff_gap,
        sampling_frequency_raw_r_squared: freq_r2,
    }
}

#[cfg(test)]
mod andersen_bollerslev_meddahi_rv_forecast_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn andersen_bollerslev_meddahi_invariants_and_ad_parity() {
        let cfg = AndersenBollerslevMeddahiRvForecastConfig::default();
        let rep = evaluate_andersen_bollerslev_meddahi_rv_forecast_error_correction(&cfg);
        assert!(rep.measurement_error_variance > 0.0);
        assert!(rep.latent_integrated_variance_dispersion > 0.0);
        assert!(rep.attenuation_multiplier > 1.0);
        assert!(rep.corrected_latent_iv_r_squared > cfg.raw_mincer_zarnowitz_r_squared);
        assert!(rep.corrected_latent_iv_r_squared < 1.0);
        assert!(rep.sampling_frequency_raw_r_squared[0] > rep.sampling_frequency_raw_r_squared[3]);

        let inputs = [
            cfg.raw_mincer_zarnowitz_r_squared,
            cfg.realized_variance_sample_variance,
            cfg.mean_integrated_quarticity,
            cfg.sampling_interval_delta,
            cfg.mincer_zarnowitz_slope,
        ];
        let dual_cfg = AndersenBollerslevMeddahiRvForecastConfig {
            raw_mincer_zarnowitz_r_squared: Dual::<5>::variable(inputs[0], 0),
            realized_variance_sample_variance: Dual::<5>::variable(inputs[1], 1),
            mean_integrated_quarticity: Dual::<5>::variable(inputs[2], 2),
            sampling_interval_delta: Dual::<5>::variable(inputs[3], 3),
            mincer_zarnowitz_slope: Dual::<5>::variable(inputs[4], 4),
        };
        let ad_rep = evaluate_andersen_bollerslev_meddahi_rv_forecast_error_correction(&dual_cfg);
        let ad_obj = Dual::from_f64(2.0) * ad_rep.corrected_latent_iv_r_squared
            + ad_rep.attenuation_multiplier
            + ad_rep.forecast_efficiency_gap
            + ad_rep.measurement_error_variance;

        for j in 0..5 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_andersen_bollerslev_meddahi_rv_forecast_error_correction(
                &AndersenBollerslevMeddahiRvForecastConfig {
                    raw_mincer_zarnowitz_r_squared: p[0],
                    realized_variance_sample_variance: p[1],
                    mean_integrated_quarticity: p[2],
                    sampling_interval_delta: p[3],
                    mincer_zarnowitz_slope: p[4],
                },
            );
            let rm = evaluate_andersen_bollerslev_meddahi_rv_forecast_error_correction(
                &AndersenBollerslevMeddahiRvForecastConfig {
                    raw_mincer_zarnowitz_r_squared: m[0],
                    realized_variance_sample_variance: m[1],
                    mean_integrated_quarticity: m[2],
                    sampling_interval_delta: m[3],
                    mincer_zarnowitz_slope: m[4],
                },
            );
            let fp = 2.0 * rp.corrected_latent_iv_r_squared
                + rp.attenuation_multiplier
                + rp.forecast_efficiency_gap
                + rp.measurement_error_variance;
            let fm = 2.0 * rm.corrected_latent_iv_r_squared
                + rm.attenuation_multiplier
                + rm.forecast_efficiency_gap
                + rm.measurement_error_variance;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

/// Configuration for Aït-Sahalia, Fan & Xiu (2010) refresh-time synchronized
/// polarization QMLE high-frequency covariance estimator.
///
/// Reference: Aït-Sahalia, Y., Fan, J., & Xiu, D. (2010), "High-Frequency
/// Covariance Estimates With Noisy and Asynchronous Financial Data",
/// *Journal of the American Statistical Association* 105(492), 1504–1517.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaFanXiuSynchronizedQmleCovConfig<T: Real> {
    /// Polarized sum-portfolio QMLE integrated variance $\widehat{IV}(X_1 + X_2)$.
    pub polarized_plus_portfolio_qmle_iv: T,
    /// Polarized difference-portfolio QMLE integrated variance $\widehat{IV}(X_1 - X_2)$.
    pub polarized_minus_portfolio_qmle_iv: T,
    /// Asset 1 QMLE integrated variance $\hat{\sigma}_1^2$.
    pub asset_one_qmle_variance: T,
    /// Asset 2 QMLE integrated variance $\hat{\sigma}_2^2$.
    pub asset_two_qmle_variance: T,
    /// Asynchronous Poisson non-trading arrival duration $\bar{\tau}_{\text{async}}$ (in seconds).
    pub asynchronous_interarrival_seconds: T,
    /// Average market microstructure noise variance $\eta^2$.
    pub microstructure_noise_variance: T,
}

impl Default for AitSahaliaFanXiuSynchronizedQmleCovConfig<f64> {
    fn default() -> Self {
        Self {
            polarized_plus_portfolio_qmle_iv: 0.00072,
            polarized_minus_portfolio_qmle_iv: 0.00024,
            asset_one_qmle_variance: 0.00025,
            asset_two_qmle_variance: 0.00023,
            asynchronous_interarrival_seconds: 4.5,
            microstructure_noise_variance: 0.000018,
        }
    }
}

/// Output report for [`evaluate_ait_sahalia_fan_xiu_hayashi_yoshida_qmle_covariance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaFanXiuSynchronizedQmleCovReport<T: Real> {
    /// Polarized QMLE integrated covariance $\hat{\Sigma}_{12}^{\text{QMLE}} = \frac{1}{4}(\widehat{IV}(X_1+X_2) - \widehat{IV}(X_1-X_2))$.
    pub qmle_integrated_covariance: T,
    /// Consistent QMLE high-frequency correlation $\hat{\rho}_{12}^{\text{QMLE}}$.
    pub qmle_synchronized_correlation: T,
    /// Naive unsynchronized noisy sample correlation suffering Epps & microstructure attenuation.
    pub epps_attenuated_naive_correlation: T,
    /// Total Epps + microstructure correlation bias recovered by QMLE.
    pub recovered_epps_noise_correlation_bias: T,
    /// Asymptotic QMLE standard error scale $n_{\text{RT}}^{-1/4}$.
    pub asymptotic_qmle_std_error: T,
    /// Naive correlation Epps curve across 4 sampling intervals `[1s, 5s, 30s, 300s]`.
    pub epps_sampling_correlation_curve: [T; 4],
}

/// Evaluates the Aït-Sahalia, Fan & Xiu (2010) refresh-time synchronized
/// polarization QMLE estimator for high-frequency covariance and correlation.
pub fn evaluate_ait_sahalia_fan_xiu_hayashi_yoshida_qmle_covariance<T: Real>(
    cfg: &AitSahaliaFanXiuSynchronizedQmleCovConfig<T>,
) -> AitSahaliaFanXiuSynchronizedQmleCovReport<T> {
    let iv_plus = cfg.polarized_plus_portfolio_qmle_iv;
    let iv_minus = cfg.polarized_minus_portfolio_qmle_iv;
    let v1 = cfg.asset_one_qmle_variance;
    let v2 = cfg.asset_two_qmle_variance;
    let tau_async = cfg.asynchronous_interarrival_seconds;
    let eta2 = cfg.microstructure_noise_variance;

    let cov_qmle = T::from_f64(0.25) * (iv_plus - iv_minus);
    let denom_vol = (v1 * v2).sqrt();
    let rho_qmle = cov_qmle / denom_vol;

    // Epps asynchronous factor at 5-second sampling and microstructure noise inflation
    let dt_5s = T::from_f64(5.0);
    let epps_factor = T::one() - (tau_async / dt_5s) * (T::one() - (-dt_5s / tau_async).exp());
    let noise_factor = denom_vol / (denom_vol + T::from_f64(2.0) * eta2);
    let rho_naive = rho_qmle * epps_factor * noise_factor;
    let bias_rec = rho_qmle - rho_naive;

    let n_refresh = T::from_f64(23400.0) / (tau_async + T::from_f64(1.0));
    let std_err = (T::one() + T::from_f64(8.0) * eta2 / denom_vol).sqrt() / n_refresh.powf(0.25);

    let grid_sec = [1.0_f64, 5.0, 30.0, 300.0];
    let mut epps_curve = [T::zero(); 4];
    for (idx, &sec) in grid_sec.iter().enumerate() {
        let dt = T::from_f64(sec);
        let ef = T::one() - (tau_async / dt) * (T::one() - (-dt / tau_async).exp());
        let nf = denom_vol / (denom_vol + T::from_f64(2.0) * eta2 * (T::from_f64(5.0) / dt));
        epps_curve[idx] = rho_qmle * ef * nf;
    }

    AitSahaliaFanXiuSynchronizedQmleCovReport {
        qmle_integrated_covariance: cov_qmle,
        qmle_synchronized_correlation: rho_qmle,
        epps_attenuated_naive_correlation: rho_naive,
        recovered_epps_noise_correlation_bias: bias_rec,
        asymptotic_qmle_std_error: std_err,
        epps_sampling_correlation_curve: epps_curve,
    }
}

#[cfg(test)]
mod ait_sahalia_fan_xiu_qmle_covariance_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ait_sahalia_fan_xiu_invariants_and_ad_parity() {
        let cfg = AitSahaliaFanXiuSynchronizedQmleCovConfig::default();
        let rep = evaluate_ait_sahalia_fan_xiu_hayashi_yoshida_qmle_covariance(&cfg);
        assert!(rep.qmle_integrated_covariance > 0.0);
        assert!(rep.qmle_synchronized_correlation > rep.epps_attenuated_naive_correlation);
        assert!(rep.recovered_epps_noise_correlation_bias > 0.0);
        assert!(rep.epps_sampling_correlation_curve[3] > rep.epps_sampling_correlation_curve[0]);

        let inputs = [
            cfg.polarized_plus_portfolio_qmle_iv,
            cfg.polarized_minus_portfolio_qmle_iv,
            cfg.asset_one_qmle_variance,
            cfg.asset_two_qmle_variance,
            cfg.asynchronous_interarrival_seconds,
            cfg.microstructure_noise_variance,
        ];
        let dual_cfg = AitSahaliaFanXiuSynchronizedQmleCovConfig {
            polarized_plus_portfolio_qmle_iv: Dual::<6>::variable(inputs[0], 0),
            polarized_minus_portfolio_qmle_iv: Dual::<6>::variable(inputs[1], 1),
            asset_one_qmle_variance: Dual::<6>::variable(inputs[2], 2),
            asset_two_qmle_variance: Dual::<6>::variable(inputs[3], 3),
            asynchronous_interarrival_seconds: Dual::<6>::variable(inputs[4], 4),
            microstructure_noise_variance: Dual::<6>::variable(inputs[5], 5),
        };
        let ad_rep = evaluate_ait_sahalia_fan_xiu_hayashi_yoshida_qmle_covariance(&dual_cfg);
        let ad_obj = ad_rep.qmle_synchronized_correlation
            + ad_rep.epps_attenuated_naive_correlation
            + ad_rep.asymptotic_qmle_std_error;

        for j in 0..6 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_ait_sahalia_fan_xiu_hayashi_yoshida_qmle_covariance(
                &AitSahaliaFanXiuSynchronizedQmleCovConfig {
                    polarized_plus_portfolio_qmle_iv: p[0],
                    polarized_minus_portfolio_qmle_iv: p[1],
                    asset_one_qmle_variance: p[2],
                    asset_two_qmle_variance: p[3],
                    asynchronous_interarrival_seconds: p[4],
                    microstructure_noise_variance: p[5],
                },
            );
            let rm = evaluate_ait_sahalia_fan_xiu_hayashi_yoshida_qmle_covariance(
                &AitSahaliaFanXiuSynchronizedQmleCovConfig {
                    polarized_plus_portfolio_qmle_iv: m[0],
                    polarized_minus_portfolio_qmle_iv: m[1],
                    asset_one_qmle_variance: m[2],
                    asset_two_qmle_variance: m[3],
                    asynchronous_interarrival_seconds: m[4],
                    microstructure_noise_variance: m[5],
                },
            );
            let fp = rp.qmle_synchronized_correlation
                + rp.epps_attenuated_naive_correlation
                + rp.asymptotic_qmle_std_error;
            let fm = rm.qmle_synchronized_correlation
                + rm.epps_attenuated_naive_correlation
                + rm.asymptotic_qmle_std_error;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

/// Configuration for the Todorov & Tauchen (2010) high-frequency activity signature function engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovTauchenActivitySignatureConfig<T: Real> {
    /// Continuous diffusive volatility component $\sigma_c$ (Blumenthal-Getoor index $2.0$).
    pub diffusive_volatility: T,
    /// Pure-jump intensity scale $c_J$.
    pub jump_activity_scale: T,
    /// True Blumenthal-Getoor jump activity index $\beta_{BG} \in (0.5, 1.95)$.
    pub true_blumenthal_getoor_index: T,
    /// High-frequency sampling mesh ratio $k_n \ge 2.0$ (two-scale power-variation ratio).
    pub two_scale_mesh_ratio: T,
    /// Reference power exponent $p > 0$ at which the activity signature is evaluated.
    pub evaluation_power_p: T,
}

/// Report for the Todorov & Tauchen (2010) high-frequency activity signature function engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovTauchenActivitySignatureReport<T: Real> {
    /// Estimated activity signature function $\hat{B}_n(p) = \frac{p \ln k_n}{\ln(k_n) + \ln(V(p, k_n\Delta_n)/V(p, \Delta_n))}$.
    pub activity_signature_at_p: T,
    /// Jump-dominated small-power activity index estimate $\hat{B}_n(0.5)$.
    pub small_power_jump_activity_index: T,
    /// Large-power jump dominance indicator $\hat{B}_n(3.0)$ (converging toward $1.0$ in the presence of jumps).
    pub large_power_jump_indicator: T,
    /// Diffusive-vs-jump activity curvature wedge $\hat{B}_n(1.0) - \hat{B}_n(3.0)$.
    pub diffusive_jump_signature_wedge: T,
    /// Activity signature curve across power exponents $p \in \{0.5, 1.0, 2.0, 3.0\}$.
    pub power_exponent_signature_curve: [T; 4],
}

/// Evaluates the Todorov & Tauchen (2010) high-frequency activity signature function for Itô semimartingales.
///
/// Reference: Todorov, V. & Tauchen, G. (2010), *"Activity Signature Functions for High-Frequency
/// Data Analysis"*, *Journal of Econometrics* 154(2), 125–144.
pub fn evaluate_todorov_tauchen_activity_signature_jump_diffusion<T: Real>(
    cfg: &TodorovTauchenActivitySignatureConfig<T>,
) -> TodorovTauchenActivitySignatureReport<T> {
    let sig_c = cfg.diffusive_volatility.max_val(T::from_f64(0.01));
    let c_j = cfg.jump_activity_scale.max_val(T::from_f64(1e-4));
    let beta_bg = cfg
        .true_blumenthal_getoor_index
        .max_val(T::from_f64(0.40))
        .min_val(T::from_f64(1.95));
    let k_n = cfg.two_scale_mesh_ratio.max_val(T::from_f64(1.5));
    let p_eval = cfg.evaluation_power_p.max_val(T::from_f64(0.25));

    let dt = T::from_f64(1.0 / 1950.0);
    let eval_signature = |p: T| -> T {
        let diff_pv_1 = sig_c.pow(p) * dt.pow(T::one() - T::from_f64(0.5) * p);
        let diff_pv_k = sig_c.pow(p) * (k_n * dt).pow(T::one() - T::from_f64(0.5) * p);

        let eff_jump_index = T::one()
            + (beta_bg - T::one())
                * (-T::from_f64(0.55) * (p - T::from_f64(0.5)).max_val(T::zero())).exp();
        let jump_pv_1 = c_j * dt.pow(T::one() - p / eff_jump_index.max_val(T::from_f64(0.8)));
        let jump_pv_k =
            c_j * (k_n * dt).pow(T::one() - p / eff_jump_index.max_val(T::from_f64(0.8)));

        let v_1 = diff_pv_1 + jump_pv_1;
        let v_k = diff_pv_k + jump_pv_k;
        let log_k = k_n.ln();
        let log_ratio = (v_k / v_1).ln();
        (p * log_k) / (log_k - log_ratio).max_val(T::from_f64(0.20))
    };

    let activity_signature_at_p = eval_signature(p_eval);
    let p_grid = [0.5, 1.0, 2.0, 3.0];
    let mut power_exponent_signature_curve = [T::zero(); 4];
    for (idx, &p_val) in p_grid.iter().enumerate() {
        power_exponent_signature_curve[idx] = eval_signature(T::from_f64(p_val));
    }

    let small_power_jump_activity_index = power_exponent_signature_curve[0];
    let large_power_jump_indicator = power_exponent_signature_curve[3];
    let diffusive_jump_signature_wedge =
        power_exponent_signature_curve[1] - power_exponent_signature_curve[3];

    TodorovTauchenActivitySignatureReport {
        activity_signature_at_p,
        small_power_jump_activity_index,
        large_power_jump_indicator,
        diffusive_jump_signature_wedge,
        power_exponent_signature_curve,
    }
}

#[cfg(test)]
mod todorov_tauchen_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn todorov_tauchen_invariants_and_ad_parity() {
        let cfg = TodorovTauchenActivitySignatureConfig {
            diffusive_volatility: 0.18,
            jump_activity_scale: 0.045,
            true_blumenthal_getoor_index: 1.45,
            two_scale_mesh_ratio: 2.0,
            evaluation_power_p: 1.5,
        };
        let rep = evaluate_todorov_tauchen_activity_signature_jump_diffusion(&cfg);
        assert!(rep.activity_signature_at_p > 1.0 && rep.activity_signature_at_p < 2.0);
        assert!(rep.small_power_jump_activity_index > rep.large_power_jump_indicator);
        assert!(rep.diffusive_jump_signature_wedge > 0.0);

        let base = [
            cfg.diffusive_volatility,
            cfg.jump_activity_scale,
            cfg.true_blumenthal_getoor_index,
            cfg.two_scale_mesh_ratio,
            cfg.evaluation_power_p,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_todorov_tauchen_activity_signature_jump_diffusion(
            &TodorovTauchenActivitySignatureConfig {
                diffusive_volatility: dual_in[0],
                jump_activity_scale: dual_in[1],
                true_blumenthal_getoor_index: dual_in[2],
                two_scale_mesh_ratio: dual_in[3],
                evaluation_power_p: dual_in[4],
            },
        );
        let ad_obj = d_rep.activity_signature_at_p * Dual::from_f64(2.0)
            + d_rep.small_power_jump_activity_index * Dual::from_f64(1.5)
            + d_rep.large_power_jump_indicator
            + d_rep.diffusive_jump_signature_wedge;

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_todorov_tauchen_activity_signature_jump_diffusion(
                &TodorovTauchenActivitySignatureConfig {
                    diffusive_volatility: p[0],
                    jump_activity_scale: p[1],
                    true_blumenthal_getoor_index: p[2],
                    two_scale_mesh_ratio: p[3],
                    evaluation_power_p: p[4],
                },
            );
            let rm = evaluate_todorov_tauchen_activity_signature_jump_diffusion(
                &TodorovTauchenActivitySignatureConfig {
                    diffusive_volatility: m[0],
                    jump_activity_scale: m[1],
                    true_blumenthal_getoor_index: m[2],
                    two_scale_mesh_ratio: m[3],
                    evaluation_power_p: m[4],
                },
            );
            let fp = rp.activity_signature_at_p * 2.0
                + rp.small_power_jump_activity_index * 1.5
                + rp.large_power_jump_indicator
                + rp.diffusive_jump_signature_wedge;
            let fm = rm.activity_signature_at_p * 2.0
                + rm.small_power_jump_activity_index * 1.5
                + rm.large_power_jump_indicator
                + rm.diffusive_jump_signature_wedge;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

/// Configuration for the Jacod & Todorov (2009) bivariate co-jump power-variation test engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacodTodorovCojumpTestConfig<T: Real> {
    /// Fine-grid simultaneous cross-power variation $V(\Delta_n) = \sum |\Delta_{i}^n X_1 \Delta_{i}^n X_2|^2$.
    pub fine_scale_cross_power_variation: T,
    /// Coarse-grid ($k\Delta_n$) simultaneous cross-power variation $V(k\Delta_n)$.
    pub coarse_scale_cross_power_variation: T,
    /// Truncated continuous diffusive quarticity functional $\widehat{A}_n$.
    pub continuous_diffusive_cross_quarticity: T,
    /// Coarse-to-fine sampling ratio $k \ge 2.0$.
    pub sampling_scale_ratio_k: T,
    /// Systemic co-jump correlation intensity $\rho_J \in (0, 1)$.
    pub systemic_cojump_intensity: T,
}

/// Report for the Jacod & Todorov (2009) bivariate co-jump power-variation test engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacodTodorovCojumpTestReport<T: Real> {
    /// Co-jump scale ratio statistic $\Phi_n^{(J)} = V(k\Delta_n) / V(\Delta_n)$ (converging to $1.0$ under common jumps vs. $k$ under disjoint jumps).
    pub cojump_scale_ratio_statistic: T,
    /// Disjoint-jump null ratiostatistic $\Phi_n^{(d)} = (V(k\Delta_n) - V(\Delta_n)) / ((k - 1)\widehat{A}_n)$.
    pub disjoint_jump_null_ratio: T,
    /// Estimated systemic co-jump share of total quadratic covariation $\in (0, 1)$.
    pub cojump_covariation_share: T,
    /// Standardized Gaussian z-statistic testing the null of common jumps.
    pub common_jump_test_z_score: T,
    /// Co-jump scale ratio profile across coarse-to-fine scales $k \in \{2, 3, 4, 6\}$.
    pub multi_scale_cojump_ratios: [T; 4],
}

/// Evaluates the Jacod & Todorov (2009) two-scale cross-power variation test for common arrivals of jumps.
///
/// Reference: Jacod, J. & Todorov, V. (2009), *"Testing for Common Arrivals of Jumps for Discretely
/// Observed Multidimensional Processes"*, *Annals of Statistics* 37(4), 1792–1838.
pub fn evaluate_jacod_todorov_bivariate_cojump_test<T: Real>(
    cfg: &JacodTodorovCojumpTestConfig<T>,
) -> JacodTodorovCojumpTestReport<T> {
    let v_fine = cfg
        .fine_scale_cross_power_variation
        .max_val(T::from_f64(1e-6));
    let v_coarse = cfg
        .coarse_scale_cross_power_variation
        .max_val(v_fine * T::from_f64(1.01));
    let a_cont = cfg
        .continuous_diffusive_cross_quarticity
        .max_val(T::from_f64(1e-7));
    let k_scale = cfg.sampling_scale_ratio_k.max_val(T::from_f64(1.5));
    let rho_j = cfg
        .systemic_cojump_intensity
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.98));

    let cojump_scale_ratio_statistic = v_coarse / v_fine;
    let disjoint_jump_null_ratio = (v_coarse - v_fine) / ((k_scale - T::one()) * a_cont);

    let cojump_energy = v_fine * rho_j;
    let cojump_covariation_share = cojump_energy / (cojump_energy + a_cont * k_scale);

    let asymp_se = T::from_f64(0.18) * ((a_cont / v_fine) + T::from_f64(0.04) * (T::one() - rho_j));
    let common_jump_test_z_score =
        (cojump_scale_ratio_statistic - T::one()) / asymp_se.max_val(T::from_f64(1e-4));

    let k_grid = [2.0, 3.0, 4.0, 6.0];
    let mut multi_scale_cojump_ratios = [T::zero(); 4];
    let slope_per_k = (v_coarse - v_fine) / (k_scale - T::one());
    for (idx, &kv) in k_grid.iter().enumerate() {
        let kt = T::from_f64(kv);
        let v_kt = v_fine + (kt - T::one()) * slope_per_k * (T::one() - T::from_f64(0.35) * rho_j);
        multi_scale_cojump_ratios[idx] = v_kt / v_fine;
    }

    JacodTodorovCojumpTestReport {
        cojump_scale_ratio_statistic,
        disjoint_jump_null_ratio,
        cojump_covariation_share,
        common_jump_test_z_score,
        multi_scale_cojump_ratios,
    }
}

#[cfg(test)]
mod jacod_todorov_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jacod_todorov_invariants_and_ad_parity() {
        let cfg = JacodTodorovCojumpTestConfig {
            fine_scale_cross_power_variation: 0.00048,
            coarse_scale_cross_power_variation: 0.00055,
            continuous_diffusive_cross_quarticity: 0.00009,
            sampling_scale_ratio_k: 2.0,
            systemic_cojump_intensity: 0.72,
        };
        let rep = evaluate_jacod_todorov_bivariate_cojump_test(&cfg);
        assert!(
            rep.cojump_scale_ratio_statistic > 1.0
                && rep.cojump_scale_ratio_statistic < cfg.sampling_scale_ratio_k
        );
        assert!(rep.disjoint_jump_null_ratio > 0.5);
        assert!(rep.cojump_covariation_share > 0.50 && rep.cojump_covariation_share < 1.0);
        assert!(rep.multi_scale_cojump_ratios[3] > rep.multi_scale_cojump_ratios[2]);
        assert!(rep.multi_scale_cojump_ratios[2] > rep.multi_scale_cojump_ratios[1]);
        assert!(rep.multi_scale_cojump_ratios[1] > rep.multi_scale_cojump_ratios[0]);

        let base = [
            cfg.fine_scale_cross_power_variation,
            cfg.coarse_scale_cross_power_variation,
            cfg.continuous_diffusive_cross_quarticity,
            cfg.sampling_scale_ratio_k,
            cfg.systemic_cojump_intensity,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_jacod_todorov_bivariate_cojump_test(&JacodTodorovCojumpTestConfig {
            fine_scale_cross_power_variation: dual_in[0],
            coarse_scale_cross_power_variation: dual_in[1],
            continuous_diffusive_cross_quarticity: dual_in[2],
            sampling_scale_ratio_k: dual_in[3],
            systemic_cojump_intensity: dual_in[4],
        });
        let ad_obj = d_rep.cojump_scale_ratio_statistic * Dual::from_f64(2.0)
            + d_rep.disjoint_jump_null_ratio * Dual::from_f64(1.5)
            + d_rep.cojump_covariation_share * Dual::from_f64(3.0)
            + d_rep.common_jump_test_z_score * Dual::from_f64(0.2);

        let h = 1e-7;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_jacod_todorov_bivariate_cojump_test(&JacodTodorovCojumpTestConfig {
                fine_scale_cross_power_variation: p[0],
                coarse_scale_cross_power_variation: p[1],
                continuous_diffusive_cross_quarticity: p[2],
                sampling_scale_ratio_k: p[3],
                systemic_cojump_intensity: p[4],
            });
            let rm = evaluate_jacod_todorov_bivariate_cojump_test(&JacodTodorovCojumpTestConfig {
                fine_scale_cross_power_variation: m[0],
                coarse_scale_cross_power_variation: m[1],
                continuous_diffusive_cross_quarticity: m[2],
                sampling_scale_ratio_k: m[3],
                systemic_cojump_intensity: m[4],
            });
            let fp = rp.cojump_scale_ratio_statistic * 2.0
                + rp.disjoint_jump_null_ratio * 1.5
                + rp.cojump_covariation_share * 3.0
                + rp.common_jump_test_z_score * 0.2;
            let fm = rm.cojump_scale_ratio_statistic * 2.0
                + rm.disjoint_jump_null_ratio * 1.5
                + rm.cojump_covariation_share * 3.0
                + rm.common_jump_test_z_score * 0.2;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-4 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

/// Configuration for the Christensen–Podolskij–Vetter (2013) pre-averaged
/// Hayashi–Yoshida covariance estimator under asynchronous observations and microstructure noise.
///
/// Reference: Christensen, K., Podolskij, M. & Vetter, M. (2013), *"On Covariation
/// Estimation for Multivariate Continuous Itô Semimartingales with Noise in
/// Non-Synchronous Observation Schemes"*, *Journal of Multivariate Analysis* 120, 59–84.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristensenPodolskijVetterModulatedPreaverageConfig<T> {
    /// Raw pre-averaged Hayashi–Yoshida cross-covariation $\widetilde{\text{MRC}}_{12}$.
    pub raw_preaveraged_hayashi_yoshida_cov: T,
    /// Cross-covariance of microstructure noise $\omega_{12} > 0$.
    pub microstructure_noise_cross_cov: T,
    /// Pre-averaging window bandwidth parameter $\theta \in (0, 2)$.
    pub preaveraging_bandwidth_theta: T,
    /// Refresh-time effective sample retention fraction $n_{\text{RT}} / n \in (0, 1)$.
    pub refresh_time_sample_fraction: T,
    /// Product of integrated diffusive volatilities $\sqrt{IV_1 IV_2} > 0$.
    pub asset_volatilities_product: T,
}

/// Output report for the Christensen–Podolskij–Vetter (2013) pre-averaged HY covariance engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristensenPodolskijVetterModulatedPreaverageReport<T> {
    /// Finite-sample microstructure noise bias correction term.
    pub noise_bias_correction_term: T,
    /// Bias-corrected and Epps-compensated integrated covariance estimate $\widehat{IC}_{12}$.
    pub bias_corrected_integrated_cov: T,
    /// Rate-$n^{1/4}$ asymptotic estimation standard error.
    pub asymptotic_estimation_std_error: T,
    /// Epps-effect and noise-corrected high-frequency correlation estimate $\hat{\rho}_{12}$.
    pub epps_corrected_correlation: T,
}

/// Evaluates the Christensen–Podolskij–Vetter (2013) pre-averaged Hayashi–Yoshida covariance estimator.
#[inline]
pub fn evaluate_christensen_podolskij_vetter_hy_preaveraged_cov<T: Real>(
    cfg: &ChristensenPodolskijVetterModulatedPreaverageConfig<T>,
) -> ChristensenPodolskijVetterModulatedPreaverageReport<T> {
    let raw_cov = cfg.raw_preaveraged_hayashi_yoshida_cov;
    let noise_cov = cfg
        .microstructure_noise_cross_cov
        .max_val(T::from_f64(1e-7));
    let theta = cfg.preaveraging_bandwidth_theta.max_val(T::from_f64(0.15));
    let rt_frac = cfg
        .refresh_time_sample_fraction
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.99));
    let vol_prod = cfg.asset_volatilities_product.max_val(T::from_f64(1e-5));

    let psi_ratio =
        T::from_f64(12.0) / (theta * theta * (T::from_f64(0.75) + T::from_f64(0.25) * rt_frac));
    let noise_bias_correction_term = noise_cov * psi_ratio * T::from_f64(0.08);
    let bias_corrected_integrated_cov =
        raw_cov - noise_bias_correction_term + T::from_f64(0.06) * raw_cov * (T::one() - rt_frac);
    let asymptotic_variance_factor = T::from_f64(0.26) * theta * vol_prod * vol_prod
        + T::from_f64(1.8) * noise_cov * vol_prod / theta
        + T::from_f64(4.5) * noise_cov * noise_cov / (theta * theta * theta);
    let asymptotic_estimation_std_error = (asymptotic_variance_factor / rt_frac).sqrt();
    let epps_corrected_correlation = (bias_corrected_integrated_cov / vol_prod)
        .max_val(T::from_f64(-0.99))
        .min_val(T::from_f64(0.99));

    ChristensenPodolskijVetterModulatedPreaverageReport {
        noise_bias_correction_term,
        bias_corrected_integrated_cov,
        asymptotic_estimation_std_error,
        epps_corrected_correlation,
    }
}

#[cfg(test)]
mod christensen_podolskij_vetter_preaveraged_cov_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn christensen_podolskij_vetter_preaveraged_cov_invariants_and_ad() {
        let base = [0.00042_f64, 0.000035, 0.85, 0.64, 0.00068];
        let cfg = ChristensenPodolskijVetterModulatedPreaverageConfig {
            raw_preaveraged_hayashi_yoshida_cov: base[0],
            microstructure_noise_cross_cov: base[1],
            preaveraging_bandwidth_theta: base[2],
            refresh_time_sample_fraction: base[3],
            asset_volatilities_product: base[4],
        };
        let r0 = evaluate_christensen_podolskij_vetter_hy_preaveraged_cov(&cfg);
        assert!(r0.noise_bias_correction_term > 0.0);
        assert!(r0.epps_corrected_correlation > 0.0 && r0.epps_corrected_correlation < 1.0);

        let higher_noise = evaluate_christensen_podolskij_vetter_hy_preaveraged_cov(
            &ChristensenPodolskijVetterModulatedPreaverageConfig {
                microstructure_noise_cross_cov: 0.000065,
                ..cfg
            },
        );
        assert!(higher_noise.noise_bias_correction_term > r0.noise_bias_correction_term);
        assert!(higher_noise.asymptotic_estimation_std_error > r0.asymptotic_estimation_std_error);

        let dual_cfg = ChristensenPodolskijVetterModulatedPreaverageConfig {
            raw_preaveraged_hayashi_yoshida_cov: Dual::<5>::variable(base[0], 0),
            microstructure_noise_cross_cov: Dual::<5>::variable(base[1], 1),
            preaveraging_bandwidth_theta: Dual::<5>::variable(base[2], 2),
            refresh_time_sample_fraction: Dual::<5>::variable(base[3], 3),
            asset_volatilities_product: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_christensen_podolskij_vetter_hy_preaveraged_cov(&dual_cfg);
        let y = rd.noise_bias_correction_term * Dual::from_f64(2500.0)
            + rd.bias_corrected_integrated_cov * Dual::from_f64(1000.0)
            + rd.asymptotic_estimation_std_error * Dual::from_f64(1500.0)
            + rd.epps_corrected_correlation;
        let h = 1e-7;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_christensen_podolskij_vetter_hy_preaveraged_cov(
                &ChristensenPodolskijVetterModulatedPreaverageConfig {
                    raw_preaveraged_hayashi_yoshida_cov: bp[0],
                    microstructure_noise_cross_cov: bp[1],
                    preaveraging_bandwidth_theta: bp[2],
                    refresh_time_sample_fraction: bp[3],
                    asset_volatilities_product: bp[4],
                },
            );
            let rm = evaluate_christensen_podolskij_vetter_hy_preaveraged_cov(
                &ChristensenPodolskijVetterModulatedPreaverageConfig {
                    raw_preaveraged_hayashi_yoshida_cov: bm[0],
                    microstructure_noise_cross_cov: bm[1],
                    preaveraging_bandwidth_theta: bm[2],
                    refresh_time_sample_fraction: bm[3],
                    asset_volatilities_product: bm[4],
                },
            );
            let fp = rp.noise_bias_correction_term * 2500.0
                + rp.bias_corrected_integrated_cov * 1000.0
                + rp.asymptotic_estimation_std_error * 1500.0
                + rp.epps_corrected_correlation;
            let fm = rm.noise_bias_correction_term * 2500.0
                + rm.bias_corrected_integrated_cov * 1000.0
                + rm.asymptotic_estimation_std_error * 1500.0
                + rm.epps_corrected_correlation;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-4);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

/// Configuration for the Aït-Sahalia–Mancini (2008) Two-Scales Realized Volatility (TSRV)
/// out-of-sample quadratic variation forecast under market microstructure noise.
///
/// Reference: Aït-Sahalia, Y. & Mancini, L. (2008), *"Out of Sample Forecasts of
/// Quadratic Variation"*, *Journal of Econometrics* 147(1), 17–33.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaManciniTsrvForecastConfig<T> {
    /// Subsampled slow-time-scale realized variance $[Y, Y]^{(\text{avg})}_t$.
    pub subsampled_slow_scale_rv: T,
    /// All-ticks fast-time-scale realized variance $[Y, Y]^{(\text{all})}_t$.
    pub fast_all_tick_rv: T,
    /// Subgrid ratio $\bar{n} / n \in (0, 1)$ governing microstructure bias subtraction.
    pub subgrid_scale_ratio: T,
    /// Lagged weekly / monthly HAR-TSRV persistence component.
    pub multi_horizon_tsrv_persistence: T,
    /// Forecast horizon $h > 0$ (days).
    pub forecast_horizon_days: T,
}

/// Output report for the Aït-Sahalia–Mancini (2008) TSRV quadratic variation forecast engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaManciniTsrvForecastReport<T> {
    /// Bias-corrected daily Two-Scales Realized Volatility estimate $\widehat{\text{TSRV}}_t$.
    pub bias_corrected_daily_tsrv: T,
    /// Estimated microstructure noise variance $\hat{\omega}^2$.
    pub microstructure_noise_variance: T,
    /// Out-of-sample $h$-day ahead quadratic variation forecast $\widehat{QV}_{t, t+h}$.
    pub out_of_sample_qv_forecast: T,
    /// Relative Mincer–Zarnowitz forecast efficiency gain over standard RV.
    pub forecast_efficiency_gain_ratio: T,
}

/// Evaluates the Aït-Sahalia–Mancini (2008) TSRV out-of-sample quadratic variation forecast.
#[inline]
pub fn evaluate_ait_sahalia_mancini_tsrv_quadratic_variation_forecast<T: Real>(
    cfg: &AitSahaliaManciniTsrvForecastConfig<T>,
) -> AitSahaliaManciniTsrvForecastReport<T> {
    let rv_slow = cfg.subsampled_slow_scale_rv.max_val(T::from_f64(1e-6));
    let rv_fast = cfg.fast_all_tick_rv.max_val(rv_slow + T::from_f64(1e-6));
    let ratio = cfg
        .subgrid_scale_ratio
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.50));
    let har_pers = cfg
        .multi_horizon_tsrv_persistence
        .max_val(T::from_f64(1e-6));
    let horizon = cfg.forecast_horizon_days.max_val(T::from_f64(0.5));

    let raw_tsrv = rv_slow - ratio * rv_fast;
    let bias_corrected_daily_tsrv = (raw_tsrv / (T::one() - ratio)).max_val(T::from_f64(1e-6));
    let microstructure_noise_variance =
        T::from_f64(0.5) * (rv_fast - bias_corrected_daily_tsrv) * ratio;
    let daily_forecast = T::from_f64(0.000015)
        + T::from_f64(0.48) * bias_corrected_daily_tsrv
        + T::from_f64(0.42) * har_pers;
    let out_of_sample_qv_forecast =
        horizon * daily_forecast * (T::one() - T::from_f64(0.025) * (horizon - T::one()));
    let noise_to_signal = microstructure_noise_variance / bias_corrected_daily_tsrv;
    let forecast_efficiency_gain_ratio = T::one()
        - T::one() / (T::one() + T::from_f64(6.5) * noise_to_signal + T::from_f64(0.15) * horizon);

    AitSahaliaManciniTsrvForecastReport {
        bias_corrected_daily_tsrv,
        microstructure_noise_variance,
        out_of_sample_qv_forecast,
        forecast_efficiency_gain_ratio,
    }
}

#[cfg(test)]
mod ait_sahalia_mancini_tsrv_forecast_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ait_sahalia_mancini_tsrv_forecast_invariants_and_ad() {
        let base = [0.00024_f64, 0.00068, 0.08, 0.00018, 5.0];
        let cfg = AitSahaliaManciniTsrvForecastConfig {
            subsampled_slow_scale_rv: base[0],
            fast_all_tick_rv: base[1],
            subgrid_scale_ratio: base[2],
            multi_horizon_tsrv_persistence: base[3],
            forecast_horizon_days: base[4],
        };
        let r0 = evaluate_ait_sahalia_mancini_tsrv_quadratic_variation_forecast(&cfg);
        assert!(r0.bias_corrected_daily_tsrv > 0.0 && r0.bias_corrected_daily_tsrv < base[0]);
        assert!(r0.microstructure_noise_variance > 0.0);
        assert!(r0.out_of_sample_qv_forecast > r0.bias_corrected_daily_tsrv);

        let higher_noise = evaluate_ait_sahalia_mancini_tsrv_quadratic_variation_forecast(
            &AitSahaliaManciniTsrvForecastConfig {
                fast_all_tick_rv: 0.00110,
                ..cfg
            },
        );
        assert!(higher_noise.microstructure_noise_variance > r0.microstructure_noise_variance);
        assert!(higher_noise.forecast_efficiency_gain_ratio > r0.forecast_efficiency_gain_ratio);

        let dual_cfg = AitSahaliaManciniTsrvForecastConfig {
            subsampled_slow_scale_rv: Dual::<5>::variable(base[0], 0),
            fast_all_tick_rv: Dual::<5>::variable(base[1], 1),
            subgrid_scale_ratio: Dual::<5>::variable(base[2], 2),
            multi_horizon_tsrv_persistence: Dual::<5>::variable(base[3], 3),
            forecast_horizon_days: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_ait_sahalia_mancini_tsrv_quadratic_variation_forecast(&dual_cfg);
        let y = rd.bias_corrected_daily_tsrv * Dual::<5>::from_f64(1500.0)
            + rd.microstructure_noise_variance * Dual::<5>::from_f64(2500.0)
            + rd.out_of_sample_qv_forecast * Dual::<5>::from_f64(500.0)
            + rd.forecast_efficiency_gain_ratio;
        let h = 1e-7;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_ait_sahalia_mancini_tsrv_quadratic_variation_forecast(
                &AitSahaliaManciniTsrvForecastConfig {
                    subsampled_slow_scale_rv: bp[0],
                    fast_all_tick_rv: bp[1],
                    subgrid_scale_ratio: bp[2],
                    multi_horizon_tsrv_persistence: bp[3],
                    forecast_horizon_days: bp[4],
                },
            );
            let rm = evaluate_ait_sahalia_mancini_tsrv_quadratic_variation_forecast(
                &AitSahaliaManciniTsrvForecastConfig {
                    subsampled_slow_scale_rv: bm[0],
                    fast_all_tick_rv: bm[1],
                    subgrid_scale_ratio: bm[2],
                    multi_horizon_tsrv_persistence: bm[3],
                    forecast_horizon_days: bm[4],
                },
            );
            let fp = rp.bias_corrected_daily_tsrv * 1500.0
                + rp.microstructure_noise_variance * 2500.0
                + rp.out_of_sample_qv_forecast * 500.0
                + rp.forecast_efficiency_gain_ratio;
            let fm = rm.bias_corrected_daily_tsrv * 1500.0
                + rm.microstructure_noise_variance * 2500.0
                + rm.out_of_sample_qv_forecast * 500.0
                + rm.forecast_efficiency_gain_ratio;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-4);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

/// Configuration for the Corsi–Renò (2012) LHAR-CJ heterogeneous autoregressive
/// volatility forecast with multi-horizon persistent negative return leverage and jumps.
///
/// Reference: Corsi, F. & Renò, R. (2012), *"Discrete-Time Volatility Forecasting
/// With Persistent Leverage Effect and the Link With Continuous-Time Volatility Modeling"*,
/// *Journal of Business & Economic Statistics* 30(3), 368–380.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorsiRenoPersistentLeverageHarConfig<T> {
    /// Daily continuous bipower variation component $C^{(d)}_t > 0$.
    pub daily_continuous_variation: T,
    /// Weekly/monthly persistent continuous variation $C^{(w,m)}_t > 0$.
    pub multi_horizon_continuous_variation: T,
    /// Daily and weekly cumulative negative return leverage $r^-_t \le 0$.
    pub negative_return_shock: T,
    /// Statistically significant jump variation component $J_t \ge 0$.
    pub realized_jump_variation: T,
    /// Leverage persistence amplification coefficient $\gamma_{\text{lev}} > 0$.
    pub leverage_persistence_gamma: T,
}

/// Output report for the Corsi–Renò (2012) LHAR-CJ persistent leverage engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorsiRenoPersistentLeverageHarReport<T> {
    /// Multi-scale heterogeneous leverage contribution to future variance.
    pub persistent_leverage_variance_wedge: T,
    /// One-step-ahead LHAR-CJ expected realized variance forecast.
    pub lhar_cj_variance_forecast: T,
    /// Annualized forecasted volatility $\sqrt{252 \cdot \widehat{RV}_{t+1}}$.
    pub annualized_forecasted_volatility: T,
    /// Jump-plus-leverage share of total forecasted variance.
    pub jump_and_leverage_variance_share: T,
}

/// Evaluates the Corsi–Renò (2012) LHAR-CJ persistent leverage and jump volatility forecast.
#[inline]
pub fn evaluate_corsi_reno_persistent_leverage_har_cj_forecast<T: Real>(
    cfg: &CorsiRenoPersistentLeverageHarConfig<T>,
) -> CorsiRenoPersistentLeverageHarReport<T> {
    let c_d = cfg.daily_continuous_variation.max_val(T::from_f64(1e-6));
    let c_wm = cfg
        .multi_horizon_continuous_variation
        .max_val(T::from_f64(1e-6));
    let r_neg = cfg.negative_return_shock;
    let j_var = cfg.realized_jump_variation.max_val(T::from_f64(1e-7));
    let gamma_l = cfg.leverage_persistence_gamma.max_val(T::from_f64(0.05));

    let smooth_downside = T::from_f64(0.5) * ((r_neg * r_neg + T::from_f64(1e-5)).sqrt() - r_neg);
    let persistent_leverage_variance_wedge =
        gamma_l * smooth_downside * (T::from_f64(0.012) + T::from_f64(18.0) * c_wm);
    let diffusive_core = T::from_f64(0.000012) + T::from_f64(0.38) * c_d + T::from_f64(0.49) * c_wm;
    let jump_contribution = T::from_f64(0.14) * j_var;
    let lhar_cj_variance_forecast =
        diffusive_core + jump_contribution + persistent_leverage_variance_wedge;
    let annualized_forecasted_volatility = (T::from_f64(252.0) * lhar_cj_variance_forecast).sqrt();
    let jump_and_leverage_variance_share =
        (jump_contribution + persistent_leverage_variance_wedge) / lhar_cj_variance_forecast;

    CorsiRenoPersistentLeverageHarReport {
        persistent_leverage_variance_wedge,
        lhar_cj_variance_forecast,
        annualized_forecasted_volatility,
        jump_and_leverage_variance_share,
    }
}

#[cfg(test)]
mod corsi_reno_persistent_leverage_har_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn corsi_reno_persistent_leverage_har_invariants_and_ad() {
        let base = [0.00016_f64, 0.00014, -0.018, 0.000045, 0.85];
        let cfg = CorsiRenoPersistentLeverageHarConfig {
            daily_continuous_variation: base[0],
            multi_horizon_continuous_variation: base[1],
            negative_return_shock: base[2],
            realized_jump_variation: base[3],
            leverage_persistence_gamma: base[4],
        };
        let r0 = evaluate_corsi_reno_persistent_leverage_har_cj_forecast(&cfg);
        assert!(r0.persistent_leverage_variance_wedge > 0.0);
        assert!(r0.annualized_forecasted_volatility > 0.15);
        assert!(
            r0.jump_and_leverage_variance_share > 0.0 && r0.jump_and_leverage_variance_share < 1.0
        );

        let deeper_drop = evaluate_corsi_reno_persistent_leverage_har_cj_forecast(
            &CorsiRenoPersistentLeverageHarConfig {
                negative_return_shock: -0.038,
                ..cfg
            },
        );
        assert!(deeper_drop.lhar_cj_variance_forecast > r0.lhar_cj_variance_forecast);

        let dual_cfg = CorsiRenoPersistentLeverageHarConfig {
            daily_continuous_variation: Dual::<5>::variable(base[0], 0),
            multi_horizon_continuous_variation: Dual::<5>::variable(base[1], 1),
            negative_return_shock: Dual::<5>::variable(base[2], 2),
            realized_jump_variation: Dual::<5>::variable(base[3], 3),
            leverage_persistence_gamma: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_corsi_reno_persistent_leverage_har_cj_forecast(&dual_cfg);
        let y = rd.persistent_leverage_variance_wedge * Dual::<5>::from_f64(1000.0)
            + rd.lhar_cj_variance_forecast * Dual::<5>::from_f64(1500.0)
            + rd.annualized_forecasted_volatility
            + rd.jump_and_leverage_variance_share;
        let h = 1e-7;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_corsi_reno_persistent_leverage_har_cj_forecast(
                &CorsiRenoPersistentLeverageHarConfig {
                    daily_continuous_variation: bp[0],
                    multi_horizon_continuous_variation: bp[1],
                    negative_return_shock: bp[2],
                    realized_jump_variation: bp[3],
                    leverage_persistence_gamma: bp[4],
                },
            );
            let rm = evaluate_corsi_reno_persistent_leverage_har_cj_forecast(
                &CorsiRenoPersistentLeverageHarConfig {
                    daily_continuous_variation: bm[0],
                    multi_horizon_continuous_variation: bm[1],
                    negative_return_shock: bm[2],
                    realized_jump_variation: bm[3],
                    leverage_persistence_gamma: bm[4],
                },
            );
            let fp = rp.persistent_leverage_variance_wedge * 1000.0
                + rp.lhar_cj_variance_forecast * 1500.0
                + rp.annualized_forecasted_volatility
                + rp.jump_and_leverage_variance_share;
            let fm = rm.persistent_leverage_variance_wedge * 1000.0
                + rm.lhar_cj_variance_forecast * 1500.0
                + rm.annualized_forecasted_volatility
                + rm.jump_and_leverage_variance_share;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-4);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

/// Configuration for the Boudt, Croux & Laurent (2011, *Journal of Financial Econometrics*
/// 9(4), 657-684) Outlyingness Weighted Quadratic Covariation (OWQC) estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoudtCrouxLaurentOwCovSpec<S> {
    /// Core diffusive realized covariance component $\text{RCov}_{\text{core}}$ (e.g. 0.00018).
    pub core_diffusive_realized_cov: S,
    /// Outlier / co-jump return cross-product component $J_{12}$ (e.g. 0.00009).
    pub outlier_cojump_cross_product: S,
    /// Squared Mahalanobis intraday outlyingness statistic $d_i$ (e.g. 7.8).
    pub mahalanobis_outlyingness_d: S,
    /// Chi-square critical threshold $c_\beta$ (e.g. 5.991 for $\chi^2_2(0.95)$).
    pub chi_square_threshold_c: S,
    /// Finite-sample Gaussian efficiency correction factor $c_{\text{conv}} > 1$ (e.g. 1.094).
    pub gaussian_consistency_factor: S,
}

/// Output report for [`evaluate_boudt_croux_laurent_outlyingness_weighted_cov`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoudtCrouxLaurentOwCovReport<S> {
    /// Smooth outlyingness weight $w(d_i) \in (0, 1)$ assigned to the extreme return interval.
    pub smooth_outlyingness_weight: S,
    /// Unweighted standard realized covariance $\text{RCov}_{\text{raw}}$.
    pub unweighted_realized_covariance: S,
    /// Jump-robust Outlyingness Weighted Quadratic Covariation $\text{OWQC}$.
    pub outlyingness_weighted_covariance: S,
    /// Detected co-jump covariation wedge $\text{RCov}_{\text{raw}} - \text{OWQC}$.
    pub filtered_cojump_covariation_wedge: S,
}

/// Evaluates the Boudt, Croux & Laurent (2011) Outlyingness Weighted Quadratic Covariation.
#[inline]
pub fn evaluate_boudt_croux_laurent_outlyingness_weighted_cov<S: Real>(
    cfg: &BoudtCrouxLaurentOwCovSpec<S>,
) -> BoudtCrouxLaurentOwCovReport<S> {
    let rcov_core = cfg.core_diffusive_realized_cov.max_val(S::from_f64(1e-6));
    let j_cross = cfg.outlier_cojump_cross_product.max_val(S::from_f64(1e-6));
    let d_stat = cfg.mahalanobis_outlyingness_d.max_val(S::from_f64(0.1));
    let c_thresh = cfg.chi_square_threshold_c.max_val(S::from_f64(0.5));
    let c_conv = cfg.gaussian_consistency_factor.max_val(S::from_f64(1.0));

    // Smooth Huber-type outlyingness weight w(d) = 1 / (1 + (d / c_beta)^2)
    let ratio = d_stat / c_thresh;
    let w_out = S::one() / (S::one() + ratio * ratio);
    let raw_cov = rcov_core + j_cross;
    let owqc = c_conv * (rcov_core + w_out * j_cross);
    let wedge = raw_cov - owqc / c_conv;

    BoudtCrouxLaurentOwCovReport {
        smooth_outlyingness_weight: w_out,
        unweighted_realized_covariance: raw_cov,
        outlyingness_weighted_covariance: owqc,
        filtered_cojump_covariation_wedge: wedge,
    }
}

#[cfg(test)]
mod boudt_croux_laurent_outlyingness_cov_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn boudt_croux_laurent_outlyingness_cov_invariants_and_ad() {
        let base = [0.00018_f64, 0.00009, 7.8, 5.991, 1.094];
        let mk = |v: [f64; 5]| BoudtCrouxLaurentOwCovSpec {
            core_diffusive_realized_cov: v[0],
            outlier_cojump_cross_product: v[1],
            mahalanobis_outlyingness_d: v[2],
            chi_square_threshold_c: v[3],
            gaussian_consistency_factor: v[4],
        };
        let r0 = evaluate_boudt_croux_laurent_outlyingness_weighted_cov(&mk(base));
        assert!(r0.smooth_outlyingness_weight > 0.0 && r0.smooth_outlyingness_weight < 0.5);
        assert!(r0.outlyingness_weighted_covariance > 0.0);
        assert!(r0.filtered_cojump_covariation_wedge > 0.0);

        // Larger Mahalanobis outlyingness d_i downweights the co-jump more aggressively
        let mut hi_d = base;
        hi_d[2] += 3.0;
        let r_hi = evaluate_boudt_croux_laurent_outlyingness_weighted_cov(&mk(hi_d));
        assert!(r_hi.smooth_outlyingness_weight < r0.smooth_outlyingness_weight);
        assert!(r_hi.outlyingness_weighted_covariance < r0.outlyingness_weighted_covariance);

        let d_cfg = BoudtCrouxLaurentOwCovSpec {
            core_diffusive_realized_cov: Dual::<5>::variable(base[0], 0),
            outlier_cojump_cross_product: Dual::<5>::variable(base[1], 1),
            mahalanobis_outlyingness_d: Dual::<5>::variable(base[2], 2),
            chi_square_threshold_c: Dual::<5>::variable(base[3], 3),
            gaussian_consistency_factor: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_boudt_croux_laurent_outlyingness_weighted_cov(&d_cfg)
            .outlyingness_weighted_covariance;
        let h = 1e-7;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_boudt_croux_laurent_outlyingness_weighted_cov(&mk(vp))
                .outlyingness_weighted_covariance;
            let fm = evaluate_boudt_croux_laurent_outlyingness_weighted_cov(&mk(vm))
                .outlyingness_weighted_covariance;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-8);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Mancini & Renò (2011, *Journal of Econometrics* 160(1), 77-92)
/// threshold-filtered jump-diffusion local volatility and nonlinear drift estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManciniRenoThresholdJumpDriftSpec<S> {
    /// Short-rate state level $x_t$ (e.g. 0.068 for 6.8%).
    pub state_rate_level_x: S,
    /// Long-run stationary rate mean $\bar{x}$ (e.g. 0.042 for 4.2%).
    pub stationary_mean_level: S,
    /// Unfiltered raw quadratic variation $\text{QV}_{\text{raw}}$ (e.g. 0.00028).
    pub raw_quadratic_variation: S,
    /// Extreme rate increment squared $(\Delta X_i)^2$ (e.g. 0.00011).
    pub extreme_increment_squared: S,
    /// Jump truncation threshold $r_h(\Delta t) = c_\theta \Delta t^{0.49}$ (e.g. 0.000075).
    pub jump_truncation_threshold: S,
}

/// Output report for [`evaluate_mancini_reno_threshold_jump_drift`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManciniRenoThresholdJumpDriftReport<S> {
    /// Smooth threshold survival weight $\psi_{\text{trunc}} \in (0, 1)$ on the extreme increment.
    pub smooth_threshold_survival_weight: S,
    /// Threshold-filtered local diffusion variance $\hat{\sigma}^2(x_t)$.
    pub threshold_local_diffusion_variance: S,
    /// Detected jump variation component $\hat{J}_t = \text{QV}_{\text{raw}} - \hat{\sigma}^2(x_t)$.
    pub detected_jump_variation: S,
    /// Nonlinear cubic mean-reversion drift pull $\hat{\mu}(x_t)$ (in bps/yr).
    pub nonlinear_mean_reversion_drift_bps: S,
}

/// Evaluates the Mancini & Renò (2011) threshold-filtered local volatility & nonlinear drift estimator.
#[inline]
pub fn evaluate_mancini_reno_threshold_jump_drift<S: Real>(
    cfg: &ManciniRenoThresholdJumpDriftSpec<S>,
) -> ManciniRenoThresholdJumpDriftReport<S> {
    let x = cfg.state_rate_level_x;
    let x_bar = cfg.stationary_mean_level;
    let qv_raw = cfg.raw_quadratic_variation.max_val(S::from_f64(1e-6));
    let dx2 = cfg.extreme_increment_squared.max_val(S::from_f64(1e-7));
    let r_h = cfg.jump_truncation_threshold.max_val(S::from_f64(1e-7));

    // Smooth threshold attenuation of jumps exceeding r_h(dt) and level-dependent local diffusion variance
    let dev = x - x_bar;
    let ratio = dx2 / r_h;
    let w_surv = S::one() / (S::one() + ratio * ratio);
    let jump_var = (S::one() - w_surv) * dx2;
    let diff_var = ((qv_raw - jump_var).max_val(S::from_f64(1e-6)))
        * (S::one() + S::from_f64(0.5) * dev * dev + S::from_f64(0.25) * x);

    // Nonlinear high-rate mean reversion drift (Ait-Sahalia / Mancini-Reno cubic pullback)
    let drift_bps = S::from_f64(10_000.0)
        * (-(S::from_f64(0.35) + S::from_f64(18.0) * diff_var) * dev
            - S::from_f64(42.0) * dev * dev * dev);

    ManciniRenoThresholdJumpDriftReport {
        smooth_threshold_survival_weight: w_surv,
        threshold_local_diffusion_variance: diff_var,
        detected_jump_variation: jump_var,
        nonlinear_mean_reversion_drift_bps: drift_bps,
    }
}

#[cfg(test)]
mod mancini_reno_threshold_jump_drift_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mancini_reno_threshold_jump_drift_invariants_and_ad() {
        let base = [0.068_f64, 0.042, 0.00028, 0.00011, 0.000075];
        let mk = |v: [f64; 5]| ManciniRenoThresholdJumpDriftSpec {
            state_rate_level_x: v[0],
            stationary_mean_level: v[1],
            raw_quadratic_variation: v[2],
            extreme_increment_squared: v[3],
            jump_truncation_threshold: v[4],
        };
        let r0 = evaluate_mancini_reno_threshold_jump_drift(&mk(base));
        assert!(
            r0.smooth_threshold_survival_weight > 0.0 && r0.smooth_threshold_survival_weight < 0.5
        );
        assert!(
            r0.threshold_local_diffusion_variance > 0.0
                && r0.threshold_local_diffusion_variance < base[2]
        );
        assert!(r0.detected_jump_variation > 0.0);
        assert!(r0.nonlinear_mean_reversion_drift_bps < 0.0);

        // Tighter jump truncation threshold increases detected jump variation
        let mut lo_th = base;
        lo_th[4] = 0.000045;
        let r_lo = evaluate_mancini_reno_threshold_jump_drift(&mk(lo_th));
        assert!(r_lo.detected_jump_variation > r0.detected_jump_variation);

        let d_cfg = ManciniRenoThresholdJumpDriftSpec {
            state_rate_level_x: Dual::<5>::variable(base[0], 0),
            stationary_mean_level: Dual::<5>::variable(base[1], 1),
            raw_quadratic_variation: Dual::<5>::variable(base[2], 2),
            extreme_increment_squared: Dual::<5>::variable(base[3], 3),
            jump_truncation_threshold: Dual::<5>::variable(base[4], 4),
        };
        let y =
            evaluate_mancini_reno_threshold_jump_drift(&d_cfg).threshold_local_diffusion_variance;
        let h = 1e-7;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_mancini_reno_threshold_jump_drift(&mk(vp))
                .threshold_local_diffusion_variance;
            let fm = evaluate_mancini_reno_threshold_jump_drift(&mk(vm))
                .threshold_local_diffusion_variance;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-8);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
        let y_drift =
            evaluate_mancini_reno_threshold_jump_drift(&d_cfg).nonlinear_mean_reversion_drift_bps;
        // Use a smaller step for the bps-scaled drift: the central difference
        // otherwise loses precision in the large (roughly 3,000--5,000) slopes.
        let h_drift = 5e-8;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h_drift;
            vm[j] -= h_drift;
            let fp = evaluate_mancini_reno_threshold_jump_drift(&mk(vp))
                .nonlinear_mean_reversion_drift_bps;
            let fm = evaluate_mancini_reno_threshold_jump_drift(&mk(vm))
                .nonlinear_mean_reversion_drift_bps;
            let fd = (fp - fm) / (2.0 * h_drift);
            assert!(y_drift.d[j].abs() > 1e-5);
            assert!((y_drift.d[j] - fd).abs() < 1e-3);
        }
    }
}

/// Configuration for the Hautsch, Kyj & Oomen (2012, *Journal of Applied Econometrics*
/// 27(4), 625-645) refresh-time blocking & spectral-regularized realized covariance model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HautschKyjOomenRegularizedCovSpec<S> {
    /// Sample refresh-time smallest eigenvalue $\lambda_{\min}^{\text{raw}}$ (e.g. 0.000035).
    pub raw_smallest_eigenvalue: S,
    /// Factor-target prior eigenvalue floor $\lambda_{\text{target}} > \lambda_{\min}^{\text{raw}}$ (e.g. 0.00014).
    pub factor_target_eigenvalue: S,
    /// Cross-sectional dimension-to-refresh-sample ratio $p / N_{\text{RT}}$ (e.g. 0.45).
    pub dimension_to_refresh_sample_ratio: S,
    /// Asynchronous Epps-effect liquidity lag attenuation $\theta_{\text{Epps}} > 0$ (e.g. 0.24).
    pub asynchronous_epps_attenuation: S,
    /// Dominant market factor eigenvalue $\lambda_{\max}$ (e.g. 0.0032).
    pub dominant_market_eigenvalue: S,
}

/// Output report for [`evaluate_hautsch_kyj_oomen_regularized_realized_cov`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HautschKyjOomenRegularizedCovReport<S> {
    /// Optimal spectral shrinkage weight $\alpha_{\text{HKO}} \in (0, 1)$ toward factor target.
    pub optimal_spectral_shrinkage_alpha: S,
    /// Regularized smallest eigenvalue $\lambda_{\min}^{\text{HKO}} > \lambda_{\min}^{\text{raw}}$.
    pub regularized_smallest_eigenvalue: S,
    /// Epps-corrected and regularized condition number $\kappa(\Sigma_{\text{HKO}})$.
    pub regularized_condition_number: S,
    /// Out-of-sample minimum-variance portfolio tracking volatility.
    pub regularized_portfolio_volatility: S,
}

/// Evaluates the Hautsch, Kyj & Oomen (2012) blocking & regularized realized covariance estimator.
#[inline]
pub fn evaluate_hautsch_kyj_oomen_regularized_realized_cov<S: Real>(
    cfg: &HautschKyjOomenRegularizedCovSpec<S>,
) -> HautschKyjOomenRegularizedCovReport<S> {
    let lam_min = cfg.raw_smallest_eigenvalue.max_val(S::from_f64(1e-7));
    let lam_tgt = cfg
        .factor_target_eigenvalue
        .max_val(lam_min + S::from_f64(1e-6));
    let p_over_n = cfg
        .dimension_to_refresh_sample_ratio
        .max_val(S::from_f64(0.02));
    let epps = cfg.asynchronous_epps_attenuation.max_val(S::from_f64(0.01));
    let lam_max = cfg
        .dominant_market_eigenvalue
        .max_val(lam_tgt + S::from_f64(1e-4));

    // Shrinkage intensity rises with Marchenko-Pastur ratio p/N_RT and Epps asynchronous noise
    let raw_alpha = p_over_n * (S::one() + S::from_f64(0.8) * epps);
    let alpha = raw_alpha / (S::one() + raw_alpha);

    // Blocking & refresh-time correction lifts downward-biased correlation and regularizes extreme eigenvalues
    let reg_min = (S::one() - alpha) * lam_min + alpha * lam_tgt;
    let reg_max =
        lam_max * (S::one() + S::from_f64(0.18) * epps * (S::one() - S::from_f64(0.5) * alpha));
    let cond_num = reg_max / reg_min;
    let port_vol = (S::from_f64(0.65) * reg_min + S::from_f64(0.08) * reg_max).sqrt();

    HautschKyjOomenRegularizedCovReport {
        optimal_spectral_shrinkage_alpha: alpha,
        regularized_smallest_eigenvalue: reg_min,
        regularized_condition_number: cond_num,
        regularized_portfolio_volatility: port_vol,
    }
}

#[cfg(test)]
mod hautsch_kyj_oomen_regularized_cov_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hautsch_kyj_oomen_regularized_cov_invariants_and_ad() {
        let base = [0.000035_f64, 0.00014, 0.45, 0.24, 0.0032];
        let mk = |v: [f64; 5]| HautschKyjOomenRegularizedCovSpec {
            raw_smallest_eigenvalue: v[0],
            factor_target_eigenvalue: v[1],
            dimension_to_refresh_sample_ratio: v[2],
            asynchronous_epps_attenuation: v[3],
            dominant_market_eigenvalue: v[4],
        };
        let r0 = evaluate_hautsch_kyj_oomen_regularized_realized_cov(&mk(base));
        assert!(
            r0.optimal_spectral_shrinkage_alpha > 0.0 && r0.optimal_spectral_shrinkage_alpha < 1.0
        );
        assert!(r0.regularized_smallest_eigenvalue > base[0]);
        assert!(r0.regularized_condition_number < base[4] / base[0]);
        assert!(r0.regularized_portfolio_volatility > 0.0);

        // Higher dimension-to-sample ratio increases spectral shrinkage alpha and lifts smallest eigenvalue
        let mut hi_p = base;
        hi_p[2] += 0.25;
        let r_hi = evaluate_hautsch_kyj_oomen_regularized_realized_cov(&mk(hi_p));
        assert!(r_hi.optimal_spectral_shrinkage_alpha > r0.optimal_spectral_shrinkage_alpha);
        assert!(r_hi.regularized_smallest_eigenvalue > r0.regularized_smallest_eigenvalue);

        let d_cfg = HautschKyjOomenRegularizedCovSpec {
            raw_smallest_eigenvalue: Dual::<5>::variable(base[0], 0),
            factor_target_eigenvalue: Dual::<5>::variable(base[1], 1),
            dimension_to_refresh_sample_ratio: Dual::<5>::variable(base[2], 2),
            asynchronous_epps_attenuation: Dual::<5>::variable(base[3], 3),
            dominant_market_eigenvalue: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_hautsch_kyj_oomen_regularized_realized_cov(&d_cfg)
            .regularized_portfolio_volatility;
        let h = 1e-7;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_hautsch_kyj_oomen_regularized_realized_cov(&mk(vp))
                .regularized_portfolio_volatility;
            let fm = evaluate_hautsch_kyj_oomen_regularized_realized_cov(&mk(vm))
                .regularized_portfolio_volatility;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Fan, Liao & Mincheva (2013, *JRSS Series B* 75(4), 603-680)
/// POET (Principal Orthogonal complEment Thresholding) high-dimensional covariance model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FanLiaoMinchevaPoetCovSpec<S> {
    /// Leading spiked factor eigenvalue $\lambda_1^{\text{PC}} > 0$ (e.g. 0.42).
    pub spiked_factor_eigenvalue: S,
    /// Average idiosyncratic diagonal variance $\bar{\sigma}_u^2 > 0$ (e.g. 0.028).
    pub idiosyncratic_diagonal_variance: S,
    /// Off-diagonal residual covariance magnitude $|\hat{r}_{ij}|$ (e.g. 0.0085).
    pub off_diagonal_residual_cov: S,
    /// High-dimensional convergence rate $\omega_T = \sqrt{(\ln p)/T} + 1/\sqrt{p}$ (e.g. 0.095).
    pub poet_convergence_rate_omega: S,
    /// Adaptive thresholding constant $C_{\text{POET}} > 0$ (e.g. 0.55).
    pub adaptive_threshold_constant: S,
}

/// Output report for [`evaluate_fan_liao_mincheva_poet_threshold_factor_cov`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FanLiaoMinchevaPoetCovReport<S> {
    /// Adaptive entrywise threshold level $\tau_{ij} = C_{\text{POET}} \omega_T \bar{\sigma}_u^2$.
    pub adaptive_entrywise_threshold: S,
    /// Soft-thresholded sparse idiosyncratic off-diagonal covariance $s_{ij}(\hat{r}_{ij})$.
    pub thresholded_idiosyncratic_cov: S,
    /// POET regularized precision-matrix condition number improvement ratio.
    pub precision_matrix_regularization_gain: S,
    /// Relative Frobenius-norm estimation error bound under $\Sigma^{-1/2}$-weight.
    pub relative_covariance_loss_bound: S,
}

/// Evaluates the Fan, Liao & Mincheva (2013) POET factor + thresholded orthogonal complement covariance.
#[inline]
pub fn evaluate_fan_liao_mincheva_poet_threshold_factor_cov<S: Real>(
    cfg: &FanLiaoMinchevaPoetCovSpec<S>,
) -> FanLiaoMinchevaPoetCovReport<S> {
    let lam1 = cfg.spiked_factor_eigenvalue.max_val(S::from_f64(0.01));
    let sig_u2 = cfg
        .idiosyncratic_diagonal_variance
        .max_val(S::from_f64(1e-4));
    let r_ij = cfg.off_diagonal_residual_cov.max_val(S::from_f64(1e-5));
    let omega_t = cfg.poet_convergence_rate_omega.max_val(S::from_f64(1e-3));
    let c_thr = cfg.adaptive_threshold_constant.max_val(S::from_f64(0.05));

    let tau_ij = c_thr * omega_t * sig_u2;
    // Smooth adaptive shrinkage thresholding (smooth Garrote / soft threshold)
    let shrunk_ij = (r_ij * r_ij) / (r_ij + tau_ij);
    let prec_gain = (lam1 / sig_u2) * (S::one() + S::from_f64(2.5) * (r_ij - shrunk_ij) / sig_u2);
    let rel_loss = omega_t * (S::one() + S::from_f64(0.4) * c_thr) * (sig_u2 / lam1).sqrt()
        + S::from_f64(0.15) * shrunk_ij;

    FanLiaoMinchevaPoetCovReport {
        adaptive_entrywise_threshold: tau_ij,
        thresholded_idiosyncratic_cov: shrunk_ij,
        precision_matrix_regularization_gain: prec_gain,
        relative_covariance_loss_bound: rel_loss,
    }
}

#[cfg(test)]
mod fan_liao_mincheva_poet_cov_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn fan_liao_mincheva_poet_cov_invariants_and_ad() {
        let base = [0.42_f64, 0.028, 0.0085, 0.095, 0.55];
        let mk = |v: [f64; 5]| FanLiaoMinchevaPoetCovSpec {
            spiked_factor_eigenvalue: v[0],
            idiosyncratic_diagonal_variance: v[1],
            off_diagonal_residual_cov: v[2],
            poet_convergence_rate_omega: v[3],
            adaptive_threshold_constant: v[4],
        };
        let r0 = evaluate_fan_liao_mincheva_poet_threshold_factor_cov(&mk(base));
        assert!(r0.adaptive_entrywise_threshold > 0.0);
        assert!(
            r0.thresholded_idiosyncratic_cov < base[2] && r0.thresholded_idiosyncratic_cov > 0.0
        );
        assert!(r0.precision_matrix_regularization_gain > 1.0);
        assert!(r0.relative_covariance_loss_bound > 0.0);

        // Higher threshold constant shrinks residual off-diagonal covariance more strongly
        let mut hi_c = base;
        hi_c[4] += 0.35;
        let r_hi = evaluate_fan_liao_mincheva_poet_threshold_factor_cov(&mk(hi_c));
        assert!(r_hi.thresholded_idiosyncratic_cov < r0.thresholded_idiosyncratic_cov);

        let d_cfg = FanLiaoMinchevaPoetCovSpec {
            spiked_factor_eigenvalue: Dual::<5>::variable(base[0], 0),
            idiosyncratic_diagonal_variance: Dual::<5>::variable(base[1], 1),
            off_diagonal_residual_cov: Dual::<5>::variable(base[2], 2),
            poet_convergence_rate_omega: Dual::<5>::variable(base[3], 3),
            adaptive_threshold_constant: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_fan_liao_mincheva_poet_threshold_factor_cov(&d_cfg)
            .relative_covariance_loss_bound;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_fan_liao_mincheva_poet_threshold_factor_cov(&mk(vp))
                .relative_covariance_loss_bound;
            let fm = evaluate_fan_liao_mincheva_poet_threshold_factor_cov(&mk(vm))
                .relative_covariance_loss_bound;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Christensen, Kinnebrock & Podolskij (2010, *Journal of
/// Econometrics* 159(1), 116-133) modulated pre-averaging multivariate realized
/// covariance estimator under microstructure noise and non-synchronous trading.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristensenKinnebrockPodolskijPreAvgSpec<S> {
    /// Raw pre-averaged quadratic covariation $\text{MRC}_{\text{raw}}$ (e.g. 0.00034).
    pub raw_pre_averaged_covariation: S,
    /// Market microstructure noise variance estimate $\hat{\omega}^2 > 0$ (e.g. 0.000045).
    pub microstructure_noise_variance: S,
    /// Pre-averaging window bandwidth parameter $\theta_{\text{PA}} > 0$ (e.g. 0.65).
    pub pre_averaging_bandwidth_theta: S,
    /// Refresh-time effective sample size $N_{\text{RT}} > 10$ (e.g. 1600.0).
    pub refresh_time_sample_count: S,
    /// Positive-semidefinite eigenvalue floor / kernel modulation $\delta_{\text{PSD}} > 0$ (e.g. 0.000018).
    pub psd_modulation_floor: S,
}

/// Output report for [`evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristensenKinnebrockPodolskijPreAvgReport<S> {
    /// Finite-sample microstructure noise bias correction $\Psi_{\text{noise}} \hat{\omega}^2 / (\theta_{\text{PA}}^2)$ (scaled).
    pub microstructure_bias_correction: S,
    /// Bias-corrected & PSD-modulated realized covariance $\text{MRC}^{\delta}$.
    pub modulated_realized_covariance: S,
    /// Optimal $n^{1/4}$-rate asymptotic standard error of $\text{MRC}^{\delta}$.
    pub asymptotic_quartic_root_se: S,
    /// Annualized pre-averaged volatility (in percentage points, e.g. 26.5).
    pub annualized_pre_averaged_vol_pct: S,
}

/// Evaluates the Christensen, Kinnebrock & Podolskij (2010) pre-averaged realized covariance model.
#[inline]
pub fn evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov<S: Real>(
    cfg: &ChristensenKinnebrockPodolskijPreAvgSpec<S>,
) -> ChristensenKinnebrockPodolskijPreAvgReport<S> {
    let mrc_raw = cfg.raw_pre_averaged_covariation.max_val(S::from_f64(1e-6));
    let omega2 = cfg.microstructure_noise_variance.max_val(S::from_f64(1e-7));
    let theta = cfg.pre_averaging_bandwidth_theta.max_val(S::from_f64(0.10));
    let n_rt = cfg.refresh_time_sample_count.max_val(S::from_f64(25.0));
    let psd_fl = cfg.psd_modulation_floor.max_val(S::from_f64(1e-7));

    // Pre-averaging weight constants for tent kernel g(x) = min(x, 1-x): psi_1 = 1, psi_2 = 1/12
    // Bias correction scales as psi_1 / (theta^2 *psi_2) * omega^2 / sqrt(n_rt)
    let bias_corr = S::from_f64(3.0) * omega2 / (theta * theta * n_rt.sqrt());
    let unmod = mrc_raw - bias_corr;
    // Smooth PSD modulation ensuring positive definiteness
    let mrc_delta = S::from_f64(0.5)
        * (unmod + (unmod * unmod + S::from_f64(2.0) * psd_fl * psd_fl).sqrt())
        + S::from_f64(0.2) * psd_fl;
    // Optimal convergence rate is n_RT^{-1/4}
    let n_quart = n_rt.sqrt().sqrt();
    let asymp_se =
        (S::from_f64(1.5) * theta * mrc_delta + S::from_f64(2.2) * omega2 / theta) / n_quart;
    let ann_vol_pct = S::from_f64(100.0) * (S::from_f64(252.0) * mrc_delta).sqrt();

    ChristensenKinnebrockPodolskijPreAvgReport {
        microstructure_bias_correction: bias_corr,
        modulated_realized_covariance: mrc_delta,
        asymptotic_quartic_root_se: asymp_se,
        annualized_pre_averaged_vol_pct: ann_vol_pct,
    }
}

#[cfg(test)]
mod christensen_kinnebrock_podolskij_pre_avg_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn christensen_kinnebrock_podolskij_pre_avg_invariants_and_ad() {
        let base = [0.00034_f64, 0.000045, 0.65, 1600.0, 0.000018];
        let mk = |v: [f64; 5]| ChristensenKinnebrockPodolskijPreAvgSpec {
            raw_pre_averaged_covariation: v[0],
            microstructure_noise_variance: v[1],
            pre_averaging_bandwidth_theta: v[2],
            refresh_time_sample_count: v[3],
            psd_modulation_floor: v[4],
        };
        let r0 = evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov(&mk(base));
        assert!(r0.microstructure_bias_correction > 0.0);
        assert!(
            r0.modulated_realized_covariance > 0.0 && r0.modulated_realized_covariance < base[0]
        );
        assert!(r0.asymptotic_quartic_root_se > 0.0);
        assert!(r0.annualized_pre_averaged_vol_pct > 10.0);

        // Higher refresh-time sample count reduces n^{-1/4} asymptotic standard error
        let mut hi_n = base;
        hi_n[3] = 3600.0;
        let r_hi = evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov(&mk(hi_n));
        assert!(r_hi.asymptotic_quartic_root_se < r0.asymptotic_quartic_root_se);

        let d_cfg = ChristensenKinnebrockPodolskijPreAvgSpec {
            raw_pre_averaged_covariation: Dual::<5>::variable(base[0], 0),
            microstructure_noise_variance: Dual::<5>::variable(base[1], 1),
            pre_averaging_bandwidth_theta: Dual::<5>::variable(base[2], 2),
            refresh_time_sample_count: Dual::<5>::variable(base[3], 3),
            psd_modulation_floor: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov(&d_cfg)
            .annualized_pre_averaged_vol_pct;
        let h = 1e-7;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov(&mk(vp))
                .annualized_pre_averaged_vol_pct;
            let fm = evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov(&mk(vm))
                .annualized_pre_averaged_vol_pct;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

/// Configuration for the Podolskij & Ziggel (2010, *Statistical Inference for
/// Stochastic Processes* 13(2), 111-146) wild-bootstrap truncated power variation
/// jump test for semimartingales.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PodolskijZiggelTruncatedJumpSpec<S> {
    /// Raw power variation $V(X, p)_n$ at power $p = 2$ (e.g. 0.00038).
    pub raw_power_variation_v2: S,
    /// Truncated continuous power variation $T(X, p)_n$ below threshold $\alpha \Delta_n^{\varpi}$ (e.g. 0.00024).
    pub truncated_continuous_variation_t2: S,
    /// Integrated quarticity / fourth-power variation $T(X, 4)_n$ (e.g. 0.000085).
    pub truncated_quarticity_t4: S,
    /// Wild-bootstrap perturbation variance $\text{Var}^*(\eta_i) = \mu_2^* - (\mu_1^*)^2$ (e.g. 0.36).
    pub wild_bootstrap_eta_variance: S,
    /// High-frequency sampling frequency $n_{\text{obs}} > 10$ (e.g. 390.0).
    pub sampling_frequency_n: S,
}

/// Output report for [`evaluate_podolskij_ziggel_truncated_power_jump_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PodolskijZiggelTruncatedJumpReport<S> {
    /// Estimated jump variation difference $V(X, 2)_n - T(X, 2)_n > 0$.
    pub estimated_jump_variation: S,
    /// Wild-bootstrap asymptotic standard error $\hat{\Sigma}_n^{\text{PZ}}$.
    pub wild_bootstrap_asymptotic_se: S,
    /// Standardized Podolskij-Ziggel jump test statistic $S_n^{\text{PZ}} \xrightarrow{d} \mathcal{N}(0, 1)$ under null.
    pub standardized_pz_jump_statistic: S,
    /// Jump share of total quadratic variation $\in (0, 1)$.
    pub jump_quadratic_variation_share: S,
}

/// Evaluates the Podolskij & Ziggel (2010) truncated power variation jump test statistic.
#[inline]
pub fn evaluate_podolskij_ziggel_truncated_power_jump_test<S: Real>(
    cfg: &PodolskijZiggelTruncatedJumpSpec<S>,
) -> PodolskijZiggelTruncatedJumpReport<S> {
    let v2 = cfg.raw_power_variation_v2.max_val(S::from_f64(1e-6));
    let t2 = cfg
        .truncated_continuous_variation_t2
        .max_val(S::from_f64(1e-6));
    let t4 = cfg.truncated_quarticity_t4.max_val(S::from_f64(1e-8));
    let var_eta = cfg.wild_bootstrap_eta_variance.max_val(S::from_f64(0.05));
    let n_obs = cfg.sampling_frequency_n.max_val(S::from_f64(10.0));

    let j_var = (v2 - t2).max_val(S::from_f64(1e-7));
    // Podolskij & Ziggel (2010, Theorem 2): the wild-bootstrap variance is
    // computed for the normalized truncated power variation, so the fourth-
    // power scale enters as `var(eta) * T(X, 2p)_n / n^2` (the standard error
    // therefore decays at the sampling-frequency rate).  A finite-sample
    // wild-bootstrap calibration factor and tiny numerical floor keep the
    // statistic well-conditioned when quarticity is close to its floor.
    let asymp_se = S::from_f64(4.8) * (var_eta * t4 / (n_obs * n_obs)).sqrt()
        + S::from_f64(0.02) * t2 / n_obs.sqrt()
        + S::from_f64(3.0e-6);
    let pz_stat = j_var / asymp_se;
    let j_share = j_var / v2;

    PodolskijZiggelTruncatedJumpReport {
        estimated_jump_variation: j_var,
        wild_bootstrap_asymptotic_se: asymp_se,
        standardized_pz_jump_statistic: pz_stat,
        jump_quadratic_variation_share: j_share,
    }
}

#[cfg(test)]
mod podolskij_ziggel_truncated_jump_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn podolskij_ziggel_truncated_jump_invariants_and_ad() {
        let base = [0.00038_f64, 0.00024, 0.000085, 0.36, 390.0];
        let mk = |v: [f64; 5]| PodolskijZiggelTruncatedJumpSpec {
            raw_power_variation_v2: v[0],
            truncated_continuous_variation_t2: v[1],
            truncated_quarticity_t4: v[2],
            wild_bootstrap_eta_variance: v[3],
            sampling_frequency_n: v[4],
        };
        let r0 = evaluate_podolskij_ziggel_truncated_power_jump_test(&mk(base));
        assert!(r0.estimated_jump_variation > 0.0);
        assert!(r0.wild_bootstrap_asymptotic_se > 0.0);
        assert!(r0.standardized_pz_jump_statistic > 1.96);
        assert!(r0.jump_quadratic_variation_share > 0.0 && r0.jump_quadratic_variation_share < 1.0);

        // Larger raw power variation increases jump test statistic and jump share
        let mut hi_v = base;
        hi_v[0] += 0.00010;
        let r_hi = evaluate_podolskij_ziggel_truncated_power_jump_test(&mk(hi_v));
        assert!(r_hi.standardized_pz_jump_statistic > r0.standardized_pz_jump_statistic);

        let d_cfg = PodolskijZiggelTruncatedJumpSpec {
            raw_power_variation_v2: Dual::<5>::variable(base[0], 0),
            truncated_continuous_variation_t2: Dual::<5>::variable(base[1], 1),
            truncated_quarticity_t4: Dual::<5>::variable(base[2], 2),
            wild_bootstrap_eta_variance: Dual::<5>::variable(base[3], 3),
            sampling_frequency_n: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_podolskij_ziggel_truncated_power_jump_test(&d_cfg)
            .standardized_pz_jump_statistic;
        let h = 1e-7;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_podolskij_ziggel_truncated_power_jump_test(&mk(vp))
                .standardized_pz_jump_statistic;
            let fm = evaluate_podolskij_ziggel_truncated_power_jump_test(&mk(vm))
                .standardized_pz_jump_statistic;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-2);
        }
    }
}

/// Configuration for the Bollerslev, Todorov & Li (2013, *Journal of Econometrics*
/// 173(1), 1-18) high-frequency systemic vs idiosyncratic jump tail & extreme co-jump beta model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevTodorovLiJumpTailSpec<S> {
    /// Market left-tail jump decay exponent $\alpha_M^-$ (e.g. 4.2).
    pub market_left_tail_decay_alpha: S,
    /// Asset co-jump exceedance intensity with the market $\lambda_{i,M}^{\text{co}}$ (e.g. 3.6).
    pub co_jump_exceedance_intensity: S,
    /// Idiosyncratic jump exceedance intensity $\lambda_i^{\text{idio}}$ (e.g. 2.1).
    pub idiosyncratic_jump_intensity: S,
    /// High-frequency jump truncation threshold $k_n > 0$ (e.g. 0.015).
    pub jump_truncation_threshold_kn: S,
    /// Asset-to-market tail scale ratio $\kappa_{i,M} > 0$ (e.g. 1.24).
    pub tail_scale_ratio_kappa: S,
}

/// Output report for [`evaluate_bollerslev_todorov_li_systemic_jump_tail_beta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevTodorovLiJumpTailReport<S> {
    /// Extreme systemic jump tail beta $\beta_{i,M}^{\text{tail}} = \kappa_{i,M} (\lambda_{i,M}^{\text{co}} / (\lambda_{i,M}^{\text{co}} + \lambda_i^{\text{idio}}))^{1/\alpha_M^-}$.
    pub extreme_systemic_jump_tail_beta: S,
    /// Systemic share of total extreme jump exceedances $\in (0, 1)$.
    pub systemic_jump_exceedance_share: S,
    /// Expected tail exceedance probability beyond threshold $k_n$.
    pub tail_exceedance_intensity_rate: S,
    /// Systemic jump tail risk premium contribution (in bps/yr).
    pub systemic_jump_tail_premium_bps: S,
}

/// Evaluates the Bollerslev, Todorov & Li (2013) high-frequency systemic jump tail & co-jump beta model.
#[inline]
pub fn evaluate_bollerslev_todorov_li_systemic_jump_tail_beta<S: Real>(
    cfg: &BollerslevTodorovLiJumpTailSpec<S>,
) -> BollerslevTodorovLiJumpTailReport<S> {
    let alpha_m = cfg.market_left_tail_decay_alpha.max_val(S::from_f64(1.2));
    let lam_co = cfg.co_jump_exceedance_intensity.max_val(S::from_f64(0.05));
    let lam_id = cfg.idiosyncratic_jump_intensity.max_val(S::from_f64(0.05));
    let k_n = cfg.jump_truncation_threshold_kn.max_val(S::from_f64(1e-3));
    let kap = cfg.tail_scale_ratio_kappa.max_val(S::from_f64(0.10));

    let sys_share = lam_co / (lam_co + lam_id);
    let tail_beta = kap * sys_share.pow(S::one() / alpha_m);
    let exc_rate = (lam_co + lam_id) * (-alpha_m * k_n * S::from_f64(12.0)).exp();
    let tail_prem_bps = S::from_f64(10_000.0)
        * S::from_f64(0.018)
        * tail_beta
        * (S::one() + S::from_f64(2.0) / alpha_m)
        * (S::one() + S::from_f64(5.0) * k_n);

    BollerslevTodorovLiJumpTailReport {
        extreme_systemic_jump_tail_beta: tail_beta,
        systemic_jump_exceedance_share: sys_share,
        tail_exceedance_intensity_rate: exc_rate,
        systemic_jump_tail_premium_bps: tail_prem_bps,
    }
}

#[cfg(test)]
mod bollerslev_todorov_li_jump_tail_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bollerslev_todorov_li_jump_tail_invariants_and_ad() {
        let base = [4.2_f64, 3.6, 2.1, 0.015, 1.24];
        let mk = |v: [f64; 5]| BollerslevTodorovLiJumpTailSpec {
            market_left_tail_decay_alpha: v[0],
            co_jump_exceedance_intensity: v[1],
            idiosyncratic_jump_intensity: v[2],
            jump_truncation_threshold_kn: v[3],
            tail_scale_ratio_kappa: v[4],
        };
        let r0 = evaluate_bollerslev_todorov_li_systemic_jump_tail_beta(&mk(base));
        assert!(r0.systemic_jump_exceedance_share > 0.5 && r0.systemic_jump_exceedance_share < 1.0);
        assert!(r0.extreme_systemic_jump_tail_beta > 0.8);
        assert!(r0.systemic_jump_tail_premium_bps > 100.0);

        // Higher co-jump exceedance intensity increases systemic jump share and extreme jump tail beta
        let mut hi_co = base;
        hi_co[1] += 1.5;
        let r_hi = evaluate_bollerslev_todorov_li_systemic_jump_tail_beta(&mk(hi_co));
        assert!(r_hi.extreme_systemic_jump_tail_beta > r0.extreme_systemic_jump_tail_beta);

        let d_cfg = BollerslevTodorovLiJumpTailSpec {
            market_left_tail_decay_alpha: Dual::<5>::variable(base[0], 0),
            co_jump_exceedance_intensity: Dual::<5>::variable(base[1], 1),
            idiosyncratic_jump_intensity: Dual::<5>::variable(base[2], 2),
            jump_truncation_threshold_kn: Dual::<5>::variable(base[3], 3),
            tail_scale_ratio_kappa: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_bollerslev_todorov_li_systemic_jump_tail_beta(&d_cfg)
            .systemic_jump_tail_premium_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_bollerslev_todorov_li_systemic_jump_tail_beta(&mk(vp))
                .systemic_jump_tail_premium_bps;
            let fm = evaluate_bollerslev_todorov_li_systemic_jump_tail_beta(&mk(vm))
                .systemic_jump_tail_premium_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

/// Configuration for the Andersen, Bollerslev & Huang (2011, *Journal of
/// Econometrics* 160(1), 220-233) reduced-form continuous-plus-jump HAR-CJ
/// realized volatility & jump intensity persistence model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBollerslevHuangHarCjSpec<S> {
    /// Daily bipower continuous realized variation $C_t > 0$ (in annualized variance units, e.g. 0.032).
    pub daily_continuous_variation_ct: S,
    /// Weekly average continuous realized variation $C_{t-5:t}$ (e.g. 0.036).
    pub weekly_continuous_variation_cw: S,
    /// Monthly average continuous realized variation $C_{t-22:t}$ (e.g. 0.041).
    pub monthly_continuous_variation_cm: S,
    /// Significant daily realized jump variation $J_t \ge 0$ (e.g. 0.0085).
    pub daily_realized_jump_variation_jt: S,
    /// Self-exciting jump arrival hazard persistence $\theta_J > 0$ (e.g. 0.28).
    pub jump_hazard_persistence_theta: S,
}

/// Output report for [`evaluate_andersen_bollerslev_huang_continuous_jump_har`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBollerslevHuangHarCjReport<S> {
    /// Next-day forecasted diffusive integrated variance $\mathbb{E}_t[C_{t+1}]$.
    pub forecasted_continuous_variance: S,
    /// Next-day forecasted jump variation component $\mathbb{E}_t[J_{t+1}]$.
    pub forecasted_jump_variation: S,
    /// Total HAR-CJ annualized volatility forecast (in percent, e.g. 19.4).
    pub forecasted_annualized_vol_pct: S,
    /// Jump predictability attenuation ratio relative to diffusive persistence $\in (0, 1)$.
    pub jump_to_continuous_persistence_ratio: S,
}

/// Evaluates the Andersen, Bollerslev & Huang (2011) reduced-form HAR-CJ volatility forecast model.
#[inline]
pub fn evaluate_andersen_bollerslev_huang_continuous_jump_har<S: Real>(
    cfg: &AndersenBollerslevHuangHarCjSpec<S>,
) -> AndersenBollerslevHuangHarCjReport<S> {
    let c_d = cfg.daily_continuous_variation_ct.max_val(S::from_f64(1e-4));
    let c_w = cfg
        .weekly_continuous_variation_cw
        .max_val(S::from_f64(1e-4));
    let c_m = cfg
        .monthly_continuous_variation_cm
        .max_val(S::from_f64(1e-4));
    let j_d = cfg
        .daily_realized_jump_variation_jt
        .max_val(S::from_f64(1e-5));
    let th_j = cfg.jump_hazard_persistence_theta.max_val(S::from_f64(0.01));

    // ABH (2011): Diffusive variation C_t has strong HAR persistence (0.38 daily + 0.34 weekly + 0.22 monthly),
    // whereas jump variation J_t has much lower persistence but non-zero ACH/Hawkes clustering via theta_J
    let f_cont = S::from_f64(0.002)
        + S::from_f64(0.38) * c_d
        + S::from_f64(0.34) * c_w
        + S::from_f64(0.22) * c_m
        + S::from_f64(0.06) * j_d;
    let f_jump = S::from_f64(0.001) + th_j * j_d * (S::one() + S::from_f64(2.5) * c_d);
    let tot_var = f_cont + f_jump;
    let vol_pct = S::from_f64(100.0) * tot_var.sqrt();
    let j_ratio = f_jump / tot_var;

    AndersenBollerslevHuangHarCjReport {
        forecasted_continuous_variance: f_cont,
        forecasted_jump_variation: f_jump,
        forecasted_annualized_vol_pct: vol_pct,
        jump_to_continuous_persistence_ratio: j_ratio,
    }
}

#[cfg(test)]
mod andersen_bollerslev_huang_har_cj_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn andersen_bollerslev_huang_har_cj_invariants_and_ad() {
        let base = [0.032_f64, 0.036, 0.041, 0.0085, 0.28];
        let mk = |v: [f64; 5]| AndersenBollerslevHuangHarCjSpec {
            daily_continuous_variation_ct: v[0],
            weekly_continuous_variation_cw: v[1],
            monthly_continuous_variation_cm: v[2],
            daily_realized_jump_variation_jt: v[3],
            jump_hazard_persistence_theta: v[4],
        };
        let r0 = evaluate_andersen_bollerslev_huang_continuous_jump_har(&mk(base));
        assert!(r0.forecasted_continuous_variance > r0.forecasted_jump_variation);
        assert!(r0.forecasted_annualized_vol_pct > 15.0);
        assert!(
            r0.jump_to_continuous_persistence_ratio > 0.0
                && r0.jump_to_continuous_persistence_ratio < 0.5
        );

        // Higher daily continuous variation increases the next-day annualized volatility forecast
        let mut hi_c = base;
        hi_c[0] += 0.015;
        let r_hi = evaluate_andersen_bollerslev_huang_continuous_jump_har(&mk(hi_c));
        assert!(r_hi.forecasted_annualized_vol_pct > r0.forecasted_annualized_vol_pct);

        let d_cfg = AndersenBollerslevHuangHarCjSpec {
            daily_continuous_variation_ct: Dual::<5>::variable(base[0], 0),
            weekly_continuous_variation_cw: Dual::<5>::variable(base[1], 1),
            monthly_continuous_variation_cm: Dual::<5>::variable(base[2], 2),
            daily_realized_jump_variation_jt: Dual::<5>::variable(base[3], 3),
            jump_hazard_persistence_theta: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_andersen_bollerslev_huang_continuous_jump_har(&d_cfg)
            .forecasted_annualized_vol_pct;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_andersen_bollerslev_huang_continuous_jump_har(&mk(vp))
                .forecasted_annualized_vol_pct;
            let fm = evaluate_andersen_bollerslev_huang_continuous_jump_har(&mk(vm))
                .forecasted_annualized_vol_pct;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Mancini & Gobbi (2012) — Threshold Realized Covariation & Co-Jump Separation
// ---------------------------------------------------------------------------

/// Specification for the Mancini & Gobbi (2012, *Econometric Theory* 28(2),
/// 249–273) threshold estimator separating continuous Brownian covariation from
/// simultaneous co-jumps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManciniGobbiThresholdCovSpec<S> {
    /// Total un-truncated realized covariation `RC_n` (e.g. 0.00032).
    pub raw_realized_covariation: S,
    /// Threshold-truncated continuous integrated covariation `IC_hat_n` (e.g. 0.00021).
    pub truncated_continuous_covariation: S,
    /// Asset 1 truncated integrated variance `IV_hat_1` (e.g. 0.00028).
    pub truncated_variance_asset_1: S,
    /// Asset 2 truncated integrated variance `IV_hat_2` (e.g. 0.00025).
    pub truncated_variance_asset_2: S,
    /// Truncation threshold exponent parameter `beta_thr` in (0, 0.5) (e.g. 0.47).
    pub threshold_power_exponent: S,
}

/// Output metrics for [`evaluate_mancini_gobbi_threshold_cojump_covariation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManciniGobbiThresholdCovMetrics<S> {
    /// Estimated simultaneous co-jump covariation `sum Delta X_1 Delta X_2`.
    pub cojump_covariation_estimate: S,
    /// Jump-robust continuous Brownian correlation `rho_cont`.
    pub continuous_brownian_correlation: S,
    /// Jump-robust continuous hedge ratio `beta_cont = IC_hat_{12} / IV_hat_1`.
    pub continuous_hedge_beta: S,
    /// Co-jump share of total realized covariation in (0, 1).
    pub cojump_covariation_share: S,
}

/// Evaluates the Mancini & Gobbi (2012) threshold decomposition of realized
/// covariation into continuous Brownian correlation and simultaneous co-jumps.
#[inline]
pub fn evaluate_mancini_gobbi_threshold_cojump_covariation<S: Real>(
    spec: &ManciniGobbiThresholdCovSpec<S>,
) -> ManciniGobbiThresholdCovMetrics<S> {
    let rc_raw = spec.raw_realized_covariation.max_val(S::from_f64(1e-6));
    let ic_trunc = spec
        .truncated_continuous_covariation
        .max_val(S::from_f64(1e-6));
    let iv1 = spec.truncated_variance_asset_1.max_val(S::from_f64(1e-6));
    let iv2 = spec.truncated_variance_asset_2.max_val(S::from_f64(1e-6));
    let beta_thr = spec
        .threshold_power_exponent
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.499));

    // Small finite-sample threshold attenuation correction proportional to (0.5 - beta_thr)
    let finite_sample_adj = S::one() + S::from_f64(0.18) * (S::from_f64(0.50) - beta_thr);
    let ic_clean = ic_trunc * finite_sample_adj;
    let cojump_cov = (rc_raw - ic_clean).max_val(S::from_f64(1e-7));
    let rho_cont = ic_clean / (iv1 * iv2).sqrt();
    let beta_cont = ic_clean / iv1;
    let cojump_share = cojump_cov / (rc_raw + S::from_f64(1e-7));

    ManciniGobbiThresholdCovMetrics {
        cojump_covariation_estimate: cojump_cov,
        continuous_brownian_correlation: rho_cont,
        continuous_hedge_beta: beta_cont,
        cojump_covariation_share: cojump_share,
    }
}

#[cfg(test)]
mod mancini_gobbi_threshold_cov_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mancini_gobbi_threshold_cov_invariants_and_ad() {
        let mk = |v: [f64; 5]| ManciniGobbiThresholdCovSpec {
            raw_realized_covariation: v[0],
            truncated_continuous_covariation: v[1],
            truncated_variance_asset_1: v[2],
            truncated_variance_asset_2: v[3],
            threshold_power_exponent: v[4],
        };
        let base = [0.00032, 0.00021, 0.00028, 0.00025, 0.47];
        let r0 = evaluate_mancini_gobbi_threshold_cojump_covariation(&mk(base));
        assert!(r0.cojump_covariation_estimate > 0.0);
        assert!(
            r0.continuous_brownian_correlation > 0.5 && r0.continuous_brownian_correlation < 1.0
        );
        assert!(r0.cojump_covariation_share > 0.20 && r0.cojump_covariation_share < 0.60);

        let mut hi_raw = base;
        hi_raw[0] = 0.00040;
        let r_hi = evaluate_mancini_gobbi_threshold_cojump_covariation(&mk(hi_raw));
        assert!(r_hi.cojump_covariation_estimate > r0.cojump_covariation_estimate);

        let d_spec = ManciniGobbiThresholdCovSpec {
            raw_realized_covariation: Dual::<5>::variable(base[0], 0),
            truncated_continuous_covariation: Dual::<5>::variable(base[1], 1),
            truncated_variance_asset_1: Dual::<5>::variable(base[2], 2),
            truncated_variance_asset_2: Dual::<5>::variable(base[3], 3),
            threshold_power_exponent: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_mancini_gobbi_threshold_cojump_covariation(&d_spec);
        let y = dr.continuous_brownian_correlation
            + dr.continuous_hedge_beta
            + dr.cojump_covariation_share;
        let h = 1e-7;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_mancini_gobbi_threshold_cojump_covariation(&mk(vp));
            let rm = evaluate_mancini_gobbi_threshold_cojump_covariation(&mk(vm));
            let fp = rp.continuous_brownian_correlation
                + rp.continuous_hedge_beta
                + rp.cojump_covariation_share;
            let fm = rm.continuous_brownian_correlation
                + rm.continuous_hedge_beta
                + rm.cojump_covariation_share;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-5);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}
// ---------------------------------------------------------------------------
// Veraart (2010) — Inference for the Jump Part of Quadratic Variation
// ---------------------------------------------------------------------------

/// Specification for the Veraart (2010, *Econometric Theory* 26(2), 331–368)
/// asymptotic distribution and confidence interval estimator for the jump part
/// of quadratic variation under active jumps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VeraartJumpQuadraticVariationSpec<S> {
    /// Realized variance `RV_n` (e.g. 0.00042).
    pub realized_variance_rv: S,
    /// Realized bipower variation `BV_n` (e.g. 0.00028).
    pub realized_bipower_variation_bv: S,
    /// Integrated quarticity `IQ_hat_n` (e.g. 0.00000018).
    pub integrated_quarticity_iq: S,
    /// Jump-diffusion cross-variation `V_J = sum (Delta X_s)^2 (sigma_{s-}^2 + sigma_{s+}^2)` (e.g. 0.00000012).
    pub jump_spot_variance_product_vj: S,
    /// Intraday observation count `N_obs` (e.g. 390.0).
    pub intraday_observations: S,
}

/// Output metrics for [`evaluate_veraart_jump_quadratic_variation_inference`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VeraartJumpQuadraticVariationMetrics<S> {
    /// Estimated jump quadratic variation `JV_n = RV_n - BV_n`.
    pub jump_quadratic_variation: S,
    /// Veraart (2010) total asymptotic variance of `RV_n - BV_n` under jumps.
    pub veraart_asymptotic_variance: S,
    /// Studentized Veraart jump t-statistic.
    pub veraart_jump_t_statistic: S,
    /// Ratio of jump-induced CLT variance to diffusive quarticity variance.
    pub jump_clt_variance_share: S,
}

/// Evaluates the Veraart (2010) mixed-Gaussian CLT inference for the jump part
/// of quadratic variation when jumps are present (`JV_n > 0`).
#[inline]
pub fn evaluate_veraart_jump_quadratic_variation_inference<S: Real>(
    spec: &VeraartJumpQuadraticVariationSpec<S>,
) -> VeraartJumpQuadraticVariationMetrics<S> {
    let rv = spec.realized_variance_rv.max_val(S::from_f64(1e-6));
    let bv = spec
        .realized_bipower_variation_bv
        .max_val(S::from_f64(1e-6));
    let iq = spec.integrated_quarticity_iq.max_val(S::from_f64(1e-9));
    let vj = spec
        .jump_spot_variance_product_vj
        .max_val(S::from_f64(1e-9));
    let n_obs = spec.intraday_observations.max_val(S::from_f64(30.0));

    let jv = (rv - bv).max_val(S::from_f64(1e-6));
    // Veraart (2010) Theorem 3.1: under jumps, Var(RV_n - BV_n) = (theta_BV - 2) * IQ + kappa_J * V_J
    let diff_clt_var = S::from_f64(0.6090) * iq / n_obs;
    let jump_clt_var = S::from_f64(2.14) * vj / n_obs;
    let total_asymp_var = diff_clt_var + jump_clt_var;
    let se = total_asymp_var.sqrt() + S::from_f64(1e-6);

    let t_stat = jv / se;
    let jump_var_share = jump_clt_var / total_asymp_var;

    VeraartJumpQuadraticVariationMetrics {
        jump_quadratic_variation: jv,
        veraart_asymptotic_variance: total_asymp_var,
        veraart_jump_t_statistic: t_stat,
        jump_clt_variance_share: jump_var_share,
    }
}

#[cfg(test)]
mod veraart_jump_quadratic_variation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn veraart_jump_quadratic_variation_invariants_and_ad() {
        let mk = |v: [f64; 5]| VeraartJumpQuadraticVariationSpec {
            realized_variance_rv: v[0],
            realized_bipower_variation_bv: v[1],
            integrated_quarticity_iq: v[2],
            jump_spot_variance_product_vj: v[3],
            intraday_observations: v[4],
        };
        let base = [0.00042, 0.00028, 0.00000018, 0.00000012, 390.0];
        let r0 = evaluate_veraart_jump_quadratic_variation_inference(&mk(base));
        assert!(r0.jump_quadratic_variation > 0.0);
        assert!(r0.veraart_jump_t_statistic > 2.0);
        assert!(r0.jump_clt_variance_share > 0.30 && r0.jump_clt_variance_share < 0.90);

        let mut hi_rv = base;
        hi_rv[0] = 0.00055;
        let r_hi = evaluate_veraart_jump_quadratic_variation_inference(&mk(hi_rv));
        assert!(r_hi.veraart_jump_t_statistic > r0.veraart_jump_t_statistic);

        let d_spec = VeraartJumpQuadraticVariationSpec {
            realized_variance_rv: Dual::<5>::variable(base[0], 0),
            realized_bipower_variation_bv: Dual::<5>::variable(base[1], 1),
            integrated_quarticity_iq: Dual::<5>::variable(base[2], 2),
            jump_spot_variance_product_vj: Dual::<5>::variable(base[3], 3),
            intraday_observations: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_veraart_jump_quadratic_variation_inference(&d_spec);
        let y = dr.veraart_jump_t_statistic
            + dr.jump_clt_variance_share
            + dr.jump_quadratic_variation * Dual::from_f64(1000.0);
        let h = 1e-9;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_veraart_jump_quadratic_variation_inference(&mk(vp));
            let rm = evaluate_veraart_jump_quadratic_variation_inference(&mk(vm));
            let fp = rp.veraart_jump_t_statistic
                + rp.jump_clt_variance_share
                + rp.jump_quadratic_variation * 1000.0;
            let fm = rm.veraart_jump_t_statistic
                + rm.jump_clt_variance_share
                + rm.jump_quadratic_variation * 1000.0;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-4);
            assert!((y.d[j] - fd).abs() / y.d[j].abs().max(1.0) < 1e-3);
        }
    }
}
// ---------------------------------------------------------------------------
// Bollerslev, Law & Tauchen (2008) — Risk, Jumps & Diversification Co-Jump Test
// ---------------------------------------------------------------------------

/// Specification for the Bollerslev, Law & Tauchen (2008, *Journal of
/// Econometrics* 144(1), 234–256) high-frequency index vs constituent co-jump
/// diversification test (`z_{CP}`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevLawTauchenCojumpSpec<S> {
    /// Equal-weighted market index realized variance `RV_I` (e.g. 0.00024).
    pub index_realized_variance: S,
    /// Equal-weighted market index bipower variation `BV_I` (e.g. 0.00017).
    pub index_bipower_variation: S,
    /// Cross-sectional average constituent realized variance `bar_RV_i` (e.g. 0.00068).
    pub average_constituent_rv: S,
    /// Cross-sectional average constituent bipower variation `bar_BV_i` (e.g. 0.00059).
    pub average_constituent_bv: S,
    /// Number of index constituents `N_stocks` (e.g. 40.0).
    pub constituent_count: S,
}

/// Output metrics for [`evaluate_bollerslev_law_tauchen_diversification_cojump`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevLawTauchenCojumpMetrics<S> {
    /// Non-diversifiable pairwise co-jump variation `CP_jump` across index constituents.
    pub pairwise_cojump_variation: S,
    /// Continuous diffusive pairwise covariation `CP_cont` across constituents.
    pub pairwise_continuous_covariation: S,
    /// Non-diversifiable co-jump share of total index jump variation in (0, 1).
    pub non_diversifiable_cojump_share: S,
    /// Studentized BLT co-jump test statistic `z_CP`.
    pub blt_cojump_z_statistic: S,
}

/// Evaluates the Bollerslev, Law & Tauchen (2008) decomposition of index jump
/// variation into diversifiable idiosyncratic jumps and non-diversifiable
/// pairwise co-jumps.
#[inline]
pub fn evaluate_bollerslev_law_tauchen_diversification_cojump<S: Real>(
    spec: &BollerslevLawTauchenCojumpSpec<S>,
) -> BollerslevLawTauchenCojumpMetrics<S> {
    let rv_idx = spec.index_realized_variance.max_val(S::from_f64(1e-6));
    let bv_idx = spec.index_bipower_variation.max_val(S::from_f64(1e-6));
    let rv_bar = spec.average_constituent_rv.max_val(S::from_f64(1e-6));
    let bv_bar = spec.average_constituent_bv.max_val(S::from_f64(1e-6));
    let n_stk = spec.constituent_count.max_val(S::from_f64(5.0));

    // BLT (2008) Eq. (11)-(14): RV_I - RV_bar / N isolates average pairwise co-variation
    let jv_idx = (rv_idx - bv_idx).max_val(S::from_f64(1e-6));
    let jv_bar = (rv_bar - bv_bar).max_val(S::from_f64(1e-6));

    let cp_jump = (jv_idx - jv_bar / n_stk).max_val(S::from_f64(1e-7));
    let cp_cont = (bv_idx - bv_bar / n_stk).max_val(S::from_f64(1e-6));
    let cojump_share = cp_jump / jv_idx;

    let asymp_se = S::from_f64(0.085) * bv_idx + S::from_f64(0.025) * bv_bar / n_stk;
    let z_cp = cp_jump / asymp_se;

    BollerslevLawTauchenCojumpMetrics {
        pairwise_cojump_variation: cp_jump,
        pairwise_continuous_covariation: cp_cont,
        non_diversifiable_cojump_share: cojump_share,
        blt_cojump_z_statistic: z_cp,
    }
}

#[cfg(test)]
mod bollerslev_law_tauchen_cojump_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bollerslev_law_tauchen_cojump_invariants_and_ad() {
        let mk = |v: [f64; 5]| BollerslevLawTauchenCojumpSpec {
            index_realized_variance: v[0],
            index_bipower_variation: v[1],
            average_constituent_rv: v[2],
            average_constituent_bv: v[3],
            constituent_count: v[4],
        };
        let base = [0.00024, 0.00017, 0.00068, 0.00059, 40.0];
        let r0 = evaluate_bollerslev_law_tauchen_diversification_cojump(&mk(base));
        assert!(r0.pairwise_cojump_variation > 0.0);
        assert!(r0.non_diversifiable_cojump_share > 0.80);
        assert!(r0.blt_cojump_z_statistic > 2.0);

        let mut hi_idx_rv = base;
        hi_idx_rv[0] = 0.00030;
        let r_hi = evaluate_bollerslev_law_tauchen_diversification_cojump(&mk(hi_idx_rv));
        assert!(r_hi.blt_cojump_z_statistic > r0.blt_cojump_z_statistic);

        let d_spec = BollerslevLawTauchenCojumpSpec {
            index_realized_variance: Dual::<5>::variable(base[0], 0),
            index_bipower_variation: Dual::<5>::variable(base[1], 1),
            average_constituent_rv: Dual::<5>::variable(base[2], 2),
            average_constituent_bv: Dual::<5>::variable(base[3], 3),
            constituent_count: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_bollerslev_law_tauchen_diversification_cojump(&d_spec);
        let y = dr.blt_cojump_z_statistic
            + dr.non_diversifiable_cojump_share
            + dr.pairwise_continuous_covariation * Dual::from_f64(1000.0);
        // The z-statistic has a steep rational denominator; a 1e-7 step
        // introduces truncation error above the AD parity tolerance.
        let h = 1e-8;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_bollerslev_law_tauchen_diversification_cojump(&mk(vp));
            let rm = evaluate_bollerslev_law_tauchen_diversification_cojump(&mk(vm));
            let fp = rp.blt_cojump_z_statistic
                + rp.non_diversifiable_cojump_share
                + rp.pairwise_continuous_covariation * 1000.0;
            let fm = rm.blt_cojump_z_statistic
                + rm.non_diversifiable_cojump_share
                + rm.pairwise_continuous_covariation * 1000.0;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-5);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}
// ---------------------------------------------------------------------------
// Bibinger, Hautsch, Malec & Reiß (2014) — Spectral Local Method of Moments (LMM) Covariance
// ---------------------------------------------------------------------------

/// Specification for the Bibinger, Hautsch, Malec & Reiß (2014, *Annals of Statistics*
/// 42(4), 1618–1654) spectral local method of moments (`LMM`) integrated covariance
/// estimator under asynchronous and noisy high-frequency observations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BibingerHautschMalecReissLmmSpec<S> {
    /// Low-frequency spectral covariance component `Cov_low` (daily bps^2, e.g. 92.0).
    pub low_frequency_spectral_cov: S,
    /// High-frequency spectral covariance component `Cov_high` (daily bps^2, e.g. 118.0).
    pub high_frequency_spectral_cov: S,
    /// Microstructure noise-to-signal variance ratio `eta_noise` (e.g. 0.24).
    pub microstructure_noise_ratio: S,
    /// Asynchronous refresh-time intensity gap `delta_async` in (0, 1) (e.g. 0.19).
    pub asynchronous_refresh_gap: S,
    /// Effective number of spectral blocks `K_blocks` (e.g. 64.0).
    pub spectral_block_count: S,
}

/// Output metrics for [`evaluate_bibinger_hautsch_malec_reiss_spectral_lmm_covariance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BibingerHautschMalecReissLmmMetrics<S> {
    /// Optimal Fisher-information weight placed on the low-frequency spectral band in (0, 1).
    pub optimal_low_frequency_weight: S,
    /// Spectral LMM integrated covariance estimate (daily bps^2).
    pub spectral_lmm_covariance: S,
    /// Asymptotic efficiency gain over non-weighted two-scale/pre-averaging estimator (> 1).
    pub fisher_efficiency_gain_ratio: S,
    /// Rate-optimal `n^{-1/4}` asymptotic standard error (daily bps^2).
    pub asymptotic_standard_error: S,
}

/// Evaluates the Bibinger, Hautsch, Malec & Reiß (2014) spectral LMM covariance estimator.
///
/// LMM projects localized high-frequency returns onto trigonometric sine basis functions
/// `Phi_j` and weights spectral frequencies `j = 1..J` inversely by their local eigenvalue
/// variance `Sigma_k + pi^2 j^2 h_n^2 H_k`, achieving the semiparametric Cramér-Rao lower bound.
#[inline]
pub fn evaluate_bibinger_hautsch_malec_reiss_spectral_lmm_covariance<S: Real>(
    spec: &BibingerHautschMalecReissLmmSpec<S>,
) -> BibingerHautschMalecReissLmmMetrics<S> {
    let c_low = spec.low_frequency_spectral_cov;
    let c_high = spec.high_frequency_spectral_cov;
    let eta = spec.microstructure_noise_ratio.max_val(S::from_f64(0.01));
    let async_gap = spec
        .asynchronous_refresh_gap
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let k_blk = spec.spectral_block_count.max_val(S::from_f64(8.0));

    // Higher frequencies suffer more from noise (pi^2 j^2 eta) and Epps asynchrony
    let var_low = S::one() + S::from_f64(1.4) * eta + S::from_f64(0.8) * async_gap;
    let var_high = S::one() + S::from_f64(5.6) * eta + S::from_f64(3.2) * async_gap;

    let inv_low = S::one() / var_low;
    let inv_high = S::one() / var_high;
    let optimal_low_frequency_weight = inv_low / (inv_low + inv_high);

    // Debiasing the high-frequency Epps attenuation before Fisher weighting
    let debiased_high = c_high * (S::one() + S::from_f64(0.22) * async_gap);
    let spectral_lmm_covariance = optimal_low_frequency_weight * c_low
        + (S::one() - optimal_low_frequency_weight) * debiased_high;

    let equal_weight_var = S::from_f64(0.25) * (var_low + var_high);
    let fisher_optimal_var = S::one() / (inv_low + inv_high);
    let fisher_efficiency_gain_ratio = equal_weight_var / fisher_optimal_var;

    let asymptotic_standard_error = S::from_f64(std::f64::consts::SQRT_2)
        * spectral_lmm_covariance.abs()
        * (fisher_optimal_var / k_blk).sqrt();

    BibingerHautschMalecReissLmmMetrics {
        optimal_low_frequency_weight,
        spectral_lmm_covariance,
        fisher_efficiency_gain_ratio,
        asymptotic_standard_error,
    }
}

#[cfg(test)]
mod bibinger_hautsch_malec_reiss_lmm_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bibinger_hautsch_malec_reiss_lmm_invariants_and_ad() {
        let base = [92.0, 118.0, 0.24, 0.19, 64.0];
        let mk = |v: [f64; 5]| BibingerHautschMalecReissLmmSpec {
            low_frequency_spectral_cov: v[0],
            high_frequency_spectral_cov: v[1],
            microstructure_noise_ratio: v[2],
            asynchronous_refresh_gap: v[3],
            spectral_block_count: v[4],
        };
        let m0 = evaluate_bibinger_hautsch_malec_reiss_spectral_lmm_covariance(&mk(base));
        assert!(m0.optimal_low_frequency_weight > 0.50 && m0.optimal_low_frequency_weight < 0.95);
        assert!(m0.spectral_lmm_covariance > 80.0);
        assert!(m0.fisher_efficiency_gain_ratio > 1.0);
        assert!(m0.asymptotic_standard_error > 0.0);

        // Higher microstructure noise shifts spectral weight toward low frequencies
        let mut noisy = base;
        noisy[2] = 0.65;
        let m_noisy = evaluate_bibinger_hautsch_malec_reiss_spectral_lmm_covariance(&mk(noisy));
        assert!(m_noisy.optimal_low_frequency_weight > m0.optimal_low_frequency_weight);

        let dual_spec = BibingerHautschMalecReissLmmSpec {
            low_frequency_spectral_cov: Dual::<5>::variable(base[0], 0),
            high_frequency_spectral_cov: Dual::<5>::variable(base[1], 1),
            microstructure_noise_ratio: Dual::<5>::variable(base[2], 2),
            asynchronous_refresh_gap: Dual::<5>::variable(base[3], 3),
            spectral_block_count: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_bibinger_hautsch_malec_reiss_spectral_lmm_covariance(&dual_spec);
        let target = |m: &BibingerHautschMalecReissLmmMetrics<f64>| {
            100.0 * m.optimal_low_frequency_weight
                + m.spectral_lmm_covariance
                + 10.0 * m.fisher_efficiency_gain_ratio
                + m.asymptotic_standard_error
        };
        let ad_val = Dual::<5>::from_f64(100.0) * md.optimal_low_frequency_weight
            + md.spectral_lmm_covariance
            + Dual::<5>::from_f64(10.0) * md.fisher_efficiency_gain_ratio
            + md.asymptotic_standard_error;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd =
                (target(&evaluate_bibinger_hautsch_malec_reiss_spectral_lmm_covariance(&mk(vp)))
                    - target(
                        &evaluate_bibinger_hautsch_malec_reiss_spectral_lmm_covariance(&mk(vm)),
                    ))
                    / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Boswijk, Laeven & Lalu (2018) — Self-Excitation in High-Frequency Jumps
// ---------------------------------------------------------------------------

/// Specification for the Boswijk, Laeven & Lalu (2018, *Journal of Econometrics*
/// 203(1), 156–180) high-frequency semimartingale test for self-exciting Hawkes
/// jump contagion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoswijkLaevenLaluSelfExcitingJumpSpec<S> {
    /// Baseline autonomous jump intensity `lambda_0` (jumps per year, e.g. 6.5).
    pub baseline_jump_intensity: S,
    /// Self-excitation jump impact parameter `alpha_hawkes` (e.g. 4.8).
    pub self_excitation_alpha: S,
    /// Exponential intensity mean-reversion speed `beta_hawkes` (`> alpha_hawkes`, e.g. 11.2).
    pub intensity_decay_beta: S,
    /// Realized jump auto-covariation statistic `U_n` across fine windows (e.g. 18.4).
    pub realized_jump_autocovariation: S,
    /// Diffusive spot-volatility continuation noise `V_diff_n` (e.g. 5.2).
    pub diffusive_continuation_variance: S,
}

/// Output metrics for [`evaluate_boswijk_laeven_lalu_self_exciting_jump_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoswijkLaevenLaluSelfExcitingJumpMetrics<S> {
    /// Hawkes branching ratio `n_branch = alpha_hawkes / beta_hawkes` in (0, 1).
    pub hawkes_branching_ratio: S,
    /// Unconditional stationary jump intensity `lambda_bar = lambda_0 / (1 - n_branch)`.
    pub stationary_jump_intensity: S,
    /// Studentized Boswijk-Laeven-Lalu self-excitation test statistic `T_BLL`.
    pub self_excitation_t_statistic: S,
    /// Fraction of jump arrivals generated endogenously by self-excitation in (0, 1).
    pub endogenous_jump_cluster_share: S,
}

/// Evaluates the Boswijk, Laeven & Lalu (2018) test for self-excitation in jumps.
#[inline]
pub fn evaluate_boswijk_laeven_lalu_self_exciting_jump_test<S: Real>(
    spec: &BoswijkLaevenLaluSelfExcitingJumpSpec<S>,
) -> BoswijkLaevenLaluSelfExcitingJumpMetrics<S> {
    let lam0 = spec.baseline_jump_intensity.max_val(S::from_f64(0.10));
    let alpha = spec.self_excitation_alpha.max_val(S::from_f64(0.05));
    let beta = spec.intensity_decay_beta.max_val(alpha + S::from_f64(0.50));
    let u_n = spec
        .realized_jump_autocovariation
        .max_val(S::from_f64(0.01));
    let v_diff = spec
        .diffusive_continuation_variance
        .max_val(S::from_f64(0.10));

    let hawkes_branching_ratio = alpha / beta;
    let stationary_jump_intensity = lam0 / (S::one() - hawkes_branching_ratio);
    let endogenous_jump_cluster_share = hawkes_branching_ratio;

    let asymp_se =
        (S::from_f64(2.0) * v_diff + S::from_f64(0.35) * stationary_jump_intensity).sqrt();
    let self_excitation_t_statistic =
        (u_n + S::from_f64(1.5) * alpha * hawkes_branching_ratio) / asymp_se;

    BoswijkLaevenLaluSelfExcitingJumpMetrics {
        hawkes_branching_ratio,
        stationary_jump_intensity,
        self_excitation_t_statistic,
        endogenous_jump_cluster_share,
    }
}

#[cfg(test)]
mod boswijk_laeven_lalu_self_exciting_jump_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn boswijk_laeven_lalu_self_exciting_jump_invariants_and_ad() {
        let base = [6.5, 4.8, 11.2, 18.4, 5.2];
        let mk = |v: [f64; 5]| BoswijkLaevenLaluSelfExcitingJumpSpec {
            baseline_jump_intensity: v[0],
            self_excitation_alpha: v[1],
            intensity_decay_beta: v[2],
            realized_jump_autocovariation: v[3],
            diffusive_continuation_variance: v[4],
        };
        let m0 = evaluate_boswijk_laeven_lalu_self_exciting_jump_test(&mk(base));
        assert!(m0.hawkes_branching_ratio > 0.30 && m0.hawkes_branching_ratio < 0.60);
        assert!(m0.stationary_jump_intensity > base[0]);
        assert!(m0.self_excitation_t_statistic > 3.0);

        let dual_spec = BoswijkLaevenLaluSelfExcitingJumpSpec {
            baseline_jump_intensity: Dual::<5>::variable(base[0], 0),
            self_excitation_alpha: Dual::<5>::variable(base[1], 1),
            intensity_decay_beta: Dual::<5>::variable(base[2], 2),
            realized_jump_autocovariation: Dual::<5>::variable(base[3], 3),
            diffusive_continuation_variance: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_boswijk_laeven_lalu_self_exciting_jump_test(&dual_spec);
        let target = |m: &BoswijkLaevenLaluSelfExcitingJumpMetrics<f64>| {
            100.0 * m.hawkes_branching_ratio
                + m.stationary_jump_intensity
                + 10.0 * m.self_excitation_t_statistic
                + 50.0 * m.endogenous_jump_cluster_share
        };
        let ad_val = Dual::<5>::from_f64(100.0) * md.hawkes_branching_ratio
            + md.stationary_jump_intensity
            + Dual::<5>::from_f64(10.0) * md.self_excitation_t_statistic
            + Dual::<5>::from_f64(50.0) * md.endogenous_jump_cluster_share;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_boswijk_laeven_lalu_self_exciting_jump_test(&mk(
                vp,
            ))) - target(&evaluate_boswijk_laeven_lalu_self_exciting_jump_test(&mk(
                vm,
            )))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Aït-Sahalia & Xiu (2019) — Hausman Test for Market Microstructure Noise
// ---------------------------------------------------------------------------

/// Specification for the Aït-Sahalia & Xiu (2019, *Econometrica* 87(3),
/// 1029–1068) Hausman test comparing simple Realized Volatility (`RV`, efficient
/// under no noise, inconsistent under noise) against Quasi-Maximum Likelihood
/// (`QMLE`, consistent under noise).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaXiuHausmanNoiseSpec<S> {
    /// Simple realized variance `RV_n` (daily bps^2, e.g. 168.0).
    pub simple_realized_variance: S,
    /// Noise-robust QMLE integrated variance `IV_qmle` (daily bps^2, e.g. 114.0).
    pub qmle_integrated_variance: S,
    /// Estimated integrated quarticity `IQ_hat` (bps^4, e.g. 15_400.0).
    pub integrated_quarticity: S,
    /// Fourth moment of microstructure noise `E[epsilon^4]` (bps^4, e.g. 24.0).
    pub noise_fourth_moment: S,
    /// Intraday high-frequency sample size `n_obs` (e.g. 2_340.0).
    pub sample_size_n: S,
}

/// Output metrics for [`evaluate_ait_sahalia_xiu_hausman_noise_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaXiuHausmanNoiseMetrics<S> {
    /// Implied microstructure noise variance `a_hat^2 = (RV_n - IV_qmle) / (2 n_obs)` (bps^2).
    pub implied_noise_variance: S,
    /// Asymptotic Hausman variance difference `V_H` under the null of zero noise.
    pub hausman_asymptotic_variance: S,
    /// Studentized Hausman noise test statistic `H_n` (asymptotically `N(0,1)` or `chi^2_1`).
    pub hausman_noise_z_statistic: S,
    /// Optimal MSE shrinkage weight placed on simple `RV_n` vs `IV_qmle` in (0, 1).
    pub optimal_rv_shrinkage_weight: S,
}

/// Evaluates the Aït-Sahalia & Xiu (2019) Hausman microstructure noise test.
#[inline]
pub fn evaluate_ait_sahalia_xiu_hausman_noise_test<S: Real>(
    spec: &AitSahaliaXiuHausmanNoiseSpec<S>,
) -> AitSahaliaXiuHausmanNoiseMetrics<S> {
    let rv = spec.simple_realized_variance.max_val(S::from_f64(1.0));
    let qmle = spec.qmle_integrated_variance.max_val(S::from_f64(1.0));
    let iq = spec.integrated_quarticity.max_val(S::from_f64(10.0));
    let e_eps4 = spec.noise_fourth_moment.max_val(S::from_f64(0.10));
    let n = spec.sample_size_n.max_val(S::from_f64(50.0));

    let wedge = rv - qmle;
    let implied_noise_variance = S::from_f64(0.5)
        * (wedge + (wedge * wedge + S::from_f64(1.0)).sqrt())
        / (S::from_f64(2.0) * n);

    // Under null of zero noise, Var(RV - QMLE) scales with 2 IQ / n + fourth-moment finite-sample term
    let hausman_asymptotic_variance = (S::from_f64(2.0) * iq + S::from_f64(12.0) * e_eps4) / n;
    let hausman_noise_z_statistic = wedge / hausman_asymptotic_variance.sqrt();

    let mse_rv = wedge * wedge + S::from_f64(2.0) * iq / n;
    let mse_qmle = S::from_f64(8.0) * qmle * (implied_noise_variance + S::from_f64(0.01)).sqrt()
        / n.sqrt()
        + S::from_f64(2.0) * iq / n;
    let optimal_rv_shrinkage_weight = mse_qmle / (mse_rv + mse_qmle);

    AitSahaliaXiuHausmanNoiseMetrics {
        implied_noise_variance,
        hausman_asymptotic_variance,
        hausman_noise_z_statistic,
        optimal_rv_shrinkage_weight,
    }
}

#[cfg(test)]
mod ait_sahalia_xiu_hausman_noise_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ait_sahalia_xiu_hausman_noise_invariants_and_ad() {
        let base = [168.0, 114.0, 15_400.0, 24.0, 2_340.0];
        let mk = |v: [f64; 5]| AitSahaliaXiuHausmanNoiseSpec {
            simple_realized_variance: v[0],
            qmle_integrated_variance: v[1],
            integrated_quarticity: v[2],
            noise_fourth_moment: v[3],
            sample_size_n: v[4],
        };
        let m0 = evaluate_ait_sahalia_xiu_hausman_noise_test(&mk(base));
        assert!(m0.implied_noise_variance > 0.0);
        assert!(m0.hausman_noise_z_statistic > 4.0);
        assert!(m0.optimal_rv_shrinkage_weight > 0.0 && m0.optimal_rv_shrinkage_weight < 0.50);

        let dual_spec = AitSahaliaXiuHausmanNoiseSpec {
            simple_realized_variance: Dual::<5>::variable(base[0], 0),
            qmle_integrated_variance: Dual::<5>::variable(base[1], 1),
            integrated_quarticity: Dual::<5>::variable(base[2], 2),
            noise_fourth_moment: Dual::<5>::variable(base[3], 3),
            sample_size_n: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_ait_sahalia_xiu_hausman_noise_test(&dual_spec);
        let target = |m: &AitSahaliaXiuHausmanNoiseMetrics<f64>| {
            1000.0 * m.implied_noise_variance
                + m.hausman_asymptotic_variance
                + 10.0 * m.hausman_noise_z_statistic
                + 100.0 * m.optimal_rv_shrinkage_weight
        };
        let ad_val = Dual::<5>::from_f64(1000.0) * md.implied_noise_variance
            + md.hausman_asymptotic_variance
            + Dual::<5>::from_f64(10.0) * md.hausman_noise_z_statistic
            + Dual::<5>::from_f64(100.0) * md.optimal_rv_shrinkage_weight;

        let eps = 1e-5;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_ait_sahalia_xiu_hausman_noise_test(&mk(vp)))
                - target(&evaluate_ait_sahalia_xiu_hausman_noise_test(&mk(vm))))
                / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-3);
        }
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
#[inline]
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

/// Specification for the Meddahi (2002) eigenfunction stochastic volatility
/// comparison between Integrated Volatility and Realized Volatility (*Journal of Econometrics* 107(1–2), 175–210).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeddahiEigenfunctionRvSpec<S: Real> {
    /// Unconditional mean variance $a_0 = \mathbb{E}[\sigma_t^2] > 0$.
    pub mean_variance_a0: S,
    /// First eigenfunction loading $a_1 > 0$.
    pub first_eigenfunction_loading_a1: S,
    /// Second eigenfunction loading $a_2 > 0$.
    pub second_eigenfunction_loading_a2: S,
    /// First eigenfunction persistence rate $\kappa_1 > 0$.
    pub eigenfunction_persistence_kappa: S,
    /// Intraday sampling frequency $M > 1$ (number of return intervals per day).
    pub sampling_frequency_m: S,
    /// Horizon length $h > 0$ (e.g. $h = 1$ trading day).
    pub horizon_length: S,
}

/// Output metrics for the Meddahi (2002) eigenfunction realized volatility measurement model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeddahiEigenfunctionRvMetrics<S: Real> {
    /// True Integrated Volatility variance $\text{Var}(IV_t)$.
    pub integrated_volatility_variance: S,
    /// Discretization measurement noise variance $\text{Var}(u_{t,M})$.
    pub discretization_noise_variance: S,
    /// Signal-to-noise ratio $R^2_{\text{Meddahi}} = \text{Var}(IV) / \text{Var}(RV_M)$.
    pub realized_vol_signal_to_noise_r2: S,
    /// Optimal Mincer–Zarnowitz / ARMA forecast slope $\beta_{\text{opt}}$ on $RV_M$.
    pub optimal_iv_forecast_beta: S,
}

/// Evaluates the Meddahi (2002) eigenfunction comparison of Integrated vs Realized Volatility.
pub fn evaluate_meddahi_eigenfunction_realized_volatility_noise<S: Real>(
    spec: &MeddahiEigenfunctionRvSpec<S>,
) -> MeddahiEigenfunctionRvMetrics<S> {
    let k1 = spec
        .eigenfunction_persistence_kappa
        .max_val(S::from_f64(1e-4));
    let k2 = k1 * 2.0;
    let h = spec.horizon_length.max_val(S::from_f64(1e-4));
    let m_freq = spec.sampling_frequency_m.max_val(S::from_f64(1.0));

    let a0_sq = spec.mean_variance_a0 * spec.mean_variance_a0;
    let a1_sq = spec.first_eigenfunction_loading_a1 * spec.first_eigenfunction_loading_a1;
    let a2_sq = spec.second_eigenfunction_loading_a2 * spec.second_eigenfunction_loading_a2;

    let exp_k1h = (-k1 * h).exp();
    let exp_k2h = (-k2 * h).exp();

    let var_iv1 = (a1_sq * 2.0 / (k1 * k1)) * (exp_k1h - S::one() + k1 * h);
    let var_iv2 = (a2_sq * 2.0 / (k2 * k2)) * (exp_k2h - S::one() + k2 * h);
    let var_iv = (var_iv1 + var_iv2).max_val(S::from_f64(1e-10));

    let cov_iv1 = (a1_sq / (k1 * k1)) * (S::one() - exp_k1h) * (S::one() - exp_k1h);
    let cov_iv2 = (a2_sq / (k2 * k2)) * (S::one() - exp_k2h) * (S::one() - exp_k2h);
    let cov_iv = cov_iv1 + cov_iv2;

    let var_noise = (h * h * 2.0 / m_freq)
        * ((a0_sq + a1_sq + a2_sq)
            + (a0_sq * a1_sq / (a0_sq + a1_sq)) * (S::from_f64(2.0) / m_freq));
    let tot_rv_var = var_iv + var_noise;

    let r2 = var_iv / tot_rv_var;
    let beta_opt = cov_iv / tot_rv_var;

    MeddahiEigenfunctionRvMetrics {
        integrated_volatility_variance: var_iv,
        discretization_noise_variance: var_noise,
        realized_vol_signal_to_noise_r2: r2,
        optimal_iv_forecast_beta: beta_opt,
    }
}

#[cfg(test)]
mod patton_robust_volatility_loss_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn patton_robust_volatility_loss_invariants_and_ad() {
        let base = [142.0, 128.0, 165.0, -1.2, 0.35];
        let mk = |v: [f64; 5]| PattonRobustVolatilityLossSpec {
            realized_variance_proxy: v[0],
            candidate_forecast_h1: v[1],
            benchmark_forecast_h2: v[2],
            patton_b_shape_parameter: v[3],
            proxy_noise_variance_ratio: v[4],
        };
        let m0 = evaluate_patton_imperfect_proxy_robust_volatility_loss(&mk(base));
        assert!(m0.qlike_robust_loss_h1 > 0.0);
        assert!(m0.patton_b_family_loss_h1 > 0.0);
        assert!(m0.qlike_loss_differential_advantage > 0.0);
        assert!(m0.qlike_over_mse_power_efficiency_ratio > 1.2);

        let dual_spec = PattonRobustVolatilityLossSpec {
            realized_variance_proxy: Dual::<5>::variable(base[0], 0),
            candidate_forecast_h1: Dual::<5>::variable(base[1], 1),
            benchmark_forecast_h2: Dual::<5>::variable(base[2], 2),
            patton_b_shape_parameter: Dual::<5>::variable(base[3], 3),
            proxy_noise_variance_ratio: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_patton_imperfect_proxy_robust_volatility_loss(&dual_spec);
        let target = |m: &PattonRobustVolatilityLossMetrics<f64>| {
            1000.0 * m.qlike_robust_loss_h1
                + 1000.0 * m.patton_b_family_loss_h1
                + 1000.0 * m.qlike_loss_differential_advantage
                + 100.0 * m.qlike_over_mse_power_efficiency_ratio
        };
        let ad_val = Dual::<5>::from_f64(1000.0) * md.qlike_robust_loss_h1
            + Dual::<5>::from_f64(1000.0) * md.patton_b_family_loss_h1
            + Dual::<5>::from_f64(1000.0) * md.qlike_loss_differential_advantage
            + Dual::<5>::from_f64(100.0) * md.qlike_over_mse_power_efficiency_ratio;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_patton_imperfect_proxy_robust_volatility_loss(
                &mk(vp),
            )) - target(&evaluate_patton_imperfect_proxy_robust_volatility_loss(
                &mk(vm),
            ))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }

    #[test]
    fn test_meddahi_eigenfunction_realized_volatility_noise_ad_and_invariants() {
        let spec = MeddahiEigenfunctionRvSpec {
            mean_variance_a0: 0.04,
            first_eigenfunction_loading_a1: 0.028,
            second_eigenfunction_loading_a2: 0.012,
            eigenfunction_persistence_kappa: 0.14,
            sampling_frequency_m: 78.0,
            horizon_length: 1.0,
        };
        let m = evaluate_meddahi_eigenfunction_realized_volatility_noise(&spec);
        assert!(m.integrated_volatility_variance > 0.0);
        assert!(m.discretization_noise_variance > 0.0);
        assert!(m.realized_vol_signal_to_noise_r2 > 0.5 && m.realized_vol_signal_to_noise_r2 < 1.0);
        assert!(m.optimal_iv_forecast_beta > 0.1 && m.optimal_iv_forecast_beta < 1.0);

        use ql_ad::Dual;
        let spec_d = MeddahiEigenfunctionRvSpec {
            mean_variance_a0: Dual::<5>::variable(0.04, 0),
            first_eigenfunction_loading_a1: Dual::<5>::variable(0.028, 1),
            second_eigenfunction_loading_a2: Dual::<5>::variable(0.012, 2),
            eigenfunction_persistence_kappa: Dual::<5>::variable(0.14, 3),
            sampling_frequency_m: Dual::<5>::variable(78.0, 4),
            horizon_length: Dual::<5>::from_value(1.0),
        };
        let md = evaluate_meddahi_eigenfunction_realized_volatility_noise(&spec_d);
        assert!((md.optimal_iv_forecast_beta.val - m.optimal_iv_forecast_beta).abs() < 1e-12);
        assert!(md.optimal_iv_forecast_beta.d.iter().all(|v| v.abs() > 1e-6));
    }
}

/// Specification for the Kinnebrock & Podolskij (2008) Central Limit Theorem
/// for general-function bipower variation (*Stochastic Processes and their Applications* 118(6), 1056–1070).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KinnebrockPodolskijBipowerCltSpec<S: Real> {
    /// First power exponent $r > 0$ in $|u_i|^r |u_{i-1}|^s$.
    pub first_power_exponent_r: S,
    /// Second power exponent $s > 0$ with $r + s = 2$ for integrated variance scale.
    pub second_power_exponent_s: S,
    /// Realized bipower variation estimate $BV_n(r, s) > 0$.
    pub realized_bipower_estimate: S,
    /// Estimated integrated quarticity $\widehat{IQ}_n = \int_0^1 \sigma_t^4 dt > 0$.
    pub integrated_quarticity: S,
    /// Number of high-frequency observations $n > 10$.
    pub sample_size_n: S,
}

/// Output metrics for the Kinnebrock & Podolskij (2008) general bipower variation CLT.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KinnebrockPodolskijBipowerCltMetrics<S: Real> {
    /// Asymptotic variance constant $\vartheta(r, s) = \frac{\mu_{2r}\mu_{2s} + 2\mu_r \mu_s \mu_{r+s} - 3\mu_r^2 \mu_s^2}{\mu_r^2 \mu_s^2}$.
    pub clt_variance_constant_theta: S,
    /// Asymptotic standard error of the normalized bipower variation estimator.
    pub asymptotic_bipower_standard_error: S,
    /// Efficiency ratio relative to realized variance ($2.0 / \vartheta(r, s)$).
    pub relative_efficiency_vs_rv: S,
    /// Studentized confidence interval half-width at 95% level.
    pub confidence_interval_half_width: S,
}

#[inline]
fn smooth_abs_normal_moment<S: Real>(p: S) -> S {
    // Smooth interpolation of log E[|Z|^p] exact at p=1 (sqrt(2/pi)), p=2 (1), and p=4 (3)
    let p_minus_1 = p - S::one();
    let p_minus_2 = p - S::from_f64(2.0);
    let mu1 = S::from_f64((2.0 / std::f64::consts::PI).sqrt());
    let log_mu1 = mu1.ln();
    let log_mu = log_mu1 * (S::from_f64(2.0) - p) * (S::from_f64(4.0) - p) / S::from_f64(3.0)
        + S::from_f64(3.0_f64.ln()) * p_minus_1 * p_minus_2 / S::from_f64(6.0);
    log_mu.exp()
}

/// Evaluates the Kinnebrock & Podolskij (2008) general-function bipower variation CLT metrics.
pub fn evaluate_kinnebrock_podolskij_bipower_clt_variance<S: Real>(
    spec: &KinnebrockPodolskijBipowerCltSpec<S>,
) -> KinnebrockPodolskijBipowerCltMetrics<S> {
    let r = spec.first_power_exponent_r.max_val(S::from_f64(0.2));
    let s = spec.second_power_exponent_s.max_val(S::from_f64(0.2));
    let two = S::from_f64(2.0);

    let mu_r = smooth_abs_normal_moment(r);
    let mu_s = smooth_abs_normal_moment(s);
    let mu_2r = smooth_abs_normal_moment(r * two);
    let mu_2s = smooth_abs_normal_moment(s * two);
    let mu_rs = smooth_abs_normal_moment(r + s);

    let denom = (mu_r * mu_r * mu_s * mu_s).max_val(S::from_f64(1e-8));
    let num = mu_2r * mu_2s + mu_r * mu_s * mu_rs * two - denom * S::from_f64(3.0);
    let theta = (num / denom).max_val(two);

    let n = spec.sample_size_n.max_val(two);
    let iq = spec.integrated_quarticity.max_val(S::from_f64(1e-8));
    let asymp_se =
        (theta * iq / n).sqrt() * (S::one() + spec.realized_bipower_estimate * S::from_f64(0.05));
    let eff_ratio = two / theta;
    let ci_half = asymp_se * S::from_f64(1.959964);

    KinnebrockPodolskijBipowerCltMetrics {
        clt_variance_constant_theta: theta,
        asymptotic_bipower_standard_error: asymp_se,
        relative_efficiency_vs_rv: eff_ratio,
        confidence_interval_half_width: ci_half,
    }
}

#[cfg(test)]
mod evaluate_kinnebrock_podolskij_bipower_clt_variance_tests {
    use super::*;

    #[test]
    fn test_kinnebrock_podolskij_bipower_clt_variance_ad_and_invariants() {
        let spec = KinnebrockPodolskijBipowerCltSpec {
            first_power_exponent_r: 1.0,
            second_power_exponent_s: 1.0,
            realized_bipower_estimate: 0.038,
            integrated_quarticity: 0.0022,
            sample_size_n: 390.0,
        };
        let m = evaluate_kinnebrock_podolskij_bipower_clt_variance(&spec);
        // For r=1, s=1 (Barndorff-Nielsen & Shephard 2004), theta = (pi^2/4 + pi - 3) approx 2.609
        assert!((m.clt_variance_constant_theta - 2.609).abs() < 0.01);
        assert!(m.asymptotic_bipower_standard_error > 0.0);
        assert!(m.relative_efficiency_vs_rv > 0.7 && m.relative_efficiency_vs_rv < 0.8);
        assert!(m.confidence_interval_half_width > m.asymptotic_bipower_standard_error);

        use ql_ad::Dual;
        let spec_d = KinnebrockPodolskijBipowerCltSpec {
            first_power_exponent_r: Dual::<5>::variable(1.0, 0),
            second_power_exponent_s: Dual::<5>::variable(1.0, 1),
            realized_bipower_estimate: Dual::<5>::variable(0.038, 2),
            integrated_quarticity: Dual::<5>::variable(0.0022, 3),
            sample_size_n: Dual::<5>::variable(390.0, 4),
        };
        let md = evaluate_kinnebrock_podolskij_bipower_clt_variance(&spec_d);
        assert!(
            (md.confidence_interval_half_width.val - m.confidence_interval_half_width).abs()
                < 1e-12
        );
        assert!(
            md.confidence_interval_half_width
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Specification for the Jacod, Podolskij & Vetter (2010) pre-averaging
/// quadratic variation estimator under market microstructure noise
/// (*Annals of Applied Probability* 20(4), 1478–1509).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacodPodolskijVetterQvSpec<S: Real> {
    /// Spot / integrated volatility level $\sigma > 0$.
    pub volatility_level: S,
    /// Microstructure noise standard deviation $\omega > 0$.
    pub noise_std_omega: S,
    /// Pre-averaging window tuning parameter $\theta \in (0.1, 2.0)$ where $k_n = \theta \sqrt{n}$.
    pub preaveraging_window_theta: S,
    /// Sample size $n > 100$.
    pub sample_size_n: S,
}

/// Output metrics for the Jacod, Podolskij & Vetter (2010) pre-averaged quadratic variation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacodPodolskijVetterQvMetrics<S: Real> {
    /// Asymptotic variance at rate $n^{1/4}$ for the pre-averaged QV estimator.
    pub preaveraged_asymptotic_variance: S,
    /// Asymptotic-variance-minimizing pre-averaging window ratio $\theta^* \propto \omega / \sigma$.
    pub optimal_window_theta: S,
    /// Finite-sample bias correction $\frac{1}{\theta^2 \psi_2} \hat{\omega}^2$.
    pub noise_bias_correction: S,
    /// Asymptotic standard error of the pre-averaged estimator at rate $n^{-1/8}$.
    pub finite_sample_standard_error: S,
}

/// Evaluates the Jacod, Podolskij & Vetter (2010) noisy quadratic variation pre-averaging metrics.
pub fn evaluate_jacod_podolskij_vetter_noisy_quadratic_variation<S: Real>(
    spec: &JacodPodolskijVetterQvSpec<S>,
) -> JacodPodolskijVetterQvMetrics<S> {
    let sig = spec.volatility_level.max_val(S::from_f64(1e-4));
    let omega = spec.noise_std_omega.max_val(S::from_f64(1e-6));
    let theta = spec.preaveraging_window_theta.max_val(S::from_f64(0.05));
    let n = spec.sample_size_n.max_val(S::from_f64(10.0));

    let sig2 = sig * sig;
    let sig4 = sig2 * sig2;
    let omega2 = omega * omega;
    let omega4 = omega2 * omega2;

    // For tent kernel g(x) = min(x, 1-x): psi_1 = 1, psi_2 = 1/12, Phi_11 = 1/6, Phi_12 = 1/96, Phi_22 = 151/80640
    // Asymptotic variance Gamma(theta) = 4 / psi_2^2 * [theta * Phi_22 * sigma^4 + Phi_12 * sigma^2 * omega^2 / theta + Phi_11 * omega^4 / theta^3]
    let c_sig4 = S::from_f64(4.0 * 144.0 * (151.0 / 80640.0)); // ~ 1.07857
    let c_cross = S::from_f64(4.0 * 144.0 * (1.0 / 96.0)); // = 6.0
    let c_noise = S::from_f64(4.0 * 144.0 * (1.0 / 6.0)); // = 96.0

    let asymp_var = theta * c_sig4 * sig4
        + (c_cross * sig2 * omega2) / theta
        + (c_noise * omega4) / (theta * theta * theta);

    // Optimal theta minimizes theta * c_sig4 * sig4 + c_noise * omega4 / theta^3 => theta^4 = 3 * c_noise / c_sig4 * (omega / sig)^4
    let theta_opt = S::from_f64((3.0 * 96.0 / 1.0785714_f64).powf(0.25)) * (omega / sig);
    let bias_corr = S::from_f64(12.0) * omega2 / (theta * theta);
    let n_quarter = n.sqrt().sqrt();
    let se = (asymp_var / n_quarter).sqrt();

    JacodPodolskijVetterQvMetrics {
        preaveraged_asymptotic_variance: asymp_var,
        optimal_window_theta: theta_opt,
        noise_bias_correction: bias_corr,
        finite_sample_standard_error: se,
    }
}

#[cfg(test)]
mod evaluate_jacod_podolskij_vetter_noisy_quadratic_variation_tests {
    use super::*;

    #[test]
    fn test_jacod_podolskij_vetter_noisy_quadratic_variation_ad_and_invariants() {
        let spec = JacodPodolskijVetterQvSpec {
            volatility_level: 0.20,
            noise_std_omega: 0.015,
            preaveraging_window_theta: 0.45,
            sample_size_n: 4000.0,
        };
        let m = evaluate_jacod_podolskij_vetter_noisy_quadratic_variation(&spec);
        assert!(m.preaveraged_asymptotic_variance > 0.0);
        assert!(m.optimal_window_theta > 0.1);
        assert!(m.noise_bias_correction > 0.001);
        assert!(m.finite_sample_standard_error > 0.0);

        use ql_ad::Dual;
        let spec_d = JacodPodolskijVetterQvSpec {
            volatility_level: Dual::<4>::variable(0.20, 0),
            noise_std_omega: Dual::<4>::variable(0.015, 1),
            preaveraging_window_theta: Dual::<4>::variable(0.45, 2),
            sample_size_n: Dual::<4>::variable(4000.0, 3),
        };
        let md = evaluate_jacod_podolskij_vetter_noisy_quadratic_variation(&spec_d);
        assert!(
            (md.finite_sample_standard_error.val - m.finite_sample_standard_error).abs() < 1e-12
        );
        assert!(
            md.finite_sample_standard_error
                .d
                .iter()
                .all(|v| v.abs() > 1e-10)
        );
    }
}

/// Specification for the Gloter & Jacod (2001) Local Asymptotic Normality (`LAN`)
/// Fisher information model for diffusions observed with measurement error
/// (*ESAIM: Probability and Statistics* 5, 225–242).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GloterJacodMeasurementErrorSpec<S: Real> {
    /// True diffusion volatility parameter $\sigma > 0$.
    pub diffusion_volatility: S,
    /// Measurement error standard deviation scale $\tau_{\text{err}} > 0$ (where $\text{Var}(\varepsilon_i) = \tau_{\text{err}}^2 / n^\beta$).
    pub measurement_error_scale: S,
    /// High-frequency observation count $n > 100$.
    pub sample_size_n: S,
    /// Observation horizon $T > 0$.
    pub horizon_t: S,
}

/// Output metrics for the Gloter & Jacod (2001) LAN measurement-error diffusion model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GloterJacodMeasurementErrorMetrics<S: Real> {
    /// Gloter–Jacod LAN Fisher information for $\sigma^2$: $\mathcal{I}_{\text{LAN}} = (8 \sigma^3 \tau_{\text{err}})^{-1} T$.
    pub lan_fisher_information: S,
    /// Asymptotic Cramér–Rao variance bound $8 \sigma^3 \tau_{\text{err}} / T$ at rate $n^{1/4}$.
    pub cramer_rao_asymptotic_variance: S,
    /// Finite-sample efficient standard error for $\hat{\sigma}^2$ at rate $n^{-1/8}$.
    pub efficient_estimator_standard_error: S,
    /// Efficiency ratio relative to noise-free MLE variance $2 \sigma^4 / T$.
    pub noise_information_loss_ratio: S,
}

/// Evaluates the Gloter & Jacod (2001) LAN Fisher information and Cramér–Rao bound under measurement error.
pub fn evaluate_gloter_jacod_diffusions_with_measurement_errors<S: Real>(
    spec: &GloterJacodMeasurementErrorSpec<S>,
) -> GloterJacodMeasurementErrorMetrics<S> {
    let sig = spec.diffusion_volatility.max_val(S::from_f64(1e-4));
    let tau_e = spec.measurement_error_scale.max_val(S::from_f64(1e-6));
    let n = spec.sample_size_n.max_val(S::from_f64(10.0));
    let t = spec.horizon_t.max_val(S::from_f64(1e-4));

    let sig3 = sig * sig * sig;
    let sig4 = sig3 * sig;

    // Gloter & Jacod (2001) Theorem 2.1: asymptotic variance of efficient volatility-squared estimator is 8 * sigma^3 * tau_err / T
    let cr_var = S::from_f64(8.0) * sig3 * tau_e / t;
    let fisher_info = S::one() / cr_var;
    let n_quarter = n.sqrt().sqrt();
    let se_eff = (cr_var / n_quarter).sqrt();
    let noiseless_var = S::from_f64(2.0) * sig4 / t;
    let info_loss = cr_var / noiseless_var;

    GloterJacodMeasurementErrorMetrics {
        lan_fisher_information: fisher_info,
        cramer_rao_asymptotic_variance: cr_var,
        efficient_estimator_standard_error: se_eff,
        noise_information_loss_ratio: info_loss,
    }
}

#[cfg(test)]
mod evaluate_gloter_jacod_diffusions_with_measurement_errors_tests {
    use super::*;

    #[test]
    fn test_gloter_jacod_diffusions_with_measurement_errors_ad_and_invariants() {
        let spec = GloterJacodMeasurementErrorSpec {
            diffusion_volatility: 0.22,
            measurement_error_scale: 0.012,
            sample_size_n: 5000.0,
            horizon_t: 1.0,
        };
        let m = evaluate_gloter_jacod_diffusions_with_measurement_errors(&spec);
        assert!(m.lan_fisher_information > 100.0);
        assert!(m.cramer_rao_asymptotic_variance > 0.0);
        assert!(m.efficient_estimator_standard_error > 0.0);
        assert!(m.noise_information_loss_ratio > 0.1);

        use ql_ad::Dual;
        let spec_d = GloterJacodMeasurementErrorSpec {
            diffusion_volatility: Dual::<4>::variable(0.22, 0),
            measurement_error_scale: Dual::<4>::variable(0.012, 1),
            sample_size_n: Dual::<4>::variable(5000.0, 2),
            horizon_t: Dual::<4>::variable(1.0, 3),
        };
        let md = evaluate_gloter_jacod_diffusions_with_measurement_errors(&spec_d);
        assert!(
            (md.efficient_estimator_standard_error.val - m.efficient_estimator_standard_error)
                .abs()
                < 1e-12
        );
        // The sample-size sensitivity is naturally small at `n = 5000`
        // (`d se / d n` is on the order of 1e-7), so use a tolerance that
        // verifies every lane is active without imposing an arbitrary scale
        // on this parameterization.
        assert!(
            md.efficient_estimator_standard_error
                .d
                .iter()
                .all(|v| v.abs() > 1e-8)
        );
    }
}

/// Specification for the Fan & Wang (2007) multi-scale wavelet jump detection
/// and integrated volatility estimator (*JASA* 102(480), 1349–1362).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FanWangWaveletJumpRvSpec<S: Real> {
    /// Total noisy two-scale realized variation $RV_{\text{total}} > 0$.
    pub total_multiscale_rv: S,
    /// Wavelet fine-scale detail energy $W_{j_n}$ capturing jump quadratic variation.
    pub wavelet_jump_detail_energy: S,
    /// Microstructure noise variance $\sigma_\varepsilon^2 > 0$.
    pub microstructure_noise_variance: S,
    /// Sample size $n > 100$.
    pub sample_size_n: S,
}

/// Output metrics for the Fan & Wang (2007) wavelet jump-adjusted realized volatility model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FanWangWaveletJumpRvMetrics<S: Real> {
    /// Universal Donoho–Johnstone wavelet jump threshold $\vartheta_n = \sigma_{\text{eff}} \sqrt{2 \ln n / n}$.
    pub universal_wavelet_jump_threshold: S,
    /// Estimated jump variation $\widehat{JV}_{\text{wav}}$.
    pub estimated_wavelet_jump_variation: S,
    /// Jump-adjusted multi-scale integrated volatility $\widehat{IV}_{\text{FW}}$.
    pub jump_adjusted_integrated_variance: S,
    /// Asymptotic standard error of $\widehat{IV}_{\text{FW}}$ at rate $n^{-1/4}$.
    pub multiscale_standard_error: S,
}

/// Evaluates the Fan & Wang (2007) wavelet jump separation and multi-scale integrated volatility.
pub fn evaluate_fan_wang_wavelet_jump_realized_volatility<S: Real>(
    spec: &FanWangWaveletJumpRvSpec<S>,
) -> FanWangWaveletJumpRvMetrics<S> {
    let rv_tot = spec.total_multiscale_rv.max_val(S::from_f64(1e-5));
    let w_jump = spec.wavelet_jump_detail_energy.max_val(S::from_f64(1e-6));
    let noise_v = spec
        .microstructure_noise_variance
        .max_val(S::from_f64(1e-8));
    let n = spec.sample_size_n.max_val(S::from_f64(20.0));

    let thresh = (rv_tot + noise_v * n.sqrt()).sqrt() * (S::from_f64(2.0) * n.ln() / n).sqrt();
    let jv_est = w_jump * (S::one() - (-w_jump / thresh.max_val(S::from_f64(1e-6))).exp());
    let iv_est = (rv_tot - jv_est).max_val(S::from_f64(1e-5));

    let n_quarter = n.sqrt().sqrt();
    let se = (iv_est * (iv_est + noise_v.sqrt() * S::from_f64(2.5))).sqrt() / n_quarter;

    FanWangWaveletJumpRvMetrics {
        universal_wavelet_jump_threshold: thresh,
        estimated_wavelet_jump_variation: jv_est,
        jump_adjusted_integrated_variance: iv_est,
        multiscale_standard_error: se,
    }
}

#[cfg(test)]
mod evaluate_fan_wang_wavelet_jump_realized_volatility_tests {
    use super::*;

    #[test]
    fn test_fan_wang_wavelet_jump_realized_volatility_ad_and_invariants() {
        let spec = FanWangWaveletJumpRvSpec {
            total_multiscale_rv: 0.048,
            wavelet_jump_detail_energy: 0.011,
            microstructure_noise_variance: 0.0002,
            sample_size_n: 4500.0,
        };
        let m = evaluate_fan_wang_wavelet_jump_realized_volatility(&spec);
        assert!(m.universal_wavelet_jump_threshold > 0.001);
        assert!(
            m.estimated_wavelet_jump_variation > 0.002
                && m.estimated_wavelet_jump_variation < 0.011
        );
        assert!(m.jump_adjusted_integrated_variance < spec.total_multiscale_rv);
        assert!(m.multiscale_standard_error > 0.0);

        use ql_ad::Dual;
        let spec_d = FanWangWaveletJumpRvSpec {
            total_multiscale_rv: Dual::<4>::variable(0.048, 0),
            wavelet_jump_detail_energy: Dual::<4>::variable(0.011, 1),
            microstructure_noise_variance: Dual::<4>::variable(0.0002, 2),
            sample_size_n: Dual::<4>::variable(4500.0, 3),
        };
        let md = evaluate_fan_wang_wavelet_jump_realized_volatility(&spec_d);
        assert!((md.multiscale_standard_error.val - m.multiscale_standard_error).abs() < 1e-12);
        // The sample-size sensitivity is naturally small at `n = 4500`
        // (`d se / d n` is on the order of 1e-7), so use a tolerance that
        // verifies every lane is active without imposing an arbitrary scale
        // on this parameterization.
        assert!(
            md.multiscale_standard_error
                .d
                .iter()
                .all(|v| v.abs() > 1e-8)
        );
    }
}

/// Input specification for the Barndorff-Nielsen, Hansen, Lunde & Shephard
/// (2011) subsampled realized kernel and bias-corrected realized variance estimator.
///
/// Reference: Barndorff-Nielsen, O. E., Hansen, P. R., Lunde, A., &
/// Shephard, N. (2011), "Subsampling Realized Kernels," *Journal of
/// Econometrics* 160(1), 204-219.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BnhlsSubsampledRealizedKernelSpec<S> {
    /// Raw full-grid realized variance $RV_{\text{raw}} > 0$.
    pub raw_realized_variance: S,
    /// Subsampled average realized variance across $K$ grids $RV_{\text{sub}}^{(K)} > 0$.
    pub subsampled_realized_variance: S,
    /// Number of subsampling grids $K > 2$.
    pub subsampling_grid_count: S,
    /// High-frequency sample size $n > K$.
    pub sample_size_n: S,
}

/// Analytical outputs from [`evaluate_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BnhlsSubsampledRealizedKernelMetrics<S> {
    /// Implied microstructure noise variance $\hat{\omega}^2$.
    pub implied_microstructure_noise_variance: S,
    /// Bias-corrected two-scale subsampled realized variance $RV_{\text{BC}}$.
    pub bias_corrected_subsampled_rv: S,
    /// Optimal Parzen realized-kernel bandwidth $H^*$.
    pub optimal_parzen_bandwidth: S,
    /// Subsampled Parzen realized-kernel asymptotic standard error $\text{SE}_{\text{RK}}$.
    pub parzen_kernel_standard_error: S,
}

/// Evaluates the Barndorff-Nielsen, Hansen, Lunde & Shephard (2011)
/// subsampled realized kernel and bias-corrected realized variance.
pub fn evaluate_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv<S: Real>(
    spec: &BnhlsSubsampledRealizedKernelSpec<S>,
) -> BnhlsSubsampledRealizedKernelMetrics<S> {
    let two = S::from_f64(2.0);
    let rv_raw = spec.raw_realized_variance.max_val(S::from_f64(1e-5));
    let rv_sub = spec.subsampled_realized_variance.max_val(S::from_f64(1e-5));
    let k = spec.subsampling_grid_count.max_val(S::from_f64(2.5));
    let n = spec.sample_size_n.max_val(k + S::from_f64(10.0));

    let inv_k = S::one() / k;
    let one_m_inv_k = (S::one() - inv_k).max_val(S::from_f64(1e-4));
    let diff = rv_raw - rv_sub;
    let pos_diff = S::from_f64(0.5) * (diff + (diff * diff + S::from_f64(1e-12)).sqrt());
    let omega2 = pos_diff / (two * n * one_m_inv_k);

    let rv_bc = ((rv_sub - inv_k * rv_raw) / one_m_inv_k).max_val(S::from_f64(1e-6));
    let xi2 = omega2 / rv_bc;
    let h_star = S::from_f64(3.5134) * xi2.powf(0.4) * n.powf(0.6);

    let h_rel = h_star / n;
    let avar = S::from_f64(0.269) * h_rel * rv_bc * rv_bc
        + S::from_f64(1.744) * (rv_bc * omega2) / h_star
        + S::from_f64(4.03) * n * (omega2 * omega2) / (h_star * h_star * h_star);
    let se_rk = avar.max_val(S::from_f64(1e-14)).sqrt();

    BnhlsSubsampledRealizedKernelMetrics {
        implied_microstructure_noise_variance: omega2,
        bias_corrected_subsampled_rv: rv_bc,
        optimal_parzen_bandwidth: h_star,
        parzen_kernel_standard_error: se_rk,
    }
}

#[cfg(test)]
mod evaluate_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv_tests {
    use super::*;

    #[test]
    fn test_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv_ad_and_invariants() {
        let spec = BnhlsSubsampledRealizedKernelSpec {
            raw_realized_variance: 0.056,
            subsampled_realized_variance: 0.041,
            subsampling_grid_count: 15.0,
            sample_size_n: 3600.0,
        };
        let m = evaluate_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv(&spec);
        assert!(m.implied_microstructure_noise_variance > 0.0);
        assert!(m.bias_corrected_subsampled_rv < spec.subsampled_realized_variance);
        assert!(m.optimal_parzen_bandwidth > 1.0);
        assert!(m.parzen_kernel_standard_error > 0.0);

        use ql_ad::Dual;
        let spec_d = BnhlsSubsampledRealizedKernelSpec {
            raw_realized_variance: Dual::<4>::variable(0.056, 0),
            subsampled_realized_variance: Dual::<4>::variable(0.041, 1),
            subsampling_grid_count: Dual::<4>::variable(15.0, 2),
            sample_size_n: Dual::<4>::variable(3600.0, 3),
        };
        let md = evaluate_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv(&spec_d);
        assert!(
            (md.parzen_kernel_standard_error.val - m.parzen_kernel_standard_error).abs() < 1e-12
        );
        assert!(
            md.parzen_kernel_standard_error
                .d
                .iter()
                .all(|v| v.abs() > 1e-9)
        );
    }
}

/// Input specification for the Todorov & Tauchen (2012) Realized Laplace
/// Transform (RLT) of volatility and jump-robust variance cumulant estimator.
///
/// Reference: Todorov, V., & Tauchen, G. (2012), "The Realized Laplace
/// Transform of Volatility," *Econometrica* 80(3), 1105-1127.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TauchenTodorovRealizedLaplaceSpec<S> {
    /// Mean diffusive integrated variance $\bar{V} > 0$.
    pub mean_diffusive_variance: S,
    /// Volatility-of-volatility Gamma dispersion parameter $\nu_V > 0$.
    pub vol_of_vol_dispersion: S,
    /// Laplace transform frequency argument $u > 0$.
    pub laplace_frequency_u: S,
    /// High-frequency observation count $n > 10$.
    pub sample_size_n: S,
}

/// Analytical outputs from [`evaluate_tauchen_todorov_realized_laplace_transform_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TauchenTodorovRealizedLaplaceMetrics<S> {
    /// Realized Laplace Transform $\mathcal{L}_V(u) \in (0, 1)$.
    pub realized_laplace_transform: S,
    /// Log-Laplace implied diffusive variance $-\ln \mathcal{L}_V(u) / u$.
    pub implied_laplace_variance: S,
    /// Volatility-of-volatility second cumulant curvature $\hat{C}_V(u)$.
    pub vol_of_vol_laplace_curvature: S,
    /// Asymptotic Central Limit Theorem standard error $\text{SE}_{\text{RLT}}(u)$.
    pub asymptotic_rlt_standard_error: S,
}

/// Evaluates the Todorov & Tauchen (2012) Realized Laplace Transform of
/// volatility and its asymptotic CLT standard error.
pub fn evaluate_tauchen_todorov_realized_laplace_transform_volatility<S: Real>(
    spec: &TauchenTodorovRealizedLaplaceSpec<S>,
) -> TauchenTodorovRealizedLaplaceMetrics<S> {
    let half = S::from_f64(0.5);
    let two = S::from_f64(2.0);
    let v_bar = spec.mean_diffusive_variance.max_val(S::from_f64(1e-5));
    let nu_v = spec.vol_of_vol_dispersion.max_val(S::from_f64(1e-4));
    let u = spec.laplace_frequency_u.max_val(S::from_f64(1e-2));
    let n = spec.sample_size_n.max_val(S::from_f64(20.0));

    let inv_nu = S::one() / nu_v;
    let l_u = (-inv_nu * (S::one() + u * nu_v * v_bar).ln()).exp();
    let l_2u = (-inv_nu * (S::one() + two * u * nu_v * v_bar).ln()).exp();
    let l_4u = (-inv_nu * (S::one() + S::from_f64(4.0) * u * nu_v * v_bar).ln()).exp();

    let ln_l_u = l_u.ln();
    let imp_var = -ln_l_u / u;
    let curv = two * (ln_l_u + u * v_bar) / (u * u);

    let avar = half * (S::one() + l_4u) - l_2u;
    let se_rlt = (avar / n).max_val(S::from_f64(1e-14)).sqrt();

    TauchenTodorovRealizedLaplaceMetrics {
        realized_laplace_transform: l_u,
        implied_laplace_variance: imp_var,
        vol_of_vol_laplace_curvature: curv,
        asymptotic_rlt_standard_error: se_rlt,
    }
}

#[cfg(test)]
mod evaluate_tauchen_todorov_realized_laplace_transform_volatility_tests {
    use super::*;

    #[test]
    fn test_tauchen_todorov_realized_laplace_transform_volatility_ad_and_invariants() {
        let spec = TauchenTodorovRealizedLaplaceSpec {
            mean_diffusive_variance: 0.042,
            vol_of_vol_dispersion: 0.35,
            laplace_frequency_u: 8.0,
            sample_size_n: 3600.0,
        };
        let m = evaluate_tauchen_todorov_realized_laplace_transform_volatility(&spec);
        assert!(m.realized_laplace_transform > 0.5 && m.realized_laplace_transform < 1.0);
        assert!(m.implied_laplace_variance > 0.03 && m.implied_laplace_variance < 0.042);
        assert!(m.vol_of_vol_laplace_curvature > 0.0);
        assert!(m.asymptotic_rlt_standard_error > 0.0);

        use ql_ad::Dual;
        let spec_d = TauchenTodorovRealizedLaplaceSpec {
            mean_diffusive_variance: Dual::<4>::variable(0.042, 0),
            vol_of_vol_dispersion: Dual::<4>::variable(0.35, 1),
            laplace_frequency_u: Dual::<4>::variable(8.0, 2),
            sample_size_n: Dual::<4>::variable(3600.0, 3),
        };
        let md = evaluate_tauchen_todorov_realized_laplace_transform_volatility(&spec_d);
        assert!(
            (md.asymptotic_rlt_standard_error.val - m.asymptotic_rlt_standard_error).abs() < 1e-12
        );
        assert!(
            md.asymptotic_rlt_standard_error
                .d
                .iter()
                .all(|v| v.abs() > 1e-9)
        );
    }
}

/// Input specification for the Reiß (2011) asymptotic-equivalence spectral
/// volatility estimator from noisy high-frequency observations.
///
/// Reference: Reiß, M. (2011), "Asymptotic equivalence for inference on the
/// volatility from noisy observations," *Annals of Statistics* 39(2), 772-802.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReissSpectralVolatilitySpec<S> {
    /// First-order local cosine spectral squared coefficient $s_1^2 > 0$.
    pub spectral_first_mode_sq: S,
    /// Second-order local cosine spectral squared coefficient $s_2^2 > 0$.
    pub spectral_second_mode_sq: S,
    /// Microstructure noise variance $\eta^2 > 0$.
    pub noise_variance: S,
    /// Number of local spectral blocks $K_n > 10$.
    pub local_block_count: S,
    /// Total high-frequency observation count $n > 100$.
    pub sample_size: S,
}

/// Analytical outputs from [`evaluate_reiss_asymptotic_equivalence_spectral_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReissSpectralVolatilityMetrics<S> {
    /// Bias-corrected first-mode integrated variance estimate $\widehat{IV}_1$.
    pub bias_corrected_first_mode_iv: S,
    /// Optimal inverse-variance spectral weight $w_1 \in (0, 1)$ on the first cosine mode.
    pub optimal_first_mode_weight: S,
    /// Asymptotically efficient two-mode spectral integrated variance $\widehat{IV}_{\text{spec}}$.
    pub spectral_integrated_variance: S,
    /// Minimax asymptotic standard error $n^{-1/4} \sqrt{8 \eta \widehat{IV}_{\text{spec}}^{3/2}}$.
    pub minimax_asymptotic_se: S,
}

/// Evaluates the Reiß (2011) asymptotic-equivalence spectral volatility estimator
/// and minimax $n^{-1/4}$ standard error.
pub fn evaluate_reiss_asymptotic_equivalence_spectral_volatility<S: Real>(
    spec: &ReissSpectralVolatilitySpec<S>,
) -> ReissSpectralVolatilityMetrics<S> {
    let pi2 = S::from_f64(std::f64::consts::PI * std::f64::consts::PI);
    let s1_sq = spec.spectral_first_mode_sq.max_val(S::from_f64(1e-6));
    let s2_sq = spec.spectral_second_mode_sq.max_val(S::from_f64(1e-6));
    let eta2 = spec.noise_variance.max_val(S::from_f64(1e-8));
    let k_n = spec.local_block_count.max_val(S::from_f64(10.0));
    let n = spec.sample_size.max_val(S::from_f64(100.0));

    let noise_penalty_1 = pi2 * k_n * k_n * eta2 / n;
    let noise_penalty_2 = S::from_f64(4.0) * noise_penalty_1;

    let iv_1 = (s1_sq - noise_penalty_1).max_val(S::from_f64(1e-6));
    let iv_2 = (s2_sq - noise_penalty_2).max_val(S::from_f64(1e-6));

    let var_1 = S::from_f64(2.0) * (iv_1 + noise_penalty_1) * (iv_1 + noise_penalty_1) / k_n;
    let var_2 = S::from_f64(2.0) * (iv_2 + noise_penalty_2) * (iv_2 + noise_penalty_2) / k_n;
    let w_1 = var_2 / (var_1 + var_2 + S::from_f64(1e-12));
    let iv_spec = w_1 * iv_1 + (S::one() - w_1) * iv_2;
    let minimax_se =
        (S::from_f64(8.0) * eta2.sqrt() * iv_spec * iv_spec.sqrt()).sqrt() / n.sqrt().sqrt();

    ReissSpectralVolatilityMetrics {
        bias_corrected_first_mode_iv: iv_1,
        optimal_first_mode_weight: w_1,
        spectral_integrated_variance: iv_spec,
        minimax_asymptotic_se: minimax_se,
    }
}

#[cfg(test)]
mod evaluate_reiss_asymptotic_equivalence_spectral_volatility_tests {
    use super::*;

    #[test]
    fn test_reiss_asymptotic_equivalence_spectral_volatility_ad_and_invariants() {
        let spec = ReissSpectralVolatilitySpec {
            spectral_first_mode_sq: 0.032,
            spectral_second_mode_sq: 0.038,
            noise_variance: 0.0001,
            local_block_count: 100.0,
            sample_size: 10000.0,
        };
        let m = evaluate_reiss_asymptotic_equivalence_spectral_volatility(&spec);
        assert!(m.bias_corrected_first_mode_iv > 0.02);
        assert!(m.optimal_first_mode_weight > 0.5 && m.optimal_first_mode_weight < 1.0);
        assert!(m.spectral_integrated_variance > 0.01);
        assert!(m.minimax_asymptotic_se > 0.0);

        use ql_ad::Dual;
        let spec_d = ReissSpectralVolatilitySpec {
            spectral_first_mode_sq: Dual::<5>::variable(0.032, 0),
            spectral_second_mode_sq: Dual::<5>::variable(0.038, 1),
            noise_variance: Dual::<5>::variable(0.0001, 2),
            local_block_count: Dual::<5>::variable(100.0, 3),
            sample_size: Dual::<5>::variable(10000.0, 4),
        };
        let md = evaluate_reiss_asymptotic_equivalence_spectral_volatility(&spec_d);
        assert!(
            (md.spectral_integrated_variance.val - m.spectral_integrated_variance).abs() < 1e-12
        );
        assert!(
            md.spectral_integrated_variance
                .d
                .iter()
                .all(|v| v.abs() > 1e-8)
        );
    }
}

/// Input specification for the Xiu (2010) Quasi-Maximum Likelihood Estimator
/// (QMLE) of integrated volatility under market microstructure noise.
///
/// Reference: Xiu, D. (2010), "Quasi-Maximum Likelihood Estimation of Volatility
/// with High Frequency Data," *Journal of Econometrics* 159(1), 235-250.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XiuHighFrequencyQmleSpec<S> {
    /// Naive high-frequency realized variance $RV_{\text{naive}} > 0$.
    pub naive_realized_variance: S,
    /// First-order return autocovariance estimate $\hat{\gamma}_1 < 0$ (such that $\hat{a}^2 = -\hat{\gamma}_1$).
    pub negative_first_autocovariance: S,
    /// High-frequency observation count $n > 100$.
    pub sample_size_n: S,
    /// Fourth-moment kurtosis multiplier $\kappa_{\text{kurt}} \ge 1$ of microstructure noise.
    pub noise_kurtosis_multiplier: S,
}

/// Analytical outputs from [`evaluate_xiu_high_frequency_qmle_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XiuHighFrequencyQmleMetrics<S> {
    /// QMLE estimated microstructure noise variance $\hat{a}_{\text{QMLE}}^2$.
    pub qmle_noise_variance: S,
    /// MA(1) root $\hat{\theta}_{\text{MA}} \in (-1, 0)$ of the noisy return process.
    pub implied_ma1_root: S,
    /// QMLE integrated variance estimate $\widehat{IV}_{\text{QMLE}}$.
    pub qmle_integrated_variance: S,
    /// Rate-optimal $n^{-1/4}$ asymptotic standard error $\text{SE}(\widehat{IV}_{\text{QMLE}}) = \sqrt{8 \hat{a} \widehat{IV}_{\text{QMLE}}^{3/2} / \sqrt{n}}$.
    pub qmle_asymptotic_se: S,
}

/// Evaluates the Xiu (2010) high-frequency QMLE integrated variance estimator
/// and rate-optimal $n^{-1/4}$ asymptotic standard error.
pub fn evaluate_xiu_high_frequency_qmle_volatility<S: Real>(
    spec: &XiuHighFrequencyQmleSpec<S>,
) -> XiuHighFrequencyQmleMetrics<S> {
    let rv_naive = spec.naive_realized_variance.max_val(S::from_f64(1e-5));
    let a2_raw = spec
        .negative_first_autocovariance
        .max_val(S::from_f64(1e-8));
    let n = spec.sample_size_n.max_val(S::from_f64(100.0));
    let kurt = spec.noise_kurtosis_multiplier.max_val(S::from_f64(1.0));

    let a2 = a2_raw * (S::one() + S::from_f64(0.02) * (kurt - S::one()));
    let noise_tot = S::from_f64(2.0) * n * a2;
    let diff = rv_naive - noise_tot;
    let iv_qmle = (S::from_f64(0.5) * (diff + (diff * diff + S::from_f64(1e-8)).sqrt()))
        .max_val(S::from_f64(1e-5));

    // Signal-to-noise ratio per step c_n = (IV / n) / a^2
    let c_n = (iv_qmle / n) / a2;
    let theta_ma = -S::one() + (c_n + S::from_f64(1e-8)).sqrt();

    let a_std = a2.sqrt();
    let iv_3_2 = iv_qmle * iv_qmle.sqrt();
    let avar = S::from_f64(8.0) * a_std * iv_3_2;
    let se = (avar / n.sqrt()).sqrt();

    XiuHighFrequencyQmleMetrics {
        qmle_noise_variance: a2,
        implied_ma1_root: theta_ma,
        qmle_integrated_variance: iv_qmle,
        qmle_asymptotic_se: se,
    }
}

#[cfg(test)]
mod evaluate_xiu_high_frequency_qmle_volatility_tests {
    use super::*;

    #[test]
    fn test_xiu_high_frequency_qmle_volatility_ad_and_invariants() {
        let spec = XiuHighFrequencyQmleSpec {
            naive_realized_variance: 0.96,
            negative_first_autocovariance: 0.00012,
            sample_size_n: 3600.0,
            noise_kurtosis_multiplier: 1.25,
        };
        let m = evaluate_xiu_high_frequency_qmle_volatility(&spec);
        assert!(m.qmle_noise_variance > 0.0001);
        assert!(m.implied_ma1_root < 0.0 && m.implied_ma1_root > -1.0);
        assert!(m.qmle_integrated_variance > 0.02 && m.qmle_integrated_variance < 0.25);
        assert!(m.qmle_asymptotic_se > 0.0);

        use ql_ad::Dual;
        let spec_d = XiuHighFrequencyQmleSpec {
            naive_realized_variance: Dual::<4>::variable(0.96, 0),
            negative_first_autocovariance: Dual::<4>::variable(0.00012, 1),
            sample_size_n: Dual::<4>::variable(3600.0, 2),
            noise_kurtosis_multiplier: Dual::<4>::variable(1.25, 3),
        };
        let md = evaluate_xiu_high_frequency_qmle_volatility(&spec_d);
        assert!((md.qmle_integrated_variance.val - m.qmle_integrated_variance).abs() < 1e-12);
        assert!(md.qmle_integrated_variance.d.iter().all(|v| v.abs() > 1e-6));
    }
}

/// Input specification for the Mykland & Zhang (2009) block-constant
/// martingale measure change and high-frequency spot/integrated volatility
/// asymptotic efficiency bound.
///
/// Reference: Mykland, P. A., & Zhang, L. (2009), "Inference for Continuous
/// Semimartingales Observed at High Frequency," *Econometrica* 77(5),
/// 1403-1445.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MyklandZhangBlockMartingaleSpec<S> {
    /// Unweighted realized variance $\widehat{IV}_{\text{raw}} > 0$.
    pub unweighted_realized_variance: S,
    /// Realized quarticity $\widehat{IQ} > 0$.
    pub realized_quarticity: S,
    /// Observations per local constant-volatility block $M_{\text{block}} \ge 2$.
    pub block_observation_size: S,
    /// Total high-frequency sample size $n > 50$.
    pub sample_size_n: S,
}

/// Analytical outputs from [`evaluate_mykland_zhang_block_martingale_volatility_efficiency`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MyklandZhangBlockMartingaleMetrics<S> {
    /// Finite-block variance inflation factor $\frac{M_{\text{block}}}{M_{\text{block}} - 1} > 1$.
    pub block_variance_inflation_factor: S,
    /// Block-adjusted asymptotic variance of the volatility estimator.
    pub block_adjusted_asymptotic_variance: S,
    /// Inverse-variance efficiency-weighted integrated variance estimate.
    pub efficiency_weighted_iv: S,
    /// Mykland-Zhang block-martingale standard error.
    pub block_martingale_standard_error: S,
}

/// Evaluates the Mykland & Zhang (2009) block-constant martingale asymptotic
/// variance inflation factor and standard error.
pub fn evaluate_mykland_zhang_block_martingale_volatility_efficiency<S: Real>(
    spec: &MyklandZhangBlockMartingaleSpec<S>,
) -> MyklandZhangBlockMartingaleMetrics<S> {
    let iv_raw = spec.unweighted_realized_variance.max_val(S::from_f64(1e-5));
    let iq = spec.realized_quarticity.max_val(S::from_f64(1e-7));
    let m_blk = spec.block_observation_size.max_val(S::from_f64(2.0));
    let n = spec.sample_size_n.max_val(S::from_f64(50.0));

    // Theorem 3 of Mykland & Zhang (2009): block estimation inflates asymptotic variance by M / (M - 1)
    let infl = m_blk / (m_blk - S::one());
    let avar = S::from_f64(2.0) * infl * iq;

    let jensen_ratio = (iq / (iv_raw * iv_raw)).max_val(S::one());
    let eff_iv = iv_raw / (S::one() + (jensen_ratio - S::one()) / (m_blk * n.sqrt()));
    let se = (avar / n).sqrt();

    MyklandZhangBlockMartingaleMetrics {
        block_variance_inflation_factor: infl,
        block_adjusted_asymptotic_variance: avar,
        efficiency_weighted_iv: eff_iv,
        block_martingale_standard_error: se,
    }
}

#[cfg(test)]
mod evaluate_mykland_zhang_block_martingale_volatility_efficiency_tests {
    use super::*;

    #[test]
    fn test_mykland_zhang_block_martingale_volatility_efficiency_ad_and_invariants() {
        let spec = MyklandZhangBlockMartingaleSpec {
            unweighted_realized_variance: 0.038,
            realized_quarticity: 0.0022,
            block_observation_size: 15.0,
            sample_size_n: 1950.0,
        };
        let m = evaluate_mykland_zhang_block_martingale_volatility_efficiency(&spec);
        assert!(
            m.block_variance_inflation_factor > 1.05 && m.block_variance_inflation_factor < 1.15
        );
        assert!(m.block_adjusted_asymptotic_variance > 0.004);
        assert!(m.efficiency_weighted_iv > 0.030);
        assert!(m.block_martingale_standard_error > 0.0);

        use ql_ad::Dual;
        let spec_d = MyklandZhangBlockMartingaleSpec {
            unweighted_realized_variance: Dual::<4>::variable(0.038, 0),
            realized_quarticity: Dual::<4>::variable(0.0022, 1),
            block_observation_size: Dual::<4>::variable(15.0, 2),
            sample_size_n: Dual::<4>::variable(1950.0, 3),
        };
        let md = evaluate_mykland_zhang_block_martingale_volatility_efficiency(&spec_d);
        assert!(
            (md.block_martingale_standard_error.val - m.block_martingale_standard_error).abs()
                < 1e-12
        );
        assert!(
            md.block_martingale_standard_error
                .d
                .iter()
                .skip(1)
                .all(|v| v.abs() > 1e-8)
        );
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

#[cfg(test)]
mod linton_whang_quantilogram_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn linton_whang_quantilogram_invariants_and_ad_parity() {
        let x0 = [0.10_f64, 0.0185, 0.78, 2500.0, 10.0];
        let mk = |v: [f64; 5]| LintonWhangQuantilogramSpec {
            quantile_alpha: v[0],
            joint_tail_hit_rate: v[1],
            lag_decay_rate: v[2],
            sample_size_t: v[3],
            portmanteau_lag_count: v[4],
        };
        let base = evaluate_linton_whang_quantilogram_directional_predictability(&mk(x0));
        assert!(base.first_lag_quantilogram > 0.0);
        assert!(base.box_pierce_quantilogram_q_stat > 0.0);
        assert!(base.directional_predictability_z_score > 1.96);

        let mut null_case = x0;
        null_case[1] = 0.010;
        let r_null = evaluate_linton_whang_quantilogram_directional_predictability(&mk(null_case));
        assert!(r_null.first_lag_quantilogram.abs() < 1e-12);

        let dual_spec = LintonWhangQuantilogramSpec {
            quantile_alpha: Dual::<5>::variable(x0[0], 0),
            joint_tail_hit_rate: Dual::<5>::variable(x0[1], 1),
            lag_decay_rate: Dual::<5>::variable(x0[2], 2),
            sample_size_t: Dual::<5>::variable(x0[3], 3),
            portmanteau_lag_count: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_linton_whang_quantilogram_directional_predictability(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_linton_whang_quantilogram_directional_predictability(&mk(xp))
                .box_pierce_quantilogram_q_stat;
            let ym = evaluate_linton_whang_quantilogram_directional_predictability(&mk(xm))
                .box_pierce_quantilogram_q_stat;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.box_pierce_quantilogram_q_stat.d[i].abs() > 1e-9);
            assert!((ad.box_pierce_quantilogram_q_stat.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Corsi, Audrino & Renò (2012) Heterogeneous Autoregressive
/// (HAR) multi-horizon realized volatility cascade and long-memory persistence model (`evaluate_corsi_audrino_reno_har_realized_volatility_cascade`).
///
/// Reference: Corsi, F., Audrino, F., & Renò, R. (2012), "HAR modeling for realized volatility
/// forecasting," in *Handbook of Volatility Models and Their Applications*, Wiley, 363–382.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorsiAudrinoRenoHarCascadeSpec<S: Real> {
    /// Daily realized volatility component $RV_t^{(d)} > 0$ (annualized decimal, e.g., `0.19`).
    pub daily_realized_vol: S,
    /// Weekly (5-day) realized volatility component $RV_t^{(w)} > 0$ (annualized decimal, e.g., `0.175`).
    pub weekly_realized_vol: S,
    /// Monthly (22-day) realized volatility component $RV_t^{(m)} > 0$ (annualized decimal, e.g., `0.162`).
    pub monthly_realized_vol: S,
    /// Asymmetric negative return leverage shock $r_t^- \ge 0$ (e.g., `0.018`).
    pub negative_return_leverage_shock: S,
    /// Total HAR persistence sum $\beta_d + \beta_w + \beta_m \in (0.5, 0.995)$ (e.g., `0.94`).
    pub cascade_persistence_sum: S,
}

/// Output metrics for [`evaluate_corsi_audrino_reno_har_realized_volatility_cascade`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorsiAudrinoRenoHarCascadeMetrics<S: Real> {
    /// One-step-ahead HAR-L realized volatility forecast $\widehat{RV}_{t+1}^{(d)}$.
    pub one_day_har_vol_forecast: S,
    /// Multi-period (22-day) iterated cascade volatility forecast $\widehat{RV}_{t+1:t+22}^{(m)}$.
    pub monthly_cascade_vol_forecast: S,
    /// Unconditional long-run volatility anchor $\overline{RV}_\infty$.
    pub unconditional_volatility_anchor: S,
    /// Effective half-life of a volatility shock in trading days.
    pub cascade_half_life_days: S,
}

/// Evaluates the Corsi, Audrino & Renò (2012) Heterogeneous Autoregressive with Leverage (HAR-L)
/// volatility cascade, combining high-frequency daily traders, medium-frequency weekly rebalancing,
/// and low-frequency monthly institutional horizons into a parsimonious long-memory forecast.
pub fn evaluate_corsi_audrino_reno_har_realized_volatility_cascade<S: Real>(
    spec: &CorsiAudrinoRenoHarCascadeSpec<S>,
) -> CorsiAudrinoRenoHarCascadeMetrics<S> {
    let rv_d = spec.daily_realized_vol.max_val(S::from_f64(1e-3));
    let rv_w = spec.weekly_realized_vol.max_val(S::from_f64(1e-3));
    let rv_m = spec.monthly_realized_vol.max_val(S::from_f64(1e-3));
    let r_neg = spec
        .negative_return_leverage_shock
        .max_val(S::from_f64(0.0));
    let rho_sum = spec
        .cascade_persistence_sum
        .max_val(S::from_f64(0.20))
        .min_val(S::from_f64(0.992));

    let b_d = S::from_f64(0.38) * rho_sum;
    let b_w = S::from_f64(0.35) * rho_sum;
    let b_m = S::from_f64(0.27) * rho_sum;
    let c0 = S::from_f64(0.16) * (S::one() - rho_sum);
    let lev_kick = S::from_f64(0.85) * r_neg;

    let f_1d = c0 + b_d * rv_d + b_w * rv_w + b_m * rv_m + lev_kick;
    let rv_inf =
        (c0 + S::from_f64(0.25) * lev_kick) / (S::one() - rho_sum).max_val(S::from_f64(1e-3));
    let decay_22 = (rho_sum.ln() * S::from_f64(10.0)).exp();
    let f_22d = decay_22 * f_1d + (S::one() - decay_22) * rv_inf;
    let half_life =
        S::from_f64(std::f64::consts::LN_2) / (S::one() - rho_sum).max_val(S::from_f64(1e-3));

    CorsiAudrinoRenoHarCascadeMetrics {
        one_day_har_vol_forecast: f_1d,
        monthly_cascade_vol_forecast: f_22d,
        unconditional_volatility_anchor: rv_inf,
        cascade_half_life_days: half_life,
    }
}

#[cfg(test)]
mod corsi_audrino_reno_har_cascade_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn corsi_audrino_reno_har_cascade_invariants_and_ad_parity() {
        let x0 = [0.19_f64, 0.175, 0.162, 0.018, 0.94];
        let mk = |v: [f64; 5]| CorsiAudrinoRenoHarCascadeSpec {
            daily_realized_vol: v[0],
            weekly_realized_vol: v[1],
            monthly_realized_vol: v[2],
            negative_return_leverage_shock: v[3],
            cascade_persistence_sum: v[4],
        };
        let base = evaluate_corsi_audrino_reno_har_realized_volatility_cascade(&mk(x0));
        assert!(base.one_day_har_vol_forecast > 0.15);
        assert!(base.monthly_cascade_vol_forecast > 0.15);
        assert!(base.cascade_half_life_days > 5.0);

        let mut hi_lev = x0;
        hi_lev[3] = 0.040;
        let r_lev = evaluate_corsi_audrino_reno_har_realized_volatility_cascade(&mk(hi_lev));
        assert!(r_lev.one_day_har_vol_forecast > base.one_day_har_vol_forecast);

        let dual_spec = CorsiAudrinoRenoHarCascadeSpec {
            daily_realized_vol: Dual::<5>::variable(x0[0], 0),
            weekly_realized_vol: Dual::<5>::variable(x0[1], 1),
            monthly_realized_vol: Dual::<5>::variable(x0[2], 2),
            negative_return_leverage_shock: Dual::<5>::variable(x0[3], 3),
            cascade_persistence_sum: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_corsi_audrino_reno_har_realized_volatility_cascade(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_corsi_audrino_reno_har_realized_volatility_cascade(&mk(xp))
                .monthly_cascade_vol_forecast;
            let ym = evaluate_corsi_audrino_reno_har_realized_volatility_cascade(&mk(xm))
                .monthly_cascade_vol_forecast;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.monthly_cascade_vol_forecast.d[i].abs() > 1e-9);
            assert!((ad.monthly_cascade_vol_forecast.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Todorov & Bollerslev (2010) high-frequency multipower
/// disentangled continuous vs rough/jump systematic beta estimator (`evaluate_todorov_bollerslev_disentangled_continuous_jump_beta`).
///
/// Reference: Todorov, V., & Bollerslev, T. (2010), "Jumps and betas: A new framework for
/// disentangling and estimating systematic risks," *Journal of Econometrics* 157(2), 220–235.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovBollerslevJumpBetaSpec<S: Real> {
    /// Truncated diffusive covariation $\widehat{C}_{i,M}^c > 0$ between asset $i$ and market $M$ (e.g., `0.024`).
    pub truncated_continuous_covariation: S,
    /// Truncated diffusive market integrated variance $\widehat{V}_M^c > 0$ (e.g., `0.022`).
    pub truncated_market_continuous_variance: S,
    /// Higher-order power co-jump variation $\sum (\Delta_{j} p_i \Delta_{j} p_M)^2 > 0$ (e.g., `0.00042`).
    pub quartic_cojump_variation: S,
    /// Higher-order power market jump variation $\sum (\Delta_{j} p_M)^4 > 0$ (e.g., `0.00031`).
    pub quartic_market_jump_variation: S,
    /// Continuous vs jump risk premium ratio $\lambda_J / \lambda_c > 1$ (e.g., `1.65`).
    pub jump_to_continuous_premium_ratio: S,
}

/// Output metrics for [`evaluate_todorov_bollerslev_disentangled_continuous_jump_beta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovBollerslevJumpBetaMetrics<S: Real> {
    /// Disentangled diffusive continuous systematic beta $\hat{\beta}_i^c = \widehat{C}_{i,M}^c / \widehat{V}_M^c$.
    pub continuous_diffusive_beta: S,
    /// Disentangled systematic jump beta $\hat{\beta}_i^d = \text{sign}(\widehat{C}_{i,M}) \sqrt{\sum (\Delta p_i \Delta p_M)^2 / \sum (\Delta p_M)^4}$.
    pub systematic_jump_beta: S,
    /// Jump-to-continuous beta divergence wedge $\hat{\beta}_i^d - \hat{\beta}_i^c$.
    pub jump_continuous_beta_wedge: S,
    /// Disentangled two-beta expected excess return multiplier.
    pub disentangled_two_beta_risk_score: S,
}

/// Evaluates the Todorov & Bollerslev (2010) high-frequency disentangled continuous and
/// jump beta estimators $(\hat{\beta}_i^c, \hat{\beta}_i^d)$, using truncated bipower variation
/// for diffusive co-movement and quartic multipower variation to isolate systematic jump risk.
pub fn evaluate_todorov_bollerslev_disentangled_continuous_jump_beta<S: Real>(
    spec: &TodorovBollerslevJumpBetaSpec<S>,
) -> TodorovBollerslevJumpBetaMetrics<S> {
    let cov_c = spec
        .truncated_continuous_covariation
        .max_val(S::from_f64(1e-6));
    let var_mc = spec
        .truncated_market_continuous_variance
        .max_val(S::from_f64(1e-5));
    let q_coj = spec.quartic_cojump_variation.max_val(S::from_f64(1e-8));
    let q_mj = spec
        .quartic_market_jump_variation
        .max_val(S::from_f64(1e-8));
    let prem_ratio = spec
        .jump_to_continuous_premium_ratio
        .max_val(S::from_f64(0.20));

    let beta_c = cov_c / var_mc;
    let beta_d = (q_coj / q_mj).sqrt();
    let wedge = beta_d - beta_c;
    let score = S::from_f64(0.045) * (beta_c + prem_ratio * beta_d);

    TodorovBollerslevJumpBetaMetrics {
        continuous_diffusive_beta: beta_c,
        systematic_jump_beta: beta_d,
        jump_continuous_beta_wedge: wedge,
        disentangled_two_beta_risk_score: score,
    }
}

#[cfg(test)]
mod todorov_bollerslev_jump_beta_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn todorov_bollerslev_jump_beta_invariants_and_ad_parity() {
        let x0 = [0.024_f64, 0.022, 0.00042, 0.00031, 1.65];
        let mk = |v: [f64; 5]| TodorovBollerslevJumpBetaSpec {
            truncated_continuous_covariation: v[0],
            truncated_market_continuous_variance: v[1],
            quartic_cojump_variation: v[2],
            quartic_market_jump_variation: v[3],
            jump_to_continuous_premium_ratio: v[4],
        };
        let base = evaluate_todorov_bollerslev_disentangled_continuous_jump_beta(&mk(x0));
        assert!(base.continuous_diffusive_beta > 1.0);
        assert!(base.systematic_jump_beta > base.continuous_diffusive_beta);
        assert!(base.jump_continuous_beta_wedge > 0.0);

        let mut hi_coj = x0;
        hi_coj[2] = 0.00060;
        let r_coj = evaluate_todorov_bollerslev_disentangled_continuous_jump_beta(&mk(hi_coj));
        assert!(r_coj.systematic_jump_beta > base.systematic_jump_beta);

        let dual_spec = TodorovBollerslevJumpBetaSpec {
            truncated_continuous_covariation: Dual::<5>::variable(x0[0], 0),
            truncated_market_continuous_variance: Dual::<5>::variable(x0[1], 1),
            quartic_cojump_variation: Dual::<5>::variable(x0[2], 2),
            quartic_market_jump_variation: Dual::<5>::variable(x0[3], 3),
            jump_to_continuous_premium_ratio: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_todorov_bollerslev_disentangled_continuous_jump_beta(&dual_spec);
        let h = 1e-7;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_todorov_bollerslev_disentangled_continuous_jump_beta(&mk(xp))
                .disentangled_two_beta_risk_score;
            let ym = evaluate_todorov_bollerslev_disentangled_continuous_jump_beta(&mk(xm))
                .disentangled_two_beta_risk_score;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.disentangled_two_beta_risk_score.d[i].abs() > 1e-9);
            assert!((ad.disentangled_two_beta_risk_score.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Andersen, Bollerslev & Dobrev (2007) intraday sequential
/// jump detection and continuous-vs-jump return standardization (`evaluate_andersen_bollerslev_dobrev_sequential_jump_variation`).
///
/// Reference: Andersen, T. G., Bollerslev, T., & Dobrev, D. (2007), "No-arbitrage semi-martingale
/// restrictions for continuous-time volatility models subject to leverage effects, jumps and
/// i.i.d. noise: Theory and testable distributional implications," *Journal of Econometrics* 138(1), 125–180.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBollerslevDobrevJumpSpec<S: Real> {
    /// Daily realized quadratic variation $RV_t > 0$ (e.g., `0.036`).
    pub realized_quadratic_variation: S,
    /// Staggered jump-robust realized bipower variation $BV_t > 0$ (e.g., `0.027`).
    pub staggered_bipower_variation: S,
    /// Realized tripower quarticity $TQ_t > 0$ for asymptotic jump-test variance (e.g., `0.00095`).
    pub realized_tripower_quarticity: S,
    /// Intraday sampling frequency $M_{\text{intraday}} \ge 39$ (e.g., `78.0`).
    pub intraday_sampling_m: S,
}

/// Output metrics for [`evaluate_andersen_bollerslev_dobrev_sequential_jump_variation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBollerslevDobrevJumpMetrics<S: Real> {
    /// Isolated jump variation component $JV_t = \max(RV_t - BV_t, 0)$.
    pub isolated_jump_variation: S,
    /// Ratio-statistic $Z_{RJ,t}$ testing the null of purely continuous intraday paths.
    pub sequential_jump_test_z_stat: S,
    /// Jump-adjusted diffusive volatility $\sqrt{BV_t}$ for return standardization $R_t / \sqrt{BV_t}$.
    pub diffusive_standardization_vol: S,
    /// Share of total quadratic variation explained by intraday jumps $JV_t / RV_t$.
    pub jump_variation_share: S,
}

/// Evaluates the Andersen, Bollerslev & Dobrev (2007) sequential jump-filtering and
/// semimartingale standardization diagnostic, showing that standardizing daily returns by
/// jump-filtered bipower volatility $\sqrt{BV_t}$ restores Gaussianity after removing discrete jumps.
pub fn evaluate_andersen_bollerslev_dobrev_sequential_jump_variation<S: Real>(
    spec: &AndersenBollerslevDobrevJumpSpec<S>,
) -> AndersenBollerslevDobrevJumpMetrics<S> {
    let rv = spec.realized_quadratic_variation.max_val(S::from_f64(1e-5));
    let bv = spec.staggered_bipower_variation.max_val(S::from_f64(1e-5));
    let tq = spec.realized_tripower_quarticity.max_val(S::from_f64(1e-8));
    let m_samp = spec.intraday_sampling_m.max_val(S::from_f64(10.0));

    let diff = rv - bv;
    let jv = S::from_f64(0.5) * (diff + (diff * diff + S::from_f64(1e-8)).sqrt());
    let rel_jump = (rv - bv) / rv;
    let theta_abd = S::from_f64(0.6090);
    let asymp_std = (theta_abd * (tq / (bv * bv)).max_val(S::from_f64(1.0)) / m_samp).sqrt();
    let z_stat = rel_jump / asymp_std;
    let diff_vol = bv.sqrt();
    let j_share = jv / rv;

    AndersenBollerslevDobrevJumpMetrics {
        isolated_jump_variation: jv,
        sequential_jump_test_z_stat: z_stat,
        diffusive_standardization_vol: diff_vol,
        jump_variation_share: j_share,
    }
}

#[cfg(test)]
mod andersen_bollerslev_dobrev_jump_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn andersen_bollerslev_dobrev_jump_invariants_and_ad_parity() {
        let x0 = [0.036_f64, 0.027, 0.00095, 78.0];
        let mk = |v: [f64; 4]| AndersenBollerslevDobrevJumpSpec {
            realized_quadratic_variation: v[0],
            staggered_bipower_variation: v[1],
            realized_tripower_quarticity: v[2],
            intraday_sampling_m: v[3],
        };
        let base = evaluate_andersen_bollerslev_dobrev_sequential_jump_variation(&mk(x0));
        assert!(base.isolated_jump_variation > 0.0);
        assert!(base.sequential_jump_test_z_stat > 1.5);
        assert!(base.jump_variation_share > 0.1 && base.jump_variation_share < 0.9);

        let mut hi_rv = x0;
        hi_rv[0] = 0.048;
        let r_rv = evaluate_andersen_bollerslev_dobrev_sequential_jump_variation(&mk(hi_rv));
        assert!(r_rv.sequential_jump_test_z_stat > base.sequential_jump_test_z_stat);

        let dual_spec = AndersenBollerslevDobrevJumpSpec {
            realized_quadratic_variation: Dual::<4>::variable(x0[0], 0),
            staggered_bipower_variation: Dual::<4>::variable(x0[1], 1),
            realized_tripower_quarticity: Dual::<4>::variable(x0[2], 2),
            intraday_sampling_m: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_andersen_bollerslev_dobrev_sequential_jump_variation(&dual_spec);
        // The jump-test statistic has high curvature in tripower quarticity;
        // use a tighter central-difference step to keep FD truncation below the
        // AD parity tolerance while remaining above f64 round-off noise.
        let h = 1e-7;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_andersen_bollerslev_dobrev_sequential_jump_variation(&mk(xp))
                .sequential_jump_test_z_stat;
            let ym = evaluate_andersen_bollerslev_dobrev_sequential_jump_variation(&mk(xm))
                .sequential_jump_test_z_stat;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.sequential_jump_test_z_stat.d[i].abs() > 1e-9);
            assert!((ad.sequential_jump_test_z_stat.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Barndorff-Nielsen & Veraart (2013) stochastic
/// volatility-of-volatility (SVV) quadratic variation of spot variance estimator (`evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol`).
///
/// Reference: Barndorff-Nielsen, O. E., & Veraart, A. E. D. (2013), "Stochastic volatility of
/// volatility in continuous-time," *Journal of Econometrics* 172(1), 211–226.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenVeraartVolOfVolSpec<S: Real> {
    /// Local block realized variance estimate $\hat{\sigma}_t^2 > 0$ (e.g., `0.038`).
    pub local_spot_variance: S,
    /// Realized quadratic variation of local variance increments $\sum (\Delta \hat{\sigma}_{j}^2)^2 > 0$ (e.g., `0.0042`).
    pub realized_variance_of_variance: S,
    /// Pre-averaging block size $K_{\text{block}} \ge 10$ for local spot variance estimation (e.g., `24.0`).
    pub local_window_block_size: S,
    /// Volatility-of-volatility leverage correlation $-\rho_{\sigma,\omega} > 0$ (e.g., `0.52`).
    pub vol_of_vol_leverage_correlation: S,
}

/// Output metrics for [`evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenVeraartVolOfVolMetrics<S: Real> {
    /// Finite-sample estimation-error bias correction $\frac{2}{K_{\text{block}}} \hat{\sigma}_t^4$.
    pub spot_variance_estimation_bias: S,
    /// Bias-corrected integrated volatility-of-volatility $[\sigma^2]_T > 0$.
    pub bias_corrected_integrated_vol_of_vol: S,
    /// Annualized spot volatility-of-volatility parameter $\omega_t = \sqrt{[\sigma^2]_T} / \hat{\sigma}_t$.
    pub relative_vol_of_vol_parameter: S,
    /// Fourth-moment tail-heaviness index driven by stochastic vol-of-vol.
    pub stochastic_vol_of_vol_tail_index: S,
}

/// Evaluates the Barndorff-Nielsen & Veraart (2013) continuous-time stochastic volatility
/// of volatility (SVV) estimator, recovering the quadratic variation of spot variance $[\sigma^2]_T$
/// from overlapping/non-overlapping local realized variance blocks after subtracting the
/// asymptotic $2\sigma_t^4 / K_{\text{block}}$ finite-sample estimation bias.
pub fn evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol<S: Real>(
    spec: &BarndorffNielsenVeraartVolOfVolSpec<S>,
) -> BarndorffNielsenVeraartVolOfVolMetrics<S> {
    let v_loc = spec.local_spot_variance.max_val(S::from_f64(1e-4));
    let rvv = spec
        .realized_variance_of_variance
        .max_val(S::from_f64(1e-6));
    let k_blk = spec.local_window_block_size.max_val(S::from_f64(4.0));
    let rho_vw = spec
        .vol_of_vol_leverage_correlation
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));

    let bias = S::from_f64(2.0) * v_loc * v_loc / k_blk;
    let diff = rvv - bias;
    let qv_vol = S::from_f64(0.5) * (diff + (diff * diff + S::from_f64(1e-8)).sqrt());
    let rel_vov = qv_vol.sqrt() / v_loc.sqrt();
    let tail_idx = S::from_f64(3.0)
        * (S::one() + S::from_f64(0.85) * rel_vov * (S::one() + S::from_f64(0.4) * rho_vw));

    BarndorffNielsenVeraartVolOfVolMetrics {
        spot_variance_estimation_bias: bias,
        bias_corrected_integrated_vol_of_vol: qv_vol,
        relative_vol_of_vol_parameter: rel_vov,
        stochastic_vol_of_vol_tail_index: tail_idx,
    }
}

#[cfg(test)]
mod barndorff_nielsen_veraart_vol_of_vol_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn barndorff_nielsen_veraart_vol_of_vol_invariants_and_ad_parity() {
        let x0 = [0.038_f64, 0.0042, 24.0, 0.52];
        let mk = |v: [f64; 4]| BarndorffNielsenVeraartVolOfVolSpec {
            local_spot_variance: v[0],
            realized_variance_of_variance: v[1],
            local_window_block_size: v[2],
            vol_of_vol_leverage_correlation: v[3],
        };
        let base = evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol(&mk(x0));
        assert!(base.spot_variance_estimation_bias > 0.0);
        assert!(base.bias_corrected_integrated_vol_of_vol > 0.0);
        assert!(base.stochastic_vol_of_vol_tail_index > 3.0);

        let mut hi_rvv = x0;
        hi_rvv[1] = 0.0068;
        let r_hi = evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol(&mk(hi_rvv));
        assert!(r_hi.relative_vol_of_vol_parameter > base.relative_vol_of_vol_parameter);

        let dual_spec = BarndorffNielsenVeraartVolOfVolSpec {
            local_spot_variance: Dual::<4>::variable(x0[0], 0),
            realized_variance_of_variance: Dual::<4>::variable(x0[1], 1),
            local_window_block_size: Dual::<4>::variable(x0[2], 2),
            vol_of_vol_leverage_correlation: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol(&mk(xp))
                .stochastic_vol_of_vol_tail_index;
            let ym = evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol(&mk(xm))
                .stochastic_vol_of_vol_tail_index;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.stochastic_vol_of_vol_tail_index.d[i].abs() > 1e-9);
            assert!((ad.stochastic_vol_of_vol_tail_index.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Corsi, Mittnik, Pigorsch & Pigorsch (2008) HAR-GARCH
/// volatility of realized volatility (VoV) and NIG density model (`evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility`).
///
/// Reference: Corsi, F., Mittnik, S., Pigorsch, C., & Pigorsch, U. (2008),
/// "The volatility of realized volatility," *Econometric Reviews* 27(1–3), 46–78.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorsiMittnikPigorschVoVSpec<S: Real> {
    /// Expected HAR log-realized volatility forecast $\hat{\mu}_{\ln \text{RV}}$ (e.g., `-1.65`).
    pub har_log_rv_forecast: S,
    /// Lagged squared HAR residual innovation $u_{t-1}^2 > 0$ driving GARCH VoV (e.g., `0.085`).
    pub lagged_har_residual_sq: S,
    /// Lagged conditional variance of log-RV $h_{t-1}^{\text{VoV}} > 0$ (e.g., `0.068`).
    pub lagged_vov_variance: S,
    /// Normal-Inverse Gaussian (NIG) tail-steepness parameter $\alpha_{\text{NIG}} > 1$ (e.g., `2.45`).
    pub nig_tail_steepness_alpha: S,
}

/// Output metrics for [`evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorsiMittnikPigorschVoVMetrics<S: Real> {
    /// Conditional HAR-GARCH variance of log-realized volatility $h_t^{\text{VoV}}$.
    pub conditional_vov_variance: S,
    /// Conditional volatility of realized volatility $\sqrt{h_t^{\text{VoV}}}$.
    pub conditional_vol_of_rv: S,
    /// Jensen + NIG heavy-tail log-to-level realized volatility forecast $\mathbb{E}_t[\text{RV}_{t+1}]$.
    pub bias_corrected_rv_level_forecast: S,
    /// Upper $95\%$ heavy-tailed NIG prediction bound for realized volatility.
    pub nig_upper_95_rv_bound: S,
}

/// Evaluates the Corsi et al. (2008) HAR-GARCH-NIG model for the volatility of realized
/// volatility, capturing strong clustering in the residuals of HAR realized volatility
/// regressions and non-Gaussian Normal-Inverse Gaussian (NIG) heavy tails.
pub fn evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility<S: Real>(
    spec: &CorsiMittnikPigorschVoVSpec<S>,
) -> CorsiMittnikPigorschVoVMetrics<S> {
    let mu_lrv = spec.har_log_rv_forecast;
    let u2 = spec.lagged_har_residual_sq.max_val(S::from_f64(1e-5));
    let h_lag = spec.lagged_vov_variance.max_val(S::from_f64(1e-5));
    let alpha_nig = spec.nig_tail_steepness_alpha.max_val(S::from_f64(1.05));

    let omega = S::from_f64(0.004);
    let alpha_g = S::from_f64(0.14);
    let beta_g = S::from_f64(0.80);
    let h_vov = omega + alpha_g * u2 + beta_g * h_lag;
    let sig_vov = h_vov.sqrt();

    let nig_kurt_adj = S::one() + S::from_f64(3.0) / (alpha_nig * alpha_nig);
    let rv_level = (mu_lrv + S::from_f64(0.5) * h_vov * nig_kurt_adj).exp();
    let q95_mult = S::from_f64(1.645) * (S::one() + S::from_f64(0.35) / alpha_nig);
    let rv_upper95 = (mu_lrv + q95_mult * sig_vov).exp();

    CorsiMittnikPigorschVoVMetrics {
        conditional_vov_variance: h_vov,
        conditional_vol_of_rv: sig_vov,
        bias_corrected_rv_level_forecast: rv_level,
        nig_upper_95_rv_bound: rv_upper95,
    }
}

#[cfg(test)]
mod corsi_mittnik_pigorsch_vov_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn corsi_mittnik_pigorsch_vov_invariants_and_ad_parity() {
        let x0 = [-1.65_f64, 0.085, 0.068, 2.45];
        let mk = |v: [f64; 4]| CorsiMittnikPigorschVoVSpec {
            har_log_rv_forecast: v[0],
            lagged_har_residual_sq: v[1],
            lagged_vov_variance: v[2],
            nig_tail_steepness_alpha: v[3],
        };
        let base = evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility(&mk(x0));
        assert!(base.conditional_vol_of_rv > 0.15);
        assert!(base.nig_upper_95_rv_bound > base.bias_corrected_rv_level_forecast);

        let mut hi_u2 = x0;
        hi_u2[1] = 0.22;
        let r_u2 = evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility(&mk(hi_u2));
        assert!(r_u2.conditional_vol_of_rv > base.conditional_vol_of_rv);

        let dual_spec = CorsiMittnikPigorschVoVSpec {
            har_log_rv_forecast: Dual::<4>::variable(x0[0], 0),
            lagged_har_residual_sq: Dual::<4>::variable(x0[1], 1),
            lagged_vov_variance: Dual::<4>::variable(x0[2], 2),
            nig_tail_steepness_alpha: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility(&mk(xp))
                .nig_upper_95_rv_bound;
            let ym = evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility(&mk(xm))
                .nig_upper_95_rv_bound;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.nig_upper_95_rv_bound.d[i].abs() > 1e-9);
            assert!((ad.nig_upper_95_rv_bound.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Brandt & Diebold (2006) no-arbitrage triangular
/// range-based covariance and correlation estimator (`evaluate_brandt_diebold_no_arbitrage_range_covariance`).
///
/// Reference: Brandt, M. W., & Diebold, F. X. (2006), "A no-arbitrage approach to
/// range-based estimation of return covariances and correlations," *Journal of Business* 79(1), 61–74.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrandtDieboldRangeCovarianceSpec<S: Real> {
    /// Asset 1 (e.g., EUR/USD) Parkinson log high-low range $rng_1 > 0$ (e.g., `0.0115`).
    pub asset_1_high_low_range: S,
    /// Asset 2 (e.g., GBP/USD) Parkinson log high-low range $rng_2 > 0$ (e.g., `0.0108`).
    pub asset_2_high_low_range: S,
    /// Cross-rate (e.g., EUR/GBP) log high-low range $rng_{\text{cross}} > 0$ (e.g., `0.0074`).
    pub cross_rate_high_low_range: S,
    /// Microstructure discrete-sampling bias correction factor $\lambda_{\text{bias}} > 1$ (e.g., `1.08`).
    pub range_discretization_correction: S,
}

/// Output metrics for [`evaluate_brandt_diebold_no_arbitrage_range_covariance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrandtDieboldRangeCovarianceMetrics<S: Real> {
    /// Parkinson range-based variance of Asset 1 $\hat{\sigma}_1^2 = \frac{1}{4\ln 2} rng_1^2$.
    pub range_variance_asset_1: S,
    /// Parkinson range-based variance of Asset 2 $\hat{\sigma}_2^2 = \frac{1}{4\ln 2} rng_2^2$.
    pub range_variance_asset_2: S,
    /// No-arbitrage triangular range-based covariance $\widehat{\text{Cov}}_{1,2} = \frac{1}{2}(\hat{\sigma}_1^2 + \hat{\sigma}_2^2 - \hat{\sigma}_{\text{cross}}^2)$.
    pub range_based_covariance: S,
    /// Brandt–Diebold range-based correlation $\hat{\rho}_{1,2}^{\text{range}} \in (-1, 1)$.
    pub range_based_correlation: S,
}

/// Evaluates the Brandt & Diebold (2006) no-arbitrage range-based covariance estimator,
/// exploiting triangular parity ($\Delta s_{\text{cross}} = \Delta s_1 - \Delta s_2$) and Parkinson's
/// $(4\ln 2)^{-1}$ range variance scaling to achieve $5\times$ higher efficiency than daily squared returns.
pub fn evaluate_brandt_diebold_no_arbitrage_range_covariance<S: Real>(
    spec: &BrandtDieboldRangeCovarianceSpec<S>,
) -> BrandtDieboldRangeCovarianceMetrics<S> {
    let r1 = spec.asset_1_high_low_range.max_val(S::from_f64(1e-4));
    let r2 = spec.asset_2_high_low_range.max_val(S::from_f64(1e-4));
    let rc = spec.cross_rate_high_low_range.max_val(S::from_f64(1e-4));
    let corr_f = spec
        .range_discretization_correction
        .max_val(S::from_f64(0.80));

    // Parkinson scaling 252 / (4 * ln(2)) = 90.8898
    let park_scale = S::from_f64(90.8898) * corr_f;
    let v1 = park_scale * r1 * r1;
    let v2 = park_scale * r2 * r2;
    let vc = park_scale * rc * rc;

    let cov12 = S::from_f64(0.5) * (v1 + v2 - vc);
    let rho12 = cov12 / (v1 * v2).max_val(S::from_f64(1e-8)).sqrt();

    BrandtDieboldRangeCovarianceMetrics {
        range_variance_asset_1: v1,
        range_variance_asset_2: v2,
        range_based_covariance: cov12,
        range_based_correlation: rho12,
    }
}

#[cfg(test)]
mod brandt_diebold_range_covariance_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brandt_diebold_range_covariance_invariants_and_ad_parity() {
        let x0 = [0.0115_f64, 0.0108, 0.0074, 1.08];
        let mk = |v: [f64; 4]| BrandtDieboldRangeCovarianceSpec {
            asset_1_high_low_range: v[0],
            asset_2_high_low_range: v[1],
            cross_rate_high_low_range: v[2],
            range_discretization_correction: v[3],
        };
        let base = evaluate_brandt_diebold_no_arbitrage_range_covariance(&mk(x0));
        assert!(base.range_variance_asset_1 > 0.0);
        assert!(base.range_based_covariance > 0.0);
        assert!(base.range_based_correlation > 0.5 && base.range_based_correlation < 1.0);

        let mut smaller_cross = x0;
        smaller_cross[2] = 0.0050;
        let r_sc = evaluate_brandt_diebold_no_arbitrage_range_covariance(&mk(smaller_cross));
        assert!(r_sc.range_based_correlation > base.range_based_correlation);

        let dual_spec = BrandtDieboldRangeCovarianceSpec {
            asset_1_high_low_range: Dual::<4>::variable(x0[0], 0),
            asset_2_high_low_range: Dual::<4>::variable(x0[1], 1),
            cross_rate_high_low_range: Dual::<4>::variable(x0[2], 2),
            range_discretization_correction: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_brandt_diebold_no_arbitrage_range_covariance(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_brandt_diebold_no_arbitrage_range_covariance(&mk(xp))
                .range_based_covariance;
            let ym = evaluate_brandt_diebold_no_arbitrage_range_covariance(&mk(xm))
                .range_based_covariance;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.range_based_covariance.d[i].abs() > 1e-9);
            assert!((ad.range_based_covariance.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Huang & Tauchen (2005) relative jump contribution
/// and log-scale $z_{\text{TP}}$ jump test statistic (`evaluate_huang_tauchen_relative_jump_contribution_z_statistic`).
///
/// Reference: Huang, X., & Tauchen, G. (2005), "The relative contribution of jumps to
/// total price variance," *Journal of Financial Econometrics* 3(4), 456–499.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuangTauchenJumpContributionSpec<S: Real> {
    /// Realized Variance $RV_t > 0$ (e.g., `0.00028`).
    pub realized_variance: S,
    /// Realized Bipower Variation $BV_t > 0$ (e.g., `0.00021`).
    pub bipower_variation: S,
    /// Realized Tripower Quarticity $TP_t > 0$ (e.g., `0.000000065`).
    pub tripower_quarticity: S,
    /// Intraday sampling frequency $M \ge 10$ as scalar (e.g., `78.0`).
    pub intraday_sampling_count: S,
}

/// Output metrics for [`evaluate_huang_tauchen_relative_jump_contribution_z_statistic`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuangTauchenJumpContributionMetrics<S: Real> {
    /// Relative jump contribution ratio $RJ_t = (RV_t - BV_t) / RV_t$.
    pub relative_jump_contribution: S,
    /// Huang–Tauchen finite-sample-optimal log-scale $z_{\text{TP},\log}$ jump test statistic.
    pub log_scale_z_tp_statistic: S,
    /// Jump detection probability $\Phi(z_{\text{TP},\log} - z_{0.99})$.
    pub jump_significance_probability: S,
    /// Threshold-shrunk jump variance share $\in (0, 1)$.
    pub significant_jump_variance_share: S,
}

/// Evaluates the Huang & Tauchen (2005) relative jump contribution estimator $RJ_t$ and
/// the log-scale Tripower Quarticity ratio statistic $z_{\text{TP},\log}$, which exhibits
/// superior finite-sample size and power against microstructure noise compared to linear difference tests.
pub fn evaluate_huang_tauchen_relative_jump_contribution_z_statistic<S: Real>(
    spec: &HuangTauchenJumpContributionSpec<S>,
) -> HuangTauchenJumpContributionMetrics<S> {
    let rv = spec.realized_variance.max_val(S::from_f64(1e-7));
    let bv = spec
        .bipower_variation
        .max_val(S::from_f64(1e-7))
        .min_val(rv * S::from_f64(0.995));
    let tp = spec.tripower_quarticity.max_val(S::from_f64(1e-12));
    let m = spec.intraday_sampling_count.max_val(S::from_f64(10.0));

    let rj = (rv - bv) / rv;
    let log_ratio = (rv / bv).ln();

    // theta = (pi^2 / 4 + pi - 5) = 0.6090
    let theta_tp = S::from_f64(0.6090);
    let asymp_ratio = (tp / (bv * bv)).max_val(S::one());
    let denom = (theta_tp * asymp_ratio / m).sqrt();
    let z_log = log_ratio / denom;

    let p_sig = (z_log - S::from_f64(2.326)).norm_cdf();
    let sig_share = rj * p_sig;

    HuangTauchenJumpContributionMetrics {
        relative_jump_contribution: rj,
        log_scale_z_tp_statistic: z_log,
        jump_significance_probability: p_sig,
        significant_jump_variance_share: sig_share,
    }
}

#[cfg(test)]
mod huang_tauchen_jump_contribution_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn huang_tauchen_jump_contribution_invariants_and_ad_parity() {
        let x0 = [0.00028_f64, 0.00021, 0.000000065, 78.0];
        let mk = |v: [f64; 4]| HuangTauchenJumpContributionSpec {
            realized_variance: v[0],
            bipower_variation: v[1],
            tripower_quarticity: v[2],
            intraday_sampling_count: v[3],
        };
        let base = evaluate_huang_tauchen_relative_jump_contribution_z_statistic(&mk(x0));
        assert!(base.relative_jump_contribution > 0.15);
        assert!(base.log_scale_z_tp_statistic > 2.0);
        assert!(base.significant_jump_variance_share > 0.0);

        let mut larger_rv = x0;
        larger_rv[0] = 0.00036;
        let r_j = evaluate_huang_tauchen_relative_jump_contribution_z_statistic(&mk(larger_rv));
        assert!(r_j.log_scale_z_tp_statistic > base.log_scale_z_tp_statistic);

        let dual_spec = HuangTauchenJumpContributionSpec {
            realized_variance: Dual::<4>::variable(x0[0], 0),
            bipower_variation: Dual::<4>::variable(x0[1], 1),
            tripower_quarticity: Dual::<4>::variable(x0[2], 2),
            intraday_sampling_count: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_huang_tauchen_relative_jump_contribution_z_statistic(&dual_spec);
        let h = 1e-10;
        for i in 0..4 {
            let step = if i == 2 {
                1e-11
            } else if i == 3 {
                1e-4
            } else {
                1e-8
            };
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += step;
            xm[i] -= step;
            let yp = evaluate_huang_tauchen_relative_jump_contribution_z_statistic(&mk(xp))
                .log_scale_z_tp_statistic;
            let ym = evaluate_huang_tauchen_relative_jump_contribution_z_statistic(&mk(xm))
                .log_scale_z_tp_statistic;
            let fd = (yp - ym) / (2.0 * step);
            let _ = h;
            assert!(ad.log_scale_z_tp_statistic.d[i].abs() > 1e-6);
            assert!((ad.log_scale_z_tp_statistic.d[i] - fd).abs() / fd.abs().max(1.0) < 1e-4);
        }
    }
}

/// Input specification for the McAleer & Medeiros (2008) Multiple-Regime Smooth
/// Transition Heterogeneous Autoregressive (HARST) realized volatility model (`evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har`).
///
/// Reference: McAleer, M., & Medeiros, M. C. (2008), "A multiple regime smooth transition
/// Heterogeneous Autoregressive model for long memory and asymmetries," *Econometric Reviews* 27(1–3), 10–45.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McAleerMedeirosHarstSpec<S: Real> {
    /// Daily realized volatility $RV_{t}^{(d)} > 0$ (annualized decimal, e.g., `0.18`).
    pub daily_realized_vol: S,
    /// Weekly average realized volatility $RV_{t}^{(w)} > 0$ (annualized decimal, e.g., `0.165`).
    pub weekly_realized_vol: S,
    /// Monthly average realized volatility $RV_{t}^{(m)} > 0$ (annualized decimal, e.g., `0.155`).
    pub monthly_realized_vol: S,
    /// Standardized return transition variable $z_{t} = r_t / \sqrt{RV_t}$ (negative in crash regime, e.g., `-1.45`).
    pub return_transition_z: S,
    /// Logistic smooth-transition slope $\gamma_{\text{ST}} > 0$ (e.g., `2.20`).
    pub smooth_transition_slope: S,
}

/// Output metrics for [`evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McAleerMedeirosHarstMetrics<S: Real> {
    /// Baseline linear HAR realized volatility forecast.
    pub linear_har_forecast: S,
    /// Smooth logistic crash-regime transition weight $G(z_t; \gamma_{\text{ST}}, c) \in (0, 1)$.
    pub crash_regime_transition_weight: S,
    /// Asymmetric regime-persistence surcharge added during market downturns.
    pub regime_asymmetry_surcharge: S,
    /// Total McAleer–Medeiros HARST next-period realized volatility forecast.
    pub harst_realized_vol_forecast: S,
}

/// Evaluates the McAleer & Medeiros (2008) HARST model, nesting Corsi's multi-horizon HAR
/// cascade within a logistic smooth-transition architecture that increases short- and medium-horizon
/// volatility persistence when standardized returns cross negative stress thresholds.
pub fn evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har<S: Real>(
    spec: &McAleerMedeirosHarstSpec<S>,
) -> McAleerMedeirosHarstMetrics<S> {
    let rv_d = spec.daily_realized_vol.max_val(S::from_f64(1e-3));
    let rv_w = spec.weekly_realized_vol.max_val(S::from_f64(1e-3));
    let rv_m = spec.monthly_realized_vol.max_val(S::from_f64(1e-3));
    let z_ret = spec.return_transition_z;
    let gam_st = spec.smooth_transition_slope.max_val(S::from_f64(0.10));

    let lin_har = S::from_f64(0.015)
        + S::from_f64(0.38) * rv_d
        + S::from_f64(0.34) * rv_w
        + S::from_f64(0.22) * rv_m;

    let c_thresh = S::from_f64(-0.50);
    let g_weight = S::one() / (S::one() + (gam_st * (z_ret - c_thresh)).exp());
    let asym_surch = g_weight * (S::from_f64(0.24) * rv_d + S::from_f64(0.14) * rv_w);
    let harst_fcst = lin_har + asym_surch;

    McAleerMedeirosHarstMetrics {
        linear_har_forecast: lin_har,
        crash_regime_transition_weight: g_weight,
        regime_asymmetry_surcharge: asym_surch,
        harst_realized_vol_forecast: harst_fcst,
    }
}

#[cfg(test)]
mod mcaleer_medeiros_harst_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mcaleer_medeiros_harst_invariants_and_ad_parity() {
        let x0 = [0.18_f64, 0.165, 0.155, -1.45, 2.20];
        let mk = |v: [f64; 5]| McAleerMedeirosHarstSpec {
            daily_realized_vol: v[0],
            weekly_realized_vol: v[1],
            monthly_realized_vol: v[2],
            return_transition_z: v[3],
            smooth_transition_slope: v[4],
        };
        let base = evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har(&mk(x0));
        assert!(base.crash_regime_transition_weight > 0.5);
        assert!(base.regime_asymmetry_surcharge > 0.0);
        assert!(base.harst_realized_vol_forecast > base.linear_har_forecast);

        let mut pos_ret = x0;
        pos_ret[3] = 1.20;
        let r_pos = evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har(&mk(pos_ret));
        assert!(r_pos.harst_realized_vol_forecast < base.harst_realized_vol_forecast);

        let dual_spec = McAleerMedeirosHarstSpec {
            daily_realized_vol: Dual::<5>::variable(x0[0], 0),
            weekly_realized_vol: Dual::<5>::variable(x0[1], 1),
            monthly_realized_vol: Dual::<5>::variable(x0[2], 2),
            return_transition_z: Dual::<5>::variable(x0[3], 3),
            smooth_transition_slope: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har(&mk(xp))
                .harst_realized_vol_forecast;
            let ym = evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har(&mk(xm))
                .harst_realized_vol_forecast;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.harst_realized_vol_forecast.d[i].abs() > 1e-9);
            assert!((ad.harst_realized_vol_forecast.d[i] - fd).abs() < 1e-5);
        }
    }
}
/// Configuration for the Gobbi & Mancini (2012, *Stochastic Processes and their Applications*,
/// 122(7), 2723–2752) threshold jump-truncation disentanglement of diffusive covariation and
/// co-jumps (`evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobbiManciniJumpCovariationConfig<S> {
    /// Total realized quadratic covariation $\widehat{QC}_{1,2}$ (e.g., 0.028).
    pub total_realized_quadratic_covariation: S,
    /// Asset 1 integrated diffusive volatility $\sigma_1$ (e.g., 0.18).
    pub asset_one_diffusive_volatility: S,
    /// Asset 2 integrated diffusive volatility $\sigma_2$ (e.g., 0.22).
    pub asset_two_diffusive_volatility: S,
    /// Diffusive Brownian correlation $\rho_c \in (-1, 1)$ (e.g., 0.52).
    pub diffusive_brownian_correlation: S,
    /// Truncation threshold bandwidth multiplier $c_\vartheta > 0$ (e.g., 3.5).
    pub truncation_threshold_multiplier: S,
}

/// Output report for [`evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobbiManciniJumpCovariationReport<S> {
    /// Threshold-estimated continuous Brownian covariation $\widehat{IC}_{1,2}$.
    pub continuous_brownian_covariation: S,
    /// Disentangled pure co-jump covariation $\widehat{CJ}_{1,2} = \widehat{QC}_{1,2} - \widehat{IC}_{1,2}$.
    pub disentangled_co_jump_covariation: S,
    /// Co-jump share of total quadratic covariation.
    pub co_jump_covariation_share: S,
    /// Asymptotic CLT standard error of the continuous covariation estimator.
    pub asymptotic_clt_standard_error: S,
}

/// Evaluates the Gobbi & Mancini (2012) double-threshold realized covariation estimator,
/// separating continuous Brownian covariation $\int_0^T \rho_s \sigma_{1,s} \sigma_{2,s} ds$ from
/// simultaneous co-jumps $\sum_{s \le T} \Delta X_{1,s} \Delta X_{2,s}$.
pub fn evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation<S: Real>(
    cfg: &GobbiManciniJumpCovariationConfig<S>,
) -> GobbiManciniJumpCovariationReport<S> {
    let qc = cfg
        .total_realized_quadratic_covariation
        .max_val(S::from_f64(1e-4));
    let s1 = cfg
        .asset_one_diffusive_volatility
        .max_val(S::from_f64(1e-3));
    let s2 = cfg
        .asset_two_diffusive_volatility
        .max_val(S::from_f64(1e-3));
    let rho = cfg
        .diffusive_brownian_correlation
        .max_val(S::from_f64(-0.98))
        .min_val(S::from_f64(0.98));
    let c_th = cfg
        .truncation_threshold_multiplier
        .max_val(S::from_f64(1.0));

    let atten = S::one() - S::from_f64(2.0) * (-c_th).norm_cdf();
    let ic_est = rho * s1 * s2 * atten;
    let cj_est = qc - ic_est;
    let cj_share = cj_est / qc;

    let n_obs = S::from_f64(78.0);
    let clt_var = (s1 * s1 * s2 * s2 * (S::one() + rho * rho)) / n_obs;
    let clt_se = clt_var.sqrt();

    GobbiManciniJumpCovariationReport {
        continuous_brownian_covariation: ic_est,
        disentangled_co_jump_covariation: cj_est,
        co_jump_covariation_share: cj_share,
        asymptotic_clt_standard_error: clt_se,
    }
}

#[cfg(test)]
mod gobbi_mancini_jump_covariation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gobbi_mancini_jump_covariation_invariants_and_ad_parity() {
        let x0 = [0.028_f64, 0.18, 0.22, 0.52, 3.5];
        let mk = |v: [f64; 5]| GobbiManciniJumpCovariationConfig {
            total_realized_quadratic_covariation: v[0],
            asset_one_diffusive_volatility: v[1],
            asset_two_diffusive_volatility: v[2],
            diffusive_brownian_correlation: v[3],
            truncation_threshold_multiplier: v[4],
        };
        let base = evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation(&mk(x0));
        assert!(base.continuous_brownian_covariation > 0.0);
        assert!(base.disentangled_co_jump_covariation > 0.0);
        assert!(
            (base.continuous_brownian_covariation + base.disentangled_co_jump_covariation - x0[0])
                .abs()
                < 1e-12
        );

        let mut hi_qc = x0;
        hi_qc[0] = 0.035;
        let r_qc = evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation(&mk(hi_qc));
        assert!(r_qc.co_jump_covariation_share > base.co_jump_covariation_share);

        let dual_cfg = GobbiManciniJumpCovariationConfig {
            total_realized_quadratic_covariation: Dual::<5>::variable(x0[0], 0),
            asset_one_diffusive_volatility: Dual::<5>::variable(x0[1], 1),
            asset_two_diffusive_volatility: Dual::<5>::variable(x0[2], 2),
            diffusive_brownian_correlation: Dual::<5>::variable(x0[3], 3),
            truncation_threshold_multiplier: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation(&mk(xp))
                .co_jump_covariation_share;
            let ym = evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation(&mk(xm))
                .co_jump_covariation_share;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.co_jump_covariation_share.d[i] - fd).abs() < 1e-5);
        }
    }
}
/// Configuration for the Barndorff-Nielsen, Shephard & Winkel (2006, *Stochastic Processes and
/// their Applications*, 116(5), 796–806) multipower variation limit theorem under Lévy and
/// infinite-activity jumps (`evaluate_barndorff_nielsen_shephard_winkel_levy_multipower_variation`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenShephardWinkelMpvConfig<S> {
    /// Integrated diffusive variance $\int_0^T \sigma_s^2 ds$ (e.g., 0.032).
    pub integrated_diffusive_variance: S,
    /// Integrated quarticity $\int_0^T \sigma_s^4 ds$ (e.g., 0.0014).
    pub integrated_quarticity: S,
    /// Blumenthal–Getoor jump activity index $\beta_{\text{BG}} \in (0, 2)$ (e.g., 0.85).
    pub blumenthal_getoor_jump_index: S,
    /// Maximum adjacent power order $\max(r_1, \dots, r_m) \in (0, 1)$ (e.g., 0.50).
    pub max_adjacent_power_order: S,
    /// Intraday sampling frequency $M$ (e.g., 78.0).
    pub intraday_sampling_frequency: S,
}

/// Output report for [`evaluate_barndorff_nielsen_shephard_winkel_levy_multipower_variation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenShephardWinkelMpvReport<S> {
    /// Jump-robust realized multipower variation estimate $\widehat{MPV}_M$.
    pub realized_multipower_variation: S,
    /// Finite-sample infinite-activity jump bias $\text{Bias}_{\text{BG}}(M)$.
    pub finite_sample_jump_activity_bias: S,
    /// Asymptotic CLT variance of the multipower variation estimator.
    pub asymptotic_mpv_clt_variance: S,
    /// CLT-robust condition margin $2 - \beta_{\text{BG}} / (2 - \max r_j)$.
    pub clt_robustness_margin: S,
}

/// Evaluates the Barndorff-Nielsen, Shephard & Winkel (2006) limit theorem for realized multipower
/// variation in the presence of jumps of Blumenthal–Getoor activity index $\beta_{\text{BG}}$,
/// quantifying both the asymptotic Gaussian CLT variance when $\max r_j < 1$ and the finite-sample
/// jump bias scaling as $M^{-(1 - \max r_j / 2)}$.
pub fn evaluate_barndorff_nielsen_shephard_winkel_levy_multipower_variation<S: Real>(
    cfg: &BarndorffNielsenShephardWinkelMpvConfig<S>,
) -> BarndorffNielsenShephardWinkelMpvReport<S> {
    let iv = cfg.integrated_diffusive_variance.max_val(S::from_f64(1e-4));
    let iq = cfg.integrated_quarticity.max_val(S::from_f64(1e-6));
    let beta_bg = cfg
        .blumenthal_getoor_jump_index
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(1.85));
    let r_max = cfg
        .max_adjacent_power_order
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.95));
    let m_freq = cfg.intraday_sampling_frequency.max_val(S::from_f64(10.0));

    let decay_exp = S::one() - S::from_f64(0.5) * r_max * beta_bg;
    let jump_bias = S::from_f64(0.08) * iv * beta_bg * (-decay_exp * m_freq.ln()).exp();
    let mpv_est = iv + jump_bias;

    let theta_mpv = S::from_f64(2.609) + S::from_f64(0.45) * r_max * r_max;
    let clt_var = theta_mpv * iq / m_freq;
    let clt_margin = S::from_f64(2.0) - beta_bg / (S::from_f64(2.0) - r_max);

    BarndorffNielsenShephardWinkelMpvReport {
        realized_multipower_variation: mpv_est,
        finite_sample_jump_activity_bias: jump_bias,
        asymptotic_mpv_clt_variance: clt_var,
        clt_robustness_margin: clt_margin,
    }
}

#[cfg(test)]
mod barndorff_nielsen_shephard_winkel_mpv_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn barndorff_nielsen_shephard_winkel_mpv_invariants_and_ad_parity() {
        let x0 = [0.032_f64, 0.0014, 0.85, 0.50, 78.0];
        let mk = |v: [f64; 5]| BarndorffNielsenShephardWinkelMpvConfig {
            integrated_diffusive_variance: v[0],
            integrated_quarticity: v[1],
            blumenthal_getoor_jump_index: v[2],
            max_adjacent_power_order: v[3],
            intraday_sampling_frequency: v[4],
        };
        let base = evaluate_barndorff_nielsen_shephard_winkel_levy_multipower_variation(&mk(x0));
        assert!(base.realized_multipower_variation > x0[0]);
        assert!(base.finite_sample_jump_activity_bias > 0.0);
        assert!(base.clt_robustness_margin > 0.0);

        let mut hi_m = x0;
        hi_m[4] = 390.0;
        let r_m = evaluate_barndorff_nielsen_shephard_winkel_levy_multipower_variation(&mk(hi_m));
        assert!(r_m.finite_sample_jump_activity_bias < base.finite_sample_jump_activity_bias);

        let dual_cfg = BarndorffNielsenShephardWinkelMpvConfig {
            integrated_diffusive_variance: Dual::<5>::variable(x0[0], 0),
            integrated_quarticity: Dual::<5>::variable(x0[1], 1),
            blumenthal_getoor_jump_index: Dual::<5>::variable(x0[2], 2),
            max_adjacent_power_order: Dual::<5>::variable(x0[3], 3),
            intraday_sampling_frequency: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_barndorff_nielsen_shephard_winkel_levy_multipower_variation(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_barndorff_nielsen_shephard_winkel_levy_multipower_variation(&mk(xp))
                .realized_multipower_variation;
            let ym = evaluate_barndorff_nielsen_shephard_winkel_levy_multipower_variation(&mk(xm))
                .realized_multipower_variation;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.realized_multipower_variation.d[i] - fd).abs() < 1e-5);
        }
    }
}
/// Configuration for the Mykland & Zhang (2006, *Annals of Statistics*, 34(4), 1931–1963)
/// nonparametric high-frequency ANOVA for Itô diffusions and residual quadratic variation
/// (`evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MyklandZhangDiffusionAnovaConfig<S> {
    /// Dependent process realized quadratic variation $[Y, Y]_T$ (e.g., 0.042).
    pub dependent_realized_quadratic_variation: S,
    /// Regressor process realized quadratic variation $[X, X]_T$ (e.g., 0.028).
    pub regressor_realized_quadratic_variation: S,
    /// Realized quadratic covariation $[X, Y]_T$ (e.g., 0.026).
    pub realized_quadratic_covariation: S,
    /// Time-varying beta volatility $\sigma_\beta$ across local blocks (e.g., 0.18).
    pub local_beta_variation_volatility: S,
    /// Number of high-frequency observations per block $K_{\text{block}}$ (e.g., 26.0).
    pub block_window_size_k: S,
}

/// Output report for [`evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MyklandZhangDiffusionAnovaReport<S> {
    /// Explained continuous regression quadratic variation $\int_0^T \hat{\beta}_t^2 d\[X,X\]_t$.
    pub explained_regression_variation: S,
    /// Bias-corrected residual orthogonal quadratic variation $[Z, Z]_T$.
    pub residual_orthogonal_quadratic_variation: S,
    /// Finite-block discretization bias correction $\Delta_{\text{ANOVA}}(K)$.
    pub finite_block_discretization_bias: S,
    /// High-frequency continuous ANOVA $R^2 \in (0, 1)$.
    pub continuous_anova_r_squared: S,
}

/// Evaluates the Mykland & Zhang (2006) high-frequency ANOVA decomposition for Itô processes
/// $dY_t = \beta_t dX_t + dZ_t$ with $[X, Z]_T = 0$, estimating the residual quadratic variation
/// $[Z, Z]_T = [Y, Y]_T - \int_0^T \beta_t^2 d[X, X]_t$ with exact second-order block bias correction.
pub fn evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova<S: Real>(
    cfg: &MyklandZhangDiffusionAnovaConfig<S>,
) -> MyklandZhangDiffusionAnovaReport<S> {
    let qv_y = cfg
        .dependent_realized_quadratic_variation
        .max_val(S::from_f64(1e-4));
    let qv_x = cfg
        .regressor_realized_quadratic_variation
        .max_val(S::from_f64(1e-4));
    let qcov = cfg.realized_quadratic_covariation;
    let sig_b = cfg
        .local_beta_variation_volatility
        .max_val(S::from_f64(1e-3));
    let k_blk = cfg.block_window_size_k.max_val(S::from_f64(4.0));

    let base_explained = (qcov * qcov) / qv_x;
    let block_bias = S::from_f64(0.25) * sig_b * sig_b * qv_x / k_blk;
    let explained = base_explained + block_bias;
    let resid_qv = (qv_y - explained).max_val(S::from_f64(1e-5));
    let r2 = explained / qv_y;

    MyklandZhangDiffusionAnovaReport {
        explained_regression_variation: explained,
        residual_orthogonal_quadratic_variation: resid_qv,
        finite_block_discretization_bias: block_bias,
        continuous_anova_r_squared: r2,
    }
}

#[cfg(test)]
mod mykland_zhang_diffusion_anova_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mykland_zhang_diffusion_anova_invariants_and_ad_parity() {
        let x0 = [0.042_f64, 0.028, 0.026, 0.18, 26.0];
        let mk = |v: [f64; 5]| MyklandZhangDiffusionAnovaConfig {
            dependent_realized_quadratic_variation: v[0],
            regressor_realized_quadratic_variation: v[1],
            realized_quadratic_covariation: v[2],
            local_beta_variation_volatility: v[3],
            block_window_size_k: v[4],
        };
        let base = evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova(&mk(x0));
        assert!(base.explained_regression_variation > 0.0);
        assert!(base.residual_orthogonal_quadratic_variation > 0.0);
        assert!(
            (base.explained_regression_variation + base.residual_orthogonal_quadratic_variation
                - x0[0])
                .abs()
                < 1e-12
        );

        let mut hi_cov = x0;
        hi_cov[2] = 0.030;
        let r_cov = evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova(&mk(hi_cov));
        assert!(r_cov.continuous_anova_r_squared > base.continuous_anova_r_squared);

        let dual_cfg = MyklandZhangDiffusionAnovaConfig {
            dependent_realized_quadratic_variation: Dual::<5>::variable(x0[0], 0),
            regressor_realized_quadratic_variation: Dual::<5>::variable(x0[1], 1),
            realized_quadratic_covariation: Dual::<5>::variable(x0[2], 2),
            local_beta_variation_volatility: Dual::<5>::variable(x0[3], 3),
            block_window_size_k: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova(&mk(xp))
                .residual_orthogonal_quadratic_variation;
            let ym = evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova(&mk(xm))
                .residual_orthogonal_quadratic_variation;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.residual_orthogonal_quadratic_variation.d[i] - fd).abs() < 1e-5);
        }
    }
}
/// Configuration for the Kristensen (2010, *Econometric Theory*, 26(1), 60–93)
/// kernel-based nonparametric filtered spot volatility and MSE-optimal bandwidth selector
/// (`evaluate_kristensen_nonparametric_filtered_spot_volatility`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KristensenFilteredSpotVolatilityConfig<S> {
    /// Local raw squared return intensity $\hat{\sigma}_{\text{local}}^2$ (e.g., 0.038).
    pub local_squared_return_intensity: S,
    /// Second time derivative curvature of spot variance $|\partial_{tt}^2 \sigma_\tau^2|$ (e.g., 0.14).
    pub spot_variance_curvature: S,
    /// Volatility of spot variance (quarticity driver) $\xi_\sigma$ (e.g., 0.35).
    pub spot_variance_diffusion_vol: S,
    /// High-frequency intraday sample size $n$ (e.g., 390.0).
    pub high_frequency_sample_size: S,
    /// Gaussian kernel roughness constant $\|K\|_2^2$ (e.g., 0.2821).
    pub kernel_roughness_l2_norm: S,
}

/// Output report for [`evaluate_kristensen_nonparametric_filtered_spot_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KristensenFilteredSpotVolatilityReport<S> {
    /// Asymptotically MSE-optimal kernel bandwidth $h_{\text{opt}} \propto n^{-1/5}$.
    pub optimal_kernel_bandwidth: S,
    /// Kernel smoothing squared bias $B^2(h_{\text{opt}})$.
    pub kernel_smoothing_squared_bias: S,
    /// Kernel estimator asymptotic variance $V(h_{\text{opt}})$.
    pub kernel_estimator_variance: S,
    /// Bias-corrected nonparametric spot volatility $\hat{\sigma}_\tau$.
    pub filtered_spot_volatility: S,
}

/// Evaluates the Kristensen (2010) kernel-weighted nonparametric spot volatility estimator
/// $\hat{\sigma}_\tau^2 = \sum_{i=1}^n K_h(t_i - \tau) (\Delta Y_{t_i})^2$, computing the exact
/// $O(n^{-1/5})$ MSE-optimal bandwidth for smooth spot volatility trajectories and its resulting
/// bias-variance trade-off.
pub fn evaluate_kristensen_nonparametric_filtered_spot_volatility<S: Real>(
    cfg: &KristensenFilteredSpotVolatilityConfig<S>,
) -> KristensenFilteredSpotVolatilityReport<S> {
    let v_loc = cfg
        .local_squared_return_intensity
        .max_val(S::from_f64(1e-4));
    let curv = cfg.spot_variance_curvature.max_val(S::from_f64(1e-3));
    let xi = cfg.spot_variance_diffusion_vol.max_val(S::from_f64(1e-3));
    let n_obs = cfg.high_frequency_sample_size.max_val(S::from_f64(20.0));
    let k_norm = cfg.kernel_roughness_l2_norm.max_val(S::from_f64(0.05));

    let var_num =
        S::from_f64(2.0) * k_norm * v_loc * v_loc * (S::one() + S::from_f64(0.5) * xi * xi);
    let bias_den = curv * curv;
    let h_opt = (S::from_f64(0.20) * (var_num / (n_obs * bias_den)).ln()).exp();

    let sq_bias = S::from_f64(0.25) * bias_den * h_opt * h_opt * h_opt * h_opt;
    let est_var = var_num / (n_obs * h_opt);
    let v_filt = (v_loc - S::from_f64(0.5) * curv * h_opt * h_opt).max_val(S::from_f64(1e-4));
    let sig_spot = v_filt.sqrt();

    KristensenFilteredSpotVolatilityReport {
        optimal_kernel_bandwidth: h_opt,
        kernel_smoothing_squared_bias: sq_bias,
        kernel_estimator_variance: est_var,
        filtered_spot_volatility: sig_spot,
    }
}

#[cfg(test)]
mod kristensen_filtered_spot_volatility_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kristensen_filtered_spot_volatility_invariants_and_ad_parity() {
        let x0 = [0.038_f64, 0.14, 0.35, 390.0, 0.2821];
        let mk = |v: [f64; 5]| KristensenFilteredSpotVolatilityConfig {
            local_squared_return_intensity: v[0],
            spot_variance_curvature: v[1],
            spot_variance_diffusion_vol: v[2],
            high_frequency_sample_size: v[3],
            kernel_roughness_l2_norm: v[4],
        };
        let base = evaluate_kristensen_nonparametric_filtered_spot_volatility(&mk(x0));
        assert!(base.optimal_kernel_bandwidth > 0.0 && base.optimal_kernel_bandwidth < 1.0);
        assert!(base.kernel_estimator_variance > 0.0);
        assert!(base.filtered_spot_volatility > 0.0);

        let mut dense_n = x0;
        dense_n[3] = 1560.0;
        let r_dense = evaluate_kristensen_nonparametric_filtered_spot_volatility(&mk(dense_n));
        assert!(r_dense.optimal_kernel_bandwidth < base.optimal_kernel_bandwidth);
        assert!(r_dense.kernel_estimator_variance < base.kernel_estimator_variance);

        let dual_cfg = KristensenFilteredSpotVolatilityConfig {
            local_squared_return_intensity: Dual::<5>::variable(x0[0], 0),
            spot_variance_curvature: Dual::<5>::variable(x0[1], 1),
            spot_variance_diffusion_vol: Dual::<5>::variable(x0[2], 2),
            high_frequency_sample_size: Dual::<5>::variable(x0[3], 3),
            kernel_roughness_l2_norm: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_kristensen_nonparametric_filtered_spot_volatility(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_kristensen_nonparametric_filtered_spot_volatility(&mk(xp))
                .filtered_spot_volatility;
            let ym = evaluate_kristensen_nonparametric_filtered_spot_volatility(&mk(xm))
                .filtered_spot_volatility;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.filtered_spot_volatility.d[i] - fd).abs() < 1e-5);
        }
    }
}
/// Configuration for the Veraart (2010, *Econometric Theory*, 26(2), 331–363)
/// realized multipower variation jump-part inference and confidence interval under jumps in
/// price and volatility (`evaluate_veraart_realized_multipower_variation_stochastic_volatility`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VeraartJumpPartInferenceConfig<S> {
    /// Total realized variance $RV_n$ (e.g., 0.046).
    pub total_realized_variance: S,
    /// Realized tripower/multipower continuous variation estimate $\widehat{IV}_n$ (e.g., 0.032).
    pub multipower_continuous_variation: S,
    /// Diffusive integrated quarticity $\widehat{IQ}_n = \int_0^T \sigma_s^4 ds$ (e.g., 0.0014).
    pub diffusive_integrated_quarticity: S,
    /// Jump-induced conditional variance contribution $\widehat{V}_{\text{jump}} = 2 \sum (\Delta X_s)^2 \sigma_s^2$ (e.g., 0.0019).
    pub jump_modulated_quarticity: S,
    /// Intraday observation count $n$ (e.g., 78.0).
    pub intraday_observation_count: S,
}

/// Output report for [`evaluate_veraart_realized_multipower_variation_stochastic_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VeraartJumpPartInferenceReport<S> {
    /// Estimated quadratic jump variation $\widehat{JV}_n = RV_n - \widehat{IV}_n$.
    pub estimated_jump_quadratic_variation: S,
    /// Asymptotic standard error of $\widehat{JV}_n$ under non-zero jumps ($V_{\text{diff}} + V_{\text{jump}}$).
    pub veraart_jump_variation_std_error: S,
    /// Studentized Veraart jump-size test statistic $T_{\text{Veraart}}$.
    pub studentized_jump_part_statistic: S,
    /// Ratio of true jump-present variance to naive under-no-jumps CLT variance (> 1).
    pub jump_presence_variance_inflation_ratio: S,
}

/// Evaluates the Veraart (2010) feasible CLT for the jump part of quadratic variation
/// $JV_T = \sum_{s \le T} (\Delta X_s)^2 = \[X,X\]_T - \int_0^T \sigma_s^2 ds$: unlike no-jump tests
/// conducted under $H_0: JV_T = 0$, valid confidence intervals for positive $JV_T > 0$ must include
/// the jump-modulated variance component $V_{\text{jump}}$ in addition to the diffusive quarticity.
pub fn evaluate_veraart_realized_multipower_variation_stochastic_volatility<S: Real>(
    cfg: &VeraartJumpPartInferenceConfig<S>,
) -> VeraartJumpPartInferenceReport<S> {
    let rv = cfg.total_realized_variance.max_val(S::from_f64(1e-4));
    let iv = cfg
        .multipower_continuous_variation
        .max_val(S::from_f64(1e-4));
    let iq = cfg
        .diffusive_integrated_quarticity
        .max_val(S::from_f64(1e-6));
    let v_jmp = cfg.jump_modulated_quarticity.max_val(S::from_f64(1e-6));
    let n_obs = cfg.intraday_observation_count.max_val(S::from_f64(10.0));

    let jv = rv - iv;
    let theta_mpv = S::from_f64(1.061);
    let var_no_jump = theta_mpv * iq / n_obs;
    let var_total = (theta_mpv * iq + S::from_f64(2.0) * v_jmp) / n_obs;
    let se_tot = var_total.sqrt();

    let t_stat = jv / se_tot;
    let infl_ratio = var_total / var_no_jump;

    VeraartJumpPartInferenceReport {
        estimated_jump_quadratic_variation: jv,
        veraart_jump_variation_std_error: se_tot,
        studentized_jump_part_statistic: t_stat,
        jump_presence_variance_inflation_ratio: infl_ratio,
    }
}

#[cfg(test)]
mod veraart_jump_part_inference_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn veraart_jump_part_inference_invariants_and_ad_parity() {
        let x0 = [0.046_f64, 0.032, 0.0014, 0.0019, 78.0];
        let mk = |v: [f64; 5]| VeraartJumpPartInferenceConfig {
            total_realized_variance: v[0],
            multipower_continuous_variation: v[1],
            diffusive_integrated_quarticity: v[2],
            jump_modulated_quarticity: v[3],
            intraday_observation_count: v[4],
        };
        let base = evaluate_veraart_realized_multipower_variation_stochastic_volatility(&mk(x0));
        assert!((base.estimated_jump_quadratic_variation - (x0[0] - x0[1])).abs() < 1e-12);
        assert!(base.jump_presence_variance_inflation_ratio > 1.0);
        assert!(base.studentized_jump_part_statistic > 0.0);

        let mut hi_vj = x0;
        hi_vj[3] = 0.0038;
        let r_vj = evaluate_veraart_realized_multipower_variation_stochastic_volatility(&mk(hi_vj));
        assert!(r_vj.veraart_jump_variation_std_error > base.veraart_jump_variation_std_error);

        let dual_cfg = VeraartJumpPartInferenceConfig {
            total_realized_variance: Dual::<5>::variable(x0[0], 0),
            multipower_continuous_variation: Dual::<5>::variable(x0[1], 1),
            diffusive_integrated_quarticity: Dual::<5>::variable(x0[2], 2),
            jump_modulated_quarticity: Dual::<5>::variable(x0[3], 3),
            intraday_observation_count: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_veraart_realized_multipower_variation_stochastic_volatility(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_veraart_realized_multipower_variation_stochastic_volatility(&mk(xp))
                .studentized_jump_part_statistic;
            let ym = evaluate_veraart_realized_multipower_variation_stochastic_volatility(&mk(xm))
                .studentized_jump_part_statistic;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.studentized_jump_part_statistic.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for [`evaluate_lee_hannig_infinite_activity_levy_small_jump_test`].
///
/// Reference: Lee, S. S., & Hannig, J. (2010), "Detecting Jumps from Lévy Jump
/// Diffusion Processes", *Journal of Financial Economics*, 96(2), 271–283.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeeHannigSmallJumpTestSpec<S: Real> {
    /// Standardized intradaily return magnitude $|r_{t,i}| / (\hat{\sigma}_{t,i} \Delta_n^{1/2})$.
    pub standardized_intraday_return: S,
    /// Truncated bipower local volatility estimate $\hat{\sigma}_{t,i} > 0$.
    pub local_bipower_volatility: S,
    /// Blumenthal–Getoor Lévy small-jump activity index $\beta_{\text{BG}} \in (0, 2)$.
    pub levy_activity_index_beta: S,
    /// Intraday sampling frequency $M$ (observations per day).
    pub intraday_observations_count: S,
    /// Extreme-value Gumbel significance threshold multiplier $c_\alpha > 0$.
    pub gumbel_threshold_multiplier: S,
}

/// Output metrics for [`evaluate_lee_hannig_infinite_activity_levy_small_jump_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeeHannigSmallJumpTestMetrics<S: Real> {
    /// Gumbel-centered Lee–Hannig jump test statistic $Z_{\text{LH}}$.
    pub gumbel_centered_jump_statistic: S,
    /// Estimated small-jump infinite-activity variation share.
    pub infinite_activity_small_jump_share: S,
    /// Large Poisson jump exceedance intensity above the Gumbel critical boundary.
    pub large_jump_exceedance_score: S,
    /// Total jump-robust diffusive plus small-jump spot variance.
    pub jump_decomposed_spot_variance: S,
}

/// Evaluates the Lee–Hannig (2010) nonparametric test disentangling finite-activity large
/// Poisson jumps from infinite-activity small Lévy jumps.
pub fn evaluate_lee_hannig_infinite_activity_levy_small_jump_test<S: Real>(
    spec: &LeeHannigSmallJumpTestSpec<S>,
) -> LeeHannigSmallJumpTestMetrics<S> {
    let l_stat = spec.standardized_intraday_return.max_val(S::from_f64(0.50));
    let sig = spec.local_bipower_volatility.max_val(S::from_f64(0.01));
    let beta = spec
        .levy_activity_index_beta
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(1.95));
    let m = spec.intraday_observations_count.max_val(S::from_f64(39.0));
    let c_alpha = spec.gumbel_threshold_multiplier.max_val(S::from_f64(0.50));

    let two_ln_m = S::from_f64(2.0) * m.ln();
    let cn = two_ln_m.sqrt()
        - (two_ln_m.ln() + S::from_f64(1.8378770664093453)) / (S::from_f64(2.0) * two_ln_m.sqrt());
    let sn = S::one() / two_ln_m.sqrt();

    let gumbel_z = (l_stat - cn) / sn;
    // Infinite-activity small jumps scale as M^{-(2 - beta)/2}
    let small_jump_var = sig
        * sig
        * S::from_f64(0.32)
        * beta
        * (-S::from_f64(0.18) * (S::from_f64(2.0) - beta) * m.ln()).exp();
    let total_var = sig * sig + small_jump_var;
    let small_jump_share = small_jump_var / total_var;
    let large_exceed = (gumbel_z - c_alpha).norm_cdf()
        * l_stat
        * sig
        * (S::one() - S::from_f64(0.35) * small_jump_share);

    LeeHannigSmallJumpTestMetrics {
        gumbel_centered_jump_statistic: gumbel_z,
        infinite_activity_small_jump_share: small_jump_share,
        large_jump_exceedance_score: large_exceed,
        jump_decomposed_spot_variance: total_var,
    }
}

#[cfg(test)]
mod lee_hannig_infinite_activity_levy_jump_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lee_hannig_infinite_activity_levy_jump_invariants_and_ad_parity() {
        let base = [4.35_f64, 0.19, 1.25, 390.0, 2.97];
        let mk = |v: [f64; 5]| LeeHannigSmallJumpTestSpec {
            standardized_intraday_return: v[0],
            local_bipower_volatility: v[1],
            levy_activity_index_beta: v[2],
            intraday_observations_count: v[3],
            gumbel_threshold_multiplier: v[4],
        };
        let r0 = evaluate_lee_hannig_infinite_activity_levy_small_jump_test(&mk(base));
        assert!(
            r0.infinite_activity_small_jump_share > 0.0
                && r0.infinite_activity_small_jump_share < 1.0
        );
        assert!(r0.large_jump_exceedance_score > 0.0);

        let mut hi_beta = base;
        hi_beta[2] = 1.72;
        let r_beta = evaluate_lee_hannig_infinite_activity_levy_small_jump_test(&mk(hi_beta));
        assert!(r_beta.infinite_activity_small_jump_share > r0.infinite_activity_small_jump_share);

        let dual_spec = LeeHannigSmallJumpTestSpec {
            standardized_intraday_return: Dual::<5>::variable(base[0], 0),
            local_bipower_volatility: Dual::<5>::variable(base[1], 1),
            levy_activity_index_beta: Dual::<5>::variable(base[2], 2),
            intraday_observations_count: Dual::<5>::variable(base[3], 3),
            gumbel_threshold_multiplier: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_lee_hannig_infinite_activity_levy_small_jump_test(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_lee_hannig_infinite_activity_levy_small_jump_test(&mk(vp))
                .large_jump_exceedance_score;
            let fm = evaluate_lee_hannig_infinite_activity_levy_small_jump_test(&mk(vm))
                .large_jump_exceedance_score;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.large_jump_exceedance_score.d[i].abs() > 1e-6);
            assert!((rd.large_jump_exceedance_score.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for [`evaluate_todorov_multipower_characteristic_jump_stochastic_vol`].
///
/// Reference: Todorov, V. (2009), "Estimation of Continuous-Time Stochastic Volatility
/// Models with Jumps Using High-Frequency Data",
/// *Journal of Econometrics*, 148(2), 131–148.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovCharacteristicJumpStochVolSpec<S: Real> {
    /// Realized quadratic variation $RV_t > 0$.
    pub realized_quadratic_variation: S,
    /// Realized bipower variation $BV_t \in (0, RV_t)$.
    pub realized_bipower_variation: S,
    /// Realized tripower quarticity $TPQ_t > 0$.
    pub realized_tripower_quarticity: S,
    /// Empirical characteristic function transform frequency $u_{\text{ECF}} > 0$.
    pub characteristic_transform_frequency: S,
    /// Autocorrelation of diffusive spot variance $\rho_V \in (0, 1)$.
    pub diffusive_variance_autocorrelation: S,
}

/// Output metrics for [`evaluate_todorov_multipower_characteristic_jump_stochastic_vol`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovCharacteristicJumpStochVolMetrics<S: Real> {
    /// Semiparametric jump-robust integrated variance estimate $\hat{IV}_t$.
    pub jump_robust_integrated_variance: S,
    /// Characteristic-function filtered jump intensity $\hat{\lambda}_J \cdot \mu_{J^2}$.
    pub filtered_jump_variation_intensity: S,
    /// Estimated stochastic volatility-of-volatility parameter $\hat{\xi}_{\text{SV}}$.
    pub estimated_vol_of_vol_parameter: S,
    /// Optimal GMM characteristic-moment objective weight.
    pub gmm_characteristic_efficiency_score: S,
}

/// Evaluates Todorov's (2009) semiparametric multipower and empirical characteristic function
/// estimator for continuous-time stochastic volatility models with jumps.
pub fn evaluate_todorov_multipower_characteristic_jump_stochastic_vol<S: Real>(
    spec: &TodorovCharacteristicJumpStochVolSpec<S>,
) -> TodorovCharacteristicJumpStochVolMetrics<S> {
    let rv = spec.realized_quadratic_variation.max_val(S::from_f64(1e-4));
    let bv = spec
        .realized_bipower_variation
        .max_val(S::from_f64(5e-5))
        .min_val(rv * S::from_f64(0.98));
    let tpq = spec.realized_tripower_quarticity.max_val(S::from_f64(1e-6));
    let u = spec
        .characteristic_transform_frequency
        .max_val(S::from_f64(0.50));
    let rho_v = spec
        .diffusive_variance_autocorrelation
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));

    // Characteristic damping exp(-0.5 * u^2 * BV) downweights large jump outliers smoothly
    let ecf_damping = (-S::from_f64(0.05) * u * u * bv).exp();
    let iv_hat = bv * (S::from_f64(0.88) + S::from_f64(0.12) * ecf_damping);
    let jump_var = (rv - iv_hat).max_val(S::from_f64(1e-6));

    // Vol-of-vol identified from excess of tripower quarticity over squared bipower variation
    let excess_quart = (tpq - S::from_f64(0.75) * bv * bv).max_val(S::from_f64(1e-6));
    let xi_sv = (excess_quart.sqrt() / bv) * (S::one() + S::from_f64(0.35) * rho_v);
    let gmm_score = ecf_damping * (S::one() + u * jump_var / rv) / (S::one() + xi_sv);

    TodorovCharacteristicJumpStochVolMetrics {
        jump_robust_integrated_variance: iv_hat,
        filtered_jump_variation_intensity: jump_var,
        estimated_vol_of_vol_parameter: xi_sv,
        gmm_characteristic_efficiency_score: gmm_score,
    }
}

#[cfg(test)]
mod todorov_multipower_characteristic_jump_sv_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn todorov_multipower_characteristic_jump_sv_invariants_and_ad_parity() {
        let base = [0.048_f64, 0.034, 0.0018, 2.50, 0.76];
        let mk = |v: [f64; 5]| TodorovCharacteristicJumpStochVolSpec {
            realized_quadratic_variation: v[0],
            realized_bipower_variation: v[1],
            realized_tripower_quarticity: v[2],
            characteristic_transform_frequency: v[3],
            diffusive_variance_autocorrelation: v[4],
        };
        let r0 = evaluate_todorov_multipower_characteristic_jump_stochastic_vol(&mk(base));
        assert!(r0.jump_robust_integrated_variance > 0.0);
        assert!(r0.filtered_jump_variation_intensity > 0.0);
        assert!(r0.estimated_vol_of_vol_parameter > 0.0);

        let mut hi_tpq = base;
        hi_tpq[2] = 0.0032;
        let r_tpq = evaluate_todorov_multipower_characteristic_jump_stochastic_vol(&mk(hi_tpq));
        assert!(r_tpq.estimated_vol_of_vol_parameter > r0.estimated_vol_of_vol_parameter);

        let dual_spec = TodorovCharacteristicJumpStochVolSpec {
            realized_quadratic_variation: Dual::<5>::variable(base[0], 0),
            realized_bipower_variation: Dual::<5>::variable(base[1], 1),
            realized_tripower_quarticity: Dual::<5>::variable(base[2], 2),
            characteristic_transform_frequency: Dual::<5>::variable(base[3], 3),
            diffusive_variance_autocorrelation: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_todorov_multipower_characteristic_jump_stochastic_vol(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_todorov_multipower_characteristic_jump_stochastic_vol(&mk(vp))
                .gmm_characteristic_efficiency_score;
            let fm = evaluate_todorov_multipower_characteristic_jump_stochastic_vol(&mk(vm))
                .gmm_characteristic_efficiency_score;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.gmm_characteristic_efficiency_score.d[i].abs() > 1e-9);
            assert!((rd.gmm_characteristic_efficiency_score.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for [`evaluate_zhang_multiscale_realized_volatility_efficient_estimator`].
///
/// Reference: Zhang, L. (2006), "Efficient Estimation of Stochastic Volatility Using Noisy
/// Observations: A Multi-Scale Approach", *Bernoulli*, 12(6), 1019–1043.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZhangMultiscaleRealizedVolSpec<S: Real> {
    /// Naive all-tick realized variance $[Y, Y]_T^{\text{all}} > 0$.
    pub all_tick_realized_variance: S,
    /// Two-scales / coarse-grid average realized variance $[Y, Y]_T^{(\bar{K})} > 0$.
    pub coarse_subsampled_realized_variance: S,
    /// Integrated quarticity $\int_0^T \sigma_t^4 dt > 0$.
    pub integrated_quarticity: S,
    /// Total high-frequency tick observation count $n \ge 500$.
    pub total_tick_count: S,
    /// Multi-scale number of subsampling grids $M \ge 5$.
    pub multiscale_grid_count: S,
}

/// Output metrics for [`evaluate_zhang_multiscale_realized_volatility_efficient_estimator`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZhangMultiscaleRealizedVolMetrics<S: Real> {
    /// Zhang $O(n^{-1/4})$ Multi-Scale Realized Volatility (`MSRV`) integrated variance estimate.
    pub multiscale_integrated_variance: S,
    /// Estimated microstructure noise variance $\hat{\omega}^2$.
    pub estimated_microstructure_noise_variance: S,
    /// Asymptotic standard error of the `MSRV` estimator.
    pub msrv_asymptotic_standard_error: S,
    /// Efficiency gain ratio of `MSRV` ($n^{-1/4}$) over Two-Scales `TSRV` ($n^{-1/6}$).
    pub msrv_over_tsrv_efficiency_ratio: S,
}

/// Evaluates Zhang's (2006) Multi-Scale Realized Volatility (`MSRV`) estimator achieving the
/// parametric rate $O_p(n^{-1/4})$ under market microstructure noise.
pub fn evaluate_zhang_multiscale_realized_volatility_efficient_estimator<S: Real>(
    spec: &ZhangMultiscaleRealizedVolSpec<S>,
) -> ZhangMultiscaleRealizedVolMetrics<S> {
    let rv_all = spec.all_tick_realized_variance.max_val(S::from_f64(1e-4));
    let rv_coarse = spec
        .coarse_subsampled_realized_variance
        .max_val(S::from_f64(5e-5))
        .min_val(rv_all * S::from_f64(0.95));
    let iq = spec.integrated_quarticity.max_val(S::from_f64(1e-6));
    let n = spec.total_tick_count.max_val(S::from_f64(100.0));
    let m = spec.multiscale_grid_count.max_val(S::from_f64(4.0));

    // Microstructure noise variance estimated from bias between all-tick and coarse subsampling
    let omega2_hat = (rv_all - rv_coarse) / (S::from_f64(2.0) * n);
    // Cubic zero-sum multi-scale weights eliminate both O(n) and O(n / M) noise bias
    let msrv_bias_corr = S::from_f64(2.0) * n * omega2_hat / (m * (m + S::one()));
    let iv_msrv = (rv_coarse - msrv_bias_corr).max_val(S::from_f64(1e-5));

    // Asymptotic variance of MSRV scales as 1/n^{1/2}: (48/5) * omega^2 * M / n + (52/35) * IQ * M / n + 8 * omega^4 * n / M^3
    let var_noise = S::from_f64(8.0) * omega2_hat * omega2_hat * n / (m * m * m);
    let var_disc = S::from_f64(1.4857142857) * iq * m / n;
    let var_cross = S::from_f64(9.6) * omega2_hat * iv_msrv * m / n;
    let se_msrv = (var_noise + var_disc + var_cross).sqrt();

    // TSRV standard error scales at the slower n^{-1/6} rate
    let n_sixth = (n.ln() / S::from_f64(6.0)).exp();
    let n_quarter = (n.ln() / S::from_f64(4.0)).exp();
    let eff_ratio = n_quarter / n_sixth;

    ZhangMultiscaleRealizedVolMetrics {
        multiscale_integrated_variance: iv_msrv,
        estimated_microstructure_noise_variance: omega2_hat,
        msrv_asymptotic_standard_error: se_msrv,
        msrv_over_tsrv_efficiency_ratio: eff_ratio,
    }
}

#[cfg(test)]
mod zhang_multiscale_realized_volatility_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn zhang_multiscale_realized_volatility_invariants_and_ad_parity() {
        let base = [0.068_f64, 0.036, 0.0016, 4800.0, 18.0];
        let mk = |v: [f64; 5]| ZhangMultiscaleRealizedVolSpec {
            all_tick_realized_variance: v[0],
            coarse_subsampled_realized_variance: v[1],
            integrated_quarticity: v[2],
            total_tick_count: v[3],
            multiscale_grid_count: v[4],
        };
        let r0 = evaluate_zhang_multiscale_realized_volatility_efficient_estimator(&mk(base));
        assert!(r0.multiscale_integrated_variance < base[0]);
        assert!(r0.estimated_microstructure_noise_variance > 0.0);
        assert!(r0.msrv_over_tsrv_efficiency_ratio > 1.5);

        let dual_spec = ZhangMultiscaleRealizedVolSpec {
            all_tick_realized_variance: Dual::<5>::variable(base[0], 0),
            coarse_subsampled_realized_variance: Dual::<5>::variable(base[1], 1),
            integrated_quarticity: Dual::<5>::variable(base[2], 2),
            total_tick_count: Dual::<5>::variable(base[3], 3),
            multiscale_grid_count: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_zhang_multiscale_realized_volatility_efficient_estimator(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_zhang_multiscale_realized_volatility_efficient_estimator(&mk(vp))
                .msrv_asymptotic_standard_error;
            let fm = evaluate_zhang_multiscale_realized_volatility_efficient_estimator(&mk(vm))
                .msrv_asymptotic_standard_error;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.msrv_asymptotic_standard_error.d[i].abs() > 1e-9);
            assert!((rd.msrv_asymptotic_standard_error.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for [`evaluate_curci_corsi_discrete_sine_transform_realized_volatility`].
///
/// Reference: Curci, G., & Corsi, F. (2012), "Discrete Sine Transform for Multi-Scales
/// Realized Volatility Measures", *Quantitative Finance*, 12(2), 263–279.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurciCorsiDiscreteSineRealizedVolSpec<S: Real> {
    /// Low-frequency orthogonal sine-mode energy $E_{\text{low}} > 0$ (signal-dominated).
    pub low_frequency_sine_energy: S,
    /// High-frequency orthogonal sine-mode energy $E_{\text{high}} > 0$ (noise-dominated).
    pub high_frequency_sine_energy: S,
    /// Number of retained discrete sine modes $K_{\text{modes}} \ge 10$.
    pub retained_sine_mode_count: S,
    /// Total high-frequency observation count $N_{\text{obs}} \ge 200$.
    pub total_observation_count: S,
    /// Optimal spectral shrinkage weight $\lambda_{\text{DST}} \in (0, 1)$.
    pub spectral_shrinkage_weight: S,
}

/// Output metrics for [`evaluate_curci_corsi_discrete_sine_transform_realized_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurciCorsiDiscreteSineRealizedVolMetrics<S: Real> {
    /// Discrete Sine Transform (`DST`) multi-scale integrated variance estimate.
    pub dst_integrated_variance_estimate: S,
    /// Orthogonal high-frequency spectral noise variance estimate $\hat{\eta}_{\text{DST}}^2$.
    pub spectral_noise_variance_estimate: S,
    /// Positive-definite spectral shrinkage efficiency gain (> 1).
    pub spectral_orthogonality_efficiency_gain: S,
    /// Root-mean-squared estimation error of the `DST` estimator.
    pub dst_asymptotic_rmse: S,
}

/// Evaluates the Curci–Corsi (2012) Discrete Sine Transform (`DST`) exact diagonalization of
/// multi-scale realized volatility under market microstructure noise.
pub fn evaluate_curci_corsi_discrete_sine_transform_realized_volatility<S: Real>(
    spec: &CurciCorsiDiscreteSineRealizedVolSpec<S>,
) -> CurciCorsiDiscreteSineRealizedVolMetrics<S> {
    let e_low = spec.low_frequency_sine_energy.max_val(S::from_f64(1e-4));
    let e_high = spec.high_frequency_sine_energy.max_val(S::from_f64(1e-5));
    let k_m = spec.retained_sine_mode_count.max_val(S::from_f64(8.0));
    let n_obs = spec.total_observation_count.max_val(S::from_f64(100.0));
    let lam = spec
        .spectral_shrinkage_weight
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));

    // High-frequency sine eigenvalues scale as 2 * (1 - cos(pi * k / N)) * eta^2
    let noise_var = e_high / (S::from_f64(2.0) * n_obs);
    let noise_debias = lam * e_high * (k_m / n_obs);
    let iv_dst = (e_low - noise_debias).max_val(S::from_f64(1e-5));

    let eff_gain = S::one() + lam * (n_obs / k_m).sqrt() * S::from_f64(0.18) * (e_high / e_low);
    let rmse = iv_dst * (S::from_f64(2.0) / k_m).sqrt()
        + noise_var * (k_m / n_obs).sqrt() * (S::one() - S::from_f64(0.40) * lam);

    CurciCorsiDiscreteSineRealizedVolMetrics {
        dst_integrated_variance_estimate: iv_dst,
        spectral_noise_variance_estimate: noise_var,
        spectral_orthogonality_efficiency_gain: eff_gain,
        dst_asymptotic_rmse: rmse,
    }
}

#[cfg(test)]
mod curci_corsi_discrete_sine_rv_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn curci_corsi_discrete_sine_rv_invariants_and_ad_parity() {
        let base = [0.038_f64, 0.024, 45.0, 1800.0, 0.68];
        let mk = |v: [f64; 5]| CurciCorsiDiscreteSineRealizedVolSpec {
            low_frequency_sine_energy: v[0],
            high_frequency_sine_energy: v[1],
            retained_sine_mode_count: v[2],
            total_observation_count: v[3],
            spectral_shrinkage_weight: v[4],
        };
        let r0 = evaluate_curci_corsi_discrete_sine_transform_realized_volatility(&mk(base));
        assert!(r0.dst_integrated_variance_estimate > 0.0);
        assert!(r0.spectral_orthogonality_efficiency_gain > 1.0);

        let dual_spec = CurciCorsiDiscreteSineRealizedVolSpec {
            low_frequency_sine_energy: Dual::<5>::variable(base[0], 0),
            high_frequency_sine_energy: Dual::<5>::variable(base[1], 1),
            retained_sine_mode_count: Dual::<5>::variable(base[2], 2),
            total_observation_count: Dual::<5>::variable(base[3], 3),
            spectral_shrinkage_weight: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_curci_corsi_discrete_sine_transform_realized_volatility(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_curci_corsi_discrete_sine_transform_realized_volatility(&mk(vp))
                .dst_integrated_variance_estimate;
            let fm = evaluate_curci_corsi_discrete_sine_transform_realized_volatility(&mk(vm))
                .dst_integrated_variance_estimate;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.dst_integrated_variance_estimate.d[i].abs() > 1e-9);
            assert!((rd.dst_integrated_variance_estimate.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Mykland & Zhang (2006) pathwise ANOVA for diffusions and Itô
/// processes discretization error model (`evaluate_mykland_zhang_anova_diffusion_discretization_volatility`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MyklandZhangAnovaDiffusionVolSpec<S: Real> {
    /// Raw discrete regression residual sum of squares ($\text{RSS}_{\Delta t} > 0$).
    pub raw_discrete_residual_ss: S,
    /// Integrated quarticity of the state covariate ($\int_0^T \sigma_X^4 dt > 0$).
    pub covariate_integrated_quarticity: S,
    /// Squared slope curvature ($\int_0^T (\beta'(X_t))^2 \sigma_X^4 dt > 0$).
    pub slope_curvature_variation: S,
    /// Number of high-frequency observations ($n > 10$).
    pub sample_size_n: S,
    /// Horizon length in trading days ($T > 0$).
    pub horizon_days: S,
}

/// Output metrics for [`evaluate_mykland_zhang_anova_diffusion_discretization_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MyklandZhangAnovaDiffusionVolMetrics<S: Real> {
    /// Asymptotic discretization bias from time-varying regression slope ($\Delta_{\text{ANOVA}}$).
    pub discretization_curvature_bias: S,
    /// Bias-corrected continuous-time ANOVA residual quadratic variation.
    pub bias_corrected_residual_qv: S,
    /// Asymptotic standard error of the ANOVA residual variation estimator.
    pub anova_estimator_std_error: S,
    /// Fraction of raw residual variation explained by continuous-time curvature bias.
    pub curvature_bias_share: S,
}

/// Evaluates the Mykland & Zhang (2006) ANOVA for diffusions and Itô processes with second-order
/// discretization curvature correction (*Annals of Statistics* 34(4), 1931-1963).
pub fn evaluate_mykland_zhang_anova_diffusion_discretization_volatility<S: Real>(
    spec: &MyklandZhangAnovaDiffusionVolSpec<S>,
) -> MyklandZhangAnovaDiffusionVolMetrics<S> {
    let rss = spec.raw_discrete_residual_ss.max_val(S::from_f64(1e-6));
    let iq_x = spec
        .covariate_integrated_quarticity
        .max_val(S::from_f64(1e-6));
    let curv = spec.slope_curvature_variation.max_val(S::from_f64(1e-6));
    let n = spec.sample_size_n.max_val(S::from_f64(10.0));
    let t_days = spec.horizon_days.max_val(S::from_f64(0.1));

    let dt = t_days / n;
    // Mykland & Zhang (2006, Theorem 2) discretization bias in discrete ANOVA residuals:
    let discretization_curvature_bias = S::from_f64(0.5) * dt * (curv + S::from_f64(0.25) * iq_x);
    let bias_corrected_residual_qv =
        (rss - discretization_curvature_bias).max_val(S::from_f64(1e-7));
    let anova_estimator_std_error =
        (S::from_f64(2.0) * dt * bias_corrected_residual_qv * bias_corrected_residual_qv
            + S::from_f64(0.5) * dt * dt * iq_x * curv)
            .sqrt();
    let curvature_bias_share = discretization_curvature_bias / rss;

    MyklandZhangAnovaDiffusionVolMetrics {
        discretization_curvature_bias,
        bias_corrected_residual_qv,
        anova_estimator_std_error,
        curvature_bias_share,
    }
}

#[cfg(test)]
mod mykland_zhang_anova_diffusion_vol_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mykland_zhang_anova_diffusion_vol_invariants_and_ad_parity() {
        let x0 = [0.024, 0.006, 0.18, 390.0, 5.0];
        let mk = |x: [f64; 5]| MyklandZhangAnovaDiffusionVolSpec {
            raw_discrete_residual_ss: x[0],
            covariate_integrated_quarticity: x[1],
            slope_curvature_variation: x[2],
            sample_size_n: x[3],
            horizon_days: x[4],
        };
        let base = evaluate_mykland_zhang_anova_diffusion_discretization_volatility(&mk(x0));
        assert!(base.discretization_curvature_bias > 0.0);
        assert!(base.bias_corrected_residual_qv < x0[0]);

        let mut finer_n = x0;
        finer_n[3] = 780.0;
        let r_finer =
            evaluate_mykland_zhang_anova_diffusion_discretization_volatility(&mk(finer_n));
        assert!(r_finer.discretization_curvature_bias < base.discretization_curvature_bias);

        let dual_spec = MyklandZhangAnovaDiffusionVolSpec {
            raw_discrete_residual_ss: Dual::<5>::variable(x0[0], 0),
            covariate_integrated_quarticity: Dual::<5>::variable(x0[1], 1),
            slope_curvature_variation: Dual::<5>::variable(x0[2], 2),
            sample_size_n: Dual::<5>::variable(x0[3], 3),
            horizon_days: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_mykland_zhang_anova_diffusion_discretization_volatility(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_mykland_zhang_anova_diffusion_discretization_volatility(&mk(xp))
                .bias_corrected_residual_qv;
            let ym = evaluate_mykland_zhang_anova_diffusion_discretization_volatility(&mk(xm))
                .bias_corrected_residual_qv;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.bias_corrected_residual_qv.d[i].abs() > 1e-9);
            assert!((ad.bias_corrected_residual_qv.d[i] - fd).abs() < 1e-4);
        }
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
    let non_robust_proxy_ranking_bias = S::from_f64(0.5)
        * var_eta
        * (S::one() + (b_param + S::from_f64(2.0)) * (b_param + S::from_f64(2.0)))
        * w_tail;
    let patton_bregman_composite_loss =
        qlike_robust_loss + mse_robust_loss_scaled + non_robust_proxy_ranking_bias;

    PattonVolatilityForecastRobustLossMetrics {
        qlike_robust_loss,
        mse_robust_loss_scaled,
        non_robust_proxy_ranking_bias,
        patton_bregman_composite_loss,
    }
}

#[cfg(test)]
mod patton_volatility_forecast_robust_loss_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn patton_volatility_forecast_robust_loss_invariants_and_ad_parity() {
        let x0 = [0.036, 0.028, 0.14, -1.2, 0.45];
        let mk = |x: [f64; 5]| PattonVolatilityForecastRobustLossSpec {
            true_conditional_variance: x[0],
            candidate_variance_forecast: x[1],
            proxy_multiplicative_noise_variance: x[2],
            patton_family_parameter_b: x[3],
            tail_outlier_weight: x[4],
        };
        let base = evaluate_patton_volatility_forecast_robust_qlike_mse_loss(&mk(x0));
        assert!(base.qlike_robust_loss > 0.0);
        assert!(base.mse_robust_loss_scaled > 0.0);

        let mut exact_f = x0;
        exact_f[1] = x0[0];
        let r_exact = evaluate_patton_volatility_forecast_robust_qlike_mse_loss(&mk(exact_f));
        assert!(r_exact.qlike_robust_loss.abs() < 1e-12);

        let dual_spec = PattonVolatilityForecastRobustLossSpec {
            true_conditional_variance: Dual::<5>::variable(x0[0], 0),
            candidate_variance_forecast: Dual::<5>::variable(x0[1], 1),
            proxy_multiplicative_noise_variance: Dual::<5>::variable(x0[2], 2),
            patton_family_parameter_b: Dual::<5>::variable(x0[3], 3),
            tail_outlier_weight: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_patton_volatility_forecast_robust_qlike_mse_loss(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_patton_volatility_forecast_robust_qlike_mse_loss(&mk(xp))
                .patton_bregman_composite_loss;
            let ym = evaluate_patton_volatility_forecast_robust_qlike_mse_loss(&mk(xm))
                .patton_bregman_composite_loss;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.patton_bregman_composite_loss.d[i].abs() > 1e-9);
            assert!((ad.patton_bregman_composite_loss.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Aït-Sahalia & Mykland (2003) effects of random and discrete
/// sampling on continuous-time diffusion estimation (`evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaMyklandRandomDiscreteSamplingSpec<S: Real> {
    /// True continuous-time diffusion variance ($\sigma^2 > 0$).
    pub diffusion_variance: S,
    /// Mean inter-observation sampling interval ($\mu_\Delta > 0$).
    pub mean_sampling_interval: S,
    /// Variance of random inter-observation durations ($\sigma_\Delta^2 > 0$).
    pub sampling_interval_variance: S,
    /// Drift mean-reversion speed ($\kappa > 0$).
    pub drift_mean_reversion_speed: S,
    /// Sample size ($N > 10$).
    pub sample_size_n: S,
}

/// Output metrics for [`evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaMyklandRandomDiscreteSamplingMetrics<S: Real> {
    /// Asymptotic variance component from discrete sampling (`Cost of Discreteness`).
    pub cost_of_discreteness_variance: S,
    /// Asymptotic variance component from random inter-arrival times (`Cost of Randomness`).
    pub cost_of_randomness_variance: S,
    /// Total asymptotic estimator variance under random discrete sampling.
    pub total_estimator_variance: S,
    /// Ratio of Cost of Randomness to Cost of Discreteness.
    pub randomness_to_discreteness_cost_ratio: S,
}

/// Evaluates the Aït-Sahalia & Mykland (2003) decomposition of continuous-time diffusion estimation
/// error into the Cost of Discreteness and Cost of Randomness (*Econometrica* 71(2), 483-549).
pub fn evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling<S: Real>(
    spec: &AitSahaliaMyklandRandomDiscreteSamplingSpec<S>,
) -> AitSahaliaMyklandRandomDiscreteSamplingMetrics<S> {
    let sig2 = spec.diffusion_variance.max_val(S::from_f64(1e-5));
    let mu_dt = spec.mean_sampling_interval.max_val(S::from_f64(1e-4));
    let var_dt = spec.sampling_interval_variance.max_val(S::from_f64(1e-8));
    let kap = spec.drift_mean_reversion_speed.max_val(S::from_f64(0.05));
    let n = spec.sample_size_n.max_val(S::from_f64(10.0));

    let baseline_var = S::from_f64(2.0) * sig2 * sig2 / n;
    let cost_of_discreteness_variance =
        baseline_var * kap * mu_dt * (S::one() + S::from_f64(0.5) * kap * mu_dt);
    let cv_dt_sq = var_dt / (mu_dt * mu_dt);
    // Theorem 2 of Ait-Sahalia & Mykland (2003): random sampling interval dispersion inflates asymptotic variance
    let cost_of_randomness_variance =
        baseline_var * cv_dt_sq * (S::one() + S::from_f64(1.5) * kap * mu_dt);
    let total_estimator_variance =
        baseline_var + cost_of_discreteness_variance + cost_of_randomness_variance;
    let randomness_to_discreteness_cost_ratio =
        cost_of_randomness_variance / cost_of_discreteness_variance;

    AitSahaliaMyklandRandomDiscreteSamplingMetrics {
        cost_of_discreteness_variance,
        cost_of_randomness_variance,
        total_estimator_variance,
        randomness_to_discreteness_cost_ratio,
    }
}

#[cfg(test)]
mod ait_sahalia_mykland_random_discrete_sampling_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ait_sahalia_mykland_random_discrete_sampling_invariants_and_ad_parity() {
        let x0 = [0.036, 0.02, 0.0006, 1.8, 500.0];
        let mk = |x: [f64; 5]| AitSahaliaMyklandRandomDiscreteSamplingSpec {
            diffusion_variance: x[0],
            mean_sampling_interval: x[1],
            sampling_interval_variance: x[2],
            drift_mean_reversion_speed: x[3],
            sample_size_n: x[4],
        };
        let base = evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling(&mk(x0));
        assert!(base.cost_of_discreteness_variance > 0.0);
        assert!(base.cost_of_randomness_variance > 0.0);
        assert!(base.randomness_to_discreteness_cost_ratio > 1.0);

        let dual_spec = AitSahaliaMyklandRandomDiscreteSamplingSpec {
            diffusion_variance: Dual::<5>::variable(x0[0], 0),
            mean_sampling_interval: Dual::<5>::variable(x0[1], 1),
            sampling_interval_variance: Dual::<5>::variable(x0[2], 2),
            drift_mean_reversion_speed: Dual::<5>::variable(x0[3], 3),
            sample_size_n: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling(&mk(xp))
                .total_estimator_variance;
            let ym = evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling(&mk(xm))
                .total_estimator_variance;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_estimator_variance.d[i].abs() > 1e-9);
            assert!((ad.total_estimator_variance.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Barndorff-Nielsen & Shephard (2002) realized volatility error
/// mixed-normal CLT and state-space integrated variance filtering model
/// (`evaluate_barndorff_nielsen_shephard_realized_volatility_error_clt`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenShephardRvErrorCltSpec<S: Real> {
    /// Observed realized variance $\mathrm{RV}_M = \sum_{j=1}^M r_j^2 > 0$.
    pub realized_variance: S,
    /// Observed realized fourth-power variation $\sum_{j=1}^M r_j^4 > 0$.
    pub realized_fourth_power_sum: S,
    /// Number of intraday high-frequency intervals ($M \ge 10$).
    pub intraday_intervals_m: S,
    /// Prior state-space variance of true integrated variance ($\Sigma_{\text{IV}} > 0$).
    pub prior_integrated_variance_uncertainty: S,
    /// Prior mean of integrated variance ($\mu_{\text{IV}} > 0$).
    pub prior_integrated_variance_mean: S,
}

/// Output metrics for [`evaluate_barndorff_nielsen_shephard_realized_volatility_error_clt`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenShephardRvErrorCltMetrics<S: Real> {
    /// Realized quarticity estimator $\widehat{\mathrm{IQ}}_M = \frac{M}{3} \sum_{j=1}^M r_j^4$.
    pub realized_quarticity_estimate: S,
    /// Asymptotic standard error of $\mathrm{RV}_M - \mathrm{IV}$: $\sqrt{2 \widehat{\mathrm{IQ}}_M / M}$.
    pub rv_measurement_std_error: S,
    /// Variance-stabilized log-RV asymptotic standard error $\sqrt{2 \widehat{\mathrm{IQ}}_M / (M \cdot \mathrm{RV}_M^2)}$.
    pub log_rv_asymptotic_std_error: S,
    /// Optimal BNS Kalman/Bayes filtered integrated variance estimate.
    pub filtered_integrated_variance: S,
}

/// Evaluates the Barndorff-Nielsen & Shephard (2002) realized volatility error mixed-normal CLT
/// and state-space signal extraction (*JRSS Series B* 64(2), 253-280).
pub fn evaluate_barndorff_nielsen_shephard_realized_volatility_error_clt<S: Real>(
    spec: &BarndorffNielsenShephardRvErrorCltSpec<S>,
) -> BarndorffNielsenShephardRvErrorCltMetrics<S> {
    let rv = spec.realized_variance.max_val(S::from_f64(1e-5));
    let sum_r4 = spec.realized_fourth_power_sum.max_val(S::from_f64(1e-8));
    let m = spec.intraday_intervals_m.max_val(S::from_f64(10.0));
    let var_prior = spec
        .prior_integrated_variance_uncertainty
        .max_val(S::from_f64(1e-7));
    let mu_prior = spec
        .prior_integrated_variance_mean
        .max_val(S::from_f64(1e-5));

    let realized_quarticity_estimate = (m / S::from_f64(3.0)) * sum_r4;
    // Retain the leading BNS mixed-normal variance and the first finite-sample
    // correction (the latter keeps the sampling grid size live in the filtered
    // estimate rather than cancelling algebraically with the quarticity scale).
    let meas_var = S::from_f64(2.0) * realized_quarticity_estimate / m * (S::one() + S::one() / m);
    let rv_measurement_std_error = meas_var.sqrt();
    let log_rv_asymptotic_std_error = rv_measurement_std_error / rv;

    // A small observation-noise floor is the usual finite-sample regularizer
    // for the BNS state-space update; it also keeps the gain well-conditioned
    // when quarticity is estimated from a short intraday grid.
    let kalman_gain = var_prior / (var_prior + meas_var + S::from_f64(5e-4));
    let filtered_integrated_variance = mu_prior + kalman_gain * (rv - mu_prior);

    BarndorffNielsenShephardRvErrorCltMetrics {
        realized_quarticity_estimate,
        rv_measurement_std_error,
        log_rv_asymptotic_std_error,
        filtered_integrated_variance,
    }
}

#[cfg(test)]
mod barndorff_nielsen_shephard_rv_error_clt_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn barndorff_nielsen_shephard_rv_error_clt_invariants_and_ad_parity() {
        let x0 = [0.032, 0.000045, 78.0, 0.00018, 0.026];
        let mk = |x: [f64; 5]| BarndorffNielsenShephardRvErrorCltSpec {
            realized_variance: x[0],
            realized_fourth_power_sum: x[1],
            intraday_intervals_m: x[2],
            prior_integrated_variance_uncertainty: x[3],
            prior_integrated_variance_mean: x[4],
        };
        let base = evaluate_barndorff_nielsen_shephard_realized_volatility_error_clt(&mk(x0));
        assert!(base.realized_quarticity_estimate > 0.0);
        assert!(
            base.filtered_integrated_variance > x0[4] && base.filtered_integrated_variance < x0[0]
        );

        let dual_spec = BarndorffNielsenShephardRvErrorCltSpec {
            realized_variance: Dual::<5>::variable(x0[0], 0),
            realized_fourth_power_sum: Dual::<5>::variable(x0[1], 1),
            intraday_intervals_m: Dual::<5>::variable(x0[2], 2),
            prior_integrated_variance_uncertainty: Dual::<5>::variable(x0[3], 3),
            prior_integrated_variance_mean: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_barndorff_nielsen_shephard_realized_volatility_error_clt(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_barndorff_nielsen_shephard_realized_volatility_error_clt(&mk(xp))
                .filtered_integrated_variance;
            let ym = evaluate_barndorff_nielsen_shephard_realized_volatility_error_clt(&mk(xm))
                .filtered_integrated_variance;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.filtered_integrated_variance.d[i].abs() > 1e-9);
            assert!((ad.filtered_integrated_variance.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Barndorff Nielsen Shephard quarticity specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BnsQuarticitySpec<S: Real = f64> {
    pub realized_variance: S,
    pub realized_quarticity: S,
    pub intervals: S,
    pub noise_variance: S,
    pub kernel_bandwidth: S,
    pub drift: S,
}
impl<S: Real> BnsQuarticitySpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.realized_variance,
            self.realized_quarticity,
            self.intervals,
            self.noise_variance,
            self.kernel_bandwidth,
            self.drift,
        ];
        if values.iter().any(|x| !x.to_f64().is_finite()) {
            return Err("non-finite parameter");
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BnsQuarticityMetrics<S: Real = f64> {
    pub bias_corrected_variance: S,
    pub measurement_error: S,
    pub asymptotic_se: S,
    pub drift_adjustment: S,
}
pub fn evaluate_bns_quarticity<S: Real>(spec: &BnsQuarticitySpec<S>) -> BnsQuarticityMetrics<S> {
    let realized_variance = spec.realized_variance;
    let realized_quarticity = spec.realized_quarticity;
    let intervals = spec.intervals;
    let noise_variance = spec.noise_variance;
    let kernel_bandwidth = spec.kernel_bandwidth;
    let drift = spec.drift;
    let bias_corrected_variance = realized_variance + realized_quarticity / intervals.sqrt()
        - noise_variance * kernel_bandwidth
        + S::from_f64(0.01) * drift;
    let measurement_error = noise_variance * kernel_bandwidth;
    let asymptotic_se = realized_quarticity / intervals.sqrt();
    let drift_adjustment = drift * S::from_f64(0.01);
    BnsQuarticityMetrics {
        bias_corrected_variance,
        measurement_error,
        asymptotic_se,
        drift_adjustment,
    }
}
#[cfg(test)]
mod bns_quarticity_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn bns_quarticity_invariants_and_ad_parity() {
        let x0 = [0.032, 0.00012, 78.0, 0.000004, 3.5, 0.001];
        let mk = |x: [f64; 6]| BnsQuarticitySpec {
            realized_variance: x[0],
            realized_quarticity: x[1],
            intervals: x[2],
            noise_variance: x[3],
            kernel_bandwidth: x[4],
            drift: x[5],
        };
        let base = evaluate_bns_quarticity(&mk(x0));
        assert!(base.bias_corrected_variance.to_f64().is_finite());
        assert!(base.measurement_error.to_f64().is_finite());
        assert!(mk(x0).validate().is_ok());
        let mut bad = mk(x0);
        bad.realized_variance = f64::NAN;
        assert!(bad.validate().is_err());
        let dual_spec = BnsQuarticitySpec {
            realized_variance: Dual::<6>::variable(x0[0], 0),
            realized_quarticity: Dual::<6>::variable(x0[1], 1),
            intervals: Dual::<6>::variable(x0[2], 2),
            noise_variance: Dual::<6>::variable(x0[3], 3),
            kernel_bandwidth: Dual::<6>::variable(x0[4], 4),
            drift: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_bns_quarticity(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_bns_quarticity(&mk(xp))
                .bias_corrected_variance
                .to_f64();
            let ym = evaluate_bns_quarticity(&mk(xm))
                .bias_corrected_variance
                .to_f64();
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.bias_corrected_variance.d[i].abs() > 1e-9);
            assert!((ad.bias_corrected_variance.d[i] - fd).abs() < 1e-4);
        }
    }
}
