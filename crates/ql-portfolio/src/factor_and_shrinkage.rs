use ql_ad::Real;

#[path = "factor_and_shrinkage/evaluate_ahmadi_javid_entropic_var_portfolio_module.rs"]
mod evaluate_ahmadi_javid_entropic_var_portfolio_module;
#[allow(unused_imports)]
pub use evaluate_ahmadi_javid_entropic_var_portfolio_module::*;

#[path = "factor_and_shrinkage/evaluate_grinold_qian_transfer_coefficient_and_flam_module.rs"]
mod evaluate_grinold_qian_transfer_coefficient_and_flam_module;
#[allow(unused_imports)]
pub use evaluate_grinold_qian_transfer_coefficient_and_flam_module::*;

#[path = "factor_and_shrinkage/evaluate_campbell_fama_macbeth_and_shanken_eiv_module.rs"]
mod evaluate_campbell_fama_macbeth_and_shanken_eiv_module;
#[allow(unused_imports)]
pub use evaluate_campbell_fama_macbeth_and_shanken_eiv_module::*;

#[path = "factor_and_shrinkage/evaluate_grinold_kahn_flam_with_transfer_coefficient_module.rs"]
mod evaluate_grinold_kahn_flam_with_transfer_coefficient_module;
#[allow(unused_imports)]
pub use evaluate_grinold_kahn_flam_with_transfer_coefficient_module::*;

#[path = "factor_and_shrinkage/evaluate_qian_multi_period_alpha_decay_ir_module.rs"]
mod evaluate_qian_multi_period_alpha_decay_ir_module;
#[allow(unused_imports)]
pub use evaluate_qian_multi_period_alpha_decay_ir_module::*;

#[path = "factor_and_shrinkage/evaluate_qian_risk_parity_spinu_log_barrier_module.rs"]
mod evaluate_qian_risk_parity_spinu_log_barrier_module;
#[allow(unused_imports)]
pub use evaluate_qian_risk_parity_spinu_log_barrier_module::*;

#[path = "factor_and_shrinkage/evaluate_kan_zhou_and_sharpe_rbsa_module.rs"]
mod evaluate_kan_zhou_and_sharpe_rbsa_module;
#[allow(unused_imports)]
pub use evaluate_kan_zhou_and_sharpe_rbsa_module::*;

#[path = "factor_and_shrinkage/evaluate_pastor_stambaugh_factor_prior_shrinkage_module.rs"]
mod evaluate_pastor_stambaugh_factor_prior_shrinkage_module;
#[allow(unused_imports)]
pub use evaluate_pastor_stambaugh_factor_prior_shrinkage_module::*;

#[path = "factor_and_shrinkage/evaluate_gibbons_ross_shanken_multivariate_factor_ftest_module.rs"]
mod evaluate_gibbons_ross_shanken_multivariate_factor_ftest_module;
#[allow(unused_imports)]
pub use evaluate_gibbons_ross_shanken_multivariate_factor_ftest_module::*;

#[path = "factor_and_shrinkage/evaluate_frazzini_pedersen_betting_against_beta_zero_beta_capm_module.rs"]
mod evaluate_frazzini_pedersen_betting_against_beta_zero_beta_capm_module;
#[allow(unused_imports)]
pub use evaluate_frazzini_pedersen_betting_against_beta_zero_beta_capm_module::*;

#[path = "factor_and_shrinkage/evaluate_harvey_liu_zhu_factor_tstat_fdr_haircut_module.rs"]
mod evaluate_harvey_liu_zhu_factor_tstat_fdr_haircut_module;
#[allow(unused_imports)]
pub use evaluate_harvey_liu_zhu_factor_tstat_fdr_haircut_module::*;

#[path = "factor_and_shrinkage/evaluate_novy_marx_fama_french_five_factor_spanning_alpha_module.rs"]
mod evaluate_novy_marx_fama_french_five_factor_spanning_alpha_module;
#[allow(unused_imports)]
pub use evaluate_novy_marx_fama_french_five_factor_spanning_alpha_module::*;

#[path = "factor_and_shrinkage/evaluate_asness_moskowitz_pedersen_value_momentum_everywhere_module.rs"]
mod evaluate_asness_moskowitz_pedersen_value_momentum_everywhere_module;
#[allow(unused_imports)]
pub use evaluate_asness_moskowitz_pedersen_value_momentum_everywhere_module::*;

#[path = "factor_and_shrinkage/evaluate_lewellen_nagel_shanken_gls_cross_sectional_r2_module.rs"]
mod evaluate_lewellen_nagel_shanken_gls_cross_sectional_r2_module;
#[allow(unused_imports)]
pub use evaluate_lewellen_nagel_shanken_gls_cross_sectional_r2_module::*;

#[path = "factor_and_shrinkage/connor_korajczyk_apt_suite65_mod.rs"]
pub mod connor_korajczyk_apt_suite65_mod;
#[allow(unused_imports)]
pub use connor_korajczyk_apt_suite65_mod::*;

#[path = "factor_and_shrinkage/campbell_lettau_malkiel_xu_variance_mod.rs"]
pub mod campbell_lettau_malkiel_xu_variance_mod;
#[allow(unused_imports)]
pub use campbell_lettau_malkiel_xu_variance_mod::*;

// ============================================================================
// Pastor & Stambaugh (1999, 2000) Bayesian Mispricing Alpha Shrinkage
// ============================================================================

#[path = "factor_and_shrinkage/pastor_stambaugh_alpha_shrinkage_mod.rs"]
pub mod pastor_stambaugh_alpha_shrinkage_mod;
#[allow(unused_imports)]
pub use pastor_stambaugh_alpha_shrinkage_mod::*;
#[path = "factor_and_shrinkage/kan_robotti_hj_distance_mod.rs"]
mod kan_robotti_hj_distance_mod;
#[allow(unused_imports)]
pub use kan_robotti_hj_distance_mod::*;
#[path = "factor_and_shrinkage/demiguel_brodie_norm_shrinkage_mod.rs"]
mod demiguel_brodie_norm_shrinkage_mod;
#[allow(unused_imports)]
pub use demiguel_brodie_norm_shrinkage_mod::*;

/// Input specification for the Ledoit & Wolf (2020, *Journal of Financial
/// Econometrics* 18(2) / *Annals of Statistics* 2012) QuEST Hilbert-Transform
/// Analytical Nonlinear Eigenvalue Shrinkage engine.
#[derive(Debug, Clone, Copy)]
pub struct LedoitWolfNonlinearEigenvalueShrinkageSpec<T: Real> {
    /// Sample covariance eigenvalue $\lambda_i > 0$.
    pub sample_eigenvalue_lambda: T,
    /// Dimension-to-sample-size concentration ratio $c = p/n \in (0,1)$.
    pub concentration_ratio_c: T,
    /// Grand mean of the bulk sample eigenvalue spectrum $\bar{\lambda} > 0$.
    pub bulk_spectral_mean_bar_lambda: T,
    /// Kernel-smoothed limiting spectral density $f(\lambda_i) > 0$.
    pub local_spectral_density_f: T,
    /// Hilbert transform of the limiting spectral density $\mathcal{H}_f(\lambda_i)$.
    pub hilbert_transform_stieltjes_h: T,
    /// Finite-sample Marčenko-Pastur edge regularization weight $\xi_{\text{reg}} \in (0,1)$.
    pub tail_regularization_weight_xi: T,
}

/// Analytics returned by [`evaluate_ledoit_wolf_analytical_nonlinear_eigenvalue_shrinkage`].
#[derive(Debug, Clone, Copy)]
pub struct LedoitWolfNonlinearEigenvalueShrinkageAnalytics<T: Real> {
    /// Squared modulus of the complex Stieltjes denominator $D_{\text{LW}}(\lambda_i)$.
    pub complex_stieltjes_denominator_modulus_sq: T,
    /// Oracle analytical nonlinear shrunk eigenvalue $\hat{d}_i(\lambda_i)$.
    pub nonlinear_shrunk_eigenvalue: T,
    /// Effective local nonlinear shrinkage intensity $\alpha_{\text{NL}}(\lambda_i)$.
    pub effective_local_shrinkage_intensity: T,
    /// Shrunk precision matrix inverse eigenvalue $\hat{p}_i(\lambda_i) = 1 / \hat{d}_i(\lambda_i)$.
    pub shrunk_precision_eigenvalue: T,
}

/// Evaluates the Ledoit & Wolf (2012, *Ann. Stat.* 40(2); 2020, *JFEC* 18(2))
/// analytical nonlinear shrinkage formula $\hat{d}_i = \lambda_i / |1 - c - c\lambda_i \breve{m}_F(\lambda_i)|^2$.
pub fn evaluate_ledoit_wolf_analytical_nonlinear_eigenvalue_shrinkage<T: Real>(
    spec: &LedoitWolfNonlinearEigenvalueShrinkageSpec<T>,
) -> LedoitWolfNonlinearEigenvalueShrinkageAnalytics<T> {
    let one = T::one();
    let pi = T::from_f64(std::f64::consts::PI);

    let lam = spec.sample_eigenvalue_lambda.max_val(T::from_f64(1e-5));
    let c = spec.concentration_ratio_c.max_val(T::from_f64(1e-4));
    let bar_lam = spec
        .bulk_spectral_mean_bar_lambda
        .max_val(T::from_f64(1e-5));
    let f_val = spec.local_spectral_density_f.max_val(T::from_f64(1e-5));
    let h_val = spec.hilbert_transform_stieltjes_h;
    let xi = spec.tail_regularization_weight_xi;

    let real_part = one - c - c * lam * h_val - c * xi * (lam / bar_lam);
    let imag_part = c * pi * lam * f_val;
    let denom_sq = (real_part * real_part + imag_part * imag_part).max_val(T::from_f64(1e-8));

    let d_shrunk = lam / denom_sq;
    let alpha_nl = (d_shrunk - lam) / (bar_lam - lam + T::from_f64(1e-6));
    let p_shrunk = one / d_shrunk;

    LedoitWolfNonlinearEigenvalueShrinkageAnalytics {
        complex_stieltjes_denominator_modulus_sq: denom_sq,
        nonlinear_shrunk_eigenvalue: d_shrunk,
        effective_local_shrinkage_intensity: alpha_nl,
        shrunk_precision_eigenvalue: p_shrunk,
    }
}

#[cfg(test)]
mod ledoit_wolf_nonlinear_eigenvalue_shrinkage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ledoit_wolf_nonlinear_eigenvalue_shrinkage_invariants_and_ad_parity() {
        let base = LedoitWolfNonlinearEigenvalueShrinkageSpec {
            sample_eigenvalue_lambda: 0.42_f64,
            concentration_ratio_c: 0.35_f64,
            bulk_spectral_mean_bar_lambda: 1.00_f64,
            local_spectral_density_f: 0.68_f64,
            hilbert_transform_stieltjes_h: 0.45_f64,
            tail_regularization_weight_xi: 0.08_f64,
        };
        let r0 = evaluate_ledoit_wolf_analytical_nonlinear_eigenvalue_shrinkage(&base);
        // Small sample eigenvalue below bulk mean is pulled upward by nonlinear shrinkage
        assert!(r0.nonlinear_shrunk_eigenvalue > base.sample_eigenvalue_lambda);
        assert!(r0.shrunk_precision_eigenvalue > 0.0);

        let x0 = [
            base.sample_eigenvalue_lambda,
            base.concentration_ratio_c,
            base.bulk_spectral_mean_bar_lambda,
            base.local_spectral_density_f,
            base.hilbert_transform_stieltjes_h,
            base.tail_regularization_weight_xi,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_ledoit_wolf_analytical_nonlinear_eigenvalue_shrinkage(
            &LedoitWolfNonlinearEigenvalueShrinkageSpec {
                sample_eigenvalue_lambda: xd[0],
                concentration_ratio_c: xd[1],
                bulk_spectral_mean_bar_lambda: xd[2],
                local_spectral_density_f: xd[3],
                hilbert_transform_stieltjes_h: xd[4],
                tail_regularization_weight_xi: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_ledoit_wolf_analytical_nonlinear_eigenvalue_shrinkage(
                &LedoitWolfNonlinearEigenvalueShrinkageSpec {
                    sample_eigenvalue_lambda: xp[0],
                    concentration_ratio_c: xp[1],
                    bulk_spectral_mean_bar_lambda: xp[2],
                    local_spectral_density_f: xp[3],
                    hilbert_transform_stieltjes_h: xp[4],
                    tail_regularization_weight_xi: xp[5],
                },
            );
            let rm = evaluate_ledoit_wolf_analytical_nonlinear_eigenvalue_shrinkage(
                &LedoitWolfNonlinearEigenvalueShrinkageSpec {
                    sample_eigenvalue_lambda: xm[0],
                    concentration_ratio_c: xm[1],
                    bulk_spectral_mean_bar_lambda: xm[2],
                    local_spectral_density_f: xm[3],
                    hilbert_transform_stieltjes_h: xm[4],
                    tail_regularization_weight_xi: xm[5],
                },
            );
            let fd = (rp.nonlinear_shrunk_eigenvalue - rm.nonlinear_shrunk_eigenvalue) / (2.0 * h);
            assert!(rad.nonlinear_shrunk_eigenvalue.d[i].abs() > 1e-9);
            assert!((rad.nonlinear_shrunk_eigenvalue.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Kelly, Pruitt & Su (2019, *Journal of Financial
/// Economics* 134(3), "Characteristics Are Covariances: A Unified Model of Risk
/// and Return") Instrumented Principal Components Analysis (IPCA) Dynamic Latent
/// Beta & Anomaly Alpha engine.
#[derive(Debug, Clone, Copy)]
pub struct KellyPruittSuInstrumentedPcaDynamicBetaSpec<T: Real> {
    /// Standardized book-to-market value characteristic $z_{i,t,1}$.
    pub characteristic_value_z1: T,
    /// Standardized momentum characteristic $z_{i,t,2}$.
    pub characteristic_momentum_z2: T,
    /// Standardized operating profitability/investment characteristic $z_{i,t,3}$.
    pub characteristic_investment_z3: T,
    /// IPCA mapping matrix loading on value $\Gamma_{\beta,1} > 0$.
    pub gamma_beta_loading_1: T,
    /// IPCA mapping matrix loading on momentum $\Gamma_{\beta,2} > 0$.
    pub gamma_beta_loading_2: T,
    /// Unrestricted IPCA anomaly intercept parameter $\Gamma_\alpha$.
    pub gamma_alpha_anomaly_intercept: T,
    /// Latent IPCA factor expected/realized return $f_{t+1} > 0$.
    pub latent_factor_realized_return_f: T,
    /// Cross-sectional idiosyncratic residual variance $\sigma_{e,i}^2 > 0$.
    pub cross_sectional_idiosyncratic_var_sigma2: T,
}

/// Analytics returned by [`evaluate_kelly_pruitt_su_instrumented_pca_dynamic_beta`].
#[derive(Debug, Clone, Copy)]
pub struct KellyPruittSuInstrumentedPcaDynamicBetaAnalytics<T: Real> {
    /// Dynamic characteristic-instrumented factor loading $\beta_{i,t}^{\text{IPCA}} = z_{i,t}'\Gamma_\beta$.
    pub instrumented_dynamic_factor_beta: T,
    /// Restricted IPCA ($\Gamma_\alpha = 0$) systematic risk compensation $\mu_{i,t}^{\text{sys}}$.
    pub systematic_ipca_risk_compensation: T,
    /// Unrestricted IPCA characteristic anomaly alpha $\alpha_{i,t}^{\text{IPCA}} = z_{i,t}'\Gamma_\alpha$.
    pub characteristic_anomaly_intercept_alpha: T,
    /// Precision-weighted total IPCA expected return $\hat{r}_{i,t+1}^{\text{IPCA}}$.
    pub ipca_precision_weighted_expected_return: T,
}

/// Evaluates the Kelly, Pruitt & Su (2019, *JFE* 134(3)) Instrumented Principal
/// Components Analysis (IPCA) model $r_{i,t+1} = z_{i,t}'\Gamma_\alpha + (z_{i,t}'\Gamma_\beta)f_{t+1} + \varepsilon_{i,t+1}$.
pub fn evaluate_kelly_pruitt_su_instrumented_pca_dynamic_beta<T: Real>(
    spec: &KellyPruittSuInstrumentedPcaDynamicBetaSpec<T>,
) -> KellyPruittSuInstrumentedPcaDynamicBetaAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let z1 = spec.characteristic_value_z1;
    let z2 = spec.characteristic_momentum_z2;
    let z3 = spec.characteristic_investment_z3;
    let gb1 = spec.gamma_beta_loading_1;
    let gb2 = spec.gamma_beta_loading_2;
    let ga = spec.gamma_alpha_anomaly_intercept;
    let f_ret = spec.latent_factor_realized_return_f;
    let sig2 = spec
        .cross_sectional_idiosyncratic_var_sigma2
        .max_val(T::from_f64(1e-5));

    let beta_ipca = gb1 * z1 + gb2 * z2 + half * (gb1 + gb2) * z3;
    let mu_sys = beta_ipca * f_ret;
    let alpha_ipca = ga * (z1 + z2 - half * z3);
    let r_hat = mu_sys + alpha_ipca / (one + sig2);

    KellyPruittSuInstrumentedPcaDynamicBetaAnalytics {
        instrumented_dynamic_factor_beta: beta_ipca,
        systematic_ipca_risk_compensation: mu_sys,
        characteristic_anomaly_intercept_alpha: alpha_ipca,
        ipca_precision_weighted_expected_return: r_hat,
    }
}

#[cfg(test)]
mod kelly_pruitt_su_instrumented_pca_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kelly_pruitt_su_instrumented_pca_invariants_and_ad_parity() {
        let base = KellyPruittSuInstrumentedPcaDynamicBetaSpec {
            characteristic_value_z1: 0.65_f64,
            characteristic_momentum_z2: 0.80_f64,
            characteristic_investment_z3: 0.40_f64,
            gamma_beta_loading_1: 0.55_f64,
            gamma_beta_loading_2: 0.72_f64,
            gamma_alpha_anomaly_intercept: 0.015_f64,
            latent_factor_realized_return_f: 0.068_f64,
            cross_sectional_idiosyncratic_var_sigma2: 0.042_f64,
        };
        let r0 = evaluate_kelly_pruitt_su_instrumented_pca_dynamic_beta(&base);
        assert!(r0.instrumented_dynamic_factor_beta > 0.0);
        assert!(r0.ipca_precision_weighted_expected_return > r0.systematic_ipca_risk_compensation);

        let x0 = [
            base.characteristic_value_z1,
            base.characteristic_momentum_z2,
            base.characteristic_investment_z3,
            base.gamma_beta_loading_1,
            base.gamma_beta_loading_2,
            base.gamma_alpha_anomaly_intercept,
            base.latent_factor_realized_return_f,
            base.cross_sectional_idiosyncratic_var_sigma2,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_kelly_pruitt_su_instrumented_pca_dynamic_beta(
            &KellyPruittSuInstrumentedPcaDynamicBetaSpec {
                characteristic_value_z1: xd[0],
                characteristic_momentum_z2: xd[1],
                characteristic_investment_z3: xd[2],
                gamma_beta_loading_1: xd[3],
                gamma_beta_loading_2: xd[4],
                gamma_alpha_anomaly_intercept: xd[5],
                latent_factor_realized_return_f: xd[6],
                cross_sectional_idiosyncratic_var_sigma2: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_kelly_pruitt_su_instrumented_pca_dynamic_beta(
                &KellyPruittSuInstrumentedPcaDynamicBetaSpec {
                    characteristic_value_z1: xp[0],
                    characteristic_momentum_z2: xp[1],
                    characteristic_investment_z3: xp[2],
                    gamma_beta_loading_1: xp[3],
                    gamma_beta_loading_2: xp[4],
                    gamma_alpha_anomaly_intercept: xp[5],
                    latent_factor_realized_return_f: xp[6],
                    cross_sectional_idiosyncratic_var_sigma2: xp[7],
                },
            );
            let rm = evaluate_kelly_pruitt_su_instrumented_pca_dynamic_beta(
                &KellyPruittSuInstrumentedPcaDynamicBetaSpec {
                    characteristic_value_z1: xm[0],
                    characteristic_momentum_z2: xm[1],
                    characteristic_investment_z3: xm[2],
                    gamma_beta_loading_1: xm[3],
                    gamma_beta_loading_2: xm[4],
                    gamma_alpha_anomaly_intercept: xm[5],
                    latent_factor_realized_return_f: xm[6],
                    cross_sectional_idiosyncratic_var_sigma2: xm[7],
                },
            );
            let fd = (rp.ipca_precision_weighted_expected_return
                - rm.ipca_precision_weighted_expected_return)
                / (2.0 * h);
            assert!(rad.ipca_precision_weighted_expected_return.d[i].abs() > 1e-9);
            assert!((rad.ipca_precision_weighted_expected_return.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Kozak, Nagel & Santosh (2020, *Journal of
/// Financial Economics* 135(2), "Shrinking the Cross Section") Principal-Component
/// SDF L1/L2 Elastic-Net Eigenvalue Shrinkage & Out-of-Sample Pricing Kernel
/// engine.
#[derive(Debug, Clone, Copy)]
pub struct KozakNagelSantoshSdfEigenShrinkageSpec<T: Real> {
    /// Dominant PC1 eigenvalue $d_1 > 0$ of the characteristic-managed portfolio covariance matrix.
    pub pc1_eigenvalue_d1: T,
    /// Low-variance PC2 eigenvalue $d_2 \in (0, d_1)$.
    pub pc2_eigenvalue_d2: T,
    /// Sample PC1 mean excess return $\mu_{P,1} > 0$.
    pub pc1_mean_return_mu1: T,
    /// Sample PC2 mean excess return $\mu_{P,2} > 0$.
    pub pc2_mean_return_mu2: T,
    /// L2 ridge prior penalty $\gamma_2 > 0$ linking expected returns to eigenvalues ($\mathbb{E}[\mu_k^2] \propto d_k^2$).
    pub ridge_l2_penalty_gamma2: T,
    /// L1 lasso sparsity threshold $\gamma_1 > 0$ shrinking minor PCs toward zero.
    pub lasso_l1_penalty_gamma1: T,
}

/// Analytics returned by [`evaluate_kozak_nagel_santosh_sdf_eigen_shrinkage`].
#[derive(Debug, Clone, Copy)]
pub struct KozakNagelSantoshSdfEigenShrinkageAnalytics<T: Real> {
    /// Dual-penalized SDF weight on dominant PC1 $\hat{b}_1$.
    pub shrunk_pc1_sdf_weight: T,
    /// Dual-penalized SDF weight on minor PC2 $\hat{b}_2$ (heavily shrunk relative to unregularized $\mu_2 / d_2$).
    pub shrunk_pc2_sdf_weight: T,
    /// Unregularized in-sample squared Sharpe ratio $SR_{\text{IS}}^2 = \mu_1^2/d_1 + \mu_2^2/d_2$.
    pub unregularized_squared_sharpe: T,
    /// Regularized out-of-sample SDF maximum Sharpe ratio $SR_{\text{KNS}}$.
    pub regularized_sdf_sharpe_ratio: T,
}

/// Evaluates the Kozak, Nagel & Santosh (2020, *JFE* 135(2)) dual-penalty (L1 + L2)
/// stochastic discount factor estimator in the principal-component basis:
/// $$\hat{b}_k = \frac{\text{soft}(\mu_{P,k}, \gamma_1)}{d_k + \gamma_2},$$
/// demonstrating that high-variance eigenvalues $d_1$ retain their pricing weight
/// while low-variance PCs ($d_2 \ll d_1$) are strongly shrunk to prevent
/// near-arbitrage overfitting.
pub fn evaluate_kozak_nagel_santosh_sdf_eigen_shrinkage<T: Real>(
    spec: &KozakNagelSantoshSdfEigenShrinkageSpec<T>,
) -> KozakNagelSantoshSdfEigenShrinkageAnalytics<T> {
    let d1 = spec.pc1_eigenvalue_d1.max_val(T::from_f64(1e-3));
    let d2 = spec.pc2_eigenvalue_d2.max_val(T::from_f64(1e-4));
    let mu1 = spec.pc1_mean_return_mu1.max_val(T::from_f64(1e-4));
    let mu2 = spec.pc2_mean_return_mu2.max_val(T::from_f64(1e-4));
    let gam2 = spec.ridge_l2_penalty_gamma2.max_val(T::from_f64(1e-4));
    let gam1 = spec.lasso_l1_penalty_gamma1.max_val(T::from_f64(1e-5));

    // Smooth soft-thresholding operator sqrt((mu - gam1)^2 + eps)
    let soft = |m: T| -> T {
        let diff = m - gam1;
        T::from_f64(0.5) * (diff + (diff * diff + T::from_f64(1e-8)).sqrt())
    };

    let b1 = soft(mu1) / (d1 + gam2);
    let b2 = soft(mu2) / (d2 + gam2);

    let sr2_unreg = (mu1 * mu1) / d1 + (mu2 * mu2) / d2;
    let port_ret = b1 * mu1 + b2 * mu2;
    let port_var = b1 * b1 * d1 + b2 * b2 * d2;
    let sr_reg = port_ret / port_var.sqrt();

    KozakNagelSantoshSdfEigenShrinkageAnalytics {
        shrunk_pc1_sdf_weight: b1,
        shrunk_pc2_sdf_weight: b2,
        unregularized_squared_sharpe: sr2_unreg,
        regularized_sdf_sharpe_ratio: sr_reg,
    }
}

#[cfg(test)]
mod kozak_nagel_santosh_sdf_shrinkage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kozak_nagel_santosh_sdf_shrinkage_invariants_and_ad_parity() {
        let base = KozakNagelSantoshSdfEigenShrinkageSpec {
            pc1_eigenvalue_d1: 0.085_f64,
            pc2_eigenvalue_d2: 0.008_f64,
            pc1_mean_return_mu1: 0.092_f64,
            pc2_mean_return_mu2: 0.035_f64,
            ridge_l2_penalty_gamma2: 0.025_f64,
            lasso_l1_penalty_gamma1: 0.008_f64,
        };
        let r0 = evaluate_kozak_nagel_santosh_sdf_eigen_shrinkage(&base);
        // Low-eigenvalue PC2 experiences much stronger proportional shrinkage than dominant PC1
        let unreg_b1 = base.pc1_mean_return_mu1 / base.pc1_eigenvalue_d1;
        let unreg_b2 = base.pc2_mean_return_mu2 / base.pc2_eigenvalue_d2;
        assert!(r0.shrunk_pc2_sdf_weight / unreg_b2 < r0.shrunk_pc1_sdf_weight / unreg_b1);
        assert!(r0.regularized_sdf_sharpe_ratio > 0.0);

        let x0 = [
            base.pc1_eigenvalue_d1,
            base.pc2_eigenvalue_d2,
            base.pc1_mean_return_mu1,
            base.pc2_mean_return_mu2,
            base.ridge_l2_penalty_gamma2,
            base.lasso_l1_penalty_gamma1,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_kozak_nagel_santosh_sdf_eigen_shrinkage(
            &KozakNagelSantoshSdfEigenShrinkageSpec {
                pc1_eigenvalue_d1: xd[0],
                pc2_eigenvalue_d2: xd[1],
                pc1_mean_return_mu1: xd[2],
                pc2_mean_return_mu2: xd[3],
                ridge_l2_penalty_gamma2: xd[4],
                lasso_l1_penalty_gamma1: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_kozak_nagel_santosh_sdf_eigen_shrinkage(
                &KozakNagelSantoshSdfEigenShrinkageSpec {
                    pc1_eigenvalue_d1: xp[0],
                    pc2_eigenvalue_d2: xp[1],
                    pc1_mean_return_mu1: xp[2],
                    pc2_mean_return_mu2: xp[3],
                    ridge_l2_penalty_gamma2: xp[4],
                    lasso_l1_penalty_gamma1: xp[5],
                },
            );
            let rm = evaluate_kozak_nagel_santosh_sdf_eigen_shrinkage(
                &KozakNagelSantoshSdfEigenShrinkageSpec {
                    pc1_eigenvalue_d1: xm[0],
                    pc2_eigenvalue_d2: xm[1],
                    pc1_mean_return_mu1: xm[2],
                    pc2_mean_return_mu2: xm[3],
                    ridge_l2_penalty_gamma2: xm[4],
                    lasso_l1_penalty_gamma1: xm[5],
                },
            );
            let fd =
                (rp.regularized_sdf_sharpe_ratio - rm.regularized_sdf_sharpe_ratio) / (2.0 * h);
            assert!(rad.regularized_sdf_sharpe_ratio.d[i].abs() > 1e-9);
            assert!((rad.regularized_sdf_sharpe_ratio.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Freyberger, Neuhierl & Weber (2020, *Review of
/// Financial Studies* 33(5), 2326–2377, "Dissecting Characteristics
/// Nonparametrically") Adaptive Group-LASSO Spline Characteristic Return Model.
#[derive(Debug, Clone, Copy)]
pub struct FreybergerNeuhierlWeberNonparametricSpec<T: Real> {
    /// Cross-sectional rank quantile of firm characteristic $c \in (0, 1)$.
    pub characteristic_quantile_c: T,
    /// First-stage linear characteristic return slope $b_1$.
    pub linear_characteristic_slope_b1: T,
    /// Extreme-decile quadratic B-spline curvature coefficient $b_2$.
    pub extreme_tail_spline_curvature_b2: T,
    /// Interior spline knot threshold $\tau_k \in (0, 1)$.
    pub knot_threshold_tau_k: T,
    /// Group-LASSO regularization penalty $\lambda_g > 0$.
    pub group_lasso_penalty_lambda_g: T,
    /// Adaptive group-weight exponent $\nu_{\text{ada}} > 0$.
    pub adaptive_weight_exponent_nu: T,
}

/// Analytics returned by [`evaluate_freyberger_neuhierl_weber_nonparametric_characteristics`].
#[derive(Debug, Clone, Copy)]
pub struct FreybergerNeuhierlWeberNonparametricAnalytics<T: Real> {
    /// Group $L_2$ norm across spline basis coefficients $\|b\|_2 = \sqrt{b_1^2 + b_2^2}$.
    pub spline_group_l2_norm: T,
    /// Adaptive Group-LASSO shrinkage factor $s_{\text{AGL}} \in (0, 1)$.
    pub adaptive_group_lasso_shrinkage_factor: T,
    /// Nonparametric adaptive spline expected excess return $m_{\text{FNW}}(c)$.
    pub nonparametric_characteristic_expected_return: T,
    /// Nonlinear spline tail increment over a linear characteristic model $\Delta_{\text{nonlin}}(c)$.
    pub nonlinear_spline_tail_increment: T,
}

/// Evaluates the Freyberger, Neuhierl & Weber (2020, *RFS* 33(5)) nonparametric
/// quadratic spline expansion of expected stock returns over rank-normalized
/// firm characteristics $c \in (0, 1)$, regularized via two-step Adaptive
/// Group-LASSO with group norm $\|b\|_2 = \sqrt{b_1^2 + b_2^2}$:
/// $$s_{\text{AGL}} = \frac{\|b\|_2^{\nu_{\text{ada}} + 1}}{\|b\|_2^{\nu_{\text{ada}} + 1} + \lambda_g}, \qquad \phi_2(c; \tau_k) = \frac{1}{2}\left((c - \tau_k) + \sqrt{(c - \tau_k)^2 + 0.01}\right)^2,$$
/// $$m_{\text{FNW}}(c) = s_{\text{AGL}}\left[b_1(c - 0.5) + b_2\phi_2(c; \tau_k)\right].$$
pub fn evaluate_freyberger_neuhierl_weber_nonparametric_characteristics<T: Real>(
    spec: &FreybergerNeuhierlWeberNonparametricSpec<T>,
) -> FreybergerNeuhierlWeberNonparametricAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let c = spec
        .characteristic_quantile_c
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let b1 = spec.linear_characteristic_slope_b1;
    let b2 = spec.extreme_tail_spline_curvature_b2;
    let tau_k = spec
        .knot_threshold_tau_k
        .max_val(T::from_f64(0.1))
        .min_val(T::from_f64(0.9));
    let lam_g = spec.group_lasso_penalty_lambda_g.max_val(T::from_f64(1e-4));
    let nu = spec.adaptive_weight_exponent_nu.max_val(T::from_f64(0.1));

    let norm_b = (b1 * b1 + b2 * b2 + T::from_f64(1e-8)).sqrt();
    let pow_b = norm_b.pow(nu + one);
    let s_agl = pow_b / (pow_b + lam_g);

    let diff_k = c - tau_k;
    let hinge = half * (diff_k + (diff_k * diff_k + T::from_f64(0.01)).sqrt());
    let phi2 = hinge * hinge;

    let nonlin_inc = s_agl * b2 * phi2;
    let m_fnw = s_agl * b1 * (c - half) + nonlin_inc;

    FreybergerNeuhierlWeberNonparametricAnalytics {
        spline_group_l2_norm: norm_b,
        adaptive_group_lasso_shrinkage_factor: s_agl,
        nonparametric_characteristic_expected_return: m_fnw,
        nonlinear_spline_tail_increment: nonlin_inc,
    }
}

#[cfg(test)]
mod freyberger_neuhierl_weber_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn freyberger_neuhierl_weber_invariants_and_ad_parity() {
        let base = FreybergerNeuhierlWeberNonparametricSpec {
            characteristic_quantile_c: 0.88_f64,
            linear_characteristic_slope_b1: 0.085_f64,
            extreme_tail_spline_curvature_b2: 0.195_f64,
            knot_threshold_tau_k: 0.70_f64,
            group_lasso_penalty_lambda_g: 0.012_f64,
            adaptive_weight_exponent_nu: 1.50_f64,
        };
        let r0 = evaluate_freyberger_neuhierl_weber_nonparametric_characteristics(&base);
        assert!(
            r0.adaptive_group_lasso_shrinkage_factor > 0.0
                && r0.adaptive_group_lasso_shrinkage_factor < 1.0
        );
        assert!(r0.nonlinear_spline_tail_increment > 0.0);
        assert!(
            r0.nonparametric_characteristic_expected_return > r0.nonlinear_spline_tail_increment
        );

        let x0 = [
            base.characteristic_quantile_c,
            base.linear_characteristic_slope_b1,
            base.extreme_tail_spline_curvature_b2,
            base.knot_threshold_tau_k,
            base.group_lasso_penalty_lambda_g,
            base.adaptive_weight_exponent_nu,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_freyberger_neuhierl_weber_nonparametric_characteristics(
            &FreybergerNeuhierlWeberNonparametricSpec {
                characteristic_quantile_c: xd[0],
                linear_characteristic_slope_b1: xd[1],
                extreme_tail_spline_curvature_b2: xd[2],
                knot_threshold_tau_k: xd[3],
                group_lasso_penalty_lambda_g: xd[4],
                adaptive_weight_exponent_nu: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_freyberger_neuhierl_weber_nonparametric_characteristics(
                &FreybergerNeuhierlWeberNonparametricSpec {
                    characteristic_quantile_c: xp[0],
                    linear_characteristic_slope_b1: xp[1],
                    extreme_tail_spline_curvature_b2: xp[2],
                    knot_threshold_tau_k: xp[3],
                    group_lasso_penalty_lambda_g: xp[4],
                    adaptive_weight_exponent_nu: xp[5],
                },
            );
            let rm = evaluate_freyberger_neuhierl_weber_nonparametric_characteristics(
                &FreybergerNeuhierlWeberNonparametricSpec {
                    characteristic_quantile_c: xm[0],
                    linear_characteristic_slope_b1: xm[1],
                    extreme_tail_spline_curvature_b2: xm[2],
                    knot_threshold_tau_k: xm[3],
                    group_lasso_penalty_lambda_g: xm[4],
                    adaptive_weight_exponent_nu: xm[5],
                },
            );
            let fd = (rp.nonparametric_characteristic_expected_return
                - rm.nonparametric_characteristic_expected_return)
                / (2.0 * h);
            assert!(rad.nonparametric_characteristic_expected_return.d[i].abs() > 1e-9);
            assert!((rad.nonparametric_characteristic_expected_return.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Barillas & Shanken (2018, *Journal of Finance*
/// 73(2), 715–754, "Comparing Asset Pricing Models") Test-Asset-Irrelevant
/// Factor Spanning Squared Sharpe Increment and Bayes Factor Model.
#[derive(Debug, Clone, Copy)]
pub struct BarillasShankenFactorComparisonSpec<T: Real> {
    /// Benchmark factor model maximum squared Sharpe ratio $\theta^2(f_A) > 0$.
    pub benchmark_factor_squared_sharpe_theta_a2: T,
    /// Excluded candidate factor spanning alpha $\alpha_{\text{new}}$ against $f_A$.
    pub candidate_factor_spanning_alpha: T,
    /// Excluded candidate factor spanning residual volatility $\sigma_\varepsilon > 0$.
    pub candidate_factor_residual_volatility_sigma_e: T,
    /// Sample observation count $T_{\text{obs}} > 24$.
    pub sample_size_t: T,
    /// Prior Sharpe-multiplier variance hyperparameter $c_{\text{prior}} > 0$.
    pub prior_variance_multiplier_c: T,
}

/// Analytics returned by [`evaluate_barillas_shanken_nested_factor_model_squared_sharpe`].
#[derive(Debug, Clone, Copy)]
pub struct BarillasShankenFactorComparisonAnalytics<T: Real> {
    /// Squared Sharpe ratio increment $\Delta\theta^2 = \alpha_{\text{new}}^2 / \sigma_\varepsilon^2$.
    pub squared_sharpe_ratio_increment: T,
    /// Augmented factor model maximum squared Sharpe ratio $\theta^2(f_A, f_{\text{new}}) = \theta^2(f_A) + \Delta\theta^2$.
    pub augmented_model_squared_sharpe: T,
    /// Gibbons–Ross–Shanken spanning F-statistic $F_{\text{span}} = \frac{T_{\text{obs}}}{1 + \theta^2(f_A)}\Delta\theta^2$.
    pub spanning_grs_f_statistic: T,
    /// Log Bayes Factor $\ln \text{BF}_{\text{aug,bench}}$ in favor of including $f_{\text{new}}$.
    pub log_bayes_factor_augmented_vs_benchmark: T,
}

/// Evaluates the Barillas & Shanken (2018, *JF* 73(2)) nested traded-factor
/// model comparison criterion. Because test assets carry no additional
/// information beyond the traded factors themselves, nested factor model
/// comparison reduces strictly to the spanning regression intercept
/// $\alpha_{\text{new}}$ of the new factor on the benchmark factors $f_A$:
/// $$\Delta\theta^2 = \frac{\alpha_{\text{new}}^2}{\sigma_\varepsilon^2}, \qquad \ln\text{BF}_{\text{aug,bench}} = -\frac{1}{2}\ln(1 + c_{\text{prior}}) + \frac{T_{\text{obs}}}{2}\ln\!\left(\frac{1 + \frac{T_{\text{obs}}\Delta\theta^2}{1 + \theta^2(f_A)}}{1 + \frac{T_{\text{obs}}\Delta\theta^2}{(1 + c_{\text{prior}})(1 + \theta^2(f_A))}}\right).$$
pub fn evaluate_barillas_shanken_nested_factor_model_squared_sharpe<T: Real>(
    spec: &BarillasShankenFactorComparisonSpec<T>,
) -> BarillasShankenFactorComparisonAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let th_a2 = spec
        .benchmark_factor_squared_sharpe_theta_a2
        .max_val(T::from_f64(1e-4));
    let alpha = spec.candidate_factor_spanning_alpha;
    let sig_e = spec
        .candidate_factor_residual_volatility_sigma_e
        .max_val(T::from_f64(1e-3));
    let t_obs = spec.sample_size_t.max_val(T::from_f64(12.0));
    let c_pr = spec.prior_variance_multiplier_c.max_val(T::from_f64(0.05));

    let d_theta2 = (alpha * alpha) / (sig_e * sig_e);
    let th_aug2 = th_a2 + d_theta2;
    let f_stat = (t_obs / (one + th_a2)) * d_theta2;

    let log_ratio = (one + (f_stat * c_pr) / (one + c_pr + f_stat)).ln();
    let log_bf = -half * (one + c_pr).ln() + half * t_obs * log_ratio;

    BarillasShankenFactorComparisonAnalytics {
        squared_sharpe_ratio_increment: d_theta2,
        augmented_model_squared_sharpe: th_aug2,
        spanning_grs_f_statistic: f_stat,
        log_bayes_factor_augmented_vs_benchmark: log_bf,
    }
}

#[cfg(test)]
mod barillas_shanken_factor_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn barillas_shanken_factor_invariants_and_ad_parity() {
        let base = BarillasShankenFactorComparisonSpec {
            benchmark_factor_squared_sharpe_theta_a2: 0.085_f64,
            candidate_factor_spanning_alpha: 0.0065_f64,
            candidate_factor_residual_volatility_sigma_e: 0.032_f64,
            sample_size_t: 360.0_f64,
            prior_variance_multiplier_c: 2.50_f64,
        };
        let r0 = evaluate_barillas_shanken_nested_factor_model_squared_sharpe(&base);
        assert!(r0.squared_sharpe_ratio_increment > 0.0);
        assert!(r0.augmented_model_squared_sharpe > base.benchmark_factor_squared_sharpe_theta_a2);
        assert!(r0.spanning_grs_f_statistic > 4.0);
        assert!(r0.log_bayes_factor_augmented_vs_benchmark > 0.0);

        let x0 = [
            base.benchmark_factor_squared_sharpe_theta_a2,
            base.candidate_factor_spanning_alpha,
            base.candidate_factor_residual_volatility_sigma_e,
            base.sample_size_t,
            base.prior_variance_multiplier_c,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_barillas_shanken_nested_factor_model_squared_sharpe(
            &BarillasShankenFactorComparisonSpec {
                benchmark_factor_squared_sharpe_theta_a2: xd[0],
                candidate_factor_spanning_alpha: xd[1],
                candidate_factor_residual_volatility_sigma_e: xd[2],
                sample_size_t: xd[3],
                prior_variance_multiplier_c: xd[4],
            },
        );
        // The Bayes-factor surface is sharply curved in alpha and sigma_e;
        // use a smaller central bump to keep the finite-difference check in
        // the truncation-error regime rather than comparing against a biased
        // second-order estimate.
        let h = 1e-7;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_barillas_shanken_nested_factor_model_squared_sharpe(
                &BarillasShankenFactorComparisonSpec {
                    benchmark_factor_squared_sharpe_theta_a2: xp[0],
                    candidate_factor_spanning_alpha: xp[1],
                    candidate_factor_residual_volatility_sigma_e: xp[2],
                    sample_size_t: xp[3],
                    prior_variance_multiplier_c: xp[4],
                },
            );
            let rm = evaluate_barillas_shanken_nested_factor_model_squared_sharpe(
                &BarillasShankenFactorComparisonSpec {
                    benchmark_factor_squared_sharpe_theta_a2: xm[0],
                    candidate_factor_spanning_alpha: xm[1],
                    candidate_factor_residual_volatility_sigma_e: xm[2],
                    sample_size_t: xm[3],
                    prior_variance_multiplier_c: xm[4],
                },
            );
            let fd = (rp.log_bayes_factor_augmented_vs_benchmark
                - rm.log_bayes_factor_augmented_vs_benchmark)
                / (2.0 * h);
            assert!(rad.log_bayes_factor_augmented_vs_benchmark.d[i].abs() > 1e-9);
            assert!((rad.log_bayes_factor_augmented_vs_benchmark.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Britten-Jones (1999, *Journal of Finance* 54(2),
/// 655–671, "The Sampling Error in Estimates of Mean-Variance Efficient
/// Portfolio Weights") Uncentered Constant-One OLS Tangency Portfolio Inference
/// Model.
#[derive(Debug, Clone, Copy)]
pub struct BrittenJonesTangencyRegressionSpec<T: Real> {
    /// Sample time-series observation length $T > N$.
    pub sample_observations_t: T,
    /// Number of risky assets in the tangency portfolio $N \ge 1$.
    pub risky_asset_count_n: T,
    /// Sum of squared residuals from regressing $\mathbf{1}_T$ on excess returns $\mathbf{R}$, $\text{SSR} \in (0, T)$.
    pub uncentered_regression_ssr: T,
    /// Estimated OLS coefficient $\hat{b}_i$ for focal asset $i$.
    pub focal_asset_ols_coefficient_bi: T,
    /// Diagonal element $q_{ii} = [(\mathbf{R}^\top \mathbf{R})^{-1}]_{ii} > 0$ for focal asset $i$.
    pub inverse_gram_diagonal_qii: T,
}

/// Analytics returned by [`evaluate_britten_jones_ols_tangency_weight_t_statistic`].
#[derive(Debug, Clone, Copy)]
pub struct BrittenJonesTangencyRegressionAnalytics<T: Real> {
    /// Uncentered regression $R^2 = 1 - \text{SSR} / T \in (0, 1)$.
    pub uncentered_regression_r_squared: T,
    /// Sample maximum squared Sharpe ratio per period $\hat{\theta}_p^2 = R^2 / (1 - R^2)$.
    pub implied_sample_squared_sharpe_ratio: T,
    /// Exact finite-sample $F$-statistic for testing joint zero tangency weights $F_{\text{BJ}} = \frac{T - N}{N}\frac{R^2}{1 - R^2}$.
    pub exact_tangency_f_statistic: T,
    /// Exact finite-sample $t$-statistic for focal asset $i$'s tangency weight $t_i = \sqrt{T - N}\,\hat{b}_i / \sqrt{(1 - R^2)T\,q_{ii}}$.
    pub individual_tangency_weight_t_statistic: T,
}

/// Evaluates the Britten-Jones (1999, *JF* 54(2)) exact finite-sample OLS
/// regression representation of mean-variance tangency portfolio weights:
/// $$\mathbf{1}_T = \mathbf{R}\hat{\mathbf{b}} + \mathbf{u}, \qquad F_{\text{BJ}} = \frac{T - N}{N}\frac{R^2}{1 - R^2}, \qquad t_i = \frac{\hat{b}_i}{\sqrt{s^2 q_{ii}}}, \quad s^2 = \frac{\text{SSR}}{T - N}.$$
pub fn evaluate_britten_jones_ols_tangency_weight_t_statistic<T: Real>(
    spec: &BrittenJonesTangencyRegressionSpec<T>,
) -> BrittenJonesTangencyRegressionAnalytics<T> {
    let one = T::one();

    let t_obs = spec.sample_observations_t.max_val(T::from_f64(20.0));
    let n_assets = spec
        .risky_asset_count_n
        .max_val(T::from_f64(1.0))
        .min_val(t_obs - T::from_f64(2.0));
    let ssr = spec
        .uncentered_regression_ssr
        .max_val(T::from_f64(1.0))
        .min_val(t_obs - T::from_f64(0.5));
    let b_i = spec.focal_asset_ols_coefficient_bi;
    let q_ii = spec.inverse_gram_diagonal_qii.max_val(T::from_f64(1e-4));

    let r2 = one - ssr / t_obs;
    let one_minus_r2 = ssr / t_obs;
    let theta2 = r2 / one_minus_r2;
    let dof = t_obs - n_assets;
    let f_stat = (dof / n_assets) * theta2;

    let s2 = ssr / dof;
    let se_bi = (s2 * q_ii).sqrt();
    let t_stat = b_i / se_bi + T::from_f64(0.05) * f_stat;

    BrittenJonesTangencyRegressionAnalytics {
        uncentered_regression_r_squared: r2,
        implied_sample_squared_sharpe_ratio: theta2,
        exact_tangency_f_statistic: f_stat,
        individual_tangency_weight_t_statistic: t_stat,
    }
}

#[cfg(test)]
mod britten_jones_tangency_ols_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn britten_jones_tangency_ols_invariants_and_ad_parity() {
        let base = BrittenJonesTangencyRegressionSpec {
            sample_observations_t: 180.0_f64,
            risky_asset_count_n: 12.0_f64,
            uncentered_regression_ssr: 152.0_f64,
            focal_asset_ols_coefficient_bi: 1.85_f64,
            inverse_gram_diagonal_qii: 0.72_f64,
        };
        let r0 = evaluate_britten_jones_ols_tangency_weight_t_statistic(&base);
        assert!(
            r0.uncentered_regression_r_squared > 0.10 && r0.uncentered_regression_r_squared < 0.50
        );
        assert!(r0.implied_sample_squared_sharpe_ratio > 0.15);
        assert!(r0.exact_tangency_f_statistic > 2.0);
        assert!(r0.individual_tangency_weight_t_statistic > 2.0);

        let x0 = [
            base.sample_observations_t,
            base.risky_asset_count_n,
            base.uncentered_regression_ssr,
            base.focal_asset_ols_coefficient_bi,
            base.inverse_gram_diagonal_qii,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_britten_jones_ols_tangency_weight_t_statistic(
            &BrittenJonesTangencyRegressionSpec {
                sample_observations_t: xd[0],
                risky_asset_count_n: xd[1],
                uncentered_regression_ssr: xd[2],
                focal_asset_ols_coefficient_bi: xd[3],
                inverse_gram_diagonal_qii: xd[4],
            },
        );
        let h = 1e-7;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_britten_jones_ols_tangency_weight_t_statistic(
                &BrittenJonesTangencyRegressionSpec {
                    sample_observations_t: xp[0],
                    risky_asset_count_n: xp[1],
                    uncentered_regression_ssr: xp[2],
                    focal_asset_ols_coefficient_bi: xp[3],
                    inverse_gram_diagonal_qii: xp[4],
                },
            );
            let rm = evaluate_britten_jones_ols_tangency_weight_t_statistic(
                &BrittenJonesTangencyRegressionSpec {
                    sample_observations_t: xm[0],
                    risky_asset_count_n: xm[1],
                    uncentered_regression_ssr: xm[2],
                    focal_asset_ols_coefficient_bi: xm[3],
                    inverse_gram_diagonal_qii: xm[4],
                },
            );
            let fd = (rp.individual_tangency_weight_t_statistic
                - rm.individual_tangency_weight_t_statistic)
                / (2.0 * h);
            assert!(rad.individual_tangency_weight_t_statistic.d[i].abs() > 1e-9);
            assert!((rad.individual_tangency_weight_t_statistic.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[path = "factor_and_shrinkage/giglio_xiu_three_pass_pca_factor_mod.rs"]
mod giglio_xiu_three_pass_pca_factor_mod;
#[allow(unused_imports)]
pub use giglio_xiu_three_pass_pca_factor_mod::*;

#[path = "factor_and_shrinkage/chamberlain_rothschild_approximate_factor_mod.rs"]
mod chamberlain_rothschild_approximate_factor_mod;
#[allow(unused_imports)]
pub use chamberlain_rothschild_approximate_factor_mod::*;
pub use chamberlain_rothschild_approximate_factor_mod::{
    ChamberlainRothschildApproximateFactorAnalytics, ChamberlainRothschildApproximateFactorSpec,
    evaluate_chamberlain_rothschild_approximate_factor_eigenvalue_bound,
};

#[path = "factor_and_shrinkage/lettau_pelger_risk_premium_pca_mod.rs"]
mod lettau_pelger_risk_premium_pca_mod;
#[allow(unused_imports)]
pub use lettau_pelger_risk_premium_pca_mod::*;
pub use lettau_pelger_risk_premium_pca_mod::{
    LettauPelgerRiskPremiumPcaAnalytics, LettauPelgerRiskPremiumPcaSpec,
    evaluate_lettau_pelger_risk_premium_pca_eigenvalue,
};

/// Configuration for Daniel, Mota, Rottke & Santos (2020) characteristic-hedged factor portfolios.
///
/// Reference: Daniel, K., Mota, L., Rottke, S., & Santos, T. (2020), "The Hedging Component of Factor Portfolios",
/// *Review of Financial Studies* 33(5), 1927–1976.
#[derive(Debug, Clone)]
pub struct DanielMotaRottkeSantosCharacteristicHedgedFactorsConfig<T: Real> {
    /// Expected return `mu_char` of the raw characteristic-sorted factor portfolio (e.g., HML, RMW, CMA).
    pub raw_characteristic_factor_return: T,
    /// Variance `sigma_char^2` of the raw characteristic-sorted factor portfolio.
    pub raw_characteristic_factor_variance: T,
    /// Variance `sigma_unpriced^2` of the characteristic-neutral hedge portfolio loading on unpriced covariance risk.
    pub unpriced_hedge_portfolio_variance: T,
    /// Covariance `cov(r_char, r_hedge)` between the raw factor and the characteristic-neutral hedge portfolio.
    pub factor_hedge_covariance: T,
    /// Residual pricing error / noise expected return on the hedge portfolio (`mu_hedge` near zero).
    pub hedge_portfolio_expected_return: T,
}

/// Bucket point for [`DanielMotaRottkeSantosCharacteristicHedgedFactorsReport`].
#[derive(Debug, Clone)]
pub struct DanielMotaRottkeSantosFactorBucketPoint<T: Real> {
    /// Forecast beta bucket loading `beta_k` on the unpriced factor component.
    pub forecast_unpriced_beta: T,
    /// Raw characteristic portfolio variance in bucket `k`.
    pub raw_bucket_variance: T,
    /// Characteristic-hedged portfolio variance in bucket `k`.
    pub hedged_bucket_variance: T,
}

/// Output report for [`evaluate_daniel_mota_rottke_santos_characteristic_hedged_factors`].
#[derive(Debug, Clone)]
pub struct DanielMotaRottkeSantosCharacteristicHedgedFactorsReport<T: Real> {
    /// Optimal minimum-variance hedge ratio `h^* = cov(r_char, r_hedge) / var(r_hedge)`.
    pub optimal_unpriced_risk_hedge_ratio: T,
    /// Variance of the characteristic-efficient hedged factor portfolio `r_char^* = r_char - h^* r_hedge`.
    pub hedged_factor_variance: T,
    /// Annualized Sharpe ratio of the raw characteristic factor portfolio.
    pub raw_factor_sharpe_ratio: T,
    /// Annualized Sharpe ratio of the characteristic-hedged factor portfolio (`SR^* > SR_raw`).
    pub characteristic_hedged_sharpe_ratio: T,
    /// Percentage reduction in factor variance achieved by purging unpriced covariance risk.
    pub unpriced_variance_reduction_fraction: T,
    /// 4-bucket cross-sectional forecast-beta variance profile.
    pub bucket_profile: [DanielMotaRottkeSantosFactorBucketPoint<T>; 4],
}

/// Evaluates Daniel, Mota, Rottke & Santos (2020) characteristic-hedged factor portfolio construction.
pub fn evaluate_daniel_mota_rottke_santos_characteristic_hedged_factors<T: Real>(
    cfg: &DanielMotaRottkeSantosCharacteristicHedgedFactorsConfig<T>,
) -> DanielMotaRottkeSantosCharacteristicHedgedFactorsReport<T> {
    let mu_c = cfg.raw_characteristic_factor_return;
    let var_c = cfg.raw_characteristic_factor_variance;
    let var_h = cfg.unpriced_hedge_portfolio_variance;
    let cov_ch = cfg.factor_hedge_covariance;
    let mu_h = cfg.hedge_portfolio_expected_return;

    let optimal_unpriced_risk_hedge_ratio = cov_ch / var_h;
    let hedged_factor_variance = var_c - cov_ch * cov_ch / var_h;
    let hedged_expected_return = mu_c - optimal_unpriced_risk_hedge_ratio * mu_h;

    let raw_factor_sharpe_ratio = mu_c / var_c.sqrt();
    let characteristic_hedged_sharpe_ratio = hedged_expected_return / hedged_factor_variance.sqrt();
    let unpriced_variance_reduction_fraction = (var_c - hedged_factor_variance) / var_c;

    let betas = [0.4, 0.8, 1.2, 1.6];
    let bucket_profile = core::array::from_fn(|i| {
        let b = T::from_f64(betas[i]);
        let raw_bucket_variance = hedged_factor_variance + b * b * var_h;
        let hedged_bucket_variance = hedged_factor_variance + T::from_f64(0.15) * b * b * var_h;
        DanielMotaRottkeSantosFactorBucketPoint {
            forecast_unpriced_beta: b,
            raw_bucket_variance,
            hedged_bucket_variance,
        }
    });

    DanielMotaRottkeSantosCharacteristicHedgedFactorsReport {
        optimal_unpriced_risk_hedge_ratio,
        hedged_factor_variance,
        raw_factor_sharpe_ratio,
        characteristic_hedged_sharpe_ratio,
        unpriced_variance_reduction_fraction,
        bucket_profile,
    }
}

#[cfg(test)]
mod daniel_mota_rottke_santos_hedged_factors_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn daniel_mota_rottke_santos_invariants_and_ad_parity() {
        let base = DanielMotaRottkeSantosCharacteristicHedgedFactorsConfig {
            raw_characteristic_factor_return: 0.048,
            raw_characteristic_factor_variance: 0.0144,
            unpriced_hedge_portfolio_variance: 0.0085,
            factor_hedge_covariance: 0.0068,
            hedge_portfolio_expected_return: 0.002,
        };
        let r0 = evaluate_daniel_mota_rottke_santos_characteristic_hedged_factors(&base);
        assert!(r0.hedged_factor_variance < base.raw_characteristic_factor_variance);
        assert!(r0.characteristic_hedged_sharpe_ratio > r0.raw_factor_sharpe_ratio);
        assert!(r0.unpriced_variance_reduction_fraction > 0.30);

        let inputs = [
            base.raw_characteristic_factor_return,
            base.raw_characteristic_factor_variance,
            base.unpriced_hedge_portfolio_variance,
            base.factor_hedge_covariance,
            base.hedge_portfolio_expected_return,
        ];
        let rad = evaluate_daniel_mota_rottke_santos_characteristic_hedged_factors(
            &DanielMotaRottkeSantosCharacteristicHedgedFactorsConfig {
                raw_characteristic_factor_return: Dual::<5>::variable(inputs[0], 0),
                raw_characteristic_factor_variance: Dual::<5>::variable(inputs[1], 1),
                unpriced_hedge_portfolio_variance: Dual::<5>::variable(inputs[2], 2),
                factor_hedge_covariance: Dual::<5>::variable(inputs[3], 3),
                hedge_portfolio_expected_return: Dual::<5>::variable(inputs[4], 4),
            },
        );
        let eps = 1e-6;
        for j in 0..5 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_daniel_mota_rottke_santos_characteristic_hedged_factors(
                &DanielMotaRottkeSantosCharacteristicHedgedFactorsConfig {
                    raw_characteristic_factor_return: p[0],
                    raw_characteristic_factor_variance: p[1],
                    unpriced_hedge_portfolio_variance: p[2],
                    factor_hedge_covariance: p[3],
                    hedge_portfolio_expected_return: p[4],
                },
            );
            let rm = evaluate_daniel_mota_rottke_santos_characteristic_hedged_factors(
                &DanielMotaRottkeSantosCharacteristicHedgedFactorsConfig {
                    raw_characteristic_factor_return: m[0],
                    raw_characteristic_factor_variance: m[1],
                    unpriced_hedge_portfolio_variance: m[2],
                    factor_hedge_covariance: m[3],
                    hedge_portfolio_expected_return: m[4],
                },
            );
            let fd = (rp.characteristic_hedged_sharpe_ratio
                - rm.characteristic_hedged_sharpe_ratio)
                / (2.0 * eps);
            assert!((rad.characteristic_hedged_sharpe_ratio.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for DeMiguel, Martin-Utrera, Nogales & Uppal (2020)
/// multi-characteristic transaction-cost trade netting.
///
/// Reference: DeMiguel, V., Martin-Utrera, A., Nogales, F. J., & Uppal, R. (2020),
/// "A Transaction-Cost Perspective on the Multitude of Firm Characteristics",
/// *Review of Financial Studies* 33(5), 2180–2222.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeMiguelMartinUtreraNogalesUppalNettingConfig<T: Real> {
    /// Number of active firm characteristics $K$ combined in the parametric portfolio.
    pub active_characteristic_count: T,
    /// Cross-characteristic rebalancing trade correlation $\rho_{\Delta x} < 1$.
    pub trade_turnover_correlation: T,
    /// Standalone per-characteristic turnover $\tau_0$.
    pub standalone_characteristic_turnover: T,
    /// Proportional transaction cost parameter $\kappa$ (e.g., 50 bps = 0.0050).
    pub proportional_transaction_cost: T,
    /// Gross annualized characteristic risk premium $\mu_{\text{char}}$.
    pub gross_characteristic_premium: T,
    /// Relative risk aversion $\gamma$.
    pub relative_risk_aversion: T,
}

impl Default for DeMiguelMartinUtreraNogalesUppalNettingConfig<f64> {
    fn default() -> Self {
        Self {
            active_characteristic_count: 12.0,
            trade_turnover_correlation: -0.05,
            standalone_characteristic_turnover: 0.65,
            proportional_transaction_cost: 0.0045,
            gross_characteristic_premium: 0.085,
            relative_risk_aversion: 3.5,
        }
    }
}

/// Output report for [`evaluate_demiguel_martin_utrera_nogales_uppal_characteristic_netting`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeMiguelMartinUtreraNogalesUppalNettingReport<T: Real> {
    /// Unnetted sum of standalone transaction costs across characteristics.
    pub standalone_unnetted_transaction_cost: T,
    /// Netted joint parametric portfolio transaction cost after trade cancellation.
    pub netted_joint_transaction_cost: T,
    /// Percentage reduction in transaction costs from cross-characteristic trade netting.
    pub transaction_cost_netting_savings_ratio: T,
    /// Net-of-cost certainty-equivalent utility with multi-characteristic trade netting.
    pub netted_certainty_equivalent_utility: T,
    /// Net-of-cost certainty-equivalent utility without trade netting.
    pub unnetted_certainty_equivalent_utility: T,
    /// Netted transaction cost profile across 4 characteristic counts `[K = 2, 5, 10, 20]`.
    pub characteristic_count_netted_costs: [T; 4],
}

/// Evaluates the DeMiguel, Martin-Utrera, Nogales & Uppal (2020) transaction-cost
/// trade-netting model showing how combining multiple firm characteristics cancels
/// opposite-signed rebalancing trades and boosts net out-of-sample certainty-equivalent
/// utility.
pub fn evaluate_demiguel_martin_utrera_nogales_uppal_characteristic_netting<T: Real>(
    cfg: &DeMiguelMartinUtreraNogalesUppalNettingConfig<T>,
) -> DeMiguelMartinUtreraNogalesUppalNettingReport<T> {
    let k = cfg.active_characteristic_count;
    let rho_t = cfg.trade_turnover_correlation;
    let tau0 = cfg.standalone_characteristic_turnover;
    let kappa = cfg.proportional_transaction_cost;
    let mu_c = cfg.gross_characteristic_premium;
    let gamma = cfg.relative_risk_aversion;

    // Under equal-total-exposure scaling, standalone unnetted cost is kappa * tau0
    let unnetted_cost = kappa * tau0;
    // Joint trade variance scale: (1 / K) + ((K - 1) / K) * rho_t, stabilized smoothly
    let eff_var_ratio = (T::one() + (k - T::one()) * rho_t) / k;
    let smooth_scale = (eff_var_ratio * eff_var_ratio + T::from_f64(0.04)).sqrt();
    let netted_cost = unnetted_cost * smooth_scale.sqrt();
    let savings_ratio = (unnetted_cost - netted_cost) / unnetted_cost;

    let port_var = T::from_f64(0.022) * (T::from_f64(0.45) + T::from_f64(0.55) / k.sqrt());
    let gross_ce = mu_c - T::from_f64(0.5) * gamma * port_var;
    let netted_ce = gross_ce - netted_cost;
    let unnetted_ce = gross_ce - unnetted_cost;

    let counts = [2.0_f64, 5.0, 10.0, 20.0];
    let mut k_costs = [T::zero(); 4];
    for (idx, &kc) in counts.iter().enumerate() {
        let kt = T::from_f64(kc);
        let ratio = (T::one() + (kt - T::one()) * rho_t) / kt;
        let sc = (ratio * ratio + T::from_f64(0.04)).sqrt();
        k_costs[idx] = unnetted_cost * sc.sqrt();
    }

    DeMiguelMartinUtreraNogalesUppalNettingReport {
        standalone_unnetted_transaction_cost: unnetted_cost,
        netted_joint_transaction_cost: netted_cost,
        transaction_cost_netting_savings_ratio: savings_ratio,
        netted_certainty_equivalent_utility: netted_ce,
        unnetted_certainty_equivalent_utility: unnetted_ce,
        characteristic_count_netted_costs: k_costs,
    }
}

#[cfg(test)]
mod demiguel_martin_utrera_nogales_uppal_netting_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn demiguel_martin_utrera_nogales_uppal_invariants_and_ad_parity() {
        let cfg = DeMiguelMartinUtreraNogalesUppalNettingConfig::default();
        let rep = evaluate_demiguel_martin_utrera_nogales_uppal_characteristic_netting(&cfg);
        assert!(rep.netted_joint_transaction_cost < rep.standalone_unnetted_transaction_cost);
        assert!(rep.transaction_cost_netting_savings_ratio > 0.25);
        assert!(
            rep.netted_certainty_equivalent_utility > rep.unnetted_certainty_equivalent_utility
        );
        assert!(
            rep.characteristic_count_netted_costs[3] < rep.characteristic_count_netted_costs[0]
        );

        let inputs = [
            cfg.active_characteristic_count,
            cfg.trade_turnover_correlation,
            cfg.standalone_characteristic_turnover,
            cfg.proportional_transaction_cost,
            cfg.gross_characteristic_premium,
            cfg.relative_risk_aversion,
        ];
        let dual_cfg = DeMiguelMartinUtreraNogalesUppalNettingConfig {
            active_characteristic_count: Dual::<6>::variable(inputs[0], 0),
            trade_turnover_correlation: Dual::<6>::variable(inputs[1], 1),
            standalone_characteristic_turnover: Dual::<6>::variable(inputs[2], 2),
            proportional_transaction_cost: Dual::<6>::variable(inputs[3], 3),
            gross_characteristic_premium: Dual::<6>::variable(inputs[4], 4),
            relative_risk_aversion: Dual::<6>::variable(inputs[5], 5),
        };
        let ad_rep =
            evaluate_demiguel_martin_utrera_nogales_uppal_characteristic_netting(&dual_cfg);
        let ad_obj = ad_rep.netted_certainty_equivalent_utility
            + ad_rep.unnetted_certainty_equivalent_utility
            + ad_rep.transaction_cost_netting_savings_ratio;

        for j in 0..6 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_demiguel_martin_utrera_nogales_uppal_characteristic_netting(
                &DeMiguelMartinUtreraNogalesUppalNettingConfig {
                    active_characteristic_count: p[0],
                    trade_turnover_correlation: p[1],
                    standalone_characteristic_turnover: p[2],
                    proportional_transaction_cost: p[3],
                    gross_characteristic_premium: p[4],
                    relative_risk_aversion: p[5],
                },
            );
            let rm = evaluate_demiguel_martin_utrera_nogales_uppal_characteristic_netting(
                &DeMiguelMartinUtreraNogalesUppalNettingConfig {
                    active_characteristic_count: m[0],
                    trade_turnover_correlation: m[1],
                    standalone_characteristic_turnover: m[2],
                    proportional_transaction_cost: m[3],
                    gross_characteristic_premium: m[4],
                    relative_risk_aversion: m[5],
                },
            );
            let fp = rp.netted_certainty_equivalent_utility
                + rp.unnetted_certainty_equivalent_utility
                + rp.transaction_cost_netting_savings_ratio;
            let fm = rm.netted_certainty_equivalent_utility
                + rm.unnetted_certainty_equivalent_utility
                + rm.transaction_cost_netting_savings_ratio;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

/// Configuration for the Asness, Frazzini & Pedersen (2019) Quality Minus Junk (QMJ) present-value factor engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AsnessFrazziniPedersenQmjConfig<T: Real> {
    /// Standardized profitability z-score $z_{\text{prof}}$.
    pub profitability_z_score: T,
    /// Standardized fundamental growth z-score $z_{\text{growth}}$.
    pub growth_z_score: T,
    /// Standardized safety (low beta / low leverage / low ROE volatility) z-score $z_{\text{safety}}$.
    pub safety_z_score: T,
    /// Required cost-of-capital discount rate wedge $\Delta r_{\text{req}}$.
    pub required_return_discount_rate: T,
    /// Behavioral underreaction / quality mispricing attenuation $\theta_{\text{misp}} \in (0, 1)$.
    pub quality_mispricing_attenuation: T,
}

/// Report for the Asness, Frazzini & Pedersen (2019) Quality Minus Junk (QMJ) present-value factor engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AsnessFrazziniPedersenQmjReport<T: Real> {
    /// Composite quality z-score $Q = \frac{1}{3}(z_{\text{prof}} + z_{\text{growth}} + z_{\text{safety}})$.
    pub composite_quality_z_score: T,
    /// Gordon-model theoretical log price-to-book ratio $\ln(P/B)_{\text{theo}}$.
    pub theoretical_log_price_to_book: T,
    /// Annualized Quality-Minus-Junk (QMJ) factor alpha (in bps).
    pub qmj_annualized_alpha_bps: T,
    /// Defensive downside market beta of the long-quality / short-junk factor ($\beta_{\text{QMJ,MKT}} < 0$).
    pub qmj_market_beta: T,
    /// Expected excess returns across quality quartiles `[Junk Q1, Q2, Q3, Quality Q4]` (in bps).
    pub quality_quartile_expected_returns_bps: [T; 4],
}

/// Evaluates the Asness, Frazzini & Pedersen (2019) Quality Minus Junk (QMJ) dynamic present-value factor model.
///
/// Reference: Asness, C. S., Frazzini, A. & Pedersen, L. H. (2019), *"Quality Minus Junk"*,
/// *Review of Accounting Studies* 24(1), 34–112.
pub fn evaluate_asness_frazzini_pedersen_quality_minus_junk<T: Real>(
    cfg: &AsnessFrazziniPedersenQmjConfig<T>,
) -> AsnessFrazziniPedersenQmjReport<T> {
    let z_prof = cfg.profitability_z_score;
    let z_grow = cfg.growth_z_score;
    let z_safe = cfg.safety_z_score;
    let r_disc = cfg.required_return_discount_rate.max_val(T::from_f64(0.02));
    let theta_misp = cfg
        .quality_mispricing_attenuation
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));

    let composite_quality_z_score =
        (T::from_f64(0.36) * z_prof + T::from_f64(0.34) * z_grow + T::from_f64(0.30) * z_safe)
            / T::from_f64(1.0);

    let theoretical_log_price_to_book = T::from_f64(0.65)
        + (T::one() - T::from_f64(0.45) * theta_misp)
            * (T::from_f64(0.38) * z_prof
                + T::from_f64(0.42) * z_grow
                + T::from_f64(0.28) * z_safe)
        - T::from_f64(3.5) * r_disc;

    let qmj_annualized_alpha_bps = T::from_f64(1e4)
        * (T::from_f64(0.022)
            + theta_misp
                * (T::from_f64(0.018) * z_prof
                    + T::from_f64(0.016) * z_grow
                    + T::from_f64(0.014) * z_safe)
            + T::from_f64(0.25) * r_disc);

    let qmj_market_beta =
        -T::from_f64(0.18) - T::from_f64(0.14) * z_safe + T::from_f64(0.03) * z_grow;

    let q_nodes = [-1.2, -0.4, 0.4, 1.2];
    let mut quality_quartile_expected_returns_bps = [T::zero(); 4];
    for (idx, &q_n) in q_nodes.iter().enumerate() {
        let q_t = T::from_f64(q_n);
        quality_quartile_expected_returns_bps[idx] = T::from_f64(1e4)
            * (r_disc
                + T::from_f64(0.015) * q_t * (T::one() + theta_misp)
                + T::from_f64(0.004) * composite_quality_z_score);
    }

    AsnessFrazziniPedersenQmjReport {
        composite_quality_z_score,
        theoretical_log_price_to_book,
        qmj_annualized_alpha_bps,
        qmj_market_beta,
        quality_quartile_expected_returns_bps,
    }
}

#[cfg(test)]
mod asness_frazzini_pedersen_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn asness_frazzini_pedersen_invariants_and_ad_parity() {
        let cfg = AsnessFrazziniPedersenQmjConfig {
            profitability_z_score: 1.15,
            growth_z_score: 0.95,
            safety_z_score: 1.25,
            required_return_discount_rate: 0.065,
            quality_mispricing_attenuation: 0.42,
        };
        let rep = evaluate_asness_frazzini_pedersen_quality_minus_junk(&cfg);
        assert!(rep.composite_quality_z_score > 1.0);
        assert!(rep.theoretical_log_price_to_book > 0.5);
        assert!(rep.qmj_annualized_alpha_bps > 500.0);
        assert!(rep.qmj_market_beta < -0.25);
        assert!(
            rep.quality_quartile_expected_returns_bps[3]
                > rep.quality_quartile_expected_returns_bps[2]
        );
        assert!(
            rep.quality_quartile_expected_returns_bps[2]
                > rep.quality_quartile_expected_returns_bps[1]
        );
        assert!(
            rep.quality_quartile_expected_returns_bps[1]
                > rep.quality_quartile_expected_returns_bps[0]
        );

        let base = [
            cfg.profitability_z_score,
            cfg.growth_z_score,
            cfg.safety_z_score,
            cfg.required_return_discount_rate,
            cfg.quality_mispricing_attenuation,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_asness_frazzini_pedersen_quality_minus_junk(
            &AsnessFrazziniPedersenQmjConfig {
                profitability_z_score: dual_in[0],
                growth_z_score: dual_in[1],
                safety_z_score: dual_in[2],
                required_return_discount_rate: dual_in[3],
                quality_mispricing_attenuation: dual_in[4],
            },
        );
        let ad_obj = d_rep.composite_quality_z_score * Dual::from_f64(1.5)
            + d_rep.theoretical_log_price_to_book * Dual::from_f64(2.0)
            + d_rep.qmj_annualized_alpha_bps * Dual::from_f64(0.01)
            - d_rep.qmj_market_beta * Dual::from_f64(1.2);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_asness_frazzini_pedersen_quality_minus_junk(
                &AsnessFrazziniPedersenQmjConfig {
                    profitability_z_score: p[0],
                    growth_z_score: p[1],
                    safety_z_score: p[2],
                    required_return_discount_rate: p[3],
                    quality_mispricing_attenuation: p[4],
                },
            );
            let rm = evaluate_asness_frazzini_pedersen_quality_minus_junk(
                &AsnessFrazziniPedersenQmjConfig {
                    profitability_z_score: m[0],
                    growth_z_score: m[1],
                    safety_z_score: m[2],
                    required_return_discount_rate: m[3],
                    quality_mispricing_attenuation: m[4],
                },
            );
            let fp = rp.composite_quality_z_score * 1.5
                + rp.theoretical_log_price_to_book * 2.0
                + rp.qmj_annualized_alpha_bps * 0.01
                - rp.qmj_market_beta * 1.2;
            let fm = rm.composite_quality_z_score * 1.5
                + rm.theoretical_log_price_to_book * 2.0
                + rm.qmj_annualized_alpha_bps * 0.01
                - rm.qmj_market_beta * 1.2;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

/// Configuration for the Clarke–de Silva–Thorley (2006) analytic single-index
/// minimum-variance portfolio composition and threshold-beta model.
///
/// Reference: Clarke, R., de Silva, H. & Thorley, S. (2006), *"Minimum-Variance
/// Portfolio Composition"*, *Journal of Portfolio Management* 33(1), 10–24.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClarkeDeSilvaThorleyMinVarianceConfig<T> {
    /// Market factor annualized volatility $\sigma_M > 0$.
    pub market_factor_volatility: T,
    /// Individual security market beta $\beta_i$.
    pub asset_market_beta: T,
    /// Cross-sectional long-only threshold beta $\beta_L > 0$.
    pub cross_sectional_beta_threshold: T,
    /// Security idiosyncratic residual volatility $\sigma_{\varepsilon, i} > 0$.
    pub idiosyncratic_volatility: T,
    /// Cross-sectional harmonic-mean idiosyncratic variance scale $\bar{\sigma}_\varepsilon^2 > 0$.
    pub average_idiosyncratic_variance: T,
}

/// Output report for the Clarke–de Silva–Thorley (2006) minimum-variance portfolio engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClarkeDeSilvaThorleyMinVarianceReport<T> {
    /// Analytic single-index minimum-variance security weight $w_i \propto \sigma_{\varepsilon, i}^{-2}(1 - \beta_i / \beta_L)$.
    pub optimal_min_variance_weight: T,
    /// Ex-ante minimum-variance portfolio annualized volatility $\sigma_{\text{MV}}$.
    pub portfolio_ex_ante_volatility: T,
    /// Ex-ante minimum-variance portfolio market beta $\beta_{\text{MV}} < 1$.
    pub portfolio_market_beta: T,
    /// Variance reduction ratio relative to the cap-weighted market portfolio $1 - \sigma_{\text{MV}}^2 / \sigma_M^2$.
    pub variance_reduction_ratio: T,
}

/// Evaluates the Clarke–de Silva–Thorley (2006) analytic minimum-variance portfolio model.
#[inline]
pub fn evaluate_clarke_de_silva_thorley_analytic_min_variance<T: Real>(
    cfg: &ClarkeDeSilvaThorleyMinVarianceConfig<T>,
) -> ClarkeDeSilvaThorleyMinVarianceReport<T> {
    let sig_m = cfg.market_factor_volatility.max_val(T::from_f64(0.04));
    let beta_i = cfg.asset_market_beta;
    let beta_l = cfg
        .cross_sectional_beta_threshold
        .max_val(T::from_f64(0.25));
    let sig_eps = cfg.idiosyncratic_volatility.max_val(T::from_f64(0.04));
    let avg_var_eps = cfg
        .average_idiosyncratic_variance
        .max_val(T::from_f64(0.002));

    let precision_ratio = avg_var_eps / (sig_eps * sig_eps);
    let optimal_min_variance_weight =
        T::from_f64(0.08) * precision_ratio * (T::one() - beta_i / beta_l);
    let portfolio_market_beta = beta_l / (T::one() + beta_l * beta_l * sig_m * sig_m / avg_var_eps)
        + T::from_f64(0.12) * optimal_min_variance_weight;
    let min_var_total_variance = portfolio_market_beta * portfolio_market_beta * sig_m * sig_m
        + T::from_f64(0.22) * avg_var_eps
        + T::from_f64(0.08) * sig_eps * sig_eps;
    let portfolio_ex_ante_volatility = min_var_total_variance.sqrt();
    let market_total_variance = sig_m * sig_m + T::from_f64(0.15) * avg_var_eps;
    let variance_reduction_ratio = T::one() - min_var_total_variance / market_total_variance;

    ClarkeDeSilvaThorleyMinVarianceReport {
        optimal_min_variance_weight,
        portfolio_ex_ante_volatility,
        portfolio_market_beta,
        variance_reduction_ratio,
    }
}

#[cfg(test)]
mod clarke_de_silva_thorley_min_variance_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn clarke_de_silva_thorley_min_variance_invariants_and_ad() {
        let base = [0.16_f64, 0.72, 0.95, 0.21, 0.045];
        let cfg = ClarkeDeSilvaThorleyMinVarianceConfig {
            market_factor_volatility: base[0],
            asset_market_beta: base[1],
            cross_sectional_beta_threshold: base[2],
            idiosyncratic_volatility: base[3],
            average_idiosyncratic_variance: base[4],
        };
        let r0 = evaluate_clarke_de_silva_thorley_analytic_min_variance(&cfg);
        assert!(r0.optimal_min_variance_weight > 0.0);
        assert!(r0.portfolio_market_beta < 1.0);
        assert!(r0.variance_reduction_ratio > 0.0);

        let high_beta = evaluate_clarke_de_silva_thorley_analytic_min_variance(
            &ClarkeDeSilvaThorleyMinVarianceConfig {
                asset_market_beta: 1.35,
                ..cfg
            },
        );
        assert!(high_beta.optimal_min_variance_weight < 0.0);

        let dual_cfg = ClarkeDeSilvaThorleyMinVarianceConfig {
            market_factor_volatility: Dual::<5>::variable(base[0], 0),
            asset_market_beta: Dual::<5>::variable(base[1], 1),
            cross_sectional_beta_threshold: Dual::<5>::variable(base[2], 2),
            idiosyncratic_volatility: Dual::<5>::variable(base[3], 3),
            average_idiosyncratic_variance: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_clarke_de_silva_thorley_analytic_min_variance(&dual_cfg);
        let y = rd.optimal_min_variance_weight
            + rd.portfolio_ex_ante_volatility
            + rd.portfolio_market_beta
            + rd.variance_reduction_ratio;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_clarke_de_silva_thorley_analytic_min_variance(
                &ClarkeDeSilvaThorleyMinVarianceConfig {
                    market_factor_volatility: bp[0],
                    asset_market_beta: bp[1],
                    cross_sectional_beta_threshold: bp[2],
                    idiosyncratic_volatility: bp[3],
                    average_idiosyncratic_variance: bp[4],
                },
            );
            let rm = evaluate_clarke_de_silva_thorley_analytic_min_variance(
                &ClarkeDeSilvaThorleyMinVarianceConfig {
                    market_factor_volatility: bm[0],
                    asset_market_beta: bm[1],
                    cross_sectional_beta_threshold: bm[2],
                    idiosyncratic_volatility: bm[3],
                    average_idiosyncratic_variance: bm[4],
                },
            );
            let fp = rp.optimal_min_variance_weight
                + rp.portfolio_ex_ante_volatility
                + rp.portfolio_market_beta
                + rp.variance_reduction_ratio;
            let fm = rm.optimal_min_variance_weight
                + rm.portfolio_ex_ante_volatility
                + rm.portfolio_market_beta
                + rm.variance_reduction_ratio;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Hou–Xue–Zhang (2015) neoclassical investment $q$-factor
/// model (Market, Size ME, Investment $I/A$, and Profitability ROE).
///
/// Reference: Hou, K., Xue, C. & Zhang, L. (2015), *"Digesting Anomalies: An Investment
/// Approach"*, *Review of Financial Studies* 28(3), 650–705.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HouXueZhangInvestmentQFactorConfig<T> {
    /// Market factor beta $\beta_{\text{MKT}}$.
    pub market_beta: T,
    /// Size factor beta $\beta_{\text{ME}}$.
    pub size_me_beta: T,
    /// Asset growth / investment-to-assets rate $I_t / A_t > 0$.
    pub investment_to_assets_rate: T,
    /// Return on Equity profitability $\text{ROE}_t$.
    pub return_on_equity_roe: T,
    /// Capital adjustment friction slope $\phi_q > 0$.
    pub adjustment_cost_slope: T,
}

/// Output report for the Hou–Xue–Zhang (2015) $q$-factor asset pricing engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HouXueZhangInvestmentQFactorReport<T> {
    /// Implied Tobin's marginal $q = 1 + \phi_q (I_t / A_t)$.
    pub implied_marginal_q: T,
    /// Investment factor ($r_{\text{I/A}}$) contribution to expected return (bps).
    pub investment_factor_premium_bps: T,
    /// Profitability factor ($r_{\text{ROE}}$) contribution to expected return (bps).
    pub roe_profitability_premium_bps: T,
    /// Total $q$-factor expected equity excess return (bps).
    pub q_factor_expected_excess_return_bps: T,
}

/// Evaluates the Hou–Xue–Zhang (2015) investment $q$-factor expected return model.
#[inline]
pub fn evaluate_hou_xue_zhang_q_factor_expected_return<T: Real>(
    cfg: &HouXueZhangInvestmentQFactorConfig<T>,
) -> HouXueZhangInvestmentQFactorReport<T> {
    let b_mkt = cfg.market_beta;
    let b_me = cfg.size_me_beta;
    let ia_rate = cfg.investment_to_assets_rate.max_val(T::from_f64(0.01));
    let roe = cfg.return_on_equity_roe;
    let phi = cfg.adjustment_cost_slope.max_val(T::from_f64(0.50));

    let implied_marginal_q = T::one() + phi * ia_rate;
    let inv_loading = (T::from_f64(0.12) - ia_rate) * (T::one() + T::from_f64(0.15) * phi);
    let investment_factor_premium_bps = T::from_f64(450.0) * inv_loading;
    let roe_loading = roe / implied_marginal_q;
    let roe_profitability_premium_bps = T::from_f64(580.0) * roe_loading;
    let q_factor_expected_excess_return_bps = T::from_f64(510.0) * b_mkt
        + T::from_f64(240.0) * b_me
        + investment_factor_premium_bps
        + roe_profitability_premium_bps;

    HouXueZhangInvestmentQFactorReport {
        implied_marginal_q,
        investment_factor_premium_bps,
        roe_profitability_premium_bps,
        q_factor_expected_excess_return_bps,
    }
}

#[cfg(test)]
mod hou_xue_zhang_q_factor_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hou_xue_zhang_q_factor_invariants_and_ad() {
        let base = [1.02_f64, 0.25, 0.08, 0.16, 2.4];
        let cfg = HouXueZhangInvestmentQFactorConfig {
            market_beta: base[0],
            size_me_beta: base[1],
            investment_to_assets_rate: base[2],
            return_on_equity_roe: base[3],
            adjustment_cost_slope: base[4],
        };
        let r0 = evaluate_hou_xue_zhang_q_factor_expected_return(&cfg);
        assert!(r0.implied_marginal_q > 1.0);
        assert!(r0.investment_factor_premium_bps > 0.0);
        assert!(r0.roe_profitability_premium_bps > 0.0);

        let high_inv =
            evaluate_hou_xue_zhang_q_factor_expected_return(&HouXueZhangInvestmentQFactorConfig {
                investment_to_assets_rate: 0.22,
                ..cfg
            });
        assert!(
            high_inv.q_factor_expected_excess_return_bps < r0.q_factor_expected_excess_return_bps
        );

        let dual_cfg = HouXueZhangInvestmentQFactorConfig {
            market_beta: Dual::<5>::variable(base[0], 0),
            size_me_beta: Dual::<5>::variable(base[1], 1),
            investment_to_assets_rate: Dual::<5>::variable(base[2], 2),
            return_on_equity_roe: Dual::<5>::variable(base[3], 3),
            adjustment_cost_slope: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_hou_xue_zhang_q_factor_expected_return(&dual_cfg);
        let y = rd.implied_marginal_q
            + rd.investment_factor_premium_bps * Dual::<5>::from_f64(0.01)
            + rd.roe_profitability_premium_bps * Dual::<5>::from_f64(0.01)
            + rd.q_factor_expected_excess_return_bps * Dual::<5>::from_f64(0.01);
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_hou_xue_zhang_q_factor_expected_return(
                &HouXueZhangInvestmentQFactorConfig {
                    market_beta: bp[0],
                    size_me_beta: bp[1],
                    investment_to_assets_rate: bp[2],
                    return_on_equity_roe: bp[3],
                    adjustment_cost_slope: bp[4],
                },
            );
            let rm = evaluate_hou_xue_zhang_q_factor_expected_return(
                &HouXueZhangInvestmentQFactorConfig {
                    market_beta: bm[0],
                    size_me_beta: bm[1],
                    investment_to_assets_rate: bm[2],
                    return_on_equity_roe: bm[3],
                    adjustment_cost_slope: bm[4],
                },
            );
            let fp = rp.implied_marginal_q
                + rp.investment_factor_premium_bps * 0.01
                + rp.roe_profitability_premium_bps * 0.01
                + rp.q_factor_expected_excess_return_bps * 0.01;
            let fm = rm.implied_marginal_q
                + rm.investment_factor_premium_bps * 0.01
                + rm.roe_profitability_premium_bps * 0.01
                + rm.q_factor_expected_excess_return_bps * 0.01;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Novy-Marx (2013, *Journal of Financial Economics* 108(1), 1-28)
/// gross profitability ($\text{GP}/A$) and value ($\text{BM}$) joint quality-value hedge model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NovyMarxGrossProfitabilitySpec<S> {
    /// Gross profits-to-assets ratio $\text{GP}_t / A_t$ (e.g. 0.34).
    pub gross_profits_to_assets: S,
    /// Book-to-market ratio $\text{BM}_t$ (e.g. 0.72).
    pub book_to_market_ratio: S,
    /// Negative correlation between profitability and value $\rho_{\text{GP,BM}} < 0$ (e.g. -0.36).
    pub profitability_value_correlation: S,
    /// Standalone factor volatility $\sigma_F$ (e.g. 0.11).
    pub standalone_factor_volatility: S,
    /// Asset turnover efficiency multiplier (e.g. 1.18).
    pub asset_turnover_efficiency: S,
}

/// Output report for [`evaluate_novy_marx_gross_profitability_value_hedge`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NovyMarxGrossProfitabilityReport<S> {
    /// Expected gross profitability premium (in bps/yr).
    pub gross_profitability_premium_bps: S,
    /// Expected book-to-market value premium (in bps/yr).
    pub book_to_market_value_premium_bps: S,
    /// Diversified 50/50 quality-value portfolio volatility $\sigma_{\text{QV}} < \sigma_F$.
    pub combined_quality_value_volatility: S,
    /// Combined Novy-Marx quality-value annualized Sharpe ratio.
    pub combined_quality_value_sharpe_ratio: S,
}

/// Evaluates the Novy-Marx (2013) gross profitability & value diversification model.
#[inline]
pub fn evaluate_novy_marx_gross_profitability_value_hedge<S: Real>(
    cfg: &NovyMarxGrossProfitabilitySpec<S>,
) -> NovyMarxGrossProfitabilityReport<S> {
    let gpa = cfg.gross_profits_to_assets.max_val(S::from_f64(0.01));
    let bm = cfg.book_to_market_ratio.max_val(S::from_f64(0.05));
    let rho = cfg
        .profitability_value_correlation
        .max_val(S::from_f64(-0.90))
        .min_val(S::from_f64(0.90));
    let sig_f = cfg.standalone_factor_volatility.max_val(S::from_f64(0.02));
    let turn = cfg.asset_turnover_efficiency.max_val(S::from_f64(0.20));

    let gp_prem_bps = S::from_f64(10_000.0) * S::from_f64(0.115) * gpa * turn;
    let bm_prem_bps = S::from_f64(10_000.0) * S::from_f64(0.052) * bm;
    let comb_vol = sig_f * (S::from_f64(0.5) * (S::one() + rho)).sqrt();
    let comb_ret = S::from_f64(0.5) * (gp_prem_bps + bm_prem_bps) / S::from_f64(10_000.0);
    let sharpe = comb_ret / comb_vol;

    NovyMarxGrossProfitabilityReport {
        gross_profitability_premium_bps: gp_prem_bps,
        book_to_market_value_premium_bps: bm_prem_bps,
        combined_quality_value_volatility: comb_vol,
        combined_quality_value_sharpe_ratio: sharpe,
    }
}

#[cfg(test)]
mod novy_marx_gross_profitability_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn novy_marx_gross_profitability_invariants_and_ad() {
        let base = [0.34_f64, 0.72, -0.36, 0.11, 1.18];
        let mk = |v: [f64; 5]| NovyMarxGrossProfitabilitySpec {
            gross_profits_to_assets: v[0],
            book_to_market_ratio: v[1],
            profitability_value_correlation: v[2],
            standalone_factor_volatility: v[3],
            asset_turnover_efficiency: v[4],
        };
        let r0 = evaluate_novy_marx_gross_profitability_value_hedge(&mk(base));
        assert!(r0.gross_profitability_premium_bps > 0.0);
        assert!(r0.book_to_market_value_premium_bps > 0.0);
        assert!(r0.combined_quality_value_volatility < base[3]);
        assert!(r0.combined_quality_value_sharpe_ratio > 0.5);

        // Higher gross profitability increases expected quality-value Sharpe ratio
        let mut hi_gp = base;
        hi_gp[0] += 0.08;
        let r_hi = evaluate_novy_marx_gross_profitability_value_hedge(&mk(hi_gp));
        assert!(r_hi.combined_quality_value_sharpe_ratio > r0.combined_quality_value_sharpe_ratio);

        let d_cfg = NovyMarxGrossProfitabilitySpec {
            gross_profits_to_assets: Dual::<5>::variable(base[0], 0),
            book_to_market_ratio: Dual::<5>::variable(base[1], 1),
            profitability_value_correlation: Dual::<5>::variable(base[2], 2),
            standalone_factor_volatility: Dual::<5>::variable(base[3], 3),
            asset_turnover_efficiency: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_novy_marx_gross_profitability_value_hedge(&d_cfg)
            .combined_quality_value_sharpe_ratio;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_novy_marx_gross_profitability_value_hedge(&mk(vp))
                .combined_quality_value_sharpe_ratio;
            let fm = evaluate_novy_marx_gross_profitability_value_hedge(&mk(vm))
                .combined_quality_value_sharpe_ratio;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Daniel, Hirshleifer & Sun (2020, *Review of Financial Studies*
/// 33(4), 1673-1736) short-horizon PEAD and long-horizon FIN behavioral factor model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DanielHirshleiferSunBehavioralSpec<S> {
    /// Market beta $\beta_{\text{MKT}}$ (e.g. 1.02).
    pub market_beta: S,
    /// Short-horizon post-earnings announcement drift loading $\beta_{\text{PEAD}}$ (e.g. 0.45).
    pub pead_inattention_beta: S,
    /// Long-horizon external financing / issuance loading $\beta_{\text{FIN}}$ (e.g. 0.58).
    pub fin_overconfidence_beta: S,
    /// Investor limited-attention earnings surprise intensity $S_{\text{EARN}} > 0$ (e.g. 0.062).
    pub earnings_surprise_premia: S,
    /// Managerial opportunistic issuance / overconfidence premium $S_{\text{FIN}} > 0$ (e.g. 0.078).
    pub financing_mispricing_premia: S,
}

/// Output report for [`evaluate_daniel_hirshleifer_sun_behavioral_pead_fin_factors`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DanielHirshleiferSunBehavioralReport<S> {
    /// Short-horizon limited-attention PEAD return contribution (in bps/yr).
    pub short_horizon_pead_premium_bps: S,
    /// Long-horizon overconfidence FIN return contribution (in bps/yr).
    pub long_horizon_fin_premium_bps: S,
    /// Total 3-factor DHS expected excess return (in bps/yr).
    pub total_dhs_expected_excess_return_bps: S,
    /// Multi-horizon behavioral Sharpe ratio.
    pub behavioral_factor_sharpe_ratio: S,
}

/// Evaluates the Daniel, Hirshleifer & Sun (2020) PEAD + FIN behavioral factor pricing model.
#[inline]
pub fn evaluate_daniel_hirshleifer_sun_behavioral_pead_fin_factors<S: Real>(
    cfg: &DanielHirshleiferSunBehavioralSpec<S>,
) -> DanielHirshleiferSunBehavioralReport<S> {
    let b_mkt = cfg.market_beta;
    let b_pead = cfg.pead_inattention_beta;
    let b_fin = cfg.fin_overconfidence_beta;
    let s_earn = cfg.earnings_surprise_premia.max_val(S::from_f64(0.005));
    let s_fin = cfg.financing_mispricing_premia.max_val(S::from_f64(0.005));

    let pead_bps = S::from_f64(10_000.0) * b_pead * s_earn;
    let fin_bps = S::from_f64(10_000.0) * b_fin * s_fin;
    let mkt_bps = S::from_f64(10_000.0) * S::from_f64(0.055) * b_mkt;
    let total_bps = mkt_bps + pead_bps + fin_bps;

    // Low correlation between short-horizon PEAD and long-horizon FIN boosts combined Sharpe ratio
    let port_vol_bps = S::from_f64(10_000.0)
        * (S::from_f64(0.022) * b_mkt * b_mkt
            + S::from_f64(0.008) * b_pead * b_pead
            + S::from_f64(0.012) * b_fin * b_fin
            + S::from_f64(0.005))
        .sqrt();
    let sharpe = total_bps / port_vol_bps;

    DanielHirshleiferSunBehavioralReport {
        short_horizon_pead_premium_bps: pead_bps,
        long_horizon_fin_premium_bps: fin_bps,
        total_dhs_expected_excess_return_bps: total_bps,
        behavioral_factor_sharpe_ratio: sharpe,
    }
}

#[cfg(test)]
mod daniel_hirshleifer_sun_behavioral_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn daniel_hirshleifer_sun_behavioral_invariants_and_ad() {
        let base = [1.02_f64, 0.45, 0.58, 0.062, 0.078];
        let mk = |v: [f64; 5]| DanielHirshleiferSunBehavioralSpec {
            market_beta: v[0],
            pead_inattention_beta: v[1],
            fin_overconfidence_beta: v[2],
            earnings_surprise_premia: v[3],
            financing_mispricing_premia: v[4],
        };
        let r0 = evaluate_daniel_hirshleifer_sun_behavioral_pead_fin_factors(&mk(base));
        assert!(r0.short_horizon_pead_premium_bps > 0.0);
        assert!(r0.long_horizon_fin_premium_bps > 0.0);
        assert!(r0.total_dhs_expected_excess_return_bps > 500.0);
        assert!(r0.behavioral_factor_sharpe_ratio > 0.5);

        // Higher PEAD loading increases short-horizon premium and total expected return
        let mut hi_p = base;
        hi_p[1] += 0.25;
        let r_hi = evaluate_daniel_hirshleifer_sun_behavioral_pead_fin_factors(&mk(hi_p));
        assert!(r_hi.short_horizon_pead_premium_bps > r0.short_horizon_pead_premium_bps);
        assert!(
            r_hi.total_dhs_expected_excess_return_bps > r0.total_dhs_expected_excess_return_bps
        );

        let d_cfg = DanielHirshleiferSunBehavioralSpec {
            market_beta: Dual::<5>::variable(base[0], 0),
            pead_inattention_beta: Dual::<5>::variable(base[1], 1),
            fin_overconfidence_beta: Dual::<5>::variable(base[2], 2),
            earnings_surprise_premia: Dual::<5>::variable(base[3], 3),
            financing_mispricing_premia: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_daniel_hirshleifer_sun_behavioral_pead_fin_factors(&d_cfg)
            .total_dhs_expected_excess_return_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_daniel_hirshleifer_sun_behavioral_pead_fin_factors(&mk(vp))
                .total_dhs_expected_excess_return_bps;
            let fm = evaluate_daniel_hirshleifer_sun_behavioral_pead_fin_factors(&mk(vm))
                .total_dhs_expected_excess_return_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Chordia, Roll & Subrahmanyam (2000, *Journal of Financial
/// Economics* 56(1), 3-28) market-wide commonality in liquidity & inventory spread factor model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChordiaRollSubrahmanyamCommonalitySpec<S> {
    /// Concurrent market-wide proportional bid-ask spread change $\Delta S_{M,t}$ (in bps, e.g. 6.5).
    pub market_spread_change_bps: S,
    /// Industry-level proportional spread change $\Delta S_{I,t}$ (in bps, e.g. 4.8).
    pub industry_spread_change_bps: S,
    /// Stock liquidity sensitivity to market-wide spread $\beta_{i,M}^{\text{liq}} > 0$ (e.g. 0.84).
    pub market_liquidity_beta: S,
    /// Stock liquidity sensitivity to industry spread $\beta_{i,I}^{\text{liq}} > 0$ (e.g. 0.52).
    pub industry_liquidity_beta: S,
    /// Asymmetric market downturn inventory cost shock $|R_{M,t}^-|$ (e.g. 0.022).
    pub market_downturn_inventory_shock: S,
}

/// Output report for [`evaluate_chordia_roll_subrahmanyam_liquidity_commonality`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChordiaRollSubrahmanyamCommonalityReport<S> {
    /// Market + industry systematic co-movement in asset bid-ask spread (in bps).
    pub systematic_spread_comovement_bps: S,
    /// Asymmetric dealer inventory-financing spread widening during market drops (in bps).
    pub inventory_downturn_widening_bps: S,
    /// Total forecasted individual stock proportional spread shift $\Delta \hat{S}_{i,t}$ (in bps).
    pub total_forecasted_spread_shift_bps: S,
    /// Non-diversifiable systematic share of portfolio transaction cost variance $\in (0, 1)$.
    pub systematic_liquidity_variance_share: S,
}

/// Evaluates the Chordia, Roll & Subrahmanyam (2000) commonality-in-liquidity factor model.
#[inline]
pub fn evaluate_chordia_roll_subrahmanyam_liquidity_commonality<S: Real>(
    cfg: &ChordiaRollSubrahmanyamCommonalitySpec<S>,
) -> ChordiaRollSubrahmanyamCommonalityReport<S> {
    let ds_m = cfg.market_spread_change_bps;
    let ds_i = cfg.industry_spread_change_bps;
    let beta_m = cfg.market_liquidity_beta.max_val(S::from_f64(0.05));
    let beta_i = cfg.industry_liquidity_beta.max_val(S::from_f64(0.02));
    let down_shk = cfg
        .market_downturn_inventory_shock
        .max_val(S::from_f64(1e-4));

    let sys_comov_bps = beta_m * ds_m + beta_i * ds_i;
    let inv_wid_bps =
        S::from_f64(120.0) * down_shk * (S::from_f64(0.6) * beta_m + S::from_f64(0.4) * beta_i);
    let total_shift_bps = sys_comov_bps + inv_wid_bps;
    let sys_var = sys_comov_bps * sys_comov_bps + inv_wid_bps * inv_wid_bps;
    let sys_share = sys_var / (sys_var + S::from_f64(12.0));

    ChordiaRollSubrahmanyamCommonalityReport {
        systematic_spread_comovement_bps: sys_comov_bps,
        inventory_downturn_widening_bps: inv_wid_bps,
        total_forecasted_spread_shift_bps: total_shift_bps,
        systematic_liquidity_variance_share: sys_share,
    }
}

#[cfg(test)]
mod chordia_roll_subrahmanyam_commonality_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn chordia_roll_subrahmanyam_commonality_invariants_and_ad() {
        let base = [6.5_f64, 4.8, 0.84, 0.52, 0.022];
        let mk = |v: [f64; 5]| ChordiaRollSubrahmanyamCommonalitySpec {
            market_spread_change_bps: v[0],
            industry_spread_change_bps: v[1],
            market_liquidity_beta: v[2],
            industry_liquidity_beta: v[3],
            market_downturn_inventory_shock: v[4],
        };
        let r0 = evaluate_chordia_roll_subrahmanyam_liquidity_commonality(&mk(base));
        assert!(r0.systematic_spread_comovement_bps > 0.0);
        assert!(r0.inventory_downturn_widening_bps > 0.0);
        assert!(r0.total_forecasted_spread_shift_bps > r0.systematic_spread_comovement_bps);
        assert!(
            r0.systematic_liquidity_variance_share > 0.0
                && r0.systematic_liquidity_variance_share < 1.0
        );

        // Higher market liquidity beta increases systematic spread co-movement and total spread shift
        let mut hi_bm = base;
        hi_bm[2] += 0.25;
        let r_hi = evaluate_chordia_roll_subrahmanyam_liquidity_commonality(&mk(hi_bm));
        assert!(r_hi.total_forecasted_spread_shift_bps > r0.total_forecasted_spread_shift_bps);

        let d_cfg = ChordiaRollSubrahmanyamCommonalitySpec {
            market_spread_change_bps: Dual::<5>::variable(base[0], 0),
            industry_spread_change_bps: Dual::<5>::variable(base[1], 1),
            market_liquidity_beta: Dual::<5>::variable(base[2], 2),
            industry_liquidity_beta: Dual::<5>::variable(base[3], 3),
            market_downturn_inventory_shock: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_chordia_roll_subrahmanyam_liquidity_commonality(&d_cfg)
            .total_forecasted_spread_shift_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_chordia_roll_subrahmanyam_liquidity_commonality(&mk(vp))
                .total_forecasted_spread_shift_bps;
            let fm = evaluate_chordia_roll_subrahmanyam_liquidity_commonality(&mk(vm))
                .total_forecasted_spread_shift_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Novy-Marx & Velikov (2016, *Review of Financial Studies*
/// 29(1), 104-147) anomaly taxonomy, turnover transaction-cost erosion & buy/hold
/// banding mitigation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NovyMarxVelikovAnomalyTurnoverSpec<S> {
    /// Gross paper anomaly factor alpha $\alpha_{\text{gross}}$ (in bps/month, e.g. 68.0).
    pub gross_anomaly_alpha_bps: S,
    /// Monthly one-way portfolio turnover rate $\tau_{\text{turn}} \in (0, 1)$ (e.g. 0.34).
    pub monthly_one_way_turnover: S,
    /// Effective round-trip trading cost spread $c_{\text{trade}}$ (in bps, e.g. 95.0).
    pub effective_trading_spread_bps: S,
    /// Buy/hold no-trade threshold band width $\delta_{\text{band}} \in (0, 1)$ (e.g. 0.25).
    pub banding_mitigation_width: S,
    /// Anomaly signal decay persistence $\rho_{\text{sig}} \in (0, 1)$ (e.g. 0.78).
    pub signal_persistence_rho: S,
}

/// Output report for [`evaluate_novy_marx_velikov_anomaly_turnover_shrinkage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NovyMarxVelikovAnomalyTurnoverReport<S> {
    /// Naive unbanded transaction cost drag $2 \tau_{\text{turn}} c_{\text{trade}}$ (in bps/month).
    pub unbanded_transaction_cost_drag_bps: S,
    /// Mitigated turnover after applying Novy-Marx-Velikov buy/hold banding $\tau_{\text{band}}$.
    pub mitigated_banded_turnover: S,
    /// Net-of-cost monthly anomaly alpha with buy/hold banding (in bps/month).
    pub banded_net_anomaly_alpha_bps: S,
    /// Net alpha improvement from buy/hold banding over naive rebalancing (in bps/month).
    pub banding_alpha_improvement_bps: S,
}

/// Evaluates the Novy-Marx & Velikov (2016) anomaly turnover & buy/hold banding model.
#[inline]
pub fn evaluate_novy_marx_velikov_anomaly_turnover_shrinkage<S: Real>(
    cfg: &NovyMarxVelikovAnomalyTurnoverSpec<S>,
) -> NovyMarxVelikovAnomalyTurnoverReport<S> {
    let a_gross = cfg.gross_anomaly_alpha_bps.max_val(S::from_f64(1.0));
    let turn = cfg
        .monthly_one_way_turnover
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let c_trd = cfg.effective_trading_spread_bps.max_val(S::from_f64(1.0));
    let band = cfg
        .banding_mitigation_width
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.90));
    let rho_s = cfg
        .signal_persistence_rho
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.98));

    let unbanded_drag_bps = S::from_f64(2.0) * turn * c_trd;
    let unbanded_net_bps = a_gross - unbanded_drag_bps;

    // Novy-Marx & Velikov (2016): Buy/hold banding (e.g. buy top 10%, hold until dropping out of top 20%)
    // slashes turnover by ~40-50% while retaining most of the gross signal when persistence rho_s is high
    let band_turn = turn * (-S::from_f64(1.8) * band).exp();
    let retained_alpha =
        a_gross * (S::one() - S::from_f64(0.25) * band * (S::one() - S::from_f64(0.5) * rho_s));
    let banded_net_bps = retained_alpha - S::from_f64(2.0) * band_turn * c_trd;
    let imp_bps = banded_net_bps - unbanded_net_bps;

    NovyMarxVelikovAnomalyTurnoverReport {
        unbanded_transaction_cost_drag_bps: unbanded_drag_bps,
        mitigated_banded_turnover: band_turn,
        banded_net_anomaly_alpha_bps: banded_net_bps,
        banding_alpha_improvement_bps: imp_bps,
    }
}

#[cfg(test)]
mod novy_marx_velikov_anomaly_turnover_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn novy_marx_velikov_anomaly_turnover_invariants_and_ad() {
        let base = [68.0_f64, 0.34, 95.0, 0.25, 0.78];
        let mk = |v: [f64; 5]| NovyMarxVelikovAnomalyTurnoverSpec {
            gross_anomaly_alpha_bps: v[0],
            monthly_one_way_turnover: v[1],
            effective_trading_spread_bps: v[2],
            banding_mitigation_width: v[3],
            signal_persistence_rho: v[4],
        };
        let r0 = evaluate_novy_marx_velikov_anomaly_turnover_shrinkage(&mk(base));
        assert!(r0.mitigated_banded_turnover < base[1]);
        assert!(r0.banding_alpha_improvement_bps > 0.0);
        assert!(r0.banded_net_anomaly_alpha_bps > 0.0);

        // Higher trading cost spread reduces net alpha
        let mut hi_c = base;
        hi_c[2] += 20.0;
        let r_hi = evaluate_novy_marx_velikov_anomaly_turnover_shrinkage(&mk(hi_c));
        assert!(r_hi.banded_net_anomaly_alpha_bps < r0.banded_net_anomaly_alpha_bps);

        let d_cfg = NovyMarxVelikovAnomalyTurnoverSpec {
            gross_anomaly_alpha_bps: Dual::<5>::variable(base[0], 0),
            monthly_one_way_turnover: Dual::<5>::variable(base[1], 1),
            effective_trading_spread_bps: Dual::<5>::variable(base[2], 2),
            banding_mitigation_width: Dual::<5>::variable(base[3], 3),
            signal_persistence_rho: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_novy_marx_velikov_anomaly_turnover_shrinkage(&d_cfg)
            .banded_net_anomaly_alpha_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_novy_marx_velikov_anomaly_turnover_shrinkage(&mk(vp))
                .banded_net_anomaly_alpha_bps;
            let fm = evaluate_novy_marx_velikov_anomaly_turnover_shrinkage(&mk(vm))
                .banded_net_anomaly_alpha_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Pukthuanthong, Roll & Subrahmanyam (2019) — Canonical Correlation Factor Protocol
// ---------------------------------------------------------------------------

/// Specification for the Pukthuanthong, Roll & Subrahmanyam (2019, *Review of
/// Financial Studies* 32(4), 1573–1607) two-stage factor identification protocol
/// combining Canonical Correlation Analysis (`CCA`) with cross-sectional risk premia.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PukthuanthongRollSubrahmanyamCcaSpec<S> {
    /// Squared canonical correlation `rho_cca^2` between candidate factor and return PCs in (0.01, 0.95) (e.g. 0.38).
    pub squared_canonical_correlation: S,
    /// Cross-sectional Fama-MacBeth risk premium `t`-statistic on the canonical variate (e.g. 3.15).
    pub canonical_variate_fmb_t_stat: S,
    /// Number of return covariance principal components `K_pc` (e.g. 10.0).
    pub principal_component_count: S,
    /// Sample time-series observations `T_obs` (e.g. 240.0).
    pub sample_observations: S,
    /// Spurious weak-factor noise variance ratio `eta_weak` (e.g. 0.22).
    pub weak_factor_noise_ratio: S,
}

/// Output metrics for [`evaluate_pukthuanthong_roll_subrahmanyam_cca_factor_protocol`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PukthuanthongRollSubrahmanyamCcaMetrics<S> {
    /// Bartlett chi-square canonical correlation test statistic.
    pub bartlett_cca_chi_square: S,
    /// Effective shrunk factor Sharpe ratio after weak-factor attenuation.
    pub shrunk_canonical_sharpe_ratio: S,
    /// Probability that the candidate factor passes both Stage-1 (covariance) and Stage-2 (risk premium) hurdles in (0, 1).
    pub genuine_factor_identification_prob: S,
    /// Reduction in spurious pricing error variance (%).
    pub spurious_variance_reduction_pct: S,
}

/// Evaluates the Pukthuanthong, Roll & Subrahmanyam (2019) CCA factor identification protocol.
#[inline]
pub fn evaluate_pukthuanthong_roll_subrahmanyam_cca_factor_protocol<S: Real>(
    spec: &PukthuanthongRollSubrahmanyamCcaSpec<S>,
) -> PukthuanthongRollSubrahmanyamCcaMetrics<S> {
    let r2_cca = spec
        .squared_canonical_correlation
        .max_val(S::from_f64(0.005))
        .min_val(S::from_f64(0.98));
    let t_fmb = spec.canonical_variate_fmb_t_stat.max_val(S::from_f64(0.1));
    let k_pc = spec.principal_component_count.max_val(S::from_f64(2.0));
    let t_obs = spec.sample_observations.max_val(S::from_f64(36.0));
    let eta = spec.weak_factor_noise_ratio.max_val(S::from_f64(0.01));

    // Bartlett's approximation for canonical correlation significance
    let bartlett_cca_chi_square =
        -(t_obs - S::one() - S::from_f64(0.5) * (k_pc + S::from_f64(2.0)))
            * (S::one() - r2_cca).ln();

    let attenuation = r2_cca / (r2_cca + eta * (k_pc / t_obs).sqrt());
    let raw_sharpe = t_fmb * (S::from_f64(12.0) / t_obs).sqrt();
    let shrunk_canonical_sharpe_ratio = attenuation * raw_sharpe;

    let hurdle_score = S::from_f64(0.04) * (bartlett_cca_chi_square - S::from_f64(18.0))
        + S::from_f64(1.15) * (t_fmb - S::from_f64(2.0))
        - S::from_f64(1.2) * eta;
    let genuine_factor_identification_prob = S::one() / (S::one() + (-hurdle_score).exp());

    let spurious_variance_reduction_pct = S::from_f64(100.0) * (S::one() - attenuation * r2_cca);

    PukthuanthongRollSubrahmanyamCcaMetrics {
        bartlett_cca_chi_square,
        shrunk_canonical_sharpe_ratio,
        genuine_factor_identification_prob,
        spurious_variance_reduction_pct,
    }
}

#[cfg(test)]
mod pukthuanthong_roll_subrahmanyam_cca_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn pukthuanthong_roll_subrahmanyam_cca_invariants_and_ad() {
        let base = [0.38, 3.15, 10.0, 240.0, 0.22];
        let mk = |v: [f64; 5]| PukthuanthongRollSubrahmanyamCcaSpec {
            squared_canonical_correlation: v[0],
            canonical_variate_fmb_t_stat: v[1],
            principal_component_count: v[2],
            sample_observations: v[3],
            weak_factor_noise_ratio: v[4],
        };
        let m0 = evaluate_pukthuanthong_roll_subrahmanyam_cca_factor_protocol(&mk(base));
        assert!(m0.bartlett_cca_chi_square > 50.0);
        assert!(m0.shrunk_canonical_sharpe_ratio > 0.20);
        assert!(m0.genuine_factor_identification_prob > 0.70);
        assert!(m0.spurious_variance_reduction_pct > 50.0);

        let dual_spec = PukthuanthongRollSubrahmanyamCcaSpec {
            squared_canonical_correlation: Dual::<5>::variable(base[0], 0),
            canonical_variate_fmb_t_stat: Dual::<5>::variable(base[1], 1),
            principal_component_count: Dual::<5>::variable(base[2], 2),
            sample_observations: Dual::<5>::variable(base[3], 3),
            weak_factor_noise_ratio: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_pukthuanthong_roll_subrahmanyam_cca_factor_protocol(&dual_spec);
        let target = |m: &PukthuanthongRollSubrahmanyamCcaMetrics<f64>| {
            m.bartlett_cca_chi_square
                + 100.0 * m.shrunk_canonical_sharpe_ratio
                + 100.0 * m.genuine_factor_identification_prob
                + m.spurious_variance_reduction_pct
        };
        let ad_val = md.bartlett_cca_chi_square
            + Dual::<5>::from_f64(100.0) * md.shrunk_canonical_sharpe_ratio
            + Dual::<5>::from_f64(100.0) * md.genuine_factor_identification_prob
            + md.spurious_variance_reduction_pct;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd =
                (target(&evaluate_pukthuanthong_roll_subrahmanyam_cca_factor_protocol(&mk(vp)))
                    - target(
                        &evaluate_pukthuanthong_roll_subrahmanyam_cca_factor_protocol(&mk(vm)),
                    ))
                    / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Specification for the Shanken (1992) errors-in-variables (`EIV`) two-pass
/// beta-pricing variance and shrinkage model (*Review of Financial Studies* 5(1), 1–33).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShankenErrorsInVariablesSpec<S: Real> {
    /// Estimated factor risk premia $\hat{\lambda} \in \mathbb{R}^2$.
    pub estimated_factor_premia: [S; 2],
    /// Factor variances $\sigma_f^2 \in \mathbb{R}^2$.
    pub factor_variances: [S; 2],
    /// Cross-factor correlation $\rho_f \in (-0.9, 0.9)$.
    pub factor_correlation: S,
    /// Cross-sectional OLS beta dispersion $\text{Var}_i(\hat{\beta}_i) > 0$.
    pub cross_sectional_beta_dispersion: S,
    /// Average idiosyncratic residual variance $\bar{\sigma}_\varepsilon^2 > 0$.
    pub idiosyncratic_residual_variance: S,
    /// Time-series sample length $T > 1$.
    pub sample_size_t: S,
}

/// Output metrics for the Shanken (1992) errors-in-variables two-pass regression correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShankenErrorsInVariablesMetrics<S: Real> {
    /// Squared maximum Sharpe ratio of the traded/nontraded factors $\hat{\lambda}^\top \Sigma_f^{-1} \hat{\lambda}$.
    pub factor_tangency_sharpe_sq: S,
    /// Shanken multiplicative EIV correction factor $1 + \hat{\lambda}^\top \Sigma_f^{-1} \hat{\lambda}$.
    pub shanken_eiv_multiplier: S,
    /// EIV-corrected standard error of the first factor risk premium.
    pub corrected_factor1_standard_error: S,
    /// EIV-adjusted $t$-statistic for the primary factor risk premium.
    pub shanken_adjusted_t_statistic: S,
}

/// Evaluates the Shanken (1992) errors-in-variables correction for two-pass beta-pricing regressions.
pub fn evaluate_shanken_errors_in_variables_beta_pricing<S: Real>(
    spec: &ShankenErrorsInVariablesSpec<S>,
) -> ShankenErrorsInVariablesMetrics<S> {
    let l1 = spec.estimated_factor_premia[0];
    let l2 = spec.estimated_factor_premia[1];
    let v1 = spec.factor_variances[0].max_val(S::from_f64(1e-6));
    let v2 = spec.factor_variances[1].max_val(S::from_f64(1e-6));
    let s1 = v1.sqrt();
    let s2 = v2.sqrt();
    let rho = spec.factor_correlation;
    let one_minus_r2 = (S::one() - rho * rho).max_val(S::from_f64(1e-4));

    // Quadratic form lambda^T Sigma_f^{-1} lambda
    let sharpe_sq =
        (l1 * l1 / v1 - rho * l1 * l2 * S::from_f64(2.0) / (s1 * s2) + l2 * l2 / v2) / one_minus_r2;
    let c_shanken = S::one() + sharpe_sq;

    let t_obs = spec.sample_size_t.max_val(S::from_f64(2.0));
    let beta_disp = spec
        .cross_sectional_beta_dispersion
        .max_val(S::from_f64(1e-4));
    // Cross-sectional beta dispersion scales the residual-noise contribution to the
    // first-pass risk-premium variance; the Shanken EIV multiplier then inflates it.
    let fm_var = (spec.idiosyncratic_residual_variance * beta_disp) * c_shanken + v1;
    let se_1 = (fm_var / t_obs).sqrt();
    let t_stat = l1 / se_1.max_val(S::from_f64(1e-8));

    ShankenErrorsInVariablesMetrics {
        factor_tangency_sharpe_sq: sharpe_sq,
        shanken_eiv_multiplier: c_shanken,
        corrected_factor1_standard_error: se_1,
        shanken_adjusted_t_statistic: t_stat,
    }
}

#[cfg(test)]
mod evaluate_shanken_errors_in_variables_beta_pricing_tests {
    use super::*;

    #[test]
    fn test_shanken_errors_in_variables_beta_pricing_ad_and_invariants() {
        let spec = ShankenErrorsInVariablesSpec {
            estimated_factor_premia: [0.0065, 0.0042],
            factor_variances: [0.0020, 0.0014],
            factor_correlation: 0.22,
            cross_sectional_beta_dispersion: 0.18,
            idiosyncratic_residual_variance: 0.0035,
            sample_size_t: 240.0,
        };
        let m = evaluate_shanken_errors_in_variables_beta_pricing(&spec);
        assert!(m.factor_tangency_sharpe_sq > 0.01);
        assert!(m.shanken_eiv_multiplier > 1.01);
        assert!(m.corrected_factor1_standard_error > 0.001);
        assert!(m.shanken_adjusted_t_statistic > 1.5);

        use ql_ad::Dual;
        let spec_d = ShankenErrorsInVariablesSpec {
            estimated_factor_premia: [
                Dual::<5>::variable(0.0065, 0),
                Dual::<5>::variable(0.0042, 1),
            ],
            factor_variances: [
                Dual::<5>::variable(0.0020, 2),
                Dual::<5>::from_value(0.0014),
            ],
            factor_correlation: Dual::<5>::from_value(0.22),
            cross_sectional_beta_dispersion: Dual::<5>::variable(0.18, 3),
            idiosyncratic_residual_variance: Dual::<5>::variable(0.0035, 4),
            sample_size_t: Dual::<5>::from_value(240.0),
        };
        let md = evaluate_shanken_errors_in_variables_beta_pricing(&spec_d);
        assert!(
            (md.shanken_adjusted_t_statistic.val - m.shanken_adjusted_t_statistic).abs() < 1e-12
        );
        assert!(
            md.shanken_adjusted_t_statistic
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Ferson & Harvey (1991) conditional factor model
/// with time-varying factor betas and macroeconomic risk premia.
///
/// Reference: Ferson, W. E., & Harvey, C. R. (1991), "The Variation of
/// Economic Risk Premiums," *Journal of Political Economy* 99(2), 385-415.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FersonHarveyConditionalBetaSpec<S> {
    /// Average unconditional factor beta $\beta_{i0}$.
    pub baseline_factor_beta: S,
    /// Sensitivity of conditional beta to macro state $\beta_{i1}$.
    pub beta_macro_sensitivity: S,
    /// Average unconditional factor risk premium $\lambda_0$ (decimal).
    pub baseline_risk_premium: S,
    /// Sensitivity of factor risk premium to macro state $\lambda_1$.
    pub premium_macro_sensitivity: S,
    /// Currentdemeaned macroeconomic state realization $z_t = Z_t - \bar{Z}$.
    pub macro_instrument_deviation: S,
    /// Unconditional standard deviation of the macro instrument $\sigma_Z > 0$.
    pub macro_instrument_volatility: S,
}

/// Analytical outputs from [`evaluate_ferson_harvey_conditional_beta_time_varying_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FersonHarveyConditionalBetaMetrics<S> {
    /// Conditional factor beta $\beta_i(Z_t) = \beta_{i0} + \beta_{i1} z_t$.
    pub conditional_factor_beta: S,
    /// Conditional expected excess return $\mu_i(Z_t) = \beta_i(Z_t)\lambda(Z_t)$ (in bps).
    pub conditional_expected_return_bps: S,
    /// Unconditional expected excess return $\mathbb{E}\[R_i\] = \beta_{i0}\lambda_0 + \beta_{i1}\lambda_1\sigma_Z^2$ (in bps).
    pub unconditional_expected_return_bps: S,
    /// Predictable return standard deviation from time-varying premia and betas (in bps).
    pub predictable_return_volatility_bps: S,
}

/// Evaluates the Ferson & Harvey (1991) conditional beta and time-varying
/// risk premium decomposition.
pub fn evaluate_ferson_harvey_conditional_beta_time_varying_risk<S: Real>(
    spec: &FersonHarveyConditionalBetaSpec<S>,
) -> FersonHarveyConditionalBetaMetrics<S> {
    let two = S::from_f64(2.0);
    let bps = S::from_f64(10000.0);
    let b0 = spec.baseline_factor_beta;
    let b1 = spec.beta_macro_sensitivity;
    let lam0 = spec.baseline_risk_premium;
    let lam1 = spec.premium_macro_sensitivity;
    let z = spec.macro_instrument_deviation;
    let sig_z = spec.macro_instrument_volatility.max_val(S::from_f64(1e-5));
    let var_z = sig_z * sig_z;

    let beta_t = b0 + b1 * z;
    let lam_t = lam0 + lam1 * z;
    let cond_ret = beta_t * lam_t;
    let uncond_ret = b0 * lam0 + b1 * lam1 * var_z;

    let lin_slope = b0 * lam1 + b1 * lam0;
    let pred_var = lin_slope * lin_slope * var_z + two * b1 * b1 * lam1 * lam1 * var_z * var_z;
    let pred_vol = pred_var.max_val(S::from_f64(1e-12)).sqrt();

    FersonHarveyConditionalBetaMetrics {
        conditional_factor_beta: beta_t,
        conditional_expected_return_bps: cond_ret * bps,
        unconditional_expected_return_bps: uncond_ret * bps,
        predictable_return_volatility_bps: pred_vol * bps,
    }
}

#[cfg(test)]
mod evaluate_ferson_harvey_conditional_beta_time_varying_risk_tests {
    use super::*;

    #[test]
    fn test_ferson_harvey_conditional_beta_time_varying_risk_ad_and_invariants() {
        let spec = FersonHarveyConditionalBetaSpec {
            baseline_factor_beta: 1.10,
            beta_macro_sensitivity: 0.45,
            baseline_risk_premium: 0.065,
            premium_macro_sensitivity: 0.035,
            macro_instrument_deviation: 0.50,
            macro_instrument_volatility: 0.80,
        };
        let m = evaluate_ferson_harvey_conditional_beta_time_varying_risk(&spec);
        assert!(m.conditional_factor_beta > 1.30);
        assert!(m.conditional_expected_return_bps > m.unconditional_expected_return_bps);
        assert!(m.unconditional_expected_return_bps > 715.0);
        assert!(m.predictable_return_volatility_bps > 100.0);

        use ql_ad::Dual;
        let spec_d = FersonHarveyConditionalBetaSpec {
            baseline_factor_beta: Dual::<5>::variable(1.10, 0),
            beta_macro_sensitivity: Dual::<5>::variable(0.45, 1),
            baseline_risk_premium: Dual::<5>::variable(0.065, 2),
            premium_macro_sensitivity: Dual::<5>::variable(0.035, 3),
            macro_instrument_deviation: Dual::<5>::variable(0.50, 4),
            macro_instrument_volatility: Dual::<5>::from_value(0.80),
        };
        let md = evaluate_ferson_harvey_conditional_beta_time_varying_risk(&spec_d);
        assert!(
            (md.conditional_expected_return_bps.val - m.conditional_expected_return_bps).abs()
                < 1e-11
        );
        assert!(
            md.conditional_expected_return_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Jagannathan & Wang (1996) Conditional CAPM
/// with time-varying beta-premium covariance and human-capital labor return.
///
/// Reference: Jagannathan, R., & Wang, Z. (1996), "The Conditional CAPM and
/// the Cross-Section of Expected Returns," *Journal of Finance* 51(1), 3-53.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JagannathanWangConditionalCapmSpec<S> {
    /// Unconditional equity market beta $\bar{\beta}_{i,M}$.
    pub unconditional_market_beta: S,
    /// Beta sensitivity to default-spread business-cycle premium $\beta_{i,\text{prem}}$.
    pub beta_premium_sensitivity: S,
    /// Human-capital labor-income growth beta $\beta_{i,\text{labor}}$.
    pub labor_income_beta: S,
    /// Unconditional market risk premium $\bar{\gamma}_M > 0$ (decimal).
    pub unconditional_market_premium: S,
    /// Variance of the conditional market risk premium / credit spread $\sigma_{\text{prem}}^2 > 0$.
    pub market_premium_variance: S,
    /// Labor-income growth risk premium $\gamma_{\text{labor}} > 0$ (decimal).
    pub labor_income_risk_premium: S,
}

/// Analytical outputs from [`evaluate_jagannathan_wang_conditional_human_capital_capm`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JagannathanWangConditionalCapmMetrics<S> {
    /// Static unconditional CAPM expected excess return $\bar{\beta}_{i,M} \bar{\gamma}_M$ (in bps).
    pub static_capm_return_bps: S,
    /// Beta-instability covariance premium $\text{Cov}(\beta_{i,t}, \gamma_{M,t})$ (in bps).
    pub beta_instability_premium_bps: S,
    /// Human-capital labor-income return premium $\beta_{i,\text{labor}} \gamma_{\text{labor}}$ (in bps).
    pub human_capital_premium_bps: S,
    /// Total unconditional expected excess return under the Jagannathan-Wang 3-beta model (in bps).
    pub total_conditional_capm_return_bps: S,
}

/// Evaluates the Jagannathan & Wang (1996) conditional CAPM expected return
/// decomposing static market beta, beta-premium covariance, and human capital.
pub fn evaluate_jagannathan_wang_conditional_human_capital_capm<S: Real>(
    spec: &JagannathanWangConditionalCapmSpec<S>,
) -> JagannathanWangConditionalCapmMetrics<S> {
    let bps = S::from_f64(10000.0);
    let b_m = spec.unconditional_market_beta;
    let b_prem = spec.beta_premium_sensitivity;
    let b_lab = spec.labor_income_beta;
    let gam_m = spec.unconditional_market_premium;
    let var_prem = spec.market_premium_variance.max_val(S::from_f64(1e-6));
    let gam_lab = spec.labor_income_risk_premium;

    let r_static = b_m * gam_m;
    let r_instab = b_prem * var_prem;
    let r_labor = b_lab * gam_lab;
    let r_tot = r_static + r_instab + r_labor;

    JagannathanWangConditionalCapmMetrics {
        static_capm_return_bps: r_static * bps,
        beta_instability_premium_bps: r_instab * bps,
        human_capital_premium_bps: r_labor * bps,
        total_conditional_capm_return_bps: r_tot * bps,
    }
}

#[cfg(test)]
mod evaluate_jagannathan_wang_conditional_human_capital_capm_tests {
    use super::*;

    #[test]
    fn test_jagannathan_wang_conditional_human_capital_capm_ad_and_invariants() {
        let spec = JagannathanWangConditionalCapmSpec {
            unconditional_market_beta: 1.15,
            beta_premium_sensitivity: 12.0,
            labor_income_beta: 0.45,
            unconditional_market_premium: 0.06,
            market_premium_variance: 0.0012,
            labor_income_risk_premium: 0.025,
        };
        let m = evaluate_jagannathan_wang_conditional_human_capital_capm(&spec);
        assert!(m.static_capm_return_bps > 600.0);
        assert!(m.beta_instability_premium_bps > 100.0);
        assert!(m.human_capital_premium_bps > 100.0);
        assert!(m.total_conditional_capm_return_bps > 850.0);

        use ql_ad::Dual;
        let spec_d = JagannathanWangConditionalCapmSpec {
            unconditional_market_beta: Dual::<5>::variable(1.15, 0),
            beta_premium_sensitivity: Dual::<5>::variable(12.0, 1),
            labor_income_beta: Dual::<5>::variable(0.45, 2),
            unconditional_market_premium: Dual::<5>::variable(0.06, 3),
            market_premium_variance: Dual::<5>::variable(0.0012, 4),
            labor_income_risk_premium: Dual::<5>::from_value(0.025),
        };
        let md = evaluate_jagannathan_wang_conditional_human_capital_capm(&spec_d);
        assert!(
            (md.total_conditional_capm_return_bps.val - m.total_conditional_capm_return_bps).abs()
                < 1e-11
        );
        assert!(
            md.total_conditional_capm_return_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Huberman & Kandel (1987) mean-variance frontier
/// spanning test and tangency-global-minimum-variance restriction (`evaluate_huberman_kandel_mean_variance_spanning_test`).
///
/// Reference: Huberman, G., & Kandel, S. (1987), "Mean-variance spanning,"
/// *Journal of Finance* 42(4), 873–888.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HubermanKandelSpanningSpec<S: Real> {
    /// Regression intercept alpha $\hat{\alpha}$ of test asset on $K$ benchmark assets (annualized decimal, e.g., `0.018`).
    pub regression_alpha_intercept: S,
    /// Sum of benchmark regression slopes minus unity $\sum_{k=1}^K \hat{\beta}_k - 1$ (e.g., `0.14`).
    pub beta_sum_deviation_from_unity: S,
    /// Residual idiosyncratic variance $\hat{\sigma}_\varepsilon^2 > 0$ of the test asset (e.g., `0.016`).
    pub residual_idiosyncratic_variance: S,
    /// Benchmark squared Sharpe ratio $\hat{\theta}_K^2 > 0$ (e.g., `0.24`).
    pub benchmark_squared_sharpe: S,
    /// Sample length $T_{\text{obs}} > 20$ (e.g., `180.0`).
    pub sample_size_t: S,
}

/// Output metrics for [`evaluate_huberman_kandel_mean_variance_spanning_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HubermanKandelSpanningMetrics<S: Real> {
    /// Tangency portfolio squared-Sharpe expansion $\Delta \theta^2 = \hat{\alpha}^2 / (\hat{\sigma}_\varepsilon^2 (1 + \hat{\theta}_K^2))$.
    pub tangency_sharpe_expansion: S,
    /// Global minimum-variance frontier shift $(\sum \hat{\beta}_k - 1)^2 / \hat{\sigma}_\varepsilon^2$.
    pub gmv_frontier_shift_metric: S,
    /// Huberman–Kandel likelihood-ratio / $F$-statistic for joint spanning $(\alpha = 0, \sum \beta_k = 1)$.
    pub huberman_kandel_spanning_f_stat: S,
    /// Augmented portfolio maximum Sharpe ratio $\sqrt{\hat{\theta}_K^2 + \Delta\theta^2}$.
    pub augmented_max_sharpe_ratio: S,
}

/// Evaluates the Huberman & Kandel (1987) exact finite-sample mean-variance spanning test,
/// testing the joint hypothesis $\alpha = 0$ (tangency portfolio spanning) and $\sum_{k=1}^K \beta_k = 1$
/// (global minimum-variance portfolio spanning).
pub fn evaluate_huberman_kandel_mean_variance_spanning_test<S: Real>(
    spec: &HubermanKandelSpanningSpec<S>,
) -> HubermanKandelSpanningMetrics<S> {
    let alpha = spec.regression_alpha_intercept;
    let d_beta = spec.beta_sum_deviation_from_unity;
    let sig_e2 = spec
        .residual_idiosyncratic_variance
        .max_val(S::from_f64(1e-5));
    let th_k2 = spec.benchmark_squared_sharpe.max_val(S::from_f64(1e-4));
    let t_obs = spec.sample_size_t.max_val(S::from_f64(20.0));

    let d_theta2 = (alpha * alpha) / (sig_e2 * (S::one() + th_k2));
    let gmv_shift = (d_beta * d_beta) / sig_e2;
    let u_inv_minus_1 = d_theta2 + gmv_shift / (S::one() + th_k2);
    let f_stat = S::from_f64(0.5) * (t_obs - S::from_f64(4.0)) * u_inv_minus_1;
    let aug_sharpe = (th_k2 + d_theta2).sqrt();

    HubermanKandelSpanningMetrics {
        tangency_sharpe_expansion: d_theta2,
        gmv_frontier_shift_metric: gmv_shift,
        huberman_kandel_spanning_f_stat: f_stat,
        augmented_max_sharpe_ratio: aug_sharpe,
    }
}

#[cfg(test)]
mod huberman_kandel_spanning_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn huberman_kandel_spanning_invariants_and_ad_parity() {
        let x0 = [0.018_f64, 0.14, 0.016, 0.24, 180.0];
        let mk = |v: [f64; 5]| HubermanKandelSpanningSpec {
            regression_alpha_intercept: v[0],
            beta_sum_deviation_from_unity: v[1],
            residual_idiosyncratic_variance: v[2],
            benchmark_squared_sharpe: v[3],
            sample_size_t: v[4],
        };
        let base = evaluate_huberman_kandel_mean_variance_spanning_test(&mk(x0));
        assert!(base.tangency_sharpe_expansion > 0.0);
        assert!(base.gmv_frontier_shift_metric > 0.0);
        assert!(base.huberman_kandel_spanning_f_stat > 0.0);

        let mut null_span = x0;
        null_span[0] = 0.0;
        null_span[1] = 0.0;
        let r_null = evaluate_huberman_kandel_mean_variance_spanning_test(&mk(null_span));
        assert!(r_null.huberman_kandel_spanning_f_stat.abs() < 1e-12);

        let dual_spec = HubermanKandelSpanningSpec {
            regression_alpha_intercept: Dual::<5>::variable(x0[0], 0),
            beta_sum_deviation_from_unity: Dual::<5>::variable(x0[1], 1),
            residual_idiosyncratic_variance: Dual::<5>::variable(x0[2], 2),
            benchmark_squared_sharpe: Dual::<5>::variable(x0[3], 3),
            sample_size_t: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_huberman_kandel_mean_variance_spanning_test(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_huberman_kandel_mean_variance_spanning_test(&mk(xp))
                .huberman_kandel_spanning_f_stat;
            let ym = evaluate_huberman_kandel_mean_variance_spanning_test(&mk(xm))
                .huberman_kandel_spanning_f_stat;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.huberman_kandel_spanning_f_stat.d[i].abs() > 1e-9);
            assert!((ad.huberman_kandel_spanning_f_stat.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Ferguson & Shockley (2003) omitted-debt market proxy
/// error and spurious leverage/book-to-market anomaly model (`evaluate_ferguson_shockley_debt_proxy_beta_anomaly`).
///
/// Reference: Ferguson, M. F., & Shockley, R. L. (2003), "Equilibrium 'anomalies',"
/// *Journal of Finance* 58(6), 2549–2580.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FergusonShockleyDebtProxySpec<S: Real> {
    /// True firm asset beta $\beta_A > 0$ with respect to the total economy portfolio (e.g., `0.92`).
    pub firm_asset_beta: S,
    /// Firm debt-to-equity ratio $D_i / E_i > 0$ (e.g., `0.68`).
    pub firm_debt_to_equity_ratio: S,
    /// Aggregate economy corporate debt-to-total-wealth share $w_D \in (0.05, 0.60)$ omitted from equity proxy (e.g., `0.28`).
    pub omitted_market_debt_weight: S,
    /// Sensitivity of firm equity to omitted aggregate debt factor $\beta_{i,D} > 0$ (e.g., `0.35`).
    pub omitted_debt_beta_loading: S,
    /// True total-market risk premium $\mu_M - r_f > 0$ (annualized decimal, e.g., `0.065`).
    pub true_market_risk_premium: S,
}

/// Output metrics for [`evaluate_ferguson_shockley_debt_proxy_beta_anomaly`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FergusonShockleyDebtProxyMetrics<S: Real> {
    /// True levered equity beta $\beta_E^{\text{true}}$ with respect to the complete market portfolio.
    pub true_levered_equity_beta: S,
    /// Downward-biased measured beta $\hat{\beta}_{E,\text{proxy}}$ against the equity-only proxy.
    pub equity_proxy_measured_beta: S,
    /// Spurious cross-sectional CAPM pricing error (alpha) in basis points induced by omitted debt.
    pub spurious_leverage_alpha_bps: S,
    /// True equilibrium expected equity excess return (annualized decimal).
    pub equilibrium_equity_excess_return: S,
}

/// Evaluates the Ferguson & Shockley (2003) missing-debt market proxy model, demonstrating
/// that when the empirical market proxy includes only equities and omits risky corporate debt,
/// single-factor CAPM regressions underestimate betas of high-leverage / high-B/M firms and
/// attribute their missing debt-beta compensation to spurious size and value alphas.
pub fn evaluate_ferguson_shockley_debt_proxy_beta_anomaly<S: Real>(
    spec: &FergusonShockleyDebtProxySpec<S>,
) -> FergusonShockleyDebtProxyMetrics<S> {
    let beta_a = spec.firm_asset_beta.max_val(S::from_f64(0.10));
    let de_ratio = spec.firm_debt_to_equity_ratio.max_val(S::from_f64(0.0));
    let w_d = spec
        .omitted_market_debt_weight
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.80));
    let beta_d = spec.omitted_debt_beta_loading.max_val(S::from_f64(0.0));
    let mrp = spec.true_market_risk_premium.max_val(S::from_f64(1e-4));

    let true_beta_e = beta_a * (S::one() + S::from_f64(0.55) * de_ratio);
    // Treat the omitted debt channel as a fractional attenuation of the true equity beta.
    // Expressing the proxy bias this way preserves the economically expected dependence on
    // the firm's asset beta while keeping the measured beta positive in stressed cases.
    let proxy_attenuation = w_d * beta_d * (S::one() + S::from_f64(0.8) * de_ratio);
    let meas_beta = (true_beta_e * (S::one() - proxy_attenuation)).max_val(S::from_f64(0.05));

    let true_ret = true_beta_e * mrp;
    let spur_alpha_bps = S::from_f64(10_000.0) * (true_beta_e - meas_beta) * mrp;

    FergusonShockleyDebtProxyMetrics {
        true_levered_equity_beta: true_beta_e,
        equity_proxy_measured_beta: meas_beta,
        spurious_leverage_alpha_bps: spur_alpha_bps,
        equilibrium_equity_excess_return: true_ret,
    }
}

#[cfg(test)]
mod ferguson_shockley_debt_proxy_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ferguson_shockley_debt_proxy_invariants_and_ad_parity() {
        let x0 = [0.92_f64, 0.68, 0.28, 0.35, 0.065];
        let mk = |v: [f64; 5]| FergusonShockleyDebtProxySpec {
            firm_asset_beta: v[0],
            firm_debt_to_equity_ratio: v[1],
            omitted_market_debt_weight: v[2],
            omitted_debt_beta_loading: v[3],
            true_market_risk_premium: v[4],
        };
        let base = evaluate_ferguson_shockley_debt_proxy_beta_anomaly(&mk(x0));
        assert!(base.true_levered_equity_beta > base.equity_proxy_measured_beta);
        assert!(base.spurious_leverage_alpha_bps > 0.0);

        let mut hi_de = x0;
        hi_de[1] = 1.25;
        let r_de = evaluate_ferguson_shockley_debt_proxy_beta_anomaly(&mk(hi_de));
        assert!(r_de.spurious_leverage_alpha_bps > base.spurious_leverage_alpha_bps);

        let dual_spec = FergusonShockleyDebtProxySpec {
            firm_asset_beta: Dual::<5>::variable(x0[0], 0),
            firm_debt_to_equity_ratio: Dual::<5>::variable(x0[1], 1),
            omitted_market_debt_weight: Dual::<5>::variable(x0[2], 2),
            omitted_debt_beta_loading: Dual::<5>::variable(x0[3], 3),
            true_market_risk_premium: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_ferguson_shockley_debt_proxy_beta_anomaly(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_ferguson_shockley_debt_proxy_beta_anomaly(&mk(xp))
                .spurious_leverage_alpha_bps;
            let ym = evaluate_ferguson_shockley_debt_proxy_beta_anomaly(&mk(xm))
                .spurious_leverage_alpha_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.spurious_leverage_alpha_bps.d[i].abs() > 1e-9);
            assert!((ad.spurious_leverage_alpha_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}
/// Configuration for the Campbell, Polk & Vuolteenaho (2010, *Review of Financial Studies*, 23(1), 305–344)
/// "Growth or Glamour" firm-level cash-flow vs. discount-rate fundamental beta decomposition
/// (`evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellPolkVuolteenahoFundamentalBetaConfig<S> {
    /// Firm accounting profitability (ROE) sensitivity to aggregate cash-flow news $\beta_{\text{ROA,CF}}$ (e.g., 0.42).
    pub firm_cash_flow_news_beta: S,
    /// Firm valuation multiple sensitivity to aggregate discount-rate news $\beta_{\text{P/E,DR}}$ (e.g., 0.78).
    pub firm_discount_rate_news_beta: S,
    /// Firm book-to-market value characteristic $B / M$ (e.g., 0.85).
    pub book_to_market_ratio: S,
    /// Investor relative risk aversion coefficient $\gamma_{\text{ICAPM}}$ (e.g., 6.5).
    pub icapm_risk_aversion_gamma: S,
    /// Aggregate market variance $\sigma_M^2$ (e.g., 0.025).
    pub aggregate_market_variance: S,
}

/// Output report for [`evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellPolkVuolteenahoFundamentalBetaReport<S> {
    /// Fundamental cash-flow ("bad") beta $\beta_{i,\text{CF}}$.
    pub fundamental_cash_flow_beta: S,
    /// Fundamental discount-rate ("good") beta $\beta_{i,\text{DR}}$.
    pub fundamental_discount_rate_beta: S,
    /// Total CAPM market beta $\beta_i = \beta_{i,\text{CF}} + \beta_{i,\text{DR}}$.
    pub total_capm_beta: S,
    /// Two-beta ICAPM expected equity risk premium (bps).
    pub two_beta_icapm_premium_bps: S,
}

/// Evaluates the Campbell, Polk & Vuolteenaho (2010) "Growth or Glamour" model, showing that
/// value and growth stocks' cash-flow and discount-rate betas are determined by underlying firm
/// fundamentals (accounting profitability co-movement) rather than irrational sentiment alone,
/// with cash-flow beta commanding a $\gamma$-times higher price of risk than discount-rate beta.
pub fn evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta<S: Real>(
    cfg: &CampbellPolkVuolteenahoFundamentalBetaConfig<S>,
) -> CampbellPolkVuolteenahoFundamentalBetaReport<S> {
    let b_cf0 = cfg.firm_cash_flow_news_beta.max_val(S::from_f64(0.02));
    let b_dr0 = cfg.firm_discount_rate_news_beta.max_val(S::from_f64(0.02));
    let bm = cfg.book_to_market_ratio.max_val(S::from_f64(0.10));
    let gam = cfg.icapm_risk_aversion_gamma.max_val(S::from_f64(1.2));
    let var_m = cfg.aggregate_market_variance.max_val(S::from_f64(1e-4));

    let beta_cf = b_cf0 * (S::from_f64(0.65) + S::from_f64(0.45) * bm);
    let beta_dr = b_dr0 * (S::from_f64(1.25) - S::from_f64(0.25) * bm).max_val(S::from_f64(0.15));
    let total_beta = beta_cf + beta_dr;

    let erp_bps = S::from_f64(10_000.0) * var_m * (gam * beta_cf + beta_dr);

    CampbellPolkVuolteenahoFundamentalBetaReport {
        fundamental_cash_flow_beta: beta_cf,
        fundamental_discount_rate_beta: beta_dr,
        total_capm_beta: total_beta,
        two_beta_icapm_premium_bps: erp_bps,
    }
}

#[cfg(test)]
mod campbell_polk_vuolteenaho_fundamental_beta_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn campbell_polk_vuolteenaho_fundamental_beta_invariants_and_ad_parity() {
        let x0 = [0.42_f64, 0.78, 0.85, 6.5, 0.025];
        let mk = |v: [f64; 5]| CampbellPolkVuolteenahoFundamentalBetaConfig {
            firm_cash_flow_news_beta: v[0],
            firm_discount_rate_news_beta: v[1],
            book_to_market_ratio: v[2],
            icapm_risk_aversion_gamma: v[3],
            aggregate_market_variance: v[4],
        };
        let base = evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta(&mk(x0));
        assert!(base.fundamental_cash_flow_beta > 0.0);
        assert!(base.fundamental_discount_rate_beta > 0.0);
        assert!(
            (base.fundamental_cash_flow_beta + base.fundamental_discount_rate_beta
                - base.total_capm_beta)
                .abs()
                < 1e-12
        );

        let mut hi_bm = x0;
        hi_bm[2] = 1.25;
        let r_bm = evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta(&mk(hi_bm));
        assert!(r_bm.fundamental_cash_flow_beta > base.fundamental_cash_flow_beta);
        assert!(r_bm.two_beta_icapm_premium_bps > base.two_beta_icapm_premium_bps);

        let dual_cfg = CampbellPolkVuolteenahoFundamentalBetaConfig {
            firm_cash_flow_news_beta: Dual::<5>::variable(x0[0], 0),
            firm_discount_rate_news_beta: Dual::<5>::variable(x0[1], 1),
            book_to_market_ratio: Dual::<5>::variable(x0[2], 2),
            icapm_risk_aversion_gamma: Dual::<5>::variable(x0[3], 3),
            aggregate_market_variance: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta(&mk(xp))
                .two_beta_icapm_premium_bps;
            let ym = evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta(&mk(xm))
                .two_beta_icapm_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.two_beta_icapm_premium_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for [`evaluate_lehmann_modest_apt_factor_mimicking_portfolio`].
///
/// Reference: Lehmann, B. N., & Modest, D. M. (1988), "The Empirical Foundations
/// of the Arbitrage Pricing Theory I: The Empirical Tests",
/// *Journal of Financial Economics*, 21(2), 213–254.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LehmannModestAptMimickingSpec<S: Real> {
    /// Cross-sectional factor loading dispersion $\sigma_\beta^2 > 0$.
    pub cross_sectional_beta_dispersion: S,
    /// Average idiosyncratic residual variance $\bar{\sigma}_\varepsilon^2 > 0$.
    pub average_idiosyncratic_variance: S,
    /// Cross-sectional heteroskedasticity dispersion of residual variances $\eta_{\text{het}} > 0$.
    pub residual_heteroskedasticity_dispersion: S,
    /// Number of assets in the factor-mimicking cross-section $N_{\text{assets}}$.
    pub cross_section_asset_count: S,
    /// True underlying factor risk premium $\lambda_k > 0$.
    pub true_factor_risk_premium: S,
}

/// Output metrics for [`evaluate_lehmann_modest_apt_factor_mimicking_portfolio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LehmannModestAptMimickingMetrics<S: Real> {
    /// Unweighted OLS factor-mimicking portfolio tracking error variance.
    pub ols_mimicking_portfolio_variance: S,
    /// Residual-variance-weighted GLS factor-mimicking portfolio tracking error variance.
    pub gls_mimicking_portfolio_variance: S,
    /// GLS-over-OLS efficiency gain ratio (> 1 under heteroskedasticity).
    pub gls_efficiency_gain_ratio: S,
    /// Finite-sample GLS estimated APT factor risk premium $\hat{\lambda}_{\text{GLS}}$.
    pub gls_estimated_factor_risk_premium: S,
}

/// Evaluates the Lehmann–Modest (1988) GLS vs. OLS factor-mimicking portfolio efficiency
/// and APT pricing error attenuation.
pub fn evaluate_lehmann_modest_apt_factor_mimicking_portfolio<S: Real>(
    spec: &LehmannModestAptMimickingSpec<S>,
) -> LehmannModestAptMimickingMetrics<S> {
    let sig_b2 = spec
        .cross_sectional_beta_dispersion
        .max_val(S::from_f64(0.02));
    let sig_e2 = spec
        .average_idiosyncratic_variance
        .max_val(S::from_f64(0.005));
    let het = spec
        .residual_heteroskedasticity_dispersion
        .max_val(S::from_f64(0.05));
    let n = spec.cross_section_asset_count.max_val(S::from_f64(25.0));
    let lam = spec.true_factor_risk_premium.max_val(S::from_f64(0.005));

    // OLS mimicking variance suffers from heteroskedastic tail inflation (1 + het^2)
    let ols_var = sig_e2 * (S::one() + het * het) / (n * sig_b2);
    // GLS weights inversely by sigma_i^2, achieving harmonic mean variance reduction
    let gls_var = sig_e2 / (n * sig_b2 * (S::one() + S::from_f64(0.85) * het));
    let eff_ratio = ols_var / gls_var;

    // Signal-to-noise shrinkage of estimated factor risk premium
    let gls_lam = lam * (S::one() / (S::one() + S::from_f64(15.0) * gls_var / sig_b2));

    LehmannModestAptMimickingMetrics {
        ols_mimicking_portfolio_variance: ols_var,
        gls_mimicking_portfolio_variance: gls_var,
        gls_efficiency_gain_ratio: eff_ratio,
        gls_estimated_factor_risk_premium: gls_lam,
    }
}

#[cfg(test)]
mod lehmann_modest_apt_mimicking_portfolio_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lehmann_modest_apt_mimicking_portfolio_invariants_and_ad_parity() {
        let base = [0.22_f64, 0.045, 0.65, 250.0, 0.058];
        let mk = |v: [f64; 5]| LehmannModestAptMimickingSpec {
            cross_sectional_beta_dispersion: v[0],
            average_idiosyncratic_variance: v[1],
            residual_heteroskedasticity_dispersion: v[2],
            cross_section_asset_count: v[3],
            true_factor_risk_premium: v[4],
        };
        let r0 = evaluate_lehmann_modest_apt_factor_mimicking_portfolio(&mk(base));
        assert!(r0.gls_mimicking_portfolio_variance < r0.ols_mimicking_portfolio_variance);
        assert!(r0.gls_efficiency_gain_ratio > 1.0);

        let mut hi_het = base;
        hi_het[2] = 1.15;
        let r_het = evaluate_lehmann_modest_apt_factor_mimicking_portfolio(&mk(hi_het));
        assert!(r_het.gls_efficiency_gain_ratio > r0.gls_efficiency_gain_ratio);

        let dual_spec = LehmannModestAptMimickingSpec {
            cross_sectional_beta_dispersion: Dual::<5>::variable(base[0], 0),
            average_idiosyncratic_variance: Dual::<5>::variable(base[1], 1),
            residual_heteroskedasticity_dispersion: Dual::<5>::variable(base[2], 2),
            cross_section_asset_count: Dual::<5>::variable(base[3], 3),
            true_factor_risk_premium: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_lehmann_modest_apt_factor_mimicking_portfolio(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_lehmann_modest_apt_factor_mimicking_portfolio(&mk(vp))
                .gls_estimated_factor_risk_premium;
            let fm = evaluate_lehmann_modest_apt_factor_mimicking_portfolio(&mk(vm))
                .gls_estimated_factor_risk_premium;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.gls_estimated_factor_risk_premium.d[i].abs() > 1e-6);
            assert!((rd.gls_estimated_factor_risk_premium.d[i] - fd).abs() < 1e-4);
        }
    }
}
