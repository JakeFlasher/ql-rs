
use ql_ad::Real;

/// Specification for the Pástor & Stambaugh (2000, *Journal of Financial
/// Economics* 56(3), 335–381) Bayesian portfolio allocation engine under
/// prior uncertainty $\sigma_\alpha$ over asset-pricing model mispricing:
/// $$R_{i,t} = \alpha_i + \beta_i^\top F_t + \varepsilon_{i,t}, \quad \alpha \sim \mathcal{N}\!\left(0, \sigma_\alpha^2 \frac{1}{s^2} \Sigma_\varepsilon\right).$$
#[derive(Debug, Clone, Copy)]
pub struct PastorStambaughModelMispricingSpec<T: Real> {
    /// Sample OLS Jensen's alpha $\hat{\alpha}$ of non-benchmark test assets (e.g., `0.038`).
    pub sample_ols_alpha: T,
    /// Residual return volatility $\sigma_\varepsilon$ of test assets (e.g., `0.145`).
    pub residual_volatility: T,
    /// Prior mispricing uncertainty $\sigma_\alpha$ (0 = strict dogmatism in factor model, e.g., `0.022`).
    pub prior_mispricing_uncertainty: T,
    /// Historical sample length $T_{\text{years}}$ in years (e.g., `25.0`).
    pub sample_years: T,
    /// Benchmark factor squared Sharpe ratio $SR_F^2$ (e.g., `0.28`).
    pub benchmark_squared_sharpe: T,
    /// Investor relative risk aversion $\gamma$ (e.g., `3.2`).
    pub risk_aversion_gamma: T,
}

/// Analytics returned by [`evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation`].
#[derive(Debug, Clone, Copy)]
pub struct PastorStambaughModelMispricingAnalytics<T: Real> {
    /// Bayesian shrinkage weight $\omega_\alpha \in (0, 1)$ placed on sample OLS alpha.
    pub bayesian_alpha_shrinkage_weight: T,
    /// Posterior expected alpha $\tilde{\alpha} = \omega_\alpha \hat{\alpha}$.
    pub posterior_mispricing_alpha: T,
    /// Optimal active weight allocated to the non-benchmark test asset.
    pub optimal_active_test_asset_weight: T,
    /// Certainty-equivalent utility loss from dogmatic factor belief ($\sigma_\alpha = 0$) in bps.
    pub dogmatic_belief_ce_loss_bps: T,
}

/// Evaluates the Pástor & Stambaugh (2000) Bayesian portfolio choice under
/// prior uncertainty over factor-model mispricing.
#[inline]
pub fn evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation<T: Real>(
    spec: &PastorStambaughModelMispricingSpec<T>,
) -> PastorStambaughModelMispricingAnalytics<T> {
    let one = T::from_f64(1.0);
    let alpha_hat = spec.sample_ols_alpha;
    let sig_e = spec.residual_volatility.max_val(T::from_f64(0.02));
    let sig_a = spec
        .prior_mispricing_uncertainty
        .max_val(T::from_f64(0.001));
    let t_yr = spec.sample_years.max_val(T::from_f64(2.0));
    let sr_f2 = spec.benchmark_squared_sharpe.max_val(T::from_f64(0.01));
    let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(0.5));

    let sig_e2 = sig_e * sig_e;
    let sig_a2 = sig_a * sig_a;
    // Effective sample precision of alpha shrinks with (1 + SR_F^2)
    let ols_alpha_var = sig_e2 * (one + sr_f2) / t_yr;
    let omega = sig_a2 / (sig_a2 + ols_alpha_var);
    let post_alpha = omega * alpha_hat;

    let post_pred_var = sig_e2 * (one + (one + sr_f2) / t_yr) + (one - omega) * sig_a2;
    let active_wt = post_alpha / (gamma * post_pred_var);

    // Certainty-equivalent gain of optimal active tilt over dogmatic zero-alpha allocation
    let ce_loss_bps =
        T::from_f64(0.5) * gamma * post_pred_var * active_wt * active_wt * T::from_f64(10_000.0);

    PastorStambaughModelMispricingAnalytics {
        bayesian_alpha_shrinkage_weight: omega,
        posterior_mispricing_alpha: post_alpha,
        optimal_active_test_asset_weight: active_wt,
        dogmatic_belief_ce_loss_bps: ce_loss_bps,
    }
}

#[cfg(test)]
mod pastor_stambaugh_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn pastor_stambaugh_mispricing_invariants_and_ad_parity() {
        let x0 = [0.038, 0.145, 0.022, 25.0, 0.28, 3.2];
        let mk = |v: [f64; 6]| PastorStambaughModelMispricingSpec {
            sample_ols_alpha: v[0],
            residual_volatility: v[1],
            prior_mispricing_uncertainty: v[2],
            sample_years: v[3],
            benchmark_squared_sharpe: v[4],
            risk_aversion_gamma: v[5],
        };
        let base = evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation(&mk(x0));
        assert!(
            base.bayesian_alpha_shrinkage_weight > 0.10
                && base.bayesian_alpha_shrinkage_weight < 0.90
        );
        assert!(base.posterior_mispricing_alpha > 0.0 && base.posterior_mispricing_alpha < 0.038);
        assert!(base.dogmatic_belief_ce_loss_bps > 5.0);

        let ad = evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation(
            &PastorStambaughModelMispricingSpec {
                sample_ols_alpha: Dual::<6>::variable(x0[0], 0),
                residual_volatility: Dual::<6>::variable(x0[1], 1),
                prior_mispricing_uncertainty: Dual::<6>::variable(x0[2], 2),
                sample_years: Dual::<6>::variable(x0[3], 3),
                benchmark_squared_sharpe: Dual::<6>::variable(x0[4], 4),
                risk_aversion_gamma: Dual::<6>::variable(x0[5], 5),
            },
        );
        let obj = |a: &PastorStambaughModelMispricingAnalytics<f64>| {
            a.dogmatic_belief_ce_loss_bps + 100.0 * a.optimal_active_test_asset_weight
        };
        let ad_obj = ad.dogmatic_belief_ce_loss_bps
            + Dual::from_f64(100.0) * ad.optimal_active_test_asset_weight;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd =
                (obj(&evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation(&mk(xp)))
                    - obj(
                        &evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation(&mk(xm)),
                    ))
                    / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
