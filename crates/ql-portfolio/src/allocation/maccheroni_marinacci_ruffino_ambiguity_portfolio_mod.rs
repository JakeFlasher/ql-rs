
use ql_ad::Real;

/// Specification for the Maccheroni, Marinacci & Ruffino (2013, *Econometrica*
/// 81(3), 1075–1113) variational ambiguity-averse mean-variance portfolio
/// model ("Alpha as Ambiguity").
#[derive(Debug, Clone, Copy)]
pub struct MaccheroniMarinacciRuffinoAmbiguityPortfolioSpec<T: Real> {
    /// Expected asset excess return $\mu_e$ (decimal, e.g., `0.072`).
    pub expected_excess_return: T,
    /// Physical return variance $\sigma^2$ (decimal, e.g., `0.036`).
    pub return_variance: T,
    /// Knightian model-ambiguity variance $\sigma_\theta^2$ of expected return prior (e.g., `0.014`).
    pub prior_mean_ambiguity_variance: T,
    /// Arrow–Pratt absolute risk aversion $\lambda_{\text{risk}}$ (e.g., `2.8`).
    pub risk_aversion_lambda: T,
    /// Smooth ambiguity aversion index $\lambda_{\text{amb}} > \lambda_{\text{risk}}$ (e.g., `6.4`).
    pub ambiguity_aversion_lambda: T,
}

/// Analytics returned by [`evaluate_maccheroni_marinacci_ruffino_alpha_ambiguity_portfolio`].
#[derive(Debug, Clone, Copy)]
pub struct MaccheroniMarinacciRuffinoAmbiguityPortfolioAnalytics<T: Real> {
    /// Classical Markowitz risky weight $w_{\text{Markowitz}} = \mu_e / (\lambda_{\text{risk}} \sigma^2)$.
    pub markowitz_risky_weight: T,
    /// Ambiguity-penalized effective variance $\sigma_{\text{eff}}^2 = \sigma^2 + (\lambda_{\text{amb}}/\lambda_{\text{risk}}) \sigma_\theta^2$.
    pub ambiguity_effective_variance: T,
    /// Optimal ambiguity-averse risky weight $w_{\text{MMR}} = \mu_e / (\lambda_{\text{risk}} \sigma^2 + \lambda_{\text{amb}} \sigma_\theta^2)$.
    pub optimal_ambiguity_weight: T,
    /// Ambiguity certainty-equivalent penalty in basis points.
    pub ambiguity_penalty_bps: T,
}

/// Evaluates the Maccheroni, Marinacci & Ruffino (2013) ambiguity-averse
/// mean-variance portfolio allocation and certainty-equivalent ambiguity penalty.
#[inline]
pub fn evaluate_maccheroni_marinacci_ruffino_alpha_ambiguity_portfolio<T: Real>(
    spec: &MaccheroniMarinacciRuffinoAmbiguityPortfolioSpec<T>,
) -> MaccheroniMarinacciRuffinoAmbiguityPortfolioAnalytics<T> {
    let half = T::from_f64(0.5);
    let bps = T::from_f64(10_000.0);
    let mu = spec.expected_excess_return;
    let sig2 = spec.return_variance.max_val(T::from_f64(1e-4));
    let sig_theta2 = spec
        .prior_mean_ambiguity_variance
        .max_val(T::from_f64(1e-5));
    let lam_r = spec.risk_aversion_lambda.max_val(T::from_f64(0.1));
    let lam_a = spec.ambiguity_aversion_lambda.max_val(T::from_f64(0.1));

    let w_mark = mu / (lam_r * sig2);
    let eff_var = sig2 + (lam_a / lam_r) * sig_theta2;
    let w_mmr = mu / (lam_r * sig2 + lam_a * sig_theta2);
    let amb_pen_bps = bps * half * lam_a * w_mmr * w_mmr * sig_theta2;

    MaccheroniMarinacciRuffinoAmbiguityPortfolioAnalytics {
        markowitz_risky_weight: w_mark,
        ambiguity_effective_variance: eff_var,
        optimal_ambiguity_weight: w_mmr,
        ambiguity_penalty_bps: amb_pen_bps,
    }
}

#[cfg(test)]
mod maccheroni_marinacci_ruffino_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mmr_ambiguity_portfolio_invariants_and_ad_parity() {
        let x0 = [0.072, 0.036, 0.014, 2.8, 6.4];
        let mk = |v: [f64; 5]| MaccheroniMarinacciRuffinoAmbiguityPortfolioSpec {
            expected_excess_return: v[0],
            return_variance: v[1],
            prior_mean_ambiguity_variance: v[2],
            risk_aversion_lambda: v[3],
            ambiguity_aversion_lambda: v[4],
        };
        let base = evaluate_maccheroni_marinacci_ruffino_alpha_ambiguity_portfolio(&mk(x0));
        assert!(base.optimal_ambiguity_weight < base.markowitz_risky_weight);
        assert!(base.ambiguity_effective_variance > x0[1]);
        assert!(base.ambiguity_penalty_bps > 5.0);

        let ad = evaluate_maccheroni_marinacci_ruffino_alpha_ambiguity_portfolio(
            &MaccheroniMarinacciRuffinoAmbiguityPortfolioSpec {
                expected_excess_return: Dual::<5>::variable(x0[0], 0),
                return_variance: Dual::<5>::variable(x0[1], 1),
                prior_mean_ambiguity_variance: Dual::<5>::variable(x0[2], 2),
                risk_aversion_lambda: Dual::<5>::variable(x0[3], 3),
                ambiguity_aversion_lambda: Dual::<5>::variable(x0[4], 4),
            },
        );
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_maccheroni_marinacci_ruffino_alpha_ambiguity_portfolio(&mk(xp));
            let fm = evaluate_maccheroni_marinacci_ruffino_alpha_ambiguity_portfolio(&mk(xm));
            let fd = (fp.optimal_ambiguity_weight - fm.optimal_ambiguity_weight) / (2.0 * h);
            let d = ad.optimal_ambiguity_weight.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
