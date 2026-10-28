
use ql_ad::Real;

/// Specification for the Aumann & Serrano (2008, *Journal of Political
/// Economy* 116(5), 810–836) Economic Index of Riskiness $R(g) = 1 / \alpha^*$,
/// defined as the reciprocal of the unique positive CARA risk-aversion
/// parameter $\alpha^* > 0$ at which an investor is indifferent between
/// accepting or rejecting gamble $g$:
/// $$\mathbb{E}\left[\exp\left(-\frac{g}{R(g)}\right)\right] = 1.$$
#[derive(Debug, Clone, Copy)]
pub struct AumannSerranoEconomicRiskinessSpec<T: Real> {
    /// Positive expected gamble payoff $\mu_g > 0$ (e.g., `4.5`).
    pub expected_payoff_mu: T,
    /// Diffusive Gaussian payoff standard deviation $\sigma_g > 0$ (e.g., `11.0`).
    pub gaussian_payoff_volatility: T,
    /// Downside jump-loss arrival probability $p_{\text{loss}} \in (0, 1)$ (e.g., `0.06`).
    pub tail_loss_probability: T,
    /// Downside jump-loss severity $L_{\text{tail}} > 0$ (e.g., `18.0`).
    pub tail_loss_severity: T,
}

/// Analytics returned by [`evaluate_aumann_serrano_economic_riskiness_index`].
#[derive(Debug, Clone, Copy)]
pub struct AumannSerranoEconomicRiskinessAnalytics<T: Real> {
    /// Pure-Gaussian benchmark riskiness $R_{\text{Gauss}} = \sigma_g^2 / (2 \mu_g)$.
    pub gaussian_benchmark_riskiness: T,
    /// Exact Newton-converged Aumann–Serrano Economic Index of Riskiness $R(g) > R_{\text{Gauss}}$.
    pub aumann_serrano_riskiness_index: T,
    /// Critical CARA acceptance threshold $\alpha^* = 1 / R(g)$.
    pub critical_cara_acceptance_alpha: T,
    /// Tail-loss amplification ratio $R(g) / R_{\text{Gauss}} > 1$.
    pub tail_riskiness_amplification_ratio: T,
}

/// Evaluates the Aumann & Serrano (2008) Economic Index of Riskiness $R(g)$
/// via 4-step Newton–Raphson root-finding on the cumulant generating function
/// $\psi(\alpha) = \ln \mathbb{E}[e^{-\alpha g}] = 0$.
#[inline]
pub fn evaluate_aumann_serrano_economic_riskiness_index<T: Real>(
    spec: &AumannSerranoEconomicRiskinessSpec<T>,
) -> AumannSerranoEconomicRiskinessAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let mu = spec.expected_payoff_mu.max_val(T::from_f64(0.10));
    let sig = spec.gaussian_payoff_volatility.max_val(T::from_f64(0.50));
    let p_tail = spec
        .tail_loss_probability
        .max_val(T::from_f64(0.001))
        .min_val(T::from_f64(0.50));
    let l_tail = spec.tail_loss_severity.max_val(T::from_f64(0.50));

    let sig2 = sig * sig;
    let r_gauss = sig2 / (two * mu);
    // Compensated jump-diffusion CGF:
    // psi(alpha) = -alpha * (mu + p_tail * l_tail) + 0.5 * alpha^2 * sig^2 + p_tail * (exp(alpha * l_tail) - 1) = 0
    // Initial guess from second-order cumulant approximation:
    let var_tot = sig2 + p_tail * l_tail * l_tail;
    let mut alpha = (two * mu / var_tot).max_val(T::from_f64(1e-4));

    for _ in 0..5 {
        let exp_al = (alpha * l_tail).exp();
        let f_val =
            -alpha * (mu + p_tail * l_tail) + half * alpha * alpha * sig2 + p_tail * (exp_al - one);
        let df_val = -(mu + p_tail * l_tail) + alpha * sig2 + p_tail * l_tail * exp_al;
        // At positive root,psi'(alpha^*) > 0
        alpha -= f_val / df_val.max_val(T::from_f64(0.10));
    }

    let r_as = one / alpha;
    let amp_ratio = r_as / r_gauss;

    AumannSerranoEconomicRiskinessAnalytics {
        gaussian_benchmark_riskiness: r_gauss,
        aumann_serrano_riskiness_index: r_as,
        critical_cara_acceptance_alpha: alpha,
        tail_riskiness_amplification_ratio: amp_ratio,
    }
}

#[cfg(test)]
mod aumann_serrano_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn aumann_serrano_riskiness_invariants_and_ad_parity() {
        let x0 = [4.5, 11.0, 0.06, 18.0];
        let mk = |v: [f64; 4]| AumannSerranoEconomicRiskinessSpec {
            expected_payoff_mu: v[0],
            gaussian_payoff_volatility: v[1],
            tail_loss_probability: v[2],
            tail_loss_severity: v[3],
        };
        let base = evaluate_aumann_serrano_economic_riskiness_index(&mk(x0));
        assert!(base.aumann_serrano_riskiness_index > base.gaussian_benchmark_riskiness);
        assert!(base.tail_riskiness_amplification_ratio > 1.15);
        assert!(base.critical_cara_acceptance_alpha > 0.0);

        let ad =
            evaluate_aumann_serrano_economic_riskiness_index(&AumannSerranoEconomicRiskinessSpec {
                expected_payoff_mu: Dual::<4>::variable(x0[0], 0),
                gaussian_payoff_volatility: Dual::<4>::variable(x0[1], 1),
                tail_loss_probability: Dual::<4>::variable(x0[2], 2),
                tail_loss_severity: Dual::<4>::variable(x0[3], 3),
            });
        let obj = |a: &AumannSerranoEconomicRiskinessAnalytics<f64>| {
            a.aumann_serrano_riskiness_index + 10.0 * a.critical_cara_acceptance_alpha
        };
        let ad_obj = ad.aumann_serrano_riskiness_index
            + Dual::from_f64(10.0) * ad.critical_cara_acceptance_alpha;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..4 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_aumann_serrano_economic_riskiness_index(&mk(xp)))
                - obj(&evaluate_aumann_serrano_economic_riskiness_index(&mk(xm))))
                / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
