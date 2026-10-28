
use ql_ad::Real;

/// Specification for the Föllmer & Knispel (2011, *Finance and Stochastics*
/// 15(4), 661–696; Föllmer & Schied 2002) coherent and convex entropic risk
/// measure under Knightian model ambiguity over drift and volatility:
/// $$e_\theta(X) = \sup_{Q \in \mathcal{Q}} \left\{ \frac{1}{\theta} \ln \mathbb{E}_Q[e^{-\theta X}] - c(Q) \right\}.$$
#[derive(Debug, Clone, Copy)]
pub struct FollmerKnispelCoherentEntropicRiskSpec<T: Real> {
    /// Baseline expected portfolio gain $\mu_0$ (e.g., `8.5`).
    pub baseline_expected_gain: T,
    /// Baseline portfolio volatility $\sigma_0$ (e.g., `16.0`).
    pub baseline_volatility: T,
    /// Entropic risk-aversion parameter $\theta > 0$ (e.g., `0.14`).
    pub entropic_theta: T,
    /// Knightian drift ambiguity radius $\Delta_\mu \ge 0$ (e.g., `2.4`).
    pub drift_ambiguity_radius: T,
    /// Knightian variance ambiguity multiplier $\zeta_\sigma > 0$ (e.g., `0.35`).
    pub variance_ambiguity_spread: T,
}

/// Analytics returned by [`evaluate_follmer_knispel_coherent_entropic_ambiguity_risk`].
#[derive(Debug, Clone, Copy)]
pub struct FollmerKnispelCoherentEntropicRiskAnalytics<T: Real> {
    /// Classical single-prior entropic risk measure $e_{\theta,0}(X) = -\mu_0 + \frac{1}{2}\theta \sigma_0^2$.
    pub single_prior_entropic_risk: T,
    /// Robust convex entropic risk measure under drift and variance ambiguity.
    pub ambiguity_adjusted_entropic_risk: T,
    /// Coherent positive-homogeneous hull $\rho^{\text{coh}}(X) = \inf_{\gamma > 0} \gamma e_\theta(X/\gamma)$.
    pub coherent_entropic_hull_capital: T,
    /// Model-ambiguity capital surcharge over single-prior entropic risk.
    pub model_ambiguity_surcharge: T,
}

/// Evaluates the Föllmer & Knispel (2011) coherent and convex entropic risk
/// capital under Knightian drift and volatility ambiguity.
#[inline]
pub fn evaluate_follmer_knispel_coherent_entropic_ambiguity_risk<T: Real>(
    spec: &FollmerKnispelCoherentEntropicRiskSpec<T>,
) -> FollmerKnispelCoherentEntropicRiskAnalytics<T> {
    let one = T::from_f64(1.0);
    let half = T::from_f64(0.5);
    let two = T::from_f64(2.0);
    let mu0 = spec.baseline_expected_gain;
    let sig0 = spec.baseline_volatility.max_val(T::from_f64(0.5));
    let theta = spec.entropic_theta.max_val(T::from_f64(0.01));
    let d_mu = spec.drift_ambiguity_radius.max_val(T::from_f64(0.05));
    let z_sig = spec.variance_ambiguity_spread.max_val(T::from_f64(0.01));

    let var0 = sig0 * sig0;
    let single_entropic = -mu0 + half * theta * var0;

    // Worst-case variance under sublinear volatility uncertainty + KL penalty
    let eff_var = var0 * (one + z_sig * (one + half * theta * d_mu));
    let ambig_entropic = -mu0 + d_mu + half * theta * eff_var;

    // Coherent inf-convolution hull inf_{gamma > 0} [-mu0 + d_mu + gamma * c_kl + (eff_var / (2*gamma))]
    let c_kl = half * theta * (one + T::from_f64(0.25) * z_sig);
    let coh_hull = -mu0 + d_mu + (two * c_kl * eff_var).sqrt();
    let surcharge = ambig_entropic - single_entropic;

    FollmerKnispelCoherentEntropicRiskAnalytics {
        single_prior_entropic_risk: single_entropic,
        ambiguity_adjusted_entropic_risk: ambig_entropic,
        coherent_entropic_hull_capital: coh_hull,
        model_ambiguity_surcharge: surcharge,
    }
}

#[cfg(test)]
mod follmer_knispel_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn follmer_knispel_entropic_invariants_and_ad_parity() {
        let x0 = [8.5, 16.0, 0.14, 2.4, 0.35];
        let mk = |v: [f64; 5]| FollmerKnispelCoherentEntropicRiskSpec {
            baseline_expected_gain: v[0],
            baseline_volatility: v[1],
            entropic_theta: v[2],
            drift_ambiguity_radius: v[3],
            variance_ambiguity_spread: v[4],
        };
        let base = evaluate_follmer_knispel_coherent_entropic_ambiguity_risk(&mk(x0));
        assert!(base.ambiguity_adjusted_entropic_risk > base.single_prior_entropic_risk);
        assert!(base.model_ambiguity_surcharge > 2.4);
        assert!(base.coherent_entropic_hull_capital > 0.0);

        let ad = evaluate_follmer_knispel_coherent_entropic_ambiguity_risk(
            &FollmerKnispelCoherentEntropicRiskSpec {
                baseline_expected_gain: Dual::<5>::variable(x0[0], 0),
                baseline_volatility: Dual::<5>::variable(x0[1], 1),
                entropic_theta: Dual::<5>::variable(x0[2], 2),
                drift_ambiguity_radius: Dual::<5>::variable(x0[3], 3),
                variance_ambiguity_spread: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &FollmerKnispelCoherentEntropicRiskAnalytics<f64>| {
            a.ambiguity_adjusted_entropic_risk + a.coherent_entropic_hull_capital
        };
        let ad_obj = ad.ambiguity_adjusted_entropic_risk + ad.coherent_entropic_hull_capital;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_follmer_knispel_coherent_entropic_ambiguity_risk(
                &mk(xp),
            )) - obj(&evaluate_follmer_knispel_coherent_entropic_ambiguity_risk(
                &mk(xm),
            ))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
