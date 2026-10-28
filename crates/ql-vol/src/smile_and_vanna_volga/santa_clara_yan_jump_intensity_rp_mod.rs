
use ql_ad::Real;

/// Specification for the Santa-Clara & Yan (2010, *Review of Financial
/// Studies* 23(1), 279–316) option-implied diffusive volatility $V_t$ and
/// stochastic jump intensity $\lambda_t$ equilibrium equity risk premium
/// model ("Crashes, Volatility, and the Equity Premium: Lessons from S&P
/// 500 Options").
#[derive(Debug, Clone, Copy)]
pub struct SantaClaraYanJumpIntensityRpSpec<T: Real> {
    /// Option-implied instantaneous diffusive variance $V_t$ (e.g., `0.028`).
    pub diffusive_variance: T,
    /// Option-implied stochastic crash jump intensity $\lambda_t$ per year (e.g., `0.85`).
    pub jump_arrival_intensity: T,
    /// Mean log-jump size $\mu_J < 0$ during crashes (e.g., `-0.095`).
    pub mean_log_jump_size: T,
    /// Log-jump size standard deviation $\sigma_J$ (e.g., `0.065`).
    pub jump_size_volatility: T,
    /// Representative investor CRRA risk aversion $\gamma$ (e.g., `3.8`).
    pub risk_aversion_gamma: T,
}

/// Analytics returned by [`evaluate_santa_clara_yan_option_implied_jump_intensity_rp`].
#[derive(Debug, Clone, Copy)]
pub struct SantaClaraYanJumpIntensityRpAnalytics<T: Real> {
    /// Diffusive volatility component of the ex-ante equity risk premium in bps.
    pub diffusive_risk_premium_bps: T,
    /// Jump-crash intensity component of the ex-ante equity risk premium in bps.
    pub jump_crash_risk_premium_bps: T,
    /// Total option-implied ex-ante equity risk premium in basis points.
    pub total_ex_ante_equity_premium_bps: T,
    /// Risk-neutral to physical jump intensity multiplier $\lambda_t^{\mathbb{Q}} / \lambda_t^{\mathbb{P}}$.
    pub risk_neutral_jump_intensity_multiplier: T,
}

/// Evaluates the Santa-Clara & Yan (2010) option-implied diffusive
/// volatility and crash jump-intensity ex-ante equity risk premium.
#[inline]
pub fn evaluate_santa_clara_yan_option_implied_jump_intensity_rp<T: Real>(
    spec: &SantaClaraYanJumpIntensityRpSpec<T>,
) -> SantaClaraYanJumpIntensityRpAnalytics<T> {
    let one = T::from_f64(1.0);
    let half = T::from_f64(0.5);
    let v_t = spec.diffusive_variance.max_val(T::from_f64(1e-4));
    let lam_p = spec.jump_arrival_intensity.max_val(T::from_f64(0.02));
    let mu_j = spec.mean_log_jump_size;
    let sig_j = spec.jump_size_volatility.max_val(T::from_f64(0.005));
    let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(0.5));

    let diff_rp = gamma * v_t;
    // Under CRRA utility, RN jump intensity multiplier is exp(-gamma * mu_J + 0.5 * gamma^2 * sig_J^2)
    let q_mult = (-gamma * mu_j + half * gamma * gamma * sig_j * sig_j).exp();
    // Expected percentage jump loss under P vs Q
    let k_p = (mu_j + half * sig_j * sig_j).exp() - one;
    let mu_j_q = mu_j - gamma * sig_j * sig_j;
    let k_q = (mu_j_q + half * sig_j * sig_j).exp() - one;

    let jump_rp = lam_p * (k_p - q_mult * k_q);
    let bps = T::from_f64(10_000.0);
    let diff_bps = diff_rp * bps;
    let jump_bps = jump_rp * bps;
    let total_bps = diff_bps + jump_bps;

    SantaClaraYanJumpIntensityRpAnalytics {
        diffusive_risk_premium_bps: diff_bps,
        jump_crash_risk_premium_bps: jump_bps,
        total_ex_ante_equity_premium_bps: total_bps,
        risk_neutral_jump_intensity_multiplier: q_mult,
    }
}

#[cfg(test)]
mod santa_clara_yan_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn santa_clara_yan_jump_rp_invariants_and_ad_parity() {
        let x0 = [0.028, 0.85, -0.095, 0.065, 3.8];
        let mk = |v: [f64; 5]| SantaClaraYanJumpIntensityRpSpec {
            diffusive_variance: v[0],
            jump_arrival_intensity: v[1],
            mean_log_jump_size: v[2],
            jump_size_volatility: v[3],
            risk_aversion_gamma: v[4],
        };
        let base = evaluate_santa_clara_yan_option_implied_jump_intensity_rp(&mk(x0));
        assert!(base.diffusive_risk_premium_bps > 50.0);
        assert!(base.jump_crash_risk_premium_bps > 100.0);
        assert!(base.risk_neutral_jump_intensity_multiplier > 1.3);

        let ad = evaluate_santa_clara_yan_option_implied_jump_intensity_rp(
            &SantaClaraYanJumpIntensityRpSpec {
                diffusive_variance: Dual::<5>::variable(x0[0], 0),
                jump_arrival_intensity: Dual::<5>::variable(x0[1], 1),
                mean_log_jump_size: Dual::<5>::variable(x0[2], 2),
                jump_size_volatility: Dual::<5>::variable(x0[3], 3),
                risk_aversion_gamma: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &SantaClaraYanJumpIntensityRpAnalytics<f64>| {
            a.total_ex_ante_equity_premium_bps + 10.0 * a.risk_neutral_jump_intensity_multiplier
        };
        let ad_obj = ad.total_ex_ante_equity_premium_bps
            + Dual::from_f64(10.0) * ad.risk_neutral_jump_intensity_multiplier;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_santa_clara_yan_option_implied_jump_intensity_rp(
                &mk(xp),
            )) - obj(&evaluate_santa_clara_yan_option_implied_jump_intensity_rp(
                &mk(xm),
            ))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
