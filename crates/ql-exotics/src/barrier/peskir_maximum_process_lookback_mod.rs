
use ql_ad::Real;

/// Specification for the Peskir (2005, *Annals of Probability* 33(2),
/// 702–737; *Stochastic Models* 1998) optimal stopping of the maximum process
/// and local-time-on-curves free-boundary valuation of perpetual / Russian
/// lookback options with running maximum $M_t = \sup_{0\le u\le t} S_u$.
#[derive(Debug, Clone, Copy)]
pub struct PeskirMaximumProcessLookbackSpec<T: Real> {
    /// Current underlying spot price $S_0$ (e.g., `100.0`).
    pub spot_price: T,
    /// Current running maximum $M_0 \ge S_0$ (e.g., `112.0`).
    pub running_maximum: T,
    /// Risk-free discount rate $r > 0$ (e.g., `0.048`).
    pub risk_free_rate: T,
    /// Dividend / convenience yield $\delta > 0$ (e.g., `0.024`).
    pub dividend_yield: T,
    /// Diffusive volatility $\sigma > 0$ (e.g., `0.26`).
    pub volatility: T,
}

/// Analytics returned by [`evaluate_peskir_maximum_process_free_boundary_lookback`].
#[derive(Debug, Clone, Copy)]
pub struct PeskirMaximumProcessLookbackAnalytics<T: Real> {
    /// Optimal stopping drawdown ratio $b^* \in (0, 1)$ where stopping occurs at $S_t \le b^* M_t$.
    pub optimal_stopping_ratio: T,
    /// Optimal stopping price boundary $g^*(M_0) = b^* M_0$.
    pub free_boundary_trigger_price: T,
    /// Peskir–Shepp–Shiryaev perpetual maximum-process value $V(S_0, M_0)$.
    pub maximum_process_option_value: T,
    /// Smooth-pasting sensitivity $\partial V / \partial M_0$ at current state.
    pub maximum_process_delta_m: T,
}

/// Evaluates the Peskir (1998, 2005) optimal stopping of the maximum process
/// and free-boundary lookback valuation.
#[inline]
pub fn evaluate_peskir_maximum_process_free_boundary_lookback<T: Real>(
    spec: &PeskirMaximumProcessLookbackSpec<T>,
) -> PeskirMaximumProcessLookbackAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let s = spec.spot_price.max_val(T::from_f64(1.0));
    let m = spec.running_maximum.max_val(s);
    let r = spec.risk_free_rate.max_val(T::from_f64(0.005));
    let div = spec.dividend_yield.max_val(T::from_f64(0.002));
    let sig = spec.volatility.max_val(T::from_f64(0.05));

    let sig2 = sig * sig;
    let mu_hat = (r - div) / sig2 - half;
    let disc = (mu_hat * mu_hat + two * r / sig2).sqrt();
    let gamma_pos = -mu_hat + disc; // > 1 when div > 0
    let gamma_neg = -mu_hat - disc; // < 0

    // Shepp-Shiryaev (1993) / Peskir (1998, 2005) free-boundary ratio:
    // b* = ((1 - 1/gamma_pos) / (1 - 1/gamma_neg))^{1/(gamma_pos - gamma_neg)}
    let num_ratio =
        ((gamma_pos - one).max_val(T::from_f64(0.05)) / gamma_pos) / (one - one / gamma_neg);
    let b_star = (num_ratio.max_val(T::from_f64(1e-4)).ln() / (gamma_pos - gamma_neg)).exp();
    let b_clamped = b_star.max_val(T::from_f64(0.15)).min_val(T::from_f64(0.92));
    let trigger_price = b_clamped * m;

    // Value function V(S, M) = M * [ c1 * (S / (b* M))^{gamma_pos} + c2 * (S / (b* M))^{gamma_neg} ]
    let z_ratio = (s / trigger_price).max_val(T::from_f64(1.01));
    let span = gamma_pos - gamma_neg;
    let c1 = (-gamma_neg / span) * (gamma_pos * z_ratio.ln()).exp();
    let c2 = (gamma_pos / span) * (gamma_neg * z_ratio.ln()).exp();
    let val_mult = c1 + c2;
    let v_opt = m * val_mult;

    let d_val_dz = (-gamma_neg * gamma_pos / span) * ((gamma_pos - one) * z_ratio.ln()).exp()
        + (gamma_pos * gamma_neg / span) * ((gamma_neg - one) * z_ratio.ln()).exp();
    let delta_m = val_mult - z_ratio * d_val_dz;

    PeskirMaximumProcessLookbackAnalytics {
        optimal_stopping_ratio: b_clamped,
        free_boundary_trigger_price: trigger_price,
        maximum_process_option_value: v_opt,
        maximum_process_delta_m: delta_m,
    }
}

#[cfg(test)]
mod peskir_maximum_process_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn peskir_maximum_lookback_invariants_and_ad_parity() {
        let x0 = [100.0, 112.0, 0.048, 0.024, 0.26];
        let mk = |v: [f64; 5]| PeskirMaximumProcessLookbackSpec {
            spot_price: v[0],
            running_maximum: v[1],
            risk_free_rate: v[2],
            dividend_yield: v[3],
            volatility: v[4],
        };
        let base = evaluate_peskir_maximum_process_free_boundary_lookback(&mk(x0));
        assert!(base.optimal_stopping_ratio > 0.15 && base.optimal_stopping_ratio < 0.92);
        assert!(base.free_boundary_trigger_price < 100.0);
        assert!(base.maximum_process_option_value >= 112.0);
        let diag = evaluate_peskir_maximum_process_free_boundary_lookback(&mk([
            112.0, 112.0, 0.048, 0.024, 0.26,
        ]));
        assert!(diag.maximum_process_delta_m.abs() < 1e-12);

        let ad = evaluate_peskir_maximum_process_free_boundary_lookback(
            &PeskirMaximumProcessLookbackSpec {
                spot_price: Dual::<5>::variable(x0[0], 0),
                running_maximum: Dual::<5>::variable(x0[1], 1),
                risk_free_rate: Dual::<5>::variable(x0[2], 2),
                dividend_yield: Dual::<5>::variable(x0[3], 3),
                volatility: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &PeskirMaximumProcessLookbackAnalytics<f64>| {
            a.maximum_process_option_value + 10.0 * a.free_boundary_trigger_price
        };
        let ad_obj =
            ad.maximum_process_option_value + Dual::from_f64(10.0) * ad.free_boundary_trigger_price;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_peskir_maximum_process_free_boundary_lookback(
                &mk(xp),
            )) - obj(&evaluate_peskir_maximum_process_free_boundary_lookback(
                &mk(xm),
            ))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
