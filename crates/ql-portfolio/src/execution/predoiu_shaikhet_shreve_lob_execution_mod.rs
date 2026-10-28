
use ql_ad::Real;

/// Specification for the Predoiu, Shaikhet & Shreve (2011, *SIAM Journal on
/// Financial Mathematics* 2(1), 183–212) optimal execution in a general
/// one-sided limit-order book with two-timescale resilience.
#[derive(Debug, Clone, Copy)]
pub struct PredoiuShaikhetShreveOrderBookExecutionSpec<T: Real> {
    /// Total metaorder size $X_0 > 0$ (e.g., `12.0`).
    pub order_size: T,
    /// Execution horizon $T > 0$ (e.g., `1.5`).
    pub horizon: T,
    /// Order book depth slope parameter $\kappa_{\text{lob}} > 0$ (e.g., `0.45`).
    pub lob_depth_slope: T,
    /// Fast order-book resilience rate $\rho_1 > 0$ (e.g., `4.2`).
    pub fast_resilience_rate: T,
    /// Slow order-book resilience rate $\rho_2 > 0$ (e.g., `0.85`).
    pub slow_resilience_rate: T,
    /// Fast-resilience kernel weight $w_1 \in (0, 1)$ (e.g., `0.60`).
    pub fast_resilience_weight: T,
}

/// Analytics returned by [`evaluate_predoiu_shaikhet_shreve_general_lob_execution`].
#[derive(Debug, Clone, Copy)]
pub struct PredoiuShaikhetShreveOrderBookExecutionAnalytics<T: Real> {
    /// Effective harmonic resilience rate $\bar{\rho} = \left(\frac{w_1}{\rho_1} + \frac{1-w_1}{\rho_2}\right)^{-1}$.
    pub effective_resilience_rate: T,
    /// Optimal initial/terminal impulse block trade $x_0^* = \frac{X_0}{2 + \bar{\rho} T}$.
    pub optimal_boundary_impulse_trade: T,
    /// Optimal interior continuous trading rate $\dot{x}_{\text{cont}}^* = \frac{\bar{\rho} X_0}{2 + \bar{\rho} T}$.
    pub optimal_interior_trading_rate: T,
    /// Minimum total execution cost $C^*(X_0) = \frac{\kappa_{\text{lob}} X_0^2}{2 + \bar{\rho} T}$.
    pub minimum_execution_cost: T,
}

/// Evaluates the Predoiu, Shaikhet & Shreve (2011) optimal execution
/// schedule and minimum impact cost in a general limit-order book.
#[inline]
pub fn evaluate_predoiu_shaikhet_shreve_general_lob_execution<T: Real>(
    spec: &PredoiuShaikhetShreveOrderBookExecutionSpec<T>,
) -> PredoiuShaikhetShreveOrderBookExecutionAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let x_order = spec.order_size.max_val(T::from_f64(0.1));
    let t_hor = spec.horizon.max_val(T::from_f64(0.05));
    let kappa = spec.lob_depth_slope.max_val(T::from_f64(0.01));
    let rho1 = spec.fast_resilience_rate.max_val(T::from_f64(0.1));
    let rho2 = spec.slow_resilience_rate.max_val(T::from_f64(0.05));
    let w1 = spec
        .fast_resilience_weight
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.98));

    let inv_rho = w1 / rho1 + (one - w1) / rho2;
    let rho_eff = one / inv_rho.max_val(T::from_f64(1e-6));
    let denom = two + rho_eff * t_hor;
    let impulse = x_order / denom;
    let rate_cont = (rho_eff * x_order) / denom;
    let min_cost = (kappa * x_order * x_order) / denom;

    PredoiuShaikhetShreveOrderBookExecutionAnalytics {
        effective_resilience_rate: rho_eff,
        optimal_boundary_impulse_trade: impulse,
        optimal_interior_trading_rate: rate_cont,
        minimum_execution_cost: min_cost,
    }
}

#[cfg(test)]
mod predoiu_shaikhet_shreve_lob_execution_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn pss_general_lob_execution_invariants_and_ad_parity() {
        let x0 = [12.0, 1.5, 0.45, 4.2, 0.85, 0.60];
        let mk = |v: [f64; 6]| PredoiuShaikhetShreveOrderBookExecutionSpec {
            order_size: v[0],
            horizon: v[1],
            lob_depth_slope: v[2],
            fast_resilience_rate: v[3],
            slow_resilience_rate: v[4],
            fast_resilience_weight: v[5],
        };
        let base = evaluate_predoiu_shaikhet_shreve_general_lob_execution(&mk(x0));
        assert!(base.effective_resilience_rate > x0[4] && base.effective_resilience_rate < x0[3]);
        let reconstructed =
            2.0 * base.optimal_boundary_impulse_trade + base.optimal_interior_trading_rate * x0[1];
        assert!((reconstructed - x0[0]).abs() < 1e-10);
        assert!(base.minimum_execution_cost > 0.0);

        let ad = evaluate_predoiu_shaikhet_shreve_general_lob_execution(
            &PredoiuShaikhetShreveOrderBookExecutionSpec {
                order_size: Dual::<6>::variable(x0[0], 0),
                horizon: Dual::<6>::variable(x0[1], 1),
                lob_depth_slope: Dual::<6>::variable(x0[2], 2),
                fast_resilience_rate: Dual::<6>::variable(x0[3], 3),
                slow_resilience_rate: Dual::<6>::variable(x0[4], 4),
                fast_resilience_weight: Dual::<6>::variable(x0[5], 5),
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_predoiu_shaikhet_shreve_general_lob_execution(&mk(xp));
            let fm = evaluate_predoiu_shaikhet_shreve_general_lob_execution(&mk(xm));
            let fd = (fp.minimum_execution_cost - fm.minimum_execution_cost) / (2.0 * h);
            let d = ad.minimum_execution_cost.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
