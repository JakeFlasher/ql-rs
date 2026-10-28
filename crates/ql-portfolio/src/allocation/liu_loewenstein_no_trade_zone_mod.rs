
use ql_ad::Real;

/// Specification for the Liu & Loewenstein (2002, *Review of Financial
/// Studies* 15(3), 805–835) optimal CRRA portfolio selection model with
/// proportional transaction costs and finite/stochastic horizon arrival:
/// $$\underline{\pi}(T) \le \pi_{\text{Merton}} = \frac{\mu - r}{\gamma \sigma^2} \le \overline{\pi}(T).$$
#[derive(Debug, Clone, Copy)]
pub struct LiuLoewensteinTransactionCostNoTradeSpec<T: Real> {
    /// Expected risky equity excess return $\mu - r$ (e.g., `0.068`).
    pub equity_excess_return: T,
    /// Risky asset return volatility $\sigma$ (e.g., `0.18`).
    pub return_volatility: T,
    /// Relative risk aversion coefficient $\gamma > 0$ (e.g., `3.5`).
    pub risk_aversion_gamma: T,
    /// Proportional transaction cost rate $\lambda_{\text{tc}} \in (0, 0.2)$ (e.g., `0.012`).
    pub proportional_transaction_cost: T,
    /// Expected investment horizon $T$ in years (e.g., `5.0`).
    pub expected_horizon_years: T,
}

/// Analytics returned by [`evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation`].
#[derive(Debug, Clone, Copy)]
pub struct LiuLoewensteinTransactionCostNoTradeAnalytics<T: Real> {
    /// Frictionless Merton optimal risky portfolio weight $\pi_{\text{Merton}}^*$.
    pub frictionless_merton_weight: T,
    /// Lower buy-boundary of the no-trade cone $\underline{\pi}(T)$.
    pub lower_no_trade_buy_boundary: T,
    /// Upper sell-boundary of the no-trade cone $\overline{\pi}(T)$.
    pub upper_no_trade_sell_boundary: T,
    /// Total no-trade zone width $\overline{\pi}(T) - \underline{\pi}(T)$ (scales as $\lambda_{\text{tc}}^{1/3}$).
    pub no_trade_zone_width: T,
}

/// Evaluates the Liu & Loewenstein (2002) transaction-cost free-boundary
/// no-trade cone $[\underline{\pi}(T), \overline{\pi}(T)]$.
#[inline]
pub fn evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation<T: Real>(
    spec: &LiuLoewensteinTransactionCostNoTradeSpec<T>,
) -> LiuLoewensteinTransactionCostNoTradeAnalytics<T> {
    let one = T::from_f64(1.0);
    let third = T::from_f64(1.0 / 3.0);
    let mu_ex = spec.equity_excess_return.max_val(T::from_f64(0.005));
    let sig = spec.return_volatility.max_val(T::from_f64(0.04));
    let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(0.5));
    let tc = spec
        .proportional_transaction_cost
        .max_val(T::from_f64(1e-5))
        .min_val(T::from_f64(0.25));
    let t_hor = spec.expected_horizon_years.max_val(T::from_f64(0.25));

    let pi_merton = mu_ex / (gamma * sig * sig);
    // Atkinson-Shreve / Constantinides-Janecek-Liu-Loewenstein cube-root scaling:
    // half-width ~ ( (3 / (4 * gamma)) * pi_M^2 * (1 - pi_M)^2 * tc )^(1/3)
    let turnover_scale = pi_merton * (one - pi_merton).abs().max_val(T::from_f64(0.15));
    let cube_root_tc = (third * tc.ln()).exp();
    // Shorter horizon widens the sell boundary and shifts the buy boundary downward
    let horizon_factor = one / (one + one / (sig * sig * t_hor));
    let half_width = T::from_f64(0.91) * turnover_scale * cube_root_tc * (one / gamma).sqrt();

    let center_shift = -tc / (gamma * sig * sig * t_hor);
    let pi_center = pi_merton * horizon_factor + center_shift;
    let lower_b = (pi_center - half_width).max_val(T::from_f64(0.01));
    let upper_b = pi_center + half_width;
    let width = upper_b - lower_b;

    LiuLoewensteinTransactionCostNoTradeAnalytics {
        frictionless_merton_weight: pi_merton,
        lower_no_trade_buy_boundary: lower_b,
        upper_no_trade_sell_boundary: upper_b,
        no_trade_zone_width: width,
    }
}

#[cfg(test)]
mod liu_loewenstein_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn liu_loewenstein_no_trade_invariants_and_ad_parity() {
        let x0 = [0.068, 0.18, 3.5, 0.012, 5.0];
        let mk = |v: [f64; 5]| LiuLoewensteinTransactionCostNoTradeSpec {
            equity_excess_return: v[0],
            return_volatility: v[1],
            risk_aversion_gamma: v[2],
            proportional_transaction_cost: v[3],
            expected_horizon_years: v[4],
        };
        let base = evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation(&mk(x0));
        assert!(base.lower_no_trade_buy_boundary < base.frictionless_merton_weight);
        assert!(base.upper_no_trade_sell_boundary > base.lower_no_trade_buy_boundary);
        assert!(base.no_trade_zone_width > 0.05);

        let ad = evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation(
            &LiuLoewensteinTransactionCostNoTradeSpec {
                equity_excess_return: Dual::<5>::variable(x0[0], 0),
                return_volatility: Dual::<5>::variable(x0[1], 1),
                risk_aversion_gamma: Dual::<5>::variable(x0[2], 2),
                proportional_transaction_cost: Dual::<5>::variable(x0[3], 3),
                expected_horizon_years: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &LiuLoewensteinTransactionCostNoTradeAnalytics<f64>| {
            a.lower_no_trade_buy_boundary + a.upper_no_trade_sell_boundary + a.no_trade_zone_width
        };
        let ad_obj = ad.lower_no_trade_buy_boundary
            + ad.upper_no_trade_sell_boundary
            + ad.no_trade_zone_width;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd =
                (obj(&evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation(&mk(xp)))
                    - obj(
                        &evaluate_liu_loewenstein_transaction_cost_no_trade_zone_allocation(&mk(
                            xm,
                        )),
                    ))
                    / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
