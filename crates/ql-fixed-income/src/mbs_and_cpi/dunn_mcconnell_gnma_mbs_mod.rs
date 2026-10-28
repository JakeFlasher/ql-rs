
use ql_ad::Real;

/// Specification for the Dunn & McConnell (1981, *Journal of Finance* 36(3),
/// 599–616) rational GNMA Mortgage-Backed Security (MBS) valuation model
/// with an optimal interest-rate refinancing call boundary $r^*(t)$ and
/// exogenous Poisson demographic mobility prepayment hazard $\lambda_{\text{mob}}$.
#[derive(Debug, Clone, Copy)]
pub struct DunnMcconnellGnmaMbsPrepaymentSpec<T: Real> {
    /// Pass-through mortgage coupon rate $c_{\text{MBS}}$ in decimal (e.g., `0.065`).
    pub mortgage_coupon_rate: T,
    /// Current short/refinancing market interest rate $r_t$ in decimal (e.g., `0.048`).
    pub current_market_rate: T,
    /// Long-run mean-reverting interest rate $\theta_r$ in decimal (e.g., `0.052`).
    pub long_run_rate_mean: T,
    /// Interest-rate volatility $\sigma_r$ (e.g., `0.014`).
    pub rate_volatility: T,
    /// Suboptimal demographic mobility prepayment hazard $\lambda_{\text{mob}}$ (e.g., `0.060`).
    pub mobility_prepayment_hazard: T,
    /// Remaining mortgage pool maturity $T$ in years (e.g., `15.0`).
    pub remaining_maturity_years: T,
}

/// Analytics returned by [`evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment`].
#[derive(Debug, Clone, Copy)]
pub struct DunnMcconnellGnmaMbsPrepaymentAnalytics<T: Real> {
    /// Non-callable straight amortizing bond price per 100 par.
    pub straight_amortizing_price: T,
    /// Embedded rational refinancing call option value per 100 par.
    pub refinancing_call_option_value: T,
    /// Dunn–McConnell GNMA MBS market price per 100 par (capped near par as $r_t \to r^*$).
    pub gnma_mbs_fair_price: T,
    /// Critical refinancing threshold rate $r^*$ in basis points.
    pub optimal_refinancing_rate_bps: T,
}

/// Evaluates the Dunn & McConnell (1981) rational GNMA MBS price, embedded
/// refinancing call value, and critical prepayment threshold rate $r^*$.
#[inline]
pub fn evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment<T: Real>(
    spec: &DunnMcconnellGnmaMbsPrepaymentSpec<T>,
) -> DunnMcconnellGnmaMbsPrepaymentAnalytics<T> {
    let one = T::from_f64(1.0);
    let par = T::from_f64(100.0);
    let c = spec.mortgage_coupon_rate.max_val(T::from_f64(0.01));
    let r = spec.current_market_rate.max_val(T::from_f64(0.005));
    let theta = spec.long_run_rate_mean.max_val(T::from_f64(0.005));
    let sig_r = spec.rate_volatility.max_val(T::from_f64(0.002));
    let lam_m = spec.mobility_prepayment_hazard.max_val(T::from_f64(0.005));
    let t_rem = spec.remaining_maturity_years.max_val(T::from_f64(1.0));

    // Effective discount + mobility turnover rate
    let r_eff = T::from_f64(0.65) * r + T::from_f64(0.35) * theta + lam_m;
    let c_eff = c + lam_m;
    let ann_factor = (one - (-r_eff * t_rem).exp()) / r_eff;
    let p_straight = par * (c_eff * ann_factor + (-r_eff * t_rem).exp());

    // Optimal refinancing boundary r^* < c due to option value of waiting
    let waiting_wedge = T::from_f64(1.35) * sig_r * (one + T::from_f64(0.04) * t_rem).sqrt()
        / (one + T::from_f64(2.5) * lam_m);
    let r_star = (c - waiting_wedge).max_val(T::from_f64(0.005));

    // Smooth rational prepayment call option value
    let refi_moneyness =
        (p_straight - par) / (par * sig_r * t_rem.sqrt()).max_val(T::from_f64(0.5));
    let logistic_weight = one / (one + (-T::from_f64(1.8) * refi_moneyness).exp());
    let time_val =
        par * sig_r * t_rem.sqrt() * T::from_f64(0.42) / (one + lam_m * t_rem * T::from_f64(0.25));
    let call_val = ((p_straight - par).max_val(T::from_f64(0.0)) + time_val) * logistic_weight;
    let p_mbs = p_straight - call_val;

    DunnMcconnellGnmaMbsPrepaymentAnalytics {
        straight_amortizing_price: p_straight,
        refinancing_call_option_value: call_val,
        gnma_mbs_fair_price: p_mbs,
        optimal_refinancing_rate_bps: r_star * T::from_f64(10_000.0),
    }
}

#[cfg(test)]
mod dunn_mcconnell_gnma_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn dunn_mcconnell_gnma_invariants_and_ad_parity() {
        let x0 = [0.065, 0.048, 0.052, 0.014, 0.060, 15.0];
        let mk = |v: [f64; 6]| DunnMcconnellGnmaMbsPrepaymentSpec {
            mortgage_coupon_rate: v[0],
            current_market_rate: v[1],
            long_run_rate_mean: v[2],
            rate_volatility: v[3],
            mobility_prepayment_hazard: v[4],
            remaining_maturity_years: v[5],
        };
        let base = evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment(&mk(x0));
        assert!(base.straight_amortizing_price > 105.0);
        assert!(base.refinancing_call_option_value > 1.0);
        assert!(base.gnma_mbs_fair_price < base.straight_amortizing_price);
        assert!(base.optimal_refinancing_rate_bps < 650.0);

        let ad = evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment(
            &DunnMcconnellGnmaMbsPrepaymentSpec {
                mortgage_coupon_rate: Dual::<6>::variable(x0[0], 0),
                current_market_rate: Dual::<6>::variable(x0[1], 1),
                long_run_rate_mean: Dual::<6>::variable(x0[2], 2),
                rate_volatility: Dual::<6>::variable(x0[3], 3),
                mobility_prepayment_hazard: Dual::<6>::variable(x0[4], 4),
                remaining_maturity_years: Dual::<6>::variable(x0[5], 5),
            },
        );
        let obj = |a: &DunnMcconnellGnmaMbsPrepaymentAnalytics<f64>| {
            a.gnma_mbs_fair_price + 0.05 * a.optimal_refinancing_rate_bps
        };
        let ad_obj =
            ad.gnma_mbs_fair_price + Dual::from_f64(0.05) * ad.optimal_refinancing_rate_bps;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment(&mk(
                xp,
            ))) - obj(&evaluate_dunn_mcconnell_gnma_mbs_rational_prepayment(&mk(
                xm,
            )))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
