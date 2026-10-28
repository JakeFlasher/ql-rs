
use ql_ad::Real;

/// Specification for the Duffee (2011, *Review of Financial Studies* 24(9),
/// 2895–2934) hidden / unspanned factor affine term structure model
/// ("Information in (and not in) the Term Structure"), where a state variable
/// $h_t$ drives opposite movements in expected future short rates and bond
/// risk premia so its net loading on current yields nearly cancels out while
/// strongly forecasting excess bond returns.
#[derive(Debug, Clone, Copy)]
pub struct DuffeeHiddenFactorTermStructureSpec<T: Real> {
    /// Spanned level factor $l_t$ in decimal (e.g., `0.044`).
    pub spanned_level_factor: T,
    /// Spanned slope factor $s_t$ in decimal (e.g., `0.014`).
    pub spanned_slope_factor: T,
    /// Hidden / unspanned macroeconomic factor $h_t$ (e.g., `0.65`).
    pub hidden_risk_premium_factor: T,
    /// Physical short-rate expectation loading on $h_t$ ($\kappa_h^{\mathbb{P}}$, e.g., `0.42`).
    pub physical_expectation_loading: T,
    /// Market price of risk sensitivity to $h_t$ ($\Lambda_h$, e.g., `0.45`).
    pub market_price_of_risk_loading: T,
    /// Bond maturity $\tau$ in years (e.g., `5.0`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_duffee_hidden_unspanned_factor_term_premium`].
#[derive(Debug, Clone, Copy)]
pub struct DuffeeHiddenFactorTermStructureAnalytics<T: Real> {
    /// Observed zero-coupon bond yield $y_t(\tau)$ in basis points.
    pub observed_zero_yield_bps: T,
    /// Expected average future short rate component in basis points.
    pub expected_short_rate_path_bps: T,
    /// Hidden-factor-driven bond term premium in basis points.
    pub unspanned_term_premium_bps: T,
    /// Variance share of expected excess bond returns unspanned by current yields.
    pub unspanned_return_forecast_share: T,
}

/// Evaluates the Duffee (2011) hidden/unspanned factor yield and bond risk
/// premium decomposition.
#[inline]
pub fn evaluate_duffee_hidden_unspanned_factor_term_premium<T: Real>(
    spec: &DuffeeHiddenFactorTermStructureSpec<T>,
) -> DuffeeHiddenFactorTermStructureAnalytics<T> {
    let one = T::from_f64(1.0);
    let l_t = spec.spanned_level_factor.max_val(T::from_f64(0.002));
    let s_t = spec.spanned_slope_factor;
    let h_t = spec.hidden_risk_premium_factor;
    let kp_h = spec.physical_expectation_loading.max_val(T::from_f64(0.05));
    let lam_h = spec.market_price_of_risk_loading.max_val(T::from_f64(0.05));
    let tau = spec.maturity_years.max_val(T::from_f64(0.25));

    let k_s = T::from_f64(0.55);
    let b_s = (one - (-k_s * tau).exp()) / (k_s * tau);
    let bps = T::from_f64(10_000.0);

    // Under P, h_t lowers expected future short rates by -kp_h * h_t * B_h(tau)
    // while raising term premium by +lam_h * h_t * B_h(tau); under Q they nearly cancel!
    let b_h = (one - (-kp_h * tau).exp()) / (kp_h * tau);
    let exp_short_bps = (l_t + b_s * s_t - T::from_f64(0.012) * kp_h * b_h * h_t) * bps;
    let tp_bps =
        (T::from_f64(0.004) * (one - b_s) * tau + T::from_f64(0.012) * lam_h * b_h * h_t) * bps;
    let y_bps = exp_short_bps + tp_bps;

    let unspanned_var = (lam_h * b_h * h_t) * (lam_h * b_h * h_t);
    let spanned_var = (s_t * (one - b_s)) * (s_t * (one - b_s)) + T::from_f64(0.015);
    let unspanned_share = unspanned_var / (unspanned_var + spanned_var).max_val(T::from_f64(1e-6));

    DuffeeHiddenFactorTermStructureAnalytics {
        observed_zero_yield_bps: y_bps,
        expected_short_rate_path_bps: exp_short_bps,
        unspanned_term_premium_bps: tp_bps,
        unspanned_return_forecast_share: unspanned_share,
    }
}

#[cfg(test)]
mod duffee_hidden_factor_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn duffee_hidden_factor_invariants_and_ad_parity() {
        let x0 = [0.044, 0.014, 0.65, 0.42, 0.45, 5.0];
        let mk = |v: [f64; 6]| DuffeeHiddenFactorTermStructureSpec {
            spanned_level_factor: v[0],
            spanned_slope_factor: v[1],
            hidden_risk_premium_factor: v[2],
            physical_expectation_loading: v[3],
            market_price_of_risk_loading: v[4],
            maturity_years: v[5],
        };
        let base = evaluate_duffee_hidden_unspanned_factor_term_premium(&mk(x0));
        assert!(base.observed_zero_yield_bps > 350.0);
        assert!(base.unspanned_term_premium_bps > 20.0);
        assert!(
            base.unspanned_return_forecast_share > 0.20
                && base.unspanned_return_forecast_share < 0.90
        );

        let ad = evaluate_duffee_hidden_unspanned_factor_term_premium(
            &DuffeeHiddenFactorTermStructureSpec {
                spanned_level_factor: Dual::<6>::variable(x0[0], 0),
                spanned_slope_factor: Dual::<6>::variable(x0[1], 1),
                hidden_risk_premium_factor: Dual::<6>::variable(x0[2], 2),
                physical_expectation_loading: Dual::<6>::variable(x0[3], 3),
                market_price_of_risk_loading: Dual::<6>::variable(x0[4], 4),
                maturity_years: Dual::<6>::variable(x0[5], 5),
            },
        );
        let obj = |a: &DuffeeHiddenFactorTermStructureAnalytics<f64>| {
            a.observed_zero_yield_bps + a.unspanned_term_premium_bps
        };
        let ad_obj = ad.observed_zero_yield_bps + ad.unspanned_term_premium_bps;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_duffee_hidden_unspanned_factor_term_premium(&mk(
                xp,
            ))) - obj(&evaluate_duffee_hidden_unspanned_factor_term_premium(&mk(
                xm,
            )))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
