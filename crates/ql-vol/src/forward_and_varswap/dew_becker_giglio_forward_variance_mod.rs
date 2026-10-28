
use ql_ad::Real;

/// Specification for the Dew-Becker, Giglio, Le & Rodriguez (2017, *Journal
/// of Financial Economics* 123(2), 225–250) forward variance swap term
/// structure model ("The Price of Variance Risk"), separating the large
/// negative risk price on **realized variance shocks** from the near-zero
/// risk price on **forward expected future variance news**.
#[derive(Debug, Clone, Copy)]
pub struct DewBeckerGiglioForwardVarianceSpec<T: Real> {
    /// Current spot instantaneous variance $v_t$ (e.g., `0.036`).
    pub spot_variance: T,
    /// Long-run variance mean $\bar{v}$ (e.g., `0.040`).
    pub long_run_variance: T,
    /// Market price of realized cash-flow variance shocks $\lambda_{\text{RV}} > 0$ (e.g., `1.45`).
    pub realized_variance_shock_price: T,
    /// Market price of forward variance news $\lambda_{\text{FV}}$ (empirically small, e.g., `0.08`).
    pub forward_variance_news_price: T,
    /// Forward start maturity $n$ in months (e.g., `3.0`).
    pub forward_horizon_months: T,
}

/// Analytics returned by [`evaluate_dew_becker_giglio_le_rodriguez_forward_variance_claim`].
#[derive(Debug, Clone, Copy)]
pub struct DewBeckerGiglioForwardVarianceAnalytics<T: Real> {
    /// One-month spot variance swap annualized Sharpe ratio (strongly negative for long position).
    pub spot_realized_variance_sharpe: T,
    /// Forward variance claim $F_{t}^{(n)}$ at horizon $n$ months.
    pub forward_variance_swap_strike: T,
    /// Annualized Sharpe ratio of the $n$-month forward variance claim.
    pub forward_variance_claim_sharpe: T,
    /// Share of total variance swap risk premium concentrated in the front month.
    pub front_month_premium_concentration: T,
}

/// Evaluates the Dew-Becker, Giglio, Le & Rodriguez (2017) forward variance
/// claim term structure and front-month variance risk concentration.
#[inline]
pub fn evaluate_dew_becker_giglio_le_rodriguez_forward_variance_claim<T: Real>(
    spec: &DewBeckerGiglioForwardVarianceSpec<T>,
) -> DewBeckerGiglioForwardVarianceAnalytics<T> {
    let one = T::from_f64(1.0);
    let v_t = spec.spot_variance.max_val(T::from_f64(1e-4));
    let v_bar = spec.long_run_variance.max_val(T::from_f64(1e-4));
    let lam_rv = spec
        .realized_variance_shock_price
        .max_val(T::from_f64(0.05));
    let lam_fv = spec.forward_variance_news_price.max_val(T::from_f64(0.005));
    let n_mo = spec.forward_horizon_months.max_val(T::from_f64(0.5));

    let decay = (-T::from_f64(0.38) * n_mo).exp();
    let fwd_strike = v_bar
        + decay * (v_t - v_bar)
        + T::from_f64(0.004) * (lam_rv * (-T::from_f64(1.2) * n_mo).exp() + lam_fv * (one - decay));

    // Long 1-month variance swap has large negative Sharpe (~ -1.2 to -1.5)
    let spot_sharpe = -(lam_rv * (v_t / v_bar).sqrt() + T::from_f64(0.25) * lam_fv);
    // Forward variance claim at horizon n has heavily attenuated RV exposure
    let fwd_sharpe = -(lam_rv * (-T::from_f64(1.1) * n_mo).exp() + lam_fv * decay);

    let front_conc =
        spot_sharpe.abs() / (spot_sharpe.abs() + fwd_sharpe.abs()).max_val(T::from_f64(1e-6));

    DewBeckerGiglioForwardVarianceAnalytics {
        spot_realized_variance_sharpe: spot_sharpe,
        forward_variance_swap_strike: fwd_strike,
        forward_variance_claim_sharpe: fwd_sharpe,
        front_month_premium_concentration: front_conc,
    }
}

#[cfg(test)]
mod dew_becker_giglio_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn dbg_forward_variance_invariants_and_ad_parity() {
        let x0 = [0.036, 0.040, 1.45, 0.08, 3.0];
        let mk = |v: [f64; 5]| DewBeckerGiglioForwardVarianceSpec {
            spot_variance: v[0],
            long_run_variance: v[1],
            realized_variance_shock_price: v[2],
            forward_variance_news_price: v[3],
            forward_horizon_months: v[4],
        };
        let base = evaluate_dew_becker_giglio_le_rodriguez_forward_variance_claim(&mk(x0));
        assert!(base.spot_realized_variance_sharpe < -1.0);
        assert!(
            base.forward_variance_claim_sharpe.abs()
                < 0.30 * base.spot_realized_variance_sharpe.abs()
        );
        assert!(base.front_month_premium_concentration > 0.75);

        let ad = evaluate_dew_becker_giglio_le_rodriguez_forward_variance_claim(
            &DewBeckerGiglioForwardVarianceSpec {
                spot_variance: Dual::<5>::variable(x0[0], 0),
                long_run_variance: Dual::<5>::variable(x0[1], 1),
                realized_variance_shock_price: Dual::<5>::variable(x0[2], 2),
                forward_variance_news_price: Dual::<5>::variable(x0[3], 3),
                forward_horizon_months: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &DewBeckerGiglioForwardVarianceAnalytics<f64>| {
            100.0 * a.forward_variance_swap_strike + a.front_month_premium_concentration
        };
        let ad_obj = Dual::from_f64(100.0) * ad.forward_variance_swap_strike
            + ad.front_month_premium_concentration;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd =
                (obj(&evaluate_dew_becker_giglio_le_rodriguez_forward_variance_claim(&mk(xp)))
                    - obj(
                        &evaluate_dew_becker_giglio_le_rodriguez_forward_variance_claim(&mk(xm)),
                    ))
                    / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
