
use ql_ad::Real;

/// Specification for the Bessembinder, Coughenour, Seguin & Smoller (1995,
/// *Journal of Finance* 50(1), 361–375) equilibrium futures term-structure
/// test of spot commodity price mean reversion ($\partial F(t,T)/\partial S_t < 1$).
#[derive(Debug, Clone, Copy)]
pub struct BessembinderFuturesMeanReversionSpec<T: Real> {
    /// Current spot commodity price $S_t$ (e.g., `78.0`).
    pub spot_price: T,
    /// Long-run marginal production equilibrium price $\bar{S}$ (e.g., `68.0`).
    pub long_run_marginal_cost: T,
    /// Supply-response mean-reversion speed $\kappa_S$ (e.g., `0.62`).
    pub mean_reversion_speed: T,
    /// Spot price return volatility $\sigma_S$ (e.g., `0.32`).
    pub spot_volatility: T,
    /// Futures contract maturity $\tau$ in years (e.g., `1.5`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_bessembinder_coughenour_seguin_smoller_futures_mean_reversion`].
#[derive(Debug, Clone, Copy)]
pub struct BessembinderFuturesMeanReversionAnalytics<T: Real> {
    /// Futures sensitivity to spot shocks $\partial \ln F(t,\tau)/\partial \ln S_t = e^{-\kappa_S \tau} < 1$.
    pub futures_to_spot_elasticity: T,
    /// Implied equilibrium futures price $F(t,\tau)$.
    pub model_futures_price: T,
    /// Implied annualized term-structure slope $\frac{1}{\tau}\ln(F(t,\tau)/S_t)$.
    pub annualized_futures_basis_slope: T,
    /// Implied futures volatility $\sigma_F(\tau) = \sigma_S e^{-\kappa_S \tau}$ (Samuelson effect).
    pub maturity_attenuated_volatility: T,
}

/// Evaluates the Bessembinder, Coughenour, Seguin & Smoller (1995) commodity
/// futures term-structure slope and spot mean-reversion elasticity.
#[inline]
pub fn evaluate_bessembinder_coughenour_seguin_smoller_futures_mean_reversion<T: Real>(
    spec: &BessembinderFuturesMeanReversionSpec<T>,
) -> BessembinderFuturesMeanReversionAnalytics<T> {
    let one = T::from_f64(1.0);
    let s = spec.spot_price.max_val(T::from_f64(1.0));
    let s_bar = spec.long_run_marginal_cost.max_val(T::from_f64(1.0));
    let kappa = spec.mean_reversion_speed.max_val(T::from_f64(0.02));
    let sig = spec.spot_volatility.max_val(T::from_f64(0.02));
    let tau = spec.maturity_years.max_val(T::from_f64(0.10));

    let elast = (-kappa * tau).exp();
    let var_term =
        T::from_f64(0.25) * sig * sig * (one - (-T::from_f64(2.0) * kappa * tau).exp()) / kappa;
    let ln_f = elast * s.ln() + (one - elast) * s_bar.ln() + var_term;
    let f_price = ln_f.exp();
    let basis_slope = (ln_f - s.ln()) / tau;
    let sig_f = sig * elast;

    BessembinderFuturesMeanReversionAnalytics {
        futures_to_spot_elasticity: elast,
        model_futures_price: f_price,
        annualized_futures_basis_slope: basis_slope,
        maturity_attenuated_volatility: sig_f,
    }
}

#[cfg(test)]
mod bessembinder_futures_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bcss_futures_mean_reversion_invariants_and_ad_parity() {
        let x0 = [78.0, 68.0, 0.62, 0.32, 1.5];
        let mk = |v: [f64; 5]| BessembinderFuturesMeanReversionSpec {
            spot_price: v[0],
            long_run_marginal_cost: v[1],
            mean_reversion_speed: v[2],
            spot_volatility: v[3],
            maturity_years: v[4],
        };
        let base = evaluate_bessembinder_coughenour_seguin_smoller_futures_mean_reversion(&mk(x0));
        assert!(base.futures_to_spot_elasticity > 0.0 && base.futures_to_spot_elasticity < 1.0);
        assert!(base.model_futures_price > 65.0 && base.model_futures_price < 80.0);
        assert!(base.maturity_attenuated_volatility < 0.32);

        let ad = evaluate_bessembinder_coughenour_seguin_smoller_futures_mean_reversion(
            &BessembinderFuturesMeanReversionSpec {
                spot_price: Dual::<5>::variable(x0[0], 0),
                long_run_marginal_cost: Dual::<5>::variable(x0[1], 1),
                mean_reversion_speed: Dual::<5>::variable(x0[2], 2),
                spot_volatility: Dual::<5>::variable(x0[3], 3),
                maturity_years: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &BessembinderFuturesMeanReversionAnalytics<f64>| {
            a.model_futures_price + 10.0 * a.maturity_attenuated_volatility
        };
        let ad_obj =
            ad.model_futures_price + Dual::from_f64(10.0) * ad.maturity_attenuated_volatility;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(
                &evaluate_bessembinder_coughenour_seguin_smoller_futures_mean_reversion(&mk(xp)),
            ) - obj(
                &evaluate_bessembinder_coughenour_seguin_smoller_futures_mean_reversion(&mk(xm)),
            )) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
