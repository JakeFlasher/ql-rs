
use ql_ad::Real;

/// Specification for the Litzenberger & Rabinowitz (1995, *Journal of
/// Finance* 50(5), 1517–1545) real-option extraction model of oil futures
/// backwardation ("Backwardation in Oil Futures Markets: Theory and
/// Empirical Evidence"), where underground reserves are an American call
/// option on spot oil with strike equal to extraction cost $K_{\text{ext}}$.
#[derive(Debug, Clone, Copy)]
pub struct LitzenbergerRabinowitzExtractionOptionSpec<T: Real> {
    /// Current spot commodity price $S_t$ (e.g., `74.0`).
    pub spot_price: T,
    /// Present value of marginal extraction cost $K_{\text{ext}}$ (e.g., `46.0`).
    pub marginal_extraction_cost: T,
    /// Risk-free interest rate $r$ (e.g., `0.042`).
    pub risk_free_rate: T,
    /// Spot price volatility $\sigma_S$ (e.g., `0.33`).
    pub spot_volatility: T,
    /// Futures contract maturity $\tau$ in years (e.g., `1.0`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_litzenberger_rabinowitz_extraction_option_backwardation`].
#[derive(Debug, Clone, Copy)]
pub struct LitzenbergerRabinowitzExtractionOptionAnalytics<T: Real> {
    /// Implied equilibrium annualized backwardation rate $\delta^*(\sigma_S)$ required for active production.
    pub equilibrium_backwardation_rate: T,
    /// Real-option waiting value of unextracted reserves per barrel.
    pub reserve_waiting_option_value: T,
    /// Equilibrium futures price $F(t,\tau) = S_t e^{(r - \delta^*)\tau}$.
    pub equilibrium_futures_price: T,
    /// Volatility sensitivity of backwardation $\partial \delta^* / \partial \sigma_S > 0$.
    pub volatility_backwardation_sensitivity: T,
}

/// Evaluates the Litzenberger & Rabinowitz (1995) real-option extraction
/// equilibrium futures backwardation and reserve option value.
#[inline]
pub fn evaluate_litzenberger_rabinowitz_extraction_option_backwardation<T: Real>(
    spec: &LitzenbergerRabinowitzExtractionOptionSpec<T>,
) -> LitzenbergerRabinowitzExtractionOptionAnalytics<T> {
    let one = T::from_f64(1.0);
    let half = T::from_f64(0.5);
    let s = spec.spot_price.max_val(T::from_f64(5.0));
    let k_ext = spec.marginal_extraction_cost.max_val(T::from_f64(1.0));
    let r = spec.risk_free_rate.max_val(T::from_f64(0.005));
    let sig = spec.spot_volatility.max_val(T::from_f64(0.05));
    let tau = spec.maturity_years.max_val(T::from_f64(0.10));

    // For immediate extraction to be optimal (S >= S^* = beta / (beta - 1) * K_ext),
    // net convenience/backwardation rate delta^* must increase with volatility sigma^2
    let moneyness = (s / k_ext).max_val(T::from_f64(1.08));
    let target_beta = moneyness / (moneyness - one);
    let sig2 = sig * sig;

    // From fundamental quadratic: 0.5 * sig^2 * beta*(beta - 1) + (r - delta^*)*beta - r = 0
    // => delta^* = r * (beta - 1)/beta + 0.5 * sig^2 * (beta - 1)
    let delta_star = r * ((target_beta - one) / target_beta) + half * sig2 * (target_beta - one);
    let d_delta_dsig = sig * (target_beta - one);

    let waiting_opt = k_ext / (target_beta - one) * (one + T::from_f64(0.15) * sig * tau.sqrt());
    let f_price = s * ((r - delta_star) * tau).exp();

    LitzenbergerRabinowitzExtractionOptionAnalytics {
        equilibrium_backwardation_rate: delta_star,
        reserve_waiting_option_value: waiting_opt,
        equilibrium_futures_price: f_price,
        volatility_backwardation_sensitivity: d_delta_dsig,
    }
}

#[cfg(test)]
mod litzenberger_rabinowitz_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lr_extraction_option_invariants_and_ad_parity() {
        let x0 = [74.0, 46.0, 0.042, 0.33, 1.0];
        let mk = |v: [f64; 5]| LitzenbergerRabinowitzExtractionOptionSpec {
            spot_price: v[0],
            marginal_extraction_cost: v[1],
            risk_free_rate: v[2],
            spot_volatility: v[3],
            maturity_years: v[4],
        };
        let base = evaluate_litzenberger_rabinowitz_extraction_option_backwardation(&mk(x0));
        assert!(base.equilibrium_backwardation_rate > 0.042);
        assert!(base.equilibrium_futures_price < 74.0);
        assert!(base.volatility_backwardation_sensitivity > 0.0);

        let ad = evaluate_litzenberger_rabinowitz_extraction_option_backwardation(
            &LitzenbergerRabinowitzExtractionOptionSpec {
                spot_price: Dual::<5>::variable(x0[0], 0),
                marginal_extraction_cost: Dual::<5>::variable(x0[1], 1),
                risk_free_rate: Dual::<5>::variable(x0[2], 2),
                spot_volatility: Dual::<5>::variable(x0[3], 3),
                maturity_years: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &LitzenbergerRabinowitzExtractionOptionAnalytics<f64>| {
            a.equilibrium_futures_price + 10.0 * a.equilibrium_backwardation_rate
        };
        let ad_obj =
            ad.equilibrium_futures_price + Dual::from_f64(10.0) * ad.equilibrium_backwardation_rate;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd =
                (obj(&evaluate_litzenberger_rabinowitz_extraction_option_backwardation(&mk(xp)))
                    - obj(
                        &evaluate_litzenberger_rabinowitz_extraction_option_backwardation(&mk(xm)),
                    ))
                    / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
