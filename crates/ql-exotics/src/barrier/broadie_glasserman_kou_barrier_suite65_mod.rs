
use ql_ad::Real;
use ql_math::norm_cdf;

/// Specification for the Broadie–Glasserman–Kou (1997) discrete-monitoring barrier continuity
/// correction engine.
///
/// Reference: Broadie, Glasserman & Kou (1997, *Mathematical Finance* 7(4), "A Continuity
/// Correction for Discrete Barrier Options"), Haug (2007, Ch. 4.17.6).
#[derive(Debug, Clone, Copy)]
pub struct BroadieGlassermanKouDiscreteBarrierSpec<T: Real> {
    /// Underlying spot price $S_0$.
    pub spot_price_s0: T,
    /// Strike price $K$.
    pub strike_price_k: T,
    /// Contractual lower knock-out barrier $H < S_0$.
    pub contractual_down_barrier_h: T,
    /// Number of discrete monitoring dates $m$ over $[0, T]$.
    pub discrete_monitoring_dates_m: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q$.
    pub dividend_yield_q: T,
    /// Volatility $\sigma$.
    pub volatility_sigma: T,
    /// Maturity $T$ (in years).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction`].
#[derive(Debug, Clone, Copy)]
pub struct BroadieGlassermanKouDiscreteBarrierAnalytics<T: Real> {
    /// BGK-shifted effective continuous barrier $H_m = H \exp(-\beta_{\text{BGK}} \sigma \sqrt{T/m})$.
    pub bgk_shifted_effective_barrier: T,
    /// Continuous-monitoring down-and-out call value $V_{\text{DO}}(S_0, K, H)$.
    pub continuous_down_and_out_call_price: T,
    /// Broadie–Glasserman–Kou discretely monitored down-and-out call value $V_{\text{DO}}(S_0, K, H_m)$.
    pub bgk_discrete_down_and_out_call_price: T,
    /// Discrete-monitoring survival valuation premium $V_{\text{DO}}(H_m) - V_{\text{DO}}(H) > 0$.
    pub discrete_monitoring_survival_premium: T,
}

/// Evaluates the Broadie–Glasserman–Kou (1997, Theorem 1) Riemann-zeta continuity correction
/// $\beta_{\text{BGK}} = -\zeta(1/2)/\sqrt{2\pi} \approx 0.582597157939$ for a discretely monitored
/// down-and-out call option ($K \ge H$).
pub fn evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction<T: Real>(
    spec: &BroadieGlassermanKouDiscreteBarrierSpec<T>,
) -> BroadieGlassermanKouDiscreteBarrierAnalytics<T> {
    let beta_bgk = T::from_f64(0.5825971579390107);
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let m = spec.discrete_monitoring_dates_m.max_val(T::from_f64(1.0));
    let sig = spec.volatility_sigma.max_val(T::from_f64(1e-4));
    let sig2 = sig * sig;
    let sqrt_t = t.sqrt();
    let v_sqrt = sig * sqrt_t;

    let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
    let k = spec.strike_price_k.max_val(T::from_f64(1e-4));
    let h = spec.contractual_down_barrier_h.max_val(T::from_f64(1e-4));

    // BGK downward shift for a down-and-out barrier: H_m = H * exp(-beta_BGK * sigma * sqrt(T / m))
    let h_m = h * (-beta_bgk * sig * (t / m).sqrt()).exp();

    let r = spec.risk_free_rate_r;
    let q = spec.dividend_yield_q;
    let df_r = (-r * t).exp();
    let df_q = (-q * t).exp();

    // Standard Black-Scholes call C_BS(S_0, K)
    let d1 = ((s0 / k).ln() + (r - q + T::from_f64(0.5) * sig2) * t) / v_sqrt;
    let d2 = d1 - v_sqrt;
    let c_bs = s0 * df_q * norm_cdf(d1) - k * df_r * norm_cdf(d2);

    // Reflection exponent 2 * mu_drift / sigma^2 where mu_drift = r - q - 0.5 * sigma^2
    let two_mu = (T::from_f64(2.0) * (r - q)) / sig2 - T::one();

    let eval_do_at_barrier = |b: T| -> T {
        let s_refl = (b * b) / s0;
        let y1 = ((s_refl / k).ln() + (r - q + T::from_f64(0.5) * sig2) * t) / v_sqrt;
        let y2 = y1 - v_sqrt;
        let refl_weight = (two_mu * (b / s0).ln()).exp();
        let c_refl = refl_weight * (s_refl * df_q * norm_cdf(y1) - k * df_r * norm_cdf(y2));
        c_bs - c_refl
    };

    let v_cont = eval_do_at_barrier(h);
    let v_disc = eval_do_at_barrier(h_m);

    BroadieGlassermanKouDiscreteBarrierAnalytics {
        bgk_shifted_effective_barrier: h_m,
        continuous_down_and_out_call_price: v_cont,
        bgk_discrete_down_and_out_call_price: v_disc,
        discrete_monitoring_survival_premium: v_disc - v_cont,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bgk_discrete_barrier_invariants_and_ad_parity() {
        let base = BroadieGlassermanKouDiscreteBarrierSpec {
            spot_price_s0: 100.0_f64,
            strike_price_k: 100.0,
            contractual_down_barrier_h: 91.0,
            discrete_monitoring_dates_m: 52.0,
            risk_free_rate_r: 0.05,
            dividend_yield_q: 0.02,
            volatility_sigma: 0.25,
            maturity_years_t: 1.0,
        };
        let r0 = evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction(&base);
        assert!(r0.bgk_shifted_effective_barrier < base.contractual_down_barrier_h);
        assert!(r0.bgk_discrete_down_and_out_call_price > r0.continuous_down_and_out_call_price);
        assert!(r0.discrete_monitoring_survival_premium > 0.0);

        let inputs = [
            base.spot_price_s0,
            base.strike_price_k,
            base.contractual_down_barrier_h,
            base.discrete_monitoring_dates_m,
            base.risk_free_rate_r,
            base.dividend_yield_q,
            base.volatility_sigma,
            base.maturity_years_t,
        ];
        let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            dual_in[i] = Dual::variable(inputs[i], i);
        }
        let spec_ad = BroadieGlassermanKouDiscreteBarrierSpec {
            spot_price_s0: dual_in[0],
            strike_price_k: dual_in[1],
            contractual_down_barrier_h: dual_in[2],
            discrete_monitoring_dates_m: dual_in[3],
            risk_free_rate_r: dual_in[4],
            dividend_yield_q: dual_in[5],
            volatility_sigma: dual_in[6],
            maturity_years_t: dual_in[7],
        };
        let r_ad = evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction(&spec_ad);
        let eps = 1e-6;
        for i in 0..8 {
            let mut p = inputs;
            let mut m = inputs;
            p[i] += eps;
            m[i] -= eps;
            let mk = |v: [f64; 8]| BroadieGlassermanKouDiscreteBarrierSpec {
                spot_price_s0: v[0],
                strike_price_k: v[1],
                contractual_down_barrier_h: v[2],
                discrete_monitoring_dates_m: v[3],
                risk_free_rate_r: v[4],
                dividend_yield_q: v[5],
                volatility_sigma: v[6],
                maturity_years_t: v[7],
            };
            let rp = evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction(&mk(p));
            let rm = evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction(&mk(m));
            let fd = (rp.bgk_discrete_down_and_out_call_price
                - rm.bgk_discrete_down_and_out_call_price)
                / (2.0 * eps);
            assert!(
                r_ad.bgk_discrete_down_and_out_call_price.d[i].abs() > 1e-6,
                "zero derivative at {i}"
            );
            assert!((r_ad.bgk_discrete_down_and_out_call_price.d[i] - fd).abs() < 1e-4);
        }
    }
}
