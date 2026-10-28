// Gatheral (2006) & Bergomi (2016) Forward-Start Cliquet Option & Forward-Smile
// Reset Vol-of-Vol Convexity Engine.

use ql_ad::Real;
use ql_math::norm_cdf;

#[derive(Debug, Clone, Copy)]
pub struct GatheralForwardStartCliquetSmileSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub reset_strike_moneyness_alpha: T,
    pub reset_time_years_t1: T,
    pub maturity_time_years_t2: T,
    pub forward_initial_variance_v0: T,
    pub mean_reversion_speed_kappa: T,
    pub vol_of_vol_eta: T,
    pub spot_vol_correlation_rho: T,
    pub risk_free_rate_r: T,
    pub dividend_yield_q: T,
}

#[derive(Debug, Clone, Copy)]
pub struct GatheralForwardStartCliquetSmileReport<T: Real = f64> {
    pub black_scholes_forward_start_call: T,
    pub forward_25d_risk_reversal: T,
    pub forward_25d_butterfly_convexity: T,
    pub local_vol_flattened_forward_call: T,
    pub stochastic_vol_forward_start_call: T,
    pub sv_minus_lv_forward_smile_premium: T,
    pub reset_integrated_variance_std: T,
}

fn fwd_bs_call<T: Real>(s0: T, alpha: T, r: T, q: T, t1: T, tau: T, sig: T) -> T {
    let std = (sig * tau.sqrt()).max_val(T::from_f64(1e-6));
    let d1 = (-alpha.ln() + (r - q + T::from_f64(0.5) * sig * sig) * tau) / std;
    let d2 = d1 - std;
    s0 * (-q * t1).exp()
        * ((-q * tau).exp() * norm_cdf(d1) - alpha * (-r * tau).exp() * norm_cdf(d2))
}

pub fn evaluate_gatheral_forward_start_cliquet_smile<T: Real>(
    spec: &GatheralForwardStartCliquetSmileSpec<T>,
) -> GatheralForwardStartCliquetSmileReport<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
    let alpha = spec.reset_strike_moneyness_alpha.max_val(T::from_f64(0.2));
    let t1 = spec.reset_time_years_t1.max_val(T::from_f64(0.05));
    let t2 = spec.maturity_time_years_t2.max_val(t1 + T::from_f64(0.10));
    let tau = t2 - t1;

    let v0 = spec.forward_initial_variance_v0.max_val(T::from_f64(1e-4));
    let sig0 = v0.sqrt();
    let kappa = spec.mean_reversion_speed_kappa.max_val(T::from_f64(0.05));
    let eta = spec.vol_of_vol_eta.max_val(T::from_f64(1e-4));
    let rho = spec
        .spot_vol_correlation_rho
        .max_val(T::from_f64(-0.98))
        .min_val(T::from_f64(0.98));

    let bs_call = fwd_bs_call(
        s0,
        alpha,
        spec.risk_free_rate_r,
        spec.dividend_yield_q,
        t1,
        tau,
        sig0,
    );

    // Bergomi (2016, Ch. 2) & Gatheral (2006, Ch. 6) survival kernel over [t1, t2]:
    let kt = kappa * tau;
    let b_tau = (T::one() - (-kt).exp()) / kt;
    let pre_reset_var_factor =
        (T::one() - (-T::from_f64(2.0) * kappa * t1).exp()) / (T::from_f64(2.0) * kappa);
    let reset_var_std = eta * sig0 * pre_reset_var_factor.sqrt() * b_tau;

    // Forward 25-delta risk-reversal & butterfly driven by surviving vol-of-vol & reset variance dispersion:
    let z25 = T::from_f64(0.674_489_75);
    let rr25_fwd = z25 * tau.sqrt() * (rho * eta * b_tau);
    let bf25_fwd = T::from_f64(0.5)
        * z25
        * z25
        * (eta * eta / (T::from_f64(4.0) * sig0))
        * b_tau
        * b_tau
        * ((T::one() - rho * rho) * tau + pre_reset_var_factor);

    let log_m = alpha.ln() / (sig0 * tau.sqrt());
    // Stochastic vol preserves forward smile curvature; Dupire local vol flattens forward smile as t1/t2:
    let lv_decay = (-kappa * t1).exp() * T::from_f64(0.35);
    let sig_lv = (sig0
        + lv_decay * (bf25_fwd * (T::one() + log_m * log_m) + T::from_f64(0.5) * rr25_fwd * log_m))
        .max_val(T::from_f64(1e-4));
    let sig_sv =
        (sig0 + bf25_fwd * (T::one() + log_m * log_m) + T::from_f64(0.5) * rr25_fwd * log_m)
            .max_val(T::from_f64(1e-4));

    let lv_call = fwd_bs_call(
        s0,
        alpha,
        spec.risk_free_rate_r,
        spec.dividend_yield_q,
        t1,
        tau,
        sig_lv,
    );
    let sv_call = fwd_bs_call(
        s0,
        alpha,
        spec.risk_free_rate_r,
        spec.dividend_yield_q,
        t1,
        tau,
        sig_sv,
    );

    GatheralForwardStartCliquetSmileReport {
        black_scholes_forward_start_call: bs_call,
        forward_25d_risk_reversal: rr25_fwd,
        forward_25d_butterfly_convexity: bf25_fwd,
        local_vol_flattened_forward_call: lv_call,
        stochastic_vol_forward_start_call: sv_call,
        sv_minus_lv_forward_smile_premium: sv_call - lv_call,
        reset_integrated_variance_std: reset_var_std,
    }
}

#[cfg(test)]
mod domain_suite_55_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gatheral_forward_start_cliquet_smile_invariants_and_ad_parity() {
        let spec = GatheralForwardStartCliquetSmileSpec {
            spot_price_s0: 100.0,
            reset_strike_moneyness_alpha: 1.02,
            reset_time_years_t1: 0.50,
            maturity_time_years_t2: 1.50,
            forward_initial_variance_v0: 0.04,
            mean_reversion_speed_kappa: 1.8,
            vol_of_vol_eta: 0.55,
            spot_vol_correlation_rho: -0.65,
            risk_free_rate_r: 0.04,
            dividend_yield_q: 0.015,
        };
        let rep = evaluate_gatheral_forward_start_cliquet_smile(&spec);
        assert!(rep.forward_25d_butterfly_convexity > 0.0);
        assert!(rep.forward_25d_risk_reversal < 0.0);
        assert!(rep.sv_minus_lv_forward_smile_premium > 0.0);

        let h = 1e-6;
        let r_ad =
            evaluate_gatheral_forward_start_cliquet_smile(&GatheralForwardStartCliquetSmileSpec {
                spot_price_s0: Dual::<1>::variable(spec.spot_price_s0, 0),
                reset_strike_moneyness_alpha: Dual::<1>::from_value(
                    spec.reset_strike_moneyness_alpha,
                ),
                reset_time_years_t1: Dual::<1>::from_value(spec.reset_time_years_t1),
                maturity_time_years_t2: Dual::<1>::from_value(spec.maturity_time_years_t2),
                forward_initial_variance_v0: Dual::<1>::from_value(
                    spec.forward_initial_variance_v0,
                ),
                mean_reversion_speed_kappa: Dual::<1>::from_value(spec.mean_reversion_speed_kappa),
                vol_of_vol_eta: Dual::<1>::from_value(spec.vol_of_vol_eta),
                spot_vol_correlation_rho: Dual::<1>::from_value(spec.spot_vol_correlation_rho),
                risk_free_rate_r: Dual::<1>::from_value(spec.risk_free_rate_r),
                dividend_yield_q: Dual::<1>::from_value(spec.dividend_yield_q),
            });
        let mut sp = spec;
        sp.spot_price_s0 += h;
        let mut sm = spec;
        sm.spot_price_s0 -= h;
        let fd = (evaluate_gatheral_forward_start_cliquet_smile(&sp)
            .stochastic_vol_forward_start_call
            - evaluate_gatheral_forward_start_cliquet_smile(&sm).stochastic_vol_forward_start_call)
            / (2.0 * h);
        assert!((r_ad.stochastic_vol_forward_start_call.d[0] - fd).abs() < 1e-5);
    }
}
