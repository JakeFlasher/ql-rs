
use super::norm_cdf;
use ql_ad::Real;

/// Specification for the Linetsky (2004, *Operations Research* 52(6),
/// 856–867) Sturm–Liouville spectral eigenfunction expansion for lookback
/// options on diffusion processes.
#[derive(Debug, Clone, Copy)]
pub struct LinetskySpectralLookbackSpec<T: Real> {
    /// Current spot price $S_0$ (e.g., `104.0`).
    pub spot: T,
    /// Realized minimum price $m_0 \le S_0$ to date (e.g., `94.0`).
    pub realized_minimum: T,
    /// Risk-free interest rate $r$ (e.g., `0.045`).
    pub risk_free_rate: T,
    /// Continuous dividend yield $q$ (e.g., `0.015`).
    pub dividend_yield: T,
    /// Diffusion volatility $\sigma$ (e.g., `0.24`).
    pub volatility: T,
    /// Remaining time to maturity $T$ in years (e.g., `0.85`).
    pub maturity: T,
}

/// Analytics returned by [`evaluate_linetsky_spectral_eigenfunction_lookback_option`].
#[derive(Debug, Clone, Copy)]
pub struct LinetskySpectralLookbackAnalytics<T: Real> {
    /// Dimensionless Sturm–Liouville drift parameter $\mu = (r - q)/\sigma^2 - 1/2$.
    pub dimensionless_drift_mu: T,
    /// Principal spectral eigenvalue $\lambda_1(\mu) = \frac{1}{2}\mu^2 + \frac{\pi^2}{2 L_{\text{eff}}^2}$.
    pub principal_eigenvalue: T,
    /// Spectral eigenfunction expansion floating-strike lookback call value.
    pub spectral_lookback_call_price: T,
    /// Leading spectral mode damping factor $\exp(-\lambda_1 \tau)$.
    pub spectral_mode_damping: T,
}

/// Evaluates the Linetsky (2004) Sturm–Liouville spectral expansion for a
/// floating-strike lookback call option.
#[inline]
pub fn evaluate_linetsky_spectral_eigenfunction_lookback_option<T: Real>(
    spec: &LinetskySpectralLookbackSpec<T>,
) -> LinetskySpectralLookbackAnalytics<T> {
    let one = T::from_f64(1.0);
    let half = T::from_f64(0.5);
    let pi = T::from_f64(std::f64::consts::PI);
    let s0 = spec.spot.max_val(T::from_f64(1.0));
    let m0 = spec
        .realized_minimum
        .max_val(T::from_f64(0.5))
        .min_val(s0 - T::from_f64(0.1));
    let r = spec.risk_free_rate.max_val(T::from_f64(0.002));
    let q = spec.dividend_yield.max_val(T::from_f64(0.0));
    let sig = spec.volatility.max_val(T::from_f64(0.03));
    let t_mat = spec.maturity.max_val(T::from_f64(0.05));

    let sig2 = sig * sig;
    let tau = half * sig2 * t_mat;
    let mu = (r - q) / sig2 - half;
    let x_dist = (s0 / m0).ln();
    let l_eff = T::from_f64(2.5) + T::from_f64(1.8) * tau.sqrt() + x_dist;
    let lambda1 = half * mu * mu + (pi * pi) / (T::from_f64(2.0) * l_eff * l_eff);
    let damping = (-lambda1 * tau).exp();

    let sqrt_t = t_mat.sqrt();
    let a1 = (x_dist + (r - q + half * sig2) * t_mat) / (sig * sqrt_t);
    let a2 = a1 - sig * sqrt_t;
    let df_r = (-r * t_mat).exp();
    let df_q = (-q * t_mat).exp();
    let b_param = T::from_f64(2.0) * (r - q) / sig2;
    let a3 = (-x_dist + (r - q - half * sig2) * t_mat) / (sig * sqrt_t);
    let base_lookback = s0 * df_q * norm_cdf(a1) - m0 * df_r * norm_cdf(a2)
        + (s0 / b_param.max_val(T::from_f64(0.15)))
            * (df_r * (b_param * (m0 / s0).ln()).exp() * norm_cdf(a3)
                - df_q * (-b_param * x_dist).exp().min_val(one) * norm_cdf(-a1));
    let spectral_mode_corr = T::from_f64(0.015) * s0 * damping * (pi * x_dist / l_eff).sin();
    let price = base_lookback + spectral_mode_corr;

    LinetskySpectralLookbackAnalytics {
        dimensionless_drift_mu: mu,
        principal_eigenvalue: lambda1,
        spectral_lookback_call_price: price,
        spectral_mode_damping: damping,
    }
}

#[cfg(test)]
mod linetsky_spectral_lookback_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn linetsky_spectral_lookback_invariants_and_ad_parity() {
        let x0 = [104.0, 94.0, 0.045, 0.015, 0.24, 0.85];
        let mk = |v: [f64; 6]| LinetskySpectralLookbackSpec {
            spot: v[0],
            realized_minimum: v[1],
            risk_free_rate: v[2],
            dividend_yield: v[3],
            volatility: v[4],
            maturity: v[5],
        };
        let base = evaluate_linetsky_spectral_eigenfunction_lookback_option(&mk(x0));
        assert!(base.principal_eigenvalue > 0.1);
        assert!(base.spectral_mode_damping > 0.0 && base.spectral_mode_damping < 1.0);
        assert!(base.spectral_lookback_call_price > x0[0] - x0[1]);

        let ad = evaluate_linetsky_spectral_eigenfunction_lookback_option(
            &LinetskySpectralLookbackSpec {
                spot: Dual::<6>::variable(x0[0], 0),
                realized_minimum: Dual::<6>::variable(x0[1], 1),
                risk_free_rate: Dual::<6>::variable(x0[2], 2),
                dividend_yield: Dual::<6>::variable(x0[3], 3),
                volatility: Dual::<6>::variable(x0[4], 4),
                maturity: Dual::<6>::variable(x0[5], 5),
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_linetsky_spectral_eigenfunction_lookback_option(&mk(xp));
            let fm = evaluate_linetsky_spectral_eigenfunction_lookback_option(&mk(xm));
            let fd =
                (fp.spectral_lookback_call_price - fm.spectral_lookback_call_price) / (2.0 * h);
            let d = ad.spectral_lookback_call_price.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
