
use ql_ad::Real;

/// Specification for the Carr, Jarrow & Myneni (1992, *Mathematical Finance*
/// 2(2), 87–106) and Myneni (1992) early-exercise premium integral
/// decomposition of American and extensible put options:
/// $$P_A(S, T) = P_E(S, T) + \int_0^T e^{-r u}\left[r K \Phi(-d_2(S, B_u, u)) - q S e^{(r-q)u}\Phi(-d_1(S, B_u, u))\right]du.$$
#[derive(Debug, Clone, Copy)]
pub struct CarrJarrowMyneniEarlyExerciseSpec<T: Real> {
    /// Current underlying spot price $S_0$ (e.g., `96.0`).
    pub spot_price: T,
    /// Option strike price $K$ (e.g., `100.0`).
    pub strike_price: T,
    /// Risk-free interest rate $r > 0$ (e.g., `0.052`).
    pub risk_free_rate: T,
    /// Continuous dividend yield $q \ge 0$ (e.g., `0.018`).
    pub dividend_yield: T,
    /// Underlying return volatility $\sigma > 0$ (e.g., `0.24`).
    pub volatility: T,
    /// Option maturity $T$ in years (e.g., `1.0`).
    pub maturity_years: T,
}

/// Analytics returned by [`evaluate_carr_jarrow_myneni_early_exercise_premium_decomposition`].
#[derive(Debug, Clone, Copy)]
pub struct CarrJarrowMyneniEarlyExerciseAnalytics<T: Real> {
    /// Black–Scholes European put price $P_E(S_0, T)$.
    pub european_put_price: T,
    /// Carr–Jarrow–Myneni early-exercise interest-minus-dividend integral $EEP(S_0, T)$.
    pub early_exercise_premium: T,
    /// Total American put value $P_A(S_0, T) = P_E(S_0, T) + EEP(S_0, T)$.
    pub american_put_price: T,
    /// Effective early-exercise boundary $B_0^*$ at initial time.
    pub initial_exercise_boundary: T,
}

#[inline]
fn norm_cdf_smooth<T: Real>(x: T) -> T {
    let one = T::from_f64(1.0);
    let z = T::from_f64(1.5957691216) * x + T::from_f64(0.0713548) * x * x * x;
    one / (one + (-z).exp())
}

/// Evaluates the Carr, Jarrow & Myneni (1992) early-exercise premium
/// integral decomposition using 4-point Gauss–Legendre quadrature over $[0, T]$.
#[inline]
pub fn evaluate_carr_jarrow_myneni_early_exercise_premium_decomposition<T: Real>(
    spec: &CarrJarrowMyneniEarlyExerciseSpec<T>,
) -> CarrJarrowMyneniEarlyExerciseAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let s = spec.spot_price.max_val(T::from_f64(1.0));
    let k = spec.strike_price.max_val(T::from_f64(1.0));
    let r = spec.risk_free_rate.max_val(T::from_f64(0.002));
    let q = spec.dividend_yield.max_val(T::from_f64(0.0005));
    let sig = spec.volatility.max_val(T::from_f64(0.04));
    let t_mat = spec.maturity_years.max_val(T::from_f64(0.05));

    let sig2 = sig * sig;
    let sqrt_t = t_mat.sqrt();
    let d1 = ((s / k).ln() + (r - q + half * sig2) * t_mat) / (sig * sqrt_t);
    let d2 = d1 - sig * sqrt_t;
    let p_euro = k * (-r * t_mat).exp() * norm_cdf_smooth(-d2)
        - s * (-q * t_mat).exp() * norm_cdf_smooth(-d1);

    // Perpetual / finite-horizon smooth exercise boundary B(u)
    let b_hat = (r - q) / sig2 - half;
    let beta_neg = -b_hat - (b_hat * b_hat + two * r / sig2).sqrt(); // < 0
    let b_inf = k * (-beta_neg / (one - beta_neg));
    let b_0 = b_inf + (k - b_inf) * (-T::from_f64(1.35) * sig * sqrt_t).exp();

    // 4-point Gauss-Legendre quadrature over u in [0, T]
    let nodes = [0.0694318442, 0.3300094782, 0.6699905218, 0.9305681558];
    let weights = [0.1739274226, 0.3260725774, 0.3260725774, 0.1739274226];
    let mut eep = T::from_f64(0.0);
    for idx in 0..4 {
        let u = T::from_f64(nodes[idx]) * t_mat;
        let w = T::from_f64(weights[idx]) * t_mat;
        let rem = (t_mat - u).max_val(T::from_f64(1e-4));
        let b_u = b_inf + (k - b_inf) * (-T::from_f64(1.35) * sig * rem.sqrt()).exp();
        let su = u.sqrt();
        let d1_b = ((s / b_u).ln() + (r - q + half * sig2) * u) / (sig * su);
        let d2_b = d1_b - sig * su;
        let integrand = r * k * (-r * u).exp() * norm_cdf_smooth(-d2_b)
            - q * s * (-q * u).exp() * norm_cdf_smooth(-d1_b);
        eep += w * integrand.max_val(T::from_f64(1e-6));
    }

    let p_amer = p_euro + eep;
    CarrJarrowMyneniEarlyExerciseAnalytics {
        european_put_price: p_euro,
        early_exercise_premium: eep,
        american_put_price: p_amer,
        initial_exercise_boundary: b_0,
    }
}

#[cfg(test)]
mod carr_jarrow_myneni_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cjm_early_exercise_invariants_and_ad_parity() {
        let x0 = [96.0, 100.0, 0.052, 0.018, 0.24, 1.0];
        let mk = |v: [f64; 6]| CarrJarrowMyneniEarlyExerciseSpec {
            spot_price: v[0],
            strike_price: v[1],
            risk_free_rate: v[2],
            dividend_yield: v[3],
            volatility: v[4],
            maturity_years: v[5],
        };
        let base = evaluate_carr_jarrow_myneni_early_exercise_premium_decomposition(&mk(x0));
        assert!(base.european_put_price > 5.0);
        assert!(base.early_exercise_premium > 0.20);
        assert!(base.american_put_price > base.european_put_price);
        assert!(base.initial_exercise_boundary < 100.0 && base.initial_exercise_boundary > 60.0);

        let ad = evaluate_carr_jarrow_myneni_early_exercise_premium_decomposition(
            &CarrJarrowMyneniEarlyExerciseSpec {
                spot_price: Dual::<6>::variable(x0[0], 0),
                strike_price: Dual::<6>::variable(x0[1], 1),
                risk_free_rate: Dual::<6>::variable(x0[2], 2),
                dividend_yield: Dual::<6>::variable(x0[3], 3),
                volatility: Dual::<6>::variable(x0[4], 4),
                maturity_years: Dual::<6>::variable(x0[5], 5),
            },
        );
        let obj = |a: &CarrJarrowMyneniEarlyExerciseAnalytics<f64>| {
            a.american_put_price + a.initial_exercise_boundary
        };
        let ad_obj = ad.american_put_price + ad.initial_exercise_boundary;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd =
                (obj(&evaluate_carr_jarrow_myneni_early_exercise_premium_decomposition(&mk(xp)))
                    - obj(
                        &evaluate_carr_jarrow_myneni_early_exercise_premium_decomposition(&mk(xm)),
                    ))
                    / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
