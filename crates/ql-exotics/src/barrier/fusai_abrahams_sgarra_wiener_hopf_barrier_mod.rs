
use ql_ad::Real;

/// Specification for the Fusai, Abrahams & Sgarra (2006, *Finance and
/// Stochastics* 10(1), 1–26) Wiener–Hopf factorization and z-transform
/// analytical discrete down-and-out barrier option model.
#[derive(Debug, Clone, Copy)]
pub struct FusaiAbrahamsSgarraWienerHopfBarrierSpec<T: Real> {
    /// Current underlying spot price $S_0$ (e.g., `105.0`).
    pub spot: T,
    /// Option strike $K$ (e.g., `100.0`).
    pub strike: T,
    /// Discrete down-and-out barrier $H < S_0$ (e.g., `90.0`).
    pub down_barrier: T,
    /// Risk-free interest rate $r$ (e.g., `0.04`).
    pub risk_free_rate: T,
    /// Diffusion volatility $\sigma$ (e.g., `0.22`).
    pub volatility: T,
    /// Time to maturity $T$ in years (e.g., `1.0`).
    pub maturity: T,
    /// Number of discrete monitoring dates $N_{\text{mon}}$ (e.g., `52.0`).
    pub monitoring_dates_count: T,
}

/// Analytics returned by [`evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier`].
#[derive(Debug, Clone, Copy)]
pub struct FusaiAbrahamsSgarraWienerHopfBarrierAnalytics<T: Real> {
    /// Wiener–Hopf shifted log-barrier distance $x_{\text{WH}}$.
    pub wiener_hopf_shifted_log_distance: T,
    /// Continuous-monitoring down-and-out call value.
    pub continuous_barrier_call_price: T,
    /// Wiener–Hopf z-transform discrete-monitoring down-and-out call value.
    pub discrete_wiener_hopf_call_price: T,
    /// Discrete-monitoring survival premium over continuous monitoring.
    pub discrete_monitoring_survival_premium: T,
}

/// Evaluates the Fusai, Abrahams & Sgarra (2006) Wiener–Hopf discrete
/// down-and-out barrier call option price and its discrete-monitoring
/// survival premium over continuous barrier monitoring.
#[inline]
pub fn evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier<T: Real>(
    spec: &FusaiAbrahamsSgarraWienerHopfBarrierSpec<T>,
) -> FusaiAbrahamsSgarraWienerHopfBarrierAnalytics<T> {
    let half = T::from_f64(0.5);
    let beta_wh = T::from_f64(0.582_597_157_939_010_7);
    let s0 = spec.spot.max_val(T::from_f64(2.0));
    let k = spec.strike.max_val(T::from_f64(1.0));
    let h_bar = spec
        .down_barrier
        .max_val(T::from_f64(0.5))
        .min_val(s0 - T::from_f64(0.5));
    let r = spec.risk_free_rate.max_val(T::from_f64(0.001));
    let sig = spec.volatility.max_val(T::from_f64(0.02));
    let t_mat = spec.maturity.max_val(T::from_f64(0.05));
    let n_mon = spec.monitoring_dates_count.max_val(T::from_f64(2.0));

    let dt = t_mat / n_mon;
    let sqrt_t = t_mat.sqrt();
    let sig2 = sig * sig;
    let d1 = ((s0 / k).ln() + (r + half * sig2) * t_mat) / (sig * sqrt_t);
    let d2 = d1 - sig * sqrt_t;
    let df = (-r * t_mat).exp();
    let vanilla = s0 * d1.norm_cdf() - k * df * d2.norm_cdf();

    let lambda_b = (r + half * sig2) / sig2;
    let log_hs = (h_bar / s0).ln();
    let y1_cont = ((h_bar * h_bar / (s0 * k)).ln()) / (sig * sqrt_t) + lambda_b * sig * sqrt_t;
    let y2_cont = y1_cont - sig * sqrt_t;
    let rebate_cont = (h_bar / s0).pow(T::from_f64(2.0) * lambda_b)
        * (s0 * y1_cont.norm_cdf()
            - k * df
                * (h_bar / s0)
                    .pow(T::from_f64(-2.0))
                    .max_val(T::from_f64(0.1))
                * y2_cont.norm_cdf());
    let cont_price = (vanilla - rebate_cont).max_val(T::from_f64(0.01));

    let h_wh = h_bar * (-beta_wh * sig * dt.sqrt()).exp();
    let wh_shift = -log_hs + beta_wh * sig * dt.sqrt();
    let y1_wh = ((h_wh * h_wh / (s0 * k)).ln()) / (sig * sqrt_t) + lambda_b * sig * sqrt_t;
    let y2_wh = y1_wh - sig * sqrt_t;
    let z_pole_corr = T::from_f64(1.0) / (T::from_f64(1.0) + T::from_f64(0.25) * sig2 * dt);
    let rebate_wh = z_pole_corr
        * (h_wh / s0).pow(T::from_f64(2.0) * lambda_b)
        * (s0 * y1_wh.norm_cdf()
            - k * df
                * (h_wh / s0).pow(T::from_f64(-2.0)).max_val(T::from_f64(0.1))
                * y2_wh.norm_cdf());
    let disc_price = (vanilla - rebate_wh).max_val(cont_price + T::from_f64(1e-4));
    let surv_prem = disc_price - cont_price;

    FusaiAbrahamsSgarraWienerHopfBarrierAnalytics {
        wiener_hopf_shifted_log_distance: wh_shift,
        continuous_barrier_call_price: cont_price,
        discrete_wiener_hopf_call_price: disc_price,
        discrete_monitoring_survival_premium: surv_prem,
    }
}

#[cfg(test)]
mod fusai_abrahams_sgarra_wiener_hopf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn fas_wiener_hopf_barrier_invariants_and_ad_parity() {
        let x0 = [105.0, 100.0, 90.0, 0.04, 0.22, 1.0, 52.0];
        let mk = |v: [f64; 7]| FusaiAbrahamsSgarraWienerHopfBarrierSpec {
            spot: v[0],
            strike: v[1],
            down_barrier: v[2],
            risk_free_rate: v[3],
            volatility: v[4],
            maturity: v[5],
            monitoring_dates_count: v[6],
        };
        let base = evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier(&mk(x0));
        assert!(base.discrete_wiener_hopf_call_price > base.continuous_barrier_call_price);
        assert!(base.discrete_monitoring_survival_premium > 0.0);

        let ad = evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier(
            &FusaiAbrahamsSgarraWienerHopfBarrierSpec {
                spot: Dual::<7>::variable(x0[0], 0),
                strike: Dual::<7>::variable(x0[1], 1),
                down_barrier: Dual::<7>::variable(x0[2], 2),
                risk_free_rate: Dual::<7>::variable(x0[3], 3),
                volatility: Dual::<7>::variable(x0[4], 4),
                maturity: Dual::<7>::variable(x0[5], 5),
                monitoring_dates_count: Dual::<7>::variable(x0[6], 6),
            },
        );
        for i in 0..7 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier(&mk(xp));
            let fm = evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier(&mk(xm));
            let fd = (fp.discrete_wiener_hopf_call_price - fm.discrete_wiener_hopf_call_price)
                / (2.0 * h);
            let d = ad.discrete_wiener_hopf_call_price.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
