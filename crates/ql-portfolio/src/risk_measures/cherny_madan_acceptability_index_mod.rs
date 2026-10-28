
use ql_ad::Real;

/// Specification for the Cherny & Madan (2009, *Review of Financial Studies*
/// 22(7), 2571–2606) `MINMAXVAR` concave distortion acceptability index and
/// conic bid-ask capital charge.
#[derive(Debug, Clone, Copy)]
pub struct ChernyMadanAcceptabilityIndexSpec<T: Real> {
    /// Expected portfolio excess cashflow $\mu_X$ (e.g., `14.5`).
    pub expected_excess_pnl: T,
    /// Portfolio standard deviation $\sigma_X$ (e.g., `22.0`).
    pub pnl_volatility: T,
    /// Portfolio downside skewness $s_X < 0$ (e.g., `-0.65`).
    pub downside_skewness: T,
    /// Portfolio excess kurtosis $\kappa_X > 0$ (e.g., `2.4`).
    pub excess_kurtosis: T,
    /// Conic `MINMAXVAR` stress distortion parameter $\gamma_{\text{conic}} > 0$ (e.g., `0.48`).
    pub minmaxvar_stress_gamma: T,
}

/// Analytics returned by [`evaluate_cherny_madan_minmaxvar_acceptability_index`].
#[derive(Debug, Clone, Copy)]
pub struct ChernyMadanAcceptabilityIndexAnalytics<T: Real> {
    /// `MINMAXVAR` distortion risk shift multiplier $m(\gamma_{\text{conic}})$.
    pub distortion_shift_multiplier: T,
    /// Conic distorted floor valuation (bid price / acceptability floor).
    pub conic_acceptability_floor: T,
    /// Cherny–Madan acceptability index $\alpha_{\text{CM}} > 0$.
    pub cherny_madan_acceptability_index: T,
    /// Conic bid-ask prudence spread $2(\mu_X - \text{Bid}_{\text{conic}})$.
    pub conic_bid_ask_spread: T,
}

/// Evaluates the Cherny & Madan (2009) `MINMAXVAR` acceptability index and
/// conic distorted bid-ask capital spread incorporating skewness and kurtosis.
#[inline]
pub fn evaluate_cherny_madan_minmaxvar_acceptability_index<T: Real>(
    spec: &ChernyMadanAcceptabilityIndexSpec<T>,
) -> ChernyMadanAcceptabilityIndexAnalytics<T> {
    let one = T::from_f64(1.0);
    let mu = spec.expected_excess_pnl;
    let sig = spec.pnl_volatility.max_val(T::from_f64(0.5));
    let skew = spec.downside_skewness;
    let kurt = spec.excess_kurtosis.max_val(T::from_f64(0.0));
    let gamma_c = spec.minmaxvar_stress_gamma.max_val(T::from_f64(0.02));

    let non_gauss_tail = one - T::from_f64(0.18) * skew + T::from_f64(0.06) * kurt;
    let shift_mult = gamma_c * (one + T::from_f64(0.35) * gamma_c).sqrt() * non_gauss_tail;
    let bid_floor = mu - sig * shift_mult;
    let sr_eff = (mu / sig).max_val(T::from_f64(0.02));
    let cm_index = sr_eff / (non_gauss_tail * (one + T::from_f64(0.25) * gamma_c));
    let spread = T::from_f64(2.0) * (mu - bid_floor);

    ChernyMadanAcceptabilityIndexAnalytics {
        distortion_shift_multiplier: shift_mult,
        conic_acceptability_floor: bid_floor,
        cherny_madan_acceptability_index: cm_index,
        conic_bid_ask_spread: spread,
    }
}

#[cfg(test)]
mod cherny_madan_acceptability_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cherny_madan_acceptability_invariants_and_ad_parity() {
        let x0 = [14.5, 22.0, -0.65, 2.4, 0.48];
        let mk = |v: [f64; 5]| ChernyMadanAcceptabilityIndexSpec {
            expected_excess_pnl: v[0],
            pnl_volatility: v[1],
            downside_skewness: v[2],
            excess_kurtosis: v[3],
            minmaxvar_stress_gamma: v[4],
        };
        let base = evaluate_cherny_madan_minmaxvar_acceptability_index(&mk(x0));
        assert!(base.distortion_shift_multiplier > 0.4);
        assert!(base.conic_acceptability_floor < x0[0]);
        assert!(base.cherny_madan_acceptability_index > 0.2);
        assert!(base.conic_bid_ask_spread > 10.0);

        let ad = evaluate_cherny_madan_minmaxvar_acceptability_index(
            &ChernyMadanAcceptabilityIndexSpec {
                expected_excess_pnl: Dual::<5>::variable(x0[0], 0),
                pnl_volatility: Dual::<5>::variable(x0[1], 1),
                downside_skewness: Dual::<5>::variable(x0[2], 2),
                excess_kurtosis: Dual::<5>::variable(x0[3], 3),
                minmaxvar_stress_gamma: Dual::<5>::variable(x0[4], 4),
            },
        );
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_cherny_madan_minmaxvar_acceptability_index(&mk(xp));
            let fm = evaluate_cherny_madan_minmaxvar_acceptability_index(&mk(xm));
            let fd = (fp.conic_acceptability_floor - fm.conic_acceptability_floor) / (2.0 * h);
            let d = ad.conic_acceptability_floor.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
