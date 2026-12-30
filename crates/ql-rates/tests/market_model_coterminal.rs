mod common;
use common::near;
use ql_ad::Dual2;
use ql_rates::{
    CoterminalStep,
    ForwardDynamics::DisplacedLognormal,
    ForwardScheme::{Euler, PredictorCorrector},
    ForwardStep, MarketModelError, TenorCurve,
};

#[test]
fn swap_drifts_are_factor_derivatives_of_the_numeraire_to_annuity_ratio() {
    let taus = [0.24, 0.62, 0.31, 0.8];
    let swaps = [0.005, -0.02, 0.012, -0.0075];
    let shifts = [0.035, 0.07, 0.041, 0.04];
    let n = swaps.len();
    for k in [1, 2, 4] {
        let root: Vec<_> = (0..n * k)
            .map(|p| (((p / k * 7 + p % k * 3) % 11) as f64 - 4.0) * 0.073)
            .collect();
        for alive in 0..n {
            for b in alive..=n {
                let step = CoterminalStep::new(&taus, &shifts, k, &root, alive, b).unwrap();
                let drift = step.drifts(&swaps).unwrap();
                assert!(drift[..alive].iter().all(|&d| d == 0.0));
                for (i, &actual) in drift.iter().enumerate().skip(alive) {
                    let mut expected = 0.0;
                    for j in 0..k {
                        // Differentiate log(P_b/A_i) in the *absolute* swap-rate
                        // direction; reconstruct the entire live curve on each bump.
                        let log_ratio = |h: f64| {
                            let s: Vec<_> = (alive..n)
                                .map(|q| swaps[q] + h * (swaps[q] + shifts[q]) * root[q * k + j])
                                .collect();
                            let c = TenorCurve::from_coterminal(&taus[alive..], &s).unwrap();
                            -c.annuity(i - alive, n - alive, b - alive).unwrap().ln()
                        };
                        expected += root[i * k + j] * (log_ratio(1e-4) - log_ratio(-1e-4)) / 2e-4;
                    }
                    near(actual, expected, 8e-12);
                }
            }
        }
    }
}

#[test]
fn terminal_annuity_drift_keeps_cross_rate_and_factor_risk() {
    // At N=2, terminal-measure mu_0 = -r0 r1 tau0 tau1 (S1+d1)/A0.
    type J = Dual2<2>;
    let (a, b, f, d, t, u) = (0.23, -0.17, -0.023, 0.064, 0.45, 0.8);
    let s = [J::from_value(0.01), J::variable(f, 0)];
    let shifts = [J::from_value(0.05), J::from_value(d)];
    let step = CoterminalStep::new(
        &[t, u],
        &shifts,
        1,
        &[J::from_value(a), J::variable(b, 1)],
        0,
        2,
    )
    .unwrap();
    let m = step.drifts(&s).unwrap()[0];
    let ann = t * (1.0 + u * f) + u;
    let c = t * u;
    let w = c * (f + d) / ann;
    let dw = c * (t + u - c * d) / ann.powi(2);
    near(m.val, -a * b * w, 1e-15);
    near(m.d1[0], -a * b * dw, 1e-15);
    near(m.d1[1], -a * w, 1e-15);
    near(m.d2[0][1], -a * dw, 1e-15);
    near(m.d2[0][0], 2.0 * a * b * c * dw / ann, 1e-15);
}

#[test]
fn one_live_swap_is_one_forward_and_old_swaps_are_not_rebootstrapped() {
    let tau = [1.0, 0.68];
    let disps = [0.0, 0.07];
    let f = -0.018;
    // The historical S0 would imply a negative P0 if bootstrapped now.
    for b in [1, 2] {
        let smm = CoterminalStep::new(&tau, &disps, 1, &[-0.24, 0.14], 1, b).unwrap();
        let lmm = ForwardStep::new(
            &tau[1..],
            DisplacedLognormal(vec![disps[1]]),
            1,
            &[0.14],
            0,
            b - 1,
        )
        .unwrap();
        for scheme in [Euler, PredictorCorrector] {
            let sv = smm.advance(&[-5.0, f], &[-0.64], scheme).unwrap();
            let fv = lmm.advance(&[f], &[-0.64], scheme).unwrap();
            assert_eq!(sv[0], -5.0);
            near(sv[1], fv[0], 2e-16);
        }
    }
    let pole = -1.0 / 3.0;
    let s = [Dual2::<1>::variable(pole, 0)];
    let c = CoterminalStep::new(
        &[3.0],
        &[Dual2::from_value(1.0)],
        1,
        &[Dual2::from_value(0.0)],
        0,
        1,
    )
    .unwrap();
    assert_eq!(
        c.advance(&s, &[0.0], PredictorCorrector).unwrap()[0].into_parts(),
        s[0].into_parts()
    );
}

#[test]
fn shifted_swap_levels_alone_do_not_guarantee_positive_implied_bonds() {
    let s = CoterminalStep::new(&[1.0, 1.0], &[0.5, 0.5], 1, &[-0.4, 0.8], 0, 1).unwrap();
    let swaps = [-0.3, -0.3];
    let pred = s.advance(&swaps, &[2.0], Euler).unwrap();
    assert!(1.0 + pred[0] * (2.0 + pred[1]) > 0.0);
    // Both corrected shifts stay positive but 1 + S0*(2+S1) becomes negative.
    assert_eq!(
        s.advance(&swaps, &[2.0], PredictorCorrector),
        Err(MarketModelError::Domain)
    );
    assert_eq!(s.drifts(&[-0.45, 0.4]), Err(MarketModelError::Domain));
    assert_eq!(s.drifts(&[-0.5, -0.3]), Err(MarketModelError::Domain));
}
