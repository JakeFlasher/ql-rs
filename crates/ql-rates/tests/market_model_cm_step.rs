mod common;
use common::near;
use ql_ad::Dual2;
use ql_rates::{
    CoterminalStep,
    ForwardDynamics::DisplacedLognormal,
    ForwardScheme::{Euler, PredictorCorrector},
    ForwardStep, MarketModelError, SwapRateStep,
};

#[test]
fn signed_factor_drifts_match_finite_swap_cashflow_derivatives() {
    let taus = [0.35, 0.65, 0.51, 0.23, 0.8];
    let swaps = [-0.016, 0.033, 0.007, -0.01, 0.024];
    let shifts = [0.06, 0.045, 0.03, 0.04, 0.05];
    let root = [
        0.17, -0.11, 0.08, 0.23, -0.3, 0.12, -0.16, -0.22, 0.26, 0.09,
    ];
    let n = swaps.len();
    let k = 2;
    for span in [2, 3] {
        for alive in 0..n {
            for b in alive..=n {
                let step =
                    SwapRateStep::constant_maturity(&taus, &shifts, k, &root, alive, b, span)
                        .unwrap();
                let dr = step.drifts(&swaps).unwrap();
                for i in alive..n {
                    let mut expected = 0.0;
                    for j in 0..k {
                        let log_measure = |h: f64| {
                            let mut bonds = vec![1.0; n + 1];
                            let mut ann = vec![0.0; n];
                            for s in (alive..n).rev() {
                                let end = (s + span).min(n);
                                ann[s] = (s..end).map(|p| taus[p] * bonds[p + 1]).sum();
                                let bumped =
                                    swaps[s] + h * (swaps[s] + shifts[s]) * root[s * k + j];
                                bonds[s] = bonds[end] + bumped * ann[s];
                            }
                            (bonds[b] / ann[i]).ln()
                        };
                        expected +=
                            root[i * k + j] * (log_measure(1e-4) - log_measure(-1e-4)) / 2e-4;
                    }
                    near(dr[i], expected, 9e-12);
                }
            }
        }
    }
}

#[test]
fn single_coupon_equals_forward_model_and_unbounded_span_is_coterminal() {
    let t = [0.34, 0.5, 0.71, 0.45];
    let d = [0.04, 0.08, 0.06, 0.03];
    let f = [-0.012, 0.024, 0.038, -0.002];
    let r = [0.14, 0.09, 0.07, -0.19, -0.2, -0.12, -0.15, 0.065];
    let z = [-0.8, 0.3];
    for alive in 0..4 {
        for b in alive..=4 {
            let swap = SwapRateStep::constant_maturity(&t, &d, 2, &r, alive, b, 1).unwrap();
            let forward =
                ForwardStep::new(&t, DisplacedLognormal(d.to_vec()), 2, &r, alive, b).unwrap();
            if b > alive {
                assert_eq!(swap.drifts(&f).unwrap()[b - 1], 0.0);
            }
            let ct = CoterminalStep::new(&t, &d, 2, &r, alive, b).unwrap();
            let huge =
                SwapRateStep::constant_maturity(&t, &d, 2, &r, alive, b, usize::MAX).unwrap();
            for scheme in [Euler, PredictorCorrector] {
                let fs = forward.advance(&f, &z, scheme).unwrap();
                let ss = swap.advance(&f, &z, scheme).unwrap();
                assert_eq!(ss[..alive], f[..alive]);
                for i in alive..4 {
                    near(ss[i], fs[i], 2e-15);
                }
                assert_eq!(ct.advance(&f, &z, scheme), huge.advance(&f, &z, scheme));
            }
        }
    }
}

#[test]
fn finite_end_principal_transports_tail_factor_and_second_order_risk() {
    // Span 2, only S2 stochastic, S1=0: p0=p2+S0*(tau0+tau1*p2).
    // For the last swap its terminal annuity is constant. Its drift under p0
    // sees dp2 even at S0=0. A large omitted payment must not erase A0.
    type J = Dual2<2>;
    for (t2, f2, d2, r) in [(0.8, 0.012, 0.06, 0.14), (1e20, 0., 1e-8, 1e-12)] {
        let t = [0.25, 0.5, t2];
        let (s0, t0, t1) = (0.04, t[0], t[1]);
        let s = [J::variable(s0, 0), J::from_value(0.), J::from_value(f2)];
        let d = [J::from_value(0.06), J::from_value(0.045), J::from_value(d2)];
        let root = [J::from_value(0.), J::from_value(0.), J::variable(r, 1)];
        let step = SwapRateStep::constant_maturity(&t, &d, 1, &root, 0, 0, 2).unwrap();
        let m = step.drifts(&s).unwrap()[2];
        let p2 = 1. + t2 * f2;
        let p = p2 + s0 * (t0 + t1 * p2);
        let g = t2 * (f2 + d2);
        let value = r * r * g * (1. + s0 * t1) / p;
        near(m.val / value, 1.0, 2e-15);
        near(m.d1[0] / (-r * r * g * t0 / (p * p)), 1.0, 2e-15);
        near(m.d2[0][1] / (-2. * r * g * t0 / (p * p)), 1.0, 3e-15);
        near(m.d2[1][1] / (2. * g * (1. + s0 * t1) / p), 1.0, 2e-15);
    }
}

#[test]
fn positive_shifted_swaps_may_still_imply_a_negative_live_principal() {
    let t = [1.; 3];
    let d = [0.5, 0.05, 1.];
    let r = [1., 0., 0.];
    assert!(matches!(
        SwapRateStep::constant_maturity(&t, &d, 1, &r, 0, 3, 0),
        Err(MarketModelError::Shape)
    ));
    let step = SwapRateStep::constant_maturity(&t, &d, 1, &r, 0, 3, 2).unwrap();
    // P2=.1 and P1=1. The predicted S0 makes P0=P2+S0*(P1+P2) negative.
    for scheme in [Euler, PredictorCorrector] {
        assert_eq!(
            step.advance(&[0., 0., -0.9], &[-1.], scheme),
            Err(MarketModelError::Domain)
        );
    }
}

#[test]
fn one_period_drift_has_no_exposure_to_irrelevant_tail_rates() {
    type J = ql_ad::Dual2<1>;
    let tau = [0.5, 0.5, 3.0];
    let dis = [0.04, 0.04, 0.50].map(J::from_value);
    let forwards = [
        J::from_value(0.02),
        J::from_value(0.04),
        J::variable((-1.0_f64 / 3.0).next_up() + 1e-11, 0),
    ];
    let root = [0.2, 0.25, 1e-8].map(J::from_value);
    let cms = ql_rates::SwapRateStep::constant_maturity(&tau, &dis, 1, &root, 0, 2, 1).unwrap();
    let m = cms.drifts(&forwards).unwrap()[0];
    assert!(m.val < 0.0);
    assert_eq!((m.d1[0], m.d2[0][0]), (0.0, 0.0));
}
