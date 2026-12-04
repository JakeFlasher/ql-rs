use ql_ad::{Dual2, Real};
use ql_rates::{
    ForwardDynamics::Normal, ForwardScheme::PredictorCorrector, ForwardStep, MarketModelPath,
    SwapRateStep,
};

#[test]
fn deferred_observed_coupons_match_fixed_draw_swap_market_model() {
    // Changing numeraires and two-period swaps, on the same path as the
    // QuantLib constant-maturity evolver. The deal pays its past fixings at T4.
    let times = [0.25, 0.75, 1., 1.75, 2.];
    let taus = [0.5, 0.25, 0.75, 0.25];
    let shifts = [0.035, 0.04, 0.027, 0.02];
    let initial = [-0.0075, 0.021, 0.039, -0.00225];
    let expected = [
        -0.0069866816824861455,
        -0.026288309748186873,
        -0.015310185239177118,
        -0.017442971809420987,
    ];
    let mut p = MarketModelPath::new(&times, &taus, &initial, 0.993).unwrap();
    let mut observed = Vec::new();
    for (h, bond) in [2, 3, 2, 4].into_iter().enumerate() {
        let root: [f64; 8] = std::array::from_fn(|r| {
            let (i, j) = (r / 2, r % 2);
            if i < h {
                0.0
            } else {
                (((3 * i + 5 * j + h) % 9) as f64 - 3.) * 0.057
            }
        });
        let z = [0, 1].map(|j| (((7 * h + 3 * j) % 11) as f64 - 4.) * 0.32);
        let step = SwapRateStep::constant_maturity(&taus, &shifts, 2, &root, h, bond, 2).unwrap();
        if h == 0 {
            assert!(
                p.advance_coterminal(times[h], &step, &z, PredictorCorrector)
                    .is_err()
            );
            assert_eq!(p.forwards(), initial);
        }
        p.advance_swap_rates(times[h], &step, &z, PredictorCorrector)
            .unwrap();
        assert_eq!(&p.forwards()[..h], &observed);
        observed.push(p.forwards()[h]);
        let cash = observed
            .iter()
            .zip(taus)
            .map(|(&f, t)| t * (f - 0.012))
            .sum::<f64>();
        assert!((p.cashflow_pv(4, cash).unwrap() - expected[h]).abs() < 1e-15);
    }
}

#[test]
fn simple_interest_bond_is_a_linear_claim_before_and_after_reset() {
    let t = [0.25, 0.75, 1.25];
    let tau = [0.45, 0.52];
    let mut p = MarketModelPath::new(&t, &tau, &[-0.022, 0.07], 0.985).unwrap();
    let init = 0.4 * 0.985 + 0.6;
    assert!((p.simple_interest_cashflow_pv_at(0.10, 1.).unwrap() - init).abs() < 2e-16);
    assert_eq!(p.simple_interest_cashflow_pv_at(0., 2.).unwrap(), 2.);
    let s = ForwardStep::new(&tau, Normal, 1, &[0.025, -0.04], 0, 2).unwrap();
    p.advance(t[0], &s, &[-0.4], PredictorCorrector).unwrap();
    let p0 = p.cashflow_pv(0, 1.).unwrap();
    let p1 = p.cashflow_pv(1, 1.).unwrap();
    assert!(
        (p.simple_interest_cashflow_pv_at(0.45, 1.).unwrap() - (0.60 * p0 + 0.40 * p1)).abs()
            < 3e-16
    );
    let known = p.forwards()[0];
    let s = ForwardStep::new(&tau, Normal, 1, &[0., 0.07], 1, 2).unwrap();
    p.advance(0.4, &s, &[0.5], PredictorCorrector).unwrap();
    // The lower bond has matured. The simple-interest short bond in units
    // of T1 is still known, while log-discount interpolation has no bracket.
    assert_eq!(p.forwards()[0], known);
    assert!(p.cashflow_pv_at(0.45, 1.).is_err());
    let future = p.simple_interest_cashflow_pv_at(0.45, 1.).unwrap();
    assert!((future / p.cashflow_pv(1, 1.).unwrap() - (1. + 0.60 * tau[0] * known)).abs() < 4e-16);
    for bad in [0.39, 1.26, f64::NAN] {
        assert!(p.simple_interest_cashflow_pv_at(bad, 1.).is_err());
    }
    assert_eq!(
        p.simple_interest_cashflow_pv_at(t[1], -2.).unwrap(),
        p.cashflow_pv(1, -2.).unwrap()
    );
}

#[test]
fn affine_short_bond_retains_tiny_positive_gross_and_risk_at_lower_node() {
    type J = Dual2<1>;
    let t = [0.25, 1.75];
    let mut p = MarketModelPath::new(&t, &[3.0], &[J::zero()], J::one()).unwrap();
    let s = ForwardStep::new(&[3.0], Normal, 1, &[J::variable(1.0 / 3., 0)], 0, 1).unwrap();
    p.advance(t[0], &s, &[-1.], PredictorCorrector).unwrap();
    let u = t[0].next_up();
    let a = (u - t[0]) / (t[1] - t[0]);
    let g = (-1.0_f64 / 3.).mul_add(3., 1.);
    let pv = p.simple_interest_cashflow_pv_at(u, J::one()).unwrap();
    assert_eq!(pv.val, a + (1. - a) * g);
    assert!((pv.d1[0] + 3. * (1. - a)).abs() < 1e-15);
    assert_eq!(pv.d2[0][0], 0.);
}

#[test]
fn short_bond_is_a_martingale_in_payment_bond_units() {
    // At the reset the in-period bond depends on the realized LIBOR. Integrate
    // under its own payment measure, where that shifted LIBOR is lognormal.
    let times = [0.6, 1.4];
    let tau = [0.75];
    let f = [0.11];
    let step = ForwardStep::new(
        &tau,
        ql_rates::ForwardDynamics::DisplacedLognormal(vec![0.04]),
        1,
        &[0.65],
        0,
        1,
    )
    .unwrap();
    let expected = MarketModelPath::new(&times, &tau, &f, 0.98)
        .unwrap()
        .simple_interest_cashflow_pv_at(0.9, 1.)
        .unwrap();
    let mean = ql_math::gauss_kronrod_integrate(
        |z| {
            let mut p = MarketModelPath::new(&times, &tau, &f, 0.98).unwrap();
            p.advance(times[0], &step, &[z], PredictorCorrector)
                .unwrap();
            p.simple_interest_cashflow_pv_at(0.9, 1.).unwrap() * z.norm_pdf()
        },
        -12.,
        12.,
        1e-14,
        2048,
    )
    .unwrap();
    assert!((mean - expected).abs() < 2e-15);
}
