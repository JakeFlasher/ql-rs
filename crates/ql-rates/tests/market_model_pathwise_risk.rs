use ql_ad::{Dual, Real};
use ql_rates::*;
type J = Dual<3>;
fn c(x: f64) -> J {
    J::from_value(x)
}
#[test]
fn shifted_euler_caplet_differentiates_the_start_rate_and_the_actual_numeraire() {
    let t = [0.35, 0.85, 1.35];
    let tau = [0.5, 0.5];
    let f = [J::variable(0.023, 0), c(0.046)];
    let p0 = J::variable(0.943, 2);
    let model = TenorEvolutionGrid::new(&t, &[0.35])
        .unwrap()
        .bind(vec![
            ForwardStep::new(
                &tau,
                ForwardDynamics::DisplacedLognormal(vec![c(0.04), c(0.05)]),
                2,
                &[J::variable(0.07, 1), c(0.05), c(0.091), c(-0.11)],
                0,
                0,
            )
            .unwrap(),
        ])
        .unwrap();
    let p = MarketModelPath::new(&t, &tau, &f, p0).unwrap();
    let book = MarketCouponBook::new(vec![ForwardCoupon {
        fixing: 0,
        payment: TenorPayment::Bond(1),
        kind: ForwardCouponKind::Caplet,
        face: c(1.),
        accrual: 0.5,
        strike: c(0.005),
    }])
    .unwrap();
    let pv = book
        .path_values(
            &p,
            MarketModelDriver::Forward(&model, ForwardScheme::Euler),
            &[vec![-0.68, -0.87]],
        )
        .unwrap()[0];
    // One-step exact discrete law under the reset bond. The shifted growth and
    // the *initial* accrual factor both enter the chain rule.
    let evaluate = |a: f64, load: f64, p: f64| {
        let var = load * load + 0.05_f64.powi(2);
        let g = 0.5 * (a + 0.04) / (1. + 0.5 * a);
        let y = (a + 0.04) * ((g - 0.5) * var - 0.68 * load - 0.87 * 0.05).exp() - 0.04;
        p * 0.5 * (y - 0.005) / (1. + 0.5 * y)
    };
    assert!((pv.val - evaluate(0.023, 0.07, 0.943)).abs() < 3e-16);
    assert!((pv.d[0] - 0.4227703159933952).abs() < 2e-15);
    let dx = 1e-5;
    let dv = (evaluate(0.023, 0.07 + dx, 0.943) - evaluate(0.023, 0.07 - dx, 0.943)) / (2. * dx);
    assert!((pv.d[1] - dv).abs() < 2e-12);
    assert!((pv.d[2] - pv.val / 0.943).abs() < 1e-16);
}
#[test]
fn portfolio_uncertainty_uses_joint_path_totals_and_exact_own_measure_risk() {
    let t = [0.5, 1.];
    let f = J::variable(0.012, 0);
    let v = J::variable(0.18, 1);
    let d = J::variable(0.981, 2);
    let curve = MarketModelPath::new(&t, &[0.52], &[f], d).unwrap();
    let model = TenorEvolutionGrid::new(&t, &t[..1])
        .unwrap()
        .bind(vec![
            ForwardStep::new(
                &[0.52],
                ForwardDynamics::DisplacedLognormal(vec![c(0.03)]),
                1,
                &[v],
                0,
                1,
            )
            .unwrap(),
        ])
        .unwrap();
    let claim = ForwardCoupon {
        fixing: 0,
        kind: ForwardCouponKind::Caplet,
        face: c(1.),
        accrual: 0.52,
        strike: c(0.015),
        payment: TenorPayment::Bond(1),
    };
    let book = MarketCouponBook::new(vec![
        claim,
        ForwardCoupon {
            face: c(-1.),
            ..claim
        },
    ])
    .unwrap();
    let driver = MarketModelDriver::Forward(&model, ForwardScheme::Euler);
    let risk = book.price_with_risk(&curve, driver, 2048, 289).unwrap();
    let target = ql_vol::black76_price(
        f + 0.03,
        c(0.045),
        v,
        J::one(),
        d / (J::one() + f * 0.52),
        true,
    ) * 0.52;
    let a = risk.coupons[0];
    assert!((a.price.mean - target.val).abs() < 4.5 * a.price.standard_error);
    for (j, e) in a.directions.iter().enumerate() {
        assert!((e.mean - target.d[j]).abs() < 4.5 * e.standard_error);
    }
    assert_eq!(
        risk.total.price,
        MarketMcEstimate {
            mean: 0.,
            standard_error: 0.
        }
    );
    assert!(
        risk.total
            .directions
            .iter()
            .all(|e| e.mean == 0. && e.standard_error == 0.)
    );
    assert!(book.path_values(&curve, driver, &[]).is_err());
    assert!(book.price_with_risk(&curve, driver, 1, 289).is_err());
}
#[test]
fn same_day_kink_and_dead_payment_rejected() {
    let t = [0., 0.5, 1.];
    let c0 = J::variable(0.02, 0);
    let curve = MarketModelPath::new(&t, &[0.5; 2], &[c0, c(0.02)], J::one()).unwrap();
    let step =
        ForwardStep::new(&[0.5; 2], ForwardDynamics::Normal, 1, &[J::zero(); 2], 1, 2).unwrap();
    let model = TenorEvolutionGrid::new(&t, &[0.5])
        .unwrap()
        .bind(vec![step])
        .unwrap();
    let driver = MarketModelDriver::Forward(&model, ForwardScheme::Euler);
    let cp = ForwardCoupon {
        fixing: 0,
        kind: ForwardCouponKind::Floorlet,
        face: J::one(),
        accrual: 0.5,
        strike: c(0.02),
        payment: TenorPayment::SimpleInterest(0.25),
    };
    assert!(matches!(
        MarketCouponBook::new(vec![cp])
            .unwrap()
            .path_values(&curve, driver, &[]),
        Err(MarketModelError::UndefinedRisk)
    ));
    let late = ForwardCoupon {
        fixing: 1,
        payment: TenorPayment::Bond(0),
        ..cp
    };
    assert!(
        MarketCouponBook::new(vec![late])
            .unwrap()
            .path_values(&curve, driver, &[vec![0.]])
            .is_err()
    );
}

#[test]
fn an_already_fixed_coupon_needs_no_stochastic_evolution() {
    let t = [0., 1.0];
    let p = MarketModelPath::new(&t, &[0.4], &[0.02], 1.).unwrap();
    let x = ForwardCoupon {
        fixing: 0,
        payment: TenorPayment::Bond(1),
        kind: ForwardCouponKind::Forward,
        face: 2.,
        accrual: 0.4,
        strike: 0.015,
    }
    .fixing_pv(&p)
    .unwrap();
    assert!((x - 2. * 0.4 * (0.02 - 0.015) / (1. + 0.4 * 0.02)).abs() < 1e-17);
}
