use ql_ad::{Real, TapeScope, TapeVar};
use ql_rates::*;
fn book(k: f64) -> MarketCouponBook<f64> {
    MarketCouponBook::new(vec![
        ForwardCoupon {
            fixing: 1,
            payment: TenorPayment::Bond(2),
            accrual: 0.51,
            face: -2.3,
            strike: 0.06,
            kind: ForwardCouponKind::Floorlet,
        },
        ForwardCoupon {
            fixing: 0,
            payment: TenorPayment::LogDiscount(0.7),
            accrual: 0.43,
            face: 2.1,
            strike: k,
            kind: ForwardCouponKind::Forward,
        },
    ])
    .unwrap()
}
#[derive(Clone, Copy)]
struct Input {
    f: [f64; 2],
    d: f64,
    load: [[f64; 4]; 2],
    shift: [[f64; 2]; 2],
}
fn run(mode: usize, x: Input, adj: bool) -> (f64, Option<MarketPathAdjoint>) {
    let t = [0.35, 0.8, 1.3];
    let tau = [0.43, 0.51];
    let g = TenorEvolutionGrid::new(&t, &t[..2]).unwrap();
    let mut fs = vec![];
    let mut ss = vec![];
    for i in 0..2 {
        let b = if mode == 0 { [1, 2][i] } else { 2 };
        fs.push(
            ForwardStep::new(
                &tau,
                ForwardDynamics::DisplacedLognormal(x.shift[i].to_vec()),
                2,
                &x.load[i],
                i,
                b,
            )
            .unwrap(),
        );
        ss.push(
            SwapRateStep::constant_maturity(&tau, &x.shift[i], 2, &x.load[i], i, b, 2).unwrap(),
        );
    }
    let fw = g.clone().bind(fs).unwrap();
    let sw = g.bind_swap_rates(ss).unwrap();
    let model = match mode {
        0 => MarketModelDriver::Forward(&fw, ForwardScheme::PredictorCorrector),
        1 => MarketModelDriver::Terminal(&fw, TerminalForwardScheme::IterativeBalland),
        2 => MarketModelDriver::SwapRate(&sw, ForwardScheme::PredictorCorrector),
        _ => unreachable!(),
    };
    let p = MarketModelPath::new(&t, &tau, &x.f, x.d).unwrap();
    let z = [vec![-0.41, 0.27], vec![0.12, 0.63]];
    let deal = book(0.025);
    let v = deal.path_values(&p, model, &z).unwrap().iter().sum::<f64>();
    (v, adj.then(|| deal.path_adjoint(&p, model, &z).unwrap()))
}
#[test]
fn one_reverse_sweep_matches_common_shock_bumps_in_the_supplied_factor_basis() {
    let x = Input {
        f: [-0.007, 0.026],
        d: 0.985,
        load: [[0.14, -0.05, 0.27, 0.16], [0., 0., -0.13, 0.19]],
        shift: [[0.041, 0.028], [0.044, 0.023]],
    };
    for mode in 0..3 {
        let (v, a) = run(mode, x, true);
        let a = a.unwrap();
        assert!((v - a.price).abs() < 2e-15);
        assert!((a.coupon_pvs.iter().sum::<f64>() - v).abs() < 2e-15);
        for lane in 0..15 {
            let h = 2e-6;
            let bump = |mut y: Input, dx| {
                match lane {
                    0..=1 => y.f[lane] += dx,
                    2 => y.d += dx,
                    3..=10 => y.load[(lane - 3) / 4][(lane - 3) % 4] += dx,
                    _ => y.shift[(lane - 11) / 2][(lane - 11) % 2] += dx,
                };
                run(mode, y, false).0
            };
            let fd = (bump(x, h) - bump(x, -h)) / (2. * h);
            let d = match lane {
                0..=1 => a.forwards[lane],
                2 => a.initial_discount.unwrap(),
                3..=10 => a.steps[(lane - 3) / 4].factor_root[(lane - 3) % 4],
                _ => a.steps[(lane - 11) / 2].displacements.as_ref().unwrap()[(lane - 11) % 2],
            };
            assert!((d - fd).abs() < 5e-9, "{mode} {lane}: {d} vs {fd}");
        }
    }
}
#[test]
fn zero_reset_discount_is_not_an_independent_tape_input_and_nested_error_restores_tape() {
    let t = [0., 0.4, 1.];
    let tau = [0.4, 0.6];
    let p = MarketModelPath::new(&t, &tau, &[0.01, 0.03], 1.).unwrap();
    let ev = TenorEvolutionGrid::new(&t, &[0.4])
        .unwrap()
        .bind(vec![
            ForwardStep::new(&tau, ForwardDynamics::Normal, 1, &[0., 0.02], 1, 2).unwrap(),
        ])
        .unwrap();
    let model = MarketModelDriver::Forward(&ev, ForwardScheme::Euler);
    let opt = |k| {
        MarketCouponBook::new(vec![ForwardCoupon {
            fixing: 0,
            payment: TenorPayment::Bond(1),
            kind: ForwardCouponKind::Caplet,
            face: 1.,
            accrual: 0.4,
            strike: k,
        }])
        .unwrap()
    };
    let g = TapeScope::guard();
    let input = TapeScope::with_active(|a| a.input(2.));
    assert!(matches!(
        opt(0.01).path_adjoint(&p, model, &[]),
        Err(MarketModelError::UndefinedRisk)
    ));
    let out = opt(0.02).path_adjoint(&p, model, &[]).unwrap();
    assert_eq!(out.initial_discount, None);
    assert_eq!(out.forwards, vec![0.; 2]);
    assert_eq!(out.steps[0].displacements, None);
    let val = input * input + TapeVar::one();
    assert_eq!(g.stop().unwrap().gradient_from(val).gradient(input), 4.);
}

#[test]
fn signed_coupon_exposure_is_retained_with_zero_or_nonzero_net_cash() {
    type J = ql_ad::Dual<1>;
    let t = [0., 0.5, 1.];
    let tau = [0.5; 2];
    let grid = TenorEvolutionGrid::new(&t, &[0.5]).unwrap();
    let m = grid
        .clone()
        .bind(vec![
            ForwardStep::new(&tau, ForwardDynamics::Normal, 1, &[0.; 2], 1, 2).unwrap(),
        ])
        .unwrap();
    let active = grid
        .bind(vec![
            ForwardStep::new(&tau, ForwardDynamics::Normal, 1, &[J::zero(); 2], 1, 2).unwrap(),
        ])
        .unwrap();
    fn book<T: Real>(tiny: f64, last: f64) -> MarketCouponBook<T> {
        MarketCouponBook::new(
            [(1., 0.), (tiny, 0.), (-1., last)]
                .map(|(face, strike)| ForwardCoupon {
                    fixing: 0,
                    payment: TenorPayment::AtNotice,
                    face: T::from_f64(face),
                    accrual: 1.,
                    strike: T::from_f64(strike),
                    kind: ForwardCouponKind::Forward,
                })
                .to_vec(),
        )
        .unwrap()
    }
    let tiny = 2f64.powi(-60);
    for (forward, last, price) in [(0., 0., 0.), (0.125, 0., 0.125 * tiny), (0.125, 0.25, 0.25)] {
        // F + tiny*F - (F-last) has the same slope for all three choices.
        let path = MarketModelPath::new(&t, &tau, &[forward, 0.], 1.).unwrap();
        let adj = book(tiny, last)
            .path_adjoint(
                &path,
                MarketModelDriver::Forward(&m, ForwardScheme::Euler),
                &[],
            )
            .unwrap();
        assert_eq!(adj.price, price);
        assert_eq!(adj.forwards, [tiny, 0.]);
        let path = MarketModelPath::new(&t, &tau, &[J::variable(forward, 0), J::zero()], J::one())
            .unwrap();
        let result = book(tiny, last)
            .price_with_risk(
                &path,
                MarketModelDriver::Forward(&active, ForwardScheme::Euler),
                2,
                7,
            )
            .unwrap()
            .total;
        assert_eq!(result.price.mean, price);
        assert_eq!(result.directions[0].mean, tiny);
        assert_eq!(result.directions[0].standard_error, 0.);
    }
}

#[test]
fn positive_coupon_faces_can_offset_through_discounting() {
    let t = [0., 1., 2.];
    let tau = [1.; 2];
    let grid = TenorEvolutionGrid::new(&t, &[1.]).unwrap();
    let m = grid
        .bind(vec![
            ForwardStep::new(&tau, ForwardDynamics::Normal, 1, &[0.; 2], 1, 2).unwrap(),
        ])
        .unwrap();
    // At F=0 the derivative of F + tiny*F + (F+2)/(1+F) is tiny.
    // Test a small face, a short accrual and a distant payment separately.
    let tiny = 2f64.powi(-60);
    use TenorPayment::{AtNotice, Bond};
    for (face, accrual, payment, next) in [
        (tiny, 1., AtNotice, 0.),
        (1., tiny, AtNotice, 0.),
        (1., 1., Bond(2), 1. / tiny),
    ] {
        let initial = MarketModelPath::new(&t, &tau, &[0., next], 1.).unwrap();
        let mut coupons = [
            (1., 1., 0., AtNotice),
            (face, accrual, 0., payment),
            (1., 1., -2., Bond(1)),
        ]
        .map(|(face, accrual, strike, payment)| ForwardCoupon {
            fixing: 0,
            payment,
            face,
            strike,
            accrual,
            kind: ForwardCouponKind::Forward,
        });
        for _ in 0..3 {
            let risk = MarketCouponBook::new(coupons.to_vec())
                .unwrap()
                .path_adjoint(
                    &initial,
                    MarketModelDriver::Forward(&m, ForwardScheme::Euler),
                    &[],
                )
                .unwrap();
            assert_eq!(risk.price, 2.);
            assert_eq!(risk.forwards, [tiny, 0.]);
            coupons.rotate_left(1);
        }
    }
}
