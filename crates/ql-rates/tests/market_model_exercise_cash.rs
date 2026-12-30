mod common;
use common::near;
use ql_ad::{Dual2, Real};
use ql_rates::{
    ForwardDynamics, ForwardScheme, ForwardStep, MarketExerciseKind as K, MarketExerciseRight as R,
    MarketExerciseSwap as S, MarketExerciseTerms as T, MarketModelError as E, MarketModelPath,
};

const TIMES: [f64; 5] = [0.35, 0.85, 1.10, 1.90, 2.4];
const F: [f64; 4] = [-0.006, 0.032, 0.011, 0.036];
fn terms<A: Real>(kind: K, pay_fixed: bool, strike: A) -> T<A> {
    T {
        kind,
        pay_fixed,
        notional: A::one(),
        strike,
        first_reset: 0,
    }
}
fn fixed_path(b: [usize; 4], right: usize, optional: bool) -> [f64; 4] {
    let taus: Vec<_> = TIMES.windows(2).map(|p| p[1] - p[0]).collect();
    let mut path = MarketModelPath::new(&TIMES, &taus, &F, 0.983).unwrap();
    let rs: Vec<_> = (0..4)
        .map(|i| R {
            notice: i,
            effective: i,
            fee: 0.,
        })
        .collect();
    let books = [
        (K::Cancel, true),
        (K::Cancel, false),
        (K::EnterPhysical, true),
        (K::EnterCash, true),
    ]
    .map(|(k, s)| S::new(terms(k, s, 0.018), &taus, &taus, &rs).unwrap());
    let mut cash = books.each_ref().map(S::cash_state);
    for h in 0..4 {
        let dt = TIMES[h] - if h == 0 { 0. } else { TIMES[h - 1] };
        let root: Vec<_> = (0..4)
            .flat_map(|i| {
                if i < h {
                    [0., 0.]
                } else {
                    [
                        dt.sqrt() * 0.01 * (1 + i % 3) as f64,
                        dt.sqrt() * if i % 2 == 1 { 0.013 } else { -0.012 },
                    ]
                }
            })
            .collect();
        let step = ForwardStep::new(&taus, ForwardDynamics::Normal, 2, &root, h, b[h]).unwrap();
        let z = 0.68 * (((h * 3) % 7) as f64 - 2.);
        path.advance(
            TIMES[h],
            &step,
            &[z, z - 0.61],
            ForwardScheme::PredictorCorrector,
        )
        .unwrap();
        let stop = h == right && (!optional || books[2].reward(&path, h).unwrap() > 0.);
        for (i, c) in cash.iter_mut().enumerate() {
            c.step(&path, h, i != 0 && stop).unwrap();
        }
    }
    cash.map(|x| x.pv())
}

#[test]
fn source_fixed_shocks_separate_physical_cash_and_before_coupon_cancellation() {
    // Payer-never, callable receiver, entered payer, exercise cash, pinned
    // QuantLib b6efb790 NormalFwdRatePc + AccountingEngine at the third reset.
    for (b, expected) in [
        (
            [4, 4, 4, 4],
            [
                0.01850523006342683,
                0.01052756804319256,
                0.029032798106619392,
                0.03241059211497258,
            ],
        ),
        (
            [0, 1, 2, 3],
            [
                0.018805122412526742,
                0.01053547314297704,
                0.029340595555503782,
                0.03254177531945266,
            ],
        ),
        (
            [3, 1, 4, 3],
            [
                0.01895228237960242,
                0.01052698577551941,
                0.02947926815512183,
                0.03275552091369756,
            ],
        ),
    ] {
        let v = fixed_path(b, 2, false);
        for (p, q) in v.into_iter().zip(expected) {
            near(p, q, 5e-16);
        }
        near(v[1], v[2] - v[0], 5e-16);
        let never = fixed_path(b, usize::MAX, false);
        near(never[1], -v[0], 5e-16);
        assert_eq!((never[2], never[3]), (0., 0.));
        let forced = fixed_path(b, 0, false);
        let voluntary = fixed_path(b, 0, true);
        near(forced[2], v[0], 5e-16);
        assert_eq!((forced[1], forced[3]), (0., 0.));
        assert_eq!(voluntary, never);
    }
}

#[test]
fn advance_notice_fees_and_unequal_accruals_do_not_cancel_pre_effective_cash() {
    let t = [0., 0.4, 1., 1.4];
    let f = [0.08, 0.015, -0.002];
    let tau = [0.38, 0.55, 0.44];
    let full = [0.44, 0.56, 0.40];
    let fix = [0.39, 0.53, 0.45];
    let strike = 0.022;
    let fee = 0.19;
    let rights = [
        R {
            notice: 0,
            effective: 2,
            fee,
        },
        R {
            notice: 1,
            effective: 2,
            fee: 0.,
        },
    ];
    let q = T {
        notional: 100.,
        ..terms(K::Cancel, true, strike)
    };
    let swap = S::new(q, &fix, &full, &rights).unwrap();
    let mut cash = swap.cash_state();
    let mut p = 1.;
    let discounted: [_; 3] = std::array::from_fn(|i| {
        p /= 1. + tau[i] * f[i];
        100. * (f[i] * full[i] - strike * fix[i]) * p
    });
    let mut path = MarketModelPath::new(&t, &tau, &f, 1.).unwrap();
    near(swap.base_pv(&path).unwrap(), discounted.iter().sum(), 2e-15);
    near(
        swap.exercise_pv(&path, 0).unwrap(),
        -discounted[2] - fee,
        2e-15,
    );
    assert_eq!(cash.step(&path, 1, false), Err(E::Index));
    assert_eq!(cash.election(), None);
    near(
        cash.step(&path, 0, true).unwrap(),
        discounted[0] - fee,
        2e-15,
    );
    for i in [1, 2] {
        let step = ForwardStep::new(&tau, ForwardDynamics::Normal, 1, &[0.; 3], i, 3).unwrap();
        path.advance(t[i], &step, &[0.], ForwardScheme::Euler)
            .unwrap();
        if i == 1 {
            let before = cash.pv();
            assert_eq!(cash.step(&path, 1, true), Err(E::Index));
            assert_eq!(cash.pv(), before);
        }
        near(
            cash.step(&path, i, false).unwrap(),
            if i == 1 { discounted[1] } else { 0. },
            3e-15,
        );
    }
    near(cash.pv(), discounted[0] + discounted[1] - fee, 4e-15);
}

#[test]
fn known_fixings_under_ad_and_cash_exercise_boundaries() {
    type A = Dual2<1>;
    let f = [A::variable(0.125, 0)];
    let an = [0.5];
    let t = [0., 1.];
    let p = MarketModelPath::new(&t, &an, &f, A::one()).unwrap();
    let rights = [R {
        notice: 0,
        effective: 0,
        fee: A::zero(),
    }];
    let ph = S::new(
        terms(K::EnterPhysical, true, A::from_value(0.125)),
        &an,
        &an,
        &rights,
    )
    .unwrap();
    let mark = ph.exercise_pv(&p, 0).unwrap();
    near(mark.d1[0], 0.5 / 1.0625, 1e-14);
    assert_eq!(ph.reward(&p, 0).unwrap_err(), E::UndefinedRisk);
    let cash = S::new(
        terms(K::EnterCash, true, A::from_value(0.125)),
        &an,
        &an,
        &rights,
    )
    .unwrap();
    let mut state = cash.cash_state();
    assert_eq!(state.step(&p, 0, true).unwrap_err(), E::UndefinedRisk);
    assert_eq!(state.election(), None);
    assert_eq!(state.step(&p, 0, false).unwrap().val, 0.);
    // A positive fee makes an at-the-money cash option worthless throughout
    // a neighborhood: the optional reward is smooth even though the forced
    // cash settlement itself still has its intrinsic-value kink.
    let paid_fee = S::new(
        terms(K::EnterCash, true, A::from_value(0.125)),
        &an,
        &an,
        &[R {
            notice: 0,
            effective: 0,
            fee: A::from_value(0.01),
        }],
    )
    .unwrap();
    let w = paid_fee.reward(&p, 0).unwrap();
    assert_eq!((w.val, w.d1, w.d2), (0., [0.], [[0.]]));
    assert_eq!(paid_fee.exercise_pv(&p, 0).unwrap_err(), E::UndefinedRisk);
    let invalid = [R {
        notice: 1,
        effective: 0,
        fee: A::zero(),
    }];
    assert_eq!(
        S::new(terms(K::Cancel, false, A::zero()), &an, &an, &invalid).unwrap_err(),
        E::Index
    );
}

#[test]
fn cancelling_coupons_keep_their_sign_risk_and_payment_clock() {
    type A = Dual2<1>;
    let t = [0., 0.5, 1., 1.5];
    let tau = [0.5; 3];
    let path = MarketModelPath::new(&t, &tau, &[A::zero(); 3], A::one()).unwrap();
    let coupons = [
        A::from_value(-0.01),
        A::variable(-0.02, 0),
        A::from_value(0.03),
    ]
    .map(|fixed_rate| ql_rates::ExerciseSwapCoupon {
        notional: A::one(),
        fixed_rate,
        fixed_accrual: 0.5,
        floating_accrual: 0.5,
    });
    let rights = [R {
        notice: 0,
        effective: 0,
        fee: A::zero(),
    }];
    // The exact binary64 quotes satisfy (.01 + .02 - .03)/2 = 2^-60.
    let expected = 2f64.powi(-60);
    for kind in [K::EnterCash, K::EnterPhysical, K::Cancel] {
        let swap = S::from_coupons(kind, true, 0, coupons.to_vec(), &rights).unwrap();
        let signed = if kind == K::Cancel {
            swap.base_pv(&path)
        } else {
            swap.reward(&path, 0)
        }
        .unwrap();
        assert_eq!(
            (signed.val, signed.d1, signed.d2),
            (expected, [-0.5], [[0.]])
        );
        if kind == K::Cancel {
            assert_eq!(swap.exercise_pv(&path, 0).unwrap().val, -expected);
        }
        for invalid in [
            [0., 0.5, 0.5, 1.],
            [0., 2., 1., 1.5],
            [-1., 0., 1., 2.],
            [0., 0.5, 1., f64::NAN],
        ] {
            assert_eq!(swap.validate_dates(&invalid), Err(E::Domain));
        }
    }
}

#[test]
fn a_small_fee_survives_later_offsetting_delivery_cash() {
    let t = [0., 0.5, 1.];
    let tau = [0.5; 2];
    let mut path = MarketModelPath::new(&t, &tau, &[0.; 2], 1.).unwrap();
    let fee = 2f64.powi(-61);
    let coupons = [-0.25, 0.25].map(|fixed_rate| ql_rates::ExerciseSwapCoupon {
        notional: 1.,
        fixed_rate,
        fixed_accrual: 0.5,
        floating_accrual: 0.5,
    });
    let swap = S::from_coupons(
        K::EnterPhysical,
        true,
        0,
        coupons.to_vec(),
        &[R {
            notice: 0,
            effective: 0,
            fee,
        }],
    )
    .unwrap();
    assert_eq!(swap.exercise_pv(&path, 0).unwrap(), -fee);
    let mut state = swap.cash_state();
    state.step(&path, 0, true).unwrap();
    let step = ForwardStep::new(&tau, ForwardDynamics::Normal, 1, &[0.; 2], 1, 2).unwrap();
    path.advance(t[1], &step, &[0.], ForwardScheme::Euler)
        .unwrap();
    state.step(&path, 1, false).unwrap();
    assert_eq!(state.pv(), -fee);
}

#[test]
fn discounting_can_keep_large_swap_and_optionlet_cash_representable() {
    use ql_rates::{ForwardCoupon, ForwardCouponKind, TenorPayment};
    type A = Dual2<1>;
    let path = MarketModelPath::new(&[0., 1.], &[1.], &[A::variable(2., 0)], A::one()).unwrap();
    let n = 1e308;
    for pay in [true, false] {
        let q = T {
            notional: A::from_value(n),
            ..terms(K::Cancel, pay, A::zero())
        };
        let swap = S::new(q, &[1.], &[1.], &[]).unwrap();
        let sign = if pay { 1. } else { -1. };
        let coupon = ForwardCoupon {
            fixing: 0,
            payment: TenorPayment::Bond(1),
            kind: ForwardCouponKind::Caplet,
            face: A::from_value(n * sign),
            accrual: 1.,
            strike: A::zero(),
        };
        // N F / (1 + F) has finite cash, slope and curvature at F=2.
        for value in [
            swap.base_pv(&path).unwrap(),
            coupon.fixing_pv(&path).unwrap(),
        ] {
            near(value.val / n, sign * 2. / 3., 1e-15);
            near(value.d1[0] / n, sign / 9., 1e-15);
            near(value.d2[0][0] / n, -sign * 2. / 27., 1e-15);
        }
        let floor = ForwardCoupon {
            kind: ForwardCouponKind::Floorlet,
            strike: A::from_value(4.),
            ..coupon
        };
        let value = floor.fixing_pv(&path).unwrap();
        near(value.val / n, sign * 2. / 3., 1e-15);
        near(value.d1[0] / n, -sign * 5. / 9., 1e-15);
    }
}
