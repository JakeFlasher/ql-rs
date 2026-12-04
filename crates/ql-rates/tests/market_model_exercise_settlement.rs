use ql_rates::*;
fn fixture(kind: MarketExerciseKind) -> MarketExerciseSwap<f64> {
    let coupons = [
        (750., 0.018, 0.42, 0.38),
        (540., 0.013, 0.26, 0.28),
        (120., 0.046, 0.55, 0.58),
    ]
    .map(
        |(notional, fixed_rate, fixed_accrual, floating_accrual)| ExerciseSwapCoupon {
            notional,
            fixed_rate,
            fixed_accrual,
            floating_accrual,
        },
    );
    MarketExerciseSwap::from_coupons(
        kind,
        true,
        0,
        coupons.to_vec(),
        &[MarketExerciseRight {
            notice: 1,
            effective: 2,
            fee: 0.07,
        }],
    )
    .unwrap()
    .with_settlements(vec![MarketExerciseSettlement {
        cash: if kind == MarketExerciseKind::EnterCash {
            ExercisePayment::LogDiscount(1.05)
        } else {
            ExercisePayment::AtNotice
        },
        fee: ExercisePayment::SimpleInterest(1.22),
    }])
    .unwrap()
}
#[test]
fn forward_effective_swap_and_election_fee_have_separate_entitlements() {
    let t = [0.35, 0.8, 1.1, 1.6];
    let accrual = [0.47, 0.31, 0.54];
    let f = [-0.032, 0.026, 0.073];
    let mut df = [0.98_f64; 4];
    for i in 0..3 {
        df[i + 1] = df[i] / (1. + f[i] * accrual[i]);
    }
    let period = [
        750. * (0.38 * f[0] - 0.42 * 0.018) * df[1],
        540. * (0.28 * f[1] - 0.26 * 0.013) * df[2],
        120. * (0.58 * f[2] - 0.55 * 0.046) * df[3],
    ];
    let cpp = period[2] / df[1] * ((1. / 6.) * df[1].ln() + (5. / 6.) * df[2].ln()).exp();
    let fee = 0.07 * (0.76 * df[2] + 0.24 * df[3]);
    for (kind, want_mark, want_cash) in [
        (MarketExerciseKind::EnterCash, cpp - fee, cpp - fee),
        (
            MarketExerciseKind::EnterPhysical,
            period[2] - fee,
            period[2] - fee,
        ),
        (
            MarketExerciseKind::Cancel,
            -period[2] - fee,
            period[0] + period[1] - fee,
        ),
    ] {
        let trade = fixture(kind);
        let mut state = trade.cash_state();
        let mut path = MarketModelPath::new(&t, &accrual, &f, df[0]).unwrap();
        let base = trade.base_pv(&path).unwrap();
        assert!(
            (base
                - if kind == MarketExerciseKind::Cancel {
                    period.iter().sum::<f64>()
                } else {
                    0.
                })
            .abs()
                < 4e-15
        );
        for h in 0..3 {
            let step = ForwardStep::new(
                &accrual,
                ForwardDynamics::Normal,
                1,
                &[0.; 3],
                h,
                [2, 1, 3][h],
            )
            .unwrap();
            path.advance(t[h], &step, &[0.], ForwardScheme::Euler)
                .unwrap();
            if h == 1 {
                assert!((trade.exercise_pv(&path, 0).unwrap() - want_mark).abs() < 4e-15);
            }
            state.step(&path, h, h == 1).unwrap();
        }
        assert!((state.pv() - want_cash).abs() < 4e-15);
    }
}
#[test]
fn invalid_payment_time_is_not_priced_on_an_earlier_or_extrapolated_bond() {
    let cash = fixture(MarketExerciseKind::EnterCash);
    for early_or_late in [0.79, 1.61] {
        let tr = cash
            .clone()
            .with_settlements(vec![MarketExerciseSettlement {
                cash: ExercisePayment::SimpleInterest(early_or_late),
                fee: ExercisePayment::AtNotice,
            }])
            .unwrap();
        assert!(tr.validate_dates(&[0.35, 0.8, 1.1, 1.6]).is_err());
    }
    assert!(cash.with_settlements(vec![]).is_err());
    assert!(
        fixture(MarketExerciseKind::Cancel)
            .with_settlements(vec![MarketExerciseSettlement {
                cash: ExercisePayment::LogDiscount(1.),
                fee: ExercisePayment::AtNotice
            }])
            .is_err()
    );
}
