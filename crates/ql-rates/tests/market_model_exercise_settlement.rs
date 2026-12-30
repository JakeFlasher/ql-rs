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

#[test]
fn delayed_cash_preserves_a_finite_payment_when_the_bond_ratio_overflows() {
    use ql_ad::{Dual, Real};
    type D = Dual<1>;
    // Each next bond is 2^52 times the previous one. The middle bond
    // keeps both individual PVs representable in the chosen numeraire.
    let times: Vec<_> = (0..=20).map(|i| i as f64 + 0.125).collect();
    let tau = [1.; 20];
    let f = -1. + 2f64.powi(-52);
    let mut path = MarketModelPath::new(
        &times,
        &tau,
        &[D::from_f64(f); 20],
        D::from_f64(f64::from_bits(1 << 14)),
    )
    .unwrap();
    let step = ForwardStep::new(&tau, ForwardDynamics::Normal, 1, &[D::zero(); 20], 0, 10).unwrap();
    path.advance(times[0], &step, &[0.], ForwardScheme::Euler)
        .unwrap();
    let trade = |small: f64, last: f64, fee: f64| {
        let coupons = [small, last].map(|notional| ExerciseSwapCoupon {
            notional: D::from_f64(notional),
            fixed_rate: D::variable(f - 1., 0),
            fixed_accrual: 1.,
            floating_accrual: 1.,
        });
        MarketExerciseSwap::from_coupons(
            MarketExerciseKind::EnterCash,
            true,
            18,
            coupons.to_vec(),
            &[MarketExerciseRight {
                notice: 0,
                effective: 18,
                fee: D::from_f64(fee),
            }],
        )
        .unwrap()
        .with_settlements(vec![MarketExerciseSettlement {
            cash: TenorPayment::Bond(20),
            fee: TenorPayment::Bond(20),
        }])
        .unwrap()
    };
    // Mark is 2^-20. Discounting the frozen cash equivalent from bond
    // 20 multiplies by 2^1040, and a unit strike bump reverses the mark.
    let pv = trade(0., 1., 0.).exercise_pv(&path, 0).unwrap();
    assert_eq!(pv.val, 2f64.powi(1020));
    assert_eq!(pv.d, [-pv.val]);
    // The fee exactly offsets the last coupon, leaving just the preceding one.
    let swap = trade(2f64.powi(-59), 2f64.powi(-50), 2f64.powi(990));
    let residual = swap.exercise_pv(&path, 0).unwrap();
    assert_eq!(residual.val, 2f64.powi(909));
    assert_eq!(residual.d, [-2f64.powi(970)]);
    assert_eq!(
        swap.reward(&path, 0).unwrap().into_parts(),
        residual.into_parts()
    );
}
