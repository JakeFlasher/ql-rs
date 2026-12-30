use ql_credit::{
    DatedSpotLossPool as Pool, DatedSyntheticTranche, GaussianSpotRecovery as Model,
    ProtectionSide, SurvivalProbabilityCurve as Curve, SyntheticTrancheTerms, TrancheError,
    TrancheGrid, TrancheLossLaw, TrancheNameStatus as Status, TranchePoolName as Name,
};
use ql_curves::{FixedCouponPeriod, FlatForwardCurve, SwapValuationDates};
use ql_time::{Date, DayCounter};

fn day(t: i32) -> Date {
    Date::from_ymd(2025, 1, 2).unwrap().add_days(t)
}
fn curve(h: f64) -> Curve {
    Curve::try_new(day(0), vec![1.], vec![h]).unwrap()
}
fn alive(face: f64, r: f64, c: &Curve) -> Name<'_> {
    Name {
        original_face: face,
        recovery: r,
        status: Status::Alive {
            curve: c,
            clock: &DayCounter::Act365Fixed,
        },
    }
}
fn idio(r: f64) -> Model {
    Model::new(&[], &[], r, 1.).unwrap()
}
fn close(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() <= t, "{x:.17e} vs {y:.17e}, tolerance {t:e}");
}

#[test]
fn portfolio_applies_layer_per_joint_draw_and_dates_share_the_default_mark() {
    let c = curve(std::f64::consts::LN_2);
    let names = [alive(60., 0.5, &c), alive(40., 0.5, &c)];
    let models = [idio(0.5), idio(0.5)];
    let q = 0.6744897501960817;
    // At one year the cutoff is zero. At two years the last path
    // also defaults: the same realized recovery, not a resampled severity.
    let rows = [
        vec![-2., 1.1, 0., 0.],
        vec![2., -1., 0., -q],
        vec![-1., -1., q, 0.],
        vec![0.45, 0.58, 0., 0.],
    ];
    let pool = Pool::from_paths(day(0), &names, &models, &rows).unwrap();
    let perm: Vec<_> = rows.iter().map(|x| vec![x[1], x[0], x[3], x[2]]).collect();
    let other = Pool::from_paths(day(0), &[names[1], names[0]], &models, &perm).unwrap();
    let layers = pool.path_layer_losses(day(365), 0.25, 0.32).unwrap();
    for (&x, y) in layers.iter().zip([0.05, 0.05, 0.07, 0.]) {
        close(x, y, 1e-16);
    }
    close(
        pool.expected_layer_loss(day(365), 0.25, 0.32).unwrap(),
        0.0425,
        1e-16,
    );
    for (n, last) in [(365, 0.), (730, 0.5)] {
        let full = pool.path_losses(day(n)).unwrap();
        let perm = other.path_losses(day(n)).unwrap();
        for ((x, y), z) in full.into_iter().zip(perm).zip([0.3, 0.3, 0.35, last]) {
            close(x, z, 1e-16);
            close(x, y, 1e-16);
        }
        let split = pool.expected_layer_loss(day(n), 0., 0.3).unwrap()
            + pool.expected_layer_loss(day(n), 0.3, 1.).unwrap();
        close(
            split,
            pool.expected_layer_loss(day(n), 0., 1.).unwrap(),
            2e-16,
        );
    }
    assert_eq!(pool.path_losses(day(0)).unwrap(), [0.; 4]);
    assert_eq!(pool.path_count(), 4);
    assert_eq!(pool.survivor_indices(), &[0, 1]);
}

#[test]
fn conditional_survivor_hazard_and_tiny_live_face_are_not_filtered_out() {
    // Previous survival exp(-1000) has rounded to zero. The surviving name's
    // subsequent hazard is .04: only the first supplied shock defaults.
    let aged = Curve::try_new(day(0), vec![1., 2.], vec![1000., 0.04]).unwrap();
    let pool = Pool::from_paths(
        day(365),
        &[alive(20., 0., &aged)],
        &[idio(0.)],
        &[vec![-2., 0.], vec![-1., 0.]],
    )
    .unwrap();
    assert_eq!(pool.path_losses(day(730)).unwrap(), [1., 0.]);
    let c = curve(std::f64::consts::LN_2);
    let u = 2f64.powi(-57);
    let names = [alive(0.5, 0., &c), alive(u, 0., &c), alive(0.5, 0., &c)];
    let rows = [vec![-1., -1., 1., 0., 0., 0.]];
    let p = Pool::from_paths(day(0), &names, &[idio(0.), idio(0.), idio(0.)], &rows).unwrap();
    assert_eq!(p.path_losses(day(365)).unwrap(), [0.5]);
    assert_eq!(p.expected_layer_loss(day(365), 0.5, 0.75).unwrap(), u);
}

#[test]
fn outstanding_historical_protection_and_live_random_loss_are_separate_cash() {
    let c = curve(0.69);
    let aged = |settle| Name {
        original_face: 50.,
        recovery: 0.4,
        status: Status::Defaulted {
            event: day(-2),
            order: 0,
            settlement: day(settle),
        },
    };
    let ps = vec![FixedCouponPeriod {
        accrual_start: day(-10),
        accrual_end: day(365),
        reference_start: day(-10),
        reference_end: day(365),
        payment_date: day(365),
        fraction: 375. / 365.,
    }];
    let trade = DatedSyntheticTranche::from_periods(
        ps,
        DayCounter::Act365Fixed,
        SyntheticTrancheTerms {
            attachment: 0.1,
            detachment: 0.35,
            participation: 1.,
            side: ProtectionSide::Buyer,
            protection_start: day(-10),
            protection_end: day(365),
            running_spread: 0.,
            upfront_fraction: 0.,
            upfront_date: day(0),
            accrual_on_default: false,
        },
    )
    .unwrap();
    for (date, known) in [(-1, 0.), (10, 20.)] {
        let names = [aged(date), alive(30., 0., &c), alive(20., 1., &c)];
        let pool = Pool::from_paths(
            day(0),
            &names,
            &[idio(0.), idio(1.)],
            &[vec![-3., 0., 0., 0.]],
        )
        .unwrap();
        assert_eq!(pool.survivor_indices(), &[1, 2]);
        close(pool.history().realized_loss(day(0)).unwrap(), 0.3, 1e-16);
        let v = trade
            .price(
                pool.history(),
                &pool,
                &FlatForwardCurve::new(day(0), 0.),
                &DayCounter::Act365Fixed,
                SwapValuationDates::at(day(0)),
                TrancheGrid::default(),
            )
            .unwrap();
        close(v.known_protection_pv, known, 4e-15);
        close(v.projected_protection_pv, 5., 4e-15);
        close(v.npv, known + 5., 8e-15);
    }
    let empty = Pool::from_paths(day(0), &[aged(2)], &[], &[vec![], vec![]]).unwrap();
    assert!(empty.survivor_indices().is_empty());
    assert_eq!(empty.path_losses(day(365)).unwrap(), [0., 0.]);
    assert_eq!(
        empty.expected_layer_loss(day(-1), 0., 0.),
        Err(TrancheError::Date)
    );
}

#[test]
fn supplied_high_recovery_paths_are_not_replaced_by_the_index_mean() {
    let c = curve(std::f64::consts::LN_2);
    let m = Model::new(&[], &[], 0.999, 0.8).unwrap();
    let g = m.sample(&[], -1., 0.7).unwrap().loss_given_default();
    let p = Pool::from_paths(
        day(0),
        &[alive(100., 0.999, &c)],
        &[m],
        &[vec![-1., 0.7], vec![-1., 0.7]],
    )
    .unwrap();
    close(p.expected_layer_loss(day(365), 0., 1.).unwrap(), g, 1e-18);
    assert!(g > 0. && g < 1e-6);
    // Analytic index EL is .0005; these two deliberately biased supplied
    // paths have no such obligation. Zero/8-bit recovery would destroy both.
    assert!((g - 0.0005).abs() > 0.00049);
}

#[test]
fn philox_multifactor_paths_are_reproducible_with_honest_index_sampling_error() {
    let (a, b) = (curve(0.18), curve(0.31));
    let names = [alive(40., 0.36, &a), alive(60., 0.52, &b)];
    let models = [
        Model::new(&[0.5, -0.1], &[-0.3, 0.4], 0.36, 0.8).unwrap(),
        Model::new(&[0.2, 0.35], &[0.65, -0.2], 0.52, 0.8).unwrap(),
    ];
    let small = |seed| {
        Pool::philox(day(0), &names, &models, 32, seed)
            .unwrap()
            .path_losses(day(365))
            .unwrap()
    };
    assert_eq!(small(771), small(771));
    assert_ne!(small(771), small(772));
    let law = Pool::philox(day(0), &names, &models, 16384, 771).unwrap();
    let x = law.path_losses(day(365)).unwrap();
    assert_eq!(&x[..32], small(771));
    let m = law.expected_layer_loss(day(365), 0., 1.).unwrap();
    let n = x.len() as f64;
    let se = (x.iter().map(|z| (z - m) * (z - m)).sum::<f64>() / (n * (n - 1.))).sqrt();
    let truth = 0.4 * (-(-0.18f64).exp_m1()) * 0.64 + 0.6 * (-(-0.31f64).exp_m1()) * 0.48;
    assert!((m - truth).abs() < 5. * se && se > 0.);
}

#[test]
fn invalid_panel_shapes_factors_markets_and_ranges_are_checked() {
    let c = curve(0.1);
    let n = alive(1., 0.4, &c);
    assert!(Pool::from_paths(day(0), &[], &[], &[vec![]]).is_err());
    assert!(Pool::from_paths(day(0), &[n], &[idio(0.4)], &[]).is_err());
    for r in [vec![0.], vec![0., f64::NAN], vec![0., 0., 0.]] {
        assert!(Pool::from_paths(day(0), &[n], &[idio(0.4)], &[r]).is_err());
    }
    assert_eq!(
        Pool::philox(day(0), &[n], &[idio(0.5)], 1, 2).unwrap_err(),
        TrancheError::InconsistentLoss
    );
    assert_eq!(
        Pool::philox(
            day(0),
            &[n, n],
            &[idio(0.4), Model::new(&[0.], &[0.], 0.4, 1.).unwrap()],
            1,
            0
        )
        .unwrap_err(),
        TrancheError::Shape
    );
    assert_eq!(
        Pool::philox(day(0), &[n, n], &[idio(0.4), idio(0.4)], usize::MAX, 0).unwrap_err(),
        TrancheError::Numerical
    );
    let p = Pool::philox(day(0), &[n], &[idio(0.4)], 1, 0).unwrap();
    assert_eq!(
        p.expected_layer_loss(day(50), 0.2, 0.1),
        Err(TrancheError::Domain)
    );
    assert_eq!(p.path_losses(day(-1)), Err(TrancheError::Date));
}

#[test]
fn forward_hazard_hits_do_not_round_through_a_unit_or_subnormal_probability() {
    let hits = |h: f64, ys: &[f64]| {
        let c = curve(h);
        let n = [alive(1., 0., &c)];
        let rows: Vec<_> = ys.iter().map(|&y| vec![y, 0.]).collect();
        Pool::from_paths(day(0), &n, &[idio(0.)], &rows)
            .unwrap()
            .path_losses(day(365))
            .unwrap()
    };
    // H*(9) = -log Φ(-9) = 43.6281491133321, although PD(H=40) rounds to one.
    for (h, hit) in [(35., 0.), (40., 0.), (43., 0.), (44., 1.), (50., 1.)] {
        assert_eq!(hits(h, &[9.]), [hit]);
    }
    // Both H=1500 and Φ(-60) round their ordinary survival probabilities
    // through zero; E*(50) < 1500 < E*(60).
    assert_eq!(hits(1500., &[50., 60.]), [1., 0.]);
    assert_eq!(hits(1e308, &[1e154, 1.5e154, 1e308]), [1., 0., 0.]);
    // Φ(-38.47) < 2^-1074 < Φ(-38.46). An exogenous finite normal, even at
    // the smallest end of its numeric range, never defaults on a zero clock.
    assert_eq!(
        hits(f64::from_bits(1), &[-1e308, -38.47, -38.46, 0.]),
        [1., 1., 0., 0.]
    );
    assert_eq!(hits(0., &[-1e308, -40., 0., 40.]), [0.; 4]);
}

#[test]
fn sampled_recovery_pays_premium_even_when_unit_loss_rounds_to_one() {
    let c = curve(1000.);
    let m = idio(0.5);
    let recovery = m.sample(&[], 0., -9.).unwrap().recovery();
    let pool = Pool::from_paths(day(0), &[alive(1e20, 0.5, &c)], &[m], &[vec![0., -9.]]).unwrap();
    let (loss, balance) = pool
        .expected_layer_loss_and_balance(day(365), 0., 1.)
        .unwrap();
    assert_eq!(loss, 1.);
    assert_eq!(balance, recovery);
    let a = 1f64.next_down();
    assert_eq!(
        pool.expected_layer_loss_and_balance(day(365), a, 1.)
            .unwrap(),
        ((1. - a) - recovery, recovery)
    );

    let p = FixedCouponPeriod {
        accrual_start: day(0),
        accrual_end: day(365),
        reference_start: day(0),
        reference_end: day(365),
        payment_date: day(365),
        fraction: 1.,
    };
    let deal = DatedSyntheticTranche::from_periods(
        vec![p],
        DayCounter::Act365Fixed,
        SyntheticTrancheTerms {
            attachment: 0.,
            detachment: 1.,
            participation: 1.,
            side: ProtectionSide::Buyer,
            protection_start: day(0),
            protection_end: day(365),
            running_spread: 0.01,
            upfront_fraction: 0.,
            upfront_date: day(0),
            accrual_on_default: false,
        },
    )
    .unwrap();
    let v = deal
        .price(
            pool.history(),
            &pool,
            &FlatForwardCurve::new(day(0), 0.),
            &DayCounter::Act365Fixed,
            SwapValuationDates::at(day(0)),
            TrancheGrid::default(),
        )
        .unwrap();
    close(v.scheduled_annuity, 1e20 * recovery, 2e-14);
}

#[test]
fn sampled_full_balance_uses_the_recovery_side_of_the_draw() {
    let c = curve(1000.);
    let m = idio(0.5);
    let r = m.sample(&[], 0., -8.).unwrap().recovery();
    let pool = Pool::from_paths(day(0), &[alive(1e20, 0.5, &c)], &[m], &[vec![0., -8.]]).unwrap();
    let (_, b) = pool
        .expected_layer_loss_and_balance(day(365), 0., 1.)
        .unwrap();
    assert_eq!(b, r);
}
