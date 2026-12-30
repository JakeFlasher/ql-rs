use ql_ad::{Dual, Dual2, Real};
use ql_credit::{DatedEtlSurface, EtlPillar, TrancheError, TrancheLossLaw};
use ql_time::Date;

fn day(n: i32) -> Date {
    Date::from_days(n)
}
fn row<T: Real>(n: i32, ks: &[f64], bs: &[T], m: T) -> EtlPillar<T> {
    EtlPillar {
        date: day(n),
        detachments: ks.to_vec(),
        base_losses: bs.to_vec(),
        index_loss: m,
    }
}
fn near(x: f64, y: f64, eps: f64) {
    assert!((x - y).abs() <= eps, "{x:.17e} vs {y:.17e} (tol {eps:e})");
}

#[test]
fn coupled_mixture_matches_pillars_and_loss_clock_not_interpolated_correlation() {
    // TARGET 1/3/5Y pillars from the 2 Apr 2024 reference; one shared regime
    // and uniform U. L = .6 p(t) deterministically or .6 times 1{U<p(t)}.
    let p = |n: i32| -(-0.035 * f64::from(n) / 365.).exp_m1();
    let mean = |n| 0.6 * p(n);
    let equity = |n, k: f64| 0.64 * k.min(mean(n)) + 0.36 * p(n) * k.min(0.6);
    let ks = [0.02, 0.06, 0.12, 0.30];
    let pillars: Vec<_> = [365, 1095, 1827]
        .map(|n| row(n, &ks, &ks.map(|k| equity(n, k)), mean(n)))
        .into();
    let t = 365 + 122; // 2 Aug 2025
    let dates_only = DatedEtlSurface::new(day(0), 0.6, pillars.clone(), &[]).unwrap();
    let law = DatedEtlSurface::new(day(0), 0.6, pillars, &[(day(t), mean(t))]).unwrap();
    for n in [365, 1095, 1827] {
        for k in ks.into_iter().chain([0., 0.6, 1.]) {
            near(
                law.expected_layer_loss(day(n), 0., k).unwrap(),
                equity(n, k),
                2e-17,
            );
        }
    }
    assert_eq!(law.reference_date(), day(0));
    assert_eq!(law.expected_layer_loss(day(0), 0., 1.).unwrap(), 0.);
    assert_eq!(law.expected_layer_loss(day(t), 0., 0.6).unwrap(), mean(t));
    near(
        law.expected_layer_loss(day(t), 0., 0.04).unwrap(),
        0.015817005343704744,
        3e-17,
    );
    assert!(
        (law.index_loss(day(t)).unwrap() - dates_only.index_loss(day(t)).unwrap()).abs() > 5e-5
    );
    // The corresponding bilinear-rho + Gaussian LHP gives -0.0000783070.
    assert!(law.expected_layer_loss(day(365), 0.058, 0.060).unwrap() > 0.);
    let mut previous = 0.;
    for n in (0..=1827).step_by(7) {
        let v = law.expected_layer_loss(day(n), 0.058, 0.060).unwrap();
        assert!(v >= previous && v <= 0.002);
        previous = v;
    }
}

#[test]
fn increasing_equities_do_not_certify_an_increasing_tranche_loss() {
    // QuantLib GaussianLHPFlatBCLM, hazard .035, LGD .6. Changing rho
    // from .81 to .10 increases *every* equity but reduces the 12-30% layer.
    let ks = [0.02, 0.06, 0.12, 0.30];
    let y1 = [
        0.003522215982041894,
        0.007514468722279777,
        0.011421011577058972,
        0.01764120390061776,
    ];
    let y3 = [
        0.019607683175059017,
        0.04649843457408584,
        0.058133002047583544,
        0.05980484946986931,
    ];
    assert!(y1.iter().zip(y3).all(|(&x, y)| x < y));
    let p1 = row(365, &ks, &y1, 0.020636750245460113);
    let p3 = row(1095, &ks, &y3, 0.05980528644824063);
    for p in [&p1, &p3] {
        DatedEtlSurface::new(day(0), 0.6, vec![p.clone()], &[]).unwrap();
    }
    assert!(y3[3] - y3[2] < y1[3] - y1[2]);
    assert_eq!(
        DatedEtlSurface::new(day(0), 0.6, vec![p1, p3], &[]).unwrap_err(),
        TrancheError::InconsistentLoss
    );
    // Different private knots. Only on (.06,.075) do later tails fall.
    let a = row(10, &[0.075], &[0.45 * 0.075], 0.45 * 0.075 + 0.13 * 0.925);
    let b = row(20, &[0.06, 0.15], &[0.042, 0.0735], 0.2435);
    assert_eq!(
        DatedEtlSurface::new(day(0), 1., vec![a, b], &[]).unwrap_err(),
        TrancheError::InconsistentLoss
    );
}

#[test]
fn senior_loss_survives_subtraction_of_rounded_equity_prices() {
    let m = 0.1 + 0.875 * 1e-14;
    let s = DatedEtlSurface::new(day(0), 1., vec![row(10, &[0.125], &[0.1], m)], &[]).unwrap();
    let a = 0.25_f64;
    let d = a.next_up();
    assert_eq!(
        s.expected_layer_loss(day(10), 0., d),
        s.expected_layer_loss(day(10), 0., a)
    );
    let expected = (d - a) * ((m - 0.1) / 0.875);
    assert!(expected > 0.);
    assert_eq!(s.expected_layer_loss(day(10), a, d).unwrap(), expected);
    assert_eq!(s.expected_layer_loss(day(5), a, d).unwrap(), expected / 2.);
}

#[test]
fn flat_index_means_imply_identical_marginals_including_zero_support() {
    let b1 = row(10, &[0.25], &[0.125], 0.1875);
    let b2 = row(30, &[0.125, 0.25], &[0.0625, 0.125], 0.1875);
    let s = DatedEtlSurface::new(
        day(0),
        0.5,
        vec![b1.clone(), b2.clone()],
        &[(day(13), 0.1875)],
    )
    .unwrap();
    for n in 10..=30 {
        assert_eq!(
            s.expected_layer_loss(day(n), 0.125, 0.375).unwrap(),
            0.09375
        );
    }
    let mut bad = b2;
    bad.base_losses[0] += 0.001;
    assert_eq!(
        DatedEtlSurface::new(day(0), 0.5, vec![b1, bad], &[]).unwrap_err(),
        TrancheError::InconsistentLoss
    );
    let zero = DatedEtlSurface::new(day(0), 0., vec![row(1, &[0.], &[0.], 0.)], &[]).unwrap();
    assert_eq!(zero.expected_layer_loss(day(1), 0., 1.), Ok(0.));
    assert_eq!(
        zero.expected_layer_loss(day(2), 0., 1.),
        Err(TrancheError::Date)
    );
}

#[test]
fn clock_quotes_equity_and_strike_have_joint_first_and_second_order_risk() {
    type J = Dual2<3>;
    let c = J::from_value;
    let a = row(10, &[0.25], &[c(0.09)], c(0.11));
    let b = row(30, &[0.25], &[J::new(0.13, 1)], c(0.17));
    let s = DatedEtlSurface::new(day(0), 0.5, vec![a, b], &[(day(20), J::new(0.14, 0))]).unwrap();
    // (D-.10)/.25 * [.09 + (B-.09)(mark-.11)/.12].
    let v = s
        .expected_layer_loss(day(15), c(0.10), J::new(0.20, 2))
        .unwrap();
    near(v.val, 0.04, 2e-16);
    for (got, want) in v.d1.into_iter().zip([2. / 15., 0.1, 0.4]) {
        near(got, want, 5e-16);
    }
    let h = [
        [0., 10. / 3., 4. / 3.],
        [10. / 3., 0., 1.],
        [4. / 3., 1., 0.],
    ];
    for (gx, ex) in v.d2.into_iter().flatten().zip(h.into_iter().flatten()) {
        near(gx, ex, 3e-14);
    }
    for k in [0.25, 0.5] {
        assert_eq!(
            s.expected_layer_loss(day(15), c(0.), J::new(k, 2)),
            Err(TrancheError::UndefinedRisk)
        );
    }
    // A fixed kink is harmless and risk in a moving strike above support vanishes.
    assert!(s.expected_layer_loss(day(15), c(0.), c(0.25)).is_ok());
    near(
        s.expected_layer_loss(day(15), c(0.), J::new(0.6, 2))
            .unwrap()
            .d1[2],
        0.,
        0.,
    );
}

#[test]
fn flat_clock_preserves_common_risk_and_rejects_an_unidentified_moving_mark() {
    type J = Dual<1>;
    let m = J::new(0.1875, 0);
    let a = row(10, &[0.25], &[m / 1.5], m);
    let b = row(20, &[0.25], &[m / 1.5], m);
    let s = DatedEtlSurface::new(day(0), 0.5, vec![a.clone(), b.clone()], &[(day(15), m)]).unwrap();
    near(
        s.expected_layer_loss(day(12), J::from_value(0.25), J::from_value(0.375))
            .unwrap()
            .d[0],
        1. / 6.,
        1e-15,
    );
    let s =
        DatedEtlSurface::new(day(0), 0.5, vec![a, b], &[(day(15), J::from_value(m.val))]).unwrap();
    assert_eq!(
        s.expected_layer_loss(day(12), J::from_value(0.1), J::from_value(0.2)),
        Err(TrancheError::UndefinedRisk)
    );
    let tiny = J::from_value(1e-310);
    let s = DatedEtlSurface::new(
        day(0),
        1.,
        vec![row(10, &[], &[], tiny)],
        &[(day(5), J::new(0.5e-310, 0))],
    )
    .unwrap();
    let x = s
        .expected_layer_loss(day(5), J::from_value(0.125), J::from_value(0.5))
        .unwrap();
    near(x.d[0], 0.375, 4e-14);
}

#[test]
fn nested_clock_and_its_repeated_cap_anchor_keep_the_shared_mark() {
    use ql_ad::{Jet1, TapeScope, TapeVar};
    type J = Jet1<TapeVar>;
    let guard = TapeScope::guard_with_hessian();
    let [m, other] =
        TapeScope::with_active(|g| [J::variable(g.input(0.1875)), J::variable(g.input(0.1875))]);
    let pillar = |t, anchor| row(t, &[0.25, 0.5], &[m / 1.5, anchor], m);
    let invalid = pillar(10, other);
    let before = TapeScope::with_active(|g| g.len());
    assert!(matches!(
        DatedEtlSurface::new(day(0), 0.5, vec![invalid], &[]),
        Err(TrancheError::UndefinedRisk)
    ));
    assert_eq!(before, TapeScope::with_active(|g| g.len()));
    let s = DatedEtlSurface::new(
        day(0),
        0.5,
        vec![pillar(10, m), pillar(20, m)],
        &[(day(15), m)],
    )
    .unwrap();
    let loss = s
        .expected_layer_loss(day(12), J::from_f64(0.25), J::from_f64(0.375))
        .unwrap();
    near(loss.dv.val(), 1. / 6., 1e-15);
    near(
        guard.stop().unwrap().gradient_from(loss.v).gradient(m.v),
        1. / 6.,
        1e-15,
    );
}

#[test]
fn inputs_must_represent_ordered_losses_and_an_anchored_clock() {
    let p = || row(10, &[0., 0.25, 0.5], &[0., 0.1, 0.14], 0.14);
    let create = |p, c: &[(Date, f64)]| DatedEtlSurface::new(day(0), 0.5, vec![p], c);
    assert!(create(p(), &[(day(0), 0.), (day(10), 0.14)]).is_ok());
    for c in [
        vec![(day(9), 0.15)],
        vec![(day(10), 0.141)],
        vec![(day(4), 0.04), (day(6), 0.03)],
    ] {
        assert_eq!(create(p(), &c).unwrap_err(), TrancheError::InconsistentLoss);
    }
    for c in [
        vec![(day(-1), 0.)],
        vec![(day(11), 0.14)],
        vec![(day(5), 0.1), (day(5), 0.1)],
    ] {
        assert_eq!(create(p(), &c).unwrap_err(), TrancheError::Date);
    }
    assert_eq!(
        create(row(10, &[0.1], &[], 0.14), &[]).unwrap_err(),
        TrancheError::Shape
    );
    assert_eq!(
        create(row(10, &[0.125, 0.125], &[0.1, 0.1], 0.14), &[]).unwrap_err(),
        TrancheError::Domain
    );
    for bad in [
        row(10, &[0.], &[0.01], 0.14),
        row(10, &[0.5], &[0.13], 0.14),
        row(10, &[0.125], &[0.13], 0.14),
        row(10, &[0.25], &[0.06], 0.14),
    ] {
        assert_eq!(
            create(bad, &[]).unwrap_err(),
            TrancheError::InconsistentLoss
        );
    }
    let s = create(p(), &[]).unwrap();
    for (a, d) in [(-0.1, 1.), (0.32, 0.31), (0., 1.001), (f64::NAN, 0.2)] {
        assert_eq!(
            s.expected_layer_loss(day(5), a, d),
            Err(TrancheError::Domain)
        );
    }
    assert_eq!(s.index_loss(day(-1)), Err(TrancheError::Date));
    assert_eq!(
        s.expected_layer_loss(day(11), 0.8, 0.9),
        Err(TrancheError::Date)
    );
    assert_eq!(s.expected_layer_loss(day(10), 0.6, 0.9), Ok(0.));
    assert_eq!(s.expected_layer_loss(day(10), 0.1, 0.1), Ok(0.));
}
