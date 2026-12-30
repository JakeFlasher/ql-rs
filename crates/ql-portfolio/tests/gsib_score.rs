use ql_ad::{Dual2, Jet1, Real};
use ql_portfolio::{GsibIndicator, GsibScoreError, GsibScoreSpec, try_evaluate_gsib_score};

fn indicator(bank_amount: f64, sample_total: f64) -> GsibIndicator {
    GsibIndicator {
        bank_amount,
        sample_total,
        category_weight: 1.0,
    }
}

fn repeated<T: Real>(rows: Vec<GsibIndicator<T>>) -> GsibScoreSpec<T> {
    GsibScoreSpec {
        size: rows.clone(),
        cross_jurisdictional_activity: rows.clone(),
        interconnectedness: rows.clone(),
        substitutability: rows.clone(),
        complexity: rows,
    }
}

fn spec() -> GsibScoreSpec {
    repeated(vec![indicator(0.03, 1.)])
}

#[test]
fn category_weights_and_cutoff_are_applied() {
    let report = try_evaluate_gsib_score(&spec()).unwrap();
    assert_eq!(report.category_scores_bps, [300.0; 5]);
    assert_eq!(report.overall_score_bps, 300.0);
    assert!(report.is_gsib);
    assert_eq!(report.bucket, Some(2));
}

#[test]
fn substitutability_combines_normalized_shares_before_capping() {
    // Custody, payments, underwriting and both trading-volume shares.
    let mut s = spec();
    s.substitutability = [100., 400., 400., 50., 150.]
        .into_iter()
        .zip([4., 4., 2., 1., 1.])
        .map(|(amount, weight)| GsibIndicator {
            category_weight: weight,
            ..indicator(amount, 10_000.)
        })
        .collect();
    let r = try_evaluate_gsib_score(&s).unwrap();
    assert_eq!(r.category_scores_bps[3], 250.);
    assert_eq!(r.overall_score_bps, 290.);
}

#[test]
fn substitutability_cap_is_reported() {
    let mut s = spec();
    s.substitutability = vec![indicator(0.20, 1.0)];
    let report = try_evaluate_gsib_score(&s).unwrap();
    assert_eq!(report.category_scores_bps[3], 500.0);
    assert!(report.substitutability_capped);
}

#[test]
fn cutoff_boundary_is_first_bucket() {
    let s = repeated(vec![indicator(0.013, 1.)]);
    let report = try_evaluate_gsib_score(&s).unwrap();
    assert_eq!(report.overall_score_bps, 130.0);
    assert_eq!(report.bucket, Some(1));
}

#[test]
fn round_half_up_once_after_averaging_for_bucket_allocation() {
    for (bps, bucket) in [
        (129.49, None),
        (129.5, Some(1)),
        (229.49, Some(1)),
        (229.5, Some(2)),
        (329.8, Some(3)),
        (429.5, Some(4)),
    ] {
        let s = repeated(vec![indicator(bps, 10_000.)]);
        let report = try_evaluate_gsib_score(&s).unwrap();
        assert_eq!(report.bucket, bucket, "{bps}");
        assert_eq!(report.is_gsib, bucket.is_some());
        assert!((report.overall_score_bps - bps).abs() < 1e-12);
    }

    // Rounding each category first would give 129.4 instead of 129.8.
    let s = GsibScoreSpec {
        size: vec![indicator(129.4, 10_000.)],
        cross_jurisdictional_activity: vec![indicator(129.4, 10_000.)],
        interconnectedness: vec![indicator(129.4, 10_000.)],
        substitutability: vec![indicator(130.4, 10_000.)],
        complexity: vec![indicator(130.4, 10_000.)],
    };
    assert_eq!(try_evaluate_gsib_score(&s).unwrap().bucket, Some(1));

    // Integer inputs produce exactly 129.5 bps. Dividing first can lose one ulp.
    let s = GsibScoreSpec {
        size: vec![indicator(10., 20_000.)],
        cross_jurisdictional_activity: vec![indicator(642., 20_000.)],
        interconnectedness: vec![indicator(112., 20_000.)],
        substitutability: vec![indicator(338., 20_000.)],
        complexity: vec![indicator(193., 20_000.)],
    };
    let report = try_evaluate_gsib_score(&s).unwrap();
    assert_eq!(report.overall_score_bps, 129.5);
    assert_eq!(report.bucket, Some(1));
}

#[test]
fn relative_weight_units_leave_score_and_sensitivities_unchanged() {
    let c = Dual2::<1>::from_value;
    let category = |scale: f64| {
        [100., 400.]
            .into_iter()
            .zip([1., 2.])
            .map(|(amount, weight)| GsibIndicator {
                bank_amount: c(amount),
                sample_total: Dual2::variable(10_000., 0),
                category_weight: c(weight * scale),
            })
            .collect::<Vec<_>>()
    };
    for scale in [1., 8e307, 1e-315] {
        let s = repeated(category(scale));
        let report = try_evaluate_gsib_score(&s).unwrap();
        let score = report.overall_score_bps;
        assert!((score.val - 300.).abs() < 1e-12);
        assert!((score.d1[0] + 0.03).abs() < 1e-16);
        assert!((score.d2[0][0] - 6e-6).abs() < 1e-20);
        assert!(!report.substitutability_capped);
    }
}

#[test]
fn invalid_indicator_inputs_are_typed() {
    let mut s = spec();
    s.size[0].sample_total = 0.0;
    assert_eq!(
        try_evaluate_gsib_score(&s),
        Err(GsibScoreError::ZeroSampleTotal("size"))
    );
    s.size[0].sample_total = 1.0;
    s.size[0].bank_amount = 1e9;
    assert_eq!(
        try_evaluate_gsib_score(&s),
        Err(GsibScoreError::InvalidAmount("size"))
    );
    s.size[0].bank_amount = 1.0;
    for w in [0., -1., f64::INFINITY, f64::NAN] {
        s.size[0].category_weight = w;
        assert_eq!(
            try_evaluate_gsib_score(&s),
            Err(GsibScoreError::InvalidWeight("size"))
        );
    }
    s.size[0].category_weight = 1.;
    s.complexity.clear();
    assert_eq!(
        try_evaluate_gsib_score(&s),
        Err(GsibScoreError::EmptyCategory)
    );
}

#[test]
fn whole_point_cutoffs_are_independent_of_category_roundoff() {
    // All five amounts total 3885 out of 5×60000, exactly 129.5 bps.
    let mut amounts = [431., 645., 755., 790., 1264.];
    for _ in 0..5 {
        let [
            size,
            cross_jurisdictional_activity,
            interconnectedness,
            substitutability,
            complexity,
        ] = amounts.map(|x| vec![indicator(x, 60_000.)]);
        let r = try_evaluate_gsib_score(&GsibScoreSpec {
            size,
            cross_jurisdictional_activity,
            interconnectedness,
            substitutability,
            complexity,
        })
        .unwrap();
        assert_eq!(r.overall_score_bps, 129.5);
        assert_eq!(r.bucket, Some(1));
        amounts.rotate_left(1);
    }
    for (bps, bucket) in [
        (129.5_f64.next_down(), None),
        (129.5_f64.next_up(), Some(1)),
    ] {
        let r = try_evaluate_gsib_score(&repeated(vec![indicator(bps, 10_000.)])).unwrap();
        assert_eq!(r.overall_score_bps, bps);
        assert_eq!(r.bucket, bucket);
    }
}

#[test]
fn bucket_contacts_resolve_before_display_rounding_including_a_capped_category() {
    for (i, half) in [129.5_f64, 229.5, 329.5, 429.5, 529.5]
        .into_iter()
        .enumerate()
    {
        let below = (i != 0).then_some(i as u32);
        let above = Some(i as u32 + 1);
        let amount = (5. * half - half.min(500.)) / 4.;
        let mut s = repeated(vec![indicator(amount, 10_000.)]);
        for (x, expected) in [
            (amount.next_down(), below),
            (amount, above),
            (amount.next_up(), above),
        ] {
            s.size[0].bank_amount = x;
            let r = try_evaluate_gsib_score(&s).unwrap();
            assert_eq!(r.overall_score_bps, half);
            assert_eq!(r.bucket, expected, "half {half}, amount {x}");
            assert_eq!(r.is_gsib, expected.is_some());
        }
    }
}

#[test]
fn substitutability_cap_keeps_the_uncapped_slope_at_a_tie() {
    let c = Dual2::<1>::from_value;
    let mut s = repeated(vec![GsibIndicator {
        bank_amount: c(500.),
        sample_total: c(10_000.),
        category_weight: c(2.),
    }]);
    for (x, capped) in [
        (500_f64.next_down(), false),
        (500., false),
        (500_f64.next_up(), true),
    ] {
        s.substitutability.truncate(1);
        s.substitutability.push(GsibIndicator {
            bank_amount: Dual2::variable(x, 0),
            sample_total: c(10_000.),
            category_weight: c(1.),
        });
        let r = try_evaluate_gsib_score(&s).unwrap();
        assert_eq!(r.category_scores_bps[3].val, 500.);
        assert_eq!(r.substitutability_capped, capped);
        assert_eq!(
            r.category_scores_bps[3].d1[0],
            if capped { 0. } else { 1. / 3. }
        );
    }
}

#[test]
fn common_weight_changes_and_opposing_indicator_shocks_cancel() {
    let c = Dual2::<1>::from_value;
    let x = Dual2::variable(0., 0);
    let row = |a, w| GsibIndicator {
        bank_amount: a,
        sample_total: c(10_000.),
        category_weight: w,
    };
    for rows in [
        vec![row(c(300.), x + 1e-310)],
        vec![row(c(100.), x * 1e308 + 1.), row(c(500.), x * 1e308 + 1.)],
    ] {
        let r = try_evaluate_gsib_score(&repeated(rows)).unwrap();
        assert_eq!(r.overall_score_bps, c(300.));
    }
    // A weight rescaling must also cancel when a share moves.
    // The score is exactly (100 + x + 2 * 400) / 3.
    let w = x * 1e35 + 1.;
    let rows = vec![row(x + 100., w), row(c(400.), w * 2.)];
    let score = try_evaluate_gsib_score(&repeated(rows))
        .unwrap()
        .overall_score_bps;
    assert_eq!(score.d1, [1. / 3.]);
    assert_eq!(score.d2, [[0.]]);
    let rows = [1e16, 1., -1e16].map(|shift| row(x * shift + 100., c(1.)));
    let r = try_evaluate_gsib_score(&repeated(rows.to_vec())).unwrap();
    assert_eq!(r.category_scores_bps[0].d1, [1. / 3.]);
    assert_eq!(r.overall_score_bps.d1, [1. / 3.]);

    // Neither rounded category can retain the residual in 1e16 + (1 - 1e16).
    let mut s = repeated(vec![row(c(100.), c(1.))]);
    s.size[0].bank_amount = x * 1e16 + 100.;
    s.cross_jurisdictional_activity = vec![row(x * -2e16 + 100., c(1.)), row(x * 2. + 100., c(1.))];
    let r = try_evaluate_gsib_score(&s).unwrap();
    assert_eq!(r.overall_score_bps.d1, [0.2]);
}

#[test]
fn variable_amount_and_relative_weight_have_the_full_mixed_derivative() {
    // At u = 0 the weighted score is (900 + 101u + u²)/(3 + u).
    let u = Jet1::<Dual2<1>>::variable(Dual2::variable(0., 0));
    let c = Jet1::<Dual2<1>>::from_f64;
    for scale in [1., 1e-300, 8e307] {
        let rows = vec![
            GsibIndicator {
                bank_amount: u + 100.,
                sample_total: c(10_000.),
                category_weight: (u + 1.) * scale,
            },
            GsibIndicator {
                bank_amount: c(400.),
                sample_total: c(10_000.),
                category_weight: c(2. * scale),
            },
        ];
        let score = try_evaluate_gsib_score(&repeated(rows))
            .unwrap()
            .overall_score_bps;
        assert_eq!(score.v.val, 300.);
        assert!((score.dv.val + 199. / 3.).abs() < 1e-12);
        assert!((score.dv.d1[0] - 404. / 9.).abs() < 1e-12);
        assert!((score.dv.d2[0][0] + 404. / 9.).abs() < 1e-12);
    }
}
