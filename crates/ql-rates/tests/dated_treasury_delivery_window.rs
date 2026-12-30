use ql_curves::{Compounding, FlatForwardCurve, InterestRate, YieldTermStructure};
use ql_instruments::{
    DatedFixedBond, DatedFixedCoupon, DatedPrincipal, DatedTreasuryFuture, TreasuryDeliverable,
};
use ql_math::GaussianEnvelopeOptions;
use ql_models::{HullWhite1F, HwBondCashflow};
use ql_rates::{
    DatedGsrModel, PreparedTreasuryDeliveryWindow, PreparedTreasuryQuality,
    TreasuryDeliveryOpportunity, TreasuryPhysicalError, TreasuryQualityError,
    TreasuryQualityMeasure::DeliveryForward,
};
use ql_time::{Date, DayCounter};

const DC: DayCounter = DayCounter::Act365Fixed;

fn on(x: i32) -> Date {
    Date::from_days(x)
}

fn day(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).unwrap()
}

fn opt(tol: f64) -> GaussianEnvelopeOptions {
    GaussianEnvelopeOptions {
        abs_tolerance: tol,
        max_intervals: 65_536,
    }
}

fn coupon_bond(
    issue_date: Date,
    maturity: Date,
    months: i32,
    coupon_rate: f64,
    face: f64,
    ex_days: Option<i32>,
) -> DatedFixedBond {
    let rate = InterestRate::try_new(coupon_rate, DC, Compounding::Simple).unwrap();
    let mut coupons = Vec::new();
    let mut start = issue_date;
    while start < maturity {
        let end = start.add_months(months, false).min(maturity);
        coupons.push(DatedFixedCoupon {
            accrual_start: start,
            accrual_end: end,
            reference_start: start,
            reference_end: end,
            payment_date: end,
            ex_coupon_date: ex_days.map(|ex| on(end.days() - ex)),
            notional: face,
            rate: rate.clone(),
        });
        start = end;
    }
    DatedFixedBond::try_new(
        issue_date,
        coupons,
        vec![DatedPrincipal {
            payment_date: maturity,
            face_repaid: face,
            amount: face,
        }],
    )
    .unwrap()
}

fn holdout_basket(now: Date, face: f64, dates: &[Date], ex: bool) -> DatedTreasuryFuture {
    let a = coupon_bond(
        day(2024, 1, 6),
        day(2028, 1, 6),
        6,
        0.032,
        240.0,
        ex.then_some(7),
    );
    let b = coupon_bond(
        day(2024, 4, 4),
        day(2032, 4, 4),
        12,
        0.038,
        100.0,
        ex.then_some(10),
    );
    let mut sorted_dates = dates.to_vec();
    sorted_dates.sort();
    sorted_dates.dedup();
    DatedTreasuryFuture::new(
        now,
        face,
        vec![
            TreasuryDeliverable {
                bond_id: 0,
                bond: a,
                conversion_factor: 0.965,
                delivery_dates: sorted_dates.clone(),
            },
            TreasuryDeliverable {
                bond_id: 1,
                bond: b,
                conversion_factor: 1.005,
                delivery_dates: sorted_dates,
            },
        ],
    )
    .unwrap()
}

fn contains(x: f64, truth: f64, reported: f64, oracle_roundoff: f64) {
    assert!(reported.is_finite() && reported >= 0.0);
    assert!(
        (x - truth).abs() <= reported + oracle_roundoff,
        "{x:.17e} vs {truth:.17e}, diff={:.3e}, bound={reported:.3e}, oracle={oracle_roundoff:.3e}",
        x - truth
    );
}

#[test]
fn single_notice_window_matches_prepared_treasury_quality_and_is_invariant_to_t_star() {
    let now = day(2025, 1, 2);
    let d = |days: i32| now.add_days(days);
    let curve = FlatForwardCurve::new(now, 0.035);
    let basket = holdout_basket(now, 100_000.0, &[d(284), d(365)], true);
    let base_model = DatedGsrModel::constant(now, DC, 0.13, 0.027, 30.0).unwrap();

    for (th_days, q_days, del_days) in [(210, 210, 284), (210, 262, 284), (345, 345, 365)] {
        let single = PreparedTreasuryQuality::new(
            &basket,
            &base_model,
            &curve,
            &DC,
            d(q_days),
            d(del_days),
            DeliveryForward,
        )
        .unwrap();
        let opp = [TreasuryDeliveryOpportunity {
            intention_date: d(th_days),
            issue_election_date: d(q_days),
            delivery_date: d(del_days),
        }];

        let mut quotes_across_t = Vec::new();
        for t_star in [1.0, 5.0, 10.0] {
            let m = base_model.with_forward_measure_time(t_star).unwrap();
            let win = PreparedTreasuryDeliveryWindow::new(&basket, &m, &curve, &DC, &opp).unwrap();
            assert_eq!(win.numeraire_time(), t_star);
            assert_eq!(win.eligible_bond_ids(0).unwrap(), vec![0, 1]);

            for k in [85.0, 98.0, 102.0, 110.0] {
                let ref_v = single.physical_forward_value(k, opt(2e-11)).unwrap();
                let win_v = win.value(k, opt(2e-11)).unwrap();
                assert!(win_v.npv_100_error_bound <= 2e-11);
                contains(
                    win_v.seller_npv,
                    ref_v.seller_npv,
                    win_v.npv_error_bound + ref_v.npv_error_bound,
                    5e-11,
                );
            }

            let ref_q = single.fair_physical_forward(opt(2e-11)).unwrap();
            let win_q = win.fair_quote(opt(2e-11)).unwrap();
            assert!(win_q.error_bound <= 2e-11);
            contains(
                win_q.quote_100,
                ref_q.quote_100,
                win_q.error_bound + ref_q.error_bound,
                5e-13,
            );
            quotes_across_t.push(win_q.quote_100);
        }
        for q in &quotes_across_t[1..] {
            assert!((q - quotes_across_t[0]).abs() <= 4e-11);
        }
    }
}

#[test]
fn two_notice_same_day_lagged_and_close_schedules_match_independent_holdouts_and_t_star_invariance()
{
    let now = day(2025, 1, 2);
    let d = |days: i32| now.add_days(days);
    let curve = FlatForwardCurve::new(now, 0.035);
    let basket = holdout_basket(now, 100_000.0, &[d(284), d(356), d(365)], true);
    let base_model = DatedGsrModel::constant(now, DC, 0.13, 0.027, 5.0).unwrap();

    // 1. Standard 2-notice (210,210,284), (345,345,365): compulsory negative, positive, fair quote, T* invariance.
    let opps_std = [
        TreasuryDeliveryOpportunity::same_day(d(210), d(284)),
        TreasuryDeliveryOpportunity::same_day(d(345), d(365)),
    ];
    let mut std_k102_by_t = Vec::new();
    for t_star in [1.0, 5.0, 10.0] {
        let win = PreparedTreasuryDeliveryWindow::with_numeraire_time(
            &basket,
            &base_model,
            &curve,
            &DC,
            &opps_std,
            t_star,
        )
        .unwrap();
        for (k, truth_100) in [
            (85.0, -13.698_764_069_782_16),
            (98.0, -1.215_798_007_382_573_4),
            (102.0, 2.630_697_239_857_653_4),
            (110.0, 10.331_169_812_634_76),
        ] {
            let v = win.value(k, opt(5e-12)).unwrap();
            assert!(v.npv_100_error_bound <= 5e-12);
            contains(v.seller_npv_100, truth_100, v.npv_100_error_bound, 2e-13);
            contains(v.seller_npv, truth_100 * 1000.0, v.npv_error_bound, 2e-10);
            if k == 102.0 {
                std_k102_by_t.push(v.seller_npv_100);
            }
        }
        let fq = win.fair_quote(opt(2e-11)).unwrap();
        assert!(fq.error_bound <= 2e-11);
        contains(fq.quote_100, 99.264_604_631_737_71, fq.error_bound, 5e-13);
        assert!(fq.quote_100 < 99.381_680_107_912_09); // strictly below best static date

        let at_fq = win.value(fq.quote_100, opt(2e-11)).unwrap();
        contains(
            at_fq.seller_npv_100,
            0.0,
            at_fq.npv_100_error_bound + 2.0 * fq.error_bound,
            1e-12,
        );
    }
    for x in &std_k102_by_t[1..] {
        assert!((x - std_k102_by_t[0]).abs() <= 1e-11);
    }

    // Ex-coupon detachment check on day 365: Bond A is inside its 7-day ex-coupon window (negative AI)
    // and its 2026-01-06 coupon is excluded from entitled_cashflows(d(365)).
    let bond_a = &basket.deliverables()[0].bond;
    assert!((bond_a.accrued_per_100(d(365)).unwrap() - (-0.035_068_493_150_691_715)).abs() < 3e-14);
    assert_eq!(
        bond_a.entitled_cashflows(d(365)).unwrap().count() + 1,
        bond_a.entitled_cashflows(d(284)).unwrap().count()
    );

    // 2. Lagged issue election (210,262,284), (345,345,365).
    let opps_lag = [
        TreasuryDeliveryOpportunity::new(d(210), d(262), d(284)),
        TreasuryDeliveryOpportunity::same_day(d(345), d(365)),
    ];
    let win_lag =
        PreparedTreasuryDeliveryWindow::new(&basket, &base_model, &curve, &DC, &opps_lag).unwrap();
    for (k, truth_100) in [
        (85.0, -13.698_346_562_781_147),
        (98.0, -1.214_786_181_273_451),
        (102.0, 2.631_936_449_663_438),
        (110.0, 10.332_903_063_509_76),
    ] {
        let v = win_lag.value(k, opt(5e-12)).unwrap();
        contains(v.seller_npv_100, truth_100, v.npv_100_error_bound, 3e-13);
    }
    let fq_lag = win_lag.fair_quote(opt(2e-11)).unwrap();
    contains(
        fq_lag.quote_100,
        99.263_479_491_395_49,
        fq_lag.error_bound,
        5e-13,
    );

    // 3. Closely spaced (348,348,356), (361,361,365).
    let opps_close = [
        TreasuryDeliveryOpportunity::same_day(d(348), d(356)),
        TreasuryDeliveryOpportunity::same_day(d(361), d(365)),
    ];
    let win_close =
        PreparedTreasuryDeliveryWindow::new(&basket, &base_model, &curve, &DC, &opps_close)
            .unwrap();
    for (k, truth_100) in [
        (85.0, -13.691_413_041_343_267),
        (98.0, -1.247_660_030_213_856_7),
        (102.0, 2.584_584_716_606_653),
        (110.0, 10.253_677_989_868_768),
    ] {
        let v = win_close.value(k, opt(5e-12)).unwrap();
        contains(v.seller_npv_100, truth_100, v.npv_100_error_bound, 3e-13);
    }
    let fq_close = win_close.fair_quote(opt(2e-11)).unwrap();
    contains(
        fq_close.quote_100,
        99.302_454_856_169_67,
        fq_close.error_bound,
        5e-13,
    );
}

#[test]
fn three_notice_schedule_matches_window_holdouts_and_dominates_subschedules() {
    let now = day(2025, 1, 2);
    let d = |days: i32| now.add_days(days);
    let curve = FlatForwardCurve::new(now, 0.035);
    let basket = holdout_basket(now, 100_000.0, &[d(284), d(356), d(365)], true);
    let base_model = DatedGsrModel::constant(now, DC, 0.13, 0.027, 5.0).unwrap();

    let opps_3 = [
        TreasuryDeliveryOpportunity::same_day(d(210), d(284)),
        TreasuryDeliveryOpportunity::same_day(d(348), d(356)),
        TreasuryDeliveryOpportunity::same_day(d(361), d(365)),
    ];

    let win =
        PreparedTreasuryDeliveryWindow::new(&basket, &base_model, &curve, &DC, &opps_3).unwrap();
    for (k, truth_100) in [
        (85.0, -13.641_119_476_836_16),
        (98.0, -1.159_253_426_406_87),
        (102.0, 2.686_749_052_866_14),
        (110.0, 10.386_041_882_888_34),
    ] {
        let v = win.value(k, opt(1e-11)).unwrap();
        assert!(v.npv_100_error_bound <= 1e-11);
        contains(v.seller_npv_100, truth_100, v.npv_100_error_bound, 5e-13);
    }

    for t_star in [1.0, 10.0] {
        let alt = PreparedTreasuryDeliveryWindow::with_numeraire_time(
            &basket,
            &base_model,
            &curve,
            &DC,
            &opps_3,
            t_star,
        )
        .unwrap();
        let v = alt.value(102.0, opt(1e-11)).unwrap();
        assert!(v.npv_100_error_bound <= 1e-11);
        contains(
            v.seller_npv_100,
            2.686_749_052_866_14,
            v.npv_100_error_bound,
            5e-13,
        );
    }
    let fq = win.fair_quote(opt(5e-11)).unwrap();
    assert!(fq.error_bound <= 5e-11);
    assert!(fq.quote_100 < 99.264_604_631_737_71);
    let reprice = win.value(fq.quote_100, opt(5e-11)).unwrap();
    contains(
        reprice.seller_npv_100,
        0.0,
        reprice.npv_100_error_bound + 3.0 * fq.error_bound,
        1e-12,
    );
}

#[test]
fn disconnected_continue_pockets_including_narrow_subgrid_pocket_are_resolved() {
    let now = day(2025, 1, 2);
    let d = |days: i32| now.add_days(days);
    let curve = FlatForwardCurve::new(now, 0.035);
    let model = DatedGsrModel::constant(now, DC, 0.13, 0.027, 1.0).unwrap();

    let bond_a = coupon_bond(day(2024, 1, 6), day(2028, 1, 6), 6, 0.032, 240.0, Some(7));
    let bond_b = coupon_bond(day(2024, 4, 4), day(2032, 4, 4), 12, 0.038, 100.0, Some(10));
    let bond_c = coupon_bond(day(2024, 3, 3), day(2030, 3, 3), 12, 0.036, 175.0, Some(7));

    for (cf_c, truth_100) in [
        (0.984_020_536_261_683_7, 2.030_275_376_761_249_4),
        (0.989_902_889_202_860_2, 2.101_209_626_481_065_6),
        (0.995_785_242_144_036_6, 2.275_446_834_183_887_4),
    ] {
        let basket = DatedTreasuryFuture::new(
            now,
            100.0,
            vec![
                TreasuryDeliverable {
                    bond_id: 0,
                    bond: bond_a.clone(),
                    conversion_factor: 0.965,
                    delivery_dates: vec![d(284)],
                },
                TreasuryDeliverable {
                    bond_id: 1,
                    bond: bond_b.clone(),
                    conversion_factor: 1.005,
                    delivery_dates: vec![d(284)],
                },
                TreasuryDeliverable {
                    bond_id: 2,
                    bond: bond_c.clone(),
                    conversion_factor: cf_c,
                    delivery_dates: vec![d(365)],
                },
            ],
        )
        .unwrap();

        // Single issue C on d2=365 has no later quality choice, so theta_2=345 and theta_2=365 have identical conditional expectation at day 210!
        for theta2 in [345, 365] {
            let opps = [
                TreasuryDeliveryOpportunity::same_day(d(210), d(284)),
                TreasuryDeliveryOpportunity::same_day(d(theta2), d(365)),
            ];
            let win =
                PreparedTreasuryDeliveryWindow::new(&basket, &model, &curve, &DC, &opps).unwrap();
            let v = win.value(102.0, opt(5e-12)).unwrap();
            contains(v.seller_npv_100, truth_100, v.npv_100_error_bound, 2e-13);
            assert!(v.seller_npv_100 > 2.028_787_945_748_806_7 + 1e-3);
        }
    }
}

#[test]
fn single_issue_coupon_at_late_delivery_matches_hull_white_forward_bond_put_identity() {
    let now = day(2025, 1, 2);
    let d = |days: i32| now.add_days(days);
    let curve = FlatForwardCurve::new(now, 0.035);
    let hw = HullWhite1F {
        a: 0.13,
        sigma: 0.027,
    };
    let model = DatedGsrModel::from_hull_white(now, DC, &hw, 5.0).unwrap();

    // Plain Bond A without ex-coupon period: coupon on day 369 (2026-01-06) belongs to early buyer (d1=284), not late buyer (d2=369).
    let plain_a = coupon_bond(day(2024, 1, 6), day(2028, 1, 6), 6, 0.032, 240.0, None);
    let basket = DatedTreasuryFuture::new(
        now,
        100.0,
        vec![TreasuryDeliverable {
            bond_id: 1,
            bond: plain_a.clone(),
            conversion_factor: 0.965,
            delivery_dates: vec![d(284), d(369)],
        }],
    )
    .unwrap();

    let opps = [
        TreasuryDeliveryOpportunity::same_day(d(210), d(284)),
        TreasuryDeliveryOpportunity::same_day(d(345), d(369)),
    ];
    let win = PreparedTreasuryDeliveryWindow::new(&basket, &model, &curve, &DC, &opps).unwrap();

    let delayed = [
        TreasuryDeliveryOpportunity::new(d(210), d(256), d(284)),
        TreasuryDeliveryOpportunity::new(d(345), d(366), d(369)),
    ];
    let lagged =
        PreparedTreasuryDeliveryWindow::new(&basket, &model, &curve, &DC, &delayed).unwrap();

    let late_only = PreparedTreasuryQuality::new(
        &basket,
        &model,
        &curve,
        &DC,
        d(345),
        d(369),
        DeliveryForward,
    )
    .unwrap();

    let cpn_100 = 3.871_561_643_835_619_3 * 100.0 / 240.0;
    let ai_1 = plain_a.accrued_per_100(d(284)).unwrap();
    let ai_2 = plain_a.accrued_per_100(d(369)).unwrap();
    assert_eq!(ai_2, 0.0);

    for (k, expected_total) in [
        (70.0, -30.661_568_097_181_217),
        (100.0, -2.574_174_598_053_907),
        (110.0, 6.800_593_345_888_553),
    ] {
        let v = win.value(k, opt(2e-12)).unwrap();
        let delayed_value = lagged.value(k, opt(2e-12)).unwrap();
        contains(
            delayed_value.seller_npv_100,
            v.seller_npv_100,
            delayed_value.npv_100_error_bound + v.npv_100_error_bound,
            0.,
        );
        let late_pv = late_only
            .physical_forward_value(k, opt(2e-12))
            .unwrap()
            .seller_npv;
        let i1 = k * 0.965 + ai_1;
        let i2 = k * 0.965 + ai_2;
        let hw_put_inc = (i2 + cpn_100)
            * hw.forward_coupon_bond_option(
                210.0 / 365.0,
                284.0 / 365.0,
                curve.discount_factor(284.0 / 365.0),
                &[HwBondCashflow {
                    payment_time: 369.0 / 365.0,
                    amount: 1.0,
                    discount: curve.discount_factor(369.0 / 365.0),
                }],
                i1 / (i2 + cpn_100),
                false,
            )
            .unwrap();
        let put_inc = (i2 + cpn_100)
            * model
                .forward_coupon_bond_option(
                    210.0 / 365.0,
                    284.0 / 365.0,
                    curve.discount_factor(284.0 / 365.0),
                    &[HwBondCashflow {
                        payment_time: 369.0 / 365.0,
                        amount: 1.0,
                        discount: curve.discount_factor(369.0 / 365.0),
                    }],
                    i1 / (i2 + cpn_100),
                    false,
                )
                .unwrap();
        assert!((hw_put_inc - put_inc).abs() <= 1e-15);

        assert!((v.seller_npv_100 - (late_pv + put_inc)).abs() < 5e-12);
        contains(
            v.seller_npv_100,
            expected_total,
            v.npv_100_error_bound,
            1e-13,
        );
    }
}

#[test]
fn deterministic_zero_vol_zero_innovation_transition_spot_intention_and_work_limits_are_sound() {
    let now = day(2025, 1, 2);
    let d = |days: i32| now.add_days(days);
    let curve = FlatForwardCurve::new(now, 0.035);
    let basket = holdout_basket(now, 100_000.0, &[d(284), d(365)], true);

    let opps = [
        TreasuryDeliveryOpportunity::same_day(d(210), d(284)),
        TreasuryDeliveryOpportunity::same_day(d(345), d(365)),
    ];

    // 1. Completely deterministic zero-volatility model: exact max of deterministic single-date PVs in 1 interval.
    let zero_model = DatedGsrModel::constant(now, DC, 0.13, 0.0, 5.0).unwrap();
    let det_win =
        PreparedTreasuryDeliveryWindow::new(&basket, &zero_model, &curve, &DC, &opps).unwrap();
    let early_det = PreparedTreasuryQuality::new(
        &basket,
        &zero_model,
        &curve,
        &DC,
        d(210),
        d(284),
        DeliveryForward,
    )
    .unwrap();
    let late_det = PreparedTreasuryQuality::new(
        &basket,
        &zero_model,
        &curve,
        &DC,
        d(345),
        d(365),
        DeliveryForward,
    )
    .unwrap();

    for k in [85.0, 99.5, 102.0] {
        let v = det_win
            .value(
                k,
                GaussianEnvelopeOptions {
                    abs_tolerance: 1e-13,
                    max_intervals: 1,
                },
            )
            .unwrap();
        assert_eq!(v.intervals, 1);
        let e_pv = early_det
            .physical_forward_value(k, opt(1e-13))
            .unwrap()
            .seller_npv;
        let l_pv = late_det
            .physical_forward_value(k, opt(1e-13))
            .unwrap()
            .seller_npv;
        contains(v.seller_npv, e_pv.max(l_pv), v.npv_error_bound, 1e-10);
    }
    let det_fq = det_win.fair_quote(opt(1e-12)).unwrap();
    let e_fq = early_det
        .fair_physical_forward(opt(1e-12))
        .unwrap()
        .quote_100;
    let l_fq = late_det
        .fair_physical_forward(opt(1e-12))
        .unwrap()
        .quote_100;
    contains(det_fq.quote_100, e_fq.min(l_fq), det_fq.error_bound, 1e-13);

    // 2. Piecewise zero-innovation transition [210, 345]: state Z_345 == Z_210 is preserved (NOT independent draw).
    // If sigma = 0 after day 210, deferring at day 210 observes the exact same rate state at day 345!
    let frozen_after_210 = DatedGsrModel::new(
        now,
        DC,
        vec![d(210)],
        vec![0.027, 0.0],
        vec![0.13, 0.13],
        5.0,
    )
    .unwrap();
    let frozen_win =
        PreparedTreasuryDeliveryWindow::new(&basket, &frozen_after_210, &curve, &DC, &opps)
            .unwrap();
    // Compare against 2-notice with second intention moved to 211 (also inside zero-vol region): must be identical!
    let opps_211 = [
        TreasuryDeliveryOpportunity::same_day(d(210), d(284)),
        TreasuryDeliveryOpportunity::same_day(d(211), d(365)),
    ];
    let frozen_211 =
        PreparedTreasuryDeliveryWindow::new(&basket, &frozen_after_210, &curve, &DC, &opps_211)
            .unwrap();
    let vf1 = frozen_win.value(102.0, opt(1e-11)).unwrap();
    let vf2 = frozen_211.value(102.0, opt(1e-11)).unwrap();
    contains(
        vf1.seller_npv_100,
        vf2.seller_npv_100,
        vf1.npv_100_error_bound + vf2.npv_100_error_bound,
        1e-13,
    );

    // 3. Spot first intention (theta_0 == now) equals max(spot B_0, stochastic single-notice late PV)!
    let basket_spot = holdout_basket(now, 100.0, &[now, d(365)], true);
    let spot_opps = [
        TreasuryDeliveryOpportunity::same_day(now, now),
        TreasuryDeliveryOpportunity::same_day(d(345), d(365)),
    ];
    let full_model = DatedGsrModel::constant(now, DC, 0.13, 0.027, 5.0).unwrap();
    let spot_win =
        PreparedTreasuryDeliveryWindow::new(&basket_spot, &full_model, &curve, &DC, &spot_opps)
            .unwrap();
    let spot_only = PreparedTreasuryQuality::new(
        &basket_spot,
        &full_model,
        &curve,
        &DC,
        now,
        now,
        DeliveryForward,
    )
    .unwrap();
    let late_stoch = PreparedTreasuryQuality::new(
        &basket_spot,
        &full_model,
        &curve,
        &DC,
        d(345),
        d(365),
        DeliveryForward,
    )
    .unwrap();
    for k in [85.0, 102.0] {
        let vw = spot_win.value(k, opt(1e-11)).unwrap();
        let vs = spot_only
            .physical_forward_value(k, opt(1e-11))
            .unwrap()
            .seller_npv;
        let vl = late_stoch
            .physical_forward_value(k, opt(1e-11))
            .unwrap()
            .seller_npv;
        contains(
            vw.seller_npv_100,
            vs.max(vl),
            vw.npv_100_error_bound + 2e-11,
            1e-12,
        );
    }

    // 4. Deliverable input-order invariance and negative-rate curve support.
    let mut rev_issues = basket.deliverables().to_vec();
    rev_issues.reverse();
    let rev_basket = DatedTreasuryFuture::new(now, 100_000.0, rev_issues).unwrap();
    let neg_curve = FlatForwardCurve::new(now, -0.015);
    let win_fwd =
        PreparedTreasuryDeliveryWindow::new(&basket, &full_model, &neg_curve, &DC, &opps).unwrap();
    let win_rev =
        PreparedTreasuryDeliveryWindow::new(&rev_basket, &full_model, &neg_curve, &DC, &opps)
            .unwrap();
    let vf = win_fwd.value(102.0, opt(1e-11)).unwrap();
    let vr = win_rev.value(102.0, opt(1e-11)).unwrap();
    contains(
        vf.seller_npv,
        vr.seller_npv,
        vf.npv_error_bound + vr.npv_error_bound,
        1e-10,
    );
    let qf = win_fwd.fair_quote(opt(5e-11)).unwrap();
    let qr = win_rev.fair_quote(opt(5e-11)).unwrap();
    contains(
        qf.quote_100,
        qr.quote_100,
        qf.error_bound + qr.error_bound,
        1e-13,
    );

    // 5. Exhausted work budget and invalid schedule/option guards.
    let stoch_win =
        PreparedTreasuryDeliveryWindow::new(&basket, &full_model, &curve, &DC, &opps).unwrap();
    assert_eq!(
        stoch_win.value(
            102.0,
            GaussianEnvelopeOptions {
                abs_tolerance: 1e-12,
                max_intervals: 4,
            }
        ),
        Err(TreasuryPhysicalError::WorkLimit)
    );
    assert_eq!(
        stoch_win.fair_quote(GaussianEnvelopeOptions {
            abs_tolerance: 1e-12,
            max_intervals: 12,
        }),
        Err(TreasuryPhysicalError::WorkLimit)
    );
    assert_eq!(
        stoch_win.value(f64::NAN, opt(1e-9)),
        Err(TreasuryPhysicalError::Terms)
    );
    assert_eq!(
        stoch_win.fair_quote(opt(0.0)),
        Err(TreasuryPhysicalError::Terms)
    );

    assert!(matches!(
        PreparedTreasuryDeliveryWindow::new(&basket, &full_model, &curve, &DC, &[]),
        Err(TreasuryQualityError::InvalidDates)
    ));
    assert!(matches!(
        PreparedTreasuryDeliveryWindow::new(
            &basket,
            &full_model,
            &curve,
            &DC,
            &[
                TreasuryDeliveryOpportunity::same_day(d(210), d(284)),
                TreasuryDeliveryOpportunity::same_day(d(210), d(365)),
            ]
        ),
        Err(TreasuryQualityError::InvalidDates)
    ));
    assert!(matches!(
        PreparedTreasuryDeliveryWindow::new(
            &basket,
            &full_model,
            &curve,
            &DC,
            &[TreasuryDeliveryOpportunity::new(d(210), d(209), d(284))]
        ),
        Err(TreasuryQualityError::InvalidDates)
    ));
    assert!(matches!(
        PreparedTreasuryDeliveryWindow::with_numeraire_time(
            &basket,
            &full_model,
            &curve,
            &DC,
            &opps,
            0.9,
        ),
        Err(TreasuryQualityError::InvalidDates)
    ));
    assert!(matches!(
        PreparedTreasuryDeliveryWindow::new(
            &basket,
            &full_model,
            &curve,
            &DC,
            &[TreasuryDeliveryOpportunity::same_day(d(210), d(300))]
        ),
        Err(TreasuryQualityError::NoEligibleIssues)
    ));
}

#[test]
fn single_compulsory_issue_has_no_optional_exposure_and_certifies_rounding() {
    let prepare = |face, amount, cf, lot, sigma| {
        let curve = FlatForwardCurve::new(on(0), 0.);
        let bond = DatedFixedBond::try_new(
            on(0),
            vec![],
            vec![DatedPrincipal {
                payment_date: on(730),
                face_repaid: face,
                amount,
            }],
        )
        .unwrap();
        let contract = DatedTreasuryFuture::new(
            on(0),
            lot,
            vec![TreasuryDeliverable {
                bond_id: 1,
                bond,
                conversion_factor: cf,
                delivery_dates: vec![on(97)],
            }],
        )
        .unwrap();
        let opps = [TreasuryDeliveryOpportunity::new(on(61), on(92), on(97))];
        let model = DatedGsrModel::constant(on(0), DC, 0.05, sigma, 10.).unwrap();
        PreparedTreasuryDeliveryWindow::new(&contract, &model, &curve, &DC, &opps).unwrap()
    };
    let cf = 1.01;
    for sigma in [0., 0.015] {
        let window = prepare(100., 100., cf, 100_000., sigma);
        let opts = GaussianEnvelopeOptions {
            abs_tolerance: 1e-12,
            max_intervals: 1,
        };
        let k = 0.01_f64;
        let v = window.value(k, opts).unwrap();
        assert_eq!(v.intervals, 1);
        assert_eq!(v.seller_npv_100, k.mul_add(cf, -100.));
        // Adding back 100 is exact by Sterbenz. FMA measures the lost invoice residue.
        let roundoff = k.mul_add(cf, -(100. + v.seller_npv_100)).abs();
        assert!(roundoff > 1e-18 && roundoff <= v.npv_100_error_bound);
        assert!(v.npv_100_error_bound <= opts.abs_tolerance);
        assert_eq!(
            window.value(k, opt(1e-18)),
            Err(TreasuryPhysicalError::Numerical)
        );
        let quote = window.fair_quote(opts).unwrap();
        assert_eq!((quote.evaluations, quote.intervals), (1, 1));
        assert!(quote.quote_100.mul_add(cf, -100.).abs() / cf <= quote.error_bound);
        assert!(quote.error_bound <= opts.abs_tolerance);
    }

    // Exact rational arithmetic on the binary64 inputs to K*CF−100*amount/face.
    // The small nonzero division residual survives cancellation of principal.
    let window = prepare(0.01, 0.00953, 0.505, 100., 0.);
    let k = 188.7128712871287;
    let v = window.value(k, opt(1e-28)).unwrap();
    assert_eq!(v.seller_npv_100, -3.2110686497016486e-15);
    assert!(v.npv_100_error_bound >= 1.7402221494996967e-31);
    assert!(v.npv_error_bound >= 1.7402221494996967e-31);
    assert_eq!(
        window.value(k, opt(1e-32)),
        Err(TreasuryPhysicalError::Numerical)
    );
}

fn zero_issue(id: u32, pay: i32, delivery: i32) -> TreasuryDeliverable {
    TreasuryDeliverable {
        bond_id: id,
        conversion_factor: 1.,
        delivery_dates: vec![on(delivery)],
        bond: DatedFixedBond::try_new(
            on(0),
            vec![],
            vec![DatedPrincipal {
                payment_date: on(pay),
                face_repaid: 100.,
                amount: 100.,
            }],
        )
        .unwrap(),
    }
}

#[test]
fn early_choice_survives_tiny_first_period_deviation() {
    let model = DatedGsrModel::new(
        on(0),
        DC,
        vec![on(365), on(731)],
        vec![1e-180, 0.01, 0.],
        vec![0., 0., -410.],
        731. / 365.,
    )
    .unwrap();
    let contract = DatedTreasuryFuture::new(
        on(0),
        100.,
        vec![zero_issue(1, 1096, 365), zero_issue(2, 731, 730)],
    )
    .unwrap();
    let opportunities = [
        TreasuryDeliveryOpportunity::same_day(on(365), on(365)),
        TreasuryDeliveryOpportunity::same_day(on(730), on(730)),
    ];
    let window = PreparedTreasuryDeliveryWindow::new(
        &contract,
        &model,
        &FlatForwardCurve::new(on(0), 0.),
        &DC,
        &opportunities,
    )
    .unwrap();
    let v = window.value(100., opt(1e-8)).unwrap();
    // In the day-731 measure the second bond is the numeraire. The
    // extra year's loading on the first bond leaves a Gaussian exchange.
    let width = 1e-180 * (410f64.exp_m1() / 410.);
    let expected = 100. * ql_math::erf(width / (8f64.sqrt()));
    contains(v.seller_npv_100, expected, v.npv_100_error_bound, 1e-14);
}

#[test]
fn explicit_numeraire_may_precede_later_curve_steps() {
    let now = day(2025, 1, 2);
    let delivery = now.add_days(365);
    let notice = now.add_days(300);
    let basket = holdout_basket(now, 100., &[delivery], true);
    let model = DatedGsrModel::new(
        now,
        DC,
        vec![now.add_days(730)],
        vec![0.015, 0.02],
        vec![0.1, 0.13],
        5.,
    )
    .unwrap();
    let curve = FlatForwardCurve::new(now, 0.035);
    let at = |horizon| {
        PreparedTreasuryDeliveryWindow::with_numeraire_time(
            &basket,
            &model,
            &curve,
            &DC,
            &[TreasuryDeliveryOpportunity::same_day(notice, delivery)],
            horizon,
        )
    };
    let v = at(1.).unwrap().value(100., opt(1e-8)).unwrap();
    let other = at(5.).unwrap().value(100., opt(1e-8)).unwrap();
    contains(
        v.seller_npv,
        other.seller_npv,
        v.npv_error_bound + other.npv_error_bound,
        1e-13,
    );
    assert!(matches!(
        at(1_f64.next_down()),
        Err(TreasuryQualityError::InvalidDates)
    ));
}

#[test]
fn one_day_deviation_can_be_smaller_than_the_minimum_volatility() {
    let sigma = f64::from_bits(1);
    let model = DatedGsrModel::new(
        on(0),
        DC,
        vec![on(1), on(366)],
        vec![sigma, 0., 0.],
        vec![0., -700., -47.],
        366. / 365.,
    )
    .unwrap();
    let contract = DatedTreasuryFuture::new(
        on(0),
        100.,
        vec![zero_issue(1, 731, 366), zero_issue(2, 367, 366)],
    )
    .unwrap();
    let window = PreparedTreasuryDeliveryWindow::new(
        &contract,
        &model,
        &FlatForwardCurve::new(on(0), 0.),
        &DC,
        &[TreasuryDeliveryOpportunity::same_day(on(1), on(366))],
    )
    .unwrap();
    let v = window.value(100., opt(1e-8)).unwrap();
    // Two equal forwards. The variance of their log ratio is the
    // squared difference between their loadings at issue election.
    let width = sigma * 700f64.exp() * (47f64.exp() - (47. / 365f64).exp()) / (47. * 365f64.sqrt());
    let expected = 100. * ql_math::erf(width / (8f64.sqrt()));
    contains(v.seller_npv_100, expected, v.npv_100_error_bound, 1e-13);
}
