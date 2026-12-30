use ql_ad::{Dual, Dual2};
use ql_curves::{FlatForwardCurve, RateIndex, SwapValuationDates};
use ql_fixed_income::*;
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder,
};
use std::collections::BTreeMap;
use std::sync::Arc;

fn near(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "mismatch: actual={actual:.16}, expected={expected:.16}, diff={:.3e}, tol={tol:.3e}",
        (actual - expected).abs()
    );
}

#[test]
fn cpp_quantlib_cms_rate_bond_hagan_and_linear_tsr_parity() {
    let cal = Arc::new(BitsetCalendar::target());
    let as_of = Date::from_ymd(2025, 5, 15).unwrap();
    let settle = Date::from_ymd(2025, 5, 19).unwrap(); // 2 TARGET business days after Thu 15 May 2025 -> Mon 19 May 2025
    let issue = Date::from_ymd(2024, 5, 15).unwrap();
    let maturity = Date::from_ymd(2029, 5, 15).unwrap();
    let dc_curve = DayCounter::Act365Fixed;

    let curve = FlatForwardCurve::new(as_of, 0.04);
    let euribor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let swap10y = CmsSwapIndex::euribor_isda_fix_a(Period::Years(10), euribor6m).unwrap();

    let sched = ScheduleBuilder::new(issue, maturity, Period::Years(1), cal.clone())
        .convention(Bdc::Following)
        .termination_convention(Bdc::Following)
        .rule(DateGenerationRule::Backward)
        .try_build()
        .unwrap();

    let mut terms =
        DatedCmsBondTerms::plain(issue, 10_000.0, swap10y.clone(), DayCounter::Thirty360Us);
    terms.fixing_days = Some(2);
    terms.gearings = vec![1.2];
    terms.spreads = vec![0.005];
    terms.caps = vec![Some(0.075)];
    terms.floors = vec![Some(0.025)];

    let cms_bond = DatedCmsRateBond::from_schedule(&sched, Period::Years(1), terms).unwrap();

    let mut fixings = BTreeMap::new();
    fixings.insert(Date::from_ymd(2025, 5, 13).unwrap(), 0.0385);

    let dates = SwapValuationDates {
        settlement: settle,
        npv_date: as_of,
        include_settlement_payments: false,
    };

    // (a) AnalyticHaganPricer(Standard), Lognormal 20%
    let ln_vol = CmsSwaptionVol::lognormal(0.20, dc_curve.clone());
    let val_std_ln = cms_bond
        .value_single_curve(
            as_of,
            dates,
            &curve,
            &dc_curve,
            &fixings,
            &CmsCouponPricer::hagan_standard(ln_vol.clone()),
        )
        .unwrap();
    near(val_std_ln.npv, 10_442.414_135_488_43, 1e-8);
    near(val_std_ln.dirty_price, 104.469_926_355_293_1, 1e-10);
    near(val_std_ln.clean_price, 104.413_037_466_404_2, 1e-10);
    near(val_std_ln.accrued_per_100, 0.056_888_888_888_888_88, 1e-12);
    near(
        val_std_ln.coupon_valuations[1].coupon_rate,
        0.054_148_771_708_349_08,
        1e-12,
    );
    near(
        val_std_ln.coupon_valuations[1].convexity_adjustment,
        0.000_271_335_636_731_068_2,
        1e-12,
    );
    near(
        val_std_ln.coupon_valuations[1].swaplet_rate,
        0.054_338_883_562_228_13,
        1e-12,
    );

    // (b) AnalyticHaganPricer(ExactYield), Lognormal 20%
    let val_exact_ln = cms_bond
        .value_single_curve(
            as_of,
            dates,
            &curve,
            &dc_curve,
            &fixings,
            &CmsCouponPricer::hagan_exact_yield(ln_vol),
        )
        .unwrap();
    near(val_exact_ln.clean_price, 104.413_010_651_054_4, 1e-10);
    near(
        val_exact_ln.coupon_valuations[1].coupon_rate,
        0.054_148_312_080_593_92,
        1e-12,
    );

    // (c) AnalyticHaganPricer(NonParallelShifts, mr = 0.03), Normal 85 bps
    let norm_vol = CmsSwaptionVol::normal(0.0085, dc_curve.clone());
    let val_nps_norm = cms_bond
        .value_single_curve(
            as_of,
            dates,
            &curve,
            &dc_curve,
            &fixings,
            &CmsCouponPricer::new(
                norm_vol.clone(),
                CmsPricerModel::HaganAnalytic(HaganYieldCurveModel::NonParallelShifts {
                    mean_reversion: 0.03,
                }),
            ),
        )
        .unwrap();
    near(val_nps_norm.npv, 10_458.009_854_467_54, 1e-8);
    near(val_nps_norm.clean_price, 104.569_063_035_977_1, 1e-10);

    // (d) LinearTsrPricer(mr = 0.03), Normal 85 bps & ShiftedLognormal(vol=15%, shift=2%)
    let val_ltsr_norm = cms_bond
        .value_single_curve(
            as_of,
            dates,
            &curve,
            &dc_curve,
            &fixings,
            &CmsCouponPricer::linear_tsr(norm_vol.clone(), 0.03),
        )
        .unwrap();
    near(val_ltsr_norm.npv, 10_457.320_471_322_52, 1e-4);
    near(val_ltsr_norm.clean_price, 104.562_166_181_910_9, 1e-6);

    let shifted_vol = CmsSwaptionVol::shifted_lognormal(0.15, 0.02, dc_curve.clone());
    let val_ltsr_shift = cms_bond
        .value_single_curve(
            as_of,
            dates,
            &curve,
            &dc_curve,
            &fixings,
            &CmsCouponPricer::linear_tsr(shifted_vol, 0.03),
        )
        .unwrap();
    near(val_ltsr_shift.npv, 10_442.462_250_708_3, 1e-4);
    near(val_ltsr_shift.clean_price, 104.413_518_829_565_2, 1e-6);

    // (e) In-arrears CMS bond (mid-coupon accrued uses projected convexity-adjusted rate!)
    let mut arrears_terms =
        DatedCmsBondTerms::plain(issue, 10_000.0, swap10y, DayCounter::Thirty360Us);
    arrears_terms.fixing_days = Some(2);
    arrears_terms.in_arrears = true;
    let cms_arrears =
        DatedCmsRateBond::from_schedule(&sched, Period::Years(1), arrears_terms).unwrap();
    let val_arrears = cms_arrears
        .value_single_curve(
            as_of,
            dates,
            &curve,
            &dc_curve,
            &BTreeMap::new(),
            &CmsCouponPricer::hagan_standard(norm_vol),
        )
        .unwrap();
    near(val_arrears.dirty_price, 100.361_895_928_623_5, 1e-10);
    near(val_arrears.clean_price, 100.316_116_644_494_1, 1e-10);
    near(val_arrears.accrued_per_100, 0.045_779_284_129_395_27, 1e-12);
}

#[test]
fn cms_optionlet_put_call_parity_convexity_monotonicity_and_dual_ad() {
    let cal = Arc::new(BitsetCalendar::target());
    let as_of = Date::from_ymd(2025, 1, 15).unwrap();
    let dc = DayCounter::Act365Fixed;
    let euribor6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let swap10y = CmsSwapIndex::euribor_isda_fix_a(Period::Years(10), euribor6m).unwrap();

    let start = Date::from_ymd(2026, 1, 15).unwrap();
    let end = Date::from_ymd(2027, 1, 15).unwrap();
    let curve = FlatForwardCurve::new(as_of, 0.035);
    let empty = BTreeMap::new();

    // 1. Optionlet Put-Call Parity: caplet_rate(K) - floorlet_rate(K) == swaplet_rate - K
    for strike in [-0.01, 0.015, 0.035, 0.055, 0.09] {
        let capped = DatedCmsBondCoupon::try_new(
            &swap10y,
            start,
            end,
            None,
            end,
            None,
            DayCounter::Thirty360Us,
            Some(2),
            Bdc::Preceding,
            100.0,
            1.0,
            0.0,
            Some(strike),
            None,
            false,
        )
        .unwrap();
        let floored = DatedCmsBondCoupon::try_new(
            &swap10y,
            start,
            end,
            None,
            end,
            None,
            DayCounter::Thirty360Us,
            Some(2),
            Bdc::Preceding,
            100.0,
            1.0,
            0.0,
            None,
            Some(strike),
            false,
        )
        .unwrap();

        let models = [
            CmsCouponPricer::hagan_standard(CmsSwaptionVol::normal(0.009, dc.clone())),
            CmsCouponPricer::linear_tsr(
                CmsSwaptionVol::shifted_lognormal(0.18, 0.03, dc.clone()),
                0.04,
            ),
        ];
        for pricer in &models {
            let vc = capped
                .evaluate(as_of, &curve, &curve, &curve, &dc, as_of, &empty, pricer)
                .unwrap();
            let vf = floored
                .evaluate(as_of, &curve, &curve, &curve, &dc, as_of, &empty, pricer)
                .unwrap();
            near(
                vc.caplet_rate - vf.floorlet_rate,
                vc.swaplet_rate - strike,
                1e-14,
            );
        }
    }

    // 2. Convexity adjustment sign & monotonicity wrt volatility, in-arrears, and mean reversion
    let cpn_adv = DatedCmsBondCoupon::try_new(
        &swap10y,
        start,
        end,
        None,
        end,
        None,
        DayCounter::Thirty360Us,
        Some(2),
        Bdc::Preceding,
        100.0,
        1.0,
        0.0,
        None,
        None,
        false,
    )
    .unwrap();
    let cpn_arr = DatedCmsBondCoupon::try_new(
        &swap10y,
        start,
        end,
        None,
        end,
        None,
        DayCounter::Thirty360Us,
        Some(2),
        Bdc::Preceding,
        100.0,
        1.0,
        0.0,
        None,
        None,
        true,
    )
    .unwrap();

    let v0 = cpn_adv
        .evaluate(
            as_of,
            &curve,
            &curve,
            &curve,
            &dc,
            as_of,
            &empty,
            &CmsCouponPricer::linear_tsr(CmsSwaptionVol::normal(0.0, dc.clone()), 0.02),
        )
        .unwrap();
    let v_low = cpn_adv
        .evaluate(
            as_of,
            &curve,
            &curve,
            &curve,
            &dc,
            as_of,
            &empty,
            &CmsCouponPricer::linear_tsr(CmsSwaptionVol::normal(0.006, dc.clone()), 0.02),
        )
        .unwrap();
    let v_high = cpn_adv
        .evaluate(
            as_of,
            &curve,
            &curve,
            &curve,
            &dc,
            as_of,
            &empty,
            &CmsCouponPricer::linear_tsr(CmsSwaptionVol::normal(0.012, dc.clone()), 0.02),
        )
        .unwrap();
    let v_arr = cpn_arr
        .evaluate(
            as_of,
            &curve,
            &curve,
            &curve,
            &dc,
            as_of,
            &empty,
            &CmsCouponPricer::linear_tsr(CmsSwaptionVol::normal(0.012, dc.clone()), 0.02),
        )
        .unwrap();
    let v_high_mr = cpn_adv
        .evaluate(
            as_of,
            &curve,
            &curve,
            &curve,
            &dc,
            as_of,
            &empty,
            &CmsCouponPricer::linear_tsr(CmsSwaptionVol::normal(0.012, dc.clone()), 0.15),
        )
        .unwrap();

    near(v0.convexity_adjustment, 0.0, 1e-16);
    assert!(0.0 < v_low.convexity_adjustment);
    assert!(v_low.convexity_adjustment < v_high.convexity_adjustment);
    assert!(v_high.convexity_adjustment < v_arr.convexity_adjustment);
    // Holding terminal swaption volatility fixed, higher Hull-White/GSR mean reversion
    // concentrates short-rate volatility at the front end, increasing Linear-TSR `a_tsr`.
    assert!(v_high.convexity_adjustment < v_high_mr.convexity_adjustment);

    // 3. Dual<4> and Dual2<2> sensitivities wrt (forward_rate, discount_rate, vol, mean_reversion)
    let issue_fwd = Date::from_ymd(2025, 1, 20).unwrap(); // 1st fixing = 2025-01-16 > as_of
    let sched = ScheduleBuilder::new(
        issue_fwd,
        Date::from_ymd(2028, 1, 20).unwrap(),
        Period::Years(1),
        cal,
    )
    .convention(Bdc::Following)
    .termination_convention(Bdc::Following)
    .rule(DateGenerationRule::Backward)
    .try_build()
    .unwrap();
    let mut terms = DatedCmsBondTerms::plain(issue_fwd, 100.0, swap10y, DayCounter::Thirty360Us);
    terms.caps = vec![Some(0.06)];
    terms.floors = vec![Some(0.02)];
    let bond = DatedCmsRateBond::from_schedule(&sched, Period::Years(1), terms).unwrap();

    let price_dual4 = |rf: Dual<4>, rd: Dual<4>, vol: Dual<4>, mr: Dual<4>| -> Dual<4> {
        let fwd = FlatForwardCurve::new(as_of, rf);
        let dsc = FlatForwardCurve::new(as_of, rd);
        let pricer = CmsCouponPricer::linear_tsr(
            CmsSwaptionVol::shifted_lognormal(vol, Dual::from_value(0.02), dc.clone()),
            mr,
        );
        bond.clean_price(as_of, issue_fwd, &fwd, &dsc, &dsc, &dc, &empty, &pricer)
            .unwrap()
    };

    let base_inputs = [0.036_f64, 0.032, 0.16, 0.03];
    let ad = price_dual4(
        Dual::variable(base_inputs[0], 0),
        Dual::variable(base_inputs[1], 1),
        Dual::variable(base_inputs[2], 2),
        Dual::variable(base_inputs[3], 3),
    );

    let price_f64 = |x: [f64; 4]| -> f64 {
        let fwd = FlatForwardCurve::new(as_of, x[0]);
        let dsc = FlatForwardCurve::new(as_of, x[1]);
        let pricer = CmsCouponPricer::linear_tsr(
            CmsSwaptionVol::shifted_lognormal(x[2], 0.02, dc.clone()),
            x[3],
        );
        bond.clean_price(as_of, issue_fwd, &fwd, &dsc, &dsc, &dc, &empty, &pricer)
            .unwrap()
    };

    let h = 1e-6;
    for lane in 0..4 {
        let mut xp = base_inputs;
        let mut xm = base_inputs;
        xp[lane] += h;
        xm[lane] -= h;
        let fd = (price_f64(xp) - price_f64(xm)) / (2.0 * h);
        near(ad.d[lane], fd, 1e-6);
    }

    // Second-order Dual2<2> convexity wrt (forward_rate, vol)
    let d2 = {
        let fwd = FlatForwardCurve::new(as_of, Dual2::<2>::variable(base_inputs[0], 0));
        let dsc = FlatForwardCurve::new(as_of, Dual2::<2>::from_value(base_inputs[1]));
        let pricer = CmsCouponPricer::hagan_standard(CmsSwaptionVol::normal(
            Dual2::<2>::variable(0.0085, 1),
            dc.clone(),
        ));
        bond.dirty_price(as_of, issue_fwd, &fwd, &dsc, &dsc, &dc, &empty, &pricer)
            .unwrap()
    };
    let f_d1 = |rf: f64, v: f64| -> [f64; 2] {
        let fwd = FlatForwardCurve::new(as_of, Dual::<2>::variable(rf, 0));
        let dsc = FlatForwardCurve::new(as_of, Dual::<2>::from_value(base_inputs[1]));
        let pricer = CmsCouponPricer::hagan_standard(CmsSwaptionVol::normal(
            Dual::<2>::variable(v, 1),
            dc.clone(),
        ));
        bond.dirty_price(as_of, issue_fwd, &fwd, &dsc, &dsc, &dc, &empty, &pricer)
            .unwrap()
            .d
    };
    let hr = 1e-6;
    let hv = 1e-7;
    let fd_rr =
        (f_d1(base_inputs[0] + hr, 0.0085)[0] - f_d1(base_inputs[0] - hr, 0.0085)[0]) / (2.0 * hr);
    let fd_rv =
        (f_d1(base_inputs[0], 0.0085 + hv)[0] - f_d1(base_inputs[0], 0.0085 - hv)[0]) / (2.0 * hv);
    let fd_vv =
        (f_d1(base_inputs[0], 0.0085 + hv)[1] - f_d1(base_inputs[0], 0.0085 - hv)[1]) / (2.0 * hv);
    near(d2.d2[0][0], fd_rr, 1e-5);
    near(d2.d2[0][1], fd_rv, 1e-4);
    near(d2.d2[1][1], fd_vv, 1e-3);
}

fn annual_index(tenor: Period, fixed: Period) -> Result<CmsSwapIndex, DatedCmsBondError> {
    CmsSwapIndex::try_new(
        "annual",
        tenor,
        0,
        Arc::new(BitsetCalendar::null_calendar()),
        fixed,
        Bdc::Unadjusted,
        DayCounter::Act365Fixed,
        None,
    )
}

#[test]
fn cms_rejects_unrepresentable_month_counts() {
    let overflow = Period::Years(i32::MAX);
    let year = Period::Years(1);
    for (tenor, fixed) in [(overflow, year), (year, overflow)] {
        assert!(matches!(
            annual_index(tenor, fixed),
            Err(DatedCmsBondError::InvalidTerms(_))
        ));
    }
}

#[test]
fn cms_curve_origin_and_ex_coupon_accrual_are_zero_on_equal_dates() {
    let index = annual_index(Period::Years(1), Period::Years(1)).unwrap();
    let start = Date::from_ymd(2025, 1, 1).unwrap();
    let end = Date::from_ymd(2026, 1, 1).unwrap();
    let pay = end.add_days(7);
    let pricer =
        CmsCouponPricer::hagan_standard(CmsSwaptionVol::normal(0., DayCounter::Act365Fixed));
    for dc in [DayCounter::Act360, DayCounter::Act360IncludeLast] {
        let curve = FlatForwardCurve::new(start, 0.06);
        let rate = index
            .forecast_swap_rate(start, &curve, &curve, &dc)
            .unwrap();
        near(
            rate,
            (0.06 * dc.year_fraction(start, end, None, None)).exp_m1(),
            1e-14,
        );

        let c = DatedCmsBondCoupon::try_new(
            &index,
            start,
            end,
            None,
            pay,
            Some(end.add_days(-2)),
            dc.clone(),
            Some(0),
            Bdc::Preceding,
            100.,
            1.,
            0.,
            None,
            None,
            false,
        )
        .unwrap();
        let bond = DatedCmsRateBond::try_new(
            start,
            vec![c.clone()],
            vec![ql_instruments::DatedPrincipal {
                payment_date: pay,
                face_repaid: 100.,
                amount: 100.,
            }],
        )
        .unwrap();
        let price = |date| {
            bond.value_single_curve(
                date,
                SwapValuationDates::at(date),
                &FlatForwardCurve::new(date, 0.),
                &dc,
                &BTreeMap::new(),
                &pricer,
            )
        };
        assert!(matches!(
            price(end.add_days(-1)),
            Err(DatedCmsBondError::MissingFixing(_))
        ));
        for date in [end, end.add_days(1)] {
            assert_eq!(c.accrued_period(date), 0.);
            let v = price(date).unwrap();
            assert_eq!((v.clean_price, v.accrued_amount), (100., 0.));
        }
    }
}

#[test]
fn linear_tsr_has_no_time_from_fixing_to_same_day_payment() {
    let index = annual_index(Period::Years(1), Period::Years(1)).unwrap();
    let start = Date::from_ymd(2025, 1, 1).unwrap();
    let pay = Date::from_ymd(2026, 1, 1).unwrap();
    let coupon = DatedCmsBondCoupon::try_new(
        &index,
        start,
        pay,
        None,
        pay,
        None,
        DayCounter::Act365Fixed,
        Some(0),
        Bdc::Preceding,
        100.,
        1.,
        0.,
        None,
        None,
        true,
    )
    .unwrap();
    let curve = FlatForwardCurve::new(start, 0.);
    for clock in [DayCounter::Act360, DayCounter::Act360IncludeLast] {
        let pricer = CmsCouponPricer::linear_tsr(CmsSwaptionVol::normal(0.02, clock.clone()), 0.);
        let v = coupon
            .evaluate(
                start,
                &curve,
                &curve,
                &curve,
                &DayCounter::Act365Fixed,
                start,
                &BTreeMap::new(),
                &pricer,
            )
            .unwrap();
        // One annual fixed payment at zero rates gives unit annuity and
        // unit linear slope when G(fixing, payment) = G(fixing, fixing) = 0.
        near(
            v.convexity_adjustment,
            0.02 * 0.02 * clock.year_fraction(start, pay, None, None),
            1e-15,
        );
    }
}

#[test]
fn hagan_cms_convexity_and_rate_risk_are_regular_through_zero() {
    use ql_ad::Real;
    type D = Dual2<1>;
    let c = D::from_value;
    let start = Date::from_ymd(2025, 1, 1).unwrap();
    let pay = Date::from_ymd(2026, 1, 1).unwrap();
    let dc = DayCounter::Act365Fixed;
    for years in [1, 2] {
        let index = annual_index(Period::Years(years), Period::Years(1)).unwrap();
        let coupon = DatedCmsBondCoupon::try_new(
            &index,
            start,
            pay,
            None,
            pay,
            None,
            dc.clone(),
            Some(0),
            Bdc::Preceding,
            100.,
            1.,
            0.,
            None,
            None,
            true,
        )
        .unwrap();
        for r in [0., 1e-14, -1e-9, -0.025, 0.04] {
            let rate = D::variable(r, 0);
            let curve = FlatForwardCurve::new(start, rate);
            let u = rate.exp();
            // The fixing and coupon payment coincide. With u=1+S and
            // annual periods the inverse annuity is u or u²/(u+1).
            let ratio = if years == 1 {
                c(1.) / u
            } else {
                (u + 2.) / (u * (u + 1.))
            };
            let expected = ratio * 0.0004;
            for yc in [
                HaganYieldCurveModel::Standard,
                HaganYieldCurveModel::ExactYield,
                HaganYieldCurveModel::ParallelShifts,
                HaganYieldCurveModel::NonParallelShifts {
                    mean_reversion: c(if years == 1 { 0.05 } else { 0. }),
                },
            ] {
                let pricer = CmsCouponPricer::new(
                    CmsSwaptionVol::normal(c(0.02), dc.clone()),
                    CmsPricerModel::HaganAnalytic(yc),
                );
                let adjustment = coupon
                    .evaluate(
                        start,
                        &curve,
                        &curve,
                        &curve,
                        &dc,
                        start,
                        &BTreeMap::new(),
                        &pricer,
                    )
                    .unwrap()
                    .convexity_adjustment;
                near(adjustment.val, expected.val, 2e-15);
                near(adjustment.d1[0], expected.d1[0], 2e-14);
                near(adjustment.d2[0][0], expected.d2[0][0], 2e-13);
            }
        }
    }
}

#[test]
fn cms_caps_retain_zero_volatility_convexity_in_normal_and_shifted_black() {
    type D = Dual2<1>;
    let c = D::from_value;
    let start = Date::from_ymd(2025, 1, 1).unwrap();
    let pay = Date::from_ymd(2026, 1, 1).unwrap();
    let dc = DayCounter::Act365Fixed;
    let index = annual_index(Period::Years(1), Period::Years(1)).unwrap();
    let curve = FlatForwardCurve::new(start, c(0.));
    for k in [0., -0.025] {
        let coupon = DatedCmsBondCoupon::try_new(
            &index,
            start,
            pay,
            None,
            pay,
            None,
            dc.clone(),
            Some(0),
            Bdc::Preceding,
            100.,
            1.,
            0.,
            Some(k),
            None,
            true,
        )
        .unwrap();
        for v in [0., 1e-14] {
            let sigma = D::variable(v, 0);
            for (vol, level) in [
                (CmsSwaptionVol::normal(sigma, dc.clone()), 1.),
                (
                    CmsSwaptionVol::shifted_lognormal(sigma, c(0.1), dc.clone()),
                    0.1,
                ),
            ] {
                let pricer = CmsCouponPricer::linear_tsr(vol, c(0.));
                let out = coupon
                    .evaluate(
                        start,
                        &curve,
                        &curve,
                        &curve,
                        &dc,
                        start,
                        &BTreeMap::new(),
                        &pricer,
                    )
                    .unwrap();
                // The ATM caplet receives half the second-order CMS adjustment.
                if k == 0. {
                    near(
                        out.caplet_rate.d1[0],
                        level / std::f64::consts::TAU.sqrt(),
                        2e-14,
                    );
                    near(out.caplet_rate.d2[0][0], level * level, 2e-13);
                    if v > 0. {
                        near(
                            out.caplet_rate.val / v,
                            level / std::f64::consts::TAU.sqrt(),
                            2e-14,
                        );
                    }
                } else {
                    near(out.coupon_rate.val, k, 1e-15);
                    near(out.coupon_rate.d2[0][0], 0., 2e-13);
                }
            }
        }
    }
}

#[test]
fn long_parallel_cms_shift_preserves_dual_curve_cash_rates() {
    let start = Date::from_ymd(2025, 1, 1).unwrap();
    let pay = Date::from_ymd(2026, 1, 1).unwrap();
    let dc = DayCounter::Act365Fixed;
    let index = annual_index(Period::Years(40), Period::Years(1)).unwrap();
    let coupon = DatedCmsBondCoupon::try_new(
        &index,
        start,
        pay,
        None,
        pay,
        None,
        dc.clone(),
        Some(0),
        Bdc::Preceding,
        100.,
        1.,
        0.,
        None,
        None,
        true,
    )
    .unwrap();
    let discount = FlatForwardCurve::new(start, 0.01);
    let pricer = CmsCouponPricer::new(
        CmsSwaptionVol::normal(0.02, dc.clone()),
        CmsPricerModel::HaganAnalytic(HaganYieldCurveModel::ParallelShifts),
    );
    // Independent high-precision repricing under a flat parallel-shifted yield.
    for (forward_rate, expected) in [(0.03, 0.009216036533540542), (-0.02, 0.005005878853229278)] {
        let v = coupon
            .evaluate(
                start,
                &FlatForwardCurve::new(start, forward_rate),
                &discount,
                &discount,
                &dc,
                start,
                &BTreeMap::new(),
                &pricer,
            )
            .unwrap();
        near(v.convexity_adjustment, expected, 2e-14);
    }
}

#[test]
fn cms_cash_is_checked_for_fixed_historical_and_live_coupons() {
    let index = annual_index(Period::Years(1), Period::Years(1)).unwrap();
    let start = Date::from_ymd(2025, 1, 1).unwrap();
    let end = start.add_months(24, false);
    let dc = DayCounter::Act365Fixed;
    let pricer = CmsCouponPricer::hagan_standard(CmsSwaptionVol::normal(0., dc.clone()));
    let mut coupon = DatedCmsBondCoupon::try_new(
        &index,
        start,
        end,
        None,
        end,
        None,
        dc.clone(),
        Some(0),
        Bdc::Preceding,
        1e308,
        1.,
        0.02,
        None,
        None,
        false,
    )
    .unwrap();
    let fixings = BTreeMap::from([(start, 0.)]);
    for as_of in [start, start.add_days(-1)] {
        let curve = FlatForwardCurve::new(as_of, 0.);
        let eval = |c: &DatedCmsBondCoupon| {
            c.evaluate(as_of, &curve, &curve, &curve, &dc, as_of, &fixings, &pricer)
        };
        for gearing in [0., 1.] {
            coupon.gearing = gearing;
            coupon.spread = 1.;
            assert!(matches!(
                eval(&coupon),
                Err(DatedCmsBondError::NonFiniteValue)
            ));
            coupon.spread = 0.02;
            let v = eval(&coupon).unwrap();
            near(v.expected_amount / 1e308, 0.04, 1e-14);
            assert_eq!(v.discounted_pv, v.expected_amount);
        }
    }
}

#[test]
fn an_irregular_frequency_in_a_one_payment_swap_has_one_coupon_in_hagan_g() {
    let a = Date::from_ymd(2025, 1, 1).unwrap();
    let b = a.add_days(365);
    let dc = DayCounter::Thirty360Euro;
    let flat = FlatForwardCurve::new(a, 0.);
    for months in [5, 12, 18] {
        let tenor = Period::Months(months);
        let index = CmsSwapIndex::try_new(
            "single payment",
            tenor,
            0,
            Arc::new(BitsetCalendar::null_calendar()),
            tenor,
            Bdc::Unadjusted,
            dc.clone(),
            None,
        )
        .unwrap();
        let c = DatedCmsBondCoupon::try_new(
            &index,
            a,
            b,
            None,
            b,
            None,
            dc.clone(),
            Some(0),
            Bdc::Preceding,
            100.,
            1.,
            0.,
            None,
            None,
            true,
        )
        .unwrap();
        let vol = CmsSwaptionVol::normal(0.02, dc.clone());
        for p in [
            CmsCouponPricer::hagan_standard(vol.clone()),
            CmsCouponPricer::hagan_exact_yield(vol),
        ] {
            let v = c
                .evaluate(a, &flat, &flat, &flat, &dc, a, &BTreeMap::new(), &p)
                .unwrap();
            // The fixing and coupon pay together, so G(S) = (1 + tau S) / tau.
            near(
                v.convexity_adjustment,
                0.02 * 0.02 * f64::from(months) / 12.,
                1e-16,
            );
        }
    }
}

#[test]
fn cms_fixed_spread_and_zero_width_collar_keep_the_contractual_rate_and_no_risk() {
    let a = Date::from_ymd(2025, 1, 1).unwrap();
    let b = a.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let index = annual_index(Period::Years(2), Period::Years(1)).unwrap();
    let mut c = DatedCmsBondCoupon::try_new(
        &index,
        a,
        b,
        None,
        b,
        None,
        dc.clone(),
        Some(0),
        Bdc::Preceding,
        100.,
        0.,
        0.02,
        None,
        None,
        true,
    )
    .unwrap();
    let curve = FlatForwardCurve::new(a, Dual2::<1>::variable(0., 0));
    let eval = |c: &DatedCmsBondCoupon, v| {
        c.evaluate(
            a,
            &curve,
            &curve,
            &curve,
            &dc,
            a,
            &BTreeMap::new(),
            &CmsCouponPricer::hagan_standard(v),
        )
    };
    let black = CmsSwaptionVol::lognormal(Dual2::from_value(0.2), dc.clone());
    let fixed = eval(&c, black).unwrap();
    assert_eq!(
        fixed.coupon_rate.into_parts(),
        Dual2::from_value(0.02).into_parts()
    );
    assert_eq!(
        fixed.expected_amount.into_parts(),
        Dual2::from_value(2.).into_parts()
    );
    c.floor = Some(1e-18);
    c.cap = c.floor;
    for g in [1., -1.] {
        c.gearing = g;
        let normal = CmsSwaptionVol::normal(Dual2::from_value(0.25), dc.clone());
        let v = eval(&c, normal).unwrap();
        assert_eq!(
            v.coupon_rate.into_parts(),
            Dual2::from_value(1e-18).into_parts()
        );
    }
}

#[test]
fn cms_coupon_rechecks_mutable_terms_and_observes_its_fixing_by_payment() {
    let a = Date::from_ymd(2025, 1, 1).unwrap();
    let b = a.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let index = annual_index(Period::Years(2), Period::Years(1)).unwrap();
    let make = |pay| {
        DatedCmsBondCoupon::try_new(
            &index,
            a,
            b,
            None,
            pay,
            None,
            dc.clone(),
            Some(0),
            Bdc::Preceding,
            100.,
            1.,
            0.,
            None,
            None,
            true,
        )
    };
    assert!(matches!(
        make(b.add_days(-1)),
        Err(DatedCmsBondError::InvalidTerms(_))
    ));
    let curve = FlatForwardCurve::new(a, 0.02);
    let p = CmsCouponPricer::hagan_standard(CmsSwaptionVol::normal(0., dc.clone()));
    let c = make(b).unwrap();
    let mut rows = vec![c; 4];
    rows[0].notional = -100.;
    rows[1].accrual_fraction = 0.;
    rows[2].fixing_date = b.add_days(-1);
    rows[3].cap = Some(0.);
    rows[3].floor = Some(1.);
    for c in rows {
        assert!(matches!(
            c.evaluate(a, &curve, &curve, &curve, &dc, a, &BTreeMap::new(), &p),
            Err(DatedCmsBondError::InvalidTerms(_))
        ));
    }
}

#[test]
fn failed_cms_forecast_rolls_back_swap_discount_nodes() {
    use ql_ad::{Real, TapeScope, TapeVar};
    let guard = TapeScope::guard();
    let a = Date::from_ymd(2025, 1, 1).unwrap();
    let index = annual_index(Period::Years(2), Period::Years(1)).unwrap();
    let r = TapeScope::with_active(|tx| tx.input(0.02));
    let discount = FlatForwardCurve::new(a, r);
    let forward = FlatForwardCurve::new(a, TapeVar::from_f64(10000.));
    let before = TapeScope::with_active(|tx| tx.len());
    assert!(matches!(
        index.forecast_swap_rate(a, &forward, &discount, &DayCounter::Act365Fixed),
        Err(DatedCmsBondError::NonFiniteValue)
    ));
    assert_eq!(guard.stop().unwrap().len(), before);
}

#[test]
fn cms_price_denominator_follows_the_entitled_principal() {
    use ql_instruments::DatedPrincipal;
    let a = Date::from_ymd(2025, 1, 1).unwrap();
    let b = a.add_days(365);
    let c = b.add_days(365);
    let principal = |payment_date, face_repaid| DatedPrincipal {
        payment_date,
        face_repaid,
        amount: face_repaid,
    };
    let bond =
        DatedCmsRateBond::try_new(a, vec![], vec![principal(b, 75.), principal(c, 25.)]).unwrap();
    let dc = DayCounter::Act365Fixed;
    let p = CmsCouponPricer::hagan_standard(CmsSwaptionVol::normal(0., dc.clone()));
    for (settlement, include, cash) in [(b, false, 25.), (b, true, 100.), (c, true, 25.)] {
        let dates = SwapValuationDates {
            settlement,
            npv_date: a,
            include_settlement_payments: include,
        };
        let mark = bond
            .value_single_curve(
                a,
                dates,
                &FlatForwardCurve::new(a, 0.),
                &dc,
                &BTreeMap::new(),
                &p,
            )
            .unwrap();
        assert_eq!(mark.npv, cash);
        assert_eq!(mark.dirty_price, 100.);
    }
    assert!(
        DatedCmsRateBond::try_new(a, vec![], vec![principal(b, 1e308), principal(c, 1e308)])
            .is_err()
    );
}
