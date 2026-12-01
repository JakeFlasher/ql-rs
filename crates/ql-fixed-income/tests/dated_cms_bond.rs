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
