mod common;
use common::{d, near};
use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{FlatForwardCurve, TodayFixing, YieldTermStructure};
use ql_fx::{
    DatedFxKikoBarrierOption, DatedMtmResetXccyBasisSwap, DatedMtmResetXccyFixFloatSwap,
    FxKikoError, FxKikoTriggerStyle, FxOptionSide, FxVolTimeWeighting, FxVolTimeWeightingError,
    MtmResetFixedLegRole, MtmResetLegScheduleConfig, MtmResetSwapScheduleSpec,
    MtmResetXccyBasisHelper, MtmResetXccyBasisQuoteSide, MtmResetXccyDirection, MtmResetXccyError,
    MtmResetXccyMarket,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DayCounter as Dc, Period, ScheduleBuilder,
    Thirty360Convention,
};
use std::collections::BTreeMap;
use std::sync::Arc;

fn make_sched(
    start: Date,
    tenor: Period,
    freq: Period,
    cal: &Arc<BitsetCalendar>,
) -> ql_time::Schedule {
    ScheduleBuilder::from_tenor(start, tenor, freq, cal.clone())
        .unwrap()
        .convention(Bdc::ModifiedFollowing)
        .try_build()
        .unwrap()
}

fn leg_cfg<'a>(cal: &'a BitsetCalendar, dc: Dc, fixing_days: u32) -> MtmResetLegScheduleConfig<'a> {
    MtmResetLegScheduleConfig {
        accrual_dc: dc,
        rate_fixing_days: fixing_days,
        rate_fixing_calendar: cal,
        payment_lag_days: 0,
        payment_calendar: cal,
        payment_bdc: Bdc::ModifiedFollowing,
    }
}

#[test]
fn mtm_reset_xccy_basis_zero_npv_decomposition_and_fair_spread_roundtrips() {
    let as_of = d(2025, 3, 17);
    let cal = Arc::new(BitsetCalendar::target());
    let spot_date = cal
        .try_advance(as_of, Period::Days(2), Bdc::Following, false)
        .unwrap();
    let empty_fix = BTreeMap::new();

    // 1. Single-curve collateral parity: P_{d,disc} == P_{d,proj}, P_{f,xccy} == P_{f,proj}, spreads = 0.
    //    Both spot-starting (t_0 = as_of) and T+2 forward-starting swaps must have identically zero NPV.
    for (start, sp_date, lag) in [(as_of, as_of, 0u32), (spot_date, spot_date, 2u32)] {
        let f_sched = make_sched(start, Period::Years(3), Period::Months(3), &cal);
        let d_sched = make_sched(start, Period::Years(3), Period::Months(6), &cal);
        let f_cfg = leg_cfg(&cal, Dc::Act360, lag);
        let d_cfg = leg_cfg(&cal, Dc::Act360, lag);
        let spec = MtmResetSwapScheduleSpec {
            foreign_schedule: &f_sched,
            foreign_cfg: &f_cfg,
            domestic_schedule: &d_sched,
            domestic_cfg: &d_cfg,
            fx_fixing_days: lag,
            fx_fixing_calendar: &cal,
        };
        let dom_curve = FlatForwardCurve::new(as_of, 0.042);
        let for_curve = FlatForwardCurve::new(as_of, 0.024);
        let mkt = MtmResetXccyMarket {
            as_of,
            spot_date: sp_date,
            spot_fx: 1.12,
            domestic_discount: &dom_curve,
            domestic_discount_dc: Dc::Act365Fixed,
            domestic_projection: &dom_curve,
            domestic_projection_dc: Dc::Act365Fixed,
            foreign_xccy_discount: &for_curve,
            foreign_xccy_discount_dc: Dc::Act365Fixed,
            foreign_projection: &for_curve,
            foreign_projection_dc: Dc::Act365Fixed,
            fx_fixings: &empty_fix,
            domestic_rate_fixings: &empty_fix,
            foreign_rate_fixings: &empty_fix,
            today_fixing: TodayFixing::Forecast,
            include_settlement_payments: true,
        };
        for dir in [
            MtmResetXccyDirection::PayForeignReceiveDomestic,
            MtmResetXccyDirection::ReceiveForeignPayDomestic,
        ] {
            let swap =
                DatedMtmResetXccyBasisSwap::try_new(dir, 10_000_000.0, 0.0, 0.0, &spec).unwrap();
            let val = swap.price(&mkt).unwrap();
            near(val.constant_leg_npv, 0.0, 1e-8);
            near(
                val.resettable_coupon_leg_npv + val.resettable_notional_leg_npv,
                0.0,
                1e-8,
            );
            near(val.npv_domestic, 0.0, 1e-8);
            near(val.npv_foreign, 0.0, 1e-8);
            near(val.fair_foreign_spread.unwrap(), 0.0, 1e-13);
            near(val.fair_domestic_spread.unwrap(), 0.0, 1e-13);
        }
    }

    // 2. Multi-curve non-zero basis & spreads: 3-leg decomposition + fair spread roundtrips < 1e-13.
    let f_sched = make_sched(spot_date, Period::Years(4), Period::Months(3), &cal);
    let d_sched = make_sched(spot_date, Period::Years(4), Period::Months(6), &cal);
    let f_cfg = leg_cfg(&cal, Dc::Act360, 2);
    let d_cfg = leg_cfg(&cal, Dc::Act360, 2);
    let spec = MtmResetSwapScheduleSpec {
        foreign_schedule: &f_sched,
        foreign_cfg: &f_cfg,
        domestic_schedule: &d_sched,
        domestic_cfg: &d_cfg,
        fx_fixing_days: 2,
        fx_fixing_calendar: &cal,
    };
    let dom_disc = FlatForwardCurve::new(as_of, 0.041);
    let dom_proj = FlatForwardCurve::new(as_of, 0.046);
    let for_xccy = FlatForwardCurve::new(as_of, 0.020);
    let for_proj = FlatForwardCurve::new(as_of, 0.027);
    let mkt = MtmResetXccyMarket {
        as_of,
        spot_date,
        spot_fx: 1.095,
        domestic_discount: &dom_disc,
        domestic_discount_dc: Dc::Act365Fixed,
        domestic_projection: &dom_proj,
        domestic_projection_dc: Dc::Act365Fixed,
        foreign_xccy_discount: &for_xccy,
        foreign_xccy_discount_dc: Dc::Act365Fixed,
        foreign_projection: &for_proj,
        foreign_projection_dc: Dc::Act365Fixed,
        fx_fixings: &empty_fix,
        domestic_rate_fixings: &empty_fix,
        foreign_rate_fixings: &empty_fix,
        today_fixing: TodayFixing::Forecast,
        include_settlement_payments: true,
    };
    let swap = DatedMtmResetXccyBasisSwap::try_new(
        MtmResetXccyDirection::PayForeignReceiveDomestic,
        5_000_000.0,
        -0.0018,
        0.0005,
        &spec,
    )
    .unwrap();
    let v = swap.price(&mkt).unwrap();
    let fx_as_of = mkt.forward_fx(as_of).unwrap();
    near(
        v.npv_domestic,
        v.constant_leg_npv + v.resettable_coupon_leg_npv + v.resettable_notional_leg_npv,
        1e-10,
    );
    near(v.npv_foreign, v.npv_domestic / fx_as_of, 1e-10);
    near(
        v.constant_leg_npv,
        v.constant_leg_native_npv * fx_as_of,
        1e-10,
    );
    assert_eq!(v.reset_notionals.len(), swap.domestic_periods().len());

    let fair_for = v.fair_foreign_spread.unwrap();
    let fair_dom = v.fair_domestic_spread.unwrap();
    near(
        swap.with_spreads(fair_for, swap.domestic_spread)
            .unwrap()
            .npv_domestic(&mkt)
            .unwrap(),
        0.0,
        1e-9,
    );
    near(
        swap.with_spreads(swap.foreign_spread, fair_dom)
            .unwrap()
            .npv_domestic(&mkt)
            .unwrap(),
        0.0,
        1e-9,
    );
    near(
        swap.with_spreads(fair_for, swap.domestic_spread)
            .unwrap()
            .fair_foreign_spread(&mkt)
            .unwrap(),
        fair_for,
        1e-13,
    );
    near(
        swap.with_spreads(swap.foreign_spread, fair_dom)
            .unwrap()
            .fair_domestic_spread(&mkt)
            .unwrap(),
        fair_dom,
        1e-13,
    );

    // 3. Seasoned swap historical fixing lookup and missing-fixing error guard.
    let val_seasoned = d(2025, 4, 21);
    let p0_fx_fix = swap.domestic_periods()[0].fx_fixing_date.unwrap();
    let p0_dom_r_fix = swap.domestic_periods()[0].rate_fixing_date;
    let p0_for_r_fix = swap.foreign_periods()[0].rate_fixing_date;
    let dom_disc_s = FlatForwardCurve::new(val_seasoned, 0.041);
    let dom_proj_s = FlatForwardCurve::new(val_seasoned, 0.046);
    let for_xccy_s = FlatForwardCurve::new(val_seasoned, 0.020);
    let for_proj_s = FlatForwardCurve::new(val_seasoned, 0.027);
    let missing_mkt = MtmResetXccyMarket {
        as_of: val_seasoned,
        spot_date: val_seasoned,
        spot_fx: 1.11,
        domestic_discount: &dom_disc_s,
        domestic_discount_dc: Dc::Act365Fixed,
        domestic_projection: &dom_proj_s,
        domestic_projection_dc: Dc::Act365Fixed,
        foreign_xccy_discount: &for_xccy_s,
        foreign_xccy_discount_dc: Dc::Act365Fixed,
        foreign_projection: &for_proj_s,
        foreign_projection_dc: Dc::Act365Fixed,
        fx_fixings: &empty_fix,
        domestic_rate_fixings: &empty_fix,
        foreign_rate_fixings: &empty_fix,
        today_fixing: TodayFixing::Require,
        include_settlement_payments: true,
    };
    assert!(matches!(
        swap.price(&missing_mkt),
        Err(MtmResetXccyError::MissingRateFixing(_))
    ));
    let mut fx_hist = BTreeMap::new();
    fx_hist.insert(p0_fx_fix, 1.08);
    // Both coupons are fixed spreads when both scalar gearings are zero.
    // The domestic principal still depends on the historical FX observation.
    let fixed = swap.clone().with_gearings(0., 0.).unwrap();
    assert!(
        matches!(fixed.price(&missing_mkt), Err(MtmResetXccyError::MissingFxFixing(d)) if d == p0_fx_fix)
    );
    let fixed_mkt = MtmResetXccyMarket {
        fx_fixings: &fx_hist,
        ..missing_mkt
    };
    let fixed_value = fixed.price(&fixed_mkt).unwrap();
    let mut dom_hist = BTreeMap::new();
    dom_hist.insert(p0_dom_r_fix, 0.044);
    let mut for_hist = BTreeMap::new();
    for_hist.insert(p0_for_r_fix, 0.026);
    let seasoned_mkt = MtmResetXccyMarket {
        domestic_rate_fixings: &dom_hist,
        foreign_rate_fixings: &for_hist,
        ..fixed_mkt
    };
    let sv = swap.price(&seasoned_mkt).unwrap();
    assert_eq!(fixed_value, fixed.price(&seasoned_mkt).unwrap());
    near(sv.reset_notionals[0], 5_000_000.0 * 1.08, 1e-10);
    let s_fair = sv.fair_foreign_spread.unwrap();
    near(
        swap.with_spreads(s_fair, swap.domestic_spread)
            .unwrap()
            .npv_domestic(&seasoned_mkt)
            .unwrap(),
        0.0,
        1e-9,
    );
}

#[test]
fn mtm_reset_xccy_fix_float_fair_fixed_rate_roundtrip_and_ad() {
    let as_of = d(2025, 6, 16);
    let cal = Arc::new(BitsetCalendar::target());
    let f_sched = make_sched(as_of, Period::Years(3), Period::Months(6), &cal);
    let d_sched = make_sched(as_of, Period::Years(3), Period::Months(3), &cal);
    let f_cfg = leg_cfg(
        &cal,
        Dc::Thirty360(ql_time::Thirty360Convention::BondBasis),
        0,
    );
    let d_cfg = leg_cfg(&cal, Dc::Act360, 0);
    let spec = MtmResetSwapScheduleSpec {
        foreign_schedule: &f_sched,
        foreign_cfg: &f_cfg,
        domestic_schedule: &d_sched,
        domestic_cfg: &d_cfg,
        fx_fixing_days: 0,
        fx_fixing_calendar: &cal,
    };
    let empty_fix = BTreeMap::new();
    let dom_disc = FlatForwardCurve::new(as_of, 0.045);
    let dom_proj = FlatForwardCurve::new(as_of, 0.049);
    let for_xccy = FlatForwardCurve::new(as_of, 0.022);
    let for_proj = FlatForwardCurve::new(as_of, 0.028);
    let mkt = MtmResetXccyMarket {
        as_of,
        spot_date: as_of,
        spot_fx: 1.15,
        domestic_discount: &dom_disc,
        domestic_discount_dc: Dc::Act365Fixed,
        domestic_projection: &dom_proj,
        domestic_projection_dc: Dc::Act365Fixed,
        foreign_xccy_discount: &for_xccy,
        foreign_xccy_discount_dc: Dc::Act365Fixed,
        foreign_projection: &for_proj,
        foreign_projection_dc: Dc::Act365Fixed,
        fx_fixings: &empty_fix,
        domestic_rate_fixings: &empty_fix,
        foreign_rate_fixings: &empty_fix,
        today_fixing: TodayFixing::Forecast,
        include_settlement_payments: true,
    };

    for role in [
        MtmResetFixedLegRole::ConstantForeign,
        MtmResetFixedLegRole::ResettableDomestic,
    ] {
        let swap = DatedMtmResetXccyFixFloatSwap::try_new(
            MtmResetXccyDirection::PayForeignReceiveDomestic,
            role,
            2_000_000.0,
            0.031,
            0.0012,
            &spec,
        )
        .unwrap();
        let val = swap.price(&mkt).unwrap();
        near(
            val.npv_domestic,
            val.constant_leg_npv + val.resettable_coupon_leg_npv + val.resettable_notional_leg_npv,
            1e-10,
        );
        let fair_k = val.fair_fixed_rate.unwrap();
        let repriced = swap.with_fixed_rate(fair_k).unwrap().price(&mkt).unwrap();
        near(repriced.npv_domestic, 0.0, 1e-9);
        near(repriced.fair_fixed_rate.unwrap(), fair_k, 1e-13);
    }

    // Dual<1> sensitivity of fair_fixed_rate wrt foreign XCCY discount rate vs central FD.
    let eval_k = |r_for_xccy: f64| {
        let fxccy = FlatForwardCurve::new(as_of, r_for_xccy);
        let m = mkt.with_foreign_xccy(&fxccy);
        DatedMtmResetXccyFixFloatSwap::try_new(
            MtmResetXccyDirection::PayForeignReceiveDomestic,
            MtmResetFixedLegRole::ConstantForeign,
            1.0,
            0.03,
            0.001,
            &spec,
        )
        .unwrap()
        .fair_fixed_rate(&m)
        .unwrap()
    };
    let dd_d = FlatForwardCurve::new(as_of, Dual::<1>::from_value(0.045));
    let dp_d = FlatForwardCurve::new(as_of, Dual::<1>::from_value(0.049));
    let fx_d = FlatForwardCurve::new(as_of, Dual::<1>::variable(0.022, 0));
    let fp_d = FlatForwardCurve::new(as_of, Dual::<1>::from_value(0.028));
    let mkt_d = MtmResetXccyMarket {
        as_of,
        spot_date: as_of,
        spot_fx: Dual::from_value(1.15),
        domestic_discount: &dd_d,
        domestic_discount_dc: Dc::Act365Fixed,
        domestic_projection: &dp_d,
        domestic_projection_dc: Dc::Act365Fixed,
        foreign_xccy_discount: &fx_d,
        foreign_xccy_discount_dc: Dc::Act365Fixed,
        foreign_projection: &fp_d,
        foreign_projection_dc: Dc::Act365Fixed,
        fx_fixings: &empty_fix,
        domestic_rate_fixings: &empty_fix,
        foreign_rate_fixings: &empty_fix,
        today_fixing: TodayFixing::Forecast,
        include_settlement_payments: true,
    };
    let swap_d = DatedMtmResetXccyFixFloatSwap::try_new(
        MtmResetXccyDirection::PayForeignReceiveDomestic,
        MtmResetFixedLegRole::ConstantForeign,
        Dual::from_value(1.0),
        Dual::from_value(0.03),
        Dual::from_value(0.001),
        &spec,
    )
    .unwrap();
    let k_ad = swap_d.fair_fixed_rate(&mkt_d).unwrap();
    let h = 1e-6;
    near(
        k_ad.d[0],
        (eval_k(0.022 + h) - eval_k(0.022 - h)) / (2.0 * h),
        1e-9,
    );
}

#[test]
fn mtm_reset_discount_origin_has_zero_time_when_spot_settles_later() {
    let as_of = d(2025, 5, 19);
    let dd = FlatForwardCurve::new(as_of, 0.042);
    let fp = FlatForwardCurve::new(as_of, 0.029);
    let empty = BTreeMap::new();
    for (dc, t) in [(Dc::Act360IncludeLast, 3. / 360.), (Dc::OneDayCounter, 1.)] {
        let market = MtmResetXccyMarket {
            as_of,
            spot_date: as_of.add_days(2),
            spot_fx: 1.10,
            domestic_discount: &dd,
            domestic_discount_dc: dc.clone(),
            domestic_projection: &dd,
            domestic_projection_dc: dc.clone(),
            foreign_xccy_discount: &fp,
            foreign_xccy_discount_dc: dc.clone(),
            foreign_projection: &fp,
            foreign_projection_dc: dc,
            fx_fixings: &empty,
            domestic_rate_fixings: &empty,
            foreign_rate_fixings: &empty,
            today_fixing: TodayFixing::Forecast,
            include_settlement_payments: true,
        };
        near(
            market.forward_fx(as_of).unwrap(),
            1.1 * ((0.029_f64 - 0.042) * t).exp(),
            6e-16,
        );
    }
}

#[test]
fn mtm_reset_bootstrap_is_independent_of_notional_and_requires_a_live_quoted_leg() {
    type J = Dual2<2>;
    let as_of = d(2025, 5, 19);
    let cal = Arc::new(BitsetCalendar::target());
    let live = make_sched(as_of, Period::Years(1), Period::Years(1), &cal);
    let old = make_sched(d(2023, 5, 19), Period::Years(1), Period::Years(1), &cal);
    let cfg = leg_cfg(&cal, Dc::Act365Fixed, 0);
    let dd = FlatForwardCurve::new(as_of, J::from_value(0.042));
    let fp = FlatForwardCurve::new(as_of, J::from_value(0.029));
    let empty = BTreeMap::new();
    let mkt = MtmResetXccyMarket {
        as_of,
        spot_date: as_of,
        spot_fx: J::from_value(1.10),
        domestic_discount: &dd,
        domestic_discount_dc: Dc::Act365Fixed,
        domestic_projection: &dd,
        domestic_projection_dc: Dc::Act365Fixed,
        foreign_xccy_discount: &fp,
        foreign_xccy_discount_dc: Dc::Act365Fixed,
        foreign_projection: &fp,
        foreign_projection_dc: Dc::Act365Fixed,
        fx_fixings: &empty,
        domestic_rate_fixings: &empty,
        foreign_rate_fixings: &empty,
        today_fixing: TodayFixing::Forecast,
        include_settlement_payments: true,
    };
    let quote = J::variable(-0.0018, 0);
    let helper = |n, domestic_schedule: &ql_time::Schedule, side| {
        let terms = MtmResetSwapScheduleSpec {
            foreign_schedule: &live,
            foreign_cfg: &cfg,
            domestic_schedule,
            domestic_cfg: &cfg,
            fx_fixing_days: 0,
            fx_fixing_calendar: &cal,
        };
        let swap = DatedMtmResetXccyBasisSwap::try_new(
            MtmResetXccyDirection::PayForeignReceiveDomestic,
            J::variable(n, 1),
            J::zero(),
            J::zero(),
            &terms,
        )
        .unwrap();
        MtmResetXccyBasisHelper::try_new(swap, side, quote).unwrap()
    };
    let expected = 1. / (0.029_f64.exp() + quote.val);
    for n in [1., 1e-12, 1e-16, 1e16] {
        let h = helper(n, &live, MtmResetXccyBasisQuoteSide::ForeignLeg);
        let curve = MtmResetXccyBasisHelper::bootstrap_foreign_xccy_curve(&[h], &mkt).unwrap();
        let df = curve.discounts[0];
        near(df.val, expected, 3e-15);
        near(df.d1[0], -expected.powi(2), 3e-15);
        near(df.d2[0][0], 2. * expected.powi(3), 5e-15);
        assert_eq!((df.d1[1], df.d2[0][1]), (0., 0.));
    }
    let expired = helper(1., &old, MtmResetXccyBasisQuoteSide::DomesticLeg);
    assert_eq!(
        expired.implied_quote(&mkt, &fp),
        Err(MtmResetXccyError::NoEntitledAnnuity)
    );
    let mut invalid = expired.swap().clone();
    invalid.foreign_notional = J::zero();
    assert!(matches!(
        invalid.price(&mkt),
        Err(MtmResetXccyError::InvalidTerms(_))
    ));
    assert!(matches!(
        MtmResetXccyBasisHelper::bootstrap_foreign_xccy_curve(&[expired], &mkt),
        Err(MtmResetXccyError::NoEntitledAnnuity)
    ));

    // At zero basis, a single 50-year bullet recovers the projected
    // discount even if its log is below the old fixed bracket of −18.
    let high = FlatForwardCurve::new(as_of.add_days(-365), J::variable(0.4, 0));
    let long_market = MtmResetXccyMarket {
        foreign_projection: &high,
        foreign_projection_dc: Dc::Act360,
        ..mkt
    };
    let dates = make_sched(as_of, Period::Years(50), Period::Years(50), &cal);
    let terms = MtmResetSwapScheduleSpec {
        foreign_schedule: &dates,
        foreign_cfg: &cfg,
        domestic_schedule: &dates,
        domestic_cfg: &cfg,
        fx_fixing_days: 0,
        fx_fixing_calendar: &cal,
    };
    let swap = DatedMtmResetXccyBasisSwap::try_new(
        MtmResetXccyDirection::PayForeignReceiveDomestic,
        J::one(),
        J::zero(),
        J::zero(),
        &terms,
    )
    .unwrap();
    let t = f64::from(swap.maturity_date() - as_of) / 360.;
    let h =
        MtmResetXccyBasisHelper::try_new(swap, MtmResetXccyBasisQuoteSide::ForeignLeg, J::zero())
            .unwrap();
    let curve = MtmResetXccyBasisHelper::bootstrap_foreign_xccy_curve(&[h], &long_market).unwrap();
    let df = curve.discounts[0];
    let expected = (-0.4 * t).exp();
    near(df.val / expected, 1., 1e-14);
    near(df.d1[0] / expected, -t, 1e-12);
    near(df.d2[0][0] / expected, t * t, 1e-10);
}

#[test]
fn mtm_reset_payment_convention_applies_at_zero_lag_and_preserves_accrual_dates() {
    let cal = Arc::new(BitsetCalendar::target());
    let schedule = make_sched(d(2025, 5, 19), Period::Years(1), Period::Years(1), &cal);
    let end = d(2026, 5, 19);
    let mut payment_calendar = (*cal).clone();
    payment_calendar.add_holiday(end).unwrap();
    let mut cfg = leg_cfg(&cal, Dc::Act365Fixed, 0);
    cfg.payment_calendar = &payment_calendar;
    let spec = MtmResetSwapScheduleSpec {
        foreign_schedule: &schedule,
        foreign_cfg: &cfg,
        domestic_schedule: &schedule,
        domestic_cfg: &cfg,
        fx_fixing_days: 0,
        fx_fixing_calendar: &cal,
    };
    let swap = DatedMtmResetXccyBasisSwap::try_new(
        MtmResetXccyDirection::PayForeignReceiveDomestic,
        1.,
        0.,
        0.,
        &spec,
    )
    .unwrap();
    assert_eq!(swap.maturity_date(), end);
    assert_eq!(swap.last_payment_date(), end.add_days(1));
    for period in [&swap.foreign_periods()[0], &swap.domestic_periods()[0]] {
        assert_eq!(period.payment_date, end.add_days(1));
        assert_eq!(period.accrual_end, end);
    }
}

#[test]
fn kiko_at_expiry_has_no_time_value_on_inclusive_clocks() {
    let as_of = d(2025, 5, 19);
    for day_counter in [Dc::Act360IncludeLast, Dc::OneDayCounter] {
        let o = DatedFxKikoBarrierOption {
            as_of,
            expiry_date: as_of,
            day_counter,
            side: FxOptionSide::Call,
            trigger_style: FxKikoTriggerStyle::IndependentKiAndKo,
            spot: 1.1,
            strike: 1.1,
            knock_in_barrier: 0.98,
            knock_out_barrier: 1.24,
            domestic_df: 1.,
            foreign_df: 1.,
            volatility: 0.18,
            notional_foreign: 1_000_000.,
            already_knocked_in: true,
            already_knocked_out: false,
        }
        .with_continuous_rates(0.045, 0.015)
        .unwrap();
        assert_eq!(o.time_to_expiry().unwrap(), 0.);
        assert_eq!(o.price().unwrap().price, 0.);
        let live = DatedFxKikoBarrierOption {
            expiry_date: as_of.add_days(365),
            ..o
        };
        for r in [-1000., 1000.] {
            assert!(matches!(
                live.clone().with_continuous_rates(r, 0.),
                Err(FxKikoError::Numerical)
            ));
        }
    }
}

#[test]
fn mtm_reset_xccy_basis_helper_multi_pillar_bootstrap_and_ad_ift() {
    let as_of = d(2025, 5, 19);
    let cal = Arc::new(BitsetCalendar::target());
    let empty_fix = BTreeMap::new();
    let tenors = [1, 2, 3, 5];
    let quotes = [-0.0018, -0.0022, -0.0025, -0.0029];

    let build_helpers = |qs: [f64; 4], side: MtmResetXccyBasisQuoteSide| {
        tenors
            .iter()
            .zip(qs)
            .map(|(&y, q)| {
                let fs = make_sched(as_of, Period::Years(y), Period::Months(3), &cal);
                let ds = make_sched(as_of, Period::Years(y), Period::Months(3), &cal);
                let fc = leg_cfg(&cal, Dc::Act360, 0);
                let dc = leg_cfg(&cal, Dc::Act360, 0);
                let spec = MtmResetSwapScheduleSpec {
                    foreign_schedule: &fs,
                    foreign_cfg: &fc,
                    domestic_schedule: &ds,
                    domestic_cfg: &dc,
                    fx_fixing_days: 0,
                    fx_fixing_calendar: &cal,
                };
                let swap = DatedMtmResetXccyBasisSwap::try_new(
                    MtmResetXccyDirection::PayForeignReceiveDomestic,
                    1.0,
                    0.0,
                    0.0,
                    &spec,
                )
                .unwrap();
                MtmResetXccyBasisHelper::try_new(swap, side, q).unwrap()
            })
            .collect::<Vec<_>>()
    };

    let run_primal = |qs: [f64; 4], r_dd: f64, r_dp: f64, r_fp: f64, spot: f64, side| {
        let dd = FlatForwardCurve::new(as_of, r_dd);
        let dp = FlatForwardCurve::new(as_of, r_dp);
        let fp = FlatForwardCurve::new(as_of, r_fp);
        let mkt = MtmResetXccyMarket {
            as_of,
            spot_date: as_of,
            spot_fx: spot,
            domestic_discount: &dd,
            domestic_discount_dc: Dc::Act365Fixed,
            domestic_projection: &dp,
            domestic_projection_dc: Dc::Act365Fixed,
            foreign_xccy_discount: &fp,
            foreign_xccy_discount_dc: Dc::Act365Fixed,
            foreign_projection: &fp,
            foreign_projection_dc: Dc::Act365Fixed,
            fx_fixings: &empty_fix,
            domestic_rate_fixings: &empty_fix,
            foreign_rate_fixings: &empty_fix,
            today_fixing: TodayFixing::Forecast,
            include_settlement_payments: true,
        };
        let hs = build_helpers(qs, side);
        let curve = MtmResetXccyBasisHelper::bootstrap_foreign_xccy_curve(&hs, &mkt).unwrap();
        for (h, q) in hs.iter().zip(qs) {
            near(h.npv_residual(&mkt, &curve).unwrap(), 0.0, 1e-12);
            near(h.implied_quote(&mkt, &curve).unwrap(), q, 1e-12);
        }
        curve
    };

    // 1. Both ForeignLeg and DomesticLeg quote conventions reprice all pillars to < 1e-12.
    let base_curve = run_primal(
        quotes,
        0.042,
        0.046,
        0.029,
        1.10,
        MtmResetXccyBasisQuoteSide::ForeignLeg,
    );
    let _dom_curve = run_primal(
        quotes,
        0.042,
        0.046,
        0.029,
        1.10,
        MtmResetXccyBasisQuoteSide::DomesticLeg,
    );
    assert_eq!(base_curve.discounts.len(), 4);

    // 2. Dual<1> AD IFT sensitivities wrt each basis quote and curve rate vs central FD.
    let eps = 1e-6;
    for q_idx in 0..4 {
        let dd = FlatForwardCurve::new(as_of, Dual::<1>::from_value(0.042));
        let dp = FlatForwardCurve::new(as_of, Dual::<1>::from_value(0.046));
        let fp = FlatForwardCurve::new(as_of, Dual::<1>::from_value(0.029));
        let mkt = MtmResetXccyMarket {
            as_of,
            spot_date: as_of,
            spot_fx: Dual::from_value(1.10),
            domestic_discount: &dd,
            domestic_discount_dc: Dc::Act365Fixed,
            domestic_projection: &dp,
            domestic_projection_dc: Dc::Act365Fixed,
            foreign_xccy_discount: &fp,
            foreign_xccy_discount_dc: Dc::Act365Fixed,
            foreign_projection: &fp,
            foreign_projection_dc: Dc::Act365Fixed,
            fx_fixings: &empty_fix,
            domestic_rate_fixings: &empty_fix,
            foreign_rate_fixings: &empty_fix,
            today_fixing: TodayFixing::Forecast,
            include_settlement_payments: true,
        };
        let hs: Vec<_> = tenors
            .iter()
            .enumerate()
            .map(|(i, &y)| {
                let fs = make_sched(as_of, Period::Years(y), Period::Months(3), &cal);
                let ds = make_sched(as_of, Period::Years(y), Period::Months(3), &cal);
                let fc = leg_cfg(&cal, Dc::Act360, 0);
                let dc = leg_cfg(&cal, Dc::Act360, 0);
                let spec = MtmResetSwapScheduleSpec {
                    foreign_schedule: &fs,
                    foreign_cfg: &fc,
                    domestic_schedule: &ds,
                    domestic_cfg: &dc,
                    fx_fixing_days: 0,
                    fx_fixing_calendar: &cal,
                };
                let swap = DatedMtmResetXccyBasisSwap::try_new(
                    MtmResetXccyDirection::PayForeignReceiveDomestic,
                    Dual::from_value(1.0),
                    Dual::zero(),
                    Dual::zero(),
                    &spec,
                )
                .unwrap();
                let q = if i == q_idx {
                    Dual::variable(quotes[i], 0)
                } else {
                    Dual::from_value(quotes[i])
                };
                MtmResetXccyBasisHelper::try_new(swap, MtmResetXccyBasisQuoteSide::ForeignLeg, q)
                    .unwrap()
            })
            .collect();
        let ad_curve = MtmResetXccyBasisHelper::bootstrap_foreign_xccy_curve(&hs, &mkt).unwrap();
        let mut qp = quotes;
        let mut qm = quotes;
        qp[q_idx] += eps;
        qm[q_idx] -= eps;
        let cp = run_primal(
            qp,
            0.042,
            0.046,
            0.029,
            1.10,
            MtmResetXccyBasisQuoteSide::ForeignLeg,
        );
        let cm = run_primal(
            qm,
            0.042,
            0.046,
            0.029,
            1.10,
            MtmResetXccyBasisQuoteSide::ForeignLeg,
        );
        for m in 0..4 {
            let fd = (cp.discounts[m] - cm.discounts[m]) / (2.0 * eps);
            near(ad_curve.discounts[m].d[0], fd, 1e-7);
        }
    }

    // 3. ArenaTape reverse-mode adjoints of DF(2.5Y) wrt all 4 basis quotes + 3 curve rates + spot FX.
    let guard = TapeScope::guard();
    let (q_vars, r_dd_v, r_dp_v, r_fp_v, spot_v) = TapeScope::with_active(|t| {
        (
            [
                t.variable(quotes[0]),
                t.variable(quotes[1]),
                t.variable(quotes[2]),
                t.variable(quotes[3]),
            ],
            t.variable(0.042),
            t.variable(0.046),
            t.variable(0.029),
            t.variable(1.10),
        )
    });
    let dd_t = FlatForwardCurve::new(as_of, r_dd_v);
    let dp_t = FlatForwardCurve::new(as_of, r_dp_v);
    let fp_t = FlatForwardCurve::new(as_of, r_fp_v);
    let mkt_t = MtmResetXccyMarket {
        as_of,
        spot_date: as_of,
        spot_fx: spot_v,
        domestic_discount: &dd_t,
        domestic_discount_dc: Dc::Act365Fixed,
        domestic_projection: &dp_t,
        domestic_projection_dc: Dc::Act365Fixed,
        foreign_xccy_discount: &fp_t,
        foreign_xccy_discount_dc: Dc::Act365Fixed,
        foreign_projection: &fp_t,
        foreign_projection_dc: Dc::Act365Fixed,
        fx_fixings: &empty_fix,
        domestic_rate_fixings: &empty_fix,
        foreign_rate_fixings: &empty_fix,
        today_fixing: TodayFixing::Forecast,
        include_settlement_payments: true,
    };
    let hs_t: Vec<_> = tenors
        .iter()
        .zip(q_vars)
        .map(|(&y, qv)| {
            let fs = make_sched(as_of, Period::Years(y), Period::Months(3), &cal);
            let ds = make_sched(as_of, Period::Years(y), Period::Months(3), &cal);
            let fc = leg_cfg(&cal, Dc::Act360, 0);
            let dc = leg_cfg(&cal, Dc::Act360, 0);
            let spec = MtmResetSwapScheduleSpec {
                foreign_schedule: &fs,
                foreign_cfg: &fc,
                domestic_schedule: &ds,
                domestic_cfg: &dc,
                fx_fixing_days: 0,
                fx_fixing_calendar: &cal,
            };
            let swap = DatedMtmResetXccyBasisSwap::try_new(
                MtmResetXccyDirection::PayForeignReceiveDomestic,
                TapeVar::from_f64(1.0),
                TapeVar::zero(),
                TapeVar::zero(),
                &spec,
            )
            .unwrap();
            MtmResetXccyBasisHelper::try_new(swap, MtmResetXccyBasisQuoteSide::ForeignLeg, qv)
                .unwrap()
        })
        .collect();
    let curve_t = MtmResetXccyBasisHelper::bootstrap_foreign_xccy_curve(&hs_t, &mkt_t).unwrap();
    let df_query = curve_t.discount_factor(2.5);
    let len_ok = TapeScope::with_active(|t| t.len());
    // Verify TapeScope::rollback_on_err leaves zero leaked ops on bootstrap failure (unsorted pillars).
    let bad_helpers = vec![hs_t[1].clone(), hs_t[0].clone()];
    assert!(matches!(
        MtmResetXccyBasisHelper::bootstrap_foreign_xccy_curve(&bad_helpers, &mkt_t),
        Err(MtmResetXccyError::InvalidPillarSchedule)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_ok);

    let tape = guard.stop().unwrap();
    let grads = tape.gradient_from(df_query);
    for j in 0..4 {
        let (mut qp, mut qm) = (quotes, quotes);
        qp[j] += eps;
        qm[j] -= eps;
        let fd = (run_primal(
            qp,
            0.042,
            0.046,
            0.029,
            1.10,
            MtmResetXccyBasisQuoteSide::ForeignLeg,
        )
        .discount_factor(2.5)
            - run_primal(
                qm,
                0.042,
                0.046,
                0.029,
                1.10,
                MtmResetXccyBasisQuoteSide::ForeignLeg,
            )
            .discount_factor(2.5))
            / (2.0 * eps);
        near(grads.gradient(q_vars[j]), fd, 1e-7);
    }
    let fd_dd = (run_primal(
        quotes,
        0.042 + eps,
        0.046,
        0.029,
        1.10,
        MtmResetXccyBasisQuoteSide::ForeignLeg,
    )
    .discount_factor(2.5)
        - run_primal(
            quotes,
            0.042 - eps,
            0.046,
            0.029,
            1.10,
            MtmResetXccyBasisQuoteSide::ForeignLeg,
        )
        .discount_factor(2.5))
        / (2.0 * eps);
    let fd_dp = (run_primal(
        quotes,
        0.042,
        0.046 + eps,
        0.029,
        1.10,
        MtmResetXccyBasisQuoteSide::ForeignLeg,
    )
    .discount_factor(2.5)
        - run_primal(
            quotes,
            0.042,
            0.046 - eps,
            0.029,
            1.10,
            MtmResetXccyBasisQuoteSide::ForeignLeg,
        )
        .discount_factor(2.5))
        / (2.0 * eps);
    let fd_fp = (run_primal(
        quotes,
        0.042,
        0.046,
        0.029 + eps,
        1.10,
        MtmResetXccyBasisQuoteSide::ForeignLeg,
    )
    .discount_factor(2.5)
        - run_primal(
            quotes,
            0.042,
            0.046,
            0.029 - eps,
            1.10,
            MtmResetXccyBasisQuoteSide::ForeignLeg,
        )
        .discount_factor(2.5))
        / (2.0 * eps);
    let fd_spot = (run_primal(
        quotes,
        0.042,
        0.046,
        0.029,
        1.10 + eps,
        MtmResetXccyBasisQuoteSide::ForeignLeg,
    )
    .discount_factor(2.5)
        - run_primal(
            quotes,
            0.042,
            0.046,
            0.029,
            1.10 - eps,
            MtmResetXccyBasisQuoteSide::ForeignLeg,
        )
        .discount_factor(2.5))
        / (2.0 * eps);
    near(grads.gradient(r_dd_v), fd_dd, 1e-7);
    near(grads.gradient(r_dp_v), fd_dp, 1e-7);
    near(grads.gradient(r_fp_v), fd_fp, 1e-7);
    // Unseasoned spot-starting swap is homogeneous of degree 1 in spot FX => dDF/dSpot == 0.
    near(grads.gradient(spot_v), fd_spot, 1e-8);
    near(grads.gradient(spot_v), 0.0, 1e-10);

    // 4. Seasoned helper with fixed historical period-0 FX fixing => non-zero dDF/dSpot via Dual<1>.
    let past_start = d(2025, 2, 17);
    let fx_hist = BTreeMap::from([(past_start, 1.05)]);
    let dom_hist = BTreeMap::from([(past_start, 0.045)]);
    let for_hist = BTreeMap::from([(past_start, 0.028)]);
    let eval_seasoned = |spot_x: Dual<1>| -> Dual<1> {
        let dd = FlatForwardCurve::new(as_of, Dual::from_value(0.042));
        let dp = FlatForwardCurve::new(as_of, Dual::from_value(0.046));
        let fp = FlatForwardCurve::new(as_of, Dual::from_value(0.029));
        let mkt_s = MtmResetXccyMarket {
            as_of,
            spot_date: as_of,
            spot_fx: spot_x,
            domestic_discount: &dd,
            domestic_discount_dc: Dc::Act365Fixed,
            domestic_projection: &dp,
            domestic_projection_dc: Dc::Act365Fixed,
            foreign_xccy_discount: &fp,
            foreign_xccy_discount_dc: Dc::Act365Fixed,
            foreign_projection: &fp,
            foreign_projection_dc: Dc::Act365Fixed,
            fx_fixings: &fx_hist,
            domestic_rate_fixings: &dom_hist,
            foreign_rate_fixings: &for_hist,
            today_fixing: TodayFixing::Forecast,
            include_settlement_payments: true,
        };
        let fs = make_sched(past_start, Period::Years(1), Period::Months(3), &cal);
        let ds = make_sched(past_start, Period::Years(1), Period::Months(3), &cal);
        let fc = leg_cfg(&cal, Dc::Act360, 0);
        let dc = leg_cfg(&cal, Dc::Act360, 0);
        let spec = MtmResetSwapScheduleSpec {
            foreign_schedule: &fs,
            foreign_cfg: &fc,
            domestic_schedule: &ds,
            domestic_cfg: &dc,
            fx_fixing_days: 0,
            fx_fixing_calendar: &cal,
        };
        let swap = DatedMtmResetXccyBasisSwap::try_new(
            MtmResetXccyDirection::PayForeignReceiveDomestic,
            Dual::from_value(1.0),
            Dual::zero(),
            Dual::zero(),
            &spec,
        )
        .unwrap();
        let helper = MtmResetXccyBasisHelper::try_new(
            swap,
            MtmResetXccyBasisQuoteSide::ForeignLeg,
            Dual::from_value(-0.0020),
        )
        .unwrap();
        MtmResetXccyBasisHelper::bootstrap_foreign_xccy_curve(&[helper], &mkt_s)
            .unwrap()
            .discounts[0]
    };
    let ad_s = eval_seasoned(Dual::<1>::variable(1.10, 0));
    let fd_s = (eval_seasoned(Dual::from_value(1.10 + eps)).val()
        - eval_seasoned(Dual::from_value(1.10 - eps)).val())
        / (2.0 * eps);
    assert!(ad_s.d[0].abs() > 1e-3);
    near(ad_s.d[0], fd_s, 1e-7);
}

/// Independent discrete BGK-adjusted Markov chain transition grid on ln(S) for cross-checking
/// continuous-time KIKO / KOKI pricing (independent of the Strong-Markov integral in `ql-fx`).
fn bgk_markov_kiko_price(opt: &DatedFxKikoBarrierOption<f64>) -> f64 {
    let (spot, strike, b_ki, b_ko, vol) = (
        opt.spot,
        opt.strike,
        opt.knock_in_barrier,
        opt.knock_out_barrier,
        opt.volatility,
    );
    let t = opt.time_to_expiry().unwrap();
    let r_dom = -opt.domestic_df.ln() / t;
    let r_for = -opt.foreign_df.ln() / t;
    let is_call = opt.side == FxOptionSide::Call;
    let style = opt.trigger_style;
    let n_steps = 80usize;
    let dt = t / n_steps as f64;
    let sd_dt = vol * dt.sqrt();
    let drift_dt = (r_dom - r_for - 0.5 * vol * vol) * dt;
    // Broadie-Glasserman-Kou (1997) continuity shift beta = -zeta(1/2)/sqrt(2*pi):
    // to approximate a continuous barrier on a discrete time grid, shift the discrete
    // threshold INWARD toward the starting level by beta * sigma * sqrt(dt).
    const BGK_BETA: f64 = 0.582_597_157_939_010_7;
    let shift = BGK_BETA * sd_dt;

    let x0 = spot.ln();
    let x_ki_raw = b_ki.ln();
    let x_ko_raw = b_ko.ln();
    let x_ki_eff = if b_ki > spot {
        x_ki_raw - shift
    } else {
        x_ki_raw + shift
    };
    let x_ko_eff_from_s = if b_ko > spot {
        x_ko_raw - shift
    } else {
        x_ko_raw + shift
    };
    let x_ko_eff_from_ki = if b_ko > b_ki {
        x_ko_raw - shift
    } else {
        x_ko_raw + shift
    };
    let x_ki_eff_from_ko = if b_ki > b_ko {
        x_ki_raw - shift
    } else {
        x_ki_raw + shift
    };

    let x_min = x0.min(x_ki_raw).min(x_ko_raw) - 5.5 * vol * t.sqrt();
    let x_max = x0.max(x_ki_raw).max(x_ko_raw) + 5.5 * vol * t.sqrt();
    let (cut_a, cut_b) = match style {
        FxKikoTriggerStyle::IndependentKiAndKo => (x_ki_eff, x_ko_eff_from_s),
        FxKikoTriggerStyle::SequentialKiThenKo => (x_ki_eff, x_ko_eff_from_ki),
        FxKikoTriggerStyle::SequentialKoThenKi => (x_ko_eff_from_s, x_ki_eff_from_ko),
    };
    let mut cuts = vec![x_min, cut_a, cut_b, strike.ln(), x_max];
    cuts.sort_by(|a, b| a.total_cmp(b));
    cuts.dedup_by(|a, b| (*a - *b).abs() < 1e-12);

    // Piecewise-linear nodal grid split cleanly at effective barriers and strike so jumps
    // at barriers are never smeared and Gaussian expectations have zero O(dx^2/dt) diffusion.
    let mut nodes: Vec<f64> = Vec::new();
    let mut node_reg: Vec<f64> = Vec::new();
    let mut sub_intervals: Vec<(usize, usize, f64, f64)> = Vec::new();
    for w in cuts.windows(2) {
        let (a, b) = (w[0], w[1]);
        let span = b - a;
        let seg_mid = 0.5 * (a + b);
        let in_corridor = a >= cut_a.min(cut_b) - 1e-12 && b <= cut_a.max(cut_b) + 1e-12;
        let target_dx = if in_corridor { 0.0025 } else { 0.005 };
        let n_sub = ((span / target_dx).ceil() as usize).max(2);
        let base = nodes.len();
        for k in 0..=n_sub {
            nodes.push(a + span * (k as f64) / (n_sub as f64));
            node_reg.push(seg_mid);
        }
        for k in 0..n_sub {
            sub_intervals.push((base + k, base + k + 1, nodes[base + k], nodes[base + k + 1]));
        }
    }
    let nx = nodes.len();
    let payoff: Vec<f64> = nodes
        .iter()
        .map(|&x| {
            let s = x.exp();
            if is_call {
                (s - strike).max(0.0)
            } else {
                (strike - s).max(0.0)
            }
        })
        .collect();

    // Precompute sparse monotone piecewise-linear Gaussian transition rows once.
    let norm_cdf = |z: f64| z.norm_cdf();
    let norm_pdf =
        |z: f64| (-0.5 * z * z).exp() * std::f64::consts::FRAC_2_SQRT_PI * 0.353_553_390_593_273_8;
    let build_row = |x_from: f64| -> Vec<(usize, f64)> {
        let mean = x_from + drift_dt;
        let lo_cut = mean - 6.0 * sd_dt;
        let hi_cut = mean + 6.0 * sd_dt;
        let mut dense = vec![0.0; nx];
        let mut j_min = nx;
        let mut j_max = 0usize;
        for &(il, ir, xl, xr) in &sub_intervals {
            if xr < lo_cut || xl > hi_cut {
                continue;
            }
            let zl = (xl - mean) / sd_dt;
            let zr = (xr - mean) / sd_dt;
            let p = norm_cdf(zr) - norm_cdf(zl);
            if p <= 0.0 {
                continue;
            }
            let m = sd_dt * (norm_pdf(zl) - norm_pdf(zr));
            let wr = ((m + (mean - xl) * p) / (xr - xl)).clamp(0.0, p);
            let wl = p - wr;
            dense[il] += wl;
            dense[ir] += wr;
            j_min = j_min.min(il);
            j_max = j_max.max(ir);
        }
        // Clamp extreme tails to outer boundary nodes.
        let p_lo = norm_cdf((x_min - mean) / sd_dt);
        if p_lo > 0.0 {
            dense[0] += p_lo;
            j_min = 0;
        }
        let p_hi = 1.0 - norm_cdf((x_max - mean) / sd_dt);
        if p_hi > 0.0 {
            dense[nx - 1] += p_hi;
            j_max = nx - 1;
        }
        if j_min > j_max {
            return Vec::new();
        }
        (j_min..=j_max)
            .filter_map(|j| (dense[j] > 0.0).then_some((j, dense[j])))
            .collect()
    };
    let rows: Vec<Vec<(usize, f64)>> = nodes.iter().map(|&x| build_row(x)).collect();
    let step_expect = |v_next: &[f64]| -> Vec<f64> {
        rows.iter()
            .map(|r| r.iter().map(|&(j, w)| w * v_next[j]).sum())
            .collect()
    };

    let crossed = |reg: f64, thr: f64, is_up: bool| if is_up { reg >= thr } else { reg <= thr };
    let ki_up = b_ki > spot;
    let ko_up_s = b_ko > spot;
    let ko_up_ki = b_ko > b_ki;
    let ki_up_ko = b_ki > b_ko;

    let disc = (-r_dom * t).exp();
    let v_t1 = match style {
        FxKikoTriggerStyle::IndependentKiAndKo => {
            // State 1 (live, KO active): survives KO only. State 0 (waiting): hits KO -> 0, hits KI -> State 1.
            let mut v1 = payoff.clone();
            let mut v0 = vec![0.0; nx];
            for i in 0..nx {
                if crossed(node_reg[i], x_ko_eff_from_s, ko_up_s) {
                    v1[i] = 0.0;
                } else if crossed(node_reg[i], x_ki_eff, ki_up) {
                    v0[i] = v1[i];
                }
            }
            for _ in 1..n_steps {
                let e1 = step_expect(&v1);
                let e0 = step_expect(&v0);
                for i in 0..nx {
                    v1[i] = if crossed(node_reg[i], x_ko_eff_from_s, ko_up_s) {
                        0.0
                    } else {
                        e1[i]
                    };
                    v0[i] = if crossed(node_reg[i], x_ko_eff_from_s, ko_up_s) {
                        0.0
                    } else if crossed(node_reg[i], x_ki_eff, ki_up) {
                        v1[i]
                    } else {
                        e0[i]
                    };
                }
            }
            v0
        }
        FxKikoTriggerStyle::SequentialKiThenKo => {
            // State 1 (live, KO active): killed by KO. State 0 (waiting for KI; KO ignored): hits KI -> State 1.
            let mut v1 = payoff.clone();
            let mut v0 = vec![0.0; nx];
            for i in 0..nx {
                if crossed(node_reg[i], x_ko_eff_from_ki, ko_up_ki) {
                    v1[i] = 0.0;
                }
                if crossed(node_reg[i], x_ki_eff, ki_up) {
                    v0[i] = v1[i];
                }
            }
            for _ in 1..n_steps {
                let e1 = step_expect(&v1);
                let e0 = step_expect(&v0);
                for i in 0..nx {
                    v1[i] = if crossed(node_reg[i], x_ko_eff_from_ki, ko_up_ki) {
                        0.0
                    } else {
                        e1[i]
                    };
                    v0[i] = if crossed(node_reg[i], x_ki_eff, ki_up) {
                        v1[i]
                    } else {
                        e0[i]
                    };
                }
            }
            v0
        }
        FxKikoTriggerStyle::SequentialKoThenKi => {
            // State 2 (resurrected): vanilla. State 1 (KO'd, waiting for KI): hits KI -> State 2.
            // State 0 (initially live): hits KO -> State 1.
            let mut v2 = payoff.clone();
            let mut v1 = vec![0.0; nx];
            let mut v0 = payoff.clone();
            for i in 0..nx {
                if crossed(node_reg[i], x_ki_eff_from_ko, ki_up_ko) {
                    v1[i] = v2[i];
                }
                if crossed(node_reg[i], x_ko_eff_from_s, ko_up_s) {
                    v0[i] = v1[i];
                }
            }
            for _ in 1..n_steps {
                let e2 = step_expect(&v2);
                let e1 = step_expect(&v1);
                let e0 = step_expect(&v0);
                for i in 0..nx {
                    v2[i] = e2[i];
                    v1[i] = if crossed(node_reg[i], x_ki_eff_from_ko, ki_up_ko) {
                        v2[i]
                    } else {
                        e1[i]
                    };
                    v0[i] = if crossed(node_reg[i], x_ko_eff_from_s, ko_up_s) {
                        v1[i]
                    } else {
                        e0[i]
                    };
                }
            }
            v0
        }
    };

    // Exact transition from t_0 = 0 (at x0) to t_1 = dt (monitoring occurs at t_1..=t_N).
    let row0 = build_row(x0);
    let e0: f64 = row0.iter().map(|&(j, w)| w * v_t1[j]).sum();
    disc * e0
}

#[test]
fn fx_kiko_identities_bounds_markov_crosscheck_and_symmetry() {
    let as_of = d(2025, 1, 15);
    let expiry = d(2026, 1, 15);
    let (r_dom, r_for, vol) = (0.045, 0.015, 0.18);

    // 1. Both Down-In/Up-Out and Up-In/Down-Out, for Call and Put.
    for (side, ki, ko) in [
        (FxOptionSide::Call, 0.98, 1.24),
        (FxOptionSide::Put, 0.98, 1.24),
        (FxOptionSide::Call, 1.22, 0.96),
        (FxOptionSide::Put, 1.22, 0.96),
    ] {
        let make_opt = |style| {
            DatedFxKikoBarrierOption {
                as_of,
                expiry_date: expiry,
                day_counter: Dc::Act365Fixed,
                side,
                trigger_style: style,
                spot: 1.10,
                strike: 1.11,
                knock_in_barrier: ki,
                knock_out_barrier: ko,
                domestic_df: 1.0,
                foreign_df: 1.0,
                volatility: vol,
                notional_foreign: 1.0,
                already_knocked_in: false,
                already_knocked_out: false,
            }
            .with_continuous_rates(r_dom, r_for)
            .unwrap()
        };
        let indep = make_opt(FxKikoTriggerStyle::IndependentKiAndKo)
            .price()
            .unwrap();
        let seq_ki_ko = make_opt(FxKikoTriggerStyle::SequentialKiThenKo)
            .price()
            .unwrap();
        let seq_ko_ki = make_opt(FxKikoTriggerStyle::SequentialKoThenKi)
            .price()
            .unwrap();

        // Exact static replication identity: IndependentKiAndKo == SingleKO(KO) - DoubleKO(L, U)
        near(
            indep.price,
            indep.single_knock_out_price - indep.double_knock_out_price,
            1e-13,
        );

        // Exact proven pathwise inclusion orderings:
        // A_0 subset (A_0 U A_2) subset {tau_KI <= T} subset {tau_KI <= T or tau_KO <= T} subset Omega
        assert!(indep.price >= 0.0);
        assert!(indep.price <= seq_ki_ko.price + 1e-13);
        assert!(seq_ki_ko.price <= indep.single_knock_in_price + 1e-13);
        assert!(indep.single_knock_in_price <= indep.double_knock_in_price + 1e-13);
        assert!(indep.double_knock_in_price <= indep.vanilla_price + 1e-13);
        assert!(indep.price <= indep.single_knock_out_price + 1e-13);
        assert!(indep.single_knock_out_price <= seq_ko_ki.price + 1e-13);
        assert!(seq_ko_ki.price <= indep.vanilla_price + 1e-13);

        // Exact KIKO/KOKI duality: SeqKiThenKo(KI=b1, KO=b2) + SeqKoThenKi(KI=b2, KO=b1) == Vanilla
        let swapped_koki = DatedFxKikoBarrierOption {
            as_of,
            expiry_date: expiry,
            day_counter: Dc::Act365Fixed,
            side,
            trigger_style: FxKikoTriggerStyle::SequentialKoThenKi,
            spot: 1.10,
            strike: 1.11,
            knock_in_barrier: ko,
            knock_out_barrier: ki,
            domestic_df: 1.0,
            foreign_df: 1.0,
            volatility: vol,
            notional_foreign: 1.0,
            already_knocked_in: false,
            already_knocked_out: false,
        }
        .with_continuous_rates(r_dom, r_for)
        .unwrap()
        .price()
        .unwrap();
        near(
            seq_ki_ko.price + swapped_koki.price,
            indep.vanilla_price,
            1e-12,
        );

        // Independent BGK-adjusted Markov chain on ln(S) cross-check for all 3 styles.
        let is_call = side == FxOptionSide::Call;
        for (style, analytic) in [
            (FxKikoTriggerStyle::IndependentKiAndKo, indep.price),
            (FxKikoTriggerStyle::SequentialKiThenKo, seq_ki_ko.price),
            (FxKikoTriggerStyle::SequentialKoThenKi, seq_ko_ki.price),
        ] {
            let mc_grid = bgk_markov_kiko_price(&make_opt(style));
            assert!(
                (analytic - mc_grid).abs() <= 4e-4,
                "BGK mismatch for ({side:?}, ki={ki}, ko={ko}, style={style:?}): analytic={analytic:.8}, mc_grid={mc_grid:.8}, diff={:.2e}",
                (analytic - mc_grid).abs()
            );
        }

        // Exact foreign-domestic put-call symmetry for all 3 styles:
        // V_call(S, K, B_ki, B_ko, P_d, P_f) == S * K * V_put(1/S, 1/K, 1/B_ki, 1/B_ko, P_f, P_d)
        let opp_side = if is_call {
            FxOptionSide::Put
        } else {
            FxOptionSide::Call
        };
        for (style, orig) in [
            (FxKikoTriggerStyle::IndependentKiAndKo, indep.price),
            (FxKikoTriggerStyle::SequentialKiThenKo, seq_ki_ko.price),
            (FxKikoTriggerStyle::SequentialKoThenKi, seq_ko_ki.price),
        ] {
            let dual_val = DatedFxKikoBarrierOption {
                as_of,
                expiry_date: expiry,
                day_counter: Dc::Act365Fixed,
                side: opp_side,
                trigger_style: style,
                spot: 1.0 / 1.10,
                strike: 1.0 / 1.11,
                knock_in_barrier: 1.0 / ki,
                knock_out_barrier: 1.0 / ko,
                domestic_df: 1.0,
                foreign_df: 1.0,
                volatility: vol,
                notional_foreign: 1.0,
                already_knocked_in: false,
                already_knocked_out: false,
            }
            .with_continuous_rates(r_for, r_dom)
            .unwrap()
            .price()
            .unwrap();
            near(orig, 1.10 * 1.11 * dual_val.price, 1e-11);
        }
    }

    // 2. Wide KO barrier convergence to single Knock-In option.
    for style in [
        FxKikoTriggerStyle::IndependentKiAndKo,
        FxKikoTriggerStyle::SequentialKiThenKo,
    ] {
        let wide = DatedFxKikoBarrierOption {
            as_of,
            expiry_date: expiry,
            day_counter: Dc::Act365Fixed,
            side: FxOptionSide::Put,
            trigger_style: style,
            spot: 1.10,
            strike: 1.08,
            knock_in_barrier: 1.00,
            knock_out_barrier: 12.0,
            domestic_df: 1.0,
            foreign_df: 1.0,
            volatility: 0.16,
            notional_foreign: 1.0,
            already_knocked_in: false,
            already_knocked_out: false,
        }
        .with_continuous_rates(0.04, 0.01)
        .unwrap()
        .price()
        .unwrap();
        near(wide.price, wide.single_knock_in_price, 1e-11);
    }

    // 3. Same-side barriers (S_0 < KI < KO): Independent == SequentialKiThenKo == SingleKO(KO) - SingleKO(KI).
    let same_indep = DatedFxKikoBarrierOption {
        as_of,
        expiry_date: expiry,
        day_counter: Dc::Act365Fixed,
        side: FxOptionSide::Call,
        trigger_style: FxKikoTriggerStyle::IndependentKiAndKo,
        spot: 1.10,
        strike: 1.12,
        knock_in_barrier: 1.18,
        knock_out_barrier: 1.32,
        domestic_df: 1.0,
        foreign_df: 1.0,
        volatility: 0.18,
        notional_foreign: 1.0,
        already_knocked_in: false,
        already_knocked_out: false,
    }
    .with_continuous_rates(0.04, 0.015)
    .unwrap();
    let same_seq = DatedFxKikoBarrierOption {
        trigger_style: FxKikoTriggerStyle::SequentialKiThenKo,
        ..same_indep.clone()
    };
    near(
        same_indep.price().unwrap().price,
        same_seq.price().unwrap().price,
        1e-13,
    );
}

#[test]
fn fx_kiko_dual_and_arena_tape_sensitivities_and_rollback() {
    let as_of = d(2025, 2, 10);
    let expiry = d(2025, 11, 10);
    let eps = 1e-6;

    for style in [
        FxKikoTriggerStyle::IndependentKiAndKo,
        FxKikoTriggerStyle::SequentialKiThenKo,
        FxKikoTriggerStyle::SequentialKoThenKi,
    ] {
        let eval = |s: f64, k: f64, ki: f64, ko: f64, v: f64, rd: f64, rf: f64| {
            DatedFxKikoBarrierOption {
                as_of,
                expiry_date: expiry,
                day_counter: Dc::Act365Fixed,
                side: FxOptionSide::Call,
                trigger_style: style,
                spot: s,
                strike: k,
                knock_in_barrier: ki,
                knock_out_barrier: ko,
                domestic_df: 1.0,
                foreign_df: 1.0,
                volatility: v,
                notional_foreign: 1_000_000.0,
                already_knocked_in: false,
                already_knocked_out: false,
            }
            .with_continuous_rates(rd, rf)
            .unwrap()
            .price()
            .unwrap()
            .price
        };

        // Dual<1> spot delta & vega
        let dual_delta = DatedFxKikoBarrierOption {
            as_of,
            expiry_date: expiry,
            day_counter: Dc::Act365Fixed,
            side: FxOptionSide::Call,
            trigger_style: style,
            spot: Dual::<1>::variable(1.10, 0),
            strike: Dual::from_value(1.09),
            knock_in_barrier: Dual::from_value(0.99),
            knock_out_barrier: Dual::from_value(1.25),
            domestic_df: Dual::one(),
            foreign_df: Dual::one(),
            volatility: Dual::from_value(0.17),
            notional_foreign: Dual::from_value(1_000_000.0),
            already_knocked_in: false,
            already_knocked_out: false,
        }
        .with_continuous_rates(Dual::from_value(0.04), Dual::from_value(0.015))
        .unwrap()
        .price()
        .unwrap()
        .price
        .d[0];
        let fd_s = (eval(1.10 + eps, 1.09, 0.99, 1.25, 0.17, 0.04, 0.015)
            - eval(1.10 - eps, 1.09, 0.99, 1.25, 0.17, 0.04, 0.015))
            / (2.0 * eps);
        near(dual_delta, fd_s, 1e-2);

        // ArenaTape reverse-mode gradient wrt all 7 continuous inputs + rollback invariance
        let guard = TapeScope::guard();
        let (s_v, k_v, ki_v, ko_v, vol_v, rd_v, rf_v) = TapeScope::with_active(|t| {
            (
                t.variable(1.10),
                t.variable(1.09),
                t.variable(0.99),
                t.variable(1.25),
                t.variable(0.17),
                t.variable(0.04),
                t.variable(0.015),
            )
        });
        let opt = DatedFxKikoBarrierOption {
            as_of,
            expiry_date: expiry,
            day_counter: Dc::Act365Fixed,
            side: FxOptionSide::Call,
            trigger_style: style,
            spot: s_v,
            strike: k_v,
            knock_in_barrier: ki_v,
            knock_out_barrier: ko_v,
            domestic_df: TapeVar::one(),
            foreign_df: TapeVar::one(),
            volatility: vol_v,
            notional_foreign: TapeVar::from_f64(1_000_000.0),
            already_knocked_in: false,
            already_knocked_out: false,
        }
        .with_continuous_rates(rd_v, rf_v)
        .unwrap();
        let out = opt.price().unwrap().price;
        let len_after_ok = TapeScope::with_active(|t| t.len());

        // Rollback check: failing price call must leave ArenaTape length unchanged.
        let bad_opt = DatedFxKikoBarrierOption {
            volatility: TapeVar::from_f64(-0.05),
            ..opt.clone()
        };
        assert!(matches!(bad_opt.price(), Err(FxKikoError::InvalidTerms(_))));
        assert_eq!(TapeScope::with_active(|t| t.len()), len_after_ok);
        let equal_barriers = DatedFxKikoBarrierOption {
            knock_out_barrier: ki_v,
            ..opt
        };
        assert!(matches!(
            equal_barriers.price(),
            Err(FxKikoError::InvalidTerms(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), len_after_ok);

        let tape = guard.stop().unwrap();
        let grads = tape.gradient_from(out);
        let fd_k = (eval(1.10, 1.09 + eps, 0.99, 1.25, 0.17, 0.04, 0.015)
            - eval(1.10, 1.09 - eps, 0.99, 1.25, 0.17, 0.04, 0.015))
            / (2.0 * eps);
        let fd_ki = (eval(1.10, 1.09, 0.99 + eps, 1.25, 0.17, 0.04, 0.015)
            - eval(1.10, 1.09, 0.99 - eps, 1.25, 0.17, 0.04, 0.015))
            / (2.0 * eps);
        let fd_ko = (eval(1.10, 1.09, 0.99, 1.25 + eps, 0.17, 0.04, 0.015)
            - eval(1.10, 1.09, 0.99, 1.25 - eps, 0.17, 0.04, 0.015))
            / (2.0 * eps);
        let fd_v = (eval(1.10, 1.09, 0.99, 1.25, 0.17 + eps, 0.04, 0.015)
            - eval(1.10, 1.09, 0.99, 1.25, 0.17 - eps, 0.04, 0.015))
            / (2.0 * eps);
        let fd_rd = (eval(1.10, 1.09, 0.99, 1.25, 0.17, 0.04 + eps, 0.015)
            - eval(1.10, 1.09, 0.99, 1.25, 0.17, 0.04 - eps, 0.015))
            / (2.0 * eps);
        let fd_rf = (eval(1.10, 1.09, 0.99, 1.25, 0.17, 0.04, 0.015 + eps)
            - eval(1.10, 1.09, 0.99, 1.25, 0.17, 0.04, 0.015 - eps))
            / (2.0 * eps);
        near(grads.gradient(s_v), fd_s, 1e-2);
        near(grads.gradient(k_v), fd_k, 1e-2);
        near(grads.gradient(ki_v), fd_ki, 1e-2);
        near(grads.gradient(ko_v), fd_ko, 1e-2);
        near(grads.gradient(vol_v), fd_v, 1e-2);
        near(grads.gradient(rd_v), fd_rd, 1e-2);
        near(grads.gradient(rf_v), fd_rf, 1e-2);
    }
}

#[test]
fn fx_vol_time_weighting_weekends_holidays_events_ad_and_rollback() {
    // 2025-07-01 is Tuesday; 2025-07-04 is Friday (US holiday, TARGET open);
    // 2025-07-05 Sat, 2025-07-06 Sun; 2025-07-09 Wed (central-bank meeting event).
    let as_of = d(2025, 7, 1);
    let mut events = BTreeMap::new();
    let fomc_date = d(2025, 7, 9);
    events.insert(fomc_date, 3.0);

    // 1. Zero weekend weights + US/TARGET 50/50 trading centers + FOMC event jump.
    let w = FxVolTimeWeighting::try_new(
        as_of,
        Dc::Act365Fixed,
        [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        vec![
            (BitsetCalendar::target(), 0.5),
            (BitsetCalendar::us_sofr(), 0.5),
        ],
        events,
    )
    .unwrap();

    // Daily weights: Wed 7/2 = 1.0, Thu 7/3 = 1.0, Fri 7/4 (US holiday) = 0.5, Sat/Sun = 0.0, Wed 7/9 = 4.0.
    near(w.daily_weight(d(2025, 7, 2)), 1.0, 1e-15);
    near(w.daily_weight(d(2025, 7, 4)), 0.5, 1e-15);
    near(w.daily_weight(d(2025, 7, 5)), 0.0, 1e-15);
    near(w.daily_weight(d(2025, 7, 6)), 0.0, 1e-15);
    near(w.daily_weight(fomc_date), 4.0, 1e-15);

    // Weekend flattening: effective_time and interpolated total variance are completely flat Fri->Sat->Sun.
    let (d1, d2) = (d(2025, 7, 3), d(2025, 7, 14));
    let (s1, s2) = (0.10, 0.13);
    let (fri, sat, sun) = (d(2025, 7, 4), d(2025, 7, 5), d(2025, 7, 6));
    near(
        w.effective_time(fri).unwrap(),
        w.effective_time(sat).unwrap(),
        1e-15,
    );
    near(
        w.effective_time(sat).unwrap(),
        w.effective_time(sun).unwrap(),
        1e-15,
    );
    let total_var_at = |date: Date| {
        let sig = w
            .interpolate_fx_black_vol_by_date(d1, s1, d2, s2, date)
            .unwrap();
        let t = Dc::Act365Fixed.year_fraction(as_of, date, None, None);
        sig * sig * t
    };
    near(total_var_at(fri), total_var_at(sat), 1e-15);
    near(total_var_at(sat), total_var_at(sun), 1e-15);
    // Annualized vol dips over the weekend because calendar time increases while total variance stays flat.
    let sig_fri = w
        .interpolate_fx_black_vol_by_date(d1, s1, d2, s2, fri)
        .unwrap();
    let sig_sun = w
        .interpolate_fx_black_vol_by_date(d1, s1, d2, s2, sun)
        .unwrap();
    assert!(sig_sun < sig_fri);

    // Central-bank event jump variance step across 7/8 -> 7/9 is 4x a normal weekday step (7/7 -> 7/8).
    let normal_step = total_var_at(d(2025, 7, 8)) - total_var_at(d(2025, 7, 7));
    let event_step = total_var_at(fomc_date) - total_var_at(d(2025, 7, 8));
    near(event_step / normal_step, 4.0, 1e-12);

    // Smooth limits: w(t2) == w(t1) inside zero-weight weekend and t_query -> 0+.
    let t_fri = Dc::Act365Fixed.year_fraction(as_of, fri, None, None);
    let t_sat = Dc::Act365Fixed.year_fraction(as_of, sat, None, None);
    let t_sun = Dc::Act365Fixed.year_fraction(as_of, sun, None, None);
    let v_same = w
        .interpolate_fx_black_vol(t_fri, 0.12, t_sun, 0.12, t_sat)
        .unwrap();
    assert!(v_same.is_finite() && v_same > 0.0);
    let lim_0 = w
        .interpolate_fx_black_vol(0.0, 0.10, 0.25, 0.12, 0.0)
        .unwrap();
    let near_0 = w
        .interpolate_fx_black_vol(0.0, 0.10, 0.25, 0.12, 1e-9)
        .unwrap();
    near(lim_0, near_0, 1e-12);

    // Dual<1> and ArenaTape sensitivities wrt pillar vols + TapeScope::rollback_on_err zero-leak.
    let t1 = Dc::Act365Fixed.year_fraction(as_of, d1, None, None);
    let t2 = Dc::Act365Fixed.year_fraction(as_of, d2, None, None);
    let tq = Dc::Act365Fixed.year_fraction(as_of, fomc_date, None, None);
    let eps = 1e-6;
    let d_s1 = w
        .interpolate_fx_black_vol(t1, Dual::<1>::variable(s1, 0), t2, Dual::from_value(s2), tq)
        .unwrap();
    let d_s2 = w
        .interpolate_fx_black_vol(t1, Dual::from_value(s1), t2, Dual::<1>::variable(s2, 0), tq)
        .unwrap();
    let fd_s1 = (w
        .interpolate_fx_black_vol(t1, s1 + eps, t2, s2, tq)
        .unwrap()
        - w.interpolate_fx_black_vol(t1, s1 - eps, t2, s2, tq)
            .unwrap())
        / (2.0 * eps);
    let fd_s2 = (w
        .interpolate_fx_black_vol(t1, s1, t2, s2 + eps, tq)
        .unwrap()
        - w.interpolate_fx_black_vol(t1, s1, t2, s2 - eps, tq)
            .unwrap())
        / (2.0 * eps);
    near(d_s1.d[0], fd_s1, 1e-9);
    near(d_s2.d[0], fd_s2, 1e-9);

    let guard = TapeScope::guard();
    let (v_s1, v_s2) = TapeScope::with_active(|t| (t.variable(s1), t.variable(s2)));
    let sig_ad = w.interpolate_fx_black_vol(t1, v_s1, t2, v_s2, tq).unwrap();
    let len_ok = TapeScope::with_active(|t| t.len());
    // Negative forward variance must fail and roll back active ArenaTape cleanly.
    assert!(matches!(
        w.interpolate_fx_black_vol(t1, TapeVar::from_f64(0.50), t2, TapeVar::from_f64(0.05), tq),
        Err(FxVolTimeWeightingError::InvalidVolatility(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_ok);
    let tape = guard.stop().unwrap();
    let g = tape.gradient_from(sig_ad);
    near(g.gradient(v_s1), fd_s1, 1e-9);
    near(g.gradient(v_s2), fd_s2, 1e-9);
}

#[test]
fn mtm_reset_xccy_bootstrap_second_order_ift_dual2_and_arena_hessian() {
    let as_of = d(2025, 5, 19);
    let cal = Arc::new(BitsetCalendar::target());
    let empty_fix = BTreeMap::new();

    // 1. Exact audit trigger: 1-period 1Y MtM-reset XCCY bootstrap with Dual2<1> & ArenaTape Hessian
    //    on quote = -0.002 (verifies both 2*F_{q,y}*y'_q and F_{yy}*(y'_q)^2 curvature terms).
    let q0 = -0.002;
    let eval_1p = |q: f64| -> f64 {
        let dd = FlatForwardCurve::new(as_of, 0.042);
        let dp = FlatForwardCurve::new(as_of, 0.046);
        let fp = FlatForwardCurve::new(as_of, 0.029);
        let mkt = MtmResetXccyMarket {
            as_of,
            spot_date: as_of,
            spot_fx: 1.10,
            domestic_discount: &dd,
            domestic_discount_dc: Dc::Act365Fixed,
            domestic_projection: &dp,
            domestic_projection_dc: Dc::Act365Fixed,
            foreign_xccy_discount: &fp,
            foreign_xccy_discount_dc: Dc::Act365Fixed,
            foreign_projection: &fp,
            foreign_projection_dc: Dc::Act365Fixed,
            fx_fixings: &empty_fix,
            domestic_rate_fixings: &empty_fix,
            foreign_rate_fixings: &empty_fix,
            today_fixing: TodayFixing::Forecast,
            include_settlement_payments: true,
        };
        let fs = make_sched(as_of, Period::Years(1), Period::Years(1), &cal);
        let ds = make_sched(as_of, Period::Years(1), Period::Years(1), &cal);
        let fc = leg_cfg(&cal, Dc::Act360, 0);
        let dc = leg_cfg(&cal, Dc::Act360, 0);
        let spec = MtmResetSwapScheduleSpec {
            foreign_schedule: &fs,
            foreign_cfg: &fc,
            domestic_schedule: &ds,
            domestic_cfg: &dc,
            fx_fixing_days: 0,
            fx_fixing_calendar: &cal,
        };
        let swap = DatedMtmResetXccyBasisSwap::try_new(
            MtmResetXccyDirection::PayForeignReceiveDomestic,
            1.0,
            0.0,
            0.0,
            &spec,
        )
        .unwrap();
        let helper =
            MtmResetXccyBasisHelper::try_new(swap, MtmResetXccyBasisQuoteSide::ForeignLeg, q)
                .unwrap();
        MtmResetXccyBasisHelper::bootstrap_foreign_xccy_curve(&[helper], &mkt)
            .unwrap()
            .discounts[0]
    };

    let dd1 = FlatForwardCurve::new(as_of, Dual2::<1>::from_value(0.042));
    let dp1 = FlatForwardCurve::new(as_of, Dual2::<1>::from_value(0.046));
    let fp1 = FlatForwardCurve::new(as_of, Dual2::<1>::from_value(0.029));
    let mkt1 = MtmResetXccyMarket {
        as_of,
        spot_date: as_of,
        spot_fx: Dual2::from_value(1.10),
        domestic_discount: &dd1,
        domestic_discount_dc: Dc::Act365Fixed,
        domestic_projection: &dp1,
        domestic_projection_dc: Dc::Act365Fixed,
        foreign_xccy_discount: &fp1,
        foreign_xccy_discount_dc: Dc::Act365Fixed,
        foreign_projection: &fp1,
        foreign_projection_dc: Dc::Act365Fixed,
        fx_fixings: &empty_fix,
        domestic_rate_fixings: &empty_fix,
        foreign_rate_fixings: &empty_fix,
        today_fixing: TodayFixing::Forecast,
        include_settlement_payments: true,
    };
    let fs1 = make_sched(as_of, Period::Years(1), Period::Years(1), &cal);
    let ds1 = make_sched(as_of, Period::Years(1), Period::Years(1), &cal);
    let fc1 = leg_cfg(&cal, Dc::Act360, 0);
    let dc1 = leg_cfg(&cal, Dc::Act360, 0);
    let spec1 = MtmResetSwapScheduleSpec {
        foreign_schedule: &fs1,
        foreign_cfg: &fc1,
        domestic_schedule: &ds1,
        domestic_cfg: &dc1,
        fx_fixing_days: 0,
        fx_fixing_calendar: &cal,
    };
    let swap1 = DatedMtmResetXccyBasisSwap::try_new(
        MtmResetXccyDirection::PayForeignReceiveDomestic,
        Dual2::from_value(1.0),
        Dual2::zero(),
        Dual2::zero(),
        &spec1,
    )
    .unwrap();
    let h1 = MtmResetXccyBasisHelper::try_new(
        swap1,
        MtmResetXccyBasisQuoteSide::ForeignLeg,
        Dual2::variable(q0, 0),
    )
    .unwrap();
    let p1_d2 = MtmResetXccyBasisHelper::bootstrap_foreign_xccy_curve(&[h1], &mkt1)
        .unwrap()
        .discounts[0];
    let h = 1e-4;
    let p_0 = eval_1p(q0);
    let p_p = eval_1p(q0 + h);
    let p_m = eval_1p(q0 - h);
    let fd_d1 = (p_p - p_m) / (2.0 * h);
    let fd_d2 = (p_p - 2.0 * p_0 + p_m) / (h * h);
    near(p1_d2.val, p_0, 1e-13);
    near(p1_d2.d1[0], fd_d1, 1e-7);
    near(p1_d2.d2[0][0], fd_d2, 1e-5);
    // Closed-form 1-period identity: P(q) = c / (a + b q) => P''(q) = 2 * P'(q)^2 / P(q).
    near(
        p1_d2.d2[0][0],
        2.0 * p1_d2.d1[0] * p1_d2.d1[0] / p1_d2.val,
        1e-12,
    );

    // 2. Multi-pillar (1Y, 2Y) 4-parameter joint Hessian wrt [q1, q2, r_dd, r_fp]:
    //    Dual2<4> matches ArenaTape guard_with_hessian() and 2nd-order central FD.
    let x0 = [-0.0018, -0.0023, 0.042, 0.029];
    let eval_multi = |x: [f64; 4]| -> f64 {
        let dd = FlatForwardCurve::new(as_of, x[2]);
        let dp = FlatForwardCurve::new(as_of, 0.046);
        let fp = FlatForwardCurve::new(as_of, x[3]);
        let mkt = MtmResetXccyMarket {
            as_of,
            spot_date: as_of,
            spot_fx: 1.10,
            domestic_discount: &dd,
            domestic_discount_dc: Dc::Act365Fixed,
            domestic_projection: &dp,
            domestic_projection_dc: Dc::Act365Fixed,
            foreign_xccy_discount: &fp,
            foreign_xccy_discount_dc: Dc::Act365Fixed,
            foreign_projection: &fp,
            foreign_projection_dc: Dc::Act365Fixed,
            fx_fixings: &empty_fix,
            domestic_rate_fixings: &empty_fix,
            foreign_rate_fixings: &empty_fix,
            today_fixing: TodayFixing::Forecast,
            include_settlement_payments: true,
        };
        let hs: Vec<_> = [(1, x[0]), (2, x[1])]
            .into_iter()
            .map(|(y, q)| {
                let fs = make_sched(as_of, Period::Years(y), Period::Months(6), &cal);
                let ds = make_sched(as_of, Period::Years(y), Period::Months(6), &cal);
                let fc = leg_cfg(&cal, Dc::Act360, 0);
                let dc = leg_cfg(&cal, Dc::Act360, 0);
                let spec = MtmResetSwapScheduleSpec {
                    foreign_schedule: &fs,
                    foreign_cfg: &fc,
                    domestic_schedule: &ds,
                    domestic_cfg: &dc,
                    fx_fixing_days: 0,
                    fx_fixing_calendar: &cal,
                };
                let swap = DatedMtmResetXccyBasisSwap::try_new(
                    MtmResetXccyDirection::PayForeignReceiveDomestic,
                    1.0,
                    0.0,
                    0.0,
                    &spec,
                )
                .unwrap();
                MtmResetXccyBasisHelper::try_new(swap, MtmResetXccyBasisQuoteSide::ForeignLeg, q)
                    .unwrap()
            })
            .collect();
        MtmResetXccyBasisHelper::bootstrap_foreign_xccy_curve(&hs, &mkt)
            .unwrap()
            .discount_factor(1.5)
    };

    let u: [Dual2<4>; 4] = std::array::from_fn(|i| Dual2::variable(x0[i], i));
    let dd_d2 = FlatForwardCurve::new(as_of, u[2]);
    let dp_d2 = FlatForwardCurve::new(as_of, Dual2::from_value(0.046));
    let fp_d2 = FlatForwardCurve::new(as_of, u[3]);
    let mkt_d2 = MtmResetXccyMarket {
        as_of,
        spot_date: as_of,
        spot_fx: Dual2::from_value(1.10),
        domestic_discount: &dd_d2,
        domestic_discount_dc: Dc::Act365Fixed,
        domestic_projection: &dp_d2,
        domestic_projection_dc: Dc::Act365Fixed,
        foreign_xccy_discount: &fp_d2,
        foreign_xccy_discount_dc: Dc::Act365Fixed,
        foreign_projection: &fp_d2,
        foreign_projection_dc: Dc::Act365Fixed,
        fx_fixings: &empty_fix,
        domestic_rate_fixings: &empty_fix,
        foreign_rate_fixings: &empty_fix,
        today_fixing: TodayFixing::Forecast,
        include_settlement_payments: true,
    };
    let hs_d2: Vec<_> = [(1, u[0]), (2, u[1])]
        .into_iter()
        .map(|(y, q)| {
            let fs = make_sched(as_of, Period::Years(y), Period::Months(6), &cal);
            let ds = make_sched(as_of, Period::Years(y), Period::Months(6), &cal);
            let fc = leg_cfg(&cal, Dc::Act360, 0);
            let dc = leg_cfg(&cal, Dc::Act360, 0);
            let spec = MtmResetSwapScheduleSpec {
                foreign_schedule: &fs,
                foreign_cfg: &fc,
                domestic_schedule: &ds,
                domestic_cfg: &dc,
                fx_fixing_days: 0,
                fx_fixing_calendar: &cal,
            };
            let swap = DatedMtmResetXccyBasisSwap::try_new(
                MtmResetXccyDirection::PayForeignReceiveDomestic,
                Dual2::from_value(1.0),
                Dual2::zero(),
                Dual2::zero(),
                &spec,
            )
            .unwrap();
            MtmResetXccyBasisHelper::try_new(swap, MtmResetXccyBasisQuoteSide::ForeignLeg, q)
                .unwrap()
        })
        .collect();
    let df_d2 = MtmResetXccyBasisHelper::bootstrap_foreign_xccy_curve(&hs_d2, &mkt_d2)
        .unwrap()
        .discount_factor(1.5);

    let guard = TapeScope::guard_with_hessian();
    let tv: [TapeVar; 4] = TapeScope::with_active(|t| std::array::from_fn(|i| t.variable(x0[i])));
    let dd_tv = FlatForwardCurve::new(as_of, tv[2]);
    let dp_tv = FlatForwardCurve::new(as_of, TapeVar::from_f64(0.046));
    let fp_tv = FlatForwardCurve::new(as_of, tv[3]);
    let mkt_tv = MtmResetXccyMarket {
        as_of,
        spot_date: as_of,
        spot_fx: TapeVar::from_f64(1.10),
        domestic_discount: &dd_tv,
        domestic_discount_dc: Dc::Act365Fixed,
        domestic_projection: &dp_tv,
        domestic_projection_dc: Dc::Act365Fixed,
        foreign_xccy_discount: &fp_tv,
        foreign_xccy_discount_dc: Dc::Act365Fixed,
        foreign_projection: &fp_tv,
        foreign_projection_dc: Dc::Act365Fixed,
        fx_fixings: &empty_fix,
        domestic_rate_fixings: &empty_fix,
        foreign_rate_fixings: &empty_fix,
        today_fixing: TodayFixing::Forecast,
        include_settlement_payments: true,
    };
    let hs_tv: Vec<_> = [(1, tv[0]), (2, tv[1])]
        .into_iter()
        .map(|(y, q)| {
            let fs = make_sched(as_of, Period::Years(y), Period::Months(6), &cal);
            let ds = make_sched(as_of, Period::Years(y), Period::Months(6), &cal);
            let fc = leg_cfg(&cal, Dc::Act360, 0);
            let dc = leg_cfg(&cal, Dc::Act360, 0);
            let spec = MtmResetSwapScheduleSpec {
                foreign_schedule: &fs,
                foreign_cfg: &fc,
                domestic_schedule: &ds,
                domestic_cfg: &dc,
                fx_fixing_days: 0,
                fx_fixing_calendar: &cal,
            };
            let swap = DatedMtmResetXccyBasisSwap::try_new(
                MtmResetXccyDirection::PayForeignReceiveDomestic,
                TapeVar::from_f64(1.0),
                TapeVar::zero(),
                TapeVar::zero(),
                &spec,
            )
            .unwrap();
            MtmResetXccyBasisHelper::try_new(swap, MtmResetXccyBasisQuoteSide::ForeignLeg, q)
                .unwrap()
        })
        .collect();
    let df_tv = MtmResetXccyBasisHelper::bootstrap_foreign_xccy_curve(&hs_tv, &mkt_tv)
        .unwrap()
        .discount_factor(1.5);
    let tape = guard.stop().unwrap();
    let (tv_val, tv_grad, tv_hess) = tape.value_grad_and_hessian(&df_tv, &tv);

    near(tv_val, df_d2.val, 1e-13);
    let step = 1e-4;
    for i in 0..4 {
        near(tv_grad[i], df_d2.d1[i], 1e-11);
        for j in 0..4 {
            near(tv_hess[i][j], df_d2.d2[i][j], 1e-9);
            let fd_ij = if i == j {
                let (mut xp, mut xm) = (x0, x0);
                xp[i] += step;
                xm[i] -= step;
                (eval_multi(xp) - 2.0 * eval_multi(x0) + eval_multi(xm)) / (step * step)
            } else {
                let (mut xpp, mut xpm, mut xmp, mut xmm) = (x0, x0, x0, x0);
                xpp[i] += step;
                xpp[j] += step;
                xpm[i] += step;
                xpm[j] -= step;
                xmp[i] -= step;
                xmp[j] += step;
                xmm[i] -= step;
                xmm[j] -= step;
                (eval_multi(xpp) - eval_multi(xpm) - eval_multi(xmp) + eval_multi(xmm))
                    / (4.0 * step * step)
            };
            near(df_d2.d2[i][j], fd_ij, 1e-4 * fd_ij.abs().max(1.0));
        }
    }
}

#[test]
fn fx_vol_time_weighting_thirty360_continuity_and_zero_vol_pillar_tangent() {
    // 1. Thirty360(European) & Thirty360(BondBasis): zero jump discontinuities on zero-dt pairs.
    let as_of = d(2025, 7, 1);
    for conv in [
        Thirty360Convention::European,
        Thirty360Convention::BondBasis,
    ] {
        let dc = Dc::Thirty360(conv);
        let w = FxVolTimeWeighting::try_new(
            as_of,
            dc.clone(),
            [1.0, 1.0, 1.0, 1.0, 1.0, 0.25, 0.25],
            vec![],
            BTreeMap::new(),
        )
        .unwrap();
        let (d30, d31, d01) = (d(2025, 7, 30), d(2025, 7, 31), d(2025, 8, 1));
        for dt_check in [d30, d31, d01] {
            let t = dc.year_fraction(as_of, dt_check, None, None);
            near(
                w.effective_time_fraction(t).unwrap(),
                w.effective_time(dt_check).unwrap(),
                1e-14,
            );
            let eps = 1e-8;
            let wl = w.effective_time_fraction(t - eps).unwrap();
            let wm = w.effective_time_fraction(t).unwrap();
            let wr = w.effective_time_fraction(t + eps).unwrap();
            assert!(wl <= wm + 1e-15 && wm <= wr + 1e-15);
            near(wl, wm, 1e-6);
            near(wr, wm, 1e-6);
        }
        // Uniform unit weights => w(t) == t identically for Thirty360.
        let w_unit =
            FxVolTimeWeighting::try_new(as_of, dc.clone(), [1.0; 7], vec![], BTreeMap::new())
                .unwrap();
        for t in [15.0 / 360.0, 29.0 / 360.0, 30.0 / 360.0, 0.5] {
            near(w_unit.effective_time_fraction(t).unwrap(), t, 1e-13);
        }
    }

    // Also verify as_of = 2025-07-30 under Thirty360(European) where day 1 (7/31) has dt == 0.
    let dc_eu = Dc::Thirty360(Thirty360Convention::European);
    let w_jul30 = FxVolTimeWeighting::try_new(
        d(2025, 7, 30),
        dc_eu,
        [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        vec![],
        BTreeMap::new(),
    )
    .unwrap();
    near(w_jul30.effective_time(d(2025, 7, 31)).unwrap(), 0.0, 1e-15);
    near(w_jul30.effective_time_fraction(1e-9).unwrap(), 1e-9, 1e-14);
    let lim0 = w_jul30
        .interpolate_fx_black_vol(0.0, 0.10, 0.25, 0.12, 0.0)
        .unwrap();
    let near0 = w_jul30
        .interpolate_fx_black_vol(0.0, 0.10, 0.25, 0.12, 1e-9)
        .unwrap();
    near(lim0, near0, 1e-12);

    // 2. Zero-vol pillar tangent preservation on Dual<1> and ArenaTape for 0 < tq <= t1, alpha==0, alpha==1.
    let w = FxVolTimeWeighting::try_new(
        as_of,
        Dc::Act365Fixed,
        [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        vec![],
        BTreeMap::new(),
    )
    .unwrap();
    let t1 = Dc::Act365Fixed.year_fraction(as_of, d(2025, 7, 10), None, None);
    let t2 = Dc::Act365Fixed.year_fraction(as_of, d(2025, 7, 24), None, None);
    let tq_pre = Dc::Act365Fixed.year_fraction(as_of, d(2025, 7, 7), None, None);
    let (w1, wq_pre) = (
        w.effective_time_fraction(t1).unwrap(),
        w.effective_time_fraction(tq_pre).unwrap(),
    );
    let expected_pre_slope = ((t1 / tq_pre) * (wq_pre / w1)).sqrt();
    let d_pre = w
        .interpolate_fx_black_vol(
            t1,
            Dual::<1>::variable(0.0, 0),
            t2,
            Dual::from_value(0.15),
            tq_pre,
        )
        .unwrap();
    near(d_pre.val, 0.0, 1e-15);
    near(d_pre.d[0], expected_pre_slope, 1e-12);

    // At tq == t1 (alpha == 0): d(sigma(t1))/d(sigma1) == 1.0 even at sigma1 == 0.
    let d_at_t1 = w
        .interpolate_fx_black_vol(
            t1,
            Dual::<1>::variable(0.0, 0),
            t2,
            Dual::from_value(0.15),
            t1,
        )
        .unwrap();
    near(d_at_t1.val, 0.0, 1e-15);
    near(d_at_t1.d[0], 1.0, 1e-12);

    // At tq == t2 (alpha == 1) with sigma1 == sigma2 == 0: d(sigma(t2))/d(sigma2) == 1.0.
    let d_at_t2 = w
        .interpolate_fx_black_vol(
            t1,
            Dual::from_value(0.0),
            t2,
            Dual::<1>::variable(0.0, 0),
            t2,
        )
        .unwrap();
    near(d_at_t2.val, 0.0, 1e-15);
    near(d_at_t2.d[0], 1.0, 1e-12);

    // ArenaTape check for 0 < tq < t1 and tq == t1 at sigma1 == 0.
    let guard = TapeScope::guard();
    let s1_tv = TapeScope::with_active(|t| t.variable(0.0));
    let out_pre = w
        .interpolate_fx_black_vol(t1, s1_tv, t2, TapeVar::from_f64(0.15), tq_pre)
        .unwrap();
    let out_t1 = w
        .interpolate_fx_black_vol(t1, s1_tv, t2, TapeVar::from_f64(0.15), t1)
        .unwrap();
    let tape = guard.stop().unwrap();
    near(
        tape.gradient_from(out_pre).gradient(s1_tv),
        expected_pre_slope,
        1e-12,
    );
    near(tape.gradient_from(out_t1).gradient(s1_tv), 1.0, 1e-12);
}

#[test]
fn fx_kiko_explicit_barrier_directions_seasoned_ko_breach() {
    let as_of = d(2025, 1, 15);
    let expiry = d(2026, 1, 15);

    // 1. Seasoned Down-In (0.98) / Up-Out (1.24) already knocked in, spot = 1.26 > KO = 1.24:
    //    explicit directions (ki_is_up = false, ko_is_up = true) immediately knock out to 0.0.
    for style in [
        FxKikoTriggerStyle::IndependentKiAndKo,
        FxKikoTriggerStyle::SequentialKiThenKo,
    ] {
        let opt = DatedFxKikoBarrierOption {
            as_of,
            expiry_date: expiry,
            day_counter: Dc::Act365Fixed,
            side: FxOptionSide::Call,
            trigger_style: style,
            spot: 1.26,
            strike: 1.11,
            knock_in_barrier: 0.98,
            knock_out_barrier: 1.24,
            domestic_df: 1.0,
            foreign_df: 1.0,
            volatility: 0.18,
            notional_foreign: 1_000_000.0,
            already_knocked_in: true,
            already_knocked_out: false,
        }
        .with_continuous_rates(0.045, 0.015)
        .unwrap();
        let val = opt.price_with_barrier_directions(false, true).unwrap();
        near(val.price, 0.0, 1e-15);
        near(val.single_knock_out_price, 0.0, 1e-15);
    }

    // 2. Mirror seasoned Up-In (1.24) / Down-Out (0.98) already knocked in, spot = 0.95 < KO = 0.98.
    let down_out = DatedFxKikoBarrierOption {
        as_of,
        expiry_date: expiry,
        day_counter: Dc::Act365Fixed,
        side: FxOptionSide::Put,
        trigger_style: FxKikoTriggerStyle::IndependentKiAndKo,
        spot: 0.95,
        strike: 1.10,
        knock_in_barrier: 1.24,
        knock_out_barrier: 0.98,
        domestic_df: 1.0,
        foreign_df: 1.0,
        volatility: 0.18,
        notional_foreign: 1.0,
        already_knocked_in: true,
        already_knocked_out: false,
    }
    .with_continuous_rates(0.045, 0.015)
    .unwrap();
    near(
        down_out
            .price_with_barrier_directions(true, false)
            .unwrap()
            .price,
        0.0,
        1e-15,
    );

    // 3. Unbreached spot inside (0.98, 1.24): explicit directions match default price() identically.
    for style in [
        FxKikoTriggerStyle::IndependentKiAndKo,
        FxKikoTriggerStyle::SequentialKiThenKo,
        FxKikoTriggerStyle::SequentialKoThenKi,
    ] {
        let live = DatedFxKikoBarrierOption {
            as_of,
            expiry_date: expiry,
            day_counter: Dc::Act365Fixed,
            side: FxOptionSide::Call,
            trigger_style: style,
            spot: 1.10,
            strike: 1.11,
            knock_in_barrier: 0.98,
            knock_out_barrier: 1.24,
            domestic_df: 1.0,
            foreign_df: 1.0,
            volatility: 0.18,
            notional_foreign: 1.0,
            already_knocked_in: false,
            already_knocked_out: false,
        }
        .with_continuous_rates(0.045, 0.015)
        .unwrap();
        near(
            live.price_with_barrier_directions(false, true)
                .unwrap()
                .price,
            live.price().unwrap().price,
            1e-15,
        );
    }

    // 4. SequentialKiThenKo with already_knocked_in = false and spot = 1.26 > KO = 1.24:
    //    KO is not active until KI (0.98) is hit, so price > 0 (while IndependentKiAndKo == 0).
    let unactivated = DatedFxKikoBarrierOption {
        as_of,
        expiry_date: expiry,
        day_counter: Dc::Act365Fixed,
        side: FxOptionSide::Call,
        trigger_style: FxKikoTriggerStyle::SequentialKiThenKo,
        spot: 1.26,
        strike: 1.11,
        knock_in_barrier: 0.98,
        knock_out_barrier: 1.24,
        domestic_df: 1.0,
        foreign_df: 1.0,
        volatility: 0.22,
        notional_foreign: 1.0,
        already_knocked_in: false,
        already_knocked_out: false,
    }
    .with_continuous_rates(0.045, 0.015)
    .unwrap();
    assert!(
        unactivated
            .price_with_barrier_directions(false, true)
            .unwrap()
            .price
            > 0.0
    );
    let indep_breached = DatedFxKikoBarrierOption {
        trigger_style: FxKikoTriggerStyle::IndependentKiAndKo,
        ..unactivated
    };
    near(
        indep_breached
            .price_with_barrier_directions(false, true)
            .unwrap()
            .price,
        0.0,
        1e-15,
    );
}

#[test]
fn fx_vol_time_weighting_origin_and_terminal_fraction_match_dates() {
    let today = d(2025, 7, 1);
    for dc in [
        Dc::Act360IncludeLast,
        Dc::Act36525IncludeLast,
        Dc::Act366IncludeLast,
        Dc::OneDayCounter,
    ] {
        let w = FxVolTimeWeighting::try_new(today, dc.clone(), [1.; 7], vec![], BTreeMap::new())
            .unwrap();
        let tomorrow = today.add_days(1);
        let t1 = dc.year_fraction(today, tomorrow, None, None);
        near(
            w.interpolate_fx_black_vol_by_date(today, 0.1, tomorrow, 0.2, today)
                .unwrap(),
            0.2,
            1e-15,
        );
        near(
            w.interpolate_fx_black_vol(1e-16, 0.1, 2e-16, 0.2, 2e-16)
                .unwrap(),
            0.2,
            1e-15,
        );
        assert!(
            w.interpolate_fx_black_vol(0., 0.1, 1., f64::MAX, 1.)
                .is_err()
        );
        near(w.effective_time_fraction(t1 / 4.).unwrap(), t1 / 4., 1e-15);
        near(
            w.effective_time_fraction(t1).unwrap(),
            w.effective_time(tomorrow).unwrap(),
            1e-15,
        );
    }
}

#[test]
fn fx_vol_time_weighting_independent_of_weight_scale() {
    let today = d(2025, 7, 1);
    let weights = |scale| {
        FxVolTimeWeighting::try_new(
            today,
            Dc::Act365Fixed,
            [scale; 7],
            vec![],
            BTreeMap::from([(today.add_days(4), 3. * scale)]),
        )
        .unwrap()
    };
    let (a, b) = (weights(1.), weights(1e-16));
    let query = |w: &FxVolTimeWeighting, days| {
        w.interpolate_fx_black_vol(3. / 365., 0.1, 8. / 365., 0.2, days / 365.)
            .unwrap()
    };
    for days in [0., 1.5, 3., 3.5, 4., 8., 10.] {
        near(query(&a, days), query(&b, days), 1e-14);
    }
}

#[test]
fn fx_vol_time_weighting_rejects_nonfinite_aggregates() {
    let today = d(2025, 7, 1);
    let weights = |centers, events| {
        FxVolTimeWeighting::try_new(today, Dc::Act365Fixed, [f64::MAX; 7], centers, events)
    };
    let w = weights(vec![], BTreeMap::new()).unwrap();
    assert!(w.cumulative_weight(today.add_days(2)).is_err());
    assert!(w.effective_time_fraction(2.).is_err());
    assert!(w.effective_time(today.add_days(730)).is_err());
    assert!(weights(vec![], BTreeMap::from([(today.add_days(1), f64::MAX)])).is_err());
    assert!(
        weights(
            vec![(BitsetCalendar::target(), f64::MAX); 2],
            BTreeMap::new()
        )
        .is_err()
    );
}

#[test]
fn fx_vol_time_weighting_forward_variance_guard_scales_with_maturity() {
    let weights = FxVolTimeWeighting::try_new(
        d(2025, 7, 1),
        Dc::Act365Fixed,
        [1.; 7],
        vec![],
        BTreeMap::new(),
    )
    .unwrap();
    for t in [1e-16, 1., 100.] {
        assert!(matches!(
            weights.interpolate_fx_black_vol(t, 0.2, 2. * t, 0.1, t),
            Err(FxVolTimeWeightingError::InvalidVolatility(_))
        ));
        let flat_variance = (0.2 / std::f64::consts::SQRT_2).next_down();
        assert!(
            weights
                .interpolate_fx_black_vol(t, 0.2, 2. * t, flat_variance, t)
                .is_ok()
        );
    }
}

mod kiko_cashflows {
    use super::*;
    use FxKikoTriggerStyle::*;
    fn option<T: Real>(
        spot: T,
        ki: T,
        ko: T,
        vol: T,
        style: FxKikoTriggerStyle,
    ) -> DatedFxKikoBarrierOption<T> {
        DatedFxKikoBarrierOption {
            as_of: d(2025, 1, 1),
            expiry_date: d(2026, 1, 1),
            day_counter: Dc::Act365Fixed,
            side: FxOptionSide::Call,
            trigger_style: style,
            spot,
            strike: T::one(),
            knock_in_barrier: ki,
            knock_out_barrier: ko,
            domestic_df: T::one(),
            foreign_df: T::one(),
            volatility: vol,
            notional_foreign: T::one(),
            already_knocked_in: false,
            already_knocked_out: false,
        }
    }

    #[test]
    fn same_direction_second_trigger_is_tested_at_activation() {
        for (a, b, up) in [(1.3, 1.2, true), (0.8, 0.9, false)] {
            let mut o = option(1., a, b, 0.2, SequentialKiThenKo);
            if !up {
                o.side = FxOptionSide::Put;
            }
            // On hitting the farther KI the KO is already breached.
            assert_eq!(o.price().unwrap().price, 0.);
            assert_eq!(o.price_with_barrier_directions(up, up).unwrap().price, 0.);
            std::mem::swap(&mut o.knock_in_barrier, &mut o.knock_out_barrier);
            o.trigger_style = SequentialKoThenKi;
            let r = o.price().unwrap();
            assert_eq!(r.price, r.vanilla_price);
            assert_eq!(
                o.price_with_barrier_directions(up, up).unwrap().price,
                r.price
            );
        }
        let at_ki = option(1., 1., 1.2, 0.2, SequentialKiThenKo)
            .price()
            .unwrap();
        assert_eq!(at_ki.price, at_ki.single_knock_out_price);
        let at_ko = option(1., 0.9, 1., 0.2, SequentialKoThenKi)
            .price()
            .unwrap();
        assert_eq!(at_ko.price, at_ko.single_knock_in_price);
    }

    #[test]
    fn sequential_crossing_converges_to_the_deterministic_forward() {
        let mut o = option(1., 0.989, 1.2, 1e-14, SequentialKiThenKo);
        o.strike = 0.9;
        o.foreign_df = (-0.04_f64).exp();
        // The path crosses KI from above and ends well inside KO.
        let r = o.price().unwrap();
        near(r.price, o.foreign_df - o.strike, 2e-15);
        near(r.price, r.single_knock_in_price, 2e-15);
    }

    #[test]
    fn tiny_width_preserves_the_atm_knock_out_and_its_gamma() {
        type D = Dual2<1>;
        let c = D::from_f64;
        let vol = 1e-190;
        let r = option(
            D::variable(1., 0),
            c(0.98),
            c(1.05),
            c(vol),
            IndependentKiAndKo,
        )
        .price()
        .unwrap();
        let pdf = 1. / std::f64::consts::TAU.sqrt();
        assert_eq!(r.price.val, 0.);
        assert_eq!(r.single_knock_in_price.val, 0.);
        near(r.single_knock_out_price.val / vol, pdf, 1e-15);
        near(r.single_knock_out_price.d1[0], 0.5, 1e-15);
        near(r.single_knock_out_price.d2[0][0] * vol, pdf, 1e-15);
    }

    #[test]
    fn independent_kiko_keeps_both_the_hit_tail_and_the_exact_empty_payoff() {
        // Truncated Gaussian image integrals evaluated at 105 and 495 digits.
        let r = option(1., 0.4, 1.1, 0.1, IndependentKiAndKo)
            .price()
            .unwrap();
        near(r.price / 1.3952605716586382e-77, 1., 1e-11);
        let mut o = option(
            1e190,
            1.831563888873418e188,
            1.3e190,
            0.2,
            IndependentKiAndKo,
        );
        o.strike = o.spot;
        let r = o.price().unwrap();
        near(r.price / 1.8165746869576805e-162, 1., 1e-11);
        for style in [IndependentKiAndKo, SequentialKiThenKo] {
            let mut o = option(1., 0.95, 1.1, 0.15, style)
                .with_continuous_rates(0.03, 0.02)
                .unwrap();
            for k in [1.1, 1.1_f64.next_up()] {
                o.strike = k;
                assert_eq!(o.price().unwrap().price, 0.);
            }
            o.strike = 1.1_f64.next_down();
            assert!(o.price().unwrap().price > 0.);
        }
    }

    #[test]
    fn adjacent_walls_can_leave_nonzero_cash_even_when_the_ko_prices_round_equal() {
        for style in [IndependentKiAndKo, SequentialKiThenKo] {
            let mut o = option(1., 0.8, 0.8_f64.next_down(), 0.2, style);
            near(o.price().unwrap().price / 3.546165602620231e-18, 1., 2e-12);
            o.knock_out_barrier = 0.8_f64.next_up();
            assert_eq!(o.price().unwrap().price, 0.);
        }
    }
}

mod variance_clock {
    use super::*;
    fn uniform() -> FxVolTimeWeighting {
        FxVolTimeWeighting::try_new(
            d(2025, 1, 1),
            Dc::Act365Fixed,
            [1.; 7],
            vec![],
            BTreeMap::new(),
        )
        .unwrap()
    }

    #[test]
    fn a_past_event_does_not_change_the_forward_interval() {
        let origin = d(2025, 1, 1);
        for weight in [1., f64::from_bits(1)] {
            for early in [0., 1e20] {
                let w = FxVolTimeWeighting::try_new(
                    origin,
                    Dc::Act365Fixed,
                    [weight; 7],
                    vec![],
                    BTreeMap::from([
                        (origin.add_days(1), early),
                        (origin.add_days(4), 3. * weight),
                    ]),
                )
                .unwrap();
                // Four units accrue on day 4, then four over days 5 to 8.
                let out = w
                    .interpolate_fx_black_vol_by_date(
                        origin.add_days(3),
                        0.1,
                        origin.add_days(8),
                        0.2,
                        origin.add_days(4),
                    )
                    .unwrap();
                near(
                    out,
                    ((3. * 0.1_f64.powi(2) + 8. * 0.2_f64.powi(2)) / 8.).sqrt(),
                    1e-15,
                );
            }
        }
        let w = FxVolTimeWeighting::try_new(
            origin,
            Dc::Act365Fixed,
            [1e190; 7],
            vec![
                (BitsetCalendar::target(), 1e-190),
                (BitsetCalendar::us_sofr(), 1e190),
            ],
            BTreeMap::new(),
        )
        .unwrap();
        near(w.daily_weight(d(2025, 7, 4)) / 1e-190, 1., 1e-14);
    }

    #[test]
    fn tiny_volatility_retains_its_level_gradient_and_forward_variance_sign() {
        let w = uniform();
        let sigma = 1e-190;
        let x = Dual2::<1>::variable(sigma, 0);
        let y = Dual2::from_f64(sigma);
        for (t, a) in [(1.4, 3. / 7.), (4., -0.5), (32., -30. / 32.)] {
            let v = w.interpolate_fx_black_vol(1., x, 2., y, t).unwrap();
            near(v.val / sigma, 1., 2e-15);
            near(v.d1[0], a, 2e-15);
            near(v.d2[0][0] * sigma, a * (1. - a), 2e-14);
        }
        assert!(matches!(
            w.interpolate_fx_black_vol(1., sigma, 2., sigma * 0.5, 1.5),
            Err(FxVolTimeWeightingError::InvalidVolatility(_))
        ));
        // The large volatility has finite total variance at this short tenor.
        let v = w
            .interpolate_fx_black_vol(1e-190, 1e190, 2e-190, 1.1e190, 1.5e-190)
            .unwrap();
        near(v / 1e190, ((1. + 2. * 1.1_f64.powi(2)) / 3.).sqrt(), 1e-14);
    }

    #[test]
    fn adjacent_pillars_and_roundoff_limited_forward_variance() {
        let w = uniform();
        let t = 1.0_f64.next_up();
        let x = Dual2::<1>::variable(0.2, 0);
        let far = w.interpolate_fx_black_vol(1., x, t, x, 32.).unwrap();
        near(far.val, 0.2, 1e-15);
        near(far.d1[0], 1., 1e-13);
        near(far.d2[0][0], 0., 1e-13);

        let y = Dual2::<2>::variable(0.2_f64.next_down(), 1);
        let x = Dual2::<2>::variable(0.2, 0);
        let at = |q| w.interpolate_fx_black_vol(1., x, t, y, q).unwrap();
        assert_eq!(at(1.).d1, [1., 0.]);
        assert_eq!(at(t).d1, [0., 1.]);
        let flat = at(32.);
        near(flat.val, y.val * (t / 32.).sqrt(), 1e-15);
        near(flat.d1[0], 0., 1e-15);
        near(flat.d1[1], (t / 32.).sqrt(), 1e-15);
        assert!(
            w.interpolate_fx_black_vol(1., 0.2, t, 0.2 - 1e-13, 32.)
                .is_err()
        );
    }
}

mod mtm_quote_units {
    use super::*;
    type D = Dual2<2>;
    const PAYER: MtmResetXccyDirection = MtmResetXccyDirection::PayForeignReceiveDomestic;

    fn swap<T: Real>(
        dir: MtmResetXccyDirection,
        n: T,
        years: i32,
    ) -> DatedMtmResetXccyBasisSwap<T> {
        let cal = Arc::new(BitsetCalendar::target());
        let s = make_sched(d(2025, 5, 19), Period::Years(years), Period::Years(1), &cal);
        let cfg = leg_cfg(&cal, Dc::Act365Fixed, 0);
        DatedMtmResetXccyBasisSwap::try_new(
            dir,
            n,
            T::zero(),
            T::zero(),
            &MtmResetSwapScheduleSpec {
                foreign_schedule: &s,
                foreign_cfg: &cfg,
                domestic_schedule: &s,
                domestic_cfg: &cfg,
                fx_fixing_days: 0,
                fx_fixing_calendar: &cal,
            },
        )
        .unwrap()
    }

    fn market<T: Real>(
        spot: T,
        discount: f64,
        proj: f64,
        known: Option<f64>,
        test: impl FnOnce(&mut MtmResetXccyMarket<'_, T>),
    ) {
        let as_of = d(2025, 5, 19);
        let dd = FlatForwardCurve::new(as_of, T::from_f64(discount));
        let dp = FlatForwardCurve::new(as_of, T::from_f64(proj));
        let fp = FlatForwardCurve::new(as_of, T::from_f64(0.029));
        let empty = BTreeMap::new();
        let fixes = known
            .map(|v| BTreeMap::from([(as_of, v)]))
            .unwrap_or_default();
        test(&mut MtmResetXccyMarket {
            as_of,
            spot_date: as_of,
            spot_fx: spot,
            domestic_discount: &dd,
            domestic_discount_dc: Dc::Act365Fixed,
            domestic_projection: &dp,
            domestic_projection_dc: Dc::Act365Fixed,
            foreign_xccy_discount: &fp,
            foreign_xccy_discount_dc: Dc::Act365Fixed,
            foreign_projection: &fp,
            foreign_projection_dc: Dc::Act365Fixed,
            fx_fixings: &fixes,
            domestic_rate_fixings: &empty,
            foreign_rate_fixings: &empty,
            today_fixing: TodayFixing::UseIfKnown,
            include_settlement_payments: true,
        });
    }

    fn bootstrap<T: Real>(
        s: DatedMtmResetXccyBasisSwap<T>,
        m: &MtmResetXccyMarket<'_, T>,
        q: T,
    ) -> T {
        let h =
            MtmResetXccyBasisHelper::try_new(s, MtmResetXccyBasisQuoteSide::ForeignLeg, q).unwrap();
        let curve =
            MtmResetXccyBasisHelper::bootstrap_foreign_xccy_curve(std::slice::from_ref(&h), m)
                .unwrap();
        near(h.implied_quote(m, &curve).unwrap().val(), q.val(), 1e-13);
        curve.discounts[0]
    }

    #[test]
    fn icma_stubs_use_the_nominal_quarter_for_both_roles() {
        use MtmResetFixedLegRole::{ConstantForeign, ResettableDomestic};
        use ql_time::{
            DateGenerationRule::{Backward, Forward},
            Frequency,
        };

        let cal = Arc::new(BitsetCalendar::weekends_only());
        let cfg = leg_cfg(
            &cal,
            Dc::ActActIcma {
                frequency: Frequency::Quarterly,
            },
            0,
        );
        market(D::from_f64(1.12), 0.029, 0.029, None, |m| {
            // Both Mar 19–Jun 19 and Nov 19–Feb 19 have 92 days.
            // The two short periods are 31 and 30 days.
            for (rule, fractions) in [
                (Backward, [31. / (4. * 92.), 0.25, 0.25]),
                (Forward, [0.25, 0.25, 30. / (4. * 92.)]),
            ] {
                let schedule = ScheduleBuilder::from_tenor(
                    m.as_of,
                    Period::Months(7),
                    Period::Months(3),
                    cal.clone(),
                )
                .unwrap()
                .rule(rule)
                .convention(Bdc::Unadjusted)
                .try_build()
                .unwrap();
                let spec = MtmResetSwapScheduleSpec {
                    foreign_schedule: &schedule,
                    foreign_cfg: &cfg,
                    domestic_schedule: &schedule,
                    domestic_cfg: &cfg,
                    fx_fixing_days: 0,
                    fx_fixing_calendar: &cal,
                };
                let face = D::from_f64(1e7);
                let s =
                    DatedMtmResetXccyBasisSwap::try_new(PAYER, face, D::zero(), D::zero(), &spec)
                        .unwrap();
                for periods in [s.foreign_periods(), s.domestic_periods()] {
                    assert_eq!(
                        periods
                            .iter()
                            .map(|p| p.accrual_fraction)
                            .collect::<Vec<_>>(),
                        fractions
                    );
                }
                let annuity = schedule.dates()[1..]
                    .iter()
                    .zip(fractions)
                    .map(|(&end, tau)| tau * (-0.029 * f64::from(end - m.as_of) / 365.).exp())
                    .sum::<f64>()
                    * 1.12e7;
                let principal = ((-0.029 * f64::from(schedule.dates()[3] - m.as_of) / 365.).exp()
                    - 1.)
                    * 1.12e7;
                for (role, sign) in [(ConstantForeign, -1.), (ResettableDomestic, 1.)] {
                    let x = DatedMtmResetXccyFixFloatSwap::try_new(
                        PAYER,
                        role,
                        face,
                        D::variable(0.06, 0),
                        D::zero(),
                        &spec,
                    )
                    .unwrap();
                    let pv = x.price(m).unwrap().npv_domestic;
                    near(pv.val, sign * (principal + 0.06 * annuity), 1e-8);
                    near(pv.d1[0], sign * annuity, 1e-8);
                }
            }
        });
    }

    #[test]
    fn nested_bootstrap_curvature_matches_one_period_discount_identity() {
        use ql_ad::Jet1;
        let q = -0.0018;
        let d = 1. / (0.029_f64.exp() + q);
        market(Jet1::<Dual<1>>::one(), 0.042, 0.042, None, |m| {
            let quote = Jet1::variable(Dual::variable(q, 0));
            let df = bootstrap(swap(PAYER, Jet1::one(), 1), m, quote);
            near(df.v.val, d, 3e-15);
            near(df.dv.val, -d * d, 3e-15);
            near(df.dv.d[0], 2. * d.powi(3), 5e-15);
        });
        market(Jet1::<Dual2<1>>::one(), 0.042, 0.042, None, |m| {
            let quote = Jet1::variable(Dual2::variable(q, 0));
            let df = bootstrap(swap(PAYER, Jet1::one(), 1), m, quote);
            near(df.dv.d2[0][0], -6. * d.powi(4), 2e-14);
        });
    }

    #[test]
    fn a_known_reset_before_spot_keeps_its_spot_discount_when_the_book_grows() {
        let cal = Arc::new(BitsetCalendar::weekends_only());
        let cfg = leg_cfg(&cal, Dc::Act365Fixed, 0);
        market(D::from_f64(1.12), 0.042, 0.042, Some(1.12), |m| {
            m.spot_date = m.as_of.add_days(2);
            m.include_settlement_payments = false;
            let helper = |days, quote, fx_fixing_days| {
                let schedule = ScheduleBuilder::new(
                    m.as_of,
                    m.as_of.add_days(days),
                    Period::Months(3),
                    cal.clone(),
                )
                .convention(Bdc::Unadjusted)
                .try_build()
                .unwrap();
                let spec = MtmResetSwapScheduleSpec {
                    foreign_schedule: &schedule,
                    foreign_cfg: &cfg,
                    domestic_schedule: &schedule,
                    domestic_cfg: &cfg,
                    fx_fixing_days,
                    fx_fixing_calendar: &cal,
                };
                let swap = DatedMtmResetXccyBasisSwap::try_new(
                    PAYER,
                    D::from_f64(1e8),
                    D::zero(),
                    D::zero(),
                    &spec,
                )
                .unwrap();
                MtmResetXccyBasisHelper::try_new(
                    swap,
                    MtmResetXccyBasisQuoteSide::ForeignLeg,
                    quote,
                )
                .unwrap()
            };
            let q = D::variable(-0.003, 0);
            // Today's record cannot stand in for Friday's missing fixing.
            let missing = [helper(1, q, 1), helper(2, D::zero(), 1)];
            assert!(matches!(
                MtmResetXccyBasisHelper::bootstrap_foreign_xccy_curve(&missing, m),
                Err(MtmResetXccyError::MissingFxFixing(date)) if date == d(2025, 5, 16)
            ));
            let book = [helper(1, q, 0), helper(30, D::variable(0.0015, 1), 0)];
            let coincident = [book[0].clone(), helper(2, D::zero(), 0)];
            let tau = 1. / 365.;
            for policy in [TodayFixing::UseIfKnown, TodayFixing::Forecast] {
                m.today_fixing = policy;
                let c = MtmResetXccyBasisHelper::bootstrap_foreign_xccy_curve(&book, m).unwrap();
                for h in &book {
                    near(h.npv_residual(m, &c).unwrap().val, 0., 1e-7);
                    near(h.implied_quote(m, &c).unwrap().val, h.quote().val, 1e-12);
                }
                // Before spot, Df(1d) = sqrt(Df(2d)) on the first log-linear
                // segment. The common FX conversion cancels only for forecasts.
                let accrual = q * tau + (0.029_f64 * tau).exp();
                let expected = if policy == TodayFixing::Forecast {
                    assert_eq!(c.times[0], tau);
                    1. / accrual
                } else {
                    assert_eq!(c.times[0], 2. * tau);
                    assert!(matches!(
                        MtmResetXccyBasisHelper::bootstrap_foreign_xccy_curve(&coincident, m),
                        Err(MtmResetXccyError::InvalidPillarSchedule)
                    ));
                    let root = accrual * (-0.042 * 2. * tau).exp();
                    root * root
                };
                let df = c.discounts[0];
                near(df.val, expected.val, 3e-15);
                near(df.d1[0], expected.d1[0], 3e-15);
                near(df.d2[0][0], expected.d2[0][0], 3e-15);
                assert_eq!((df.d1[1], df.d2[0][1]), (0., 0.));
            }
        });
    }

    #[test]
    fn forecast_only_pillar_has_no_spot_risk_across_quote_units() {
        let q = D::variable(-0.0018, 0);
        for spot in [1e-190, 1., 1e190] {
            market(D::variable(spot, 1), 0.042, 0.042, None, |m| {
                let df = bootstrap(swap(PAYER, D::one(), 1), m, q);
                let want = 1. / (0.029_f64.exp() + q.val);
                near(df.val, want, 3e-15);
                near(df.d1[0], -want.powi(2), 3e-15);
                near(df.d2[0][0], 2. * want.powi(3), 5e-15);
                assert_eq!([df.d1[1], df.d2[0][1], df.d2[1][1]], [0.; 3]);
            });
        }
    }

    #[test]
    fn fair_spread_is_independent_of_active_notional() {
        let q = D::variable(-0.0018, 0);
        market(D::from_f64(1.02), 0.042, 0.042, None, |m| {
            for n in [1e-190, 1., 1e190] {
                let s = swap(PAYER, D::variable(n, 1), 1)
                    .with_spreads(q, D::zero())
                    .unwrap();
                let pv = s.price(m).unwrap();
                let fair = pv.fair_domestic_spread.unwrap();
                near(fair.val, q.val * 0.013_f64.exp(), 2e-15);
                assert_eq!([fair.d1[1], fair.d2[0][1], fair.d2[1][1]], [0.; 3]);
                near(
                    pv.npv_domestic.d1[1],
                    -q.val * 1.02 * (-0.029_f64).exp(),
                    2e-15,
                );
            }
        });
    }

    #[test]
    fn paired_principals_cancel_the_matching_small_floating_coupon() {
        market(D::one(), 1e-16, 1e-16, None, |m| {
            let p = swap(PAYER, D::one(), 1).price(m).unwrap();
            let amount = 1. - (-1e-16_f64).exp();
            near(p.resettable_coupon_leg_npv.val, amount, 1e-30);
            near(p.resettable_notional_leg_npv.val, -amount, 1e-30);
        });
    }

    #[test]
    fn first_fixing_and_forecasted_second_reset_have_distinct_spot_risk() {
        let q = D::variable(-0.0018, 0);
        for scale in [1e-190, 1., 1e190] {
            let sx = 1.05;
            let fx0 = 1.17;
            let spot = D::variable(sx, 1) * scale;
            market(spot, 0.042, 0.046, Some(fx0 * scale), |m| {
                for dir in [PAYER, MtmResetXccyDirection::ReceiveForeignPayDomestic] {
                    let sign = if dir == PAYER { 1. } else { -1. };
                    for settle in [true, false] {
                        m.include_settlement_payments = settle;
                        let initial = f64::from(settle);
                        let x = 0.004_f64.exp() - initial;
                        let denom = 0.029_f64.exp() + q.val;
                        let value = bootstrap(swap(dir, D::one(), 1), m, q);
                        let expected = (initial + x * fx0 / sx) / denom;
                        near(value.val, expected, 4e-15);
                        near(value.d1[1], -x * fx0 / (sx * sx * denom), 4e-15);
                        near(value.d2[1][1], 2. * x * fx0 / (sx.powi(3) * denom), 1e-14);
                        let p = swap(dir, D::one(), 2).price(m).unwrap();
                        let (df1, df2) = ((-0.042_f64).exp(), (-0.084_f64).exp());
                        let fwd = sx * 0.013_f64.exp();
                        let principal = fx0 * (df1 - initial) + fwd * (df2 - df1);
                        near(
                            p.resettable_notional_leg_npv.val / scale,
                            sign * principal,
                            5e-15,
                        );
                        near(p.reset_notionals[0].val / scale, fx0, 1e-15);
                        assert_eq!(p.reset_notionals[0].d1[1], 0.);
                        near(p.reset_notionals[1].val / scale, fwd, 2e-15);
                        near(p.reset_notionals[1].d1[1] / scale, 0.013_f64.exp(), 2e-15);
                    }
                }
                m.today_fixing = TodayFixing::Forecast;
                m.include_settlement_payments = true;
                let value = bootstrap(swap(PAYER, D::one(), 1), m, q);
                assert_eq!(value.d1[1], 0.);
            });
        }
    }
}
