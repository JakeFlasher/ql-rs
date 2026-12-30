mod common;

use common::{near, ymd};
use ql_ad::{ArenaTape, Dual, Real, TapeScope};
use ql_curves::{Compounding, FlatForwardCurve, InterestRate};
use ql_instruments::{DatedBondPrice as Price, DatedFixedBond, DatedFixedCoupon, DatedPrincipal};
use ql_models::HullWhite1F;
use ql_rates::{
    BlackCallableFixedRateBondEngine, BondCallPut, BondNoticeState, CallableBondMarket,
    CallableBondRollback, CallableEngineError, CouponAtRedemption, DatedCallableBond,
    DatedGsrCallableBondEngine, DatedGsrModel, HwSwaptionGrid, TreeCallableFixedRateBondEngine,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Frequency, Period,
    ScheduleBuilder,
};
use std::sync::Arc;

fn build_callable_bond<T: Real>(rights: Vec<BondCallPut<T>>) -> DatedCallableBond<T> {
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let sched = ScheduleBuilder::new(ymd(2024, 6, 14), ymd(2029, 6, 14), Period::Months(6), cal)
        .convention(BusinessDayConvention::Unadjusted)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Backward)
        .build();
    let coupons: Vec<_> = sched
        .dates()
        .windows(2)
        .map(|w| DatedFixedCoupon {
            accrual_start: w[0],
            accrual_end: w[1],
            reference_start: w[0],
            reference_end: w[1],
            payment_date: w[1],
            ex_coupon_date: None,
            notional: 100.0,
            rate: InterestRate::try_new(0.045, DayCounter::Act365Fixed, Compounding::Simple)
                .unwrap(),
        })
        .collect();
    let bond = DatedFixedBond::try_new(
        ymd(2024, 6, 14),
        coupons,
        vec![DatedPrincipal {
            payment_date: ymd(2029, 6, 14),
            face_repaid: 100.0,
            amount: 100.0,
        }],
    )
    .unwrap();
    DatedCallableBond::new(bond, rights).unwrap()
}

fn call_put_right<T: Real>(
    date: Date,
    call: Option<Price<T>>,
    put: Option<Price<T>>,
) -> BondCallPut<T> {
    BondCallPut {
        notice: date,
        redemption: date,
        call,
        put,
        coupon: CouponAtRedemption::PaidSeparately,
        state: BondNoticeState::Open,
    }
}

#[test]
fn tree_and_black_callable_bond_engines_match_cpp_quantlib_156c70ecb_oracle() {
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(ref_date, 0.03_f64);

    let rights = vec![
        call_put_right(ymd(2026, 6, 14), Some(Price::Clean(101.0)), None),
        call_put_right(ymd(2027, 6, 14), None, Some(Price::Dirty(99.5))),
        call_put_right(ymd(2028, 6, 14), Some(Price::Clean(100.0)), None),
    ];
    let cb = build_callable_bond(rights);

    // 1. TreeCallableFixedRateBondEngine (HullWhite, BlackKarasinski, ExtendedCIR) vs C++ 156c70ecb
    let hw_tree = TreeCallableFixedRateBondEngine::hull_white(0.03_f64, 0.012, 100);
    let hw_val = hw_tree
        .price(&cb, ref_date, ref_date, &curve, &dc, 0.0)
        .unwrap();
    near(hw_val.currency_npv, 103.3845551173362, 1e-8);
    near(hw_val.clean_per_100, 103.3845551173362, 1e-8);

    let bk_tree = TreeCallableFixedRateBondEngine::black_karasinski(0.03_f64, 0.18, 100);
    let bk_val = bk_tree
        .price(&cb, ref_date, ref_date, &curve, &dc, 0.0)
        .unwrap();
    near(bk_val.currency_npv, 103.6966176921088, 1e-7);

    let cir_tree = TreeCallableFixedRateBondEngine::extended_cir(0.035_f64, 0.08, 0.04, 0.03, 100);
    let cir_val = cir_tree
        .price(&cb, ref_date, ref_date, &curve, &dc, 0.0)
        .unwrap();
    near(cir_val.currency_npv, 103.6834725272198, 1e-7);

    // 2. BlackCallableFixedRateBondEngine (callable & puttable) vs C++ 156c70ecb
    let blk_eng = BlackCallableFixedRateBondEngine::new(
        ref_date,
        DayCounter::Act365Fixed,
        DayCounter::Act365Fixed,
        Frequency::Semiannual,
    );
    let cb_single_call = build_callable_bond(vec![call_put_right(
        ymd(2026, 6, 14),
        Some(Price::Clean(101.0)),
        None,
    )]);
    let (blk_call, call_det) = blk_eng
        .price_constant_vol(&cb_single_call, ref_date, &curve, &dc, 0.12)
        .unwrap();
    near(blk_call.currency_npv, 103.7809123087846, 1e-9);
    assert!(call_det.forward_price_volatility > 0.0);

    let cb_single_put = build_callable_bond(vec![call_put_right(
        ymd(2027, 6, 14),
        None,
        Some(Price::Dirty(99.5)),
    )]);
    let (blk_put, _) = blk_eng
        .price_constant_vol(&cb_single_put, ref_date, &curve, &dc, 0.12)
        .unwrap();
    near(blk_put.currency_npv, 106.8126247247235, 1e-9);
}

#[test]
fn gsr_callable_bond_engine_matches_constant_hw_and_propagates_ad_sensitivities() {
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(ref_date, 0.03_f64);
    let hw = HullWhite1F {
        a: 0.03,
        sigma: 0.012,
    };
    let gsr_multi = DatedGsrModel::new(
        ref_date,
        dc.clone(),
        vec![ymd(2025, 6, 14), ymd(2027, 6, 14)],
        vec![0.012, 0.012, 0.012],
        vec![0.03, 0.03, 0.03],
        20.0,
    )
    .unwrap();
    let rights = vec![
        call_put_right(ymd(2026, 6, 14), Some(Price::Clean(101.0)), None),
        call_put_right(ymd(2027, 6, 14), None, Some(Price::Dirty(99.5))),
        call_put_right(ymd(2028, 6, 14), Some(Price::Clean(100.0)), None),
    ];
    let cb = build_callable_bond(rights);

    let grid = HwSwaptionGrid {
        points: 201,
        std_devs: 7.0,
    };
    let hw_ref = cb
        .price(
            CallableBondMarket {
                as_of: ref_date,
                settlement: ref_date,
                model: hw,
                model_clock: &dc,
                curve_clock: &dc,
                grid,
            },
            &curve,
            0.0025,
        )
        .unwrap();

    let gsr_eng = DatedGsrCallableBondEngine::new(grid, CallableBondRollback::SplitExerciseCells);
    let gsr_val = gsr_eng
        .price(&cb, &gsr_multi, ref_date, &curve, &dc, 0.0025)
        .unwrap();
    near(gsr_val.currency_npv, hw_ref.currency_npv, 1e-11);
    near(gsr_val.straight_npv, hw_ref.straight_npv, 1e-11);

    // Dual sensitivities on BlackKarasinski trinomial tree
    let eval_bk = |r: Dual<2>, sig: Dual<2>| {
        let c = FlatForwardCurve::new(ref_date, r);
        let cb_d = build_callable_bond(vec![call_put_right(
            ymd(2026, 6, 14),
            Some(Price::Clean(Dual::from_value(101.0))),
            None,
        )]);
        TreeCallableFixedRateBondEngine::black_karasinski(Dual::from_value(0.03), sig, 60)
            .price(&cb_d, ref_date, ref_date, &c, &dc, Dual::from_value(0.0))
            .unwrap()
            .currency_npv
    };
    let bk_ad = eval_bk(Dual::variable(0.03, 0), Dual::variable(0.18, 1));
    let eps = 1e-6;
    let bk_rp = eval_bk(Dual::from_value(0.03 + eps), Dual::from_value(0.18)).val;
    let bk_rm = eval_bk(Dual::from_value(0.03 - eps), Dual::from_value(0.18)).val;
    near(bk_ad.d[0], (bk_rp - bk_rm) / (2.0 * eps), 5e-4);

    // ArenaTape rollback_on_err check
    let guard = TapeScope::guard();
    let tv = TapeScope::with_active(|t| t.input(0.03));
    let before = TapeScope::with_active(|t| t.len());
    let c_tv = FlatForwardCurve::new(ref_date, tv);
    let cb_tv = build_callable_bond(vec![call_put_right(
        ymd(2026, 6, 14),
        Some(Price::Clean(ql_ad::TapeVar::from_f64(101.0))),
        None,
    )]);
    let bad_tree = TreeCallableFixedRateBondEngine::hull_white(
        ql_ad::TapeVar::from_f64(0.03),
        ql_ad::TapeVar::from_f64(-0.01),
        20,
    );
    assert!(matches!(
        bad_tree.price(
            &cb_tv,
            ref_date,
            ref_date,
            &c_tv,
            &dc,
            ql_ad::TapeVar::from_f64(0.0)
        ),
        Err(CallableEngineError::InvalidTerms)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn advance_notice_of_par_redemption_at_maturity_changes_no_cashflows() {
    let today = ymd(2024, 6, 14);
    let maturity = ymd(2029, 6, 14);
    let curve = FlatForwardCurve::new(today, 0.03);
    let clock = DayCounter::Act365Fixed;
    for (call, put) in [
        (Some(Price::Dirty(100.)), None),
        (None, Some(Price::Dirty(100.))),
    ] {
        let mut right = call_put_right(maturity, call, put);
        right.notice = ymd(2026, 6, 14);
        let bond = build_callable_bond(vec![right]);
        for tree in [
            TreeCallableFixedRateBondEngine::hull_white(0.03, 0.012, 100),
            TreeCallableFixedRateBondEngine::black_karasinski(0.03, 0.18, 100),
            TreeCallableFixedRateBondEngine::extended_cir(0.035, 0.08, 0.04, 0.03, 100),
        ] {
            let value = tree
                .price(&bond, today, today.add_days(2), &curve, &clock, 0.004)
                .unwrap();
            near(value.currency_npv, value.straight_npv, 2e-10);
        }
    }
}

#[test]
fn delayed_redemption_between_coupons_matches_hw_and_a_volatility_bump() {
    fn price<T: Real>(sigma: T, tree: bool) -> T {
        let today = ymd(2024, 6, 14);
        let settlement = today.add_days(2);
        let clock = DayCounter::Act365Fixed;
        let c = T::from_f64;
        let curve = FlatForwardCurve::new(today, c(0.03));
        let mut right = call_put_right(ymd(2028, 7, 26), Some(Price::Clean(c(100.5))), None);
        right.notice = ymd(2026, 3, 19);
        let bond = build_callable_bond(vec![right]);
        if tree {
            TreeCallableFixedRateBondEngine::hull_white(c(0.03), sigma, 160)
                .price(&bond, today, settlement, &curve, &clock, c(0.004))
                .unwrap()
                .currency_npv
        } else {
            let market = CallableBondMarket {
                as_of: today,
                settlement,
                model: HullWhite1F { a: c(0.03), sigma },
                model_clock: &clock,
                curve_clock: &clock,
                grid: HwSwaptionGrid {
                    points: 401,
                    std_devs: 8.,
                },
            };
            bond.price(market, &curve, c(0.004)).unwrap().currency_npv
        }
    }
    let active = price(Dual::<1>::variable(0.012, 0), true);
    near(active.val, price(0.012, false), 0.002);
    let h = 1e-6;
    let bump = (price(0.012 + h, true) - price(0.012 - h, true)) / (2. * h);
    near(active.d[0], bump, 1e-6);
}

#[test]
fn tree_fits_dated_discounts_across_nonadditive_month_ends() {
    let reference = ymd(2024, 6, 14);
    let today = ymd(2024, 7, 31);
    let clock = DayCounter::Thirty360(ql_time::Thirty360Convention::BondBasis);
    let curve = FlatForwardCurve::new(reference, 0.07);
    let price = |notices: &[Date]| {
        let rights = notices
            .iter()
            .map(|&date| call_put_right(date, Some(Price::Dirty(1e12)), None))
            .collect();
        TreeCallableFixedRateBondEngine::hull_white(0.03, 0.012, 120).price(
            &build_callable_bond(rights),
            today,
            today.add_days(2),
            &curve,
            &clock,
            0.004,
        )
    };
    let notice = ymd(2026, 6, 14);
    let value = price(&[notice]).unwrap();
    near(value.currency_npv, value.straight_npv, 2e-10);
    let other = price(&[notice, ymd(2027, 7, 31)]).unwrap();
    near(other.currency_npv, value.currency_npv, 2e-10);
    // Both dates share model time from July 31, but have different
    // reference-date discount factors and cannot share one tree event.
    assert!(matches!(
        price(&[ymd(2027, 7, 30), ymd(2027, 7, 31)]),
        Err(CallableEngineError::InvalidClock)
    ));
}

#[test]
fn unrepresentable_tree_size_returns_a_typed_error() {
    let today = ymd(2024, 6, 14);
    let bond = build_callable_bond(vec![call_put_right(
        ymd(2026, 6, 14),
        Some(Price::Clean(100.)),
        None,
    )]);
    let curve = FlatForwardCurve::new(today, 0.03);
    let result = TreeCallableFixedRateBondEngine::hull_white(0.03, 0.012, usize::MAX).price(
        &bond,
        today,
        today,
        &curve,
        &DayCounter::Act365Fixed,
        0.,
    );
    assert!(matches!(result, Err(CallableEngineError::InvalidTerms)));
}

#[test]
fn tree_and_black_callable_regressions_snapping_included_in_price_and_notice_lag() {
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(ref_date, 0.03_f64);
    let gsr_grid = HwSwaptionGrid {
        points: 201,
        std_devs: 7.0,
    };
    let gsr_eng =
        DatedGsrCallableBondEngine::new(gsr_grid, CallableBondRollback::SplitExerciseCells);

    // 1. Snapped call 3 days before coupon (`2026-06-11` < `2026-06-14`, deep ITM call under low vol):
    // must NOT double-count the cancelled `2026-06-14` coupon (`2.25`).
    let cb_snap = build_callable_bond(vec![BondCallPut {
        notice: ymd(2026, 6, 11),
        redemption: ymd(2026, 6, 11),
        call: Some(Price::Dirty(98.0)),
        put: None,
        coupon: CouponAtRedemption::PaidSeparately,
        state: BondNoticeState::Open,
    }]);
    let gsr_low = DatedGsrModel::new(
        ref_date,
        dc.clone(),
        vec![ymd(2025, 6, 14)],
        vec![1e-4, 1e-4],
        vec![0.03, 0.03],
        20.0,
    )
    .unwrap();
    let ref_snap = gsr_eng
        .price(&cb_snap, &gsr_low, ref_date, &curve, &dc, 0.0)
        .unwrap();
    let tree_snapped = TreeCallableFixedRateBondEngine::hull_white(0.03, 1e-4, 120)
        .with_snap_within_next_week(true)
        .price(&cb_snap, ref_date, ref_date, &curve, &dc, 0.0)
        .unwrap();
    let tree_unsnapped = TreeCallableFixedRateBondEngine::hull_white(0.03, 1e-4, 120)
        .with_snap_within_next_week(false)
        .price(&cb_snap, ref_date, ref_date, &curve, &dc, 0.0)
        .unwrap();
    near(tree_snapped.currency_npv, ref_snap.currency_npv, 1e-3);
    near(tree_unsnapped.currency_npv, ref_snap.currency_npv, 1e-3);

    // Also verify `step == 0` when `as_of == notice` (`2026-06-11`) is 3 days before a coupon (`2026-06-14`).
    let as_of_step0 = ymd(2026, 6, 11);
    let cb_step0 = build_callable_bond(vec![BondCallPut {
        notice: as_of_step0,
        redemption: ymd(2026, 6, 12),
        call: Some(Price::Dirty(98.0)),
        put: None,
        coupon: CouponAtRedemption::PaidSeparately,
        state: BondNoticeState::Open,
    }]);
    let curve_step0 = FlatForwardCurve::new(as_of_step0, 0.03_f64);
    let gsr_step0 = DatedGsrModel::new(
        as_of_step0,
        dc.clone(),
        vec![ymd(2027, 6, 14)],
        vec![1e-4, 1e-4],
        vec![0.03, 0.03],
        20.0,
    )
    .unwrap();
    let ref_s0 = gsr_eng
        .price(&cb_step0, &gsr_step0, as_of_step0, &curve_step0, &dc, 0.0)
        .unwrap();
    let tree_s0_snap = TreeCallableFixedRateBondEngine::hull_white(0.03, 1e-4, 80)
        .with_snap_within_next_week(true)
        .price(&cb_step0, as_of_step0, as_of_step0, &curve_step0, &dc, 0.0)
        .unwrap();
    let tree_s0_unsnap = TreeCallableFixedRateBondEngine::hull_white(0.03, 1e-4, 80)
        .with_snap_within_next_week(false)
        .price(&cb_step0, as_of_step0, as_of_step0, &curve_step0, &dc, 0.0)
        .unwrap();
    near(tree_s0_snap.currency_npv, ref_s0.currency_npv, 1e-3);
    near(tree_s0_unsnap.currency_npv, ref_s0.currency_npv, 1e-3);

    // 2. Same-day `IncludedInPrice` on call & put, plus snapped-neighbor `IncludedInPrice`
    let gsr_stoch = DatedGsrModel::new(
        ref_date,
        dc.clone(),
        vec![ymd(2025, 6, 14)],
        vec![0.012, 0.012],
        vec![0.03, 0.03],
        20.0,
    )
    .unwrap();
    for (call, put) in [
        (Some(Price::Dirty(101.0)), None),
        (None, Some(Price::Dirty(106.0))),
    ] {
        let cb_inc = build_callable_bond(vec![BondCallPut {
            notice: ymd(2026, 6, 14),
            redemption: ymd(2026, 6, 14),
            call,
            put,
            coupon: CouponAtRedemption::IncludedInPrice,
            state: BondNoticeState::Open,
        }]);
        let g_inc = gsr_eng
            .price(&cb_inc, &gsr_stoch, ref_date, &curve, &dc, 0.0)
            .unwrap();
        let t_inc = TreeCallableFixedRateBondEngine::hull_white(0.03, 0.012, 200)
            .price(&cb_inc, ref_date, ref_date, &curve, &dc, 0.0)
            .unwrap();
        near(t_inc.currency_npv, g_inc.currency_npv, 2e-2);
    }

    // Snapped neighbor (`2026-06-11` snaps to `2026-06-14`, and `2026-06-14` has `IncludedInPrice`)
    let cb_neighbor = build_callable_bond(vec![
        BondCallPut {
            notice: ymd(2026, 6, 11),
            redemption: ymd(2026, 6, 11),
            call: Some(Price::Dirty(112.0)),
            put: None,
            coupon: CouponAtRedemption::PaidSeparately,
            state: BondNoticeState::Open,
        },
        BondCallPut {
            notice: ymd(2026, 6, 14),
            redemption: ymd(2026, 6, 14),
            call: Some(Price::Dirty(101.0)),
            put: None,
            coupon: CouponAtRedemption::IncludedInPrice,
            state: BondNoticeState::Open,
        },
    ]);
    let g_nei = gsr_eng
        .price(&cb_neighbor, &gsr_stoch, ref_date, &curve, &dc, 0.0)
        .unwrap();
    let t_nei = TreeCallableFixedRateBondEngine::hull_white(0.03, 0.012, 200)
        .with_snap_within_next_week(true)
        .price(&cb_neighbor, ref_date, ref_date, &curve, &dc, 0.0)
        .unwrap();
    near(t_nei.currency_npv, g_nei.currency_npv, 2e-2);

    // 3. Unsnapped `notice < redemption` with retained coupon and OAS spread:
    // exact match in deterministic low-vol limit + close match under stochastic vol
    for mode in [
        CouponAtRedemption::PaidSeparately,
        CouponAtRedemption::IncludedInPrice,
    ] {
        let cb_lag = build_callable_bond(vec![BondCallPut {
            notice: ymd(2026, 5, 14),
            redemption: ymd(2026, 6, 14),
            call: Some(Price::Clean(100.5)),
            put: None,
            coupon: mode,
            state: BondNoticeState::Open,
        }]);
        let g_lag_low = gsr_eng
            .price(&cb_lag, &gsr_low, ref_date, &curve, &dc, 0.004)
            .unwrap();
        let t_lag_low = TreeCallableFixedRateBondEngine::hull_white(0.03, 1e-4, 240)
            .price(&cb_lag, ref_date, ref_date, &curve, &dc, 0.004)
            .unwrap();
        near(t_lag_low.currency_npv, g_lag_low.currency_npv, 2e-3);

        let g_lag = gsr_eng
            .price(&cb_lag, &gsr_stoch, ref_date, &curve, &dc, 0.004)
            .unwrap();
        let t_lag = TreeCallableFixedRateBondEngine::hull_white(0.03, 0.012, 240)
            .price(&cb_lag, ref_date, ref_date, &curve, &dc, 0.004)
            .unwrap();
        near(t_lag.currency_npv, g_lag.currency_npv, 6e-2);
    }

    // 4. BlackCallableFixedRateBondEngine: `IncludedInPrice`, `notice < redemption`, and negative-YTM guard
    let blk_eng = BlackCallableFixedRateBondEngine::new(
        ref_date,
        dc.clone(),
        dc.clone(),
        Frequency::Semiannual,
    );
    let cb_blk_inc = build_callable_bond(vec![BondCallPut {
        notice: ymd(2026, 6, 14),
        redemption: ymd(2026, 6, 14),
        call: Some(Price::Dirty(101.0)),
        put: None,
        coupon: CouponAtRedemption::IncludedInPrice,
        state: BondNoticeState::Open,
    }]);
    let (blk_inc_0, _) = blk_eng
        .price_constant_vol(&cb_blk_inc, ref_date, &curve, &dc, 0.0)
        .unwrap();
    let gsr_inc_0 = gsr_eng
        .price(&cb_blk_inc, &gsr_low, ref_date, &curve, &dc, 0.0)
        .unwrap();
    near(blk_inc_0.currency_npv, gsr_inc_0.currency_npv, 1e-4);

    let cb_blk_lag = build_callable_bond(vec![BondCallPut {
        notice: ymd(2026, 5, 14),
        redemption: ymd(2026, 6, 14),
        call: Some(Price::Clean(100.5)),
        put: None,
        coupon: CouponAtRedemption::PaidSeparately,
        state: BondNoticeState::Open,
    }]);
    let (blk_lag_0, det_0) = blk_eng
        .price_constant_vol(&cb_blk_lag, ref_date, &curve, &dc, 0.0)
        .unwrap();
    let gsr_lag_0 = gsr_eng
        .price(&cb_blk_lag, &gsr_low, ref_date, &curve, &dc, 0.0)
        .unwrap();
    near(blk_lag_0.currency_npv, gsr_lag_0.currency_npv, 1e-4);
    let (_, det_v) = blk_eng
        .price_constant_vol(&cb_blk_lag, ref_date, &curve, &dc, 0.15)
        .unwrap();
    assert!(det_v.embedded_option_value > det_0.embedded_option_value);

    // Negative forward YTM with positive yield volatility must return `Err(CallableEngineError::Numerical)`
    // and roll back `ArenaTape` cleanly.
    let guard = TapeScope::guard();
    let neg_r = TapeScope::with_active(|t| t.input(-0.06));
    let before = TapeScope::with_active(|t| t.len());
    let neg_curve = FlatForwardCurve::new(ref_date, neg_r);
    let cb_neg = build_callable_bond(vec![call_put_right(
        ymd(2026, 6, 14),
        Some(Price::Clean(ql_ad::TapeVar::from_f64(101.0))),
        None,
    )]);
    assert!(matches!(
        blk_eng.price_constant_vol(
            &cb_neg,
            ref_date,
            &neg_curve,
            &dc,
            ql_ad::TapeVar::from_f64(0.15)
        ),
        Err(CallableEngineError::Numerical)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

fn bullet(at: Date, end: Date, face: f64, coupons: Vec<DatedFixedCoupon>) -> DatedFixedBond {
    DatedFixedBond::try_new(
        at,
        coupons,
        vec![DatedPrincipal {
            payment_date: end,
            face_repaid: face,
            amount: face,
        }],
    )
    .unwrap()
}

#[test]
fn a_small_binding_call_preserves_the_replacement_cash_in_both_gaussian_engines() {
    let at = ymd(2025, 1, 1);
    let end = ymd(2028, 1, 1);
    let notice = ymd(2026, 1, 1);
    let dc = DayCounter::Act365Fixed;
    type J = Dual<2>;
    let r = J::new(0.03, 0);
    let k = J::new(1e-19, 1);
    let c = FlatForwardCurve::new(at, r);
    let bond = bullet(at, end, 100., vec![]);
    let right = call_put_right(notice, Some(Price::Dirty(k)), None);
    let cb = DatedCallableBond::new(bond, vec![right]).unwrap();
    for sigma in [0., 0.01] {
        let grid = HwSwaptionGrid::default();
        let m = CallableBondMarket {
            as_of: at,
            settlement: at,
            model: HullWhite1F {
                a: J::from_value(0.05),
                sigma: J::from_value(sigma),
            },
            curve_clock: &dc,
            model_clock: &dc,
            grid,
        };
        let model = DatedGsrModel::constant(at, dc.clone(), m.model.a, m.model.sigma, 5.).unwrap();
        let expected = k * (-r).exp();
        let a = cb.price(m, &c, J::zero()).unwrap();
        let b = DatedGsrCallableBondEngine::default()
            .price(&cb, &model, at, &c, &dc, J::zero())
            .unwrap();
        for v in [a, b] {
            near(v.currency_npv.val, expected.val, 1e-32);
            near(v.currency_npv.d[0], expected.d[0], 1e-32);
            near(v.currency_npv.d[1], expected.d[1], 1e-13);
        }
    }
}

#[test]
fn gsr_grid_rejects_an_unrepresentable_number_of_points() {
    let at = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let c = FlatForwardCurve::new(at, 0.03);
    let cb = build_callable_bond(vec![call_put_right(
        ymd(2026, 6, 14),
        Some(Price::Dirty(100.)),
        None,
    )]);
    let gsr = DatedGsrModel::constant(at, dc.clone(), 0.03, 0.01, 6.).unwrap();
    let engine = DatedGsrCallableBondEngine::new(
        HwSwaptionGrid {
            points: usize::MAX,
            std_devs: 8.,
        },
        CallableBondRollback::Grid,
    );
    assert!(matches!(
        engine.price(&cb, &gsr, at, &c, &dc, 0.),
        Err(CallableEngineError::InvalidTerms)
    ));
}

#[test]
fn unused_gsr_steps_beyond_maturity_do_not_prevent_bond_pricing() {
    let at = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let c = FlatForwardCurve::new(at, 0.03);
    let cb = build_callable_bond(vec![call_put_right(
        ymd(2026, 6, 14),
        Some(Price::Dirty(100.)),
        None,
    )]);
    let constant = DatedGsrModel::constant(at, dc.clone(), 0.03, 0.01, 8.).unwrap();
    let stepped = DatedGsrModel::new(
        at,
        dc.clone(),
        vec![ymd(2030, 6, 14)],
        vec![0.01, 0.03],
        vec![0.03, 0.15],
        8.,
    )
    .unwrap();
    let engine = DatedGsrCallableBondEngine::default();
    let price = |m| engine.price(&cb, m, at, &c, &dc, 0.).unwrap().currency_npv;
    near(price(&constant), price(&stepped), 1e-12);
}

fn black_annual(at: Date) -> BlackCallableFixedRateBondEngine {
    let dc = DayCounter::Act365Fixed;
    BlackCallableFixedRateBondEngine::new(at, dc.clone(), dc, Frequency::Annual)
}

#[test]
fn black_forward_yield_excludes_principal_paid_at_redemption_but_strike_includes_it() {
    type J = Dual<1>;
    let at = ymd(2025, 1, 1);
    let red = at.add_days(365);
    let end = red.add_days(365);
    let r = J::new(0.03, 0);
    let f = FlatForwardCurve::new(at, r);
    for frac in [0.6, 0.9999999999999999] {
        let early = 100. * frac;
        let late = 100. - early;
        let bond = DatedFixedBond::try_new(
            at,
            vec![],
            vec![
                DatedPrincipal {
                    payment_date: red,
                    face_repaid: early,
                    amount: early,
                },
                DatedPrincipal {
                    payment_date: end,
                    face_repaid: late,
                    amount: late,
                },
            ],
        )
        .unwrap();
        let cb = DatedCallableBond::new(
            bond,
            vec![call_put_right(
                red,
                Some(Price::Dirty(J::from_value(100.))),
                None,
            )],
        )
        .unwrap();
        let (_, v) = black_annual(at)
            .price_constant_vol(&cb, at, &f, &DayCounter::Act365Fixed, J::from_value(0.2))
            .unwrap();
        let z = (-r).exp();
        let weighted = z * late;
        let forward = weighted + early;
        let duration = weighted * z / forward;
        assert_eq!(v.cash_strike.val, 100.);
        near(v.forward_cash_price.val, forward.val, 1e-12);
        near(v.forward_ytm.val, 0.03_f64.exp_m1(), 1e-12);
        near(v.forward_ytm.d[0], 0.03_f64.exp(), 2e-12);
        near(v.forward_modified_duration.val / duration.val, 1., 2e-12);
        near(v.forward_modified_duration.d[0] / duration.d[0], 1., 2e-12);
    }
}

#[test]
fn black_yield_follows_the_rights_vesting_rule_on_the_coupon_ex_date() {
    let at = ymd(2025, 1, 1);
    let red = at.add_days(365);
    let end = red.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let f = FlatForwardCurve::new(at, 0.03);
    for offset in [0, -1, 1] {
        let c = DatedFixedCoupon {
            accrual_start: at,
            accrual_end: end,
            reference_start: at,
            reference_end: end,
            payment_date: end,
            ex_coupon_date: Some(red.add_days(offset)),
            notional: 100.,
            rate: InterestRate::try_new(0.05, dc.clone(), Compounding::Simple).unwrap(),
        };
        let bond = bullet(at, end, 100., vec![c]);
        let cb = DatedCallableBond::new(
            bond,
            vec![call_put_right(red, Some(Price::Dirty(100.)), None)],
        )
        .unwrap();
        let (_, v) = black_annual(at)
            .price_constant_vol(&cb, at, &f, &dc, 0.2)
            .unwrap();
        let cash = if offset < 0 { 100. } else { 110. };
        near(v.forward_cash_price, cash * (-0.03_f64).exp(), 2e-13);
        near(v.forward_ytm, 0.03_f64.exp_m1(), 2e-12);
        near(v.forward_modified_duration, (-0.03_f64).exp(), 2e-12);
    }
}

#[test]
fn black_call_price_keeps_the_small_redemption_and_its_discount_risk() {
    type J = Dual<2>;
    let at = ymd(2025, 1, 1);
    let red = at.add_days(365);
    let end = red.add_days(365);
    let k = J::new(1e-19, 1);
    let r = J::new(0.03, 0);
    let f = FlatForwardCurve::new(at, r);
    let bond = bullet(at, end, 100., vec![]);
    let cb = DatedCallableBond::new(bond, vec![call_put_right(red, Some(Price::Dirty(k)), None)])
        .unwrap();
    for vol in [0., 0.2] {
        let (v, _) = black_annual(at)
            .price_constant_vol(&cb, at, &f, &DayCounter::Act365Fixed, J::from_value(vol))
            .unwrap();
        let expected = k * (-r).exp();
        near(v.currency_npv.val, expected.val, 1e-32);
        near(v.currency_npv.d[0], expected.d[0], 1e-32);
        near(v.currency_npv.d[1], expected.d[1], 1e-13);
    }
}

#[test]
fn black_time_at_the_volatility_reference_date_is_exactly_zero() {
    let at = ymd(2024, 6, 14);
    let exercise = ymd(2026, 6, 14);
    let cb = build_callable_bond(vec![call_put_right(
        exercise,
        Some(Price::Dirty(100.)),
        None,
    )]);
    let f = FlatForwardCurve::new(at, 0.03);
    let eng = BlackCallableFixedRateBondEngine::new(
        exercise,
        DayCounter::Act360IncludeLast,
        DayCounter::Act365Fixed,
        Frequency::Annual,
    );
    eng.price_with_vol(&cb, at, &f, &DayCounter::Act365Fixed, |t, _, _| {
        assert_eq!(t, 0.);
        Ok(0.2)
    })
    .unwrap();
}

#[test]
fn zero_coupon_points_are_invariant_to_face_across_all_callable_engines() {
    let at = ymd(2025, 1, 1);
    let red = at.add_days(365);
    let end = red.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let f = FlatForwardCurve::new(at, 0.03);
    let market = CallableBondMarket {
        as_of: at,
        settlement: at,
        model: HullWhite1F { a: 0.03, sigma: 0. },
        curve_clock: &dc,
        model_clock: &dc,
        grid: HwSwaptionGrid::default(),
    };
    let gsr = DatedGsrModel::constant(at, dc.clone(), 0.03, 0., 5.).unwrap();
    for face in [100., 1e-307, 1e307] {
        let bond = bullet(at, end, face, vec![]);
        let cb = DatedCallableBond::new(
            bond,
            vec![call_put_right(red, Some(Price::Dirty(95.)), None)],
        )
        .unwrap();
        let a = cb.price(market, &f, 0.).unwrap();
        let b = DatedGsrCallableBondEngine::default()
            .price(&cb, &gsr, at, &f, &dc, 0.)
            .unwrap();
        let c = TreeCallableFixedRateBondEngine::hull_white(0.03, 1e-5, 10)
            .price(&cb, at, at, &f, &dc, 0.)
            .unwrap();
        let (d, _) = black_annual(at)
            .price_constant_vol(&cb, at, &f, &dc, 0.)
            .unwrap();
        for v in [a, b, c, d] {
            near(v.dirty_per_100, 95. * (-0.03_f64).exp(), 2e-11);
            near(v.currency_npv / face, 0.95 * (-0.03_f64).exp(), 2e-13);
        }
    }
}

#[test]
fn a_tree_cancels_the_included_coupon_before_remaining_redemption_cash_is_considered() {
    type J = Dual<1>;
    let at = ymd(2025, 1, 1);
    let red = at.add_days(365);
    let end = red.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let r = J::new(0.03, 0);
    let f = FlatForwardCurve::new(at, r);
    let k = J::from_value(1e-19);
    let coupon = DatedFixedCoupon {
        accrual_start: at,
        accrual_end: red,
        reference_start: at,
        reference_end: red,
        payment_date: red,
        ex_coupon_date: None,
        notional: 100.,
        rate: InterestRate::try_new(0.05, dc.clone(), Compounding::Simple).unwrap(),
    };
    let bond = bullet(at, end, 100., vec![coupon]);
    let mut right = call_put_right(red, Some(Price::Dirty(k)), None);
    right.coupon = CouponAtRedemption::IncludedInPrice;
    let cb = DatedCallableBond::new(bond, vec![right]).unwrap();
    let tree =
        TreeCallableFixedRateBondEngine::hull_white(J::from_value(0.03), J::from_value(0.01), 40);
    let out = tree
        .price(&cb, at, at, &f, &dc, J::zero())
        .unwrap()
        .currency_npv;
    let expected = k * (-r).exp();
    near(out.val, expected.val, 2e-32);
    near(out.d[0], expected.d[0], 2e-32);
}
