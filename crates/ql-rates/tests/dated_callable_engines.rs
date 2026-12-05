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
