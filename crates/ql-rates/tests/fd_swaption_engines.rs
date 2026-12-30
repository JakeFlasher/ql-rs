mod common;

use common::{near, ymd};
use ql_ad::{ArenaTape, Dual, Real, TapeScope};
use ql_curves::{FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, SwapPayment};
use ql_instruments::{
    DatedIborSwap, DatedIborSwapTerms, IborCouponConvention, IndexMarket, SwapType,
};
use ql_models::HullWhite1F;
use ql_rates::{
    DatedBermudanSwaption, DatedEuropeanSwaption, DatedGsrModel, DatedSwaptionSettlement,
    FdG2SwaptionEngine, FdHullWhiteSwaptionEngine, FdSwaptionError, FdSwaptionExercise,
    FdSwaptionScheme, G2PlusPlus, HwExerciseRight,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder,
};
use std::sync::Arc;

fn clean_ibor_6m() -> Arc<RateIndex> {
    Arc::new(
        RateIndex::ibor(
            "CleanIbor6M",
            Period::Months(6),
            Arc::new(BitsetCalendar::null_calendar()),
            0,
            BusinessDayConvention::Unadjusted,
            false,
            DayCounter::Act365Fixed,
        )
        .unwrap(),
    )
}

fn build_swap(ibor: Arc<RateIndex>) -> DatedIborSwap {
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let fixed_sched = ScheduleBuilder::new(
        ymd(2025, 6, 14),
        ymd(2029, 6, 14),
        Period::Years(1),
        cal.clone(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .build();
    let float_sched = ScheduleBuilder::new(
        ymd(2025, 6, 14),
        ymd(2029, 6, 14),
        Period::Months(6),
        cal.clone(),
    )
    .convention(BusinessDayConvention::Unadjusted)
    .termination_convention(BusinessDayConvention::Unadjusted)
    .rule(DateGenerationRule::Forward)
    .build();
    let pay = SwapPayment {
        calendar: &cal,
        convention: BusinessDayConvention::Unadjusted,
        lag_business_days: 0,
    };
    DatedIborSwap::from_schedules(
        &fixed_sched,
        &float_sched,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 1000.0,
            index: ibor,
            fixed_tenor: Period::Years(1),
            float_tenor: Period::Months(6),
            fixed_clock: DayCounter::Act365Fixed,
            float_clock: DayCounter::Act365Fixed,
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap()
}

#[test]
fn fd_hull_white_and_fd_g2_swaption_engines_match_cpp_quantlib_156c70ecb_oracle() {
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let flat3 = FlatForwardCurve::new(ref_date, 0.03_f64);
    let flat25 = FlatForwardCurve::new(ref_date, 0.025_f64);
    let flat32 = FlatForwardCurve::new(ref_date, 0.032_f64);
    let ibor = clean_ibor_6m();
    let fix = IndexFixings::empty(&ibor);

    let mkt3 = IndexMarket {
        as_of: ref_date,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &flat3,
        curve_clock: &dc,
    };
    let mkt32 = IndexMarket {
        as_of: ref_date,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &flat32,
        curve_clock: &dc,
    };

    let swap = build_swap(ibor);

    let eu_single = DatedEuropeanSwaption::new(
        swap.clone(),
        ymd(2025, 6, 14),
        0.031,
        0.0,
        DatedSwaptionSettlement::Physical,
    )
    .unwrap();
    let eu_multi = DatedEuropeanSwaption::new(
        swap.clone(),
        ymd(2025, 6, 14),
        0.032,
        0.0,
        DatedSwaptionSettlement::Physical,
    )
    .unwrap();

    let berm_dates = [
        ymd(2025, 6, 14),
        ymd(2026, 6, 14),
        ymd(2027, 6, 14),
        ymd(2028, 6, 14),
    ];
    let berm_rights: Vec<_> = berm_dates
        .iter()
        .map(|&d| HwExerciseRight {
            notice: d,
            effective: d,
        })
        .collect();
    let berm_single =
        DatedBermudanSwaption::new(swap.clone(), berm_rights.clone(), 0.031, 1.0, 0.0).unwrap();
    let berm_multi =
        DatedBermudanSwaption::new(swap.clone(), berm_rights, 0.032, 1.0, 0.0).unwrap();

    // 1. FdHullWhiteSwaptionEngine vs C++ QuantLib 156c70ecb
    let hw = HullWhite1F {
        a: 0.04_f64,
        sigma: 0.011,
    };
    let fd_hw = FdHullWhiteSwaptionEngine::new(100, 100, 0, 1e-5, FdSwaptionScheme::CrankNicolson);
    let fd_hw_ran =
        FdHullWhiteSwaptionEngine::new(100, 100, 3, 1e-5, FdSwaptionScheme::CrankNicolson);

    let v_eu_single = fd_hw
        .price_european(&eu_single, &hw, &mkt3, &flat3, &dc, &dc)
        .unwrap();
    let v_eu_ran = fd_hw_ran
        .price_european(&eu_single, &hw, &mkt3, &flat3, &dc, &dc)
        .unwrap();
    let v_eu_multi = fd_hw
        .price_european(&eu_multi, &hw, &mkt32, &flat25, &dc, &dc)
        .unwrap();
    let v_berm_single = fd_hw
        .price_bermudan(&berm_single, &hw, &mkt3, &flat3, &dc, &dc)
        .unwrap();
    let v_berm_multi = fd_hw
        .price_bermudan(&berm_multi, &hw, &mkt32, &flat25, &dc, &dc)
        .unwrap();

    near(v_eu_single, 13.83267058132785, 5e-6);
    near(v_eu_ran, 13.83203553717013, 5e-6);
    near(v_eu_multi, 15.90438849647008, 5e-6);
    near(v_berm_single, 19.32151144480046, 5e-6);
    near(v_berm_multi, 21.38868284037958, 5e-6);

    // American exercise strictly dominates Bermudan >= European!
    let v_am_single = fd_hw
        .price(
            &swap,
            &FdSwaptionExercise::American {
                start: ymd(2025, 6, 14),
                end: ymd(2028, 6, 14),
            },
            0.031,
            1.0,
            0.0,
            &hw,
            &mkt3,
            &flat3,
            &dc,
            &dc,
        )
        .unwrap();
    assert!(
        v_am_single >= v_berm_single - 1e-10 && v_berm_single > v_eu_single,
        "American={v_am_single}, Bermudan={v_berm_single}, European={v_eu_single}"
    );

    // Piecewise DatedGsrModel with identical constant segments matches HullWhite1F identically
    let gsr_piecewise = DatedGsrModel::new(
        ref_date,
        dc.clone(),
        vec![ymd(2026, 6, 14), ymd(2027, 6, 14)],
        vec![0.011, 0.011, 0.011],
        vec![0.04, 0.04, 0.04],
        20.0,
    )
    .unwrap();
    let v_gsr_berm = fd_hw
        .price_gsr(
            &swap,
            &FdSwaptionExercise::Bermudan(berm_dates.to_vec()),
            0.032,
            1.0,
            0.0,
            &gsr_piecewise,
            &mkt32,
            &flat25,
            &dc,
        )
        .unwrap();
    near(v_gsr_berm, v_berm_multi, 1e-10);

    // 2. FdG2SwaptionEngine (2D Hundsdorfer-Verwer ADI with rho = -0.65) vs C++ QuantLib 156c70ecb
    let g2 = G2PlusPlus {
        a: 0.05_f64,
        sigma: 0.009,
        b: 0.12,
        eta: 0.007,
        rho: -0.65,
    };
    let fd_g2 = FdG2SwaptionEngine::new(100, 50, 50, 0, 1e-5, FdSwaptionScheme::Hundsdorfer);

    let g2_eu_single = fd_g2
        .price_european(&eu_single, &g2, &mkt3, &flat3, &dc, &dc)
        .unwrap();
    let g2_eu_multi = fd_g2
        .price_european(&eu_multi, &g2, &mkt32, &flat25, &dc, &dc)
        .unwrap();
    let g2_berm_single = fd_g2
        .price_bermudan(&berm_single, &g2, &mkt3, &flat3, &dc, &dc)
        .unwrap();
    let g2_berm_multi = fd_g2
        .price_bermudan(&berm_multi, &g2, &mkt32, &flat25, &dc, &dc)
        .unwrap();

    near(g2_eu_single, 8.014340613947446, 5e-6);
    near(g2_eu_multi, 9.983286093635408, 5e-6);
    near(g2_berm_single, 11.42470809403105, 3e-5);
    near(g2_berm_multi, 13.34121766374571, 3e-5);
}

#[test]
fn fd_swaption_engines_ad_sensitivities_and_tape_rollback() {
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let ibor = clean_ibor_6m();
    let swap = build_swap(ibor.clone());

    let eval_g2 = |r: Dual<2>, rho: Dual<2>| {
        let curve = FlatForwardCurve::new(ref_date, r);
        let fix = IndexFixings::empty(&ibor);
        let mkt = IndexMarket {
            as_of: ref_date,
            history: &fix,
            policy: FixingPolicy::default(),
            forward: &curve,
            curve_clock: &dc,
        };
        let g2 = G2PlusPlus {
            a: Dual::from_value(0.05),
            sigma: Dual::from_value(0.009),
            b: Dual::from_value(0.12),
            eta: Dual::from_value(0.007),
            rho,
        };
        let fd = FdG2SwaptionEngine::new(30, 25, 25, 2, 1e-5, FdSwaptionScheme::Hundsdorfer);
        fd.price(
            &swap,
            &FdSwaptionExercise::European(ymd(2025, 6, 14)),
            Dual::from_value(0.031),
            Dual::from_value(1.0),
            Dual::from_value(0.0),
            &g2,
            &mkt,
            &curve,
            &dc,
            &dc,
        )
        .unwrap()
    };

    let ad = eval_g2(Dual::variable(0.03, 0), Dual::variable(-0.65, 1));
    let eps = 1e-6;
    let rp = eval_g2(Dual::from_value(0.03 + eps), Dual::from_value(-0.65)).val;
    let rm = eval_g2(Dual::from_value(0.03 - eps), Dual::from_value(-0.65)).val;
    let rhop = eval_g2(Dual::from_value(0.03), Dual::from_value(-0.65 + eps)).val;
    let rhom = eval_g2(Dual::from_value(0.03), Dual::from_value(-0.65 - eps)).val;
    near(ad.d[0], (rp - rm) / (2.0 * eps), 1e-4);
    near(ad.d[1], (rhop - rhom) / (2.0 * eps), 1e-4);

    // ArenaTape rollback_on_err check
    let guard = TapeScope::guard();
    let tv = TapeScope::with_active(|t| t.input(0.03));
    let before = TapeScope::with_active(|t| t.len());
    let c_tv = FlatForwardCurve::new(ref_date, tv);
    let fix = IndexFixings::empty(&ibor);
    let mkt_tv = IndexMarket {
        as_of: ref_date,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &c_tv,
        curve_clock: &dc,
    };
    let hw_tv = HullWhite1F {
        a: ql_ad::TapeVar::from_f64(0.04),
        sigma: ql_ad::TapeVar::from_f64(-0.01),
    };
    let fd = FdHullWhiteSwaptionEngine::default();
    let err = fd.price(
        &swap,
        &FdSwaptionExercise::European(Date::from_ymd(2025, 6, 14).unwrap()),
        ql_ad::TapeVar::from_f64(0.031),
        ql_ad::TapeVar::from_f64(1.0),
        ql_ad::TapeVar::from_f64(0.0),
        &hw_tv,
        &mkt_tv,
        &c_tv,
        &dc,
        &dc,
    );
    assert!(matches!(err, Err(FdSwaptionError::Gsr(_))));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn fd_g2_modified_craig_sneyd_second_order_and_delegate_tape_rollback() {
    let ref_date = ymd(2024, 6, 14);
    let dc = DayCounter::Act365Fixed;
    let curve = FlatForwardCurve::new(ref_date, 0.03_f64);
    let ibor = clean_ibor_6m();
    let fix = IndexFixings::empty(&ibor);
    let mkt = IndexMarket {
        as_of: ref_date,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    let swap = build_swap(ibor.clone());
    let eu = DatedEuropeanSwaption::new(
        swap.clone(),
        ymd(2025, 6, 14),
        0.031,
        0.0,
        DatedSwaptionSettlement::Physical,
    )
    .unwrap();
    let g2 = G2PlusPlus {
        a: 0.05_f64,
        sigma: 0.009,
        b: 0.12,
        eta: 0.007,
        rho: -0.65,
    };

    // 1. ModifiedCraigSneyd Stage 2 `(0.5 - mu) * dt * L(y - a)` achieves 2nd-order temporal accuracy
    // on smooth payoffs (and matches Hundsdorfer on ATM swaptions).
    let eu_smooth = DatedEuropeanSwaption::new(
        swap.clone(),
        ymd(2025, 6, 14),
        0.005,
        0.0,
        DatedSwaptionSettlement::Physical,
    )
    .unwrap();
    let price_mcs_smooth = |nt: usize| {
        FdG2SwaptionEngine::new(nt, 50, 50, 0, 1e-5, FdSwaptionScheme::ModifiedCraigSneyd)
            .price_european(&eu_smooth, &g2, &mkt, &curve, &dc, &dc)
            .unwrap()
    };
    let v10 = price_mcs_smooth(10);
    let v20 = price_mcs_smooth(20);
    let v40 = price_mcs_smooth(40);
    let order = ((v10 - v20).abs() / (v20 - v40).abs()).log2();
    assert!(
        order > 1.90,
        "ModifiedCraigSneyd temporal order degraded: order={order} (v10={v10}, v20={v20}, v40={v40})"
    );
    let v100_atm =
        FdG2SwaptionEngine::new(100, 50, 50, 0, 1e-5, FdSwaptionScheme::ModifiedCraigSneyd)
            .price_european(&eu, &g2, &mkt, &curve, &dc, &dc)
            .unwrap();
    let v_hv = FdG2SwaptionEngine::new(100, 50, 50, 0, 1e-5, FdSwaptionScheme::Hundsdorfer)
        .price_european(&eu, &g2, &mkt, &curve, &dc, &dc)
        .unwrap();
    near(v100_atm, v_hv, 1e-3);

    // 2. Thin delegates `price_european` and `price_bermudan` roll back `ArenaTape` cleanly
    // even when `DatedGsrModel::from_hull_white` allocates tape nodes before `price_gsr` errors.
    let guard = TapeScope::guard();
    let r_tv = TapeScope::with_active(|t| t.input(0.03));
    let a_tv = TapeScope::with_active(|t| t.input(0.04));
    let s_tv = TapeScope::with_active(|t| t.input(0.011));
    let before = TapeScope::with_active(|t| t.len());

    let c_tv = FlatForwardCurve::new(ref_date, r_tv);
    let mkt_tv = IndexMarket {
        as_of: ref_date,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &c_tv,
        curve_clock: &dc,
    };
    let hw_tv = HullWhite1F {
        a: a_tv,
        sigma: s_tv,
    };
    let g2_tv = G2PlusPlus {
        a: a_tv,
        sigma: s_tv,
        b: ql_ad::TapeVar::from_f64(0.12),
        eta: ql_ad::TapeVar::from_f64(0.007),
        rho: ql_ad::TapeVar::from_f64(-0.5),
    };
    let eu_tv = DatedEuropeanSwaption::new(
        swap.clone(),
        ymd(2025, 6, 14),
        ql_ad::TapeVar::from_f64(0.031),
        ql_ad::TapeVar::from_f64(0.0),
        DatedSwaptionSettlement::Physical,
    )
    .unwrap();
    let berm_tv = DatedBermudanSwaption::new(
        swap,
        vec![HwExerciseRight {
            notice: ymd(2025, 6, 14),
            effective: ymd(2025, 6, 14),
        }],
        ql_ad::TapeVar::from_f64(0.031),
        ql_ad::TapeVar::from_f64(1.0),
        ql_ad::TapeVar::from_f64(0.0),
    )
    .unwrap();

    let bad_hw = FdHullWhiteSwaptionEngine::new(0, 25, 0, 1e-5, FdSwaptionScheme::CrankNicolson);
    assert!(matches!(
        bad_hw.price_european(&eu_tv, &hw_tv, &mkt_tv, &c_tv, &dc, &dc),
        Err(FdSwaptionError::InvalidTerms)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(matches!(
        bad_hw.price_bermudan(&berm_tv, &hw_tv, &mkt_tv, &c_tv, &dc, &dc),
        Err(FdSwaptionError::InvalidTerms)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let bad_g2 = FdG2SwaptionEngine::new(0, 15, 15, 0, 1e-5, FdSwaptionScheme::Hundsdorfer);
    assert!(matches!(
        bad_g2.price_european(&eu_tv, &g2_tv, &mkt_tv, &c_tv, &dc, &dc),
        Err(FdSwaptionError::InvalidTerms)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(matches!(
        bad_g2.price_bermudan(&berm_tv, &g2_tv, &mkt_tv, &c_tv, &dc, &dc),
        Err(FdSwaptionError::InvalidTerms)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

fn fd_vol_price<T: Real>(
    sigma: T,
    eta: Option<f64>,
    r: T,
    strike: T,
    n: usize,
) -> Result<T, FdSwaptionError> {
    let origin = ymd(2024, 6, 14);
    let clock = DayCounter::Act365Fixed;
    let idx = clean_ibor_6m();
    let fix = IndexFixings::empty(&idx);
    let swap = build_swap(idx);
    let curve = FlatForwardCurve::new(origin, r);
    let m = IndexMarket {
        as_of: origin,
        history: &fix,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &clock,
    };
    let exercise = FdSwaptionExercise::European(ymd(2025, 6, 14));
    if let Some(eta) = eta {
        let fd = FdG2SwaptionEngine::new(32, n, n, 2, 1e-5, FdSwaptionScheme::Hundsdorfer);
        fd.price(
            &swap,
            &exercise,
            strike,
            T::one(),
            T::zero(),
            &G2PlusPlus {
                a: T::from_f64(0.05),
                sigma,
                b: T::from_f64(0.12),
                eta: T::from_f64(eta),
                rho: T::from_f64(-0.65),
            },
            &m,
            &curve,
            &clock,
            &clock,
        )
    } else {
        let fd = FdHullWhiteSwaptionEngine::new(32, n, 2, 1e-5, FdSwaptionScheme::CrankNicolson);
        fd.price(
            &swap,
            &exercise,
            strike,
            T::one(),
            T::zero(),
            &HullWhite1F {
                a: T::from_f64(0.05),
                sigma,
            },
            &m,
            &curve,
            &clock,
            &clock,
        )
    }
}

#[test]
fn fd_vegas_include_the_motion_of_the_gaussian_grid() {
    for eta in [None, Some(0.), Some(0.007)] {
        let v = |sigma| fd_vol_price(sigma, eta, 0.03, 0.031, 21).unwrap();
        let jet = fd_vol_price(
            Dual::<1>::variable(0.009, 0),
            eta,
            Dual::from_value(0.03),
            Dual::from_value(0.031),
            21,
        )
        .unwrap();
        let h = 1e-6;
        near(jet.val, v(0.009), 1e-12);
        near(jet.d[0], (v(0.009 + h) - v(0.009 - h)) / (2. * h), 1e-5);
        assert!(matches!(
            fd_vol_price(0.009, eta, 0.03, 0.031, usize::MAX),
            Err(FdSwaptionError::InvalidTerms)
        ));
    }
}

#[test]
fn fd_tiny_atm_swaption_tracks_the_bond_option_limit() {
    let t = (ymd(2029, 6, 14) - ymd(2025, 6, 14)) as f64 / 365.;
    let b = |a: f64, t: f64| -(-a * t).exp_m1() / a;
    let limit = 1000. * b(0.05, t) * b(0.1, 1.).sqrt() * 0_f64.norm_pdf();
    let origin = ymd(2024, 6, 14);
    let expiry = ymd(2025, 6, 14);
    let clock = DayCounter::Act365Fixed;
    let swap = build_swap(clean_ibor_6m());
    let curve = FlatForwardCurve::new(origin, 0.);
    let sigma = 1e-200;
    let model = DatedGsrModel::new(
        origin,
        clock.clone(),
        vec![origin.add_days(180)],
        vec![sigma, sigma],
        vec![0.05],
        20.,
    )
    .unwrap();
    let jam = ql_rates::Gaussian1dJamshidianSwaptionEngine::default()
        .price(&swap, expiry, 0., &model, &curve, &clock)
        .unwrap();
    near(jam / sigma, limit, 1e-10);
    for eta in [None, Some(0.)] {
        for s in [1e-12, 1e-200] {
            let price = fd_vol_price(s, eta, 0., 0., 31).unwrap();
            assert!(
                (price / s / limit - 1.).abs() < 0.02,
                "{price} vs {}",
                s * limit
            );
        }
    }
}

#[test]
fn fd_gsr_steps_preserve_integrated_variance_across_parameter_jumps() {
    let expiry = ymd(2025, 6, 14);
    let origin = expiry.add_days(-364);
    let clock = DayCounter::Act365Fixed;
    let index = clean_ibor_6m();
    let history = IndexFixings::empty(&index);
    let curve = FlatForwardCurve::new(origin, 0.03);
    let swap = build_swap(index);
    let market = IndexMarket {
        as_of: origin,
        history: &history,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &clock,
    };
    let exercise = FdSwaptionExercise::European(expiry);
    let price = |vols| {
        let model = DatedGsrModel::new(
            origin,
            clock.clone(),
            vec![origin.add_days(91), origin.add_days(273)],
            vols,
            vec![0.],
            15.,
        )
        .unwrap();
        FdHullWhiteSwaptionEngine::new(1, 41, 0, 1e-5, FdSwaptionScheme::ImplicitEuler)
            .price_gsr(
                &swap, &exercise, 0.03, 1., 0., &model, &market, &curve, &clock,
            )
            .unwrap()
    };
    // Symmetry preserves both the variance and its first time moment.
    // The volatility at the midpoint alone gives a different operator.
    let base = price(vec![0.01; 3]);
    let low = 0.01 * 0.5_f64.sqrt();
    let high = 0.01 * 1.5_f64.sqrt();
    near(base, price(vec![low, high, low]), 1e-10);
}

#[test]
fn fd_coincident_business_times_keep_all_exercise_rights() {
    let origin = ymd(2025, 1, 3);
    let clock = DayCounter::Act365Fixed;
    let business = DayCounter::Business252(Arc::new(BitsetCalendar::weekends_only()));
    let index = clean_ibor_6m();
    let history = IndexFixings::empty(&index);
    let curve = FlatForwardCurve::new(origin, 0.03);
    let swap = build_swap(index);
    let market = IndexMarket {
        as_of: origin,
        history: &history,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &clock,
    };
    let rights = [ymd(2025, 6, 14), ymd(2025, 12, 14), ymd(2026, 6, 14)]
        .into_iter()
        .enumerate()
        .map(|(i, effective)| HwExerciseRight {
            notice: origin.add_days(i as i32 + 1),
            effective,
        })
        .collect::<Vec<_>>();
    // Saturday, Sunday and Monday have the same model time. The middle
    // right takes in an extra floating coupon before the fixed leg starts.
    let price = |rs: &[HwExerciseRight]| {
        let b = DatedBermudanSwaption::new(swap.clone(), rs.to_vec(), 0.032, 1., 0.).unwrap();
        FdHullWhiteSwaptionEngine::new(8, 21, 0, 1e-5, FdSwaptionScheme::ImplicitEuler)
            .price_bermudan(
                &b,
                &HullWhite1F {
                    a: 0.05,
                    sigma: 0.00001,
                },
                &market,
                &curve,
                &clock,
                &business,
            )
            .unwrap()
    };
    let mid = price(&rights[1..2]);
    assert!(mid > 1.);
    assert!(price(&rights) >= mid - 1e-9);
}

#[test]
fn fd_offsetting_g2_factors_match_zero_volatility() {
    let origin = ymd(2024, 6, 14);
    let clock = DayCounter::Act365Fixed;
    let index = clean_ibor_6m();
    let history = IndexFixings::empty(&index);
    let curve = FlatForwardCurve::new(origin, 0.);
    let swap = build_swap(index);
    let market = IndexMarket {
        as_of: origin,
        history: &history,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &clock,
    };
    let expiry = ymd(2025, 6, 14);
    let exercise = FdSwaptionExercise::European(expiry);
    let fd = FdG2SwaptionEngine::new(32, 21, 21, 2, 1e-5, FdSwaptionScheme::Hundsdorfer);
    let price = |s: f64| {
        fd.price(
            &swap,
            &exercise,
            0.,
            1.,
            0.,
            &G2PlusPlus {
                a: 0.05,
                sigma: s,
                b: 0.05,
                eta: s,
                rho: -1.,
            },
            &market,
            &curve,
            &clock,
            &clock,
        )
        .unwrap()
    };
    near(price(0.01), price(0.), 1e-14);
}
