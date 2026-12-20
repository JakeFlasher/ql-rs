use ql_instruments::{
    BarrierType, DatedEquityMarket, EquityDiscountCurve, EquityVarianceCurve, OptionType,
};
use ql_models::{BatesParams, HestonParams};
use ql_pde::{
    AdiScheme, AsianAveragingSchedule, AsianStrikeType, Fd1dScheme, FdBlackScholesAsianEngine,
    FdBlackScholesBarrierEngine, FdBlackScholesRebateEngine, FdBsDiscreteAsianSpec,
    FdBsDoubleBarrierSpec, FdBsProcessSpec, FdBsSingleBarrierSpec, FdDoubleBarrierType,
    FdExerciseStyle, FdHestonBarrierEngine, FdHestonDoubleBarrierEngine, FdHestonModelSpec,
    FdHestonRebateEngine, FdHestonSingleBarrierSpec, FdNdimAssetProcess, FdNdimBlackScholesSpec,
    FdNdimBlackScholesVanillaEngine, FdNdimPayoff, FdRebatePayoffMode, FdRebateTiming,
    FdmPointHistoryCondition, PdeError, SinhGrid1D, VecerAsianSpec, analytic_2d_max_rainbow,
    analytic_2d_min_rainbow, price_vecer_asian,
};
use ql_time::{Date, DayCounter};
use std::sync::Arc;

fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{ctx}: actual={actual:.12}, expected={expected:.12}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

#[test]
fn fdm_point_history_condition_interpolates_values_and_slices() {
    let grid = SinhGrid1D::new(21, 0.0, 2.0, 1.0, 0.5);
    let mut hist = FdmPointHistoryCondition::new(grid.nodes.clone(), 1.0, vec![0.5]).unwrap();
    assert!(hist.value_at(0.5).is_err());

    // Record backward in time (t = 1.0 -> 0.5 -> 0.0) with full solution slice retained at t = 0.5.
    let s1: Vec<f64> = grid.nodes.iter().map(|&x| 10.0 + 2.0 * x).collect();
    let s2: Vec<f64> = grid.nodes.iter().map(|&x| 5.0 + 2.0 * x).collect();
    let s0: Vec<f64> = grid.nodes.iter().map(|&x| 2.0 * x).collect();

    hist.apply_to(&s1, 1.0).unwrap();
    hist.apply_to(&s2, 0.5).unwrap();
    hist.apply_to(&s0, 0.0).unwrap();

    assert_close(hist.value_at(0.0).unwrap(), 2.0, 1e-12, "value at t=0");
    assert_close(
        hist.value_at(0.25).unwrap(),
        4.5,
        1e-12,
        "interpolated value at t=0.25",
    );
    assert_close(hist.value_at(0.5).unwrap(), 7.0, 1e-12, "value at t=0.5");
    assert_close(
        hist.value_at(0.75).unwrap(),
        9.5,
        1e-12,
        "interpolated value at t=0.75",
    );
    assert_close(
        hist.value_at(1.5).unwrap(),
        12.0,
        1e-12,
        "clamped right endpoint",
    );
    assert_close(
        hist.value_at(-0.2).unwrap(),
        2.0,
        1e-12,
        "clamped left endpoint",
    );

    let slice = hist.solution_at(0.5).expect("recorded ex-div slice");
    assert_eq!(slice.len(), grid.nodes.len());
    assert!(hist.solution_at(0.25).is_err());
}

#[test]
fn point_history_rejects_nonfinite_inputs_without_changing_a_recorded_slice() {
    let mut history = FdmPointHistoryCondition::new(vec![0.0, 1.0], 0.5, vec![0.5]).unwrap();
    history.apply_to(&[1.0, 3.0], 0.5).unwrap();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(FdmPointHistoryCondition::new(vec![bad, 1.0], 0.5, vec![]).is_err());
        assert!(FdmPointHistoryCondition::new(vec![0.0, 1.0], 0.5, vec![bad]).is_err());
        assert!(history.apply_to(&[bad, 3.0], 0.5).is_err());
        assert!(history.apply_to(&[1.0, 3.0], bad).is_err());
        assert!(history.value_at(bad).is_err());
        assert!(history.solution_at(bad).is_err());
    }
    assert_eq!(history.value_at(0.5).unwrap(), 2.0);
    assert_eq!(history.solution_at(0.5).unwrap(), &[1.0, 3.0]);
}

#[test]
fn cash_dividend_fires_once_even_next_to_a_time_step() {
    let mut process = FdBsProcessSpec::flat(0.02, 0.0, 0.20).unwrap();
    let h = 5e-11;
    // Keep the rollback mesh and damping intervals fixed as the event moves.
    process.curve_knots = vec![h, 0.5 - h, 0.5 + h, 1.0 - h];
    let engine = FdBlackScholesBarrierEngine {
        nt: 20,
        nx: 101,
        ..Default::default()
    };
    let vanilla = |dividends: &[(f64, f64)]| {
        engine
            .price_vanilla(
                100.0,
                100.0,
                OptionType::Call,
                1.0,
                &FdExerciseStyle::European,
                0.0,
                dividends,
                &process,
            )
            .unwrap()
            .price
    };
    for (time, nearby) in [(0.0, h), (0.5, 0.5 - h), (0.5, 0.5 + h), (1.0, 1.0 - h)] {
        assert_close(
            vanilla(&[(time, 8.0)]),
            vanilla(&[(nearby, 8.0)]),
            1e-7,
            "one cash dividend",
        );
    }
    assert_eq!(vanilla(&[(0.5, 3.0), (0.5, 5.0)]), vanilla(&[(0.5, 8.0)]));
    assert_close(
        vanilla(&[(0.5 + h, 3.0), (0.5 - h, 5.0)]),
        vanilla(&[(0.5 + 1e-7, 3.0), (0.5 - 1e-7, 5.0)]),
        1e-5,
        "distinct cash dividends",
    );
}

#[test]
fn fd_time_grid_rejects_unrepresentable_dimensions_and_bounds_damping() {
    let process = FdBsProcessSpec::flat(0.02, 0., 0.2).unwrap();
    let price = |nt, nx, damping_steps| {
        FdBlackScholesBarrierEngine {
            nt,
            nx,
            damping_steps,
            ..Default::default()
        }
        .price_vanilla(
            100.,
            100.,
            OptionType::Call,
            1.,
            &FdExerciseStyle::European,
            0.,
            &[],
            &process,
        )
    };
    assert_eq!(
        price(10, 31, usize::MAX).unwrap(),
        price(10, 31, 10).unwrap()
    );
    assert_eq!(price(usize::MAX, 31, 1), Err(PdeError::InvalidGrid));
    assert_eq!(price(10, usize::MAX, 1), Err(PdeError::InvalidGrid));
}

#[test]
fn seasoned_asian_applies_a_fixing_once_next_to_a_grid_knot() {
    let engine = FdBlackScholesAsianEngine {
        nt: 20,
        nx: 51,
        na: 31,
        ..Default::default()
    };
    let mut spec = FdBsDiscreteAsianSpec {
        spot: 100.0,
        strike_type: AsianStrikeType::AveragePrice { strike: 100.0 },
        option_type: OptionType::Call,
        expiry: 1.0,
        fixing_times: vec![0.5, 1.0],
        running_accumulator: 130.0,
        past_fixings: 1,
        cash_dividends: vec![],
        exercise: FdExerciseStyle::European,
        process: FdBsProcessSpec::flat(0.02, 0.0, 0.20).unwrap(),
    };
    let expected = engine.price(&spec).unwrap().price;
    spec.fixing_times[0] += 5e-12;
    assert_close(
        engine.price(&spec).unwrap().price,
        expected,
        1e-7,
        "single fixing",
    );
    let huge = FdBlackScholesAsianEngine {
        na: usize::MAX,
        ..engine
    };
    assert_eq!(huge.price(&spec), Err(PdeError::InvalidGrid));
    spec.past_fixings = usize::MAX;
    assert!(matches!(
        engine.price(&spec),
        Err(PdeError::InvalidParameters(_))
    ));
}

#[test]
fn fd_black_scholes_barrier_and_rebate_match_quantlib_156c70ecb() {
    let proc = FdBsProcessSpec::flat(0.05, 0.01, 0.25).unwrap();
    let eng = FdBlackScholesBarrierEngine::new(
        200,
        400,
        2,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
    );
    let reb_helper = FdBlackScholesRebateEngine::new(
        200,
        400,
        2,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
        FdRebatePayoffMode::QuantLibParityHelper,
    );

    // QuantLib 156c70ecb oracle (`BS_BAR_EUR` with S=100, K=100, rebate=3.0, r=0.05, q=0.01, vol=0.25, T=1.0):
    let cases = [
        (
            BarrierType::DownOut,
            85.0,
            11.960_081_288_354,
            2.898_216_950_532,
        ),
        (
            BarrierType::DownIn,
            85.0,
            2.657_400_953_938,
            2.898_216_950_532,
        ),
        (
            BarrierType::UpOut,
            125.0,
            2.455_522_769_048,
            2.882_149_872_901,
        ),
        (
            BarrierType::UpIn,
            125.0,
            12.145_892_197_541,
            2.882_149_872_901,
        ),
    ];

    for (btype, h, ana_ref, ql_reb_ref) in cases {
        let spec = FdBsSingleBarrierSpec {
            spot: 100.0,
            strike: 100.0,
            barrier: h,
            rebate: 3.0,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: OptionType::Call,
            barrier_type: btype,
            expiry: 1.0,
            exercise: FdExerciseStyle::European,
            american_exercise_start: 0.0,
            cash_dividends: vec![],
            process: proc.clone(),
        };
        let fd = eng.price_single(&spec).unwrap();
        assert_close(
            fd.price,
            ana_ref,
            4e-2,
            &format!("BS European {btype:?} Call vs QuantLib Analytic"),
        );

        let rh = reb_helper.price_single(&spec).unwrap();
        assert_close(
            rh.price,
            ql_reb_ref,
            5e-3,
            &format!("FdBlackScholesRebateEngine helper {btype:?}"),
        );
    }

    // One-touch (`PayAtHit` with `RebateAtExpiry`) + No-touch (`PayAtExpiryIfNoHit`) == rebate * exp(-r*T):
    let spec_do = FdBsSingleBarrierSpec {
        spot: 100.0,
        strike: 100.0,
        barrier: 85.0,
        rebate: 5.0,
        rebate_timing: FdRebateTiming::RebateAtExpiry,
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownOut,
        expiry: 1.0,
        exercise: FdExerciseStyle::European,
        american_exercise_start: 0.0,
        cash_dividends: vec![],
        process: proc.clone(),
    };
    let touch_exp = FdBlackScholesRebateEngine {
        mode: FdRebatePayoffMode::PayAtHit,
        ..reb_helper
    }
    .price_single(&spec_do)
    .unwrap();
    let no_touch = FdBlackScholesRebateEngine {
        mode: FdRebatePayoffMode::PayAtExpiryIfNoHit,
        ..reb_helper
    }
    .price_single(&spec_do)
    .unwrap();
    assert_close(
        touch_exp.price + no_touch.price,
        5.0 * (-0.05_f64).exp(),
        1e-4,
        "deferred hit rebate + no-touch rebate == discounted cash",
    );

    // American single-barrier QuantLib 156c70ecb holdouts:
    // 1) Dai-Kwok American Down-and-In Put: S=100, K=100, H=90, r=0.08, q=0.04, vol=0.25, T=182/365 -> 5.893813843818
    let dk = eng
        .price_single(&FdBsSingleBarrierSpec {
            spot: 100.0,
            strike: 100.0,
            barrier: 90.0,
            rebate: 0.0,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: OptionType::Put,
            barrier_type: BarrierType::DownIn,
            expiry: 182.0 / 365.0,
            exercise: FdExerciseStyle::American,
            american_exercise_start: 0.0,
            cash_dividends: vec![],
            process: FdBsProcessSpec::flat(0.08, 0.04, 0.25).unwrap(),
        })
        .unwrap();
    assert_close(
        dk.price,
        5.893_813_843_818,
        2.5e-2,
        "Dai-Kwok American DownIn Put",
    );

    // 2) Gao-Huang-Subrahmanyam American Up-and-Out Put: S=100, K=100, H=110, r=0.05, q=0.02, vol=0.20, T=1.0 -> 5.100150657141
    let ghs = eng
        .price_single(&FdBsSingleBarrierSpec {
            spot: 100.0,
            strike: 100.0,
            barrier: 110.0,
            rebate: 0.0,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: OptionType::Put,
            barrier_type: BarrierType::UpOut,
            expiry: 1.0,
            exercise: FdExerciseStyle::American,
            american_exercise_start: 0.0,
            cash_dividends: vec![],
            process: FdBsProcessSpec::flat(0.05, 0.02, 0.20).unwrap(),
        })
        .unwrap();
    assert_close(ghs.price, 5.100_150_657_141, 2e-2, "GHS American UpOut Put");

    // Double barrier KnockOut & KnockIn vs QuantLib 156c70ecb SuoWang (`1.988174035789`, `7.238831472365`):
    let proc_dbl = FdBsProcessSpec::flat(0.05, 0.02, 0.20).unwrap();
    let dbl_ko = eng
        .price_double(&FdBsDoubleBarrierSpec {
            spot: 100.0,
            strike: 100.0,
            barrier_lo: 80.0,
            barrier_hi: 125.0,
            rebate: 0.0,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: OptionType::Call,
            barrier_type: FdDoubleBarrierType::KnockOut,
            expiry: 1.0,
            exercise: FdExerciseStyle::European,
            american_exercise_start: 0.0,
            cash_dividends: vec![],
            process: proc_dbl.clone(),
        })
        .unwrap();
    let dbl_ki = eng
        .price_double(&FdBsDoubleBarrierSpec {
            spot: 100.0,
            strike: 100.0,
            barrier_lo: 80.0,
            barrier_hi: 125.0,
            rebate: 0.0,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: OptionType::Call,
            barrier_type: FdDoubleBarrierType::KnockIn,
            expiry: 1.0,
            exercise: FdExerciseStyle::European,
            american_exercise_start: 0.0,
            cash_dividends: vec![],
            process: proc_dbl.clone(),
        })
        .unwrap();
    let van_dbl = eng
        .price_vanilla(
            100.0,
            100.0,
            OptionType::Call,
            1.0,
            &FdExerciseStyle::European,
            0.0,
            &[],
            &proc_dbl,
        )
        .unwrap();
    assert_close(
        dbl_ko.price,
        1.988_174_035_789,
        1.5e-2,
        "FD BS DoubleBarrier KO Call",
    );
    assert_close(
        dbl_ki.price,
        7.238_831_472_365,
        1.5e-2,
        "FD BS DoubleBarrier KI Call",
    );
    assert_close(
        dbl_ko.price + dbl_ki.price,
        van_dbl.price,
        2e-3,
        "FD BS DoubleBarrier KO + KI == Vanilla",
    );
}

#[test]
fn fd_black_scholes_discrete_dividend_knock_in_parity_156c70ecb() {
    // Explicitly tests QuantLib 156c70ecb's two-pass `FdmPointHistoryCondition` algorithm where
    // discrete cash dividends [(91/365, 4.0), (274/365, 5.0)] shift S -> S - D across DownIn/DownOut H = 92.0!
    let proc = FdBsProcessSpec::flat(0.05, 0.01, 0.25).unwrap();
    let divs = vec![(91.0 / 365.0, 4.0), (274.0 / 365.0, 5.0)];
    let eng = FdBlackScholesBarrierEngine::new(
        200,
        400,
        2,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
    );

    // European Call & Put: C++ 156c70ecb oracle (`BS_DIV_PARITY`)
    let eur_oracles = [
        (
            OptionType::Call,
            7.455_901_137_553,
            4.743_364_510_927,
            2.712_580_667_606,
            1.036_937_351_612,
            6.419_007_826_921,
        ),
        (
            OptionType::Put,
            12.298_555_668_370,
            0.036_677_629_330,
            12.261_916_473_529,
            11.856_295_014_720,
            0.442_299_088_139,
        ),
    ];

    for (otype, van_ref, do92_ref, di92_ref, uo125_ref, ui125_ref) in eur_oracles {
        let van = eng
            .price_vanilla(
                100.0,
                100.0,
                otype,
                1.0,
                &FdExerciseStyle::European,
                0.0,
                &divs,
                &proc,
            )
            .unwrap();
        let do92 = eng
            .price_single(&FdBsSingleBarrierSpec {
                spot: 100.0,
                strike: 100.0,
                barrier: 92.0,
                rebate: 0.0,
                rebate_timing: FdRebateTiming::RebateAtHit,
                option_type: otype,
                barrier_type: BarrierType::DownOut,
                expiry: 1.0,
                exercise: FdExerciseStyle::European,
                american_exercise_start: 0.0,
                cash_dividends: divs.clone(),
                process: proc.clone(),
            })
            .unwrap();
        let di92 = eng
            .price_single(&FdBsSingleBarrierSpec {
                spot: 100.0,
                strike: 100.0,
                barrier: 92.0,
                rebate: 0.0,
                rebate_timing: FdRebateTiming::RebateAtHit,
                option_type: otype,
                barrier_type: BarrierType::DownIn,
                expiry: 1.0,
                exercise: FdExerciseStyle::European,
                american_exercise_start: 0.0,
                cash_dividends: divs.clone(),
                process: proc.clone(),
            })
            .unwrap();
        let uo125 = eng
            .price_single(&FdBsSingleBarrierSpec {
                spot: 100.0,
                strike: 100.0,
                barrier: 125.0,
                rebate: 0.0,
                rebate_timing: FdRebateTiming::RebateAtHit,
                option_type: otype,
                barrier_type: BarrierType::UpOut,
                expiry: 1.0,
                exercise: FdExerciseStyle::European,
                american_exercise_start: 0.0,
                cash_dividends: divs.clone(),
                process: proc.clone(),
            })
            .unwrap();
        let ui125 = eng
            .price_single(&FdBsSingleBarrierSpec {
                spot: 100.0,
                strike: 100.0,
                barrier: 125.0,
                rebate: 0.0,
                rebate_timing: FdRebateTiming::RebateAtHit,
                option_type: otype,
                barrier_type: BarrierType::UpIn,
                expiry: 1.0,
                exercise: FdExerciseStyle::European,
                american_exercise_start: 0.0,
                cash_dividends: divs.clone(),
                process: proc.clone(),
            })
            .unwrap();

        assert_close(van.price, van_ref, 2e-2, "BS div vanilla vs C++ 156c70ecb");
        assert_close(
            do92.price,
            do92_ref,
            2.5e-2,
            "BS div DownOut(92) vs C++ 156c70ecb",
        );
        assert_close(
            di92.price,
            di92_ref,
            2.5e-2,
            "BS div DownIn(92) vs C++ 156c70ecb",
        );
        assert_close(
            uo125.price,
            uo125_ref,
            3e-2,
            "BS div UpOut(125) vs C++ 156c70ecb",
        );
        assert_close(
            ui125.price,
            ui125_ref,
            3e-2,
            "BS div UpIn(125) vs C++ 156c70ecb",
        );

        // Crucial 156c70ecb invariant: KnockIn + KnockOut == Vanilla across discrete cash dividends!
        assert_close(
            do92.price + di92.price,
            van.price,
            6e-3,
            &format!("DownIn + DownOut == Vanilla across dividend jump ({otype:?})"),
        );
        assert_close(
            uo125.price + ui125.price,
            van.price,
            6e-3,
            &format!("UpIn + UpOut == Vanilla across dividend jump ({otype:?})"),
        );
    }

    // American discrete-dividend DownIn (`BS_AMER_DIV` in C++ 156c70ecb):
    // Call amDI92 = 3.027331615939, Put amDI92 = 12.674412395665
    let am_di_call = eng
        .price_single(&FdBsSingleBarrierSpec {
            spot: 100.0,
            strike: 100.0,
            barrier: 92.0,
            rebate: 0.0,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: OptionType::Call,
            barrier_type: BarrierType::DownIn,
            expiry: 1.0,
            exercise: FdExerciseStyle::American,
            american_exercise_start: 0.0,
            cash_dividends: divs.clone(),
            process: proc.clone(),
        })
        .unwrap();
    let am_di_put = eng
        .price_single(&FdBsSingleBarrierSpec {
            spot: 100.0,
            strike: 100.0,
            barrier: 92.0,
            rebate: 0.0,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: OptionType::Put,
            barrier_type: BarrierType::DownIn,
            expiry: 1.0,
            exercise: FdExerciseStyle::American,
            american_exercise_start: 0.0,
            cash_dividends: divs,
            process: proc,
        })
        .unwrap();
    assert_close(
        am_di_call.price,
        3.027_331_615_939,
        3e-2,
        "American discrete-div DownIn Call vs C++ 156c70ecb",
    );
    assert_close(
        am_di_put.price,
        12.674_412_395_665,
        3e-2,
        "American discrete-div DownIn Put vs C++ 156c70ecb",
    );
}

#[test]
fn fd_dated_process_keeps_leap_day_carry_and_variance_increments() {
    let start = Date::from_ymd(2024, 2, 28).unwrap();
    let end = start.add_days(2);
    let market = DatedEquityMarket {
        risk_free: EquityDiscountCurve::new(
            start.add_days(-2),
            DayCounter::Act360,
            vec![(start, 0.9), (end, 0.9 * 0.81)],
        )
        .unwrap(),
        carry: EquityDiscountCurve::new(start, DayCounter::Act365NoLeap, vec![(end, 0.81)])
            .unwrap(),
        variance: EquityVarianceCurve::new(start, DayCounter::Act365NoLeap, vec![(end, 0.04)])
            .unwrap(),
    };
    let (process, expiry) = FdBsProcessSpec::from_dated_market(&market, start, end).unwrap();
    let leap_day = 1. / 365.;
    assert_close(process.discount_r(leap_day), 0.9, 1e-14, "risk-free clock");
    assert_eq!(process.discount_q(leap_day), 1.);
    assert_eq!(process.forward_variance_rate(0., leap_day), 0.);
    assert_close(
        process.forward_variance_rate(leap_day, expiry),
        0.04 * 365.,
        1e-13,
        "variance after leap day",
    );
    assert_eq!(process.curve_knots, [leap_day]);
}

#[test]
fn fd_black_scholes_dated_term_structure_and_dupire_local_vol() {
    // Matches C++ 156c70ecb piecewise time-dependent UpOut Put (`PERT_TD_FD_REF = 8.710796079820`):
    let d0 = Date::from_ymd(2025, 5, 15).unwrap();
    let d_mid = d0.add_days(182);
    let d_end = d0.add_days(365);
    let dc = DayCounter::Act365Fixed;
    let t_mid = 182.0 / 365.0;
    let t_rem = 183.0 / 365.0;

    let rf = EquityDiscountCurve::from_log_discounts(
        d0,
        dc.clone(),
        vec![
            (d_mid, -0.04 * t_mid),
            (d_end, -0.04 * t_mid - 0.06 * t_rem),
        ],
    )
    .unwrap();
    let q = EquityDiscountCurve::from_log_discounts(
        d0,
        dc.clone(),
        vec![
            (d_mid, -0.01 * t_mid),
            (d_end, -0.01 * t_mid - 0.03 * t_rem),
        ],
    )
    .unwrap();
    let v_mid = 0.18 * 0.18 * t_mid;
    let v_end = v_mid + 0.24 * 0.24 * t_rem;
    let var = EquityVarianceCurve::new(d0, dc, vec![(d_mid, v_mid), (d_end, v_end)]).unwrap();
    let market = DatedEquityMarket {
        risk_free: rf,
        carry: q,
        variance: var,
    };

    let (proc_td, expiry) = FdBsProcessSpec::from_dated_market(&market, d0, d_end).unwrap();
    assert_close(expiry, 1.0, 1e-12, "ACT/365F 1Y expiry");
    assert_eq!(proc_td.curve_knots, [t_mid]);

    let eng = FdBlackScholesBarrierEngine::new(
        300,
        600,
        2,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
    );
    let td_put = eng
        .price_single(&FdBsSingleBarrierSpec {
            spot: 100.0,
            strike: 105.0,
            barrier: 120.0,
            rebate: 0.0,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: OptionType::Put,
            barrier_type: BarrierType::UpOut,
            expiry,
            exercise: FdExerciseStyle::European,
            american_exercise_start: 0.0,
            cash_dividends: vec![],
            process: proc_td,
        })
        .unwrap();
    assert_close(
        td_put.price,
        8.710_796_079_820,
        1.5e-2,
        "Dated term-structure FD barrier vs C++ 156c70ecb",
    );

    // Dupire local-volatility callback + illegal_local_vol_overwrite guard:
    let proc_lv = FdBsProcessSpec::flat(0.05, 0.01, 0.25)
        .unwrap()
        .with_local_vol(
            Arc::new(|_t, s| if s > 200.0 { f64::NAN } else { 0.25 }),
            Some(0.25),
        );
    let lv_do = eng
        .price_single(&FdBsSingleBarrierSpec {
            spot: 100.0,
            strike: 100.0,
            barrier: 85.0,
            rebate: 3.0,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: OptionType::Call,
            barrier_type: BarrierType::DownOut,
            expiry: 1.0,
            exercise: FdExerciseStyle::European,
            american_exercise_start: 0.0,
            cash_dividends: vec![],
            process: proc_lv,
        })
        .unwrap();
    assert_close(
        lv_do.price,
        11.960_081_288_354,
        2.5e-2,
        "Local-vol overwrite matches constant BS",
    );
}

#[test]
fn fd_heston_barrier_double_barrier_and_rebate_match_quantlib_156c70ecb() {
    let heston = HestonParams {
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        sigma_v: 0.30,
        rho: -0.70,
    };
    let model = FdHestonModelSpec::new(heston, 0.05, 0.02);
    let eng = FdHestonBarrierEngine::new(100, 200, 50, 2, AdiScheme::HundsdorferVerwer);
    let dbl_eng = FdHestonDoubleBarrierEngine::new(100, 200, 50, 2, AdiScheme::HundsdorferVerwer);
    let reb_eng = FdHestonRebateEngine {
        nt: 100,
        nx: 200,
        nv: 50,
        damping_steps: 2,
        scheme: AdiScheme::HundsdorferVerwer,
        mode: FdRebatePayoffMode::QuantLibParityHelper,
    };

    // QuantLib 156c70ecb `HESTON_BAR` holdouts:
    let van = eng
        .price_vanilla(100.0, 100.0, OptionType::Call, 1.0, &[], &model)
        .unwrap();
    assert_close(
        van.price,
        9.059_506_894_704,
        2e-2,
        "FdHestonBarrierEngine vanilla",
    );

    let spec_do = FdHestonSingleBarrierSpec {
        spot: 100.0,
        strike: 100.0,
        barrier: 80.0,
        rebate: 3.0,
        rebate_timing: FdRebateTiming::RebateAtHit,
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownOut,
        expiry: 1.0,
        cash_dividends: vec![],
        model: model.clone(),
    };
    let h_do = eng.price(&spec_do).unwrap();
    assert_close(
        h_do.price,
        9.663_512_291_338,
        3e-2,
        "FdHestonBarrierEngine DownOut Call",
    );

    let h_reb = reb_eng.price(&spec_do).unwrap();
    assert_close(
        h_reb.price,
        2.873_770_809_818,
        1.5e-2,
        "FdHestonRebateEngine helper",
    );

    let h_di = eng
        .price(&FdHestonSingleBarrierSpec {
            barrier_type: BarrierType::DownIn,
            ..spec_do.clone()
        })
        .unwrap();
    assert_close(
        h_di.price,
        2.270_247_558_092,
        3e-2,
        "FdHestonBarrierEngine DownIn Call",
    );

    // C++ 156c70ecb converged continuum UpOut Call (`tg=800 -> 5.4279`, Richardson limit `5.4202`):
    let h_uo = eng
        .price(&FdHestonSingleBarrierSpec {
            barrier: 130.0,
            rebate: 2.0,
            barrier_type: BarrierType::UpOut,
            ..spec_do.clone()
        })
        .unwrap();
    assert_close(
        h_uo.price,
        5.420_194_564_6,
        1.5e-2,
        "FdHestonBarrierEngine UpOut Call vs converged C++ 156c70ecb",
    );

    let h_ui_put = eng
        .price(&FdHestonSingleBarrierSpec {
            barrier: 130.0,
            rebate: 2.0,
            option_type: OptionType::Put,
            barrier_type: BarrierType::UpIn,
            ..spec_do
        })
        .unwrap();
    assert_close(
        h_ui_put.price,
        1.670_576_420_680,
        3e-2,
        "FdHestonBarrierEngine UpIn Put",
    );

    // Double barrier KO & KI:
    let dbl_ko = dbl_eng
        .price(&ql_pde::FdHestonDoubleBarrierSpec {
            spot: 100.0,
            strike: 100.0,
            barrier_lo: 80.0,
            barrier_hi: 130.0,
            rebate: 0.0,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: OptionType::Call,
            barrier_type: FdDoubleBarrierType::KnockOut,
            expiry: 1.0,
            cash_dividends: vec![],
            model: model.clone(),
        })
        .unwrap();
    let dbl_ki = dbl_eng
        .price(&ql_pde::FdHestonDoubleBarrierSpec {
            spot: 100.0,
            strike: 100.0,
            barrier_lo: 80.0,
            barrier_hi: 130.0,
            rebate: 0.0,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: OptionType::Call,
            barrier_type: FdDoubleBarrierType::KnockIn,
            expiry: 1.0,
            cash_dividends: vec![],
            model: model.clone(),
        })
        .unwrap();
    // C++ 156c70ecb converged continuum DoubleBarrier KO & KI (`tg=800 -> 5.0092`, Richardson limit `5.0016` & `4.0579`):
    assert_close(
        dbl_ko.price,
        5.001_589_694_5,
        1.5e-2,
        "FdHestonDoubleBarrier KO vs converged C++ 156c70ecb",
    );
    assert_close(
        dbl_ki.price,
        4.057_917_200_2,
        1.5e-2,
        "FdHestonDoubleBarrier KI vs converged C++ 156c70ecb",
    );
    assert_close(
        dbl_ko.price + dbl_ki.price,
        van.price,
        1e-9,
        "FdHestonDoubleBarrier exact KO + KI == Vanilla",
    );

    // Bates zero-jump acceptance vs non-zero jump rejection, plus constant leverage L(t, S) = 1.25 invariance:
    let bates_zero = BatesParams {
        heston,
        lambda: 0.0,
        mu_j: -0.05,
        sigma_j: 0.10,
    };
    assert!(FdHestonModelSpec::from_bates_zero_jump(&bates_zero, 0.05, 0.02).is_ok());
    let bates_nonzero = BatesParams {
        lambda: 0.2,
        ..bates_zero
    };
    assert!(matches!(
        FdHestonModelSpec::from_bates_zero_jump(&bates_nonzero, 0.05, 0.02),
        Err(PdeError::InvalidParameters(_))
    ));

    let c = 1.25_f64;
    let model_lev =
        FdHestonModelSpec::new(heston, 0.05, 0.02).with_leverage(Arc::new(move |_t, _s| c), 1.0);
    let model_scaled = FdHestonModelSpec::new(
        HestonParams {
            v0: heston.v0 * c * c,
            kappa: heston.kappa,
            theta: heston.theta * c * c,
            sigma_v: heston.sigma_v * c,
            rho: heston.rho,
        },
        0.05,
        0.02,
    );
    let p_lev = eng
        .price(&FdHestonSingleBarrierSpec {
            spot: 100.0,
            strike: 100.0,
            barrier: 80.0,
            rebate: 0.0,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: OptionType::Call,
            barrier_type: BarrierType::DownOut,
            expiry: 1.0,
            cash_dividends: vec![],
            model: model_lev,
        })
        .unwrap();
    let p_scaled = eng
        .price(&FdHestonSingleBarrierSpec {
            spot: 100.0,
            strike: 100.0,
            barrier: 80.0,
            rebate: 0.0,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: OptionType::Call,
            barrier_type: BarrierType::DownOut,
            expiry: 1.0,
            cash_dividends: vec![],
            model: model_scaled,
        })
        .unwrap();
    assert_close(
        p_lev.price,
        p_scaled.price,
        1.5e-2,
        "Heston constant leverage L=1.25 matches rescaled variance process",
    );
}

#[test]
fn fd_black_scholes_asian_matches_quantlib_156c70ecb_and_vecer() {
    let proc = FdBsProcessSpec::flat(0.06, 0.02, 0.25).unwrap();
    let mut fix_times: Vec<f64> = (1..=11).map(|k| (k * 30) as f64 / 365.0).collect();
    fix_times.push(1.0);

    let eng = FdBlackScholesAsianEngine::new(
        120,
        150,
        80,
        2,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
    );

    // QuantLib 156c70ecb `FD_ASIAN` holdouts:
    // call = 6.884281121283, callDelta = 0.559360697430, put = 4.833742715904, seasonedCall = 6.263709190616
    let call_spec = FdBsDiscreteAsianSpec {
        spot: 100.0,
        strike_type: AsianStrikeType::AveragePrice { strike: 100.0 },
        option_type: OptionType::Call,
        expiry: 1.0,
        fixing_times: fix_times.clone(),
        running_accumulator: 0.0,
        past_fixings: 0,
        cash_dividends: vec![],
        exercise: FdExerciseStyle::European,
        process: proc.clone(),
    };
    let call_res = eng.price(&call_spec).unwrap();
    assert_close(
        call_res.price,
        6.884_281_121_283,
        2e-2,
        "FdBlackScholesAsianEngine Call",
    );
    assert_close(
        call_res.delta,
        0.559_360_697_430,
        5e-3,
        "FdBlackScholesAsianEngine Call delta",
    );

    // Cross-check against 1D Večer Asian PDE on identical discrete fixings:
    let vecer = price_vecer_asian(&VecerAsianSpec {
        spot: 100.0,
        rate: 0.06,
        div: 0.02,
        sigma: 0.25,
        expiry: 1.0,
        is_call: true,
        strike_type: AsianStrikeType::AveragePrice { strike: 100.0 },
        averaging: AsianAveragingSchedule::Discrete {
            fixing_times: fix_times.clone(),
            running_accumulator: 0.0,
            past_fixings: 0,
        },
        exercise: FdExerciseStyle::European,
        scheme: Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
        nz: 401,
        nt: 200,
    })
    .unwrap();
    assert_close(
        call_res.price,
        vecer.price,
        2e-2,
        "2D FdBlackScholesAsianEngine vs 1D Vecer",
    );

    let put_res = eng
        .price(&FdBsDiscreteAsianSpec {
            option_type: OptionType::Put,
            ..call_spec.clone()
        })
        .unwrap();
    assert_close(
        put_res.price,
        4.833_742_715_904,
        2e-2,
        "FdBlackScholesAsianEngine Put",
    );

    let seasoned = eng
        .price(&FdBsDiscreteAsianSpec {
            running_accumulator: 210.0,
            past_fixings: 2,
            ..call_spec.clone()
        })
        .unwrap();
    assert_close(
        seasoned.price,
        6.263_709_190_616,
        2e-2,
        "FdBlackScholesAsianEngine seasoned Call",
    );

    // Discrete cash dividend lowers Call value and raises Put value; American Put >= European Put:
    let div_call = eng
        .price(&FdBsDiscreteAsianSpec {
            cash_dividends: vec![(0.5, 3.0)],
            ..call_spec.clone()
        })
        .unwrap();
    let div_put = eng
        .price(&FdBsDiscreteAsianSpec {
            option_type: OptionType::Put,
            cash_dividends: vec![(0.5, 3.0)],
            ..call_spec.clone()
        })
        .unwrap();
    assert!(div_call.price < call_res.price - 0.5);
    assert!(div_put.price > put_res.price + 0.5);

    let amer_put = eng
        .price(&FdBsDiscreteAsianSpec {
            option_type: OptionType::Put,
            exercise: FdExerciseStyle::American,
            ..call_spec.clone()
        })
        .unwrap();
    assert!(amer_put.price > put_res.price);

    // Average-strike discrete Asian option vs 1D Večer:
    let avg_strike_2d = eng
        .price(&FdBsDiscreteAsianSpec {
            strike_type: AsianStrikeType::AverageStrike {
                strike_gearing: 1.0,
            },
            ..call_spec
        })
        .unwrap();
    let avg_strike_vecer = price_vecer_asian(&VecerAsianSpec {
        spot: 100.0,
        rate: 0.06,
        div: 0.02,
        sigma: 0.25,
        expiry: 1.0,
        is_call: true,
        strike_type: AsianStrikeType::AverageStrike {
            strike_gearing: 1.0,
        },
        averaging: AsianAveragingSchedule::Discrete {
            fixing_times: fix_times,
            running_accumulator: 0.0,
            past_fixings: 0,
        },
        exercise: FdExerciseStyle::European,
        scheme: Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
        nz: 401,
        nt: 200,
    })
    .unwrap();
    assert_close(
        avg_strike_2d.price,
        avg_strike_vecer.price,
        2.5e-2,
        "FdBlackScholesAsianEngine AverageStrike vs Vecer",
    );
}

#[test]
fn fd_ndim_black_scholes_vanilla_engine_matches_quantlib_156c70ecb_and_rainbows() {
    // 1) 2D European & American Spread Call vs C++ 156c70ecb (`8.280444024711`, `8.357848450778`):
    let eng_2d = FdNdimBlackScholesVanillaEngine::with_auto_grid(51, 60, 2, AdiScheme::Douglas);
    let spec_2d_eur = FdNdimBlackScholesSpec {
        processes: vec![
            FdNdimAssetProcess {
                spot: 100.0,
                div_yield: 0.02,
                vol: 0.20,
            },
            FdNdimAssetProcess {
                spot: 95.0,
                div_yield: 0.01,
                vol: 0.25,
            },
        ],
        correlation: vec![vec![1.0, 0.50], vec![0.50, 1.0]],
        rate: 0.05,
        expiry: 1.0,
        payoff: FdNdimPayoff::Spread {
            strike: 5.0,
            option_type: OptionType::Call,
        },
        exercise: FdExerciseStyle::European,
    };
    let res_2d_eur = eng_2d.price(&spec_2d_eur).unwrap();
    assert_close(
        res_2d_eur.price,
        8.280_444_024_711,
        1.5e-2,
        "FdNdim 2D European Spread Call vs C++ 156c70ecb",
    );

    // Check PCA spot deltas against central finite differences:
    let h = 1e-2;
    let mut sp_up = spec_2d_eur.clone();
    sp_up.processes[0].spot += h;
    let mut sp_dn = spec_2d_eur.clone();
    sp_dn.processes[0].spot -= h;
    let fd_d0 =
        (eng_2d.price(&sp_up).unwrap().price - eng_2d.price(&sp_dn).unwrap().price) / (2.0 * h);
    assert_close(
        res_2d_eur.deltas[0],
        fd_d0,
        5e-3,
        "FdNdim PCA delta_0 vs FD",
    );

    let res_2d_am = eng_2d
        .price(&FdNdimBlackScholesSpec {
            exercise: FdExerciseStyle::American,
            ..spec_2d_eur.clone()
        })
        .unwrap();
    assert_close(
        res_2d_am.price,
        8.357_848_450_778,
        1.5e-2,
        "FdNdim 2D American Spread Call vs C++ 156c70ecb",
    );
    assert!(res_2d_am.price > res_2d_eur.price);

    // 2) 3D European & American Weighted Basket Put vs C++ 156c70ecb (`5.247368563267`, `5.582435170538`):
    let eng_3d = FdNdimBlackScholesVanillaEngine::with_auto_grid(21, 40, 1, AdiScheme::Douglas);
    let spec_3d_eur = FdNdimBlackScholesSpec {
        processes: vec![
            FdNdimAssetProcess {
                spot: 100.0,
                div_yield: 0.02,
                vol: 0.20,
            },
            FdNdimAssetProcess {
                spot: 95.0,
                div_yield: 0.01,
                vol: 0.25,
            },
            FdNdimAssetProcess {
                spot: 105.0,
                div_yield: 0.03,
                vol: 0.18,
            },
        ],
        correlation: vec![
            vec![1.0, 0.50, 0.30],
            vec![0.50, 1.0, 0.40],
            vec![0.30, 0.40, 1.0],
        ],
        rate: 0.05,
        expiry: 1.0,
        payoff: FdNdimPayoff::WeightedBasket {
            weights: vec![0.40, 0.35, 0.25],
            strike: 100.0,
            option_type: OptionType::Put,
        },
        exercise: FdExerciseStyle::European,
    };
    let res_3d_eur = eng_3d.price(&spec_3d_eur).unwrap();
    assert_close(
        res_3d_eur.price,
        5.247_368_563_267,
        1.5e-2,
        "FdNdim 3D European Basket Put vs C++ 156c70ecb",
    );

    let res_3d_am = eng_3d
        .price(&FdNdimBlackScholesSpec {
            exercise: FdExerciseStyle::American,
            ..spec_3d_eur
        })
        .unwrap();
    assert_close(
        res_3d_am.price,
        5.582_435_170_538,
        1.5e-2,
        "FdNdim 3D American Basket Put vs C++ 156c70ecb",
    );

    // 3) 2D MinBasket & MaxBasket vs analytic Stulz rainbow formulas + Hundsdorfer-Verwer ADI:
    let eng_hv = FdNdimBlackScholesVanillaEngine::with_grids(
        vec![61, 51],
        60,
        2,
        AdiScheme::HundsdorferVerwer,
    );
    let min_fd = eng_hv
        .price(&FdNdimBlackScholesSpec {
            payoff: FdNdimPayoff::MinBasket {
                strike: 95.0,
                option_type: OptionType::Call,
            },
            ..spec_2d_eur.clone()
        })
        .unwrap();
    let min_ana = analytic_2d_min_rainbow(
        100.0, 95.0, 95.0, 0.05, 0.02, 0.01, 0.20, 0.25, 0.50, 1.0, true,
    )
    .unwrap();
    assert_close(
        min_fd.price,
        min_ana,
        2.5e-2,
        "FdNdim MinBasket vs Stulz analytic",
    );

    let max_fd = eng_hv
        .price(&FdNdimBlackScholesSpec {
            payoff: FdNdimPayoff::MaxBasket {
                strike: 100.0,
                option_type: OptionType::Call,
            },
            ..spec_2d_eur.clone()
        })
        .unwrap();
    let max_ana = analytic_2d_max_rainbow(
        100.0, 95.0, 100.0, 0.05, 0.02, 0.01, 0.20, 0.25, 0.50, 1.0, true,
    )
    .unwrap();
    assert_close(
        max_fd.price,
        max_ana,
        2.5e-2,
        "FdNdim MaxBasket vs Stulz analytic",
    );

    // 4) Degenerate rank-1 correlation (rho = 1.0) collapses 2nd PCA factor to 1 node cleanly,
    // while non-PSD 3x3 correlation is rejected with PdeError::NonPsdCorrelation:
    let rank1 = eng_2d
        .price(&FdNdimBlackScholesSpec {
            correlation: vec![vec![1.0, 1.0], vec![1.0, 1.0]],
            ..spec_2d_eur
        })
        .unwrap();
    assert_eq!(rank1.grid_dims[1], 1);
    assert!(rank1.price.is_finite() && rank1.price > 0.0);

    let bad_3d = FdNdimBlackScholesSpec {
        processes: vec![
            FdNdimAssetProcess {
                spot: 100.0,
                div_yield: 0.0,
                vol: 0.2,
            };
            3
        ],
        correlation: vec![
            vec![1.0, 0.9, 0.9],
            vec![0.9, 1.0, -0.9],
            vec![0.9, -0.9, 1.0],
        ],
        rate: 0.05,
        expiry: 1.0,
        payoff: FdNdimPayoff::MinBasket {
            strike: 100.0,
            option_type: OptionType::Call,
        },
        exercise: FdExerciseStyle::European,
    };
    assert!(matches!(
        eng_3d.price(&bad_3d),
        Err(PdeError::NonPsdCorrelation)
    ));
}

#[test]
fn fd_barrier_american_ko_dividend_breach_and_trbdf2_ki_dividend_regressions() {
    let proc = FdBsProcessSpec::flat(0.05, 0.01, 0.20).unwrap();
    let eng_cn = FdBlackScholesBarrierEngine::new(
        200,
        400,
        2,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
    );
    let eng_tr = FdBlackScholesBarrierEngine::new(200, 400, 2, Fd1dScheme::TrBdf2);

    // 1a) European Down-and-Out Put knocked out by an immediate discrete dividend (`93 - 5 = 88 <= 90`):
    // Boundary intrinsic `(100 - 90)^+ = 10` must NOT leak across `apply_dividend_1d`; value is pure rebate `2.0`!
    let eur_div_breach = eng_cn
        .price_single(&FdBsSingleBarrierSpec {
            spot: 93.0,
            strike: 100.0,
            barrier: 90.0,
            rebate: 2.0,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: OptionType::Put,
            barrier_type: BarrierType::DownOut,
            expiry: 1e-4,
            exercise: FdExerciseStyle::European,
            american_exercise_start: 0.0,
            cash_dividends: vec![(5e-5, 5.0)],
            process: proc.clone(),
        })
        .unwrap();
    assert_close(
        eur_div_breach.price,
        2.0,
        5e-3,
        "European KO dividend breach settles to pure rebate",
    );

    // 1b) American Down-and-Out Put (`S=93, K=100, B=90, rebate=0`) across immediate dividend `D=5`:
    // Holding across the dividend knocks out to `0.0` (NOT boundary intrinsic `10.0`), so optimal value
    // is cum-dividend immediate exercise `100 - 93 = 7.0` at both tiny `T > 0` and `T == 0`!
    for (exp_t, div_t) in [(1e-4, 5e-5), (1e-4, 1e-4), (0.0, 0.0)] {
        let am_put_ko = eng_cn
            .price_single(&FdBsSingleBarrierSpec {
                spot: 93.0,
                strike: 100.0,
                barrier: 90.0,
                rebate: 0.0,
                rebate_timing: FdRebateTiming::RebateAtHit,
                option_type: OptionType::Put,
                barrier_type: BarrierType::DownOut,
                expiry: exp_t,
                exercise: FdExerciseStyle::American,
                american_exercise_start: 0.0,
                cash_dividends: vec![(div_t, 5.0)],
                process: proc.clone(),
            })
            .unwrap();
        assert_close(
            am_put_ko.price,
            7.0,
            2e-2,
            &format!(
                "American KO Put cum-div exercise without boundary leak (T={exp_t}, td={div_t})"
            ),
        );
    }

    // 1c) American Down-and-Out Call (`S=95, K=80, B=90, rebate=0`) with maturity dividend `(T, 10)`:
    // Exercising cum-dividend just before the maturity dividend drops spot to `85 <= 90` yields `>= 15.0`.
    for exp_t in [0.5, 0.0] {
        let am_call_ko = eng_cn
            .price_single(&FdBsSingleBarrierSpec {
                spot: 95.0,
                strike: 80.0,
                barrier: 90.0,
                rebate: 0.0,
                rebate_timing: FdRebateTiming::RebateAtHit,
                option_type: OptionType::Call,
                barrier_type: BarrierType::DownOut,
                expiry: exp_t,
                exercise: FdExerciseStyle::American,
                american_exercise_start: 0.0,
                cash_dividends: vec![(exp_t, 10.0)],
                process: proc.clone(),
            })
            .unwrap();
        assert!(
            am_call_ko.price >= 15.0 - 1e-10,
            "American KO Call cum-div exercise at maturity dividend (T={exp_t}): got {}",
            am_call_ko.price
        );
    }

    // 2) `TrBdf2` Knock-In + Knock-Out == Vanilla across discrete cash dividends (no Stage-1 jump interpolation):
    let proc_25 = FdBsProcessSpec::flat(0.05, 0.01, 0.25).unwrap();
    let divs = vec![(91.0 / 365.0, 4.0), (274.0 / 365.0, 5.0)];
    for otype in [OptionType::Call, OptionType::Put] {
        let van_tr = eng_tr
            .price_vanilla(
                100.0,
                100.0,
                otype,
                1.0,
                &FdExerciseStyle::European,
                0.0,
                &divs,
                &proc_25,
            )
            .unwrap();
        let do_tr = eng_tr
            .price_single(&FdBsSingleBarrierSpec {
                spot: 100.0,
                strike: 100.0,
                barrier: 92.0,
                rebate: 0.0,
                rebate_timing: FdRebateTiming::RebateAtHit,
                option_type: otype,
                barrier_type: BarrierType::DownOut,
                expiry: 1.0,
                exercise: FdExerciseStyle::European,
                american_exercise_start: 0.0,
                cash_dividends: divs.clone(),
                process: proc_25.clone(),
            })
            .unwrap();
        let di_tr = eng_tr
            .price_single(&FdBsSingleBarrierSpec {
                spot: 100.0,
                strike: 100.0,
                barrier: 92.0,
                rebate: 0.0,
                rebate_timing: FdRebateTiming::RebateAtHit,
                option_type: otype,
                barrier_type: BarrierType::DownIn,
                expiry: 1.0,
                exercise: FdExerciseStyle::European,
                american_exercise_start: 0.0,
                cash_dividends: divs.clone(),
                process: proc_25.clone(),
            })
            .unwrap();
        let di_cn = eng_cn
            .price_single(&FdBsSingleBarrierSpec {
                spot: 100.0,
                strike: 100.0,
                barrier: 92.0,
                rebate: 0.0,
                rebate_timing: FdRebateTiming::RebateAtHit,
                option_type: otype,
                barrier_type: BarrierType::DownIn,
                expiry: 1.0,
                exercise: FdExerciseStyle::European,
                american_exercise_start: 0.0,
                cash_dividends: divs.clone(),
                process: proc_25.clone(),
            })
            .unwrap();
        assert_close(
            do_tr.price + di_tr.price,
            van_tr.price,
            6e-3,
            &format!("TrBdf2 DownIn + DownOut == Vanilla across dividends ({otype:?})"),
        );
        assert_close(
            di_tr.price,
            di_cn.price,
            5e-3,
            &format!("TrBdf2 vs CN DownIn across dividends ({otype:?})"),
        );
    }
}

#[test]
fn fd_ndim_rank_deficient_deltas_psd_and_asian_pre_jump_lv_regressions() {
    // 1) Non-PSD correlation rejected even when an asset has `vol == 0.0` or `expiry == 0.0`:
    let eng_3d = FdNdimBlackScholesVanillaEngine::with_auto_grid(15, 25, 1, AdiScheme::Douglas);
    let non_psd_zero_vol = FdNdimBlackScholesSpec {
        processes: vec![
            FdNdimAssetProcess {
                spot: 100.0,
                div_yield: 0.0,
                vol: 0.20,
            },
            FdNdimAssetProcess {
                spot: 100.0,
                div_yield: 0.0,
                vol: 0.20,
            },
            FdNdimAssetProcess {
                spot: 100.0,
                div_yield: 0.0,
                vol: 0.0,
            },
        ],
        correlation: vec![
            vec![1.0, 0.9, 0.9],
            vec![0.9, 1.0, -0.9],
            vec![0.9, -0.9, 1.0],
        ],
        rate: 0.05,
        expiry: 1.0,
        payoff: FdNdimPayoff::MinBasket {
            strike: 95.0,
            option_type: OptionType::Call,
        },
        exercise: FdExerciseStyle::European,
    };
    assert_eq!(
        eng_3d.price(&non_psd_zero_vol),
        Err(PdeError::NonPsdCorrelation)
    );
    let mut valid = non_psd_zero_vol.clone();
    valid.correlation = vec![
        vec![1.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.0, 0.0, 1.0],
    ];
    let huge = FdNdimBlackScholesVanillaEngine::with_grids(
        vec![usize::MAX, 4, 4],
        20,
        1,
        AdiScheme::Douglas,
    );
    assert_eq!(huge.price(&valid), Err(PdeError::InvalidGrid));
    for (i, j) in [(0, 0), (0, 1), (1, 0)] {
        let mut bad = valid.clone();
        bad.expiry = 0.0;
        bad.correlation[i][j] = f64::NAN;
        assert_eq!(eng_3d.price(&bad), Err(PdeError::NonPsdCorrelation));
    }
    assert_eq!(
        eng_3d.price(&FdNdimBlackScholesSpec {
            expiry: 0.0,
            ..non_psd_zero_vol
        }),
        Err(PdeError::NonPsdCorrelation)
    );

    // 2) Rank-deficient PCA deltas (`grid_dims[1] == 1`) match spot finite differences for `rho = ±1` and `vol = 0`:
    let eng_2d = FdNdimBlackScholesVanillaEngine::with_auto_grid(101, 60, 2, AdiScheme::Douglas);
    for (rho, v1) in [(1.0, 0.20), (-1.0, 0.25), (0.60, 0.0)] {
        let spec = FdNdimBlackScholesSpec {
            processes: vec![
                FdNdimAssetProcess {
                    spot: 105.0,
                    div_yield: 0.02,
                    vol: 0.20,
                },
                FdNdimAssetProcess {
                    spot: 95.0,
                    div_yield: 0.01,
                    vol: v1,
                },
            ],
            correlation: vec![vec![1.0, rho], vec![rho, 1.0]],
            rate: 0.05,
            expiry: 1.0,
            payoff: FdNdimPayoff::Spread {
                strike: 5.0,
                option_type: OptionType::Call,
            },
            exercise: FdExerciseStyle::American,
        };
        let res = eng_2d.price(&spec).unwrap();
        assert_eq!(res.grid_dims[1], 1);
        let h = 1e-2;
        for m in 0..2 {
            let mut up = spec.clone();
            up.processes[m].spot += h;
            let mut dn = spec.clone();
            dn.processes[m].spot -= h;
            let fd_delta =
                (eng_2d.price(&up).unwrap().price - eng_2d.price(&dn).unwrap().price) / (2.0 * h);
            assert_close(
                res.deltas[m],
                fd_delta,
                5e-3,
                &format!("Rank-deficient FdNdim delta[{m}] (rho={rho}, v1={v1})"),
            );
        }
    }

    // 3) `FdBlackScholesAsianEngine` honors `illegal_local_vol_overwrite` and pre-jump American exercise:
    let asian_eng = FdBlackScholesAsianEngine::new(
        100,
        120,
        61,
        2,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
    );
    let fix_times = vec![0.25, 0.50, 0.75, 1.0];
    let proc_flat = FdBsProcessSpec::flat(0.05, 0.01, 0.25).unwrap();
    let proc_nan_no_ov = proc_flat.clone().with_local_vol(
        Arc::new(|_t, s| if s > 180.0 { f64::NAN } else { 0.25 }),
        None,
    );
    let proc_nan_ov = proc_flat.clone().with_local_vol(
        Arc::new(|_t, s| if s > 180.0 { f64::NAN } else { 0.25 }),
        Some(0.25),
    );
    let base_asian = FdBsDiscreteAsianSpec {
        spot: 100.0,
        strike_type: AsianStrikeType::AveragePrice { strike: 100.0 },
        option_type: OptionType::Call,
        expiry: 1.0,
        fixing_times: fix_times,
        running_accumulator: 0.0,
        past_fixings: 0,
        cash_dividends: vec![],
        exercise: FdExerciseStyle::European,
        process: proc_flat.clone(),
    };
    assert!(matches!(
        asian_eng.price(&FdBsDiscreteAsianSpec {
            process: proc_nan_no_ov,
            ..base_asian.clone()
        }),
        Err(PdeError::InvalidParameters(_))
    ));
    let ref_asian = asian_eng.price(&base_asian).unwrap();
    let ov_asian = asian_eng
        .price(&FdBsDiscreteAsianSpec {
            process: proc_nan_ov,
            ..base_asian
        })
        .unwrap();
    assert_close(
        ov_asian.price,
        ref_asian.price,
        1e-10,
        "FdBlackScholesAsianEngine illegal_local_vol_overwrite",
    );

    // Pre-jump American exercise on seasoned AveragePrice Call (`avg_init = 130`, `spot = 70`, `K = 100`):
    // Exercising before fixing at `S = 70` dilutes the average yields `>= 130 - 100 = 30.0`!
    for exp_t in [0.5, 1e-4, 0.0] {
        let am_pre = asian_eng
            .price(&FdBsDiscreteAsianSpec {
                spot: 70.0,
                strike_type: AsianStrikeType::AveragePrice { strike: 100.0 },
                option_type: OptionType::Call,
                expiry: exp_t,
                fixing_times: vec![exp_t],
                running_accumulator: 260.0,
                past_fixings: 2,
                cash_dividends: vec![],
                exercise: FdExerciseStyle::American,
                process: proc_flat.clone(),
            })
            .unwrap();
        assert!(
            am_pre.price >= 30.0 - 1e-6,
            "Seasoned American Asian Call pre-fixing exercise (T={exp_t}): got {}",
            am_pre.price
        );
    }
}

#[test]
fn fd_asian_t0_div_theta_and_heston_t0_div_expiry_zero_regressions() {
    // 1) Asian theta stays smooth and mesh-stable across a t = 0 cash dividend:
    let proc = FdBsProcessSpec::flat(0.03, 0.0, 0.20).unwrap();
    let asian_spec = FdBsDiscreteAsianSpec {
        spot: 100.0,
        strike_type: AsianStrikeType::AveragePrice { strike: 100.0 },
        option_type: OptionType::Call,
        expiry: 1.0,
        fixing_times: vec![0.5, 1.0],
        running_accumulator: 0.0,
        past_fixings: 0,
        cash_dividends: vec![(0.0, 5.0)],
        exercise: FdExerciseStyle::European,
        process: proc.clone(),
    };
    let th_100 = FdBlackScholesAsianEngine::new(
        100,
        101,
        51,
        2,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
    )
    .price(&asian_spec)
    .unwrap()
    .theta;
    let th_400 = FdBlackScholesAsianEngine::new(
        400,
        101,
        51,
        2,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
    )
    .price(&asian_spec)
    .unwrap()
    .theta;
    assert!(
        th_100.is_finite() && th_400.is_finite() && th_100 < 0.0 && th_400 < 0.0,
        "Asian t=0 div theta should be smooth negative decay: nt100={th_100}, nt400={th_400}"
    );
    assert!(
        (th_100 - th_400).abs() < 0.1,
        "Asian t=0 div theta blew up on refinement: nt100={th_100}, nt400={th_400}"
    );

    // 2) expiry == 0.0 with a t = 0 cash dividend across Heston barrier, double barrier & rebate engines:
    let heston_model = FdHestonModelSpec::new(
        ql_models::HestonParams {
            v0: 0.04,
            kappa: 1.5,
            theta: 0.04,
            sigma_v: 0.3,
            rho: -0.5,
        },
        0.05,
        0.01,
    );
    let h_eng = FdHestonBarrierEngine::new(20, 41, 15, 2, AdiScheme::HundsdorferVerwer);
    let huge = FdHestonBarrierEngine {
        nv: usize::MAX,
        ..h_eng
    };
    assert_eq!(
        huge.price_vanilla(105., 90., OptionType::Call, 1., &[], &heston_model),
        Err(PdeError::InvalidGrid)
    );
    let divs_t0 = vec![(0.0, 15.0)];
    for strike in [90.0, 85.0] {
        let van = h_eng
            .price_vanilla(
                105.0,
                strike,
                OptionType::Call,
                0.0,
                &divs_t0,
                &heston_model,
            )
            .unwrap()
            .price;
        let down_out = h_eng
            .price(&FdHestonSingleBarrierSpec {
                spot: 105.0,
                strike,
                barrier: 95.0,
                rebate: 0.0,
                rebate_timing: FdRebateTiming::RebateAtHit,
                option_type: OptionType::Call,
                barrier_type: BarrierType::DownOut,
                expiry: 0.0,
                cash_dividends: divs_t0.clone(),
                model: heston_model.clone(),
            })
            .unwrap()
            .price;
        let down_in = h_eng
            .price(&FdHestonSingleBarrierSpec {
                spot: 105.0,
                strike,
                barrier: 95.0,
                rebate: 0.0,
                rebate_timing: FdRebateTiming::RebateAtHit,
                option_type: OptionType::Call,
                barrier_type: BarrierType::DownIn,
                expiry: 0.0,
                cash_dividends: divs_t0.clone(),
                model: heston_model.clone(),
            })
            .unwrap()
            .price;
        assert_close(down_out, 0.0, 1e-12, "Heston DownOut t=0 div breach");
        assert_close(
            down_out + down_in,
            van,
            1e-12,
            "Heston KI + KO == Vanilla at expiry=0 with t=0 div",
        );
    }

    let hd_eng = FdHestonDoubleBarrierEngine::new(20, 41, 15, 2, AdiScheme::HundsdorferVerwer);
    let van_85 = h_eng
        .price_vanilla(105.0, 85.0, OptionType::Call, 0.0, &divs_t0, &heston_model)
        .unwrap()
        .price;
    let d_ko = hd_eng
        .price(&ql_pde::FdHestonDoubleBarrierSpec {
            spot: 105.0,
            strike: 85.0,
            barrier_lo: 95.0,
            barrier_hi: 130.0,
            rebate: 0.0,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: OptionType::Call,
            barrier_type: FdDoubleBarrierType::KnockOut,
            expiry: 0.0,
            cash_dividends: divs_t0.clone(),
            model: heston_model.clone(),
        })
        .unwrap()
        .price;
    let d_ki = hd_eng
        .price(&ql_pde::FdHestonDoubleBarrierSpec {
            spot: 105.0,
            strike: 85.0,
            barrier_lo: 95.0,
            barrier_hi: 130.0,
            rebate: 0.0,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: OptionType::Call,
            barrier_type: FdDoubleBarrierType::KnockIn,
            expiry: 0.0,
            cash_dividends: divs_t0.clone(),
            model: heston_model.clone(),
        })
        .unwrap()
        .price;
    assert_close(d_ko, 0.0, 1e-12, "Heston Double KO t=0 div breach");
    assert_close(
        d_ko + d_ki,
        van_85,
        1e-12,
        "Heston Double KI + KO == Vanilla at expiry=0 with t=0 div",
    );

    let bs_reb_hit = FdBlackScholesRebateEngine::new(
        20,
        41,
        2,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
        FdRebatePayoffMode::PayAtHit,
    );
    let bs_reb_nohit = FdBlackScholesRebateEngine::new(
        20,
        41,
        2,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
        FdRebatePayoffMode::PayAtExpiryIfNoHit,
    );
    let bs_reb_spec = FdBsSingleBarrierSpec {
        spot: 105.0,
        strike: 90.0,
        barrier: 95.0,
        rebate: 3.5,
        rebate_timing: FdRebateTiming::RebateAtHit,
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownOut,
        expiry: 0.0,
        exercise: FdExerciseStyle::European,
        american_exercise_start: 0.0,
        cash_dividends: divs_t0.clone(),
        process: proc,
    };
    assert_close(
        bs_reb_hit.price_single(&bs_reb_spec).unwrap().price,
        3.5,
        1e-12,
        "BS rebate PayAtHit t=0 div breach",
    );
    assert_close(
        bs_reb_nohit.price_single(&bs_reb_spec).unwrap().price,
        0.0,
        1e-12,
        "BS rebate PayAtExpiryIfNoHit t=0 div breach",
    );

    let h_reb_hit = FdHestonRebateEngine::new(
        20,
        41,
        15,
        2,
        AdiScheme::HundsdorferVerwer,
        FdRebatePayoffMode::PayAtHit,
    );
    let h_reb_nohit = FdHestonRebateEngine::new(
        20,
        41,
        15,
        2,
        AdiScheme::HundsdorferVerwer,
        FdRebatePayoffMode::PayAtExpiryIfNoHit,
    );
    let h_reb_spec = FdHestonSingleBarrierSpec {
        spot: 105.0,
        strike: 90.0,
        barrier: 95.0,
        rebate: 3.5,
        rebate_timing: FdRebateTiming::RebateAtHit,
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownOut,
        expiry: 0.0,
        cash_dividends: divs_t0,
        model: heston_model,
    };
    assert_close(
        h_reb_hit.price(&h_reb_spec).unwrap().price,
        3.5,
        1e-12,
        "Heston rebate PayAtHit t=0 div breach",
    );
    assert_close(
        h_reb_nohit.price(&h_reb_spec).unwrap().price,
        0.0,
        1e-12,
        "Heston rebate PayAtExpiryIfNoHit t=0 div breach",
    );
    for barrier in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            bs_reb_hit
                .price_single(&FdBsSingleBarrierSpec {
                    barrier,
                    ..bs_reb_spec.clone()
                })
                .is_err()
        );
        assert!(
            h_reb_hit
                .price(&FdHestonSingleBarrierSpec {
                    barrier,
                    ..h_reb_spec.clone()
                })
                .is_err()
        );
    }
}

#[test]
fn fd_barriers_t0_cash_dividend_theta_converges_on_time_refinement() {
    let proc = FdBsProcessSpec::flat(0.03, 0.01, 0.22).unwrap();
    let div_amt = 4.0;
    let divs_t0 = vec![(0.0, div_amt)];
    let spot = 104.0;
    let spot_ex = spot - div_amt;
    let strike = 100.0;
    let expiry = 1.0;

    let bs_100 = FdBlackScholesBarrierEngine::new(
        100,
        121,
        2,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
    );
    let bs_400 = FdBlackScholesBarrierEngine::new(
        400,
        121,
        2,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
    );

    // 1) BS Vanilla (European & American) with t = 0 cash dividend:
    for ex_style in [FdExerciseStyle::European, FdExerciseStyle::American] {
        let v100 = bs_100
            .price_vanilla(
                spot,
                strike,
                OptionType::Call,
                expiry,
                &ex_style,
                0.0,
                &divs_t0,
                &proc,
            )
            .unwrap();
        let v400 = bs_400
            .price_vanilla(
                spot,
                strike,
                OptionType::Call,
                expiry,
                &ex_style,
                0.0,
                &divs_t0,
                &proc,
            )
            .unwrap();
        assert!(v100.theta.is_finite() && v400.theta.is_finite());
        assert!(
            (v100.theta - v400.theta).abs() < 0.1,
            "BS vanilla ({ex_style:?}) t=0 div theta diverged: nt100={}, nt400={}",
            v100.theta,
            v400.theta
        );
        if matches!(ex_style, FdExerciseStyle::European) {
            let ref_ex = bs_400
                .price_vanilla(
                    spot_ex,
                    strike,
                    OptionType::Call,
                    expiry,
                    &ex_style,
                    0.0,
                    &[],
                    &proc,
                )
                .unwrap();
            assert_close(
                v400.theta,
                ref_ex.theta,
                0.15,
                "BS European vanilla t=0 div theta vs ex-div spot",
            );
        }
    }

    // 2) BS Single Barrier DownOut & DownIn with t = 0 cash dividend:
    for btype in [BarrierType::DownOut, BarrierType::DownIn] {
        let spec = FdBsSingleBarrierSpec {
            spot,
            strike,
            barrier: 85.0,
            rebate: 1.5,
            rebate_timing: FdRebateTiming::RebateAtExpiry,
            option_type: OptionType::Call,
            barrier_type: btype,
            expiry,
            exercise: FdExerciseStyle::European,
            american_exercise_start: 0.0,
            cash_dividends: divs_t0.clone(),
            process: proc.clone(),
        };
        let v100 = bs_100.price_single(&spec).unwrap();
        let v400 = bs_400.price_single(&spec).unwrap();
        assert!(v100.theta.is_finite() && v400.theta.is_finite());
        assert!(
            (v100.theta - v400.theta).abs() < 0.15,
            "BS {btype:?} t=0 div theta diverged: nt100={}, nt400={}",
            v100.theta,
            v400.theta
        );
        let ref_ex = bs_400
            .price_single(&FdBsSingleBarrierSpec {
                spot: spot_ex,
                cash_dividends: vec![],
                ..spec.clone()
            })
            .unwrap();
        assert_close(
            v400.theta,
            ref_ex.theta,
            0.25,
            "BS single barrier t=0 div theta vs ex-div spot",
        );
    }

    // DownIn where t = 0 dividend crosses the lower barrier (S = 91, D = 4 -> S_ex = 87 < B = 90):
    let di_cross_spec = FdBsSingleBarrierSpec {
        spot: 91.0,
        strike: 90.0,
        barrier: 90.0,
        rebate: 0.0,
        rebate_timing: FdRebateTiming::RebateAtHit,
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownIn,
        expiry,
        exercise: FdExerciseStyle::European,
        american_exercise_start: 0.0,
        cash_dividends: divs_t0.clone(),
        process: proc.clone(),
    };
    let di_c100 = bs_100.price_single(&di_cross_spec).unwrap();
    let di_c400 = bs_400.price_single(&di_cross_spec).unwrap();
    assert!(
        (di_c100.theta - di_c400.theta).abs() < 0.15,
        "BS DownIn dividend-breach t=0 theta diverged: nt100={}, nt400={}",
        di_c100.theta,
        di_c400.theta
    );

    // 3) BS Double KnockOut with t = 0 cash dividend:
    let dko_spec = FdBsDoubleBarrierSpec {
        spot,
        strike,
        barrier_lo: 80.0,
        barrier_hi: 130.0,
        rebate: 1.0,
        rebate_timing: FdRebateTiming::RebateAtExpiry,
        option_type: OptionType::Call,
        barrier_type: FdDoubleBarrierType::KnockOut,
        expiry,
        exercise: FdExerciseStyle::European,
        american_exercise_start: 0.0,
        cash_dividends: divs_t0.clone(),
        process: proc.clone(),
    };
    let dko100 = bs_100.price_double(&dko_spec).unwrap();
    let dko400 = bs_400.price_double(&dko_spec).unwrap();
    assert!(
        (dko100.theta - dko400.theta).abs() < 0.15,
        "BS DoubleKO t=0 div theta diverged: nt100={}, nt400={}",
        dko100.theta,
        dko400.theta
    );
    let dko_ref = bs_400
        .price_double(&FdBsDoubleBarrierSpec {
            spot: spot_ex,
            cash_dividends: vec![],
            ..dko_spec
        })
        .unwrap();
    assert_close(
        dko400.theta,
        dko_ref.theta,
        0.25,
        "BS DoubleKO t=0 div theta vs ex-div spot",
    );

    // 4) BS Rebate engine (PayAtHit & PayAtExpiryIfNoHit) with t = 0 cash dividend:
    for mode in [
        FdRebatePayoffMode::PayAtHit,
        FdRebatePayoffMode::PayAtExpiryIfNoHit,
    ] {
        let reb_100 = FdBlackScholesRebateEngine::new(
            100,
            121,
            2,
            Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
            mode,
        );
        let reb_400 = FdBlackScholesRebateEngine::new(
            400,
            121,
            2,
            Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
            mode,
        );
        let reb_spec = FdBsSingleBarrierSpec {
            spot,
            strike,
            barrier: 85.0,
            rebate: 5.0,
            rebate_timing: FdRebateTiming::RebateAtExpiry,
            option_type: OptionType::Call,
            barrier_type: BarrierType::DownOut,
            expiry,
            exercise: FdExerciseStyle::European,
            american_exercise_start: 0.0,
            cash_dividends: divs_t0.clone(),
            process: proc.clone(),
        };
        let r100 = reb_100.price_single(&reb_spec).unwrap();
        let r400 = reb_400.price_single(&reb_spec).unwrap();
        assert!(
            (r100.theta - r400.theta).abs() < 0.1,
            "BS Rebate ({mode:?}) t=0 div theta diverged: nt100={}, nt400={}",
            r100.theta,
            r400.theta
        );
    }

    // 5) Heston 2D Vanilla, DownOut, DownIn, DoubleKO & Rebate with t = 0 cash dividend:
    let heston_model = FdHestonModelSpec::new(
        ql_models::HestonParams {
            v0: 0.04,
            kappa: 1.5,
            theta: 0.04,
            sigma_v: 0.3,
            rho: -0.5,
        },
        0.03,
        0.01,
    );
    let h_100 = FdHestonBarrierEngine::new(100, 61, 15, 2, AdiScheme::HundsdorferVerwer);
    let h_400 = FdHestonBarrierEngine::new(400, 61, 15, 2, AdiScheme::HundsdorferVerwer);

    let hv100 = h_100
        .price_vanilla(
            spot,
            strike,
            OptionType::Call,
            expiry,
            &divs_t0,
            &heston_model,
        )
        .unwrap();
    let hv400 = h_400
        .price_vanilla(
            spot,
            strike,
            OptionType::Call,
            expiry,
            &divs_t0,
            &heston_model,
        )
        .unwrap();
    assert!(
        (hv100.theta - hv400.theta).abs() < 0.15,
        "Heston vanilla t=0 div theta diverged: nt100={}, nt400={}",
        hv100.theta,
        hv400.theta
    );

    for btype in [BarrierType::DownOut, BarrierType::DownIn] {
        let h_spec = FdHestonSingleBarrierSpec {
            spot,
            strike,
            barrier: 85.0,
            rebate: 1.5,
            rebate_timing: FdRebateTiming::RebateAtExpiry,
            option_type: OptionType::Call,
            barrier_type: btype,
            expiry,
            cash_dividends: divs_t0.clone(),
            model: heston_model.clone(),
        };
        let s100 = h_100.price(&h_spec).unwrap();
        let s400 = h_400.price(&h_spec).unwrap();
        assert!(
            (s100.theta - s400.theta).abs() < 0.2,
            "Heston {btype:?} t=0 div theta diverged: nt100={}, nt400={}",
            s100.theta,
            s400.theta
        );
    }

    let hd_100 = FdHestonDoubleBarrierEngine::new(100, 61, 15, 2, AdiScheme::HundsdorferVerwer);
    let hd_400 = FdHestonDoubleBarrierEngine::new(400, 61, 15, 2, AdiScheme::HundsdorferVerwer);
    let hd_spec = ql_pde::FdHestonDoubleBarrierSpec {
        spot,
        strike,
        barrier_lo: 80.0,
        barrier_hi: 130.0,
        rebate: 1.0,
        rebate_timing: FdRebateTiming::RebateAtExpiry,
        option_type: OptionType::Call,
        barrier_type: FdDoubleBarrierType::KnockOut,
        expiry,
        cash_dividends: divs_t0,
        model: heston_model,
    };
    let hd100 = hd_100.price(&hd_spec).unwrap();
    let hd400 = hd_400.price(&hd_spec).unwrap();
    assert!(
        (hd100.theta - hd400.theta).abs() < 0.2,
        "Heston DoubleKO t=0 div theta diverged: nt100={}, nt400={}",
        hd100.theta,
        hd400.theta
    );
}
