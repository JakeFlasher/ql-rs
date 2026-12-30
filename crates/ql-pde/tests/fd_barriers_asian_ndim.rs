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
fn sinh_grid_weights_scale_even_when_step_products_overflow_or_underflow() {
    let grid = |u| SinhGrid1D::new(33, 0., 2. * u, u, 0.2 * u);
    let base = grid(1.);
    for unit in [1e-160, 1e155, 1e160] {
        let g = grid(unit);
        for i in 1..32 {
            for (coefficient, target) in [
                (g.first_minus[i], base.first_minus[i]),
                (g.first_zero[i], base.first_zero[i]),
                (g.first_plus[i], base.first_plus[i]),
            ] {
                assert_close(coefficient * unit, target, 2e-12, "first derivative");
            }
            if unit > 1. {
                for (coefficient, target) in [
                    (g.second_minus[i], base.second_minus[i]),
                    (g.second_zero[i], base.second_zero[i]),
                    (g.second_plus[i], base.second_plus[i]),
                ] {
                    // The weights on the larger mesh are subnormal.
                    let tol = (f64::from_bits(1) * unit * unit).max(1e-10);
                    assert_close(coefficient * unit * unit, target, tol, "second derivative");
                }
            }
        }
    }
}

#[test]
fn sinh_grid_contains_the_declared_endpoints_at_extreme_concentrations() {
    for (max, width) in [(1., 1e-310), (1e-160, 1e175), (2., 0.5)] {
        let g = SinhGrid1D::new(17, 0., max, 0., width);
        assert_eq!((g.nodes[0], g.nodes[16]), (0., max));
        assert!(g.nodes.windows(2).all(|p| p[0] < p[1]), "{:?}", g.nodes);
    }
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
fn asian_known_average_or_terminal_spot_has_no_artificial_time_value() {
    let proc = FdBsProcessSpec::flat(0.07, 0.01, 0.20).unwrap();
    let engine = FdBlackScholesAsianEngine::default();
    let fixed = AsianStrikeType::AveragePrice { strike: 100. };
    let floating = AsianStrikeType::AverageStrike { strike_gearing: 1. };
    let (dr, dq) = (proc.discount_r(2.), proc.discount_q(2.));
    for (strike_type, times, sum, n, expected, delta) in [
        (fixed, vec![], 300., 3, 0., 0.),
        (fixed, vec![0.], 0., 0, 0., 0.),
        (fixed, vec![0.], 120., 1, 10. * dr, 0.5 * dr),
        (floating, vec![], 0., 1, 100. * dq, dq),
        (floating, vec![2., 2.], 0., 0, 0., 0.),
        (floating, vec![2.], 0., 1, 50. * dq, 0.5 * dq),
    ] {
        let fd = engine
            .price(&FdBsDiscreteAsianSpec {
                spot: 100.,
                strike_type,
                option_type: OptionType::Call,
                expiry: 2.,
                fixing_times: times.clone(),
                running_accumulator: sum,
                past_fixings: n,
                cash_dividends: vec![],
                exercise: FdExerciseStyle::European,
                process: proc.clone(),
            })
            .unwrap();
        let vecer = price_vecer_asian(&VecerAsianSpec {
            spot: 100.,
            rate: 0.07,
            div: 0.01,
            sigma: 0.20,
            expiry: 2.,
            strike_type,
            averaging: AsianAveragingSchedule::Discrete {
                fixing_times: times,
                running_accumulator: sum,
                past_fixings: n,
            },
            ..Default::default()
        })
        .unwrap();
        for (price, d, g) in [
            (fd.price, fd.delta, fd.gamma),
            (vecer.price, vecer.delta, vecer.gamma),
        ] {
            assert_close(price, expected, 1e-12, "known Asian payoff");
            assert_close(d, delta, 1e-12, "known Asian delta");
            assert_close(g, 0., 1e-12, "known Asian gamma");
        }
    }
}

#[test]
fn settled_asian_average_can_choose_the_best_permitted_payment_date() {
    let fd = FdBlackScholesAsianEngine::default();
    for (exercise, rate, times, sum, strike_type, expected) in [
        (
            FdExerciseStyle::American,
            0.07,
            vec![],
            100.,
            AsianStrikeType::AveragePrice { strike: 100. },
            0.,
        ),
        (
            FdExerciseStyle::Bermudan(vec![1.]),
            0.07,
            vec![],
            120.,
            AsianStrikeType::AveragePrice { strike: 100. },
            20. * (-0.07_f64).exp(),
        ),
        (
            FdExerciseStyle::American,
            -0.02,
            vec![],
            120.,
            AsianStrikeType::AveragePrice { strike: 100. },
            20. * 0.04_f64.exp(),
        ),
        (
            FdExerciseStyle::American,
            0.07,
            vec![0.],
            120.,
            AsianStrikeType::AveragePrice { strike: 100. },
            20.,
        ),
        (
            FdExerciseStyle::American,
            0.07,
            vec![2.],
            0.,
            AsianStrikeType::AverageStrike { strike_gearing: 1. },
            0.,
        ),
    ] {
        let past = usize::from(sum > 0.);
        let v = fd
            .price(&FdBsDiscreteAsianSpec {
                spot: 100.,
                strike_type,
                option_type: OptionType::Call,
                expiry: 2.,
                fixing_times: times.clone(),
                running_accumulator: sum,
                past_fixings: past,
                cash_dividends: vec![(2., 5.)],
                exercise: exercise.clone(),
                process: FdBsProcessSpec::flat(rate, 0.01, 0.20).unwrap(),
            })
            .unwrap();
        let vecer = price_vecer_asian(&VecerAsianSpec {
            rate,
            expiry: 2.,
            strike_type,
            exercise,
            averaging: AsianAveragingSchedule::Discrete {
                fixing_times: times,
                running_accumulator: sum,
                past_fixings: past,
            },
            ..Default::default()
        })
        .unwrap();
        for (price, delta, gamma) in [
            (v.price, v.delta, v.gamma),
            (vecer.price, vecer.delta, vecer.gamma),
        ] {
            assert_close(price, expected, 1e-12, "settled Asian value");
            assert_eq!(delta, 0.);
            assert_eq!(gamma, 0.);
        }
    }
}

#[test]
fn asian_discounts_from_payment_and_stops_diffusion_at_the_last_fixing() {
    let proc = FdBsProcessSpec::flat(0.07, 0.01, 0.20).unwrap();
    let engine = FdBlackScholesAsianEngine::default();
    let spec = FdBsDiscreteAsianSpec {
        spot: 100.,
        strike_type: AsianStrikeType::AveragePrice { strike: 50. },
        option_type: OptionType::Call,
        expiry: 2.,
        fixing_times: vec![0.5],
        running_accumulator: 0.,
        past_fixings: 1,
        cash_dividends: vec![],
        exercise: FdExerciseStyle::European,
        process: proc.clone(),
    };
    // At 0.5 years the payoff is 1/2 (S - 100)+, paid at 2 years.
    let carry = proc.discount_q(0.5) / proc.discount_r(0.5);
    let (price, delta, gamma, ..) = ql_vol::black76_greeks(
        100. * carry,
        100.,
        0.20,
        0.5,
        0.5 * proc.discount_r(2.),
        true,
    );
    let v = engine.price(&spec).unwrap();
    assert_close(v.price, price, 1e-11, "deferred Asian price");
    assert_close(v.delta, delta * carry, 1e-11, "deferred Asian delta");
    assert_close(
        v.gamma,
        gamma * carry * carry,
        1e-11,
        "deferred Asian gamma",
    );
    let with_later_dividend = engine
        .price(&FdBsDiscreteAsianSpec {
            cash_dividends: vec![(1., 25.)],
            ..spec
        })
        .unwrap();
    assert_eq!(v, with_later_dividend);
}

#[test]
fn barrier_transport_limit_respects_hit_time_and_rebate_settlement() {
    let bs = FdBlackScholesBarrierEngine::default();
    let heston = FdHestonBarrierEngine::new(50, 101, 19, 2, AdiScheme::HundsdorferVerwer);
    let hit_time = 1.10_f64.ln() / 0.06;
    for (sigma, ko, hit, deferred) in [
        (
            1e-8,
            0.,
            20. * (-0.07 * hit_time).exp(),
            20. * (-0.14_f64).exp(),
        ),
        // Independent integration of the conditional Brownian-bridge survival
        // probability and of the inverse Gaussian first-passage density.
        (
            0.005,
            0.00459640931377124,
            17.89164930733181,
            17.3834550025118,
        ),
    ] {
        for (rebate, timing, component) in [
            (0., FdRebateTiming::RebateAtHit, 0.),
            (20., FdRebateTiming::RebateAtHit, hit),
            (20., FdRebateTiming::RebateAtExpiry, deferred),
        ] {
            let spec = FdBsSingleBarrierSpec {
                spot: 100.,
                strike: 85.,
                barrier: 110.,
                rebate,
                rebate_timing: timing,
                option_type: OptionType::Call,
                barrier_type: BarrierType::UpOut,
                expiry: 2.,
                exercise: FdExerciseStyle::European,
                american_exercise_start: 0.,
                cash_dividends: vec![],
                process: FdBsProcessSpec::flat(0.07, 0.01, sigma).unwrap(),
            };
            let v = bs.price_single(&spec).unwrap();
            assert_close(v.price, ko + component, 1e-9, "low-volatility up-out");
            let standalone = FdBlackScholesRebateEngine::default()
                .price_single(&spec)
                .unwrap();
            assert_close(standalone.price, component, 1e-9, "standalone rebate");
            let variance = if sigma == 1e-8 { 0. } else { sigma * sigma };
            let spec_h = FdHestonSingleBarrierSpec {
                spot: spec.spot,
                strike: spec.strike,
                barrier: spec.barrier,
                rebate,
                rebate_timing: timing,
                option_type: spec.option_type,
                barrier_type: spec.barrier_type,
                expiry: 2.,
                cash_dividends: vec![],
                model: FdHestonModelSpec::new(
                    HestonParams {
                        v0: variance,
                        theta: variance,
                        kappa: 1.5,
                        sigma_v: 0.,
                        rho: 0.,
                    },
                    0.07,
                    0.01,
                ),
            };
            let h = heston.price(&spec_h).unwrap();
            assert_close(h.price, ko + component, 1e-9, "Heston transport limit");
            assert_close(h.delta, v.delta, 1e-9, "Heston transport delta");
            assert_close(h.gamma, v.gamma, 1e-9, "Heston transport gamma");
            if variance == 0. && rebate > 0. && timing == FdRebateTiming::RebateAtHit {
                let power = 0.07 / 0.06;
                assert_close(h.delta, power * hit / 100., 1e-12, "hit delta");
                assert_close(
                    h.gamma,
                    power * (power - 1.) * hit / 10000.,
                    1e-12,
                    "hit gamma",
                );
            }
            if timing == FdRebateTiming::RebateAtExpiry {
                let touched = FdBsSingleBarrierSpec {
                    barrier: spec.spot,
                    ..spec
                };
                let touched_h = FdHestonSingleBarrierSpec {
                    barrier: spec_h.spot,
                    ..spec_h
                };
                let cash = rebate * (-0.14_f64).exp();
                for v in [
                    bs.price_single(&touched).unwrap(),
                    FdBlackScholesRebateEngine::default()
                        .price_single(&touched)
                        .unwrap(),
                    heston.price(&touched_h).unwrap(),
                    FdHestonRebateEngine::default().price(&touched_h).unwrap(),
                ] {
                    assert_close(v.price, cash, 1e-12, "deferred cash on initial touch");
                    assert_close(v.theta, 0.07 * cash, 1e-12, "deferred rebate theta");
                }
            }
        }
    }
}

#[test]
fn deterministic_heston_barrier_hits_exactly_at_maturity_are_inclusive() {
    let engine = FdHestonBarrierEngine::default();
    for (r, q, t, kind, barrier_type) in [
        (0.07_f64, 0.01_f64, 2., OptionType::Call, BarrierType::UpOut),
        (
            0.01_f64,
            0.07_f64,
            1.,
            OptionType::Put,
            BarrierType::DownOut,
        ),
    ] {
        let model = FdHestonModelSpec::new(
            HestonParams {
                v0: 0.,
                theta: 0.,
                kappa: 1.75,
                sigma_v: 0.,
                rho: 0.,
            },
            r,
            q,
        );
        let barrier = 100. * ((r - q) * t).exp();
        let spec = FdHestonSingleBarrierSpec {
            spot: 100.,
            strike: 100.,
            barrier,
            rebate: 3.,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: kind,
            barrier_type,
            expiry: t,
            cash_dividends: vec![],
            model,
        };
        assert_close(
            engine.price(&spec).unwrap().price,
            3. * (-r * t).exp(),
            1e-12,
            "maturity touch",
        );
        let beyond = FdHestonSingleBarrierSpec {
            barrier: barrier * (1. + if r > q { 1e-9 } else { -1e-9 }),
            ..spec
        };
        assert_close(
            engine.price(&beyond).unwrap().price,
            (barrier - 100.).abs() * (-r * t).exp(),
            1e-12,
            "no touch",
        );
    }
}

#[test]
fn narrow_density_barriers_recover_vanilla_and_have_a_smooth_grid_transition() {
    let bs = FdBlackScholesBarrierEngine::default();
    let heston = FdHestonBarrierEngine::new(50, 101, 19, 2, AdiScheme::HundsdorferVerwer);
    for (r, q, upper, lower, kind) in [
        (0.07, 0.01, 113., 80., OptionType::Call),
        (0.01, 0.07, 130., 88., OptionType::Put),
    ] {
        let k = if kind.is_call() { 112. } else { 89. };
        for sigma in [1e-8, 0.005] {
            let process = FdBsProcessSpec::flat(r, q, sigma).unwrap();
            let model = FdHestonModelSpec::new(
                HestonParams {
                    v0: sigma * sigma,
                    kappa: 1.5,
                    theta: sigma * sigma,
                    sigma_v: 0.,
                    rho: 0.,
                },
                r,
                q,
            );
            let bs_vanilla = bs
                .price_vanilla(
                    100.,
                    k,
                    kind,
                    2.,
                    &FdExerciseStyle::European,
                    0.,
                    &[],
                    &process,
                )
                .unwrap();
            let h_vanilla = heston
                .price_vanilla(100., k, kind, 2., &[], &model)
                .unwrap();
            let expected = ql_vol::black_scholes_price(100., k, sigma, 2., r, q, kind.is_call());
            assert_close(bs_vanilla.price, expected, 1e-10, "BS transport limit");
            assert_close(h_vanilla.price, expected, 1e-10, "Heston transport limit");
            let price = |barrier_type| {
                bs.price_double(&FdBsDoubleBarrierSpec {
                    spot: 100.,
                    strike: k,
                    barrier_lo: lower,
                    barrier_hi: upper,
                    rebate: 0.,
                    rebate_timing: FdRebateTiming::RebateAtHit,
                    option_type: kind,
                    barrier_type,
                    expiry: 2.,
                    exercise: FdExerciseStyle::European,
                    american_exercise_start: 0.,
                    cash_dividends: vec![],
                    process: process.clone(),
                })
                .unwrap()
            };
            let knock_in = price(FdDoubleBarrierType::KnockIn);
            let knock_out = price(FdDoubleBarrierType::KnockOut);
            assert_close(
                knock_in.price + knock_out.price,
                expected,
                1e-10,
                "double barrier parity",
            );
        }
    }

    let price = |sigma: f64| {
        bs.price_single(&FdBsSingleBarrierSpec {
            spot: 100.,
            strike: 85.,
            barrier: 113.,
            rebate: 0.,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: OptionType::Call,
            barrier_type: BarrierType::UpOut,
            expiry: 2.,
            exercise: FdExerciseStyle::European,
            american_exercise_start: 0.,
            cash_dividends: vec![],
            process: FdBsProcessSpec::flat(0.07, 0.01, sigma).unwrap(),
        })
        .unwrap()
    };
    // Sample both ends of the transition. A hard switch creates a jump.
    for n in [1., 4., 16.] {
        let dx = n * 0.25 / (bs.nx - 1) as f64;
        let sigma = (dx * 0.06 / (1. + 0.5 * dx)).sqrt();
        let (left, right) = (price(sigma - 1e-9), price(sigma + 1e-9));
        assert_close(left.price, right.price, 1e-5, "smooth barrier price");
        assert_close(left.delta, right.delta, 1e-5, "smooth barrier delta");
    }
}

#[test]
fn barrier_monitoring_and_seasoned_asian_averages_scale_with_the_cash_unit() {
    let process = FdBsProcessSpec::flat(0.03, 0.01, 0.2).unwrap();
    let price = |unit: f64| {
        let spec = FdBsSingleBarrierSpec {
            spot: 100. * unit,
            strike: 95. * unit,
            barrier: 80. * unit,
            rebate: 1. * unit,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: OptionType::Call,
            barrier_type: BarrierType::DownOut,
            expiry: 1.,
            exercise: FdExerciseStyle::European,
            american_exercise_start: 0.,
            cash_dividends: vec![(0.5, 2. * unit)],
            process: process.clone(),
        };
        let barrier = FdBlackScholesBarrierEngine::default()
            .price_single(&spec)
            .unwrap();
        let asian = FdBlackScholesAsianEngine::default()
            .price(&FdBsDiscreteAsianSpec {
                spot: spec.spot,
                strike_type: AsianStrikeType::AveragePrice {
                    strike: spec.strike,
                },
                option_type: spec.option_type,
                expiry: spec.expiry,
                fixing_times: vec![0.5, 1.],
                running_accumulator: 110. * unit,
                past_fixings: 1,
                cash_dividends: spec.cash_dividends,
                exercise: spec.exercise,
                process: spec.process,
            })
            .unwrap();
        [barrier.price / unit, asian.price / unit]
    };
    for (small, standard) in price(1e-14).into_iter().zip(price(1.)) {
        assert_close(small, standard, 1e-8, "rescaled equity payoff");
    }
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
    for lambda in [0.2, f64::EPSILON, -f64::EPSILON] {
        let bates_nonzero = BatesParams {
            lambda,
            ..bates_zero
        };
        assert!(matches!(
            FdHestonModelSpec::from_bates_zero_jump(&bates_nonzero, 0.05, 0.02),
            Err(PdeError::InvalidParameters(_))
        ));
    }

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

#[test]
fn fd_ndim_resolves_small_common_volatility_and_cash_units() {
    let eng = FdNdimBlackScholesVanillaEngine::with_auto_grid(81, 60, 2, AdiScheme::Douglas);
    for vol in [1e-10, 0.2] {
        let expected = ql_vol::black_scholes_price(1., 1., vol, 1., 0.04, 0.04, true);
        let delta = ql_vol::black_scholes_delta(1., 1., vol, 1., 0.04, 0.04, true);
        for spot in [1., 1e-170, 1e170] {
            let spec = FdNdimBlackScholesSpec {
                processes: vec![
                    FdNdimAssetProcess {
                        spot,
                        div_yield: 0.04,
                        vol
                    };
                    2
                ],
                correlation: vec![vec![1., 1.]; 2],
                rate: 0.04,
                expiry: 1.,
                payoff: FdNdimPayoff::WeightedBasket {
                    weights: vec![0.5, 0.5],
                    strike: spot,
                    option_type: OptionType::Call,
                },
                exercise: FdExerciseStyle::European,
            };
            let v = eng.price(&spec).unwrap();
            assert_eq!(v.grid_dims, vec![81, 1]);
            assert!((v.pca_eigenvalues[0] / vol / vol - 2.).abs() < 1e-12);
            assert!((v.price / spot / expected - 1.).abs() < 0.002, "{v:?}");
            for d in v.deltas {
                assert!((d - 0.5 * delta).abs() < 0.001, "{d} vs {delta}");
            }
        }
    }
}

#[test]
fn fd_ndim_long_maturity_preserves_the_stock_moment() {
    let mut spec = FdNdimBlackScholesSpec {
        processes: vec![FdNdimAssetProcess {
            spot: 1.,
            div_yield: 0.01,
            vol: 0.4,
        }],
        correlation: vec![vec![1.]],
        rate: 0.04,
        expiry: 20.,
        payoff: FdNdimPayoff::WeightedBasket {
            weights: vec![1.],
            strike: 1.,
            option_type: OptionType::Call,
        },
        exercise: FdExerciseStyle::European,
    };
    let expected = ql_vol::black_scholes_price(1., 1., 0.4, 20., 0.04, 0.01, true);
    let price = |n, nt, s: &FdNdimBlackScholesSpec| {
        FdNdimBlackScholesVanillaEngine::with_auto_grid(n, nt, 2, AdiScheme::Douglas)
            .price(s)
            .unwrap()
            .price
    };
    let coarse = (price(31, 30, &spec) - expected).abs();
    let fine = (price(81, 160, &spec) - expected).abs();
    assert!(
        coarse < 0.015 && fine < 0.003 && fine < coarse,
        "{coarse} {fine}"
    );
    spec.payoff = FdNdimPayoff::MaxBasket {
        strike: 0.,
        option_type: OptionType::Call,
    };
    assert_close(
        price(81, 160, &spec),
        (-0.2_f64).exp(),
        0.0001,
        "prepaid share",
    );
}

#[test]
fn point_history_recovers_an_affine_value_without_a_minimum_cash_unit() {
    for (x, y) in [(1e-170, 1.), (1., 1e-170), (1e-170, 1e-170), (1e170, 1e170)] {
        let mut h = FdmPointHistoryCondition::new(vec![0., x, 2. * x], 0.25 * x, vec![0.]).unwrap();
        h.apply_to(&[0., y, 2. * y], 0.).unwrap();
        assert_close(
            h.value_at(0.).unwrap() / y,
            0.25,
            1e-14,
            "grid and value scaling",
        );
    }
}

#[test]
fn fd_ndim_resolves_an_independent_small_factor_next_to_a_large_one() {
    let eng = FdNdimBlackScholesVanillaEngine::with_grids(vec![7, 81], 60, 2, AdiScheme::Douglas);
    let s = FdNdimBlackScholesSpec {
        processes: vec![
            FdNdimAssetProcess {
                spot: 1.,
                div_yield: 0.04,
                vol: 1e-18,
            },
            FdNdimAssetProcess {
                spot: 1.,
                div_yield: 0.04,
                vol: 0.2,
            },
        ],
        correlation: vec![vec![1., 0.], vec![0., 1.]],
        rate: 0.04,
        expiry: 1.,
        payoff: FdNdimPayoff::WeightedBasket {
            weights: vec![1., 0.],
            strike: 1.,
            option_type: OptionType::Call,
        },
        exercise: FdExerciseStyle::European,
    };
    let v = eng.price(&s).unwrap();
    let expected = (-0.04_f64).exp() * ql_math::norm_pdf(0.);
    assert_eq!(v.grid_dims, vec![7, 81]);
    assert!((v.price / 1e-18 - expected).abs() < 0.001, "{v:?}");
    assert!(
        (v.deltas[0] - 0.5 * (-0.04_f64).exp()).abs() < 0.001,
        "{v:?}"
    );
    assert!(v.deltas[1].abs() < 1e-12);
}

#[test]
fn fd_ndim_expiry_deltas_include_the_signed_basket_weights() {
    let s = FdNdimBlackScholesSpec {
        processes: vec![
            FdNdimAssetProcess {
                spot: 1.,
                div_yield: 0.04,
                vol: 0.2
            };
            2
        ],
        correlation: vec![vec![1., 0.], vec![0., 1.]],
        rate: 0.04,
        expiry: 0.,
        payoff: FdNdimPayoff::WeightedBasket {
            weights: vec![1., -0.25],
            strike: 1.,
            option_type: OptionType::Put,
        },
        exercise: FdExerciseStyle::European,
    };
    let v = FdNdimBlackScholesVanillaEngine::default()
        .price(&s)
        .unwrap();
    assert_eq!((v.price, v.deltas), (0.25, vec![-1., 0.25]));
}

#[test]
fn asian_discrete_expiry_retains_signed_post_dividend_fixing_risk() {
    let process = FdBsProcessSpec::flat(0.03, 0., 0.2).unwrap();
    let spec = FdBsDiscreteAsianSpec {
        spot: 110.,
        expiry: 0.,
        past_fixings: 1,
        running_accumulator: 80.,
        fixing_times: vec![0.],
        cash_dividends: vec![(0., 10.)],
        option_type: OptionType::Call,
        strike_type: AsianStrikeType::AveragePrice { strike: 85. },
        exercise: FdExerciseStyle::European,
        process,
    };
    let engine = FdBlackScholesAsianEngine::default();
    let v = engine.price(&spec).unwrap();
    assert_eq!((v.price, v.delta, v.gamma), (5., 0.5, 0.));
    let f = engine
        .price(&FdBsDiscreteAsianSpec {
            strike_type: AsianStrikeType::AverageStrike { strike_gearing: 1. },
            ..spec
        })
        .unwrap();
    assert_eq!((f.price, f.delta, f.gamma), (10., 0.5, 0.));
}

#[test]
fn asian_reports_scale_the_history_and_greeks_in_spot_units() {
    let solve = |spot: f64, exercise: FdExerciseStyle| {
        let v = FdBlackScholesAsianEngine::new(72, 101, 81, 2, Fd1dScheme::TrBdf2)
            .price(&FdBsDiscreteAsianSpec {
                spot,
                expiry: 1.,
                past_fixings: 2,
                running_accumulator: 1.8 * spot,
                fixing_times: vec![0., 0.25, 0.5, 0.75, 1.],
                cash_dividends: vec![],
                option_type: OptionType::Call,
                strike_type: AsianStrikeType::AveragePrice { strike: spot },
                exercise,
                process: FdBsProcessSpec::flat(0.04, 0.01, 0.2).unwrap(),
            })
            .unwrap();
        [v.price / spot, v.delta, v.gamma * spot, v.theta / spot]
    };
    for exercise in [FdExerciseStyle::European, FdExerciseStyle::American] {
        let expected = solve(1., exercise.clone());
        for s in [1e-170, 1e170] {
            let v = solve(s, exercise.clone());
            for (a, b) in v.into_iter().zip(expected) {
                assert!((a - b).abs() < 2e-7, "{v:?} vs {expected:?}");
            }
        }
    }
}

#[test]
fn asian_narrow_two_fixings_keep_their_relative_variance() {
    // At zero carry the linearized average has variance 5/8 of the
    // terminal variance. The floating spread has variance 1/8.
    let engine = FdBlackScholesAsianEngine::new(90, 141, 111, 2, Fd1dScheme::TrBdf2);
    for (strike_type, factor) in [
        (AsianStrikeType::AveragePrice { strike: 1. }, 0.625_f64),
        (AsianStrikeType::AverageStrike { strike_gearing: 1. }, 0.125),
    ] {
        for (sigma, expiry) in [(1e-5, 1.), (0.2, 1e-10)] {
            let fix = vec![0.5 * expiry, expiry];
            let spec = FdBsDiscreteAsianSpec {
                spot: 1.,
                expiry,
                past_fixings: 0,
                running_accumulator: 0.,
                fixing_times: fix.clone(),
                cash_dividends: vec![],
                option_type: OptionType::Call,
                strike_type,
                exercise: FdExerciseStyle::European,
                process: FdBsProcessSpec::flat(0.04, 0.04, sigma).unwrap(),
            };
            let fd = engine.price(&spec).unwrap();
            let vecer = price_vecer_asian(&VecerAsianSpec {
                spot: 1.,
                expiry,
                rate: 0.04,
                div: 0.04,
                sigma,
                strike_type,
                averaging: AsianAveragingSchedule::Discrete {
                    fixing_times: fix,
                    running_accumulator: 0.,
                    past_fixings: 0,
                },
                nz: 241,
                nt: 120,
                ..Default::default()
            })
            .unwrap();
            let expected =
                (-0.04 * expiry).exp() * sigma * (factor * expiry).sqrt() * ql_math::norm_pdf(0.);
            assert!(
                (fd.price / expected - 1.).abs() < 0.005,
                "{fd:?} vs {expected}"
            );
            assert!(
                (vecer.price / expected - 1.).abs() < 0.002,
                "{vecer:?} vs {expected}"
            );
        }
    }
}

#[test]
fn point_history_keeps_adjacent_ex_dividend_slices_distinct() {
    let a = 0.5_f64;
    let b = a.next_up().next_up();
    let mut history = FdmPointHistoryCondition::new(vec![0., 1.], 0.5, vec![a, b]).unwrap();
    history.apply_to(&[1., 3.], b).unwrap();
    history.apply_to(&[10., 14.], a).unwrap();
    assert_eq!(history.value_at(a).unwrap(), 12.);
    assert_eq!(history.value_at(a.next_up()).unwrap(), 7.);
    assert_eq!(history.value_at(b).unwrap(), 2.);
    assert_eq!(history.solution_at(b).unwrap(), &[1., 3.]);
    assert!(history.solution_at(a.next_up()).is_err());
    assert!(FdmPointHistoryCondition::new(vec![0., 1.], 1_f64.next_up(), vec![]).is_err());
}

fn barrier_model() -> FdHestonModelSpec {
    FdHestonModelSpec::new(
        HestonParams {
            v0: 0.04,
            theta: 0.04,
            kappa: 1.5,
            sigma_v: 0.3,
            rho: -0.65,
        },
        0.04,
        0.01,
    )
}

#[test]
fn barrier_expiry_keeps_untouched_points_and_signed_intrinsic_risk() {
    let bs = FdBlackScholesBarrierEngine::default();
    let h = FdHestonBarrierEngine::default();
    let model = barrier_model();
    let process = FdBsProcessSpec::flat(0.04, 0.01, 0.2).unwrap();
    for (barrier, barrier_type, option_type, strike, delta) in [
        (
            100_f64.next_down(),
            BarrierType::DownOut,
            OptionType::Call,
            90.,
            1.,
        ),
        (
            100_f64.next_up(),
            BarrierType::UpOut,
            OptionType::Put,
            110.,
            -1.,
        ),
    ] {
        let s = FdBsSingleBarrierSpec {
            spot: 100.,
            strike,
            barrier,
            rebate: 3.,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type,
            barrier_type,
            expiry: 0.,
            exercise: FdExerciseStyle::European,
            american_exercise_start: 0.,
            cash_dividends: vec![],
            process: process.clone(),
        };
        let hs = FdHestonSingleBarrierSpec {
            spot: 100.,
            strike,
            barrier,
            rebate: 3.,
            rebate_timing: s.rebate_timing,
            option_type,
            barrier_type,
            expiry: 0.,
            cash_dividends: vec![],
            model: model.clone(),
        };
        for z in [
            bs.price_single(&s).unwrap(),
            h.price(&hs).unwrap(),
            bs.price_vanilla(
                100.,
                strike,
                option_type,
                0.,
                &s.exercise,
                0.,
                &[],
                &process,
            )
            .unwrap(),
            h.price_vanilla(100., strike, option_type, 0., &[], &model)
                .unwrap(),
        ] {
            assert_eq!((z.price, z.delta, z.gamma, z.theta), (10., delta, 0., 0.));
        }
        let hit = FdBsSingleBarrierSpec {
            barrier: 100.,
            ..s.clone()
        };
        assert_eq!(bs.price_single(&hit).unwrap().price, 3.);
        let rebate = FdBlackScholesRebateEngine {
            mode: FdRebatePayoffMode::PayAtExpiryIfNoHit,
            ..Default::default()
        };
        assert_eq!(rebate.price_single(&s).unwrap().price, 3.);
        assert_eq!(rebate.price_single(&hit).unwrap().price, 0.);
    }
    let clipped = h
        .price_vanilla(100., 110., OptionType::Put, 0., &[(0., 120.)], &model)
        .unwrap();
    assert_eq!((clipped.price, clipped.delta), (110., 0.));
}

#[test]
fn barrier_adi_parameters_resolve_each_requested_scheme() {
    let model = barrier_model();
    let double = ql_pde::FdHestonDoubleBarrierSpec {
        spot: 1.,
        strike: 1.,
        option_type: OptionType::Call,
        barrier_lo: 0.85,
        barrier_hi: 1.15,
        rebate: 0.,
        rebate_timing: FdRebateTiming::RebateAtHit,
        barrier_type: FdDoubleBarrierType::KnockOut,
        expiry: 1.,
        cash_dividends: vec![],
        model: model.clone(),
    };
    for scheme in [
        AdiScheme::Douglas,
        AdiScheme::CraigSneyd,
        AdiScheme::ModifiedCraigSneyd,
        AdiScheme::HundsdorferVerwer,
    ] {
        let v = FdHestonBarrierEngine::new(36, 81, 31, 2, scheme)
            .price_vanilla(1., 1., OptionType::Call, 1., &[], &model)
            .unwrap();
        // Direct integration of the discounted Heston characteristic function.
        assert!(
            (v.price - 0.09102516509578418).abs() < 0.0004,
            "{scheme:?} {v:?}"
        );
        let k = FdHestonDoubleBarrierEngine::new(36, 81, 31, 2, scheme)
            .price(&double)
            .unwrap();
        assert!(
            k.price > 0. && k.price <= v.price && k.delta.abs() < 1. && k.gamma.abs() < 10.,
            "{scheme:?} {k:?}"
        );
    }
}

#[test]
fn barrier_solver_honors_the_leverage_function_without_a_floor() {
    let h = FdHestonBarrierEngine::new(64, 151, 35, 2, AdiScheme::HundsdorferVerwer);
    let price = |lev| {
        let model = FdHestonModelSpec::new(barrier_model().heston, 0.03, 0.03)
            .with_leverage(Arc::new(move |_, _| lev), 0.);
        h.price_vanilla(1., 1., OptionType::Call, 1., &[], &model)
    };
    for bad in [f64::NAN, f64::INFINITY, -0.01] {
        assert!(
            matches!(price(bad), Err(PdeError::InvalidParameters(_))),
            "{bad}"
        );
    }
    assert_eq!(price(0.).unwrap().price, 0.);
    for lev in [0.001, 0.005, 1.] {
        let v = price(lev).unwrap();
        let exact = ql_vol::black_scholes_price(1., 1., 0.2 * lev, 1., 0.03, 0.03, true);
        assert!(
            (v.price / exact - 1.).abs() < 0.002,
            "{lev} {v:?} vs {exact}"
        );
    }
}

#[test]
fn barrier_spatial_risk_scales_through_rebates_dividends_and_transport() {
    let bs = FdBlackScholesBarrierEngine::default();
    let h = FdHestonBarrierEngine::new(60, 101, 41, 2, AdiScheme::HundsdorferVerwer);
    for cash in [false, true] {
        let price = |s: f64| {
            let (r, q, t, k, b, v, barrier_type) = if cash {
                (0.04, 0.01, 1., 1., 0.8, 0.2, BarrierType::DownOut)
            } else {
                (0.07, 0.01, 2., 0.85, 1.1, 0.005, BarrierType::UpOut)
            };
            let divs = if cash { vec![(0.5, 0.04 * s)] } else { vec![] };
            let spec = FdBsSingleBarrierSpec {
                spot: s,
                strike: k * s,
                barrier: b * s,
                rebate: 0.03 * s,
                rebate_timing: FdRebateTiming::RebateAtHit,
                option_type: OptionType::Call,
                barrier_type,
                expiry: t,
                exercise: FdExerciseStyle::European,
                american_exercise_start: 0.,
                cash_dividends: divs.clone(),
                process: FdBsProcessSpec::flat(r, q, v).unwrap(),
            };
            let model = if cash {
                barrier_model()
            } else {
                FdHestonModelSpec::new(
                    HestonParams {
                        v0: v * v,
                        theta: v * v,
                        sigma_v: 0.,
                        ..barrier_model().heston
                    },
                    r,
                    q,
                )
            };
            let hs = FdHestonSingleBarrierSpec {
                spot: s,
                strike: k * s,
                barrier: b * s,
                rebate: 0.03 * s,
                rebate_timing: spec.rebate_timing,
                option_type: spec.option_type,
                barrier_type,
                expiry: t,
                cash_dividends: divs,
                model,
            };
            [bs.price_single(&spec).unwrap(), h.price(&hs).unwrap()]
                .map(|v| [v.price / s, v.delta, v.gamma * s, v.theta / s])
        };
        let base = price(1.);
        for s in [1e-170, 1e170] {
            for (actual, expected) in price(s).into_iter().zip(base) {
                for (a, e) in actual.into_iter().zip(expected) {
                    assert_close(a, e, 2e-7, "barrier risk in spot units");
                }
            }
        }
    }
}

#[test]
fn fd_process_keeps_forward_rates_on_narrow_intervals_around_a_knot() {
    let k = 0.5_f64;
    let flat = FdBsProcessSpec::flat(0.07, 0.03, 0.00001).unwrap();
    assert_close(
        flat.forward_rate_r(k, k + 1e-13),
        0.07,
        1e-15,
        "adjacent flat interest",
    );
    assert_close(
        flat.forward_rate_q(k, k + 1e-13),
        0.03,
        1e-15,
        "adjacent flat yield",
    );
    let start = Date::from_ymd(2026, 1, 1).unwrap();
    let knot = start.add_days(365);
    let maturity = start.add_days(730);
    let dc = DayCounter::Act365Fixed;
    let market = DatedEquityMarket {
        risk_free: EquityDiscountCurve::from_log_discounts(
            start,
            dc.clone(),
            vec![(knot, -0.04), (maturity, -0.11)],
        )
        .unwrap(),
        carry: EquityDiscountCurve::from_log_discounts(
            start,
            dc.clone(),
            vec![(knot, -0.01), (maturity, 0.)],
        )
        .unwrap(),
        variance: EquityVarianceCurve::new(start, dc, vec![(knot, 0.04), (maturity, 0.05)])
            .unwrap(),
    };
    let (p, _) = FdBsProcessSpec::from_dated_market(&market, start, maturity).unwrap();
    for (a, b, r, q, v) in [
        (1_f64.next_down(), 1., 0.04, 0.01, 0.04),
        (1., 1_f64.next_up(), 0.07, -0.01, 0.01),
        (1. - f64::EPSILON, 1. + f64::EPSILON, 0.055, 0., 0.025),
    ] {
        assert_close(p.forward_rate_r(a, b), r, 1e-14, "dated interest");
        assert_close(p.forward_rate_q(a, b), q, 1e-14, "dated dividend yield");
        assert_close(p.forward_variance_rate(a, b), v, 1e-14, "dated variance");
    }
}

#[test]
fn heston_barrier_with_remote_wall_keeps_the_short_time_limit() {
    let t = 1e-5;
    let engine = FdHestonBarrierEngine::new(60, 121, 41, 2, AdiScheme::HundsdorferVerwer);
    let call = engine
        .price(&FdHestonSingleBarrierSpec {
            spot: 1.,
            strike: 1.,
            barrier: 1.1,
            rebate: 0.,
            rebate_timing: FdRebateTiming::RebateAtHit,
            option_type: OptionType::Call,
            barrier_type: BarrierType::UpOut,
            expiry: t,
            cash_dividends: vec![],
            model: barrier_model(),
        })
        .unwrap();
    let bs = ql_vol::black_scholes_price(1., 1., 0.2, t, 0.04, 0.01, true);
    assert!((call.price / bs - 1.).abs() < 0.003, "{call:?} vs {bs}");
    assert!((call.delta - 0.5).abs() < 0.005, "{call:?}");
}

#[test]
fn barrier_drift_away_from_a_wall_does_not_create_spurious_touch_mass() {
    // At variance <= (0.0023)^2 and log drift >= 0.0299, the exponential
    // martingale bounds the lower-touch probability by 0.98^(2*mu/v).
    let s = FdBsSingleBarrierSpec {
        spot: 1.,
        strike: 1.,
        barrier: 0.98,
        rebate: 1.,
        rebate_timing: FdRebateTiming::RebateAtHit,
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownOut,
        expiry: 1.,
        exercise: FdExerciseStyle::European,
        american_exercise_start: 0.,
        cash_dividends: vec![],
        process: FdBsProcessSpec::flat(0.04, 0.01, 0.2)
            .unwrap()
            .with_local_vol(
                Arc::new(|t, s| 0.002 * (1. + 0.1 * t.sin() + 0.05 * s.tanh())),
                None,
            ),
    };
    for scheme in [
        Fd1dScheme::TrBdf2,
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
    ] {
        for mode in [
            FdRebatePayoffMode::PayAtHit,
            FdRebatePayoffMode::PayAtExpiryIfNoHit,
        ] {
            let engine = FdBlackScholesRebateEngine::new(80, 151, 2, scheme, mode);
            let z = engine.price_single(&s).unwrap();
            let want = if mode == FdRebatePayoffMode::PayAtHit {
                0.
            } else {
                (-0.04_f64).exp()
            };
            assert!((z.price - want).abs() < 2e-6, "{mode:?} {scheme:?} {z:?}");
        }
    }
}

#[test]
fn barrier_constant_local_volatility_retains_the_transport_limit() {
    let market = FdBsProcessSpec::flat(0.07, 0.01, 0.2).unwrap();
    let s = FdBsSingleBarrierSpec {
        spot: 1.,
        strike: 0.85,
        barrier: 1.10,
        rebate: 1.,
        rebate_timing: FdRebateTiming::RebateAtHit,
        option_type: OptionType::Call,
        barrier_type: BarrierType::UpOut,
        expiry: 2.,
        exercise: FdExerciseStyle::European,
        american_exercise_start: 0.,
        cash_dividends: vec![],
        process: market.with_local_vol(Arc::new(|_, _| 0.005), None),
    };
    let cash = FdBlackScholesRebateEngine::default();
    let hit = cash.price_single(&s).unwrap();
    let no_hit = FdBlackScholesRebateEngine {
        mode: FdRebatePayoffMode::PayAtExpiryIfNoHit,
        ..cash
    }
    .price_single(&s)
    .unwrap();
    // Independent inverse Gaussian first-passage integral.
    assert_close(hit.price, 0.89458246536658, 2e-5, "constant LV hit");
    assert_close(
        no_hit.price,
        0.000185485273216,
        2e-5,
        "constant LV survival",
    );
}

#[test]
fn barrier_jump_at_valuation_resolves_before_interpolation() {
    let bs = FdBlackScholesBarrierEngine::default();
    let h = FdHestonBarrierEngine::new(60, 81, 31, 2, AdiScheme::HundsdorferVerwer);
    let s = FdBsSingleBarrierSpec {
        spot: 100.,
        strike: 90.,
        barrier: 95.,
        rebate: 3.,
        rebate_timing: FdRebateTiming::RebateAtHit,
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownOut,
        expiry: 1.,
        exercise: FdExerciseStyle::European,
        american_exercise_start: 0.,
        cash_dividends: vec![(0., 5.)],
        process: FdBsProcessSpec::flat(0.04, 0.01, 0.2).unwrap(),
    };
    let hs = FdHestonSingleBarrierSpec {
        spot: s.spot,
        strike: s.strike,
        barrier: s.barrier,
        rebate: s.rebate,
        rebate_timing: s.rebate_timing,
        option_type: s.option_type,
        barrier_type: s.barrier_type,
        expiry: s.expiry,
        cash_dividends: s.cash_dividends.clone(),
        model: barrier_model(),
    };
    let val = bs.price_single(&s).unwrap();
    assert_eq!(
        (val.price, val.delta, val.gamma, val.theta),
        (3., 0., 0., 0.)
    );
    assert_eq!(h.price(&hs).unwrap(), val);
    let pre = bs
        .price_single(&FdBsSingleBarrierSpec {
            exercise: FdExerciseStyle::American,
            ..s.clone()
        })
        .unwrap();
    assert_eq!((pre.price, pre.delta), (10., 1.));
    let active = bs
        .price_single(&FdBsSingleBarrierSpec {
            barrier_type: BarrierType::DownIn,
            ..s.clone()
        })
        .unwrap();
    let ex = bs
        .price_vanilla(
            95.,
            90.,
            OptionType::Call,
            1.,
            &s.exercise,
            0.,
            &[],
            &s.process,
        )
        .unwrap();
    assert_eq!(active, ex);
    let active_at_zero = bs
        .price_single(&FdBsSingleBarrierSpec {
            barrier_type: BarrierType::DownIn,
            exercise: FdExerciseStyle::Bermudan(vec![0.]),
            process: FdBsProcessSpec::flat(0.04, 0.04, 0.01).unwrap(),
            ..s.clone()
        })
        .unwrap();
    // The pre-dividend exercise value is 10, but the knock-in is
    // activated with an ex-dividend spot of 95, so only 5 is available.
    assert_eq!(
        (
            active_at_zero.price,
            active_at_zero.delta,
            active_at_zero.gamma,
            active_at_zero.theta
        ),
        (5., 1., 0., 0.)
    );
    let deferred = bs
        .price_single(&FdBsSingleBarrierSpec {
            rebate_timing: FdRebateTiming::RebateAtExpiry,
            ..s.clone()
        })
        .unwrap();
    assert_close(
        deferred.price,
        3. * (-0.04_f64).exp(),
        1e-14,
        "deferred initial dividend hit",
    );
    assert_close(
        deferred.theta,
        0.04 * deferred.price,
        1e-14,
        "deferred cash theta",
    );
    for mode in [
        FdRebatePayoffMode::PayAtHit,
        FdRebatePayoffMode::PayAtExpiryIfNoHit,
    ] {
        let v = FdBlackScholesRebateEngine {
            mode,
            ..Default::default()
        }
        .price_single(&s)
        .unwrap();
        let u = FdHestonRebateEngine {
            mode,
            ..Default::default()
        }
        .price(&hs)
        .unwrap();
        assert_eq!(v, u);
        assert_eq!(
            v.price,
            if mode == FdRebatePayoffMode::PayAtHit {
                3.
            } else {
                0.
            }
        );
    }
}

#[test]
fn heston_rebate_parity_uses_the_caller_mesh_for_survival() {
    let model = barrier_model();
    let option = ql_pde::FdHestonDoubleBarrierSpec {
        spot: 1.,
        strike: 1.10,
        option_type: OptionType::Call,
        barrier_lo: 0.95,
        barrier_hi: 1.25,
        rebate: 1.,
        rebate_timing: FdRebateTiming::RebateAtHit,
        barrier_type: FdDoubleBarrierType::KnockOut,
        expiry: 0.25,
        cash_dividends: vec![],
        model: model.clone(),
    };
    let scheme = AdiScheme::HundsdorferVerwer;
    let engine = FdHestonDoubleBarrierEngine::new(60, 101, 41, 2, scheme);
    let vanilla = FdHestonBarrierEngine::new(60, 101, 41, 2, scheme)
        .price_vanilla(1., 1.10, OptionType::Call, 0.25, &[], &model)
        .unwrap();
    let cash = FdHestonRebateEngine::new(
        60,
        101,
        41,
        2,
        scheme,
        FdRebatePayoffMode::QuantLibParityHelper,
    )
    .price_double(&option)
    .unwrap();
    let ko = engine.price(&option).unwrap();
    let ki = engine
        .price(&ql_pde::FdHestonDoubleBarrierSpec {
            barrier_type: FdDoubleBarrierType::KnockIn,
            ..option
        })
        .unwrap();
    assert_close(
        ko.price + ki.price,
        vanilla.price + cash.price,
        5e-6,
        "Heston in/out with rebates",
    );
}

#[test]
fn barrier_constant_surface_uses_the_actual_mesh_width_at_low_diffusion() {
    // The local volatility is 1%, but the mesh's reference quote is 20%.
    // A refinement in node count alone does not resolve the drift layer.
    let s = FdBsSingleBarrierSpec {
        spot: 1.,
        strike: 1.,
        barrier: 0.999,
        rebate: 1.,
        rebate_timing: FdRebateTiming::RebateAtHit,
        option_type: OptionType::Call,
        barrier_type: BarrierType::DownOut,
        expiry: 0.5,
        exercise: FdExerciseStyle::European,
        american_exercise_start: 0.,
        cash_dividends: vec![],
        process: FdBsProcessSpec::flat(0.03, 0.01, 0.2)
            .unwrap()
            .with_local_vol(Arc::new(|_, _| 0.01), None),
    };
    for nx in [101, 301] {
        let cash = FdBlackScholesRebateEngine::new(
            200,
            nx,
            2,
            Fd1dScheme::TrBdf2,
            FdRebatePayoffMode::PayAtHit,
        );
        let hit = cash.price_single(&s).unwrap();
        assert_close(hit.price, 0.66180089560486, 2e-5, "inverse Gaussian hit");
    }
}

fn cash_date_put(t: f64) -> FdBsSingleBarrierSpec {
    FdBsSingleBarrierSpec {
        spot: 100.,
        strike: 110.,
        barrier: 90.,
        barrier_type: BarrierType::DownIn,
        rebate: 0.,
        rebate_timing: FdRebateTiming::RebateAtHit,
        option_type: OptionType::Put,
        expiry: 1.,
        exercise: FdExerciseStyle::Bermudan(vec![t]),
        american_exercise_start: 0.,
        cash_dividends: vec![(t, 20.)],
        process: FdBsProcessSpec::flat(0.05, 0., 0.005).unwrap(),
    }
}

#[test]
fn a_live_bermudan_put_decides_before_the_cash_jump() {
    let engine = FdBlackScholesBarrierEngine::new(160, 401, 2, Fd1dScheme::default());
    for t in [0., 0.25] {
        // With the strike well above the near-deterministic stock, the
        // cum right is worth less than waiting for the dividend and expiry.
        let hold = 110. * (-0.05_f64).exp() - 100. + 20. * (-0.05_f64 * t).exp();
        let now = 130. * (-0.05_f64 * t).exp() - 100.;
        let spec = cash_date_put(t);
        let price = |s: &_| engine.price_single(s).unwrap().price;
        assert_close(price(&spec), now, 0.006, "first activation after cash");
        for (exercise, target) in [
            (spec.exercise.clone(), hold),
            (FdExerciseStyle::American, now),
        ] {
            let vanilla = engine
                .price_vanilla(
                    100.,
                    110.,
                    OptionType::Put,
                    1.,
                    &exercise,
                    0.,
                    &spec.cash_dividends,
                    &spec.process,
                )
                .unwrap();
            assert_close(vanilla.price, target, 0.006, "vanilla");
            for (barrier_type, barrier) in [
                (BarrierType::UpOut, 135.),
                (BarrierType::DownIn, 105.),
                (BarrierType::UpIn, 100.25),
            ] {
                // With a quarter to the payment, the drift takes the stock
                // through the upper knock-in well before the jump.
                if t == 0. && barrier_type == BarrierType::UpIn {
                    continue;
                }
                let s = FdBsSingleBarrierSpec {
                    barrier_type,
                    barrier,
                    exercise: exercise.clone(),
                    ..spec.clone()
                };
                assert_close(price(&s), target, 0.006, "live barrier");
            }
        }
    }
}

#[test]
fn a_today_bermudan_right_is_spent_even_if_the_jump_liquidates_the_stock() {
    let engine = FdBlackScholesBarrierEngine::default();
    let process = FdBsProcessSpec::flat(0.05, 0., 0.2).unwrap();
    for (dates, pay) in [(vec![0.], 1.), (vec![0.5, 0.], 0.5)] {
        let exercise = FdExerciseStyle::Bermudan(dates);
        let v = engine
            .price_vanilla(
                100.,
                110.,
                OptionType::Put,
                1.,
                &exercise,
                0.,
                &[(0., 101.)],
                &process,
            )
            .unwrap();
        assert_close(
            v.price,
            110. * (-0.05_f64 * pay).exp(),
            1e-12,
            "absorbed stock",
        );
    }
}

#[test]
fn invalid_exercise_times_fail_before_immediate_barrier_resolution() {
    let engine = FdBlackScholesBarrierEngine::default();
    for (exercise, start) in [
        (FdExerciseStyle::Bermudan(vec![1.0_f64.next_up()]), 0.),
        (FdExerciseStyle::American, -0.01),
        (FdExerciseStyle::American, 1.01),
    ] {
        let spec = FdBsSingleBarrierSpec {
            barrier: 105.,
            barrier_type: BarrierType::DownOut,
            exercise,
            american_exercise_start: start,
            ..cash_date_put(0.)
        };
        let v = engine.price_vanilla(
            100.,
            110.,
            OptionType::Put,
            1.,
            &spec.exercise,
            start,
            &[],
            &spec.process,
        );
        assert!(matches!(v, Err(PdeError::InvalidParameters(_))), "{v:?}");
        let v = engine.price_single(&spec);
        assert!(matches!(v, Err(PdeError::InvalidParameters(_))), "{v:?}");
    }
}

#[test]
fn curve_knots_split_dated_forward_variance_before_rounding() {
    let d = |i| Date::from_ymd(2024, 1, 1).unwrap().add_days(i);
    let curve = EquityDiscountCurve::new(
        d(0),
        DayCounter::Act365Fixed,
        vec![(d(2), 1.), (d(3), 1.), (d(101), 1.)],
    )
    .unwrap();
    let market = DatedEquityMarket {
        risk_free: curve.clone(),
        carry: curve,
        variance: EquityVarianceCurve::new(
            d(0),
            DayCounter::Act365Fixed,
            vec![(d(1), 1e16), (d(101), 1e16 + 2.)],
        )
        .unwrap(),
    };
    let (process, _) = FdBsProcessSpec::from_dated_market(&market, d(0), d(101)).unwrap();
    // Two variance units in 100 days. An unrelated discount knot cannot
    // move the variance of one day to a later interval.
    for (a, b) in [(1., 2.), (1., 3.), (1.5, 4.), (2., 101.)] {
        assert_close(
            process.forward_variance_rate(a / 365., b / 365.),
            7.3,
            1e-12,
            "annualized interval variance",
        );
    }
}

#[test]
fn black_scholes_process_rejects_unrepresentable_annual_rates() {
    for vol in [1e-200, 1e200] {
        assert!(matches!(
            FdBsProcessSpec::flat(0., 0., vol),
            Err(PdeError::InvalidParameters(_))
        ));
    }
    let start = Date::EPOCH;
    let end = start.add_days(1);
    let dc = DayCounter::Act365Fixed;
    let curve =
        EquityDiscountCurve::from_log_discounts(start, dc.clone(), vec![(end, -1e307)]).unwrap();
    let market = DatedEquityMarket {
        risk_free: curve.clone(),
        carry: curve,
        variance: EquityVarianceCurve::new(start, dc, vec![(end, 0.01)]).unwrap(),
    };
    assert!(matches!(
        FdBsProcessSpec::from_dated_market(&market, start, end),
        Err(PdeError::InvalidParameters(_))
    ));
}
