mod common;
use common::near;
use ql_rates::{
    ForwardDynamics, ForwardEvolution, ForwardScheme, ForwardStep, MarketExerciseKind,
    MarketExerciseRight as Right, MarketExerciseSwap, MarketExerciseTerms as Terms,
    MarketModelPath, MarketStoppingPolicy, TenorEvolutionGrid,
};

use ql_rates::{MarketModelDriver, SwapRateStep, TenorCurve, TerminalForwardScheme};

fn schedule(
    times: &[f64],
    obs: &[f64],
    tau: &[f64],
    num: &[usize],
    roots: &[Vec<f64>],
) -> ForwardEvolution<f64> {
    let grid = TenorEvolutionGrid::new(times, obs).unwrap();
    let steps = roots
        .iter()
        .zip(grid.first_alive())
        .zip(num)
        .map(|((v, &i), &b)| {
            ForwardStep::new(tau, ForwardDynamics::Normal, v.len() / tau.len(), v, i, b).unwrap()
        })
        .collect();
    grid.bind(steps).unwrap()
}

#[test]
fn explicit_never_and_exercise_election_match_physical_cancellation_at_zero_vol() {
    let t = [0., 0.5, 1., 1.5];
    let tau = [0.5; 3];
    let f = [0.04; 3];
    let model = schedule(&t, &[0.5, 1.], &tau, &[1, 3], &[vec![0.; 3], vec![0.; 3]]);
    let initial = MarketModelPath::new(&t, &tau, &f, 1.).unwrap();
    for kind in [
        MarketExerciseKind::EnterCash,
        MarketExerciseKind::EnterPhysical,
        MarketExerciseKind::Cancel,
    ] {
        let c = MarketExerciseSwap::new(
            Terms {
                kind,
                pay_fixed: kind != MarketExerciseKind::Cancel,
                notional: 1.,
                strike: 0.03,
                first_reset: 0,
            },
            &tau,
            &tau,
            &[
                Right {
                    notice: 0,
                    effective: 0,
                    fee: 0.010,
                },
                Right {
                    notice: 1,
                    effective: 1,
                    fee: 0.,
                },
            ],
        )
        .unwrap();
        let p = MarketStoppingPolicy::train(
            &initial,
            &model,
            &c,
            ForwardScheme::PredictorCorrector,
            5,
            17,
        )
        .unwrap();
        assert_eq!(p.regression_rank(0).unwrap(), 0);
        let price = p.price(4, 26).unwrap();
        let dual = p.dual(4, 2, 26, 34).unwrap();
        assert_eq!(price, dual.policy);
        assert_eq!(price.exercise_probabilities, vec![0., 1.]);
        let want = if kind == MarketExerciseKind::Cancel {
            -0.005 / 1.02
        } else {
            0.005 * (1. / 1.02_f64.powi(2) + 1. / 1.02_f64.powi(3))
        };
        for v in [
            price.mark,
            price.physical,
            dual.upper,
            dual.perfect_foresight,
        ] {
            near(v.mean, want, 5e-16);
            assert_eq!(v.standard_error, 0.);
        }
        near(dual.gap.mean, 0., 5e-16);
    }
    let empty = MarketExerciseSwap::new(
        Terms {
            kind: MarketExerciseKind::EnterPhysical,
            pay_fixed: true,
            notional: 1.,
            strike: 0.01,
            first_reset: 0,
        },
        &tau,
        &tau,
        &[],
    )
    .unwrap();
    let p =
        MarketStoppingPolicy::train(&initial, &model, &empty, ForwardScheme::Euler, 1, 1).unwrap();
    let v = p.dual(2, 1, 2, 3).unwrap();
    assert!(v.policy.exercise_probabilities.is_empty());
    assert_eq!(v.upper.mean, 0.);
    assert_eq!(v.policy.physical.mean, 0.);
}

#[test]
fn restart_begins_at_next_slab_and_estimates_analytic_terminal_caplet() {
    let t = [0.3, 0.8, 1.3];
    let tau = [0.5; 2];
    let f = [0.02; 2];
    let discount = 0.987;
    let model = schedule(&t, &t[..2], &tau, &[2, 2], &[vec![0., 0.], vec![0., 0.08]]);
    let initial = MarketModelPath::new(&t, &tau, &f, discount).unwrap();
    let c = MarketExerciseSwap::new(
        Terms {
            kind: MarketExerciseKind::EnterPhysical,
            pay_fixed: true,
            notional: 1.,
            strike: 0.02,
            first_reset: 1,
        },
        &[0.5],
        &[0.5],
        &[
            Right {
                notice: 0,
                effective: 1,
                fee: 0.,
            },
            Right {
                notice: 1,
                effective: 1,
                fee: 0.,
            },
        ],
    )
    .unwrap();
    let pol = MarketStoppingPolicy::train(
        &initial,
        &model,
        &c,
        ForwardScheme::PredictorCorrector,
        256,
        123,
    )
    .unwrap();
    let out = pol.dual(2048, 8, 211, 451).unwrap();
    assert_eq!(pol.price(2048, 211).unwrap(), out.policy);
    let net = discount / 1.01_f64.powi(2) * 0.5 * 0.08 / std::f64::consts::TAU.sqrt();
    for v in [out.policy.mark, out.policy.physical, out.upper] {
        assert!(
            (v.mean - net).abs() < 5. * v.standard_error,
            "{v:?} vs {net}"
        );
    }
    near(out.perfect_foresight.mean, out.policy.mark.mean, 1e-14);
    near(out.gap.mean, out.upper.mean - out.policy.mark.mean, 3e-16);
    assert!(out.upper.standard_error < 0.6 * out.policy.mark.standard_error);
    assert!(pol.price(2, 123).is_err());
    assert!(pol.dual(2, 1, 123, 977).is_err());
    assert!(pol.dual(2, 1, 1, 123).is_err());
    assert!(pol.dual(2, 1, 8, 8).is_err());
    assert!(pol.dual(2, 0, 8, 7).is_err());
    assert!(pol.price(1, 8).is_err());
    // A finite nested MC estimate is not a pathwise bound: keep the sign.
    assert!((101..125).any(|s| pol.dual(4, 1, 47, s).unwrap().gap.mean < 0.));
}

#[test]
fn redundant_curve_factors_have_finite_frozen_decisions_on_independent_paths() {
    let t = [0.25, 0.5, 1., 1.75];
    let tau = [0.25, 0.50, 0.75];
    let f = [0.013, 0.024, 0.017];
    let initial = MarketModelPath::new(&t, &tau, &f, 0.99).unwrap();
    let rows = vec![
        vec![0.004, 0.004, 0.004],
        vec![0., 0.007, 0.009],
        vec![0., 0., 0.01],
    ];
    let model = schedule(&t, &t[..3], &tau, &[2, 1, 3], &rows);
    let c = MarketExerciseSwap::new(
        Terms {
            kind: MarketExerciseKind::EnterPhysical,
            pay_fixed: true,
            notional: 100.,
            strike: 0.016,
            first_reset: 0,
        },
        &tau,
        &tau,
        &[
            Right {
                notice: 0,
                effective: 0,
                fee: 0.,
            },
            Right {
                notice: 1,
                effective: 1,
                fee: 0.,
            },
            Right {
                notice: 2,
                effective: 2,
                fee: 0.,
            },
        ],
    )
    .unwrap();
    let pol =
        MarketStoppingPolicy::train(&initial, &model, &c, ForwardScheme::Euler, 512, 189).unwrap();
    assert!(pol.regression_rank(0).unwrap() > 0);
    let out = pol.dual(256, 8, 311, 518).unwrap();
    near(out.gap.mean, out.upper.mean - out.policy.mark.mean, 3e-14);
    assert!(out.policy.mark.mean > 0.);
    assert!(out.perfect_foresight.mean >= out.policy.mark.mean);
    assert!(out.policy.exercise_probabilities.iter().sum::<f64>() <= 1.);
    assert_eq!(pol.price(256, 311).unwrap(), out.policy);
    assert!(pol.elect(&initial, 0).is_err());
    // A finite criterion: bounds concern expectations, never individual paths.
    assert!(out.gap.mean >= -5. * out.gap.standard_error);
}

#[test]
fn exact_zero_time_first_notice_and_fee_match_direct_nested_samples() {
    let t = [0., 0.5, 1.];
    let tau = [0.5; 2];
    let f = [0.02; 2];
    let rr = 0.08;
    let model = schedule(&t, &[0.5], &tau, &[2], &[vec![0., rr]]);
    let init = MarketModelPath::new(&t, &tau, &f, 1.).unwrap();
    let contract = MarketExerciseSwap::new(
        Terms {
            kind: MarketExerciseKind::EnterCash,
            pay_fixed: true,
            notional: 1.,
            strike: 0.02,
            first_reset: 1,
        },
        &[0.5],
        &[0.5],
        &[
            Right {
                notice: 0,
                effective: 1,
                fee: -0.005,
            },
            Right {
                notice: 1,
                effective: 1,
                fee: 0.,
            },
        ],
    )
    .unwrap();
    let p = MarketStoppingPolicy::train(&init, &model, &contract, ForwardScheme::Euler, 512, 3)
        .unwrap();
    assert!(!p.elect(&init, 0).unwrap());
    let (n, rep) = (60, 5);
    let q = p.dual(n, rep, 5, 7).unwrap();
    let num = 1. / 1.01_f64.powi(2);
    let z =
        |seed, j| 0.5 * rr * num * ql_math::PhiloxRng::new(seed).normal4(j as u64, 0)[0].max(0.);
    let (mut lower, mut upper) = (0., 0.);
    for i in 0..n {
        lower += z(5, i);
        let mean = (0..rep).map(|l| z(7, (2 * i + 1) * rep + l)).sum::<f64>() / rep as f64;
        upper += 0.005_f64.max(mean);
    }
    near(q.policy.mark.mean, lower / n as f64, 1e-15);
    near(q.upper.mean, upper / n as f64, 1e-15);
    near(q.gap.mean, (upper - lower) / n as f64, 1e-15);
    let wrong = MarketModelPath::new(&t, &[0.4, 0.6], &f, 1.).unwrap();
    assert!(p.elect(&wrong, 0).is_err());
    assert!(
        MarketStoppingPolicy::train(&wrong, &model, &contract, ForwardScheme::Euler, 2, 17)
            .is_err()
    );
}

#[test]
fn redundant_regressors_recover_a_replicable_currency_continuation() {
    let t = [0.25, 0.75, 1.25];
    let tau = [0.5; 2];
    let f = [0.02; 2];
    let model = schedule(&t, &t[..2], &tau, &[2, 2], &[vec![0., 0.02], vec![0., 0.]]);
    let init = MarketModelPath::new(&t, &tau, &f, 0.973).unwrap();
    let swap = MarketExerciseSwap::new(
        Terms {
            kind: MarketExerciseKind::EnterCash,
            pay_fixed: true,
            notional: 10.,
            strike: -0.2,
            first_reset: 1,
        },
        &[0.5],
        &[0.5],
        &[
            Right {
                notice: 0,
                effective: 1,
                fee: 0.,
            },
            Right {
                notice: 1,
                effective: 1,
                fee: 0.,
            },
        ],
    )
    .unwrap();
    let p = MarketStoppingPolicy::train(
        &init,
        &model,
        &swap,
        ForwardScheme::PredictorCorrector,
        256,
        11,
    )
    .unwrap();
    let rank = p.regression_rank(0).unwrap();
    assert!((1..14).contains(&rank));
    for z in [-1.4, -0.23, 0.9, 1.6] {
        let mut path = init.clone();
        path.advance(
            t[0],
            &model.steps()[0],
            &[z],
            ForwardScheme::PredictorCorrector,
        )
        .unwrap();
        // Last F is driftless and deterministic after this notice; today's swap
        // is the future exercise cash, in the same terminal bond units.
        near(
            p.continuation_pv(&path, 0).unwrap(),
            swap.exercise_pv(&path, 0).unwrap(),
            1e-11,
        );
    }
}

#[test]
fn independent_factor_blocks_are_consumed_once_on_each_subinterval() {
    let t = [0.2_f64, 0.4, 0.6, 0.8, 1., 1.5];
    let tau = [0.2, 0.2, 0.2, 0.2, 0.5];
    let f = [0.02; 5];
    let obs = [0.05, 0.2, 0.3, 0.4, 0.6, 0.8, 1.];
    let ranks = [5, 2, 1, 3, 5, 4, 2];
    let roots = ranks
        .iter()
        .enumerate()
        .map(|(h, &k)| {
            let mut r = vec![0.; 5 * k];
            for j in 0..k {
                r[4 * k + j] = 0.003 * (1 + h) as f64 / (1 + j) as f64
                    * if (h + j) % 2 == 0 { 1. } else { -1. };
            }
            r
        })
        .collect::<Vec<_>>();
    let model = schedule(&t, &obs, &tau, &[5; 7], &roots);
    let initial = MarketModelPath::new(&t, &tau, &f, 0.99).unwrap();
    let swap = MarketExerciseSwap::new(
        Terms {
            kind: MarketExerciseKind::EnterCash,
            pay_fixed: true,
            notional: 1.,
            strike: 0.02,
            first_reset: 4,
        },
        &[0.5],
        &[0.5],
        &[Right {
            notice: 4,
            effective: 4,
            fee: 0.,
        }],
    )
    .unwrap();
    let p =
        MarketStoppingPolicy::train(&initial, &model, &swap, ForwardScheme::Euler, 3, 12).unwrap();
    let num = 0.99 / tau.iter().map(|t| 1. + 0.02 * t).product::<f64>();
    let noise = ql_math::PhiloxRng::new(283);
    let mut expected = 0.;
    for path in 0..31 {
        let mut inn = 0.;
        let mut offset = 0;
        for (h, &k) in ranks.iter().enumerate() {
            for j in 0..k {
                inn += roots[h][4 * k + j] * noise.normal4(path, offset + (j / 4) as u32)[j % 4];
            }
            offset += k.div_ceil(4) as u32;
        }
        expected += num * 0.5 * inn.max(0.);
    }
    let val = p.price(31, 283).unwrap();
    near(val.mark.mean, expected / 31., 2e-16);
    near(val.physical.mean, val.mark.mean, 2e-16);
}

#[test]
fn nested_policy_restarts_swap_dynamics_not_a_frozen_forward_or_reused_slab() {
    let t = [0.20_f64, 0.65, 0.95, 1.40, 1.80];
    let tau: Vec<_> = t.windows(2).map(|p| p[1] - p[0]).collect();
    let f = [0.010, 0.018, 0.027, 0.020];
    let d = [0.035, 0.040, 0.050, 0.035];
    let b = [3, 1, 3, 4];
    let cv = TenorCurve::from_forwards(&tau, &f).unwrap();
    let init = MarketModelPath::new(&t, &tau, &f, 0.993).unwrap();
    let grid = TenorEvolutionGrid::new(&t, &t[..4]).unwrap();
    let mut swap = Vec::new();
    let mut frozen = Vec::new();
    let law = ForwardDynamics::DisplacedLognormal(d.to_vec());
    for (h, &bond) in b.iter().enumerate() {
        let mut r = vec![0.; 8];
        if h > 0 {
            for i in h..4 {
                for j in 0..2 {
                    r[2 * i + j] = 0.063 * (((i * 3 + j * 5 + h) % 9) as f64 - 3.);
                }
            }
        }
        let fw = cv
            .constant_maturity_to_forward_factor_root(h, 2, 2, &r, &law, &law)
            .unwrap();
        swap.push(SwapRateStep::constant_maturity(&tau, &d, 2, &r, h, bond, 2).unwrap());
        frozen.push(ForwardStep::new(&tau, law.clone(), 2, &fw, h, bond).unwrap());
    }
    let fw = grid.clone().bind(frozen).unwrap();
    let cm = grid.bind_swap_rates(swap).unwrap();
    let cs = MarketExerciseSwap::new(
        Terms {
            kind: MarketExerciseKind::EnterCash,
            pay_fixed: true,
            notional: 1.,
            strike: 0.018,
            first_reset: 2,
        },
        &tau[2..],
        &tau[2..],
        &[
            Right {
                notice: 0,
                effective: 2,
                fee: 2.,
            },
            Right {
                notice: 2,
                effective: 2,
                fee: 0.,
            },
        ],
    )
    .unwrap();
    let scheme = ForwardScheme::PredictorCorrector;
    let paths = 64;
    let rep = 5;
    let p = MarketStoppingPolicy::train_driver(
        &init,
        MarketModelDriver::SwapRate(&cm, scheme),
        &cs,
        256,
        57,
    )
    .unwrap();
    let q = p.dual(paths, rep, 71, 81).unwrap();
    let direct = |rng: ql_math::PhiloxRng, id: usize| {
        let mut path = init.clone();
        for (h, &end) in t.iter().enumerate().take(3) {
            let z = rng.normal4(id as u64, h as u32);
            path.advance_swap_rates(end, &cm.steps()[h], &z[..2], scheme)
                .unwrap();
        }
        path.annuity_pv(2, 4).unwrap() * (path.swap_rate(2, 4).unwrap() - 0.018).max(0.)
    };
    let (mut lower, mut upper) = (0., 0.);
    for i in 0..paths {
        lower += direct(ql_math::PhiloxRng::new(71), i);
        // Entire first slab is deterministic; only the second right has an innovation.
        for j in 0..rep {
            upper += direct(ql_math::PhiloxRng::new(81), (2 * i + 1) * rep + j);
        }
    }
    near(q.policy.mark.mean, lower / paths as f64, 1e-15);
    near(q.upper.mean, upper / (rep * paths) as f64, 1e-15);
    let alternative = MarketStoppingPolicy::train(&init, &fw, &cs, scheme, 256, 57)
        .unwrap()
        .price(paths, 71)
        .unwrap();
    assert!(
        (alternative.mark.mean - q.policy.mark.mean).abs() > 1e-5,
        "an initial Jacobian matches instantaneous loadings, not the nonlinear evolution"
    );
}

#[test]
fn forward_adapter_and_span_one_policy_are_identical_and_terminal_schemes_are_live() {
    let t = [0.3_f64, 0.7, 1.2, 1.9];
    let tau = [0.4, 0.5, 0.7];
    let f = [0.02, 0.031, 0.011];
    let ds = [0.04; 3];
    let init = MarketModelPath::new(&t, &tau, &f, 0.99).unwrap();
    let g = TenorEvolutionGrid::new(&t, &t[..3]).unwrap();
    let mut fw = vec![];
    let mut sw = vec![];
    for h in 0..3 {
        let r: Vec<_> = (0..3)
            .map(|i| {
                if i >= h {
                    0.12 + 0.07 * ((i + 2 * h) % 3) as f64
                } else {
                    0.
                }
            })
            .collect();
        fw.push(
            ForwardStep::new(
                &tau,
                ForwardDynamics::DisplacedLognormal(ds.to_vec()),
                1,
                &r,
                h,
                3,
            )
            .unwrap(),
        );
        sw.push(SwapRateStep::constant_maturity(&tau, &ds, 1, &r, h, 3, 1).unwrap());
    }
    let fw = g.clone().bind(fw).unwrap();
    let sw = g.bind_swap_rates(sw).unwrap();
    let cash = MarketExerciseSwap::new(
        Terms {
            kind: MarketExerciseKind::EnterPhysical,
            pay_fixed: true,
            notional: 1.,
            strike: 0.022,
            first_reset: 0,
        },
        &tau,
        &tau,
        &[
            Right {
                notice: 0,
                effective: 0,
                fee: 0.,
            },
            Right {
                notice: 1,
                effective: 1,
                fee: 0.,
            },
        ],
    )
    .unwrap();
    let sc = ForwardScheme::PredictorCorrector;
    let old = MarketStoppingPolicy::train(&init, &fw, &cash, sc, 100, 2).unwrap();
    for drv in [
        MarketModelDriver::Forward(&fw, sc),
        MarketModelDriver::SwapRate(&sw, sc),
    ] {
        let p = MarketStoppingPolicy::train_driver(&init, drv, &cash, 100, 2).unwrap();
        assert_eq!(p.dual(36, 4, 5, 7).unwrap(), old.dual(36, 4, 5, 7).unwrap());
    }
    let one = MarketExerciseSwap::new(
        Terms {
            kind: MarketExerciseKind::EnterCash,
            pay_fixed: true,
            notional: 1.,
            strike: 0.023,
            first_reset: 1,
        },
        &tau[1..],
        &tau[1..],
        &[Right {
            notice: 1,
            effective: 1,
            fee: 0.,
        }],
    )
    .unwrap();
    let scheme = TerminalForwardScheme::IterativeBalland;
    let policy = MarketStoppingPolicy::train_driver(
        &init,
        MarketModelDriver::Terminal(&fw, scheme),
        &one,
        3,
        7,
    )
    .unwrap();
    let mut expect = 0.;
    for i in 0..41 {
        let mut path = init.clone();
        for (h, &end) in t[..2].iter().enumerate() {
            let z = ql_math::PhiloxRng::new(9).normal4(i, h as u32)[0];
            path.advance_terminal(end, &fw.steps()[h], &[z], scheme)
                .unwrap();
        }
        expect += one.reward(&path, 0).unwrap();
    }
    near(policy.price(41, 9).unwrap().mark.mean, expect / 41., 2e-16);
}

#[test]
fn standard_errors_and_marks_are_homogeneous_across_cash_scales() {
    let t = [0.3, 0.8, 1.3];
    let tau = [0.5; 2];
    let f = [0.02; 2];
    let init = MarketModelPath::new(&t, &tau, &f, 0.99).unwrap();
    let model = schedule(
        &t,
        &t[..2],
        &tau,
        &[2, 2],
        &[vec![0., 0.015], vec![0., 0.07]],
    );
    let run = |amount: f64| {
        let c = MarketExerciseSwap::new(
            Terms {
                kind: MarketExerciseKind::EnterCash,
                pay_fixed: true,
                notional: amount,
                strike: 0.018,
                first_reset: 1,
            },
            &[0.5],
            &[0.5],
            &[Right {
                notice: 1,
                effective: 1,
                fee: 0.0004 * amount,
            }],
        )
        .unwrap();
        let p =
            MarketStoppingPolicy::train(&init, &model, &c, ForwardScheme::Euler, 3, 111).unwrap();
        let b = p.dual(40, 5, 222, 333).unwrap();
        (
            [
                b.policy.mark,
                b.policy.physical,
                b.upper,
                b.gap,
                b.perfect_foresight,
            ],
            b.policy.exercise_probabilities,
        )
    };
    let (base, elect) = run(1.);
    for scale in [1e-175, 1e175] {
        let (other, e) = run(scale);
        assert_eq!(e, elect);
        for (x, y) in other.into_iter().zip(base) {
            assert!(y.standard_error > 0. && x.standard_error > 0.);
            near(x.mean / scale, y.mean, 2e-15);
            near(x.standard_error / scale, y.standard_error, 2e-16);
        }
    }
}

#[test]
fn first_exercise_retains_a_small_coupon_above_the_fee() {
    let t = [0., 0.5, 1.];
    let tau = [0.5; 2];
    let initial = MarketModelPath::new(&t, &tau, &[0.; 2], 1.).unwrap();
    let model = schedule(&t, &[0.5], &tau, &[2], &[vec![0.; 2]]);
    let tiny = 2f64.powi(-61);
    let coupons = [-0.25, -2. * tiny].map(|fixed_rate| ql_rates::ExerciseSwapCoupon {
        notional: 1.,
        fixed_rate,
        fixed_accrual: 0.5,
        floating_accrual: 0.5,
    });
    for kind in [
        MarketExerciseKind::EnterCash,
        MarketExerciseKind::EnterPhysical,
    ] {
        let c = MarketExerciseSwap::from_coupons(
            kind,
            true,
            0,
            coupons.to_vec(),
            &[Right {
                notice: 0,
                effective: 0,
                fee: 0.125,
            }],
        )
        .unwrap();
        let policy =
            MarketStoppingPolicy::train(&initial, &model, &c, ForwardScheme::Euler, 2, 75).unwrap();
        assert!(policy.elect(&initial, 0).unwrap());
        let estimate = policy.dual(4, 2, 76, 77).unwrap();
        assert_eq!(estimate.policy.exercise_probabilities, vec![1.]);
        assert_eq!(estimate.policy.physical.mean, tiny);
        assert_eq!(estimate.policy.mark.mean, tiny);
        assert_eq!(estimate.upper.mean, tiny);
        assert_eq!(estimate.gap.mean, 0.);
    }
}

fn cancellation(coupons: &[f64], rights: &[Right]) -> MarketExerciseSwap {
    MarketExerciseSwap::from_coupons(
        MarketExerciseKind::Cancel,
        true,
        0,
        coupons
            .iter()
            .map(|&pv| ql_rates::ExerciseSwapCoupon {
                notional: 1.,
                fixed_rate: -2. * pv,
                fixed_accrual: 0.5,
                floating_accrual: 0.5,
            })
            .collect(),
        rights,
    )
    .unwrap()
}

#[test]
fn cancellation_retains_pre_effective_coupons_and_deducts_the_fee_once() {
    let t = [0., 0.5, 1.];
    let tau = [0.5; 2];
    let initial = MarketModelPath::new(&t, &tau, &[0.; 2], 1.).unwrap();
    let model = schedule(&t, &[0.5], &tau, &[2], &[vec![0.; 2]]);
    let tiny = 2f64.powi(-61);
    for fee in [0., tiny * 0.25, -tiny] {
        let c = cancellation(
            &[tiny, -0.125],
            &[Right {
                notice: 0,
                effective: 1,
                fee,
            }],
        );
        let policy =
            MarketStoppingPolicy::train(&initial, &model, &c, ForwardScheme::Euler, 2, 1).unwrap();
        let dual = policy.dual(3, 2, 2, 3).unwrap();
        assert_eq!(policy.price(3, 2).unwrap(), dual.policy);
        assert_eq!(dual.policy.exercise_probabilities, [1.]);
        for v in [
            dual.policy.mark,
            dual.policy.physical,
            dual.upper,
            dual.perfect_foresight,
        ] {
            assert_eq!(v.mean, tiny - fee);
            assert_eq!(v.standard_error, 0.);
        }
        assert_eq!(dual.gap.mean, 0.);
    }
}

#[test]
fn foresight_and_dual_resolve_a_smaller_retained_coupon_between_notices() {
    let t = [0., 0.5, 1., 1.5];
    let tau = [0.5; 3];
    let initial = MarketModelPath::new(&t, &tau, &[0.; 3], 1.).unwrap();
    let model = schedule(&t, &t[1..3], &tau, &[3; 2], &[vec![0.; 3], vec![0.; 3]]);
    let tiny = 2f64.powi(-61);
    let rights = [0, 1].map(|notice| Right {
        notice,
        effective: notice + 1,
        fee: 0.,
    });
    let c = cancellation(&[tiny, tiny, -0.125], &rights);
    let policy =
        MarketStoppingPolicy::train(&initial, &model, &c, ForwardScheme::Euler, 2, 1).unwrap();
    let dual = policy.dual(3, 2, 2, 3).unwrap();
    // The fitted incremental continuation ties the first reward in f64.
    assert_eq!(dual.policy.exercise_probabilities, [1., 0.]);
    assert_eq!(dual.policy.mark, dual.policy.physical);
    assert_eq!(dual.policy.mark.mean, tiny);
    assert_eq!(dual.upper.mean, 2. * tiny);
    assert_eq!(dual.perfect_foresight, dual.upper);
    assert_eq!(dual.gap.mean, tiny);
}

#[test]
fn nested_cancellation_uses_inner_innovations_below_the_swap_mark_spacing() {
    let t = [0., 0.5, 1., 1.5];
    let tau = [0.5; 3];
    let initial = MarketModelPath::new(&t, &tau, &[0.; 3], 1.).unwrap();
    let tiny = 2f64.powi(-61);
    let c = cancellation(
        &[tiny, -0.125, 0.],
        &[Right {
            notice: 1,
            effective: 1,
            fee: 0.,
        }],
    );
    for shock in [tiny, 2e-9] {
        let model = schedule(
            &t,
            &t[1..3],
            &tau,
            &[3; 2],
            &[vec![0., 0., 2. * shock], vec![0.; 3]],
        );
        let policy =
            MarketStoppingPolicy::train(&initial, &model, &c, ForwardScheme::Euler, 2, 1).unwrap();
        let dual = policy.dual(20, 5, 2, 3).unwrap();
        // Under the terminal measure the final normal forward is driftless.
        // The one-right upper reduces to each restart's conditional sample mean.
        let sample = |seed, i| {
            let floating = shock * ql_math::PhiloxRng::new(seed).normal4(i, 0)[0];
            let penultimate_bond = 1. + floating;
            (tiny + 0.125 * (penultimate_bond - 1.) - floating) / shock
        };
        let mut totals = [0.; 3];
        for i in 0..20 {
            let outer = sample(2, i);
            let inner = (0..5).map(|j| sample(3, 5 * i + j)).sum::<f64>() / 5.;
            totals[0] += outer;
            totals[1] += inner;
            totals[2] += inner - outer;
        }
        assert_eq!(dual.policy.physical.mean, tiny);
        assert_eq!(dual.policy.physical.standard_error, 0.);
        assert_eq!(dual.policy.mark, dual.perfect_foresight);
        for (v, sum) in [dual.policy.mark, dual.upper, dual.gap]
            .into_iter()
            .zip(totals)
        {
            near(v.mean / shock, sum / 20., 1e-15);
            assert!(v.standard_error > 0.);
        }
    }
}
