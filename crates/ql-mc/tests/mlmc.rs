use ql_mc::{
    MlmcConfig, MlmcError, adaptive_mlmc, adaptive_mlmc_with_cost, adaptive_mlmc_with_diagnostics,
    pilot_mlmc_with_cost, pilot_mlmc_with_work_limit, randomized_mlmc, unbiased_rmlmc,
};

#[test]
fn geometric_corrections_distinguish_bias_from_sampling_error() {
    let mut cfg = MlmcConfig {
        tolerance: 0.01,
        ..Default::default()
    };
    let correction = |level, _| 2_f64.powi(-(level as i32));
    for cap in [3, 10] {
        cfg.max_level = cap;
        let result = adaptive_mlmc_with_diagnostics(&cfg, correction).unwrap();
        assert_eq!(result.report.standard_error, 0.);
        assert_eq!(result.estimated_bias, 2. - result.report.estimate);
        assert_eq!(result.tolerance_met, cap == 10);
        assert_eq!(result.report.levels.last().unwrap().level, cap.min(8));
        assert_eq!(adaptive_mlmc(&cfg, correction).unwrap(), result.report);
    }
}

#[test]
fn allocation_tops_up_only_noisy_levels_and_reuses_pilots() {
    let cfg = MlmcConfig {
        tolerance: 0.1,
        min_samples: 16,
        seed: u64::MAX,
        ..Default::default()
    };
    let mut keys = std::collections::HashSet::new();
    let mut counts = [0; 3];
    let r = adaptive_mlmc(&cfg, |l, seed| {
        assert!(keys.insert(seed));
        counts[l] += 1;
        let sign = if counts[l] % 2 == 0 { 1. } else { -1. };
        [1e12 + sign, sign, 0.][l]
    })
    .unwrap();
    assert!(r.standard_error <= cfg.tolerance / 2_f64.sqrt());
    assert!(counts[0] > counts[1] && counts[1] > counts[2]);
    assert_eq!(counts[2], cfg.min_samples);
    assert_eq!(r.work, (counts[0] + 2 * counts[1] + 4 * counts[2]) as f64);
    for (level, n) in r.levels[..2].iter().zip(counts) {
        assert_eq!(level.samples, n);
        let exact = if n % 2 == 0 {
            n as f64 / (n - 1) as f64
        } else {
            (n + 1) as f64 / n as f64
        };
        assert!((level.variance - exact).abs() < 1e-4);
    }
}

#[test]
fn small_mean_updates_survive_large_cash_offsets() {
    let c = MlmcConfig {
        tolerance: 0.01,
        min_samples: 16,
        seed: 0,
        ..Default::default()
    };
    let run = |offset: f64| {
        adaptive_mlmc(&c, |l, seed| {
            if l > 0 {
                0.
            } else if seed % 2 == 0 {
                offset + 1.
            } else {
                offset - 1.
            }
        })
        .unwrap()
    };
    let a = run(0.);
    let b = run(1e12);
    assert_eq!(a.standard_error, b.standard_error);
    assert_eq!(a.estimate + 1e12, b.estimate);
    let cfg = MlmcConfig {
        min_samples: 128,
        ..c
    };
    let mut high = false;
    let r = randomized_mlmc(&cfg, |l, _| {
        high = !high;
        let p = 2_f64.powi(-((l + 1).min(cfg.max_level) as i32));
        p * if high { 1e16 + 2. } else { 1e16 }
    })
    .unwrap();
    assert!((r.standard_error - 1. / 127_f64.sqrt()).abs() < 1e-14);
}

#[test]
fn sample_means_keep_signed_residuals_within_each_level() {
    let values = [1e20, 1., -1e20];
    let mut pilot_draws = values.into_iter().cycle();
    let fixed =
        pilot_mlmc_with_cost(0, 3, 6., 7, |_, _| (pilot_draws.next().unwrap(), 1.)).unwrap();
    for pass in [fixed.pilot, fixed.production] {
        assert_eq!(pass.estimate, 1. / 3.);
        assert!((pass.standard_error / 1e20 - 1. / 3_f64.sqrt()).abs() < 1e-15);
    }

    let cfg = MlmcConfig {
        max_level: 1,
        min_samples: 8,
        tolerance: 1e21,
        seed: 7,
    };
    let mut draws = values.into_iter();
    let adaptive = adaptive_mlmc(&cfg, |_, _| draws.next().unwrap_or_default()).unwrap();
    assert_eq!(adaptive.estimate, 1. / 8.);
    // At level cap one each of the two outcomes has probability 1/2.
    let mut draws = values.into_iter();
    let single = randomized_mlmc(&cfg, |_, _| draws.next().unwrap_or_default() * 0.5).unwrap();
    assert_eq!(single.estimate, 1. / 16.);
}

#[test]
fn terminal_probability_and_raw_payoff_coupling() {
    let cfg = MlmcConfig {
        max_level: 3,
        min_samples: 8192,
        seed: u64::MAX,
        ..Default::default()
    };
    // Corrections equal to their sampling probabilities have zero variance.
    let p = |l: usize| 2_f64.powi(-((l + 1).min(cfg.max_level) as i32));
    let r = randomized_mlmc(&cfg, |l, _| p(l)).unwrap();
    assert_eq!((r.estimate, r.standard_error), (1., 0.));
    let mut work = 0;
    let mut coarse = None;
    let raw = unbiased_rmlmc(&cfg, |l, seed| {
        if let Some(expected) = coarse.take() {
            assert_eq!(expected, (l, seed));
        } else if l > 0 {
            coarse = Some((l - 1, seed));
        }
        work += 1 << l;
        (0..=l).map(p).sum::<f64>()
    })
    .unwrap();
    assert!(coarse.is_none());
    assert_eq!((raw.estimate, raw.standard_error), (1., 0.));
    assert_eq!(raw.work, work as f64);
    assert!(raw.work > r.work);
}

#[test]
fn randomized_level_is_independent_of_path_seed() {
    let cfg = MlmcConfig {
        max_level: 3,
        seed: 0,
        min_samples: 1 << 16,
        ..Default::default()
    };
    // E[P_3] = 0. Conditioning the payoff uniform on level zero breaks this.
    let r = unbiased_rmlmc(&cfg, |l, seed| {
        if l == 0 {
            seed as f64 / u64::MAX as f64
        } else {
            0.
        }
    })
    .unwrap();
    assert!(r.estimate.abs() < 5. * r.standard_error);
    // E[(Δ_L / p_L)^2] = E[U²] (1/p_0 + 1/p_1) = 2.
    assert!((r.standard_error * (cfg.min_samples as f64).sqrt() - 2_f64.sqrt()).abs() < 0.04);
}

#[test]
fn rejects_nonfinite_draws_and_unrepresentable_requests() {
    let mut c = MlmcConfig::default();
    assert_eq!(
        adaptive_mlmc(&c, |_, _| f64::NAN),
        Err(MlmcError::SamplingFailed)
    );
    assert_eq!(
        unbiased_rmlmc(&c, |_, _| f64::INFINITY),
        Err(MlmcError::SamplingFailed)
    );
    c.tolerance = 1e-100;
    assert!(adaptive_mlmc(&c, |_, seed| (seed % 2) as f64).is_err());
    c.max_level = 64;
    assert!(unbiased_rmlmc(&c, |_, _| unreachable!()).is_err());
    c.max_level = 2;
    c.min_samples = usize::MAX;
    assert!(adaptive_mlmc(&c, |_, _| unreachable!()).is_err());
}

#[test]
fn explicit_large_sample_counts_reach_the_sampler() {
    // An invalid first observation stops both runs before any bulk work.
    let cfg = MlmcConfig {
        min_samples: 1 + (1 << 24),
        ..Default::default()
    };
    assert_eq!(
        adaptive_mlmc(&cfg, |_, _| f64::NAN),
        Err(MlmcError::SamplingFailed)
    );
    assert_eq!(
        randomized_mlmc(&cfg, |_, _| f64::NAN),
        Err(MlmcError::SamplingFailed)
    );
}

#[test]
fn explicit_dyadic_work_preserves_draws_and_report() {
    let cfg = MlmcConfig {
        tolerance: 0.025,
        max_level: 5,
        ..Default::default()
    };
    let correction = |l, seed: u64| (seed as f64 / u64::MAX as f64) / (1_u64 << l) as f64;
    let mut draws = Vec::new();
    let expected = adaptive_mlmc_with_diagnostics(&cfg, |l, seed| {
        draws.push((l, seed));
        correction(l, seed)
    })
    .unwrap();
    let mut draws = draws.into_iter();
    let actual = adaptive_mlmc_with_cost(&cfg, |l, seed| {
        assert_eq!(draws.next(), Some((l, seed)));
        (correction(l, seed), (1_u64 << l) as f64)
    })
    .unwrap();
    assert!(draws.next().is_none());
    assert_eq!(actual, expected);
}

#[test]
fn allocation_uses_mean_work_and_accounts_for_every_draw() {
    let cfg = MlmcConfig {
        tolerance: 0.125,
        max_level: 1,
        min_samples: 16,
        seed: 7,
    };
    for unit in [1., 2_f64.powi(-600), 2_f64.powi(600)] {
        let mut counts = [0; 2];
        let run = adaptive_mlmc_with_cost(&cfg, |l, _| {
            counts[l] += 1;
            let sign = if counts[l] % 2 == 0 { 1. } else { -1. };
            let work = match l {
                0 if counts[l] <= cfg.min_samples => 16.,
                0 => 25.,
                _ => 1.,
            };
            (sign, work * unit)
        })
        .unwrap();
        // Both pilots have variance 16/15. Costs 16 and 1 favor level 1.
        assert_eq!(counts, [171, 683]);
        let base_work = (16. * 16. + 155. * 25.) * unit;
        assert_eq!(run.report.work, base_work + 683. * unit);
        assert_eq!(run.report.levels[0].cost, base_work / 171.);
        assert_eq!(run.report.levels[1].cost, unit);
        assert!(run.tolerance_met);
    }
}

#[test]
fn invalid_or_overflowing_work_fails_sampling() {
    let cfg = MlmcConfig::default();
    for work in [0., -1., f64::NAN, f64::INFINITY, f64::MAX, f64::MAX / 64.] {
        assert_eq!(
            adaptive_mlmc_with_cost(&cfg, |_, _| (0., work)),
            Err(MlmcError::SamplingFailed)
        );
    }
}

#[test]
fn pilot_allocation_rebalances_after_a_floor_and_excludes_planning_samples() {
    let mut calls = [0; 3];
    let run = pilot_mlmc_with_cost(2, 4, 100., 7, |l, _| {
        calls[l] += 1;
        let sign = if calls[l] % 2 == 0 { 1. } else { -1. };
        let cost = [1., 4., 1.][l];
        if calls[l] <= 4 {
            (100. + sign * [1., 4., 0.125][l], cost * (1. + sign / 2.))
        } else {
            ([3., 0., -1.][l] + sign, 2. * cost)
        }
    })
    .unwrap();
    // Pilot work 24 leaves 76. Fix level 2 at four draws, then divide
    // the remaining 72 by N1 = 2 N0 and N0 + 4 N1 = 72.
    assert_eq!(calls, [12, 20, 8]);
    assert!(run.pilot.levels.iter().all(|l| l.samples == 4));
    let production = run.production;
    assert!(production.levels.iter().map(|l| l.samples).eq([8, 16, 4]));
    assert_eq!(
        (run.pilot.work, run.planned_work, production.work),
        (24., 100., 152.)
    );
    assert!((production.estimate - 2.).abs() < 1e-14);
    let variance = 1. / 7. + 1. / 15. + 1. / 3.;
    assert!((production.standard_error.powi(2) - variance).abs() < 1e-14);
}

#[test]
fn pilot_and_production_streams_are_disjoint_and_repeatable() {
    let run = || {
        let mut keys = Vec::new();
        let result = pilot_mlmc_with_cost(3, 8, 257., u64::MAX, |l, key| {
            keys.push(key);
            (key as f64 / u64::MAX as f64, (l + 1) as f64)
        })
        .unwrap();
        assert_eq!(
            keys.iter().collect::<std::collections::HashSet<_>>().len(),
            keys.len()
        );
        assert_eq!(
            result.planned_work,
            result.pilot.work + result.production.work
        );
        assert!(result.planned_work <= 257.);
        (keys, result.pilot, result.production)
    };
    assert_eq!(run(), run());
}

#[test]
fn pilot_rounding_respects_work_units_and_breaks_ties_by_level() {
    let mut x = 1.;
    let just_short = pilot_mlmc_with_cost(0, 2, 54_f64.next_down(), 42, |_, _| {
        x = -x;
        (x, 6.)
    })
    .unwrap();
    assert_eq!(just_short.planned_work, 48.);
    // The cheaper next draw saves more per unit but leaves three units idle.
    let unequal = pilot_mlmc_with_cost(1, 2, 24., 42, |l, _| {
        x = -x;
        (x * [1.875, 1.][l], [4., 1.][l])
    })
    .unwrap();
    assert!(
        unequal
            .production
            .levels
            .iter()
            .map(|l| l.samples)
            .eq([3, 2])
    );
    assert_eq!(unequal.planned_work, 24.);
    for unit in [2_f64.powi(-500), 2_f64.powi(500)] {
        for (budget, counts) in [(8., [2, 2]), (9_f64.next_down(), [2, 2]), (9., [3, 2])] {
            // Equal pilot variance and cost. The product V*C is outside f64.
            let mut y = unit;
            let run = pilot_mlmc_with_cost(1, 2, budget * unit, 42, |_, _| {
                y = -y;
                (y, unit)
            })
            .unwrap();
            assert!(run.production.levels.iter().map(|l| l.samples).eq(counts));
            assert_eq!(run.planned_work, budget.floor() * unit);
        }
    }
}

#[test]
fn pilot_budget_boundary_and_invalid_inputs() {
    let offset = pilot_mlmc_with_cost(2, 2, 20., 1, |l, _| ([1e20, 1., -1e20][l], 1.)).unwrap();
    assert_eq!(
        (
            offset.pilot.estimate,
            offset.production.estimate,
            offset.planned_work
        ),
        (1., 1., 12.)
    );
    let mut costs = [1e307, 1e307, 8.5e307, 8.5e307].into_iter();
    assert_eq!(
        pilot_mlmc_with_cost(0, 2, 1e308, 1, |_, _| (0., costs.next().unwrap())),
        Err(MlmcError::SamplingFailed)
    );

    let constant = |_, _| (3., 2.);
    let exact = pilot_mlmc_with_cost(0, 2, 8., 1, constant).unwrap();
    assert_eq!(exact.production.levels[0].samples, 2);
    assert_eq!(exact.planned_work, 8.);
    assert!(pilot_mlmc_with_cost(0, 2, 8_f64.next_down(), 1, constant).is_err());
    // Exceed the total draw cap by one. Only the two pilots may run.
    let mut pilots = [0., 1.].into_iter();
    assert!(
        pilot_mlmc_with_cost(0, 2, 16_777_217., 1, |_, _| (pilots.next().unwrap(), 1.)).is_err()
    );
    assert_eq!(pilots.next(), None);
    for (level, pilot, budget) in [
        (64, 2, 1e6),
        (0, 1, 1e6),
        (1, usize::MAX, 1e6),
        (0, 2, 0.),
        (0, 2, f64::NAN),
        (0, 2, f64::INFINITY),
    ] {
        assert!(pilot_mlmc_with_cost(level, pilot, budget, 0, |_, _| unreachable!()).is_err());
    }
    for draw in [
        (f64::NAN, 1.),
        (1., 0.),
        (1., -1.),
        (1., f64::INFINITY),
        (1., f64::NAN),
    ] {
        assert!(pilot_mlmc_with_cost(0, 2, 8., 1, |_, _| draw).is_err());
    }
    let mut draws = 0;
    assert!(
        pilot_mlmc_with_cost(0, 2, 8., 1, |_, _| {
            draws += 1;
            (0., if draws > 2 { f64::NAN } else { 2. })
        })
        .is_err()
    );
}

#[test]
fn work_limit_matches_deterministic_costs_and_seed_streams() {
    let caps = [1, 3, 7];
    let mut keys = Vec::new();
    let expected = pilot_mlmc_with_cost(2, 4, 233., u64::MAX, |l, seed| {
        keys.push((l, seed));
        (seed as f64 / u64::MAX as f64, caps[l] as f64)
    })
    .unwrap();
    let mut keys = keys.into_iter();
    let actual = pilot_mlmc_with_work_limit(&caps, 4, 233, u64::MAX, |l, seed| {
        assert_eq!(keys.next(), Some((l, seed)));
        (seed as f64 / u64::MAX as f64, caps[l])
    })
    .unwrap();
    assert_eq!(keys.next(), None);
    assert_eq!(actual, expected);
}

#[test]
fn work_limit_spends_pilot_savings_and_fixes_production_counts() {
    for cost in [1, 4] {
        let mut calls = [0; 2];
        let run = pilot_mlmc_with_work_limit(&[1, 4], 2, 24, 42, |l, _| {
            calls[l] += 1;
            let sign = if calls[l] % 2 == 0 { 1. } else { -1. };
            (
                sign * [1., 2.][l],
                if l == 1 && calls[l] > 2 { cost } else { 1 },
            )
        })
        .unwrap();
        // Pilot costs four. Variance and cap both scale by four, so
        // the remaining twenty units reserve four draws on each level.
        assert_eq!(calls, [6, 6]);
        assert_eq!((run.pilot.work, run.planned_work), (4., 24.));
        assert_eq!(run.production.work, 4. * (1 + cost) as f64);
    }
}

#[test]
fn work_limit_preflights_both_phases_and_checks_every_draw() {
    const MAX: u64 = 1 << 53;
    for (caps, pilot, budget) in [
        (&[][..], 2, 8),
        (&[1; 65], 2, MAX),
        (&[1, 0], 2, 8),
        (&[1], 1, 8),
        (&[1], usize::MAX, MAX),
        (&[1, 4], 2, 19),
        (&[1], 2, MAX + 1),
        (&[u64::MAX, 2], 2, MAX),
        (&[1 << 62], 2, MAX),
    ] {
        assert!(pilot_mlmc_with_work_limit(caps, pilot, budget, 0, |_, _| unreachable!()).is_err());
    }
    for (fail_at, bad_cost) in [(1, 0), (2, 3), (3, 3), (4, 0)] {
        let mut calls = 0;
        let result = pilot_mlmc_with_work_limit(&[2], 2, 8, 0, |_, _| {
            calls += 1;
            (0., if calls == fail_at { bad_cost } else { 2 })
        });
        assert_eq!(result, Err(MlmcError::SamplingFailed));
        assert_eq!(calls, fail_at);
    }
    let exact =
        pilot_mlmc_with_work_limit(&[MAX / 256; 64], 2, MAX, 0, |_, _| (0., MAX / 256)).unwrap();
    assert_eq!(exact.pilot.work + exact.production.work, MAX as f64);
    // A third production draw costs one unit too much, even though
    // rounding MAX + 1 to f64 would put it exactly on the boundary.
    let cap = MAX / 5 + 1;
    let mut draws = [(1., cap), (-1., cap - 2), (1., cap), (-1., cap)].into_iter();
    let run = pilot_mlmc_with_work_limit(&[cap], 2, MAX, 0, |_, _| draws.next().unwrap()).unwrap();
    assert_eq!(run.planned_work, (4 * cap - 2) as f64);
    assert_eq!(draws.next(), None);
}

#[test]
fn sampling_radius_handles_unseen_events_and_odd_pair_counts() {
    let n = 65;
    let t = 100_f64.ln(); // five tails at alpha = 0.05
    let u = t / (2. * n as f64 * (n / 2) as f64);
    for hits in [0, 1, 32] {
        let mut draws = 0;
        let r = pilot_mlmc_with_work_limit(&[1], n, 130, 7, |_, _| {
            draws += 1;
            (f64::from(draws > n && draws <= n + hits), 1)
        })
        .unwrap();
        let k = hits as f64;
        let v = k * (65. - k) / (65. * 65. * 64.);
        let upper = v + (2. * v * u).sqrt() + u;
        let bernstein = (2. * t * upper).sqrt() + t / (3. * 65.);
        let expected = bernstein.min((t / 130.).sqrt());
        let radius = r.sampling_radius(&[1.], 0.05).unwrap();
        assert!((radius - expected).abs() < 2e-15);
        assert!(radius > r.production.standard_error);
        if hits == 0 {
            assert_eq!(r.production.standard_error, 0.);
            assert_eq!(r.sampling_radius(&[0.], 0.05), Ok(0.));
        } else {
            assert!(r.sampling_radius(&[0.], 0.05).is_err());
        }
    }
}

#[test]
fn sampling_radius_uses_level_widths_and_handles_extreme_units() {
    let r = pilot_mlmc_with_cost(1, 64, 256., 0, |_, _| (0., 1.)).unwrap();
    let radius = r.sampling_radius(&[1., 2.], 0.05).unwrap();
    let expected = (2_f64.sqrt() + 1. / 3.) * 100_f64.ln() / 32.;
    assert!((radius - expected).abs() < 2e-15);
    for unit in [2_f64.powi(1000), 2_f64.powi(-1000)] {
        assert_eq!(
            r.sampling_radius(&[unit, 2. * unit], 0.05),
            Ok(unit * radius)
        );
    }
    assert_eq!(r.sampling_radius(&[1., 2.], f64::from_bits(1)), Ok(3.));
    for alpha in [0., 1., f64::NAN, -0.01] {
        assert!(r.sampling_radius(&[1., 2.], alpha).is_err());
    }
    for widths in [&[1.][..], &[0., -1.], &[f64::NAN, 1.], &[1., f64::INFINITY]] {
        assert!(r.sampling_radius(widths, 0.05).is_err());
    }
}

#[test]
fn adaptive_allocations_use_standard_deviations_when_squared_cash_rounds_to_zero() {
    let run = |unit: f64| {
        let cfg = MlmcConfig {
            max_level: 2,
            min_samples: 16,
            tolerance: unit * 0.125,
            seed: 7,
        };
        let mut keys = Vec::new();
        let mut sign = unit;
        let result = adaptive_mlmc_with_diagnostics(&cfg, |level, key| {
            keys.push((level, key));
            if level == 0 {
                sign = -sign;
                sign
            } else {
                0.
            }
        })
        .unwrap();
        assert!(result.tolerance_met);
        assert!(result.report.standard_error > 0.);
        (keys, result.report.standard_error / unit)
    };
    let ordinary = run(1.);
    for scale in [2_f64.powi(-540), 2_f64.powi(-700), 2_f64.powi(-1000)] {
        assert_eq!(ordinary, run(scale));
    }
}

#[test]
fn adaptive_sum_preserves_small_corrections_between_cancelling_levels() {
    let cfg = MlmcConfig {
        max_level: 2,
        ..Default::default()
    };
    let result = adaptive_mlmc(&cfg, |l, _| [1e20, 1., -1e20][l]).unwrap();
    assert_eq!(result.estimate, 1.);
}

#[test]
fn randomized_opposite_finite_draws_need_no_unrepresentable_difference() {
    let cfg = MlmcConfig {
        max_level: 2,
        min_samples: 16,
        ..Default::default()
    };
    let mut large = 1e308;
    let report = randomized_mlmc(&cfg, |level, _| {
        large = -large;
        large * 2_f64.powi(-((level + 1).min(cfg.max_level) as i32))
    })
    .unwrap();
    assert!((report.estimate / 1e308).abs() < 2e-15);
    assert!((report.standard_error / 1e308 - 1. / 15_f64.sqrt()).abs() < 2e-15);
}
