use ql_mc::{MonteCarloMoments, SampleError, sample_moments::AntitheticStats};

#[test]
fn ordered_sum_exposes_separate_cash_and_rounding_residuals() {
    let mut sum = ql_mc::sample_moments::OrderedSum::default();
    sum.add(1e20);
    sum.add(2.);
    assert_eq!(sum.split_value(), (1e20, 2.));
    sum.add(-1e20);
    assert_eq!(sum.split_value(), (0., 2.));
    assert_eq!(sum.value(), 2.);

    // The second addition forces rescaling before cancellation.
    let mut large = ql_mc::sample_moments::OrderedSum::default();
    for x in [1e308, 1e308, 6., -1e308] {
        large.add(x);
    }
    assert_eq!(large.split_value(), (1e308, 6.));

    use ql_ad::{Real, TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(2.));
    let mut active = ql_mc::sample_moments::OrderedSum::default();
    for v in [TapeVar::from_f64(1e20), x, TapeVar::from_f64(-1e20)] {
        active.add(v);
    }
    let before = TapeScope::with_active(|t| t.len());
    let (main, residual) = active.split_value();
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert_eq!((main.val, residual.val), (0., 2.));
    assert_eq!(TapeScope::gradient_from(main + residual).gradient(x), 1.);
}

#[test]
fn discount_after_pairing_preserves_the_midpoint_and_its_residual() {
    let mut m = MonteCarloMoments::in_path_order();
    m.push_discounted_pair(f64::MAX, -f64::MAX, f64::MAX)
        .unwrap();
    assert_eq!(m.sample_mean(), Ok(0.));
    let big = 2_f64.powi(1000);
    let step = big - big.next_down();
    m.push_discounted_pair(big, -big.next_down(), 2_f64.powi(70))
        .unwrap();
    let expected = step * 2_f64.powi(68);
    assert_eq!(m.estimate(), Ok((expected, expected)));
    let before = m.estimate();
    assert_eq!(
        m.push_discounted_pair(f64::MAX, f64::MAX, 2.),
        Err(SampleError::Numerical)
    );
    assert_eq!(
        m.push_discounted_pair(1., -1., f64::NAN),
        Err(SampleError::NonFinite)
    );
    assert_eq!(m.estimate(), before);

    for discount in [0.97, 1., 1.7, 1e100] {
        let mut m = MonteCarloMoments::in_path_order();
        m.push_discounted_pair(1e100, 1., discount).unwrap();
        m.push_discounted_pair(-1e100, 0., discount).unwrap();
        assert_eq!(m.sample_mean(), Ok(0.25 * discount));
    }
    let mut tiny = MonteCarloMoments::default();
    tiny.push_discounted_pair(f64::from_bits(1), 0., big)
        .unwrap();
    assert_eq!(tiny.sample_mean(), Ok(2_f64.powi(-75)));
}

#[test]
fn path_moments_handle_overflowing_totals_and_pair_contrasts() {
    let estimate = |antithetic, paths: &[f64]| {
        let mut stats = AntitheticStats::new(antithetic);
        for &path in paths {
            stats.push(path).unwrap();
        }
        stats.finish().unwrap()
    };
    for paired in [false, true] {
        assert_eq!(estimate(paired, &[f64::MAX; 5]), (f64::MAX, 0.0));
    }
    let large = 7.5e307;
    let (mean, se) = estimate(true, &[large, large, -2.0 * large]);
    assert_eq!(mean, 0.0);
    assert!((se / large - 2.5_f64.sqrt()).abs() < 1e-14);
    let (mean, _) = estimate(true, &[1e308, 1e308, -1e308]);
    assert!((mean / 1e308 - 1.0 / 3.0).abs() < 1e-15);
    let tiny = f64::from_bits(1);
    assert_eq!(estimate(true, &[0.0, 0.0, tiny]), (0.0, tiny));
    let mut draws = [0.0; 19];
    for (i, pair) in draws.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let x = if i == 0 || i == 6 {
            f64::MAX
        } else {
            -f64::MAX
        };
        pair.copy_from_slice(&[x, -x]);
    }
    let (mean, se) = estimate(true, &draws);
    assert_eq!(mean, 0.0);
    assert!((se / (f64::MAX / 19.0) - 1.0).abs() < 1e-15);
}

#[test]
fn signed_replicates_keep_cash_units_without_squaring_cash() {
    for s in [1e-250, 1., 1e250] {
        let mut m = MonteCarloMoments::default();
        for v in [-3., 1., 2., 4.] {
            m.push(v * s).unwrap();
        }
        let (mean, se) = m.estimate().unwrap();
        assert!((mean / s - 1.).abs() < 1e-15);
        assert!((se / s - (26.0f64 / 12.).sqrt()).abs() < 1e-15);
    }
    let mut m = MonteCarloMoments::default();
    assert_eq!(m.estimate(), Err(SampleError::TooFew));
    assert_eq!(m.push(f64::NAN), Err(SampleError::NonFinite));
    assert_eq!(m.count(), 0);
    for v in [f64::MAX, -f64::MAX] {
        m.push(v).unwrap();
    }
    assert_eq!(m.estimate().unwrap(), (0., f64::MAX));
    let mut tiny = MonteCarloMoments::default();
    for _ in 0..4 {
        tiny.push(f64::from_bits(3)).unwrap();
    }
    assert_eq!(tiny.estimate().unwrap(), (f64::from_bits(3), 0.));
}

#[test]
fn replicate_se_is_invariant_to_a_large_common_cash_position() {
    // All values are exactly represented. For an even count the unbiased
    // sample variance of these 0/2 contrasts is n/(n-1).
    for n in [4, 8, 128] {
        for base in [0., 1e12, 1e15, 1e16] {
            let mut j = 0;
            let (mean, se) = ql_mc::rqmc_estimate_with_stderr(1, 1, n, 42, |_| {
                j += 1;
                base + if j % 2 == 0 { 2. } else { 0. }
            });
            assert_eq!(j, n);
            assert_eq!(mean, base + 1.);
            assert!(
                (se * (f64::from(n) - 1.).sqrt() - 1.).abs() < 1e-14,
                "n={n} base={base:e} got {se}"
            );
        }
    }
}

#[test]
fn antithetic_error_is_invariant_to_offsets_that_round_pair_midpoints() {
    let se = |base, n| {
        let mut stats = AntitheticStats::new(true);
        for i in 0..n {
            stats.push(base + if i % 4 == 1 { 2. } else { 0. }).unwrap();
        }
        stats.finish().unwrap().1
    };
    // The true pair means differ by one even when the first midpoint
    // rounds to the common offset.
    assert_eq!(se(0., 4), 0.5);
    for n in [3, 4, 7, 8, 128] {
        assert_eq!(se(1e16, n), se(0., n));
    }
}

#[test]
fn antithetic_means_check_cash_spread_before_pair_weighting() {
    let base = 1e16 + 2000.;
    for n in [254, 255] {
        let mut stats = AntitheticStats::new(true);
        let mut mean = ql_mc::sample_moments::AntitheticMean::new(true);
        for i in 0..n {
            let value = base + if i % 2 == 0 { 4. } else { 0. };
            stats.push(value).unwrap();
            mean.push(value);
        }
        assert_eq!(stats.finish().unwrap().0, base + 2.);
        assert_eq!(mean.finish().unwrap(), base + 2.);
    }
}

#[test]
fn signed_replicates_keep_their_net_cash_and_control_sensitivity() {
    use ql_ad::{Dual, Real, TapeScope};
    use ql_mc::sample_moments::AntitheticMean;
    fn signed<T: Real>(x: T, large: f64, paired: bool) -> T {
        let mut m = AntitheticMean::new(paired);
        for term in [x * large, x, -x * large] {
            m.push(term);
        }
        m.finish().unwrap()
    }
    for scale in [1e20, 1e308] {
        let mut m = MonteCarloMoments::default();
        for x in [scale, 1., -scale] {
            m.push(x).unwrap();
        }
        assert_eq!(m.sample_mean().unwrap(), 1. / 3.);
        assert_eq!(m.estimate().unwrap().0, 1. / 3.);
        let mut i = 0;
        let output = ql_mc::rqmc_estimate_with_stderr(1, 3, 2, 7, |_| {
            let value = [scale, 1., -scale][i % 3];
            i += 1;
            value
        });
        assert_eq!(output, (1. / 3., 0.));
        for paired in [false, true] {
            let mut stats = AntitheticStats::new(paired);
            for v in [scale, 1., -scale] {
                stats.push(v).unwrap();
            }
            assert_eq!(stats.finish().unwrap().0, 1. / 3.);
            assert_eq!(signed(1., scale, paired), 1. / 3.);
            let active = signed(Dual::<1>::variable(1., 0), scale, paired);
            assert_eq!(active.val, 1. / 3.);
            assert_eq!(active.d[0], 1. / 3.);
            let guard = TapeScope::guard();
            let x = TapeScope::with_active(|t| t.input(1.));
            let out = signed(x, scale, paired);
            assert_eq!(out.val, 1. / 3.);
            assert_eq!(TapeScope::gradient_from(out).gradient(x), 1. / 3.);
            drop(guard.stop());
        }
    }
}

#[test]
fn cancelled_cash_at_zero_keeps_active_lanes() {
    use ql_ad::Dual2;
    use ql_mc::sample_moments::AntitheticMean;
    let x = Dual2::<1>::variable(1., 0);
    for paired in [false, true] {
        let mut mean = AntitheticMean::new(paired);
        for term in [x * x * 1e20, x * x - 1., -x * x * 1e20] {
            mean.push(term);
        }
        let y = mean.finish().unwrap();
        assert_eq!(y.val, 0.);
        assert_eq!(y.d1[0], 2. / 3.);
        assert_eq!(y.d2[0][0], 2. / 3.);
    }
}

#[test]
fn single_antithetic_draw_retains_representable_subnormal_cash() {
    let v = f64::from_bits(1);
    let mut m = ql_mc::sample_moments::AntitheticMean::new(true);
    m.push(v);
    assert_eq!(m.finish().unwrap(), v);
}

#[test]
fn retained_rqmc_contrasts_across_rounded_net_means() {
    let b = 1e16;
    for (samples, expected) in [
        ([b, b, b, b + 2.], (b, 0.5)),
        ([1e20, 1., -1e20, 0.], (0.25, 5e19)),
    ] {
        let mut draws = samples.into_iter();
        let m = ql_mc::rqmc_estimate_with_stderr(1, 2, 2, 7, |_| draws.next().unwrap());
        assert_eq!(draws.len(), 0);
        assert_eq!(m, expected);
    }
}

#[test]
fn rejected_group_means_leave_the_sample_untouched() {
    let mut m = MonteCarloMoments::default();
    m.push_pair(1., 3.).unwrap();
    assert_eq!(m.push_pair(1., f64::INFINITY), Err(SampleError::NonFinite));
    assert_eq!(m.push_pair(f64::NAN, 1.), Err(SampleError::NonFinite));
    assert_eq!(
        m.push_replicate_mean(&MonteCarloMoments::default()),
        Err(SampleError::TooFew)
    );
    assert_eq!(m.count(), 1);
    assert_eq!(m.sample_mean(), Ok(2.));
    m.push_pair(f64::MAX, f64::MAX).unwrap();
    assert_eq!(m.sample_mean(), Ok(f64::MAX / 2.));
}

#[test]
fn retained_cash_is_divided_before_the_final_mean_rounding() {
    // Four upper values among six put the mean 2/3 of the way to upper.
    // Rounding the six-path sum first loses the last bit.
    let base = 1e12_f64;
    let upper = base.next_up();
    for paired in [false, true] {
        let mut m = MonteCarloMoments::default();
        let mut stats = AntitheticStats::new(paired);
        let mut active = ql_mc::sample_moments::AntitheticMean::new(paired);
        for x in [upper, upper, base] {
            for _ in 0..2 {
                stats.push(x).unwrap();
                active.push(ql_ad::Dual::<1>::variable(x, 0));
            }
            if paired {
                m.push_pair(x, x).unwrap();
            } else {
                m.push(x).unwrap();
                m.push(x).unwrap();
            }
        }
        assert_eq!(m.sample_mean(), Ok(upper));
        assert_eq!(stats.finish().unwrap().0, upper);
        assert_eq!(
            active.finish().unwrap().into_parts(),
            ql_ad::Dual::variable(upper, 0).into_parts()
        );
    }
}

#[test]
fn common_size_replicates_round_exact_halfway_means_to_even() {
    let b = 1.5_f64;
    let h = b.next_up() - b;
    // The four three-path nets have means at offsets 1, 4/3, -1
    // and -10/3 ulps. Across all twelve paths the offset is exactly -1/2.
    let offsets = [1., 1., 1., 0., 0., 4., -1., -1., -1., -3., -3., -4.];
    let mut draws = offsets.into_iter().map(|j| b + j * h);
    let (price, _) = ql_mc::rqmc_estimate_with_stderr(1, 3, 4, 97, |_| draws.next().unwrap());
    assert_eq!(price, b);
    // Equal rounded means must also preserve the low part of each pair.
    let mut paired = MonteCarloMoments::in_path_order();
    for _ in 0..3 {
        paired.push_pair(b - 2. * h, b - h).unwrap();
    }
    assert_eq!(paired.estimate(), Ok((b - 2. * h, 0.)));
}

#[test]
fn replicate_means_keep_extreme_signed_residuals_and_equal_weights() {
    let small = 1e-300;
    for values in [
        [1e308, small, 0., -1e308, 0., 0.],
        [1e308, 0., small, 0., -1e308, 0.],
    ] {
        for n in [2, 3] {
            let mut draws = values.into_iter();
            let (price, _) =
                ql_mc::rqmc_estimate_with_stderr(1, n, 6 / n, 7, |_| draws.next().unwrap());
            assert_eq!(price, small / 6.);
        }
    }

    let mut m = MonteCarloMoments::default();
    for (count, value) in [(1, 1.), (5, 4.)] {
        let mut group = MonteCarloMoments::default();
        for _ in 0..count {
            group.push(value).unwrap();
        }
        m.push_replicate_mean(&group).unwrap();
    }
    assert_eq!(m.estimate(), Ok((2.5, 1.5)));
}

#[test]
fn rescaling_the_accumulator_preserves_a_large_constant_mean() {
    use ql_ad::Dual2;
    use ql_mc::sample_moments::AntitheticMean;
    for paired in [false, true] {
        for value in [1e307, -1e307, f64::MAX] {
            let mut active = AntitheticMean::new(paired);
            let mut stats = AntitheticStats::new(paired);
            let cash = Dual2::<1>::variable(value, 0);
            for _ in 0..64 {
                active.push(cash);
                stats.push(value).unwrap();
            }
            assert_eq!(active.finish().unwrap().into_parts(), cash.into_parts());
            assert_eq!(stats.finish().unwrap(), (value, 0.));
        }
    }
}
