use ql_mc::{MonteCarloMoments, SampleError, sample_moments::AntitheticStats};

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
