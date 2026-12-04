use ql_mc::{MonteCarloMoments, SampleError};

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
