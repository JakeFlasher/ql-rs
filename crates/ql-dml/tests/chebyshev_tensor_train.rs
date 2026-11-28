use ql_dml::{ChebyshevTensorTrain, ChebyshevTtConfig};

#[test]
fn tt_interpolant_returns_finite_greeks() {
    let tt = ChebyshevTensorTrain::<f64>::from_function(
        &[-1.0, -1.0],
        &[1.0, 1.0],
        &ChebyshevTtConfig::default(),
        |x| x[0] + x[1],
    )
    .unwrap();
    let r = tt.eval_value_delta_gamma(&[0.2, -0.1]).unwrap();
    assert!(r.value.is_finite() && r.delta.iter().all(|x| x.is_finite()));
}
