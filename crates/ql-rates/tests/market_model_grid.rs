use ql_rates::{
    BondMeasure::{Rolling, Specified, Terminal},
    ForwardDynamics::Normal,
    ForwardScheme::Euler,
    ForwardStep, MarketModelPath, OptionletModel, TenorCovariance, TenorCurve, TenorEvolutionGrid,
};

#[test]
fn separate_model_clock_and_accruals_for_early_swaption_and_path_cash() {
    // At 0.1 and 0.25 the same rate is alive; an option exercising at
    // 0.1 must not receive the variance between 0.1 and its 0.25 fixing.
    let tenor = [0.25, 0.7, 1.3, 1.5];
    let obs = [0.1, 0.25, 0.45, 0.7, 1.3];
    let tau = [0.49, 0.56, 0.24];
    let f = [0.02, -0.01, 0.03];
    let grid = TenorEvolutionGrid::new(&tenor, &obs).unwrap();
    assert_eq!(grid.first_alive(), [0, 0, 1, 1, 2]);
    assert_eq!(grid.numeraires(Rolling(1)).unwrap(), [1, 1, 2, 2, 3]);
    assert_eq!(grid.numeraires(Terminal).unwrap(), [3; 5]);
    assert!(grid.numeraires(Specified(&[1, 1, 1, 0, 3])).is_err());
    let m = [1., 0.3, 0.5, 0.3, 1., 0.25, 0.5, 0.25, 1.];
    let vols = [0.01, 0.015, 0.02];
    let cov = TenorCovariance::flat(&tenor[..3], &vols, &[1.4], &m).unwrap();
    let evol = grid
        .forward_model(&tau, Normal, &cov, 3, Rolling(0))
        .unwrap();
    let curve = TenorCurve::from_forwards(&tau, &f).unwrap();
    for &exercise in &[0., 0.1, 0.25] {
        let v = curve
            .frozen_swaption(
                0..1,
                evol.steps_through(exercise).unwrap(),
                OptionletModel::Normal,
                0.02,
                true,
                0.98,
            )
            .unwrap();
        assert!((v.std_dev - vols[0] * exercise.sqrt()).abs() < 2e-15);
    }
    assert!(evol.steps_through(0.11).is_err());
    let mut path = MarketModelPath::new(evol.grid().tenor(), &tau, &f, 0.98).unwrap();
    for (time, step) in evol.intervals() {
        path.advance(time, step, &[0.1, -0.2, 0.35], Euler).unwrap();
        assert!(path.cashflow_pv(3, 1.).unwrap() > 0.);
    }
}
#[test]
fn reset_at_zero_and_incompatible_observations_or_roots() {
    let t = [0., 0.5, 1.];
    assert!(TenorEvolutionGrid::new(&t, &[0.1, 0.6]).is_err());
    assert!(TenorEvolutionGrid::new(&t, &[0.1, 0.1]).is_err());
    let g = TenorEvolutionGrid::new(&t, &[0.3, 0.5]).unwrap();
    assert_eq!(g.first_alive(), [1, 1]);
    let wrong = ForwardStep::new(&[0.5; 2], Normal, 1, &[0.01, 0.02], 0, 2).unwrap();
    assert!(g.clone().bind(vec![wrong; 2]).is_err());
    assert!(g.clone().bind::<f64>(vec![]).is_err());
    let c = TenorCovariance::flat(&[0., 0.6], &[0.1; 2], &[1.], &[1., 0.5, 0.5, 1.]).unwrap();
    assert!(g.forward_model(&[0.5; 2], Normal, &c, 2, Terminal).is_err());
}
