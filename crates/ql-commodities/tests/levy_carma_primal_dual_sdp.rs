use ql_commodities::*;

#[test]
#[allow(clippy::field_reassign_with_default)]
fn carma_cos_and_storage_dual_bounds_are_finite() {
    let mut option = LevyCarmaCosSpec::default();
    option.spot = 50.0;
    option.strike = 50.0;
    option.jump_intensity = 0.2;
    option.jump_volatility = 0.1;
    let priced = try_price_levy_carma_cos(&option).unwrap();
    assert!(priced.price.is_finite() && priced.forward.is_finite());
    assert!(priced.martingale_error.abs() < 1e-14);

    let mut s = PrimalDualBessStorageSpec::default();
    s.decision_times = vec![0.25, 0.5, 0.75, 1.0];
    s.prices = vec![30.0, 60.0, 20.0, 70.0];
    s.max_soc = 10.0;
    s.initial_soc = 5.0;
    s.max_charge = 2.0;
    s.max_discharge = 2.0;
    let report = solve_primal_dual_bess_storage(&s).unwrap();
    assert!(report.lower_bound <= report.value && report.value <= report.upper_bound);
    assert!(report.duality_gap >= 0.0);
    assert_eq!(report.regimes.len(), s.decision_times.len());
}
