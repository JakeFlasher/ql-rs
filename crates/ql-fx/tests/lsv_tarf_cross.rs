use ql_fx::{
    FxHestonSlvParams, FxLsvFokkerPlanckConfig, FxTriangularSmileSpec, NdfSettlementLagSpec,
    try_calibrate_fx_lsv_fokker_planck, try_ndf_lag_convexity_forward,
    try_synthesize_fx_triangular_cross_smile,
};

#[test]
fn forward_surface_is_mass_conservative() {
    let s = try_calibrate_fx_lsv_fokker_planck::<f64>(
        &FxLsvFokkerPlanckConfig::default(),
        &FxHestonSlvParams::default(),
    )
    .unwrap();
    for k in 0..s.times.len() {
        assert!((s.total_mass(k) - 1.0).abs() < 1e-12);
    }
}

#[test]
fn ndf_same_day_has_no_lag_shift() {
    let p = NdfSettlementLagSpec {
        delivery_forward: 1.1,
        fixing_time: 1.0,
        settlement_time: 1.0,
        spot_volatility: 0.2,
        domestic_volatility: 0.01,
        foreign_volatility: 0.01,
        domestic_mean_reversion: 0.1,
        foreign_mean_reversion: 0.2,
        correlation_spot_domestic: 0.2,
        correlation_spot_foreign: 0.1,
        correlation_domestic_foreign: 0.0,
        inverse_usd_settlement: true,
    };
    let r = try_ndf_lag_convexity_forward(&p).unwrap();
    assert!((r.lag_forward - p.delivery_forward).abs() < 1e-12);
}

#[test]
fn triangular_smile_is_finite() {
    let p = FxTriangularSmileSpec {
        spot_a_u: 1.2,
        spot_b_u: 1.1,
        volatility_a_u: 0.2,
        volatility_b_u: 0.15,
        correlation: 0.25,
        maturity: 1.0,
        discount_factor_u: 0.98,
        strikes: vec![0.9, 1.0, 1.1],
    };
    let r = try_synthesize_fx_triangular_cross_smile(&p).unwrap();
    assert!(r.call_prices.iter().all(|x| x.is_finite()));
    assert!(r.implied_volatilities.iter().all(|x| x.is_finite()));
}
