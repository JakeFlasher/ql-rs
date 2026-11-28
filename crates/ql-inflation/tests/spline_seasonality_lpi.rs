use ql_ad::Real;
use ql_inflation::*;

#[test]
fn global_spline_fit_keeps_positive_cpi_and_zero_sum_seasonality() {
    let template = CpiSplineSeasonalityTemplate::new(
        vec![0.0, 1.0, 2.0, 5.0],
        vec![100.0, 102.0, 104.0, 111.0],
    )
    .with_seasonality(vec![1.0; 12]);
    let quotes = vec![
        InflationCalibrationQuote::new(1.0, 102.0),
        InflationCalibrationQuote::new(3.0, 106.0),
    ];
    let curve = try_solve_global_cpi_spline_curve(&template, &quotes).unwrap();
    assert!(curve.knot_cpis.iter().all(|x| x.is_finite() && *x > 0.0));
    assert!(curve.seasonality.iter().all(|x| x.is_finite() && *x > 0.0));
    let log_sum: f64 = curve.seasonality.iter().map(|x| x.ln()).sum();
    assert!(log_sum.abs() < 1e-10);
    assert!((curve.cpi_at(1.0) - 102.0).abs() < 2.0);
}

#[test]
fn compounded_lpi_and_bermudan_reports_are_finite() {
    let curve = CpiSplineSeasonalityTemplate::new(vec![0.0, 1.0, 2.0], vec![100.0, 102.0, 105.0]);
    let lpi = CompoundedLpiSwapSpec {
        payment_times: vec![0.5, 1.0, 1.5],
        notional: 1_000_000.0,
        fixed_rate: 0.02,
        floor: 0.0,
        cap: 0.1,
        discount_factors: vec![0.99, 0.97, 0.95],
        start_month: 0,
    };
    let report =
        try_price_compounded_lpi_swap_jy_sabr(&curve, &SabrJyInflationSmileParams::default(), &lpi)
            .unwrap();
    assert!(report.npv.val().is_finite());
    let berm = BermudanInflationSwaptionSpec {
        exercise_times: vec![0.5, 1.0],
        payment_times: vec![1.5, 2.0],
        strike: 0.02,
        notional: 1_000_000.0,
        payer: true,
    };
    let b = try_price_bermudan_inflation_swaption_jy(
        &curve,
        &JarrowYildirimParams {
            a_nom: 0.1,
            sigma_nom: 0.01,
            a_real: 0.1,
            sigma_real: 0.01,
            sigma_cpi: 0.01,
            rho_nom_real: 0.0,
            rho_nom_cpi: 0.0,
            rho_real_cpi: 0.0,
        },
        &berm,
    )
    .unwrap();
    assert!(b.npv.val().is_finite());
}
