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

#[test]
fn lpi_alpha_greeks_annual_seasonality_and_exact_spline_fit_parity() {
    use ql_ad::Dual2;

    // 1) Exact d_npv_d_alpha and d2_npv_d_alpha2 match Dual2<1> derivatives to machine precision
    let c_d2 = CpiSplineSeasonalityTemplate::new(
        vec![
            Dual2::<1>::from_value(0.0),
            Dual2::from_value(1.0),
            Dual2::from_value(2.0),
        ],
        vec![
            Dual2::from_value(100.0),
            Dual2::from_value(102.5),
            Dual2::from_value(105.5),
        ],
    );
    let sabr_d2 = SabrJyInflationSmileParams {
        alpha: Dual2::variable(0.05, 0),
        beta: Dual2::from_value(0.5),
        rho: Dual2::from_value(-0.2),
        nu: Dual2::from_value(0.3),
        displacement: Dual2::from_value(0.0),
    };
    let spec_d2 = CompoundedLpiSwapSpec {
        payment_times: vec![Dual2::from_value(1.0), Dual2::from_value(2.0)],
        notional: Dual2::from_value(1_000_000.0),
        fixed_rate: Dual2::from_value(0.02),
        floor: Dual2::from_value(0.0),
        cap: Dual2::from_value(0.10),
        discount_factors: vec![Dual2::from_value(0.97), Dual2::from_value(0.94)],
        start_month: 2,
    };
    let rep = try_price_compounded_lpi_swap_jy_sabr(&c_d2, &sabr_d2, &spec_d2).unwrap();
    assert!(rep.d_npv_d_alpha.val.abs() > 1e3);
    assert!(rep.d2_npv_d_alpha2.val.abs() > 1e4);
    assert!(
        (rep.d_npv_d_alpha.val - rep.npv.d1[0]).abs() < 1e-8,
        "d1={} vs dual2={}",
        rep.d_npv_d_alpha.val,
        rep.npv.d1[0]
    );
    assert!(
        (rep.d2_npv_d_alpha2.val - rep.npv.d2[0][0]).abs() < 1e-6,
        "d2={} vs dual2={}",
        rep.d2_npv_d_alpha2.val,
        rep.npv.d2[0][0]
    );

    // Annual schedule preserves calendar month (seasonality cancels on 1Y ratios)
    let mut seas = vec![1.0; 12];
    seas[0] = 1.05;
    seas[1] = 0.95;
    seas[2] = 1.02;
    let prod: f64 = seas.iter().product();
    seas[11] /= prod;
    let c_flat = CpiSplineSeasonalityTemplate::new(vec![0.0, 1.0, 2.0], vec![100.0, 103.0, 106.09]);
    let c_seas = c_flat.clone().with_seasonality(seas);
    let annual_spec = CompoundedLpiSwapSpec {
        payment_times: vec![1.0, 2.0],
        notional: 1_000_000.0,
        fixed_rate: 0.02,
        floor: 0.0,
        cap: 0.10,
        discount_factors: vec![0.97, 0.94],
        start_month: 0,
    };
    let r_flat = try_price_compounded_lpi_swap_jy_sabr(
        &c_flat,
        &SabrJyInflationSmileParams::default(),
        &annual_spec,
    )
    .unwrap();
    let r_seas = try_price_compounded_lpi_swap_jy_sabr(
        &c_seas,
        &SabrJyInflationSmileParams::default(),
        &annual_spec,
    )
    .unwrap();
    assert!((r_flat.npv - r_seas.npv).abs() < 1e-10);

    // 2) Exact knot quotes solve cleanly and template/calibrated cpi_at match identically
    let template = CpiSplineSeasonalityTemplate::new(vec![0.0, 1.0, 2.0, 5.0], vec![100.0; 4]);
    let quotes = vec![
        InflationCalibrationQuote::new(1.0, 110.0),
        InflationCalibrationQuote::new(2.0, 121.0),
        InflationCalibrationQuote::new(5.0, 161.051),
    ];
    let cal = try_solve_global_cpi_spline_curve(&template, &quotes).unwrap();
    assert!(
        (cal.cpi_at(1.0) - 110.0).abs() < 1e-8,
        "cpi(1)={}",
        cal.cpi_at(1.0)
    );
    assert!(
        (cal.cpi_at(2.0) - 121.0).abs() < 1e-8,
        "cpi(2)={}",
        cal.cpi_at(2.0)
    );
    assert!(
        (cal.cpi_at(5.0) - 161.051).abs() < 1e-8,
        "cpi(5)={}",
        cal.cpi_at(5.0)
    );
    assert!(cal.residuals.iter().all(|r| r.abs() < 1e-10));
    let same_template =
        CpiSplineSeasonalityTemplate::new(cal.knot_times.clone(), cal.knot_cpis.clone());
    assert!((same_template.cpi_at(1.5) - cal.cpi_at(1.5)).abs() < 1e-14);
}
