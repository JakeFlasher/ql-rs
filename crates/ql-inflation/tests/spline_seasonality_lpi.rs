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
        strike: 1.02,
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
    // At one year the forward ratio is 102/100, so the call is ATM.
    let expected = 1_020_000. * (2. * Real::norm_cdf(0.005_f64) - 1.);
    assert_eq!(b.exercise_time, Some(1.));
    assert!((b.npv - expected).abs() < 3e-10);
    assert_eq!(b.terminal_index, 105.);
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

#[test]
fn spline_levels_and_time_derivatives_survive_small_scales() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let curve = CpiSplineSeasonalityTemplate::new(
        vec![c(0.), c(1.), c(2.)],
        vec![c(1e-200), c(2e-200), c(4e-200)],
    );
    let y = curve.cpi_at(Dual2::variable(1., 0));
    let slope = 2_f64.ln();
    assert_eq!(y.val, 2e-200);
    assert!((y.d1[0] / y.val - slope).abs() < 2e-14);
    assert!((y.d2[0][0] / y.val - slope * slope).abs() < 3e-13);
    let short = CpiSplineSeasonalityTemplate::new(vec![0., 1e-16], vec![1., 4.]);
    assert!((short.cpi_at(5e-17) - 2.).abs() < 1e-14);
}

#[test]
fn log_spline_design_matches_active_interpolation_and_solver_regularization() {
    use ql_ad::Dual;
    let times = vec![0., 1., 1.4, 3.];
    let levels = vec![100., 103., 104., 110.];
    let mut template = CpiSplineSeasonalityTemplate::new(times.clone(), levels.clone());
    template.seasonality_regularization = 0.;
    let quotes: Vec<_> = [0., 0.4, 1.3, 1.4, 2.1, 3.]
        .into_iter()
        .enumerate()
        .map(|(i, time)| InflationCalibrationQuote {
            time,
            cpi: template.cpi_at(time),
            month: i % 2,
            weight: 1.,
        })
        .collect();
    let fit = try_solve_global_cpi_spline_curve(&template, &quotes).unwrap();
    assert_eq!(fit.quote_hessian[(6, 6)], 1e-10);
    let active = CpiSplineSeasonalityTemplate::new(
        times.into_iter().map(Dual::<4>::from_value).collect(),
        levels
            .into_iter()
            .enumerate()
            .map(|(i, v)| Dual::variable(v, i))
            .collect(),
    );
    for (r, quote) in quotes.iter().enumerate() {
        let y = active.cpi_at(Dual::from_value(quote.time)).ln();
        for (j, level) in template.knot_cpis.iter().enumerate() {
            assert!((y.d[j] * level - fit.quote_jacobian[(r, j)]).abs() < 2e-14);
        }
    }
    template.seasonality_regularization = -1.;
    assert!(matches!(
        try_solve_global_cpi_spline_curve(&template, &quotes),
        Err(InflationSplineLpiError::InvalidTemplate(_))
    ));
}

#[test]
fn lpi_cash_scale_month_wrap_and_subperiod_limits() {
    let c = CpiSplineSeasonalityTemplate::new(vec![0., 1.], vec![100., 103.])
        .with_seasonality((0..12).map(|k| 1. + k as f64 * 0.001).collect());
    let params = SabrJyInflationSmileParams {
        alpha: 0.,
        ..Default::default()
    };
    let spec = CompoundedLpiSwapSpec {
        payment_times: vec![1.],
        notional: 1e-20,
        fixed_rate: 0.02,
        start_month: i64::MAX as usize,
        ..Default::default()
    };
    let a = try_price_compounded_lpi_swap(&c, &params, &spec).unwrap();
    assert!((a.par_rate - 0.03).abs() < 1e-15);
    assert!((a.npv / spec.notional - 0.01).abs() < 1e-15);
    let mut spec = spec;
    spec.start_month %= 12;
    let b = try_price_compounded_lpi_swap(&c, &params, &spec).unwrap();
    assert_eq!(a, b);
    for times in [vec![0.], vec![1., 1.], vec![1., 0.5]] {
        spec.payment_times = times;
        assert!(try_price_compounded_lpi_swap(&c, &params, &spec).is_err());
    }
    let u = 1.5_f64;
    let c = CpiSplineSeasonalityTemplate::new(vec![0., 1.], vec![u, u.next_up()]);
    spec.payment_times = vec![1.];
    let r = try_price_compounded_lpi_swap(&c, &params, &spec).unwrap();
    assert_eq!(r.par_rate, (u.next_up() - u) / u);
    spec.fixed_rate = 0.02;
    spec.payment_times = vec![1e-12];
    let r = try_price_compounded_lpi_swap(&c, &params, &spec).unwrap();
    assert!((r.npv / (spec.notional * 1e-12) + spec.fixed_rate).abs() < 1e-16);
}

#[test]
fn bermudan_estimate_uses_exercise_date_option_values_and_valid_dates() {
    let curve = CpiSplineSeasonalityTemplate::new(vec![0., 1.], vec![100., 100.]);
    let mut jy = JarrowYildirimParams {
        a_nom: 0.1,
        a_real: 0.1,
        sigma_nom: 0.,
        sigma_real: 0.,
        sigma_cpi: 0.2,
        rho_nom_real: 0.,
        rho_nom_cpi: 0.,
        rho_real_cpi: 0.,
    };
    let mut terms = BermudanInflationSwaptionSpec {
        exercise_times: vec![0., 0.25, 1.],
        payment_times: vec![1.],
        notional: 2.,
        strike: 1.,
        payer: true,
    };
    let price = |jy: &JarrowYildirimParams, terms: &BermudanInflationSwaptionSpec| {
        try_price_bermudan_inflation_swaption_jy(&curve, jy, terms)
    };
    let at_money = price(&jy, &terms).unwrap();
    // With no carry, an ATM European value per unit equals 2 Φ(σ√t/2) − 1.
    for (&t, &v) in terms.exercise_times.iter().zip(&at_money.exercise_values) {
        let expected = 2. * (2. * Real::norm_cdf(0.1 * t.sqrt()) - 1.);
        assert!((v - expected).abs() < 2e-15);
    }
    assert_eq!(at_money.exercise_time, Some(1.));
    assert_eq!(at_money.npv, at_money.exercise_values[2]);
    terms.strike = 1.2;
    let payer = price(&jy, &terms).unwrap();
    assert!(payer.npv > 0.);
    terms.payer = false;
    let receiver = price(&jy, &terms).unwrap();
    assert!((receiver.npv - payer.npv - 0.4).abs() < 1e-14);
    jy.sigma_cpi = 0.;
    let fixed = price(&jy, &terms).unwrap();
    assert!((fixed.npv - 0.4).abs() < 1e-14);
    assert_eq!(fixed.exercise_time, Some(0.));
    for dates in [vec![-1.], vec![0.1, 0.1], vec![1.1]] {
        terms.exercise_times = dates;
        assert!(price(&jy, &terms).is_err());
    }
    terms.exercise_times = vec![0.];
    terms.payment_times = vec![-1., 1.];
    assert!(price(&jy, &terms).is_err());
}

#[test]
fn best_european_cpi_proxy_retains_the_selected_exercises_volatility_risk() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let curve = CpiSplineSeasonalityTemplate::new(vec![c(0.), c(1.)], vec![c(100.), c(102.)]);
    let terms = BermudanInflationSwaptionSpec {
        exercise_times: vec![c(0.25), c(1.)],
        payment_times: vec![c(1.)],
        notional: c(1_000_000.),
        strike: c(1.02),
        payer: true,
    };
    let jy = JarrowYildirimParams {
        a_nom: c(0.1),
        a_real: c(0.1),
        sigma_nom: c(0.02),
        sigma_real: c(0.03),
        sigma_cpi: Dual2::variable(0.01, 0),
        rho_nom_real: c(0.),
        rho_nom_cpi: c(0.),
        rho_real_cpi: c(0.),
    };
    let price = try_price_bermudan_inflation_swaption_jy(&curve, &jy, &terms).unwrap();
    assert_eq!(
        price.exercise_time.unwrap().into_parts(),
        c(1.).into_parts()
    );
    let vega = 1_020_000. * 0.005_f64.norm_pdf();
    assert!((price.npv.d1[0] - vega).abs() < 1e-9);
    assert!((price.npv.d2[0][0] + 0.0025 * vega).abs() < 1e-7);
}

#[test]
fn nonfinite_lpi_cash_restores_the_callers_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard_with_hessian();
    let c = TapeVar::from_f64;
    let active = TapeScope::with_active(|t| t.input(105.));
    let curve = CpiSplineSeasonalityTemplate::new(vec![c(0.), c(1.)], vec![c(100.), active]);
    let terms = CompoundedLpiSwapSpec {
        payment_times: vec![c(1.)],
        fixed_rate: c(-10.),
        notional: c(f64::MAX),
        ..Default::default()
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        try_price_compounded_lpi_swap(&curve, &SabrJyInflationSmileParams::default(), &terms),
        Err(InflationSplineLpiError::SolverFailed(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}
