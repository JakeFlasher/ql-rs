use ql_ad::{Dual, Dual2, Real, SimdTapeScope, TapeScope};
use ql_curves::{YieldTermStructure, ZeroCurve};
use ql_math::brent_solve;
use ql_models::{
    AnalyticCcLgmFxOptionEngine, CrossAssetModel, FxBsComponent, InfDkComponent,
    IrLgm1fParametrization, LgmSwaptionPillar, LgmSwaptionQuote, LgmSwaptionVegaParConverter,
    SwaptionImpliedVolKind, calibrate_cam_ir_lgm1f_swaptions, price_lgm1f_european_swaption,
};
use ql_time::Date;
use ql_xva::{
    BermudanSettlement, CamAmcCubeError, CamBermudanSwaption, CamConstNotionalXccyFixedFloat,
    CamFxForward, CamFxOption, CamFxResetSwap, CamMarketData, CamNettingTrade, CamPathGenerator,
    CamSingleNameCds, CamVanillaSwap, CamZeroCouponInflationSwap, CgXvaConfig,
    CgXvaCreditFactorSpec, CgXvaEngine, CgXvaExtendedGradientBundle, CgXvaGradientBundle,
    CgXvaHazardCurveSpec, CgXvaInflationFactorSpec, CgXvaIrLgmGridSpec, CgXvaMarketExtensions,
    CgXvaMarketInputs, CgXvaSwaptionVegaParCurrencySpec, CgXvaTradeSpec, CgXvaValuation,
    CgXvaZeroCurveSpec, MvaDimMode, XccyLegKind, analytical_t0_trade_value,
    try_compute_cg_xva_aad_greeks, try_compute_cg_xva_aad_greeks_with_extensions,
    try_compute_cg_xva_checkpointed_aad_greeks,
    try_compute_cg_xva_checkpointed_aad_greeks_with_extensions, try_compute_cg_xva_simd_aad_greeks,
    try_compute_cg_xva_simd_aad_greeks_with_extensions, try_convert_ir_par_swaption_vegas_ext,
    try_evaluate_cg_xva, try_evaluate_cg_xva_with_extensions,
};

fn assert_close(actual: f64, expected: f64, rel_tol: f64, abs_tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    let bound = abs_tol.max(rel_tol * expected.abs().max(actual.abs()));
    assert!(
        diff <= bound,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={diff:.3e}, bound={bound:.3e}"
    );
}

fn assert_valuations_close(
    a: &CgXvaValuation<f64>,
    b: &CgXvaValuation<f64>,
    rel_tol: f64,
    abs_tol: f64,
    label: &str,
) {
    assert_close(
        a.t0_mtm,
        b.t0_mtm,
        rel_tol,
        abs_tol,
        &format!("{label} t0_mtm"),
    );
    assert_close(a.cva, b.cva, rel_tol, abs_tol, &format!("{label} cva"));
    assert_close(a.dva, b.dva, rel_tol, abs_tol, &format!("{label} dva"));
    assert_close(a.fca, b.fca, rel_tol, abs_tol, &format!("{label} fca"));
    assert_close(a.fba, b.fba, rel_tol, abs_tol, &format!("{label} fba"));
    assert_close(a.mva, b.mva, rel_tol, abs_tol, &format!("{label} mva"));
    assert_close(
        a.total_xva,
        b.total_xva,
        rel_tol,
        abs_tol,
        &format!("{label} total_xva"),
    );
    assert_eq!(a.exposure_times, b.exposure_times);
    for m in 0..a.exposure_times.len() {
        assert_close(
            a.discounted_epe[m],
            b.discounted_epe[m],
            rel_tol,
            abs_tol,
            &format!("{label} epe[{m}]"),
        );
        assert_close(
            a.discounted_ene[m],
            b.discounted_ene[m],
            rel_tol,
            abs_tol,
            &format!("{label} ene[{m}]"),
        );
        assert_close(
            a.dynamic_im_profile[m],
            b.dynamic_im_profile[m],
            rel_tol,
            abs_tol,
            &format!("{label} dim[{m}]"),
        );
    }
}

fn assert_base_gradients_close(
    a: &CgXvaGradientBundle,
    b: &CgXvaGradientBundle,
    rel_tol: f64,
    abs_tol: f64,
    label: &str,
) {
    assert_eq!(a.d_zero_rates.len(), b.d_zero_rates.len());
    let z_scale = a
        .d_zero_rates
        .iter()
        .chain(&b.d_zero_rates)
        .flatten()
        .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    let z_abs = abs_tol.max(rel_tol * z_scale);
    for (c, (ra, rb)) in a.d_zero_rates.iter().zip(&b.d_zero_rates).enumerate() {
        assert_eq!(ra.len(), rb.len());
        for (j, (&ga, &gb)) in ra.iter().zip(rb).enumerate() {
            assert_close(ga, gb, rel_tol, z_abs, &format!("{label} dz[{c}][{j}]"));
        }
    }
    let fx_scale = a
        .d_fx_spots
        .iter()
        .chain(&b.d_fx_spots)
        .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    let fx_abs = abs_tol.max(rel_tol * fx_scale);
    for (f, (&ga, &gb)) in a.d_fx_spots.iter().zip(&b.d_fx_spots).enumerate() {
        assert_close(ga, gb, rel_tol, fx_abs, &format!("{label} dfx[{f}]"));
    }
    let irv_scale = a
        .d_ir_vols
        .iter()
        .chain(&b.d_ir_vols)
        .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    let irv_abs = abs_tol
        .max(rel_tol * irv_scale)
        .max(32.0 * f64::EPSILON * z_scale.max(fx_scale));
    for (c, (&ga, &gb)) in a.d_ir_vols.iter().zip(&b.d_ir_vols).enumerate() {
        assert_close(ga, gb, rel_tol, irv_abs, &format!("{label} dir_vol[{c}]"));
    }
    let fxv_scale = a
        .d_fx_vols
        .iter()
        .chain(&b.d_fx_vols)
        .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    let fxv_abs = abs_tol
        .max(rel_tol * fxv_scale)
        .max(32.0 * f64::EPSILON * z_scale.max(fx_scale));
    for (f, (&ga, &gb)) in a.d_fx_vols.iter().zip(&b.d_fx_vols).enumerate() {
        assert_close(ga, gb, rel_tol, fxv_abs, &format!("{label} dfx_vol[{f}]"));
    }
    let haz_scale = a
        .d_cpty_hazard_rates
        .iter()
        .chain(&b.d_cpty_hazard_rates)
        .chain(&a.d_own_hazard_rates)
        .chain(&b.d_own_hazard_rates)
        .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    let haz_abs = abs_tol.max(rel_tol * haz_scale);
    for (j, (&ga, &gb)) in a
        .d_cpty_hazard_rates
        .iter()
        .zip(&b.d_cpty_hazard_rates)
        .enumerate()
    {
        assert_close(ga, gb, rel_tol, haz_abs, &format!("{label} dh_cpty[{j}]"));
    }
    for (j, (&ga, &gb)) in a
        .d_own_hazard_rates
        .iter()
        .zip(&b.d_own_hazard_rates)
        .enumerate()
    {
        assert_close(ga, gb, rel_tol, haz_abs, &format!("{label} dh_own[{j}]"));
    }
    assert_close(
        a.d_funding_borrow_spread,
        b.d_funding_borrow_spread,
        rel_tol,
        abs_tol,
        &format!("{label} d_borrow"),
    );
    assert_close(
        a.d_funding_lend_spread,
        b.d_funding_lend_spread,
        rel_tol,
        abs_tol,
        &format!("{label} d_lend"),
    );
    assert_close(
        a.d_im_funding_spread,
        b.d_im_funding_spread,
        rel_tol,
        abs_tol,
        &format!("{label} d_im"),
    );
}

fn assert_ext_gradients_close(
    a: &CgXvaExtendedGradientBundle,
    b: &CgXvaExtendedGradientBundle,
    rel_tol: f64,
    abs_tol: f64,
    label: &str,
) {
    assert_base_gradients_close(&a.base, &b.base, rel_tol, abs_tol, label);
    assert_eq!(a.d_ir_lgm_alphas.len(), b.d_ir_lgm_alphas.len());
    for (c, (ra, rb)) in a.d_ir_lgm_alphas.iter().zip(&b.d_ir_lgm_alphas).enumerate() {
        assert_eq!(ra.len(), rb.len());
        let sc = ra
            .iter()
            .chain(rb.iter())
            .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
        let ab = abs_tol.max(rel_tol * sc);
        for (k, (&ga, &gb)) in ra.iter().zip(rb).enumerate() {
            assert_close(ga, gb, rel_tol, ab, &format!("{label} d_alpha[{c}][{k}]"));
        }
    }
    assert_eq!(a.d_inf_zero_rates.len(), b.d_inf_zero_rates.len());
    for (i, (ra, rb)) in a
        .d_inf_zero_rates
        .iter()
        .zip(&b.d_inf_zero_rates)
        .enumerate()
    {
        assert_eq!(ra.len(), rb.len());
        let sc = ra
            .iter()
            .chain(rb.iter())
            .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
        let ab = abs_tol.max(rel_tol * sc);
        for (j, (&ga, &gb)) in ra.iter().zip(rb).enumerate() {
            assert_close(ga, gb, rel_tol, ab, &format!("{label} d_inf_z[{i}][{j}]"));
        }
    }
    assert_eq!(a.d_inf_vols.len(), b.d_inf_vols.len());
    for (i, (&ga, &gb)) in a.d_inf_vols.iter().zip(&b.d_inf_vols).enumerate() {
        assert_close(ga, gb, rel_tol, abs_tol, &format!("{label} d_inf_vol[{i}]"));
    }
    assert_eq!(a.d_cr_hazard_rates.len(), b.d_cr_hazard_rates.len());
    for (k, (ra, rb)) in a
        .d_cr_hazard_rates
        .iter()
        .zip(&b.d_cr_hazard_rates)
        .enumerate()
    {
        assert_eq!(ra.len(), rb.len());
        let sc = ra
            .iter()
            .chain(rb.iter())
            .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
        let ab = abs_tol.max(rel_tol * sc);
        for (j, (&ga, &gb)) in ra.iter().zip(rb).enumerate() {
            assert_close(ga, gb, rel_tol, ab, &format!("{label} d_cr_h[{k}][{j}]"));
        }
    }
    assert_eq!(a.d_cr_vols.len(), b.d_cr_vols.len());
    for (k, (&ga, &gb)) in a.d_cr_vols.iter().zip(&b.d_cr_vols).enumerate() {
        assert_close(ga, gb, rel_tol, abs_tol, &format!("{label} d_cr_vol[{k}]"));
    }
}

fn usd_eur_market() -> CgXvaMarketInputs<f64> {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    CgXvaMarketInputs {
        reference_date: ref_date,
        zero_curves: vec![
            CgXvaZeroCurveSpec {
                ccy: "USD".into(),
                pillar_times: vec![0.5, 1.0, 2.0, 5.0],
                zero_rates: vec![0.043, 0.041, 0.039, 0.038],
            },
            CgXvaZeroCurveSpec {
                ccy: "EUR".into(),
                pillar_times: vec![0.5, 1.0, 2.0, 5.0],
                zero_rates: vec![0.028, 0.027, 0.026, 0.025],
            },
        ],
        ir_reversions: vec![0.05, 0.04],
        ir_vols: vec![0.011, 0.009],
        fx_spots: vec![1.10],
        fx_vols: vec![0.11],
        correlation: vec![
            vec![1.0, 0.40, -0.25],
            vec![0.40, 1.0, 0.20],
            vec![-0.25, 0.20, 1.0],
        ],
        cpty_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 3.0, 5.0],
            hazard_rates: vec![0.016, 0.021, 0.025],
        },
        own_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 3.0, 5.0],
            hazard_rates: vec![0.008, 0.010, 0.012],
        },
        lgd_counterparty: 0.60,
        lgd_own: 0.60,
        funding_borrow_spread: 0.006,
        funding_lend_spread: 0.003,
        im_funding_spread: 0.005,
        csa_threshold: None,
    }
}

fn usd_eur_full_extensions(cr_vol_dom: f64, cr_vol_for: f64) -> CgXvaMarketExtensions<f64> {
    let inf_factors = vec![
        CgXvaInflationFactorSpec {
            ccy_idx: 0,
            base_cpi: 100.0,
            reversion: 0.06,
            vol: 0.008,
            zero_curve: CgXvaZeroCurveSpec {
                ccy: "US_CPI".into(),
                pillar_times: vec![1.0, 2.0, 5.0],
                zero_rates: vec![0.023, 0.024, 0.025],
            },
        },
        CgXvaInflationFactorSpec {
            ccy_idx: 1,
            base_cpi: 105.0,
            reversion: 0.05,
            vol: 0.007,
            zero_curve: CgXvaZeroCurveSpec {
                ccy: "EU_HICP".into(),
                pillar_times: vec![1.0, 2.0, 5.0],
                zero_rates: vec![0.019, 0.020, 0.021],
            },
        },
    ];
    let cr_factors = vec![
        CgXvaCreditFactorSpec {
            ccy_idx: 0,
            reversion: 0.08,
            vol: cr_vol_dom,
            hazard_curve: CgXvaHazardCurveSpec {
                pillar_times: vec![1.0, 3.0, 5.0],
                hazard_rates: vec![0.018, 0.022, 0.026],
            },
        },
        CgXvaCreditFactorSpec {
            ccy_idx: 1,
            reversion: 0.07,
            vol: cr_vol_for,
            hazard_curve: CgXvaHazardCurveSpec {
                pillar_times: vec![1.0, 3.0, 5.0],
                hazard_rates: vec![0.014, 0.019, 0.023],
            },
        },
    ];
    // 7x7 SPD correlation in [ir0, ir1, fx0, inf0, inf1, cr0, cr1] order.
    let full_corr = vec![
        vec![1.00, 0.40, -0.25, 0.30, 0.15, 0.35, 0.10],
        vec![0.40, 1.00, 0.20, 0.12, 0.28, 0.10, 0.32],
        vec![-0.25, 0.20, 1.00, -0.10, 0.18, -0.22, -0.30],
        vec![0.30, 0.12, -0.10, 1.00, 0.35, 0.08, 0.05],
        vec![0.15, 0.28, 0.18, 0.35, 1.00, 0.04, 0.12],
        vec![0.35, 0.10, -0.22, 0.08, 0.04, 1.00, 0.25],
        vec![0.10, 0.32, -0.30, 0.05, 0.12, 0.25, 1.00],
    ];
    CgXvaMarketExtensions::default()
        .with_inflation_factors(inf_factors)
        .with_credit_factors(cr_factors)
        .with_full_correlation(full_corr)
}

fn zero_curve_from_spec(ref_date: Date, spec: &CgXvaZeroCurveSpec<f64>) -> ZeroCurve<f64> {
    ZeroCurve::try_new(ref_date, spec.pillar_times.clone(), spec.zero_rates.clone()).unwrap()
}

// ---------------------------------------------------------------------------
// Test 1: FxOption t=0 Parity vs AnalyticCcLgmFxOptionEngine & Put-Call Parity
// ---------------------------------------------------------------------------

#[test]
fn fx_atm_deltas_and_rhos_resolve_the_black_interval_before_expiry() {
    let cfg = CgXvaConfig::default().with_paths(9);
    let mut m = usd_eur_market();
    for curve in &mut m.zero_curves {
        curve.zero_rates.fill(0.);
    }
    m.fx_spots[0] = 1.;
    m.ir_vols.fill(0.);
    let ts = [0., 1.];
    for call in [true, false] {
        let trade = |k, t| {
            [CgXvaTradeSpec::FxOption(CamFxOption::new(
                1, 1., k, t, call, true,
            ))]
        };
        for std in [5e-5_f64, 0.] {
            m.fx_vols[0] = std;
            let tr = trade(1., 1.);
            let mono = try_compute_cg_xva_aad_greeks_with_extensions(
                &cfg,
                &m,
                &Default::default(),
                &tr,
                &ts,
            )
            .unwrap();
            let ck = try_compute_cg_xva_checkpointed_aad_greeks(&cfg, &m, &tr, &ts).unwrap();
            let si = try_compute_cg_xva_simd_aad_greeks(&cfg, &m, &tr, &ts).unwrap();
            let side = if call { 1. } else { -1. };
            let delta = side * (side * std * 0.5).norm_cdf();
            let rho = side * (-side * std * 0.5).norm_cdf();
            for (v, g) in [
                (mono.valuation, mono.t0_mtm_gradients.base),
                (ck.valuation, ck.t0_mtm_gradients),
                (si.valuation, si.t0_mtm_gradients),
            ] {
                assert_close(g.d_fx_spots[0], delta, 1e-13, 0., "ATM delta");
                assert_close(g.d_zero_rates[0][1], rho, 1e-13, 0., "domestic rho");
                assert_close(g.d_zero_rates[1][1], -delta, 1e-13, 0., "foreign rho");
                assert_close(
                    g.d_fx_vols[0],
                    (std * 0.5).norm_pdf(),
                    1e-13,
                    0.,
                    "ATM vega",
                );
                assert_eq!((v.discounted_epe[1], v.discounted_ene[1]), (0., 0.));
            }
        }
        let k = if call { 1. - 5e-15 } else { 1. + 5e-15 };
        let v = try_evaluate_cg_xva(&cfg, &m, &trade(k, 1.), &ts).unwrap();
        assert_eq!(v.t0_mtm, (1. - k).abs());
        assert!(matches!(
            try_evaluate_cg_xva(&cfg, &m, &trade(1., 0.), &ts),
            Err(CamAmcCubeError::InvalidTrade(_))
        ));
    }
}

#[test]
fn small_positive_fx_volatility_preserves_spot_gamma() {
    type D = Dual2<1>;
    let zero = D::from_value(0.);
    let mut m = usd_eur_market();
    m.ir_vols.fill(0.);
    let hazard = CgXvaHazardCurveSpec {
        pillar_times: vec![1.],
        hazard_rates: vec![zero],
    };
    let std = 5e-5;
    let market = CgXvaMarketInputs {
        reference_date: m.reference_date,
        zero_curves: m
            .zero_curves
            .into_iter()
            .map(|z| CgXvaZeroCurveSpec {
                ccy: z.ccy,
                pillar_times: z.pillar_times,
                zero_rates: vec![zero; 4],
            })
            .collect(),
        ir_reversions: m.ir_reversions,
        ir_vols: m.ir_vols,
        fx_spots: vec![D::variable(1., 0)],
        fx_vols: vec![std],
        correlation: m.correlation,
        cpty_hazard: hazard.clone(),
        own_hazard: hazard,
        lgd_counterparty: zero,
        lgd_own: zero,
        funding_borrow_spread: zero,
        funding_lend_spread: zero,
        im_funding_spread: zero,
        csa_threshold: None,
    };
    let tr = [CgXvaTradeSpec::FxOption(CamFxOption::call(
        1, 1., 1., 1., true,
    ))];
    let v =
        try_evaluate_cg_xva(&CgXvaConfig::default().with_paths(2), &market, &tr, &[0.]).unwrap();
    assert_close(
        v.t0_mtm.d2[0][0],
        (std * 0.5).norm_pdf() / std,
        1e-13,
        0.,
        "ATM gamma",
    );
}

#[test]
fn test1_fx_option_t0_analytic_parity_and_netting_set_put_call_parity() {
    let market = usd_eur_market();
    let dom_curve = zero_curve_from_spec(market.reference_date, &market.zero_curves[0]);
    let for_curve = zero_curve_from_spec(market.reference_date, &market.zero_curves[1]);
    let ir_dom = IrLgm1fParametrization::from_hull_white_constant(
        market.ir_reversions[0],
        market.ir_vols[0],
    )
    .unwrap();
    let ir_for = IrLgm1fParametrization::from_hull_white_constant(
        market.ir_reversions[1],
        market.ir_vols[1],
    )
    .unwrap();
    let fx = FxBsComponent::constant(market.fx_spots[0], market.fx_vols[0]).unwrap();
    let analytic = AnalyticCcLgmFxOptionEngine::try_new(
        &ir_dom,
        &ir_for,
        &fx,
        market.correlation[0][1],
        market.correlation[0][2],
        market.correlation[1][2],
    )
    .unwrap();

    let cfg = CgXvaConfig::default().with_paths(32).with_seed(2026_1001);
    let exposure_times = vec![0.5, 1.0, 1.5, 2.0];

    for &(strike, expiry, is_call, is_long) in &[
        (1.05, 1.5, true, true),
        (1.13, 2.0, true, false),
        (1.08, 1.75, false, true),
        (1.20, 2.5, false, false),
    ] {
        let notional = 2_500_000.0;
        let opt = CamFxOption::new(1, notional, strike, expiry, is_call, is_long);
        let val = try_evaluate_cg_xva(
            &cfg,
            &market,
            &[CgXvaTradeSpec::FxOption(opt)],
            &exposure_times,
        )
        .unwrap();
        let ref_unit = analytic
            .price(&dom_curve, &for_curve, expiry, strike, is_call)
            .unwrap();
        let expected = ref_unit * if is_long { notional } else { -notional };
        assert_close(
            val.t0_mtm,
            expected,
            1e-13,
            1e-12,
            &format!("fx_opt t0 parity K={strike} T={expiry} call={is_call} long={is_long}"),
        );
    }

    // Netting-set Put-Call Parity: [Long Call(K, T), Short Put(K, T)] == [FxForward(K, T)]
    // across t0_mtm, EPE, ENE, DIM, CVA, DVA, FCA, FBA, MVA, total_xva, and ALL AAD gradients!
    for &(expiry, label) in &[(2.0, "on_grid"), (1.75, "off_grid")] {
        let strike = 1.12;
        let notional = 3_000_000.0;
        let pc_trades = vec![
            CgXvaTradeSpec::FxOption(CamFxOption::call(1, notional, strike, expiry, true)),
            CgXvaTradeSpec::FxOption(CamFxOption::put(1, notional, strike, expiry, false)),
        ];
        let fwd_trades = vec![CgXvaTradeSpec::FxForward(CamFxForward::from_strike(
            1, notional, strike, expiry, true,
        ))];

        for &dim_mode in &[
            MvaDimMode::UnconditionalGaussian,
            MvaDimMode::conditional_regression(),
        ] {
            let cfg_p = CgXvaConfig::default()
                .with_paths(29)
                .with_seed(2026_1002)
                .with_dim_mode(dim_mode);
            let pc_simd =
                try_compute_cg_xva_simd_aad_greeks(&cfg_p, &market, &pc_trades, &exposure_times)
                    .unwrap();
            let fwd_simd =
                try_compute_cg_xva_simd_aad_greeks(&cfg_p, &market, &fwd_trades, &exposure_times)
                    .unwrap();
            let pc_ckpt = try_compute_cg_xva_checkpointed_aad_greeks(
                &cfg_p,
                &market,
                &pc_trades,
                &exposure_times,
            )
            .unwrap();
            let pc_mono =
                try_compute_cg_xva_aad_greeks(&cfg_p, &market, &pc_trades, &exposure_times)
                    .unwrap();

            assert_valuations_close(
                &pc_simd.valuation,
                &fwd_simd.valuation,
                1e-12,
                1e-10,
                &format!("put-call parity val {label} {dim_mode:?}"),
            );
            assert_base_gradients_close(
                &pc_simd.cva_gradients,
                &fwd_simd.cva_gradients,
                1e-12,
                1e-10,
                &format!("put-call parity cva grad {label} {dim_mode:?}"),
            );
            assert_base_gradients_close(
                &pc_simd.total_xva_gradients,
                &fwd_simd.total_xva_gradients,
                1e-12,
                1e-10,
                &format!("put-call parity tot grad {label} {dim_mode:?}"),
            );
            assert_base_gradients_close(
                &pc_simd.t0_mtm_gradients,
                &fwd_simd.t0_mtm_gradients,
                1e-12,
                1e-10,
                &format!("put-call parity t0 grad {label} {dim_mode:?}"),
            );
            assert_base_gradients_close(
                &pc_simd.total_xva_gradients,
                &pc_ckpt.total_xva_gradients,
                1e-12,
                1e-10,
                &format!("fx_opt simd vs ckpt {label} {dim_mode:?}"),
            );
            assert_base_gradients_close(
                &pc_simd.total_xva_gradients,
                &pc_mono.total_xva_gradients,
                1e-12,
                1e-10,
                &format!("fx_opt simd vs mono {label} {dim_mode:?}"),
            );
        }
    }

    // Zero-variance deterministic FxOption intrinsic fallback & put-call parity.
    let mut det_market = market.clone();
    det_market.ir_vols = vec![0.0, 0.0];
    det_market.fx_vols = vec![0.0];
    let det_pc = vec![
        CgXvaTradeSpec::FxOption(CamFxOption::call(1, 2_000_000.0, 1.11, 1.5, true)),
        CgXvaTradeSpec::FxOption(CamFxOption::put(1, 2_000_000.0, 1.11, 1.5, false)),
    ];
    let det_fwd = vec![CgXvaTradeSpec::FxForward(CamFxForward::from_strike(
        1,
        2_000_000.0,
        1.11,
        1.5,
        true,
    ))];
    let det_pc_rep =
        try_compute_cg_xva_simd_aad_greeks(&cfg, &det_market, &det_pc, &exposure_times).unwrap();
    let det_fwd_rep =
        try_compute_cg_xva_simd_aad_greeks(&cfg, &det_market, &det_fwd, &exposure_times).unwrap();
    assert_valuations_close(
        &det_pc_rep.valuation,
        &det_fwd_rep.valuation,
        1e-12,
        1e-10,
        "det fx_opt put-call parity",
    );
    for (m, &dim_m) in det_pc_rep.valuation.dynamic_im_profile.iter().enumerate() {
        assert!(
            dim_m.abs() < 1e-12,
            "deterministic fx_opt dynamic_im_profile[{m}]={dim_m:.3e} must vanish"
        );
    }
}

// ---------------------------------------------------------------------------
// Test 2: MtmResetXccy & Zciis Parity vs cam_amc_cube + Zero-Vol Clean-P&L
// ---------------------------------------------------------------------------

#[test]
fn test2_mtm_reset_xccy_and_zciis_cam_amc_cube_parity_and_deterministic_clean_pnl() {
    let market = usd_eur_market();
    let ext = usd_eur_full_extensions(0.01, 0.01);
    let dom_curve = zero_curve_from_spec(market.reference_date, &market.zero_curves[0]);
    let for_curve = zero_curve_from_spec(market.reference_date, &market.zero_curves[1]);
    let inf0_curve =
        zero_curve_from_spec(market.reference_date, &ext.inflation_factors[0].zero_curve);
    let inf1_curve =
        zero_curve_from_spec(market.reference_date, &ext.inflation_factors[1].zero_curve);

    let ir0 = IrLgm1fParametrization::from_hull_white_constant(
        market.ir_reversions[0],
        market.ir_vols[0],
    )
    .unwrap();
    let ir1 = IrLgm1fParametrization::from_hull_white_constant(
        market.ir_reversions[1],
        market.ir_vols[1],
    )
    .unwrap();
    let fx0 = FxBsComponent::constant(market.fx_spots[0], market.fx_vols[0]).unwrap();
    let inf0 = InfDkComponent::from_hull_white_constant(
        0,
        ext.inflation_factors[0].base_cpi,
        ext.inflation_factors[0].reversion,
        ext.inflation_factors[0].vol,
    )
    .unwrap();
    let inf1 = InfDkComponent::from_hull_white_constant(
        1,
        ext.inflation_factors[1].base_cpi,
        ext.inflation_factors[1].reversion,
        ext.inflation_factors[1].vol,
    )
    .unwrap();
    // 5x5 slice [ir0, ir1, fx0, inf0, inf1] from full_correlation.
    let corr5: Vec<Vec<f64>> = ext
        .full_correlation
        .as_ref()
        .unwrap()
        .iter()
        .take(5)
        .map(|row| row[..5].to_vec())
        .collect();
    let cam_ref = CrossAssetModel::try_new(
        vec![ir0, ir1],
        vec![fx0],
        vec![inf0, inf1],
        vec![],
        vec![],
        vec![],
        corr5,
    )
    .unwrap();
    let cam_mkt = CamMarketData::from_ir_curves(vec![&dom_curve, &for_curve])
        .with_inflation_curves(vec![&inf0_curve, &inf1_curve]);

    let mtm_fixed_float = CamFxResetSwap {
        foreign_ccy_idx: 1,
        foreign_notional: 2_000_000.0,
        start_time: 0.0,
        payment_times: vec![0.5, 1.0, 1.5, 2.0],
        accruals: vec![0.5; 4],
        domestic_leg: XccyLegKind::Floating { spread: 0.0015 },
        foreign_leg: XccyLegKind::Fixed { rate: 0.029 },
        receive_foreign_leg: true,
        exchange_initial_notional: true,
        exchange_final_notional: true,
    };
    let mtm_fwd_start = CamFxResetSwap {
        foreign_ccy_idx: 1,
        foreign_notional: 1_500_000.0,
        start_time: 0.5,
        payment_times: vec![1.0, 1.5, 2.0, 2.5],
        accruals: vec![0.5; 4],
        domestic_leg: XccyLegKind::Fixed { rate: 0.038 },
        foreign_leg: XccyLegKind::Floating { spread: -0.001 },
        receive_foreign_leg: false,
        exchange_initial_notional: true,
        exchange_final_notional: true,
    };
    let zciis_dom = CamZeroCouponInflationSwap {
        inf_idx: 0,
        notional: 3_000_000.0,
        fixed_rate: 0.022,
        maturity: 2.0,
        fixed_term_years: 2.0,
        receive_inflation: true,
    };
    let zciis_for = CamZeroCouponInflationSwap {
        inf_idx: 1,
        notional: 2_500_000.0,
        fixed_rate: 0.018,
        maturity: 2.5,
        fixed_term_years: 2.5,
        receive_inflation: false,
    };

    let cg_cfg = CgXvaConfig::default().with_paths(16).with_seed(2026_1003);
    let exp_times = vec![0.5, 1.0, 1.5, 2.0, 2.5];

    let checks: Vec<(&str, CamNettingTrade<f64>, CgXvaTradeSpec)> = vec![
        (
            "mtm_fixed_float",
            CamNettingTrade::FxResetSwap(mtm_fixed_float.clone()),
            CgXvaTradeSpec::MtmResetXccy(mtm_fixed_float.clone()),
        ),
        (
            "mtm_fwd_start",
            CamNettingTrade::FxResetSwap(mtm_fwd_start.clone()),
            CgXvaTradeSpec::MtmResetXccy(mtm_fwd_start.clone()),
        ),
        (
            "zciis_dom",
            CamNettingTrade::ZeroCouponInflationSwap(zciis_dom.clone()),
            CgXvaTradeSpec::Zciis(zciis_dom.clone()),
        ),
        (
            "zciis_for",
            CamNettingTrade::ZeroCouponInflationSwap(zciis_for.clone()),
            CgXvaTradeSpec::Zciis(zciis_for.clone()),
        ),
    ];

    for (name, cam_tr, cg_tr) in &checks {
        let ref_t0 = analytical_t0_trade_value(&cam_ref, &cam_mkt, cam_tr)
            .unwrap()
            .unwrap();
        let cg_val = try_evaluate_cg_xva_with_extensions(
            &cg_cfg,
            &market,
            &ext,
            std::slice::from_ref(cg_tr),
            &exp_times,
        )
        .unwrap();
        assert_close(
            cg_val.t0_mtm,
            ref_t0,
            1e-13,
            1e-11,
            &format!("{name} t0_mtm vs cam_amc_cube"),
        );
    }

    // Deterministic zero-vol clean-P&L continuity: dynamic_im_profile[m] < 1e-12 across every date.
    let mut det_market = market.clone();
    det_market.ir_vols = vec![0.0, 0.0];
    det_market.fx_vols = vec![0.0];
    let mut det_ext = ext.clone();
    for inf in &mut det_ext.inflation_factors {
        inf.vol = 0.0;
    }
    for cr in &mut det_ext.credit_factors {
        cr.vol = 0.0;
    }
    let det_trades = vec![
        CgXvaTradeSpec::MtmResetXccy(mtm_fixed_float.clone()),
        CgXvaTradeSpec::MtmResetXccy(mtm_fwd_start.clone()),
        CgXvaTradeSpec::Zciis(zciis_dom.clone()),
        CgXvaTradeSpec::Zciis(zciis_for.clone()),
    ];
    let det_val = try_evaluate_cg_xva_with_extensions(
        &cg_cfg,
        &det_market,
        &det_ext,
        &det_trades,
        &[0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5],
    )
    .unwrap();
    for (m, &dim_m) in det_val.dynamic_im_profile.iter().enumerate() {
        assert!(
            dim_m.abs() < 1e-12,
            "deterministic MtmResetXccy+Zciis dynamic_im_profile[{m}]={dim_m:.3e} must be < 1e-12"
        );
    }

    // Also verify smooth clean-P&L with non-zero vol across maturity (pull-to-par decay
    // ~ sqrt((0.5^3)/(1.0^3 - 0.5^3)) = sqrt(1/7) ~= 0.378, with no ex-cashflow jump spike).
    let smooth_cfg = CgXvaConfig::default().with_paths(256).with_seed(2026_1004);
    let zciis_val = try_evaluate_cg_xva_with_extensions(
        &smooth_cfg,
        &market,
        &ext,
        &[CgXvaTradeSpec::Zciis(zciis_dom)],
        &[0.5, 1.0, 1.5, 2.0],
    )
    .unwrap();
    let ratio = zciis_val.dynamic_im_profile[3] / zciis_val.dynamic_im_profile[2];
    assert!(
        (0.25..=0.55).contains(&ratio),
        "ZCIIS maturity bucket DIM should decay smoothly via pull-to-par without jump spike: ratio={ratio:.4}"
    );
}

// ---------------------------------------------------------------------------
// Test 3: Cds Fair-Spread Zero-NPV, Deterministic cr_vol=0 Parity, & Q^{N_0} Martingale
// ---------------------------------------------------------------------------

#[test]
fn cds_protection_and_midpoint_cashflows_survive_small_hazards() {
    let mut m = usd_eur_market();
    m.ir_vols[0] = 0.;
    m.zero_curves[0].zero_rates.fill(0.);
    let mut ext = usd_eur_full_extensions(0., 0.);
    let hazard = &mut ext.credit_factors[0].hazard_curve;
    hazard.hazard_rates.fill(1e-20);
    let cds = CamSingleNameCds {
        cr_idx: 0,
        ccy_idx: 0,
        notional: 1.,
        spread: 0.,
        recovery_rate: 0.4,
        start_time: 0.,
        payment_times: vec![1.],
        accruals: vec![1.],
        buy_protection: true,
    };
    let df = zero_curve_from_spec(m.reference_date, &m.zero_curves[0]);
    let fair = cds.try_fair_spread(&df, hazard).unwrap();
    let mass = -(-1e-20_f64).exp_m1();
    let pv = 0.6 * mass;
    let cfg = CgXvaConfig::default().with_paths(17).with_seed(42);
    let trades = [CgXvaTradeSpec::Cds(cds)];
    let ts = [0.2, 0.5, 1.];
    let mono = try_compute_cg_xva_aad_greeks_with_extensions(&cfg, &m, &ext, &trades, &ts).unwrap();
    let ck = try_compute_cg_xva_checkpointed_aad_greeks_with_extensions(
        &cfg, &m, &ext, &trades, &ts, None,
    )
    .unwrap();
    let si = try_compute_cg_xva_simd_aad_greeks_with_extensions(&cfg, &m, &ext, &trades, &ts, None)
        .unwrap();
    assert_close(fair, pv / (1. - 0.5 * mass), 1e-14, 0., "fair spread");
    for (v, g) in [
        (mono.valuation, mono.t0_mtm_gradients),
        (ck.valuation, ck.t0_mtm_gradients),
        (si.valuation, si.t0_mtm_gradients),
    ] {
        assert_close(v.t0_mtm, pv, 1e-14, 0., "CDS protection");
        assert_close(v.discounted_epe[0], pv, 1e-14, 0., "unsettled protection");
        assert_eq!(v.discounted_epe[1], 0.);
        assert_eq!(v.mva, 0.);
        assert_close(g.d_cr_hazard_rates[0][0], 0.6, 1e-14, 0., "credit delta");
        assert_close(
            g.base.d_zero_rates[0][0],
            -0.5 * pv,
            1e-14,
            0.,
            "midpoint DV01",
        );
    }
}

#[test]
fn test3_cds_fair_spread_zero_npv_det_parity_and_stochastic_martingale_conservation() {
    let market = usd_eur_market();
    let ext = usd_eur_full_extensions(0.012, 0.011);
    let dom_curve = zero_curve_from_spec(market.reference_date, &market.zero_curves[0]);
    let for_curve = zero_curve_from_spec(market.reference_date, &market.zero_curves[1]);

    // 1. Fair-spread zero-NPV (< 1e-13) for domestic (spot & forward-starting) and foreign CDS.
    let mut cds_dom = CamSingleNameCds {
        cr_idx: 0,
        ccy_idx: 0,
        notional: 5_000_000.0,
        spread: 0.0,
        recovery_rate: 0.40,
        start_time: 0.0,
        payment_times: vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
        accruals: vec![0.5; 6],
        buy_protection: true,
    };
    cds_dom.spread = cds_dom.fair_spread(&dom_curve, &ext.credit_factors[0].hazard_curve);

    let mut cds_for_fwd = CamSingleNameCds {
        cr_idx: 1,
        ccy_idx: 1,
        notional: 4_000_000.0,
        spread: 0.0,
        recovery_rate: 0.35,
        start_time: 1.0,
        payment_times: vec![1.5, 2.0, 2.5, 3.0],
        accruals: vec![0.5; 4],
        buy_protection: false,
    };
    cds_for_fwd.spread = cds_for_fwd.fair_spread(&for_curve, &ext.credit_factors[1].hazard_curve);

    let cfg_fast = CgXvaConfig::default().with_paths(16).with_seed(2026_1005);
    let val_dom_fair = try_evaluate_cg_xva_with_extensions(
        &cfg_fast,
        &market,
        &ext,
        &[CgXvaTradeSpec::Cds(cds_dom.clone())],
        &[0.5, 1.0, 2.0, 3.0],
    )
    .unwrap();
    assert!(
        val_dom_fair.t0_mtm.abs() < 1e-13 * cds_dom.notional,
        "domestic fair-spread CDS t0_mtm={:.3e} must be < 1e-13",
        val_dom_fair.t0_mtm
    );

    let val_for_fair = try_evaluate_cg_xva_with_extensions(
        &cfg_fast,
        &market,
        &ext,
        &[CgXvaTradeSpec::Cds(cds_for_fwd.clone())],
        &[0.5, 1.0, 2.0, 3.0],
    )
    .unwrap();
    assert!(
        val_for_fair.t0_mtm.abs() < 1e-13 * cds_for_fwd.notional,
        "foreign forward-starting fair-spread CDS t0_mtm={:.3e} must be < 1e-13",
        val_for_fair.t0_mtm
    );

    // 2. Deterministic cr_vol = 0 midpoint parity (and zero-vol clean-P&L continuity).
    let mut det_mkt = market.clone();
    det_mkt.ir_vols = vec![0.0, 0.0];
    det_mkt.fx_vols = vec![0.0];
    let det_ext = usd_eur_full_extensions(0.0, 0.0);
    let cds_off_mkt = CamSingleNameCds {
        cr_idx: 0,
        ccy_idx: 0,
        notional: 2_000_000.0,
        spread: 0.008, // off-market spread so NPV != 0
        recovery_rate: 0.40,
        start_time: 0.0,
        payment_times: vec![1.0, 2.0, 3.0],
        accruals: vec![1.0; 3],
        buy_protection: true,
    };
    let det_exp = vec![0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0];
    let det_val = try_evaluate_cg_xva_with_extensions(
        &cfg_fast,
        &det_mkt,
        &det_ext,
        &[CgXvaTradeSpec::Cds(cds_off_mkt.clone())],
        &det_exp,
    )
    .unwrap();
    // Independent closed-form deterministic midpoint CDS PV at each exposure date t_m.
    let haz0 = &det_ext.credit_factors[0].hazard_curve;
    for (m, &t_m) in det_exp.iter().enumerate() {
        let mut expected_pv = 0.0;
        for (j, (&t_j, &tau_j)) in cds_off_mkt
            .payment_times
            .iter()
            .zip(&cds_off_mkt.accruals)
            .enumerate()
        {
            if t_m >= t_j - 1e-12 {
                continue;
            }
            let s_j = if j == 0 {
                cds_off_mkt.start_time
            } else {
                cds_off_mkt.payment_times[j - 1]
            };
            let m_j = 0.5 * (s_j + t_j);
            let s_start = haz0.survival_probability(s_j);
            let s_pay = haz0.survival_probability(t_j);
            let df_pay = dom_curve.discount_factor(t_j) / dom_curve.discount_factor(t_m);
            expected_pv -= cds_off_mkt.spread * tau_j * s_pay * df_pay;
            if t_m < m_j - 1e-12 {
                let df_mid = dom_curve.discount_factor(m_j) / dom_curve.discount_factor(t_m);
                expected_pv += ((1.0 - cds_off_mkt.recovery_rate)
                    - 0.5 * cds_off_mkt.spread * tau_j)
                    * (s_start - s_pay)
                    * df_mid;
            }
        }
        expected_pv *= cds_off_mkt.notional;
        let expected_deflated = expected_pv * dom_curve.discount_factor(t_m);
        let actual_deflated = det_val.discounted_epe[m] - det_val.discounted_ene[m];
        assert_close(
            actual_deflated,
            expected_deflated,
            1e-13,
            1e-10,
            &format!("det cr_vol=0 midpoint parity at t={t_m}"),
        );
        assert!(
            det_val.dynamic_im_profile[m].abs() < 1e-12,
            "det cr_vol=0 CDS dynamic_im_profile[{m}]={:.3e} must vanish",
            det_val.dynamic_im_profile[m]
        );
    }

    // 3. Stochastic cr_vol > 0 Q^{N_0} martingale conservation with strong IR-CR & FX-CR correlation!
    // Uses forward-starting domestic & foreign CDS (no cashflows before t=1.5) and a 1-period
    // spot-starting CDS evaluated at t=0.25 (before midpoint 0.5) and t=0.75 (after midpoint 0.5).
    let mart_cfg = CgXvaConfig::default()
        .with_paths(4096)
        .with_seed(2026_1006)
        .with_path_generator(CamPathGenerator::SobolQmc);
    let mart_ext = usd_eur_full_extensions(0.015, 0.014);

    let cds_dom_fwd_off = CamSingleNameCds {
        cr_idx: 0,
        ccy_idx: 0,
        notional: 1_000_000.0,
        spread: 0.005,
        recovery_rate: 0.40,
        start_time: 1.5,
        payment_times: vec![2.0, 2.5, 3.0],
        accruals: vec![0.5; 3],
        buy_protection: true,
    };
    let cds_for_fwd_off = CamSingleNameCds {
        cr_idx: 1,
        ccy_idx: 1,
        notional: 1_000_000.0,
        spread: 0.004,
        recovery_rate: 0.40,
        start_time: 1.5,
        payment_times: vec![2.0, 2.5, 3.0],
        accruals: vec![0.5; 3],
        buy_protection: true,
    };
    for (label, cds_spec) in [
        ("dom_fwd_cds", cds_dom_fwd_off),
        ("for_fwd_cds", cds_for_fwd_off),
    ] {
        let exp = vec![0.5, 1.0, 1.5];
        let val = try_evaluate_cg_xva_with_extensions(
            &mart_cfg,
            &market,
            &mart_ext,
            &[CgXvaTradeSpec::Cds(cds_spec)],
            &exp,
        )
        .unwrap();
        assert!(val.t0_mtm.abs() > 1_000.0);
        for (m, &t_m) in exp.iter().enumerate() {
            let e_v_deflated = val.discounted_epe[m] - val.discounted_ene[m];
            assert_close(
                e_v_deflated,
                val.t0_mtm,
                2.5e-3,
                25.0,
                &format!("{label} Q^N0 martingale conservation at t={t_m}"),
            );
        }
    }

    // Single-period foreign CDS [0, 1.0] (midpoint m_0 = 0.5):
    // - At t = 0.25 < m_0: E[V(0.25)/N_0(0.25)] == V(0)
    // - At t = 0.75 > m_0: default settled at 0.5, only coupon at 1.0 remains:
    //   E[V(0.75)/N_0(0.75)] == -N * spread * tau * S_0(1.0) * P_for(0, 1.0) * S_FX(0).
    let cds_1p_for = CamSingleNameCds {
        cr_idx: 1,
        ccy_idx: 1,
        notional: 1_000_000.0,
        spread: 0.015,
        recovery_rate: 0.40,
        start_time: 0.0,
        payment_times: vec![1.0],
        accruals: vec![1.0],
        buy_protection: true,
    };
    let val_1p = try_evaluate_cg_xva_with_extensions(
        &mart_cfg,
        &market,
        &mart_ext,
        &[CgXvaTradeSpec::Cds(cds_1p_for.clone())],
        &[0.25, 0.75],
    )
    .unwrap();
    let e_pre_mid = val_1p.discounted_epe[0] - val_1p.discounted_ene[0];
    let e_post_mid = val_1p.discounted_epe[1] - val_1p.discounted_ene[1];
    assert_close(
        e_pre_mid,
        val_1p.t0_mtm,
        2.5e-3,
        25.0,
        "1-period foreign CDS pre-midpoint martingale",
    );
    let expected_post_mid = -cds_1p_for.notional
        * cds_1p_for.spread
        * mart_ext.credit_factors[1]
            .hazard_curve
            .survival_probability(1.0)
        * for_curve.discount_factor(1.0)
        * market.fx_spots[0];
    assert_close(
        e_post_mid,
        expected_post_mid,
        2.5e-3,
        25.0,
        "1-period foreign CDS post-midpoint surviving-coupon martingale",
    );
}

// ---------------------------------------------------------------------------
// Test 4: 3-Engine AAD Parity (n_paths = 13, 19, 29), Central FD Parity,
//         Both DIM Modes, Zero-Vol Rank Reduction, & O(1-chunk) Peak Tape
// ---------------------------------------------------------------------------

fn full_multiasset_portfolio() -> Vec<CgXvaTradeSpec> {
    vec![
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: 2_000_000.0,
            fixed_rate: 0.039,
            start_time: 0.0,
            payment_times: vec![0.5, 1.0, 1.5, 2.0],
            accruals: vec![0.5; 4],
            is_payer: true,
        }),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 1_200_000.0, 1.11, 1.5, true)),
        CgXvaTradeSpec::ConstNotionalXccy(CamConstNotionalXccyFixedFloat {
            foreign_ccy_idx: 1,
            domestic_notional: 1_100_000.0,
            foreign_notional: 1_000_000.0,
            start_time: 0.0,
            payment_times: vec![0.5, 1.0, 1.5, 2.0],
            accruals: vec![0.5; 4],
            domestic_leg: XccyLegKind::Floating { spread: 0.001 },
            foreign_leg: XccyLegKind::Fixed { rate: 0.027 },
            receive_foreign_leg: true,
            exchange_initial_notional: false,
            exchange_final_notional: true,
        }),
        CgXvaTradeSpec::FxOption(CamFxOption::call(1, 1_500_000.0, 1.12, 1.75, true)),
        CgXvaTradeSpec::FxOption(CamFxOption::put(1, 1_000_000.0, 1.08, 2.0, false)),
        CgXvaTradeSpec::MtmResetXccy(CamFxResetSwap {
            foreign_ccy_idx: 1,
            foreign_notional: 1_200_000.0,
            start_time: 0.0,
            payment_times: vec![0.5, 1.0, 1.5, 2.0],
            accruals: vec![0.5; 4],
            domestic_leg: XccyLegKind::Floating { spread: 0.0012 },
            foreign_leg: XccyLegKind::Fixed { rate: 0.028 },
            receive_foreign_leg: false,
            exchange_initial_notional: true,
            exchange_final_notional: true,
        }),
        CgXvaTradeSpec::Zciis(CamZeroCouponInflationSwap {
            inf_idx: 0,
            notional: 1_500_000.0,
            fixed_rate: 0.023,
            maturity: 1.75,
            fixed_term_years: 1.75,
            receive_inflation: true,
        }),
        CgXvaTradeSpec::Zciis(CamZeroCouponInflationSwap {
            inf_idx: 1,
            notional: 1_200_000.0,
            fixed_rate: 0.019,
            maturity: 2.0,
            fixed_term_years: 2.0,
            receive_inflation: false,
        }),
        CgXvaTradeSpec::Cds(CamSingleNameCds {
            cr_idx: 0,
            ccy_idx: 0,
            notional: 2_000_000.0,
            spread: 0.012,
            recovery_rate: 0.40,
            start_time: 0.0,
            payment_times: vec![0.5, 1.0, 1.5, 2.0],
            accruals: vec![0.5; 4],
            buy_protection: true,
        }),
        CgXvaTradeSpec::Cds(CamSingleNameCds {
            cr_idx: 1,
            ccy_idx: 1,
            notional: 1_500_000.0,
            spread: 0.010,
            recovery_rate: 0.35,
            start_time: 0.5,
            payment_times: vec![1.0, 1.5, 2.0],
            accruals: vec![0.5; 3],
            buy_protection: false,
        }),
    ]
}

#[test]
fn test4_three_engine_aad_parity_central_fd_both_dim_modes_and_o1_chunk_tape() {
    let market = usd_eur_market();
    let lgm0 = CgXvaIrLgmGridSpec::new(vec![], vec![0.05], vec![1.0], vec![0.0115, 0.0130]);
    let lgm1 = CgXvaIrLgmGridSpec::new(vec![], vec![0.04], vec![1.0], vec![0.0095, 0.0105]);
    let ext = usd_eur_full_extensions(0.012, 0.010).with_ir_lgm_grids(vec![Some(lgm0), Some(lgm1)]);
    let trades = full_multiasset_portfolio();
    let exposure_times = vec![0.5, 1.0, 1.5, 2.0];

    // 1. 3-engine AAD parity across non-multiples of 8 (n_paths = 13, 19, 29) & BOTH DIM modes.
    for &n_paths in &[13usize, 19, 29] {
        for &dim_mode in &[
            MvaDimMode::UnconditionalGaussian,
            MvaDimMode::conditional_regression(),
        ] {
            let cfg = CgXvaConfig::default()
                .with_paths(n_paths)
                .with_seed(2026_1010 + n_paths as u64)
                .with_dim_mode(dim_mode);
            let engine = CgXvaEngine::new(cfg);

            let mono = engine
                .try_compute_cg_xva_aad_greeks_with_extensions(
                    &market,
                    &ext,
                    &trades,
                    &exposure_times,
                )
                .unwrap();
            let ckpt = engine
                .try_compute_cg_xva_checkpointed_aad_greeks_with_extensions(
                    &market,
                    &ext,
                    &trades,
                    &exposure_times,
                    None,
                )
                .unwrap();
            let simd = engine
                .try_compute_cg_xva_simd_aad_greeks_with_extensions(
                    &market,
                    &ext,
                    &trades,
                    &exposure_times,
                    None,
                )
                .unwrap();

            let tag = format!("n={n_paths} {dim_mode:?}");
            assert_valuations_close(&simd.valuation, &mono.valuation, 1e-12, 1e-10, &tag);
            assert_valuations_close(&ckpt.valuation, &mono.valuation, 1e-12, 1e-10, &tag);

            assert_ext_gradients_close(
                &simd.cva_gradients,
                &mono.cva_gradients,
                1e-12,
                1e-10,
                &format!("{tag} cva simd vs mono"),
            );
            assert_ext_gradients_close(
                &ckpt.cva_gradients,
                &mono.cva_gradients,
                1e-12,
                1e-10,
                &format!("{tag} cva ckpt vs mono"),
            );
            assert_ext_gradients_close(
                &simd.total_xva_gradients,
                &mono.total_xva_gradients,
                1e-12,
                1e-10,
                &format!("{tag} tot simd vs mono"),
            );
            assert_ext_gradients_close(
                &ckpt.total_xva_gradients,
                &mono.total_xva_gradients,
                1e-12,
                1e-10,
                &format!("{tag} tot ckpt vs mono"),
            );
            assert_ext_gradients_close(
                &simd.t0_mtm_gradients,
                &mono.t0_mtm_gradients,
                1e-12,
                1e-10,
                &format!("{tag} t0 simd vs mono"),
            );
            assert_ext_gradients_close(
                &ckpt.t0_mtm_gradients,
                &mono.t0_mtm_gradients,
                1e-12,
                1e-10,
                &format!("{tag} t0 ckpt vs mono"),
            );

            // Verify parallel-sum invariant: base.d_ir_vols[c] == d_ir_lgm_alphas[c].iter().sum().
            for c in 0..2 {
                assert_close(
                    simd.total_xva_gradients.base.d_ir_vols[c],
                    simd.total_xva_gradients.d_ir_lgm_alphas[c]
                        .iter()
                        .sum::<f64>(),
                    1e-14,
                    1e-12,
                    &format!("{tag} parallel sum c={c}"),
                );
            }
        }
    }

    // 2. Also verify BermudanSwaption mixed with new trades under ConditionalRegression!
    let mut mixed_trades = trades.clone();
    mixed_trades.push(CgXvaTradeSpec::BermudanSwaption(CamBermudanSwaption::new(
        0,
        1_500_000.0,
        0.039,
        vec![0.5, 1.0, 1.5],
        vec![1.0, 1.5, 2.0],
        vec![0.5; 3],
        true,
        BermudanSettlement::Physical,
    )));
    let mixed_cfg = CgXvaConfig::default()
        .with_paths(19)
        .with_seed(2026_1015)
        .with_dim_mode(MvaDimMode::conditional_regression());
    let mixed_ckpt = try_compute_cg_xva_checkpointed_aad_greeks_with_extensions(
        &mixed_cfg,
        &market,
        &ext,
        &mixed_trades,
        &exposure_times,
        None,
    )
    .unwrap();
    let mixed_simd = try_compute_cg_xva_simd_aad_greeks_with_extensions(
        &mixed_cfg,
        &market,
        &ext,
        &mixed_trades,
        &exposure_times,
        None,
    )
    .unwrap();
    assert_ext_gradients_close(
        &mixed_simd.total_xva_gradients,
        &mixed_ckpt.total_xva_gradients,
        1e-12,
        1e-10,
        "mixed bermudan+new trades cond_reg simd vs ckpt",
    );

    // 3. Central FD parity (< 1e-8) across IR/FX/Inf/Cr deltas and vegas (both DIM modes).
    for &dim_mode in &[
        MvaDimMode::UnconditionalGaussian,
        MvaDimMode::conditional_regression(),
    ] {
        let fd_cfg = CgXvaConfig::default()
            .with_paths(19)
            .with_seed(2026_1020)
            .with_dim_mode(dim_mode);
        let simd = try_compute_cg_xva_simd_aad_greeks_with_extensions(
            &fd_cfg,
            &market,
            &ext,
            &trades,
            &exposure_times,
            None,
        )
        .unwrap();

        let eval_tot = |m: &CgXvaMarketInputs<f64>, e: &CgXvaMarketExtensions<f64>| {
            try_evaluate_cg_xva_with_extensions(&fd_cfg, m, e, &trades, &exposure_times)
                .unwrap()
                .total_xva
        };

        let check_fd = |name: &str,
                        aad: f64,
                        h: f64,
                        bump: &dyn Fn(
            f64,
        )
            -> (CgXvaMarketInputs<f64>, CgXvaMarketExtensions<f64>)| {
            let (mu, eu) = bump(h);
            let (md, ed) = bump(-h);
            let fd = (eval_tot(&mu, &eu) - eval_tot(&md, &ed)) / (2.0 * h);
            assert_close(aad, fd, 1e-8, 1e-6, &format!("{dim_mode:?} FD {name}"));
        };

        // IR zero rates
        for c in 0..2 {
            for j in [0usize, 2] {
                check_fd(
                    &format!("zero[{c}][{j}]"),
                    simd.total_xva_gradients.base.d_zero_rates[c][j],
                    1e-6,
                    &|dh| {
                        let mut m = market.clone();
                        m.zero_curves[c].zero_rates[j] += dh;
                        (m, ext.clone())
                    },
                );
            }
        }
        // FX spot & FX vol
        check_fd(
            "fx_spot[0]",
            simd.total_xva_gradients.base.d_fx_spots[0],
            1e-6,
            &|dh| {
                let mut m = market.clone();
                m.fx_spots[0] += dh;
                (m, ext.clone())
            },
        );
        check_fd(
            "fx_vol[0]",
            simd.total_xva_gradients.base.d_fx_vols[0],
            1e-6,
            &|dh| {
                let mut m = market.clone();
                m.fx_vols[0] += dh;
                (m, ext.clone())
            },
        );
        // IR LGM step alphas
        for c in 0..2 {
            for (k, &d_alpha) in simd.total_xva_gradients.d_ir_lgm_alphas[c]
                .iter()
                .enumerate()
            {
                check_fd(&format!("ir_alpha[{c}][{k}]"), d_alpha, 1e-6, &|dh| {
                    let mut e = ext.clone();
                    e.ir_lgm_grids[c].as_mut().unwrap().alphas[k] += dh;
                    (market.clone(), e)
                });
            }
        }
        // Inflation zero rates & vols
        for i in 0..2 {
            check_fd(
                &format!("inf_zero[{i}][1]"),
                simd.total_xva_gradients.d_inf_zero_rates[i][1],
                1e-6,
                &|dh| {
                    let mut e = ext.clone();
                    e.inflation_factors[i].zero_curve.zero_rates[1] += dh;
                    (market.clone(), e)
                },
            );
            check_fd(
                &format!("inf_vol[{i}]"),
                simd.total_xva_gradients.d_inf_vols[i],
                1e-6,
                &|dh| {
                    let mut e = ext.clone();
                    e.inflation_factors[i].vol += dh;
                    (market.clone(), e)
                },
            );
        }
        // Credit hazard rates & vols
        for k in 0..2 {
            check_fd(
                &format!("cr_hazard[{k}][1]"),
                simd.total_xva_gradients.d_cr_hazard_rates[k][1],
                1e-6,
                &|dh| {
                    let mut e = ext.clone();
                    e.credit_factors[k].hazard_curve.hazard_rates[1] += dh;
                    (market.clone(), e)
                },
            );
            check_fd(
                &format!("cr_vol[{k}]"),
                simd.total_xva_gradients.d_cr_vols[k],
                1e-6,
                &|dh| {
                    let mut e = ext.clone();
                    e.credit_factors[k].vol += dh;
                    (market.clone(), e)
                },
            );
        }
    }

    // 4. Verify vol == 0.0 partial rank reduction (cr_vol == 0 while IR/FX/Inf vols > 0).
    let ext_zero_cr = usd_eur_full_extensions(0.0, 0.0);
    let zcr_cfg = CgXvaConfig::default().with_paths(13).with_seed(2026_1025);
    let zcr_mono = try_compute_cg_xva_aad_greeks_with_extensions(
        &zcr_cfg,
        &market,
        &ext_zero_cr,
        &trades,
        &exposure_times,
    )
    .unwrap();
    let zcr_simd = try_compute_cg_xva_simd_aad_greeks_with_extensions(
        &zcr_cfg,
        &market,
        &ext_zero_cr,
        &trades,
        &exposure_times,
        None,
    )
    .unwrap();
    assert_ext_gradients_close(
        &zcr_simd.total_xva_gradients,
        &zcr_mono.total_xva_gradients,
        1e-12,
        1e-10,
        "cr_vol=0 rank-reduced simd vs mono",
    );

    // 5. Strict O(1-chunk) peak_tape_ops invariance: peak_tape_ops(16) == peak_tape_ops(512).
    let cfg_16 = CgXvaConfig::default().with_paths(16).with_seed(2026_1030);
    let cfg_512 = CgXvaConfig::default().with_paths(512).with_seed(2026_1030);
    let rep_16 = try_compute_cg_xva_simd_aad_greeks_with_extensions(
        &cfg_16,
        &market,
        &ext,
        &trades,
        &exposure_times,
        None,
    )
    .unwrap();
    let rep_512 = try_compute_cg_xva_simd_aad_greeks_with_extensions(
        &cfg_512,
        &market,
        &ext,
        &trades,
        &exposure_times,
        None,
    )
    .unwrap();
    assert_eq!(rep_16.diagnostics.n_simd_chunks, 2);
    assert_eq!(rep_512.diagnostics.n_simd_chunks, 64);
    assert_eq!(
        rep_16.diagnostics.prefix_tape_ops,
        rep_512.diagnostics.prefix_tape_ops
    );
    assert_eq!(
        rep_16.diagnostics.peak_tape_ops, rep_512.diagnostics.peak_tape_ops,
        "peak_tape_ops must be strictly O(1-chunk) independent of n_paths"
    );
}

// ---------------------------------------------------------------------------
// Test 5: Multi-Currency LgmSwaptionVegaParConverter Recalibration Chain-Rule
//         (Normal & Black), Round-Trip, 1-Pillar HW Fallback, & Rollback
// ---------------------------------------------------------------------------

#[test]
fn test5_multiccy_lgm_swaption_vega_par_recalibration_chain_rule_and_round_trip() {
    let market = usd_eur_market();
    let dom_curve = zero_curve_from_spec(market.reference_date, &market.zero_curves[0]);
    let for_curve = zero_curve_from_spec(market.reference_date, &market.zero_curves[1]);

    let expiries = vec![1.0, 2.0, 3.0];
    let pillars_usd = LgmSwaptionPillar::coterminal_atm_strip(&expiries, 5.0, 0.5);
    let pillars_eur = LgmSwaptionPillar::coterminal_atm_strip(&expiries, 5.0, 0.5);

    let trades = vec![
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: 5_000_000.0,
            fixed_rate: 0.039,
            start_time: 0.0,
            payment_times: vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
            accruals: vec![0.5; 8],
            is_payer: true,
        }),
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 1,
            notional: 4_000_000.0,
            fixed_rate: 0.026,
            start_time: 0.0,
            payment_times: vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
            accruals: vec![0.5; 8],
            is_payer: false,
        }),
        CgXvaTradeSpec::FxOption(CamFxOption::call(1, 3_000_000.0, 1.12, 2.5, true)),
        CgXvaTradeSpec::MtmResetXccy(CamFxResetSwap {
            foreign_ccy_idx: 1,
            foreign_notional: 2_500_000.0,
            start_time: 0.0,
            payment_times: vec![1.0, 2.0, 3.0, 4.0],
            accruals: vec![1.0; 4],
            domestic_leg: XccyLegKind::Floating { spread: 0.001 },
            foreign_leg: XccyLegKind::Fixed { rate: 0.027 },
            receive_foreign_leg: true,
            exchange_initial_notional: true,
            exchange_final_notional: true,
        }),
    ];
    let exposure_times = vec![0.5, 1.0, 2.0, 3.0, 4.0];
    let cfg = CgXvaConfig::default().with_paths(29).with_seed(2026_1040);

    for (vol_kind, base_usd_vols, base_eur_vols, bump_h) in [
        (
            SwaptionImpliedVolKind::Normal,
            vec![0.0080, 0.0090, 0.0100],
            vec![0.0068, 0.0076, 0.0084],
            2e-7,
        ),
        (
            SwaptionImpliedVolKind::Black,
            vec![0.20, 0.22, 0.24],
            vec![0.22, 0.24, 0.26],
            8e-6,
        ),
    ] {
        let make_quotes =
            |pillars: &[LgmSwaptionPillar<f64>], vols: &[f64]| -> Vec<LgmSwaptionQuote<f64>> {
                pillars
                    .iter()
                    .zip(vols)
                    .map(|(p, &v)| match vol_kind {
                        SwaptionImpliedVolKind::Normal => LgmSwaptionQuote::atm_normal_vol(
                            p.expiry,
                            p.payment_times.clone(),
                            p.accruals.clone(),
                            v,
                        ),
                        SwaptionImpliedVolKind::Black => LgmSwaptionQuote::atm_black_vol(
                            p.expiry,
                            p.payment_times.clone(),
                            p.accruals.clone(),
                            v,
                        ),
                    })
                    .collect()
            };

        let calibrate_ext = |u_vols: &[f64], e_vols: &[f64]| -> CgXvaMarketExtensions<f64> {
            let ir_usd = calibrate_cam_ir_lgm1f_swaptions(
                &dom_curve,
                &[],
                &[market.ir_reversions[0]],
                &make_quotes(&pillars_usd, u_vols),
            )
            .unwrap();
            let ir_eur = calibrate_cam_ir_lgm1f_swaptions(
                &for_curve,
                &[],
                &[market.ir_reversions[1]],
                &make_quotes(&pillars_eur, e_vols),
            )
            .unwrap();
            let grid_usd = CgXvaIrLgmGridSpec::from_calibrated_swaptions(
                vec![],
                vec![market.ir_reversions[0]],
                &expiries,
                &ir_usd,
            )
            .unwrap();
            let grid_eur = CgXvaIrLgmGridSpec::from_calibrated_swaptions(
                vec![],
                vec![market.ir_reversions[1]],
                &expiries,
                &ir_eur,
            )
            .unwrap();
            CgXvaMarketExtensions::default()
                .with_ir_lgm_grids(vec![Some(grid_usd), Some(grid_eur)])
                .with_swaption_vega_par_specs(vec![
                    CgXvaSwaptionVegaParCurrencySpec {
                        ccy_idx: 0,
                        pillars: pillars_usd.clone(),
                        vol_kind,
                    },
                    CgXvaSwaptionVegaParCurrencySpec {
                        ccy_idx: 1,
                        pillars: pillars_eur.clone(),
                        vol_kind,
                    },
                ])
        };

        let ext = calibrate_ext(&base_usd_vols, &base_eur_vols);
        let simd = try_compute_cg_xva_simd_aad_greeks_with_extensions(
            &cfg,
            &market,
            &ext,
            &trades,
            &exposure_times,
            None,
        )
        .unwrap();
        let ckpt = try_compute_cg_xva_checkpointed_aad_greeks_with_extensions(
            &cfg,
            &market,
            &ext,
            &trades,
            &exposure_times,
            None,
        )
        .unwrap();
        let mono = try_compute_cg_xva_aad_greeks_with_extensions(
            &cfg,
            &market,
            &ext,
            &trades,
            &exposure_times,
        )
        .unwrap();

        let par_simd = simd.par_swaption_vegas.as_ref().unwrap();
        let par_ckpt = ckpt.par_swaption_vegas.as_ref().unwrap();
        let par_mono = mono.par_swaption_vegas.as_ref().unwrap();
        assert_eq!(par_simd.currencies.len(), 2);

        // Verify 3-engine parity + round-trip convert_par_vega_to_model_alpha_sensi (< 1e-13)
        // + central FD bump-and-recalibrate chain rule (< 1e-8) across both currencies!
        for c in 0..2 {
            let cs = par_simd.currency(c).unwrap();
            let cc = par_ckpt.currency(c).unwrap();
            let cm = par_mono.currency(c).unwrap();
            let grid = ext.ir_lgm_grids[c].as_ref().unwrap();
            let ir_c = grid.try_to_ir_parametrization::<f64>(None).unwrap();
            let curve_c = if c == 0 { &dom_curve } else { &for_curve };
            let pillars_c = if c == 0 { &pillars_usd } else { &pillars_eur };
            let converter =
                LgmSwaptionVegaParConverter::try_new(&ir_c, curve_c, pillars_c, vol_kind).unwrap();

            // Round-trip: J^T * (J^{-T} * v_alpha) == v_alpha (< 1e-13).
            for (metric, par_v, alpha_v) in [
                ("cva", &cs.cva_par_vega, &cs.cva_model_alpha_sensi),
                (
                    "total_xva",
                    &cs.total_xva_par_vega,
                    &cs.total_xva_model_alpha_sensi,
                ),
                ("t0_mtm", &cs.t0_mtm_par_vega, &cs.t0_mtm_model_alpha_sensi),
            ] {
                let rt = converter
                    .convert_par_vega_to_model_alpha_sensi(par_v)
                    .unwrap();
                for k in 0..expiries.len() {
                    assert_close(
                        rt[k],
                        alpha_v[k],
                        1e-13,
                        1e-10,
                        &format!("{vol_kind:?} ccy={c} {metric} round-trip[{k}]"),
                    );
                }
            }

            // Verify 1bp / 1pct scaling helpers & 3-engine parity.
            let cva_1bp = cs.cva_par_vega_1bp();
            let tot_1pct = cs.total_xva_par_vega_1pct();
            let t0_1bp = cs.t0_mtm_par_vega_1bp();
            for k in 0..expiries.len() {
                assert_close(cva_1bp[k], cs.cva_par_vega[k] * 1e-4, 1e-15, 1e-15, "1bp");
                assert_close(
                    tot_1pct[k],
                    cs.total_xva_par_vega[k] * 1e-2,
                    1e-15,
                    1e-15,
                    "1pct",
                );
                assert_close(
                    t0_1bp[k],
                    cs.t0_mtm_par_vega[k] * 1e-4,
                    1e-15,
                    1e-15,
                    "t0 1bp",
                );
                assert_close(
                    cs.total_xva_par_vega[k],
                    cc.total_xva_par_vega[k],
                    1e-12,
                    1e-10,
                    &format!("{vol_kind:?} ccy={c} simd vs ckpt[{k}]"),
                );
                assert_close(
                    cs.total_xva_par_vega[k],
                    cm.total_xva_par_vega[k],
                    1e-12,
                    1e-10,
                    &format!("{vol_kind:?} ccy={c} simd vs mono[{k}]"),
                );
            }
            assert_eq!(par_simd.cva_par_vega_1bp()[c], cva_1bp);
            assert_eq!(par_simd.total_xva_par_vega_1pct()[c], tot_1pct);

            // Exact Dual<1> recalibration chain-rule check (< 1e-12) + central FD bump-and-recalibrate (< 1e-8)!
            let curve_d = ZeroCurve::try_new(
                market.reference_date,
                market.zero_curves[c].pillar_times.clone(),
                market.zero_curves[c]
                    .zero_rates
                    .iter()
                    .map(|&r| Dual::<1>::from_value(r))
                    .collect(),
            )
            .unwrap();
            let base_c_vols = if c == 0 {
                &base_usd_vols
            } else {
                &base_eur_vols
            };
            for k in 0..expiries.len() {
                let quotes_d: Vec<LgmSwaptionQuote<Dual<1>>> = pillars_c
                    .iter()
                    .zip(base_c_vols)
                    .enumerate()
                    .map(|(m, (p, &v))| {
                        let vd = if m == k {
                            Dual::<1>::variable(v, 0)
                        } else {
                            Dual::<1>::from_value(v)
                        };
                        match vol_kind {
                            SwaptionImpliedVolKind::Normal => LgmSwaptionQuote::atm_normal_vol(
                                p.expiry,
                                p.payment_times.clone(),
                                p.accruals.clone(),
                                vd,
                            ),
                            SwaptionImpliedVolKind::Black => LgmSwaptionQuote::atm_black_vol(
                                p.expiry,
                                p.payment_times.clone(),
                                p.accruals.clone(),
                                vd,
                            ),
                        }
                    })
                    .collect();
                let ir_d = calibrate_cam_ir_lgm1f_swaptions(
                    &curve_d,
                    &[],
                    &[Dual::<1>::from_value(market.ir_reversions[c])],
                    &quotes_d,
                )
                .unwrap();
                let mut prev_t = 0.0;
                let d_alpha_d_par: Vec<f64> = expiries
                    .iter()
                    .map(|&t| {
                        let da = ir_d.alpha(0.5 * (prev_t + t)).d[0];
                        prev_t = t;
                        da
                    })
                    .collect();
                let exact_cva: f64 = cs
                    .cva_model_alpha_sensi
                    .iter()
                    .zip(&d_alpha_d_par)
                    .map(|(&va, &da)| va * da)
                    .sum();
                let exact_tot: f64 = cs
                    .total_xva_model_alpha_sensi
                    .iter()
                    .zip(&d_alpha_d_par)
                    .map(|(&va, &da)| va * da)
                    .sum();
                let exact_t0: f64 = cs
                    .t0_mtm_model_alpha_sensi
                    .iter()
                    .zip(&d_alpha_d_par)
                    .map(|(&va, &da)| va * da)
                    .sum();
                assert_close(
                    cs.cva_par_vega[k],
                    exact_cva,
                    1e-12,
                    1e-9,
                    &format!("{vol_kind:?} ccy={c} pillar={k} cva Dual<1> chain-rule"),
                );
                assert_close(
                    cs.total_xva_par_vega[k],
                    exact_tot,
                    1e-12,
                    1e-9,
                    &format!("{vol_kind:?} ccy={c} pillar={k} total_xva Dual<1> chain-rule"),
                );
                assert_close(
                    cs.t0_mtm_par_vega[k],
                    exact_t0,
                    1e-12,
                    1e-9,
                    &format!("{vol_kind:?} ccy={c} pillar={k} t0_mtm Dual<1> chain-rule"),
                );

                let (mut u_up, mut e_up) = (base_usd_vols.clone(), base_eur_vols.clone());
                let (mut u_dn, mut e_dn) = (base_usd_vols.clone(), base_eur_vols.clone());
                if c == 0 {
                    u_up[k] += bump_h;
                    u_dn[k] -= bump_h;
                } else {
                    e_up[k] += bump_h;
                    e_dn[k] -= bump_h;
                }
                let ext_up = calibrate_ext(&u_up, &e_up);
                let ext_dn = calibrate_ext(&u_dn, &e_dn);
                let val_up = try_evaluate_cg_xva_with_extensions(
                    &cfg,
                    &market,
                    &ext_up,
                    &trades,
                    &exposure_times,
                )
                .unwrap();
                let val_dn = try_evaluate_cg_xva_with_extensions(
                    &cfg,
                    &market,
                    &ext_dn,
                    &trades,
                    &exposure_times,
                )
                .unwrap();

                let fd_cva = (val_up.cva - val_dn.cva) / (2.0 * bump_h);
                let fd_tot = (val_up.total_xva - val_dn.total_xva) / (2.0 * bump_h);
                let fd_t0 = (val_up.t0_mtm - val_dn.t0_mtm) / (2.0 * bump_h);
                let cva_scale = cs
                    .cva_par_vega
                    .iter()
                    .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
                let tot_scale = cs
                    .total_xva_par_vega
                    .iter()
                    .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
                let t0_scale = cs
                    .t0_mtm_par_vega
                    .iter()
                    .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
                assert_close(
                    cs.cva_par_vega[k],
                    fd_cva,
                    1e-8,
                    1e-5_f64.max(1e-8 * cva_scale),
                    &format!("{vol_kind:?} ccy={c} pillar={k} cva par vega FD"),
                );
                assert_close(
                    cs.total_xva_par_vega[k],
                    fd_tot,
                    1e-8,
                    1e-5_f64.max(1e-8 * tot_scale),
                    &format!("{vol_kind:?} ccy={c} pillar={k} total_xva par vega FD"),
                );
                assert_close(
                    cs.t0_mtm_par_vega[k],
                    fd_t0,
                    1e-8,
                    1e-5_f64.max(1e-8 * t0_scale),
                    &format!("{vol_kind:?} ccy={c} pillar={k} t0_mtm par vega FD"),
                );
            }
        }
    }
}

#[test]
fn test6_legacy_1pillar_hw_par_vega_fallback_and_invalid_input_tape_rollback() {
    let mut market = usd_eur_market();
    // Use strong non-zero reversions so HW scaling ratio != 1.0.
    market.ir_reversions = vec![0.08, 0.06];
    let dom_curve = zero_curve_from_spec(market.reference_date, &market.zero_curves[0]);
    let trades = vec![
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: 5_000_000.0,
            fixed_rate: 0.039,
            start_time: 0.0,
            payment_times: vec![1.0, 2.0, 3.0, 4.0],
            accruals: vec![1.0; 4],
            is_payer: true,
        }),
        CgXvaTradeSpec::FxOption(CamFxOption::call(1, 2_000_000.0, 1.12, 2.0, true)),
    ];
    let exposure_times = vec![0.5, 1.0, 2.0, 3.0];
    let cfg = CgXvaConfig::default().with_paths(29).with_seed(2026_1050);

    let single_pillar = LgmSwaptionPillar::coterminal_atm_strip(&[2.0], 5.0, 0.5);
    let simd = try_compute_cg_xva_simd_aad_greeks(&cfg, &market, &trades, &exposure_times).unwrap();
    let ckpt = try_compute_cg_xva_checkpointed_aad_greeks(&cfg, &market, &trades, &exposure_times)
        .unwrap();

    for vol_kind in [
        SwaptionImpliedVolKind::Normal,
        SwaptionImpliedVolKind::Black,
    ] {
        let specs = vec![CgXvaSwaptionVegaParCurrencySpec {
            ccy_idx: 0,
            pillars: single_pillar.clone(),
            vol_kind,
        }];
        let par_simd = simd
            .try_convert_ir_par_swaption_vegas(&market, &specs)
            .unwrap();
        let par_ckpt = ckpt
            .try_convert_ir_par_swaption_vegas(&market, &specs)
            .unwrap();
        let cs = par_simd.currency(0).unwrap();
        assert_close(
            cs.total_xva_par_vega[0],
            par_ckpt.currency(0).unwrap().total_xva_par_vega[0],
            1e-12,
            1e-10,
            &format!("legacy 1-pillar {vol_kind:?} simd vs ckpt"),
        );

        // Verify central FD bump of the 1-pillar market swaption vol recalibrated to constant HW sigma!
        let base_iv = cs.base_implied_vols[0];
        let p0 = &single_pillar[0];
        let solve_hw_sigma = |target_iv: f64| -> f64 {
            let q = match vol_kind {
                SwaptionImpliedVolKind::Normal => LgmSwaptionQuote::atm_normal_vol(
                    p0.expiry,
                    p0.payment_times.clone(),
                    p0.accruals.clone(),
                    target_iv,
                ),
                SwaptionImpliedVolKind::Black => LgmSwaptionQuote::atm_black_vol(
                    p0.expiry,
                    p0.payment_times.clone(),
                    p0.accruals.clone(),
                    target_iv,
                ),
            };
            let target_ir =
                calibrate_cam_ir_lgm1f_swaptions(&dom_curve, &[], &[market.ir_reversions[0]], &[q])
                    .unwrap();
            let target_price = price_lgm1f_european_swaption(
                &target_ir,
                &dom_curve,
                p0.expiry,
                p0.swap_start,
                &p0.payment_times,
                &p0.accruals,
                {
                    let ps = dom_curve.discount_factor(p0.swap_start);
                    let pe = dom_curve.discount_factor(*p0.payment_times.last().unwrap());
                    let ann: f64 = p0
                        .payment_times
                        .iter()
                        .zip(&p0.accruals)
                        .map(|(&t, &tau)| dom_curve.discount_factor(t) * tau)
                        .sum();
                    (ps - pe) / ann
                },
                p0.is_payer,
            )
            .unwrap();
            brent_solve(
                |sig| {
                    let ir = IrLgm1fParametrization::from_hull_white_constant(
                        market.ir_reversions[0],
                        sig,
                    )
                    .unwrap();
                    let ps = dom_curve.discount_factor(p0.swap_start);
                    let pe = dom_curve.discount_factor(*p0.payment_times.last().unwrap());
                    let ann: f64 = p0
                        .payment_times
                        .iter()
                        .zip(&p0.accruals)
                        .map(|(&t, &tau)| dom_curve.discount_factor(t) * tau)
                        .sum();
                    price_lgm1f_european_swaption(
                        &ir,
                        &dom_curve,
                        p0.expiry,
                        p0.swap_start,
                        &p0.payment_times,
                        &p0.accruals,
                        (ps - pe) / ann,
                        p0.is_payer,
                    )
                    .unwrap()
                        - target_price
                },
                1e-6,
                0.2,
                1e-14,
                200,
            )
            .unwrap()
        };

        let h = 1e-6;
        let mut m_up = market.clone();
        m_up.ir_vols[0] = solve_hw_sigma(base_iv + h);
        let mut m_dn = market.clone();
        m_dn.ir_vols[0] = solve_hw_sigma(base_iv - h);
        let v_up = try_evaluate_cg_xva(&cfg, &m_up, &trades, &exposure_times).unwrap();
        let v_dn = try_evaluate_cg_xva(&cfg, &m_dn, &trades, &exposure_times).unwrap();
        let fd_tot = (v_up.total_xva - v_dn.total_xva) / (2.0 * h);
        let fd_cva = (v_up.cva - v_dn.cva) / (2.0 * h);
        assert_close(
            cs.total_xva_par_vega[0],
            fd_tot,
            1e-8,
            1e-5,
            &format!("legacy 1-pillar {vol_kind:?} total_xva par vega FD"),
        );
        assert_close(
            cs.cva_par_vega[0],
            fd_cva,
            1e-8,
            1e-5,
            &format!("legacy 1-pillar {vol_kind:?} cva par vega FD"),
        );
    }

    // Invalid inputs & strict tape-rollback checks on BOTH scalar TapeScope and SimdTapeScope!
    let two_pillars = LgmSwaptionPillar::coterminal_atm_strip(&[1.0, 2.0], 5.0, 0.5);
    let err_multi_legacy = simd.try_convert_ir_par_swaption_vegas(
        &market,
        &[CgXvaSwaptionVegaParCurrencySpec {
            ccy_idx: 0,
            pillars: two_pillars.clone(),
            vol_kind: SwaptionImpliedVolKind::Normal,
        }],
    );
    assert!(matches!(
        err_multi_legacy,
        Err(CamAmcCubeError::InvalidConfiguration(_))
    ));

    // Outer scalar TapeScope rollback check.
    let scalar_guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(3.0));
    let y = x * x;
    let len_before = TapeScope::with_active(|t| t.len());

    // 1) Misaligned alpha_times vs pillars
    let bad_ext_knots = CgXvaMarketExtensions::default()
        .with_ir_lgm_grids(vec![
            Some(CgXvaIrLgmGridSpec::new(
                vec![],
                vec![0.05],
                vec![1.5], // mismatch with pillar expiry 1.0
                vec![0.01, 0.012],
            )),
            None,
        ])
        .with_swaption_vega_par_specs(vec![CgXvaSwaptionVegaParCurrencySpec {
            ccy_idx: 0,
            pillars: two_pillars.clone(),
            vol_kind: SwaptionImpliedVolKind::Normal,
        }]);
    assert!(matches!(
        try_compute_cg_xva_checkpointed_aad_greeks_with_extensions(
            &cfg,
            &market,
            &bad_ext_knots,
            &trades,
            &exposure_times,
            None,
        ),
        Err(CamAmcCubeError::InvalidConfiguration(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // 2) Out-of-range ZCIIS inf_idx & mismatched CDS ccy_idx
    let bad_zciis = vec![CgXvaTradeSpec::Zciis(CamZeroCouponInflationSwap {
        inf_idx: 0,
        notional: 1_000_000.0,
        fixed_rate: 0.02,
        maturity: 2.0,
        fixed_term_years: 2.0,
        receive_inflation: true,
    })];
    assert!(matches!(
        try_evaluate_cg_xva_with_extensions(
            &cfg,
            &market,
            &CgXvaMarketExtensions::default(),
            &bad_zciis,
            &exposure_times,
        ),
        Err(CamAmcCubeError::InvalidTrade(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    let ext_with_cr = usd_eur_full_extensions(0.01, 0.01);
    let bad_cds = vec![CgXvaTradeSpec::Cds(CamSingleNameCds {
        cr_idx: 0,
        ccy_idx: 1, // credit_factors[0] has ccy_idx = 0
        notional: 1_000_000.0,
        spread: 0.01,
        recovery_rate: 0.4,
        start_time: 0.0,
        payment_times: vec![1.0, 2.0],
        accruals: vec![1.0, 1.0],
        buy_protection: true,
    })];
    assert!(matches!(
        try_compute_cg_xva_aad_greeks_with_extensions(
            &cfg,
            &market,
            &ext_with_cr,
            &bad_cds,
            &exposure_times,
        ),
        Err(CamAmcCubeError::InvalidTrade(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
    let adj_outer = TapeScope::gradient_from(y);
    assert_close(
        adj_outer.gradient(x),
        6.0,
        1e-14,
        1e-14,
        "outer scalar tape intact",
    );
    if let Some(mut t) = scalar_guard.stop() {
        t.clear();
    }

    // Outer 8-lane SimdTapeScope rollback check.
    let simd_guard = SimdTapeScope::guard();
    let sx = SimdTapeScope::input_splat(4.0);
    let sy = sx * sx;
    let simd_len_before = SimdTapeScope::with_active(|t| t.len());
    let bad_fx_opt = vec![CgXvaTradeSpec::FxOption(CamFxOption::call(
        1,
        1_000_000.0,
        -1.0,
        1.0,
        true,
    ))];
    assert!(matches!(
        try_compute_cg_xva_simd_aad_greeks_with_extensions(
            &cfg,
            &market,
            &CgXvaMarketExtensions::default(),
            &bad_fx_opt,
            &exposure_times,
            None,
        ),
        Err(CamAmcCubeError::InvalidTrade(_))
    ));
    assert_eq!(
        SimdTapeScope::with_active(|t| t.len()),
        simd_len_before,
        "outer SIMD tape must remain rolled back on error"
    );
    let simd_adj = SimdTapeScope::gradient_from(sy);
    assert_close(
        simd_adj.gradient_sum(sx),
        8.0 * 8.0,
        1e-14,
        1e-14,
        "outer SIMD tape intact",
    );
    if let Some(mut t) = simd_guard.stop() {
        t.clear();
    }
}

#[test]
fn test7_adversarial_par_vega_validation_small_std_fx_option_and_mixed_ccy() {
    let market = usd_eur_market();
    let exposure_times = vec![0.5, 1.0, 1.5, 2.0];
    let cfg = CgXvaConfig {
        n_paths: 24,
        ..CgXvaConfig::default()
    };

    // 1. Unvalidated CgXvaIrLgmGridSpec / empty zero_curves / mismatched market vectors return Err (no panic).
    let dummy_ext_grads = CgXvaExtendedGradientBundle {
        base: CgXvaGradientBundle {
            d_zero_rates: vec![vec![0.0; 4]; 2],
            d_ir_vols: vec![0.0; 2],
            d_fx_spots: vec![0.0],
            d_fx_vols: vec![0.0],
            d_cpty_hazard_rates: vec![0.0; 2],
            d_own_hazard_rates: vec![0.0; 2],
            d_funding_borrow_spread: 0.0,
            d_funding_lend_spread: 0.0,
            d_im_funding_spread: 0.0,
        },
        d_ir_lgm_alphas: vec![vec![0.0, 0.0], Vec::new()],
        d_inf_zero_rates: Vec::new(),
        d_inf_vols: Vec::new(),
        d_cr_hazard_rates: Vec::new(),
        d_cr_vols: Vec::new(),
    };
    let two_pillars = vec![
        LgmSwaptionPillar::atm(1.0, vec![2.0, 3.0], vec![1.0, 1.0]),
        LgmSwaptionPillar::atm(2.0, vec![3.0, 4.0], vec![1.0, 1.0]),
    ];
    let bad_grid_ext = CgXvaMarketExtensions::default().with_ir_lgm_grids(vec![
        Some(CgXvaIrLgmGridSpec::new(
            vec![],
            vec![0.05],
            vec![],
            vec![0.01, 0.012],
        )),
        None,
    ]);
    assert!(matches!(
        try_convert_ir_par_swaption_vegas_ext(
            &market,
            &bad_grid_ext,
            &dummy_ext_grads,
            &dummy_ext_grads,
            &dummy_ext_grads,
            &[CgXvaSwaptionVegaParCurrencySpec {
                ccy_idx: 0,
                pillars: two_pillars.clone(),
                vol_kind: SwaptionImpliedVolKind::Normal,
            }],
        ),
        Err(CamAmcCubeError::InvalidConfiguration(_))
    ));
    let mut empty_market = market.clone();
    empty_market.zero_curves.clear();
    assert!(matches!(
        try_convert_ir_par_swaption_vegas_ext(
            &empty_market,
            &CgXvaMarketExtensions::default(),
            &dummy_ext_grads,
            &dummy_ext_grads,
            &dummy_ext_grads,
            &[],
        ),
        Err(CamAmcCubeError::InvalidConfiguration(_))
    ));
    let mut short_vols_market = market.clone();
    short_vols_market.ir_vols.clear();
    assert!(matches!(
        try_convert_ir_par_swaption_vegas_ext(
            &short_vols_market,
            &CgXvaMarketExtensions::default(),
            &dummy_ext_grads,
            &dummy_ext_grads,
            &dummy_ext_grads,
            &[],
        ),
        Err(CamAmcCubeError::InvalidConfiguration(_))
    ));

    // 2. Invalid LgmSwaptionPillar schedules are rejected up-front in try_evaluate_cg_xva_with_extensions.
    let bad_pillar_ext = CgXvaMarketExtensions::default().with_swaption_vega_par_specs(vec![
        CgXvaSwaptionVegaParCurrencySpec {
            ccy_idx: 0,
            pillars: vec![LgmSwaptionPillar::atm(-1.0, vec![], vec![])],
            vol_kind: SwaptionImpliedVolKind::Normal,
        },
    ]);
    assert!(matches!(
        try_evaluate_cg_xva_with_extensions(
            &cfg,
            &market,
            &bad_pillar_ext,
            &[CgXvaTradeSpec::FxForward(CamFxForward::from_strike(
                1,
                1_000_000.0,
                1.10,
                2.0,
                true
            ))],
            &exposure_times,
        ),
        Err(CamAmcCubeError::InvalidConfiguration(_))
    ));

    // 3. CgXvaIrLgmGridSpec::from_calibrated_swaptions rejects non-piecewise-constant HW parametrization.
    let hw_ir = IrLgm1fParametrization::from_hull_white_constant(0.08, 0.01).unwrap();
    assert!(matches!(
        CgXvaIrLgmGridSpec::from_calibrated_swaptions(vec![], vec![0.08], &[1.0, 2.0], &hw_ir),
        Err(CamAmcCubeError::InvalidConfiguration(_))
    ));

    // 4. Small-std (fx_vol = 2e-15 & 1e-14) cancellation-free FxOption primal & AAD parity +
    //    zero-vol ATM-forward right-hand Black76 vega matching AnalyticCcLgmFxOptionEngine!
    for &(fx_vol, strike_mult, rate, label) in &[
        (2e-15_f64, 1.0_f64, 0.03_f64, "tiny_2e-15_atm"),
        (1e-14_f64, (-1e-14_f64).exp(), 0.0_f64, "tiny_1e-14_u1"),
        (0.0_f64, 1.0_f64, 0.03_f64, "zero_vol_atm_right_vega"),
    ] {
        let mut tiny_mkt = market.clone();
        tiny_mkt.zero_curves[0].zero_rates = vec![rate; 4];
        tiny_mkt.zero_curves[1].zero_rates = vec![rate; 4];
        tiny_mkt.fx_spots = vec![1.0];
        tiny_mkt.ir_vols = vec![0.0, 0.0];
        tiny_mkt.fx_vols = vec![fx_vol];
        let zc0 = ZeroCurve::try_new(
            tiny_mkt.reference_date,
            tiny_mkt.zero_curves[0].pillar_times.clone(),
            tiny_mkt.zero_curves[0].zero_rates.clone(),
        )
        .unwrap();
        let zc1 = ZeroCurve::try_new(
            tiny_mkt.reference_date,
            tiny_mkt.zero_curves[1].pillar_times.clone(),
            tiny_mkt.zero_curves[1].zero_rates.clone(),
        )
        .unwrap();
        let expiry = 1.0;
        let fwd_fx =
            tiny_mkt.fx_spots[0] * zc1.discount_factor(expiry) / zc0.discount_factor(expiry);
        let strike = fwd_fx * strike_mult;
        let notional = 10_000_000.0;
        let trades = vec![CgXvaTradeSpec::FxOption(CamFxOption::call(
            1, notional, strike, expiry, true,
        ))];

        let mono = try_compute_cg_xva_aad_greeks_with_extensions(
            &cfg,
            &tiny_mkt,
            &CgXvaMarketExtensions::default(),
            &trades,
            &[0.5, 1.0],
        )
        .unwrap();
        let chk = try_compute_cg_xva_checkpointed_aad_greeks_with_extensions(
            &cfg,
            &tiny_mkt,
            &CgXvaMarketExtensions::default(),
            &trades,
            &[0.5, 1.0],
            None,
        )
        .unwrap();
        let simd = try_compute_cg_xva_simd_aad_greeks_with_extensions(
            &cfg,
            &tiny_mkt,
            &CgXvaMarketExtensions::default(),
            &trades,
            &[0.5, 1.0],
            None,
        )
        .unwrap();

        // Compare against AnalyticCcLgmFxOptionEngine on Dual<1> wrt fx_vol.
        let cam_d = CrossAssetModel::try_ir_fx(
            vec![
                IrLgm1fParametrization::from_hull_white_constant(
                    Dual::<1>::from_value(tiny_mkt.ir_reversions[0]),
                    Dual::from_value(0.0),
                )
                .unwrap(),
                IrLgm1fParametrization::from_hull_white_constant(
                    Dual::from_value(tiny_mkt.ir_reversions[1]),
                    Dual::from_value(0.0),
                )
                .unwrap(),
            ],
            vec![
                FxBsComponent::constant(
                    Dual::from_value(tiny_mkt.fx_spots[0]),
                    Dual::<1>::variable(fx_vol, 0),
                )
                .unwrap(),
            ],
            tiny_mkt
                .correlation
                .iter()
                .map(|r| r.iter().map(|&c| Dual::from_value(c)).collect())
                .collect(),
        )
        .unwrap();
        let zc0_d = ZeroCurve::try_new(
            tiny_mkt.reference_date,
            tiny_mkt.zero_curves[0].pillar_times.clone(),
            tiny_mkt.zero_curves[0]
                .zero_rates
                .iter()
                .map(|&r| Dual::from_value(r))
                .collect(),
        )
        .unwrap();
        let zc1_d = ZeroCurve::try_new(
            tiny_mkt.reference_date,
            tiny_mkt.zero_curves[1].pillar_times.clone(),
            tiny_mkt.zero_curves[1]
                .zero_rates
                .iter()
                .map(|&r| Dual::from_value(r))
                .collect(),
        )
        .unwrap();
        let fx_eng_d = AnalyticCcLgmFxOptionEngine::from_cam(&cam_d, 0).unwrap();
        let ref_d = fx_eng_d
            .price(&zc0_d, &zc1_d, expiry, Dual::from_value(strike), true)
            .unwrap()
            * Dual::from_value(notional);

        let cam_f64 = CrossAssetModel::try_ir_fx(
            vec![
                IrLgm1fParametrization::from_hull_white_constant(tiny_mkt.ir_reversions[0], 0.0)
                    .unwrap(),
                IrLgm1fParametrization::from_hull_white_constant(tiny_mkt.ir_reversions[1], 0.0)
                    .unwrap(),
            ],
            vec![FxBsComponent::constant(tiny_mkt.fx_spots[0], fx_vol).unwrap()],
            tiny_mkt.correlation.clone(),
        )
        .unwrap();
        let ref_f64 = AnalyticCcLgmFxOptionEngine::from_cam(&cam_f64, 0)
            .unwrap()
            .price(&zc0, &zc1, expiry, strike, true)
            .unwrap()
            * notional;

        assert_close(
            simd.valuation.t0_mtm,
            ref_f64,
            1e-12,
            1e-12,
            &format!("{label} t0_mtm vs AnalyticCcLgmFxOptionEngine<f64>"),
        );
        assert_close(
            mono.valuation.t0_mtm,
            ref_f64,
            1e-12,
            1e-12,
            &format!("{label} mono t0_mtm"),
        );
        assert_close(
            chk.valuation.t0_mtm,
            ref_f64,
            1e-12,
            1e-12,
            &format!("{label} chk t0_mtm"),
        );
        let expected_vega = if fx_vol == 0.0 {
            notional
                * tiny_mkt.fx_spots[0]
                * zc1.discount_factor(expiry)
                * (expiry / std::f64::consts::TAU).sqrt()
        } else {
            ref_d.d[0]
        };
        assert_close(
            mono.t0_mtm_gradients.base.d_fx_vols[0],
            expected_vega,
            1e-10,
            1e-6,
            &format!("{label} mono fx vega"),
        );
        assert_close(
            chk.t0_mtm_gradients.base.d_fx_vols[0],
            expected_vega,
            1e-10,
            1e-6,
            &format!("{label} chk fx vega"),
        );
        assert_close(
            simd.t0_mtm_gradients.base.d_fx_vols[0],
            expected_vega,
            1e-10,
            1e-6,
            &format!("{label} simd fx vega"),
        );
    }

    // 5. Mixed multi-currency par-vega report: [None (1-pillar HW), Some(2-bucket LGM1F)] in one call.
    let grid_eur = CgXvaIrLgmGridSpec::new(vec![], vec![0.04], vec![1.0], vec![0.0085, 0.0095]);
    let p_usd = vec![LgmSwaptionPillar::atm(1.0, vec![2.0, 3.0], vec![1.0, 1.0])];
    let p_eur = vec![
        LgmSwaptionPillar::atm(1.0, vec![2.0, 3.0], vec![1.0, 1.0]),
        LgmSwaptionPillar::atm(2.0, vec![3.0, 4.0], vec![1.0, 1.0]),
    ];
    let mixed_ext = CgXvaMarketExtensions::default()
        .with_ir_lgm_grids(vec![None, Some(grid_eur)])
        .with_swaption_vega_par_specs(vec![
            CgXvaSwaptionVegaParCurrencySpec {
                ccy_idx: 0,
                pillars: p_usd,
                vol_kind: SwaptionImpliedVolKind::Normal,
            },
            CgXvaSwaptionVegaParCurrencySpec {
                ccy_idx: 1,
                pillars: p_eur,
                vol_kind: SwaptionImpliedVolKind::Black,
            },
        ]);
    let mixed_trades = vec![
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: 1_000_000.0,
            fixed_rate: 0.03,
            start_time: 0.0,
            payment_times: vec![1.0, 2.0, 3.0],
            accruals: vec![1.0, 1.0, 1.0],
            is_payer: true,
        }),
        CgXvaTradeSpec::FxOption(CamFxOption::call(1, 1_000_000.0, 1.12, 1.5, true)),
    ];
    let rep_mixed = try_compute_cg_xva_simd_aad_greeks_with_extensions(
        &cfg,
        &market,
        &mixed_ext,
        &mixed_trades,
        &exposure_times,
        None,
    )
    .unwrap();
    let pv = rep_mixed.par_swaption_vegas.as_ref().unwrap();
    assert_eq!(pv.currencies.len(), 2);
    assert_eq!(pv.currencies[0].cva_par_vega.len(), 1);
    assert_eq!(pv.currencies[1].cva_par_vega.len(), 2);
    assert!(pv.currencies[0].cva_par_vega[0].is_finite());
    assert!(pv.currencies[1].cva_par_vega.iter().all(|v| v.is_finite()));

    // 6. Generic CamSingleNameCds<Dual<1>>::try_fair_spread validates mismatched schedules & preserves AD.
    let mut bad_cds = CamSingleNameCds {
        cr_idx: 0,
        ccy_idx: 0,
        notional: 1_000_000.0,
        spread: 0.01,
        recovery_rate: 0.4,
        start_time: 0.0,
        payment_times: vec![1.0, 2.0],
        accruals: vec![1.0],
        buy_protection: true,
    };
    let zc0 = ZeroCurve::try_new(
        market.reference_date,
        market.zero_curves[0].pillar_times.clone(),
        market.zero_curves[0].zero_rates.clone(),
    )
    .unwrap();
    assert!(bad_cds.try_fair_spread(&zc0, &market.cpty_hazard).is_err());
    bad_cds.accruals = vec![1.0, 1.0];
    for (pillar_times, hazard_rates) in [
        (vec![], vec![]),
        (vec![1.], vec![-0.01]),
        (vec![1., 2.], vec![0.01]),
        (vec![2., 1.], vec![0.01, 0.05]),
    ] {
        let hazard = CgXvaHazardCurveSpec {
            pillar_times,
            hazard_rates,
        };
        assert!(matches!(
            bad_cds.try_fair_spread(&zc0, &hazard),
            Err(CamAmcCubeError::InvalidConfiguration(_))
        ));
        assert_eq!(bad_cds.fair_spread(&zc0, &hazard), 0.);
    }
    let cds_d = CamSingleNameCds {
        cr_idx: 0,
        ccy_idx: 0,
        notional: Dual::<1>::from_value(1_000_000.0),
        spread: Dual::from_value(0.01),
        recovery_rate: 0.4,
        start_time: 0.0,
        payment_times: vec![1.0, 2.0],
        accruals: vec![1.0, 1.0],
        buy_protection: true,
    };
    let haz_d = CgXvaHazardCurveSpec {
        pillar_times: market.cpty_hazard.pillar_times.clone(),
        hazard_rates: market
            .cpty_hazard
            .hazard_rates
            .iter()
            .map(|&h| Dual::<1>::variable(h, 0))
            .collect(),
    };
    let zc0_d = ZeroCurve::try_new(
        market.reference_date,
        market.zero_curves[0].pillar_times.clone(),
        market.zero_curves[0]
            .zero_rates
            .iter()
            .map(|&r| Dual::from_value(r))
            .collect(),
    )
    .unwrap();
    let fair_d = cds_d.try_fair_spread(&zc0_d, &haz_d).unwrap();
    assert!(fair_d.val > 0.0 && fair_d.d[0] > 0.0);
    let mut invalid = haz_d;
    invalid.hazard_rates.last_mut().unwrap().d[0] = f64::NAN;
    assert!(matches!(
        cds_d.try_fair_spread(&zc0_d, &invalid),
        Err(CamAmcCubeError::InvalidConfiguration(_))
    ));
}
