use ql_ad::{Dual, Real, TapeScope, TapeVar};
use ql_curves::FlatForwardCurve;
use ql_models::HullWhite1F;
use ql_time::Date;
use ql_xva::{
    BilateralFundingSpec, CamConstNotionalXccyFixedFloat, CamFxForward, CamPathGenerator,
    CamVanillaSwap, CgXvaConfig, CgXvaEngine, CgXvaHazardCurveSpec, CgXvaMarketInputs,
    CgXvaTradeSpec, CgXvaZeroCurveSpec, CollateralAccountConfig, CollateralLagMode, CrifRecord,
    CrifRiskType, ImScheduleAssetClass, ImScheduleTrade, NettingSetSwap, NpvCube, SimmProductClass,
    SimmVersion, XccyLegKind, XvaAllocationMethod, XvaCloseOutConvention,
    compare_simm_and_schedule, simm_cross_risk_class_psi, simm_curvature_scale_factor,
    simulate_collateral_account_cube, simulate_collateral_account_from_trade_cubes,
    simulate_hw1f_exposure_cube, try_allocate_netting_set_xva, try_evaluate_crif_simm_portfolio,
    try_evaluate_im_schedule,
};
use std::collections::BTreeMap;

fn assert_close(actual: f64, expected: f64, rel_tol: f64, abs_tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    let bound = abs_tol.max(rel_tol * expected.abs().max(actual.abs()));
    assert!(
        diff <= bound,
        "{label}: actual={actual:.10e}, expected={expected:.10e}, diff={diff:.3e} > bound={bound:.3e}"
    );
}

#[test]
fn test1_crif_simm_versions_v26_v27_v28_concentration_curvature_and_addons() {
    let mut fx_usd: BTreeMap<String, f64> = BTreeMap::new();
    fx_usd.insert("EUR".to_string(), 1.10);
    fx_usd.insert("JPY".to_string(), 1.0 / 150.0);

    // 1. Exact analytical check for 2-tenor USD IRCurve + EUR IRCurve + concentration threshold.
    // USD IR concentration threshold: v2.6 = 330M, v2.7 = 210M, v2.8 = 220M.
    // Use USD 5y sensitivity = 400M (above threshold for all 3 versions!) and 10y = 50M.
    let ir_records = vec![
        CrifRecord::new(
            "T1",
            SimmProductClass::RatesFx,
            CrifRiskType::IRCurve,
            "USD",
            "1",
            "5y",
            "OIS",
            "USD",
            400_000_000.0,
        ),
        CrifRecord::new(
            "T2",
            SimmProductClass::RatesFx,
            CrifRiskType::IRCurve,
            "USD",
            "1",
            "10y",
            "Libor3m",
            "USD",
            50_000_000.0,
        ),
        CrifRecord::new(
            "T3",
            SimmProductClass::RatesFx,
            CrifRiskType::IRCurve,
            "EUR",
            "1",
            "5y",
            "OIS",
            "EUR",
            100_000_000.0, // 110M USD -> below threshold (CR_EUR = 1.0)
        ),
    ];

    let rep26 = try_evaluate_crif_simm_portfolio(&ir_records, SimmVersion::V2_6, "USD", &fx_usd)
        .expect("v2.6 IR SIMM");
    let rep27 = try_evaluate_crif_simm_portfolio(&ir_records, SimmVersion::V2_7, "USD", &fx_usd)
        .expect("v2.7 IR SIMM");
    let rep28 = try_evaluate_crif_simm_portfolio(&ir_records, SimmVersion::V2_8, "USD", &fx_usd)
        .expect("v2.8 IR SIMM");

    // Verify exact v2.6 closed-form IR delta margin:
    let cr_usd_26 = (450_000_000.0_f64 / 330_000_000.0).sqrt();
    let ws1 = 60.0 * 400_000_000.0 * cr_usd_26;
    let ws2 = 60.0 * 50_000_000.0 * cr_usd_26;
    let k_usd_26 = (ws1 * ws1 + ws2 * ws2 + 2.0 * 0.993 * 0.95 * ws1 * ws2).sqrt();
    let s_usd_26 = (ws1 + ws2).clamp(-k_usd_26, k_usd_26);
    let k_eur_26 = 60.0 * 110_000_000.0; // CR_EUR = 1
    let g_26 = 1.0 / cr_usd_26;
    let expected_ir_26 =
        (k_usd_26 * k_usd_26 + k_eur_26 * k_eur_26 + 2.0 * 0.32 * g_26 * s_usd_26 * k_eur_26)
            .sqrt();
    assert_close(
        rep26.call.total_im,
        expected_ir_26,
        1e-12,
        1e-6,
        "v2.6 IR exact closed-form",
    );
    // Pure Delta has Call == Post.
    assert_close(
        rep26.call.total_im,
        rep26.post.total_im,
        1e-13,
        1e-8,
        "Delta Call == Post",
    );
    // Lower concentration threshold in v2.7 (210M vs 330M) and v2.8 (220M) produces higher IR IM.
    assert!(
        rep27.total_im > rep26.total_im && rep28.total_im > rep26.total_im,
        "v2.7/v2.8 tighter USD IR threshold must raise concentrated IM: v2.6={}, v2.7={}, v2.8={}",
        rep26.total_im,
        rep27.total_im,
        rep28.total_im
    );

    // 2. Currency conversion invariance: USD calc_ccy vs EUR calc_ccy.
    let mut fx_eur: BTreeMap<String, f64> = BTreeMap::new();
    fx_eur.insert("USD".to_string(), 1.0 / 1.10);
    let rep26_eur =
        try_evaluate_crif_simm_portfolio(&ir_records, SimmVersion::V2_6, "EUR", &fx_eur)
            .expect("v2.6 in EUR");
    assert_close(
        rep26_eur.total_im * 1.10,
        rep26.total_im,
        1e-12,
        1e-6,
        "SIMM currency conversion invariance",
    );

    // 3. Multi-risk-class portfolio with Vega, Curvature, BaseCorr, FX calc-ccy exclusion,
    //    EquityVol bucket 12 zero-curvature, ProductClassMultiplier, AddOnNotionalFactor, AddOnFixedAmount.
    let full_records = vec![
        CrifRecord::new(
            "IR1",
            SimmProductClass::RatesFx,
            CrifRiskType::IRCurve,
            "USD",
            "1",
            "10y",
            "OIS",
            "USD",
            250_000.0,
        ),
        CrifRecord::new(
            "INF1",
            SimmProductClass::RatesFx,
            CrifRiskType::Inflation,
            "USD",
            "",
            "",
            "",
            "USD",
            50_000.0,
        ),
        CrifRecord::new(
            "XCCY1",
            SimmProductClass::RatesFx,
            CrifRiskType::XCcyBasis,
            "USD",
            "",
            "",
            "",
            "USD",
            30_000.0,
        ),
        CrifRecord::new(
            "IRV1",
            SimmProductClass::RatesFx,
            CrifRiskType::IRVol,
            "USD",
            "",
            "1y",
            "",
            "USD",
            800_000.0,
        ),
        CrifRecord::new(
            "FX_CALC",
            SimmProductClass::RatesFx,
            CrifRiskType::FX,
            "USD", // excluded when calc_ccy == "USD"
            "",
            "",
            "",
            "USD",
            9_999_999.0,
        ),
        CrifRecord::new(
            "FX_EUR",
            SimmProductClass::RatesFx,
            CrifRiskType::FX,
            "EUR",
            "",
            "",
            "",
            "USD",
            500_000.0,
        ),
        CrifRecord::new(
            "FXV1",
            SimmProductClass::RatesFx,
            CrifRiskType::FXVol,
            "EURUSD",
            "",
            "6m",
            "",
            "USD",
            120_000.0,
        ),
        CrifRecord::new(
            "CQ1",
            SimmProductClass::Credit,
            CrifRiskType::CreditQ,
            "ISSUER_A",
            "1",
            "5y",
            "",
            "USD",
            80_000.0,
        ),
        CrifRecord::new(
            "BC1",
            SimmProductClass::Credit,
            CrifRiskType::BaseCorr,
            "CDX_IG",
            "",
            "3%",
            "",
            "USD",
            40_000.0,
        ),
        CrifRecord::new(
            "CNQ1",
            SimmProductClass::Credit,
            CrifRiskType::CreditNonQ,
            "CMBX_AAA",
            "1",
            "5y",
            "CMBX",
            "USD",
            15_000.0,
        ),
        CrifRecord::new(
            "EQ1",
            SimmProductClass::Equity,
            CrifRiskType::Equity,
            "AAPL",
            "5",
            "",
            "",
            "USD",
            300_000.0,
        ),
        CrifRecord::new(
            "EQV12",
            SimmProductClass::Equity,
            CrifRiskType::EquityVol,
            "VIX",
            "12",
            "3m",
            "",
            "USD",
            200_000.0,
        ),
        CrifRecord::new(
            "COM1",
            SimmProductClass::Commodity,
            CrifRiskType::Commodity,
            "WTI",
            "2",
            "",
            "",
            "USD",
            150_000.0,
        ),
        CrifRecord::new(
            "PCM",
            SimmProductClass::RatesFx,
            CrifRiskType::ProductClassMultiplier,
            "RatesFX",
            "",
            "",
            "",
            "",
            1.15,
        ),
        CrifRecord::new(
            "ANF",
            SimmProductClass::RatesFx,
            CrifRiskType::AddOnNotionalFactor,
            "EXOTIC_BOOK",
            "",
            "",
            "",
            "",
            2.0, // 2%
        ),
        CrifRecord::new(
            "NOT",
            SimmProductClass::RatesFx,
            CrifRiskType::Notional,
            "EXOTIC_BOOK",
            "",
            "",
            "",
            "USD",
            10_000_000.0,
        ),
        CrifRecord::new(
            "FIX",
            SimmProductClass::RatesFx,
            CrifRiskType::AddOnFixedAmount,
            "",
            "",
            "",
            "",
            "USD",
            50_000.0,
        ),
    ];

    for version in [SimmVersion::V2_6, SimmVersion::V2_7, SimmVersion::V2_8] {
        let rep = try_evaluate_crif_simm_portfolio(&full_records, version, "USD", &fx_usd)
            .expect("full multi-asset SIMM");
        assert!(rep.call.total_im > 0.0 && rep.post.total_im > 0.0);
        // Positive Vega causes positive Call curvature and zero Post curvature -> Call > Post.
        let rf_call = &rep.call.product_classes[&SimmProductClass::RatesFx];
        let rf_post = &rep.post.product_classes[&SimmProductClass::RatesFx];
        assert!(rf_call.interest_rate.curvature > 0.0);
        assert_close(
            rf_post.interest_rate.curvature,
            0.0,
            1e-12,
            1e-12,
            "Post single-positive IR curvature",
        );
        assert!(rep.call.total_im > rep.post.total_im);

        // Equity bucket 12 has zero curvature by ISDA SIMM v2.2+ rule, positive Vega.
        let eq_call = &rep.call.product_classes[&SimmProductClass::Equity];
        assert!(eq_call.equity.vega > 0.0);
        assert_close(
            eq_call.equity.curvature,
            0.0,
            1e-12,
            1e-12,
            "Equity bucket 12 curvature == 0",
        );

        // Verify add-ons: 2% of 10M = 200k, fixed = 50k, PCM = 0.15 * RatesFx base margin.
        assert_close(
            rep.call.notional_factor_addon,
            200_000.0,
            1e-12,
            1e-8,
            "Notional factor addon",
        );
        assert_close(rep.call.fixed_addon, 50_000.0, 1e-12, 1e-8, "Fixed addon");
        assert_close(
            rep.call.product_class_multiplier_addon,
            0.15 * rf_call.base_margin,
            1e-12,
            1e-6,
            "ProductClassMultiplier addon",
        );

        // Verify 6x6 cross-risk-class psi aggregation identity inside RatesFx.
        let psi = simm_cross_risk_class_psi(version);
        let ir_t = rf_call.interest_rate.total;
        let fx_t = rf_call.fx.total;
        let expected_rf_base = (ir_t * ir_t + fx_t * fx_t + 2.0 * psi[0][5] * ir_t * fx_t).sqrt();
        assert_close(
            rf_call.base_margin,
            expected_rf_base,
            1e-12,
            1e-6,
            "6x6 psi RatesFx aggregation",
        );
    }

    // 4. Monotonicity & super-linear scaling above concentration threshold.
    let make_scaled = |scale: f64| {
        vec![CrifRecord::new(
            "M1",
            SimmProductClass::RatesFx,
            CrifRiskType::IRCurve,
            "USD",
            "1",
            "10y",
            "OIS",
            "USD",
            300_000_000.0 * scale,
        )]
    };
    let im_1x =
        try_evaluate_crif_simm_portfolio(&make_scaled(1.0), SimmVersion::V2_8, "USD", &fx_usd)
            .unwrap()
            .total_im;
    let im_2x =
        try_evaluate_crif_simm_portfolio(&make_scaled(2.0), SimmVersion::V2_8, "USD", &fx_usd)
            .unwrap()
            .total_im;
    assert!(
        im_2x > 2.0 * im_1x,
        "concentration risk must produce super-linear IM scaling"
    );

    // 5. Verify curvature SF(t) formula for 2w (14d) and 1y (365d).
    assert_close(
        simm_curvature_scale_factor(14.0),
        0.5,
        1e-15,
        1e-15,
        "SF(14d)",
    );
    assert_close(
        simm_curvature_scale_factor(365.0),
        0.5 * 14.0 / 365.0,
        1e-15,
        1e-15,
        "SF(365d)",
    );
}

#[test]
fn test2_crif_simm_dual_sensitivities_zero_safety_and_tape_rollback() {
    let build_records = |x: [Dual<4>; 4]| -> Vec<CrifRecord<Dual<4>>> {
        vec![
            // Above concentration threshold in USD IR (threshold 220M in v2.8):
            CrifRecord::new(
                "IR_BIG",
                SimmProductClass::RatesFx,
                CrifRiskType::IRCurve,
                "USD",
                "1",
                "10y",
                "OIS",
                "USD",
                x[0],
            ),
            // Below concentration threshold in EUR FX:
            CrifRecord::new(
                "FX_EUR",
                SimmProductClass::RatesFx,
                CrifRiskType::FX,
                "EUR",
                "",
                "",
                "",
                "USD",
                x[1],
            ),
            // Positive IR Vega (triggers both Vega and Curvature):
            CrifRecord::new(
                "IR_VEGA",
                SimmProductClass::RatesFx,
                CrifRiskType::IRVol,
                "USD",
                "",
                "2y",
                "",
                "USD",
                x[2],
            ),
            // Equity delta in bucket 5:
            CrifRecord::new(
                "EQ_DELTA",
                SimmProductClass::Equity,
                CrifRiskType::Equity,
                "MSFT",
                "5",
                "",
                "",
                "USD",
                x[3],
            ),
        ]
    };

    let base = [300_000_000.0, 2_500_000.0, 1_200_000.0, 5_000_000.0];
    let dual_inputs: [Dual<4>; 4] = std::array::from_fn(|i| Dual::variable(base[i], i));
    let fx_dual: BTreeMap<String, Dual<4>> = BTreeMap::new();
    let dual_rep = try_evaluate_crif_simm_portfolio(
        &build_records(dual_inputs),
        SimmVersion::V2_8,
        "USD",
        &fx_dual,
    )
    .expect("Dual<4> SIMM evaluation");

    let fx_f64: BTreeMap<String, f64> = BTreeMap::new();
    let eval_f64 = |vals: [f64; 4]| {
        let recs: Vec<CrifRecord<f64>> = vec![
            CrifRecord::new(
                "IR_BIG",
                SimmProductClass::RatesFx,
                CrifRiskType::IRCurve,
                "USD",
                "1",
                "10y",
                "OIS",
                "USD",
                vals[0],
            ),
            CrifRecord::new(
                "FX_EUR",
                SimmProductClass::RatesFx,
                CrifRiskType::FX,
                "EUR",
                "",
                "",
                "",
                "USD",
                vals[1],
            ),
            CrifRecord::new(
                "IR_VEGA",
                SimmProductClass::RatesFx,
                CrifRiskType::IRVol,
                "USD",
                "",
                "2y",
                "",
                "USD",
                vals[2],
            ),
            CrifRecord::new(
                "EQ_DELTA",
                SimmProductClass::Equity,
                CrifRiskType::Equity,
                "MSFT",
                "5",
                "",
                "",
                "USD",
                vals[3],
            ),
        ];
        try_evaluate_crif_simm_portfolio(&recs, SimmVersion::V2_8, "USD", &fx_f64)
            .unwrap()
            .total_im
    };

    for i in 0..4 {
        let h = 1e-4 * base[i];
        let mut up = base;
        let mut dn = base;
        up[i] += h;
        dn[i] -= h;
        let fd = (eval_f64(up) - eval_f64(dn)) / (2.0 * h);
        assert_close(
            dual_rep.total_im.d[i],
            fd,
            1e-7,
            1e-6,
            &format!("SIMM Dual<4> derivative lane {i} vs FD"),
        );
    }

    // Zero sensitivity must stay finite (no sqrt(0) NaN in AD lanes).
    let zero_inputs: [Dual<4>; 4] = std::array::from_fn(|i| Dual::variable(0.0, i));
    let zero_rep = try_evaluate_crif_simm_portfolio(
        &build_records(zero_inputs),
        SimmVersion::V2_8,
        "USD",
        &fx_dual,
    )
    .expect("zero-sensitivity Dual<4> SIMM");
    assert_eq!(zero_rep.total_im.val(), 0.0);
    assert!(zero_rep.total_im.all_lanes_finite());

    // ArenaTape rollback_on_err length invariance on error paths.
    let guard = TapeScope::guard();
    let tv_amt = TapeScope::with_active(|t| t.input(100_000.0));
    let bad_records = vec![
        CrifRecord::new(
            "GOOD",
            SimmProductClass::RatesFx,
            CrifRiskType::IRCurve,
            "USD",
            "1",
            "5y",
            "OIS",
            "USD",
            tv_amt,
        ),
        CrifRecord::new(
            "BAD_TENOR",
            SimmProductClass::RatesFx,
            CrifRiskType::IRCurve,
            "USD",
            "1",
            "99y",
            "OIS",
            "USD",
            tv_amt * TapeVar::from_f64(2.0),
        ),
    ];
    let fx_tv: BTreeMap<String, TapeVar<f64>> = BTreeMap::new();
    let len_before = TapeScope::with_active(|t| t.ops.len());
    let err = try_evaluate_crif_simm_portfolio(&bad_records, SimmVersion::V2_6, "USD", &fx_tv);
    assert!(err.is_err());
    let len_after = TapeScope::with_active(|t| t.ops.len());
    assert_eq!(
        len_after, len_before,
        "try_evaluate_crif_simm_portfolio must roll back ArenaTape on error"
    );
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn test3_im_schedule_supervisory_rates_ngr_identities_and_simm_comparison() {
    // Verify all asset-class supervisory rates.
    assert_close(
        ImScheduleAssetClass::Rates.supervisory_rate(1.5),
        0.01,
        1e-15,
        1e-15,
        "Rates <2Y",
    );
    assert_close(
        ImScheduleAssetClass::Rates.supervisory_rate(3.0),
        0.02,
        1e-15,
        1e-15,
        "Rates 2-5Y",
    );
    assert_close(
        ImScheduleAssetClass::Rates.supervisory_rate(5.0),
        0.04,
        1e-15,
        1e-15,
        "Rates >=5Y",
    );
    assert_close(
        ImScheduleAssetClass::Credit.supervisory_rate(1.0),
        0.02,
        1e-15,
        1e-15,
        "Credit <2Y",
    );
    assert_close(
        ImScheduleAssetClass::Credit.supervisory_rate(4.0),
        0.05,
        1e-15,
        1e-15,
        "Credit 2-5Y",
    );
    assert_close(
        ImScheduleAssetClass::Credit.supervisory_rate(10.0),
        0.10,
        1e-15,
        1e-15,
        "Credit >=5Y",
    );
    assert_close(
        ImScheduleAssetClass::Fx.supervisory_rate(2.0),
        0.06,
        1e-15,
        1e-15,
        "FX",
    );
    assert_close(
        ImScheduleAssetClass::Equity.supervisory_rate(2.0),
        0.15,
        1e-15,
        1e-15,
        "Equity",
    );
    assert_close(
        ImScheduleAssetClass::Commodity.supervisory_rate(2.0),
        0.15,
        1e-15,
        1e-15,
        "Commodity",
    );

    // Case A: Partial offset (PV = +100k, -40k) -> Call NGR = 0.6, Post NGR = 0.0.
    let trades = vec![
        ImScheduleTrade {
            trade_id: "IRS_10Y".into(),
            asset_class: ImScheduleAssetClass::Rates,
            notional: 10_000_000.0, // 4% -> 400k
            present_value: 100_000.0,
            maturity_years: 10.0,
        },
        ImScheduleTrade {
            trade_id: "FX_FWD".into(),
            asset_class: ImScheduleAssetClass::Fx,
            notional: 5_000_000.0, // 6% -> 300k
            present_value: -40_000.0,
            maturity_years: 1.0,
        },
    ];
    let rep = try_evaluate_im_schedule(&trades).expect("IM schedule partial offset");
    assert_close(rep.gross_margin, 700_000.0, 1e-14, 1e-8, "GrossMargin");
    assert_close(rep.call.ngr, 0.6, 1e-14, 1e-14, "Call NGR");
    assert_close(
        rep.call.schedule_im,
        700_000.0 * (0.4 + 0.6 * 0.6),
        1e-14,
        1e-8,
        "Call Schedule IM",
    );
    assert_close(rep.post.ngr, 0.0, 1e-14, 1e-14, "Post NGR");
    assert_close(
        rep.post.schedule_im,
        700_000.0 * 0.4,
        1e-14,
        1e-8,
        "Post Schedule IM",
    );

    // Case B: GRC == 0 -> NGR defaults to 1.0 (full GrossMargin).
    let zero_pv_trades = vec![ImScheduleTrade {
        trade_id: "PAR_SWAP".into(),
        asset_class: ImScheduleAssetClass::Rates,
        notional: 10_000_000.0,
        present_value: 0.0,
        maturity_years: 3.0, // 2% -> 200k
    }];
    let rep_zero = try_evaluate_im_schedule(&zero_pv_trades).expect("IM schedule GRC=0");
    assert_close(rep_zero.call.ngr, 1.0, 1e-15, 1e-15, "NGR when GRC == 0");
    assert_close(
        rep_zero.call.schedule_im,
        200_000.0,
        1e-14,
        1e-8,
        "IM when GRC == 0",
    );

    // Case C: Collect/Post comparison helper against CRIF SIMM.
    let simm_recs = vec![CrifRecord::new(
        "IRS_10Y",
        SimmProductClass::RatesFx,
        CrifRiskType::IRCurve,
        "USD",
        "1",
        "10y",
        "OIS",
        "USD",
        5_000.0, // 5k DV01 -> 300k SIMM
    )];
    let simm_rep =
        try_evaluate_crif_simm_portfolio(&simm_recs, SimmVersion::V2_6, "USD", &BTreeMap::new())
            .unwrap();
    let cmp = compare_simm_and_schedule(&simm_rep, &rep);
    assert!(cmp.call_simm_is_lower, "300k SIMM < 532k Call Schedule IM");
    assert!(!cmp.post_simm_is_lower, "300k SIMM > 280k Post Schedule IM");
    assert_close(
        cmp.call_simm_minus_schedule,
        simm_rep.call.total_im - rep.call.schedule_im,
        1e-14,
        1e-8,
        "compare call diff",
    );
}

#[test]
fn collateral_profile_means_stay_finite_and_pending_calls_are_checked() {
    let mut cube = NpvCube::try_new(1, vec![1.], 2).unwrap();
    let immediate = CollateralAccountConfig::zero_threshold(0.);
    let lagged = CollateralAccountConfig::zero_threshold(0.5);
    for value in [f64::MAX, -f64::MAX] {
        cube.data.fill(value);
        let settled = simulate_collateral_account_cube(&cube, &immediate).unwrap();
        assert_eq!(settled.expected_collateral_balance[0][0], value);
        let pending = simulate_collateral_account_cube(&cube, &lagged).unwrap();
        assert_eq!(pending.expected_positive_exposure[0][0], value.max(0.));
        assert_eq!(pending.expected_negative_exposure[0][0], (-value).max(0.));
    }
    // A transfer can overflow even though its settlement falls after the grid.
    let bad = lagged.with_independent_amount(-f64::MAX);
    assert!(simulate_collateral_account_cube(&cube, &bad).is_err());
    cube.times[0] = f64::MAX;
    let bad = CollateralAccountConfig::zero_threshold(f64::MAX);
    assert!(simulate_collateral_account_cube(&cube, &bad).is_err());
}

#[test]
fn scaled_settled_accrual_retains_the_third_rate_derivative() {
    type J = ql_ad::Jet1<ql_ad::Dual2<1>>;
    let cube = NpvCube::new(1, vec![1.], 1);
    for (balance, rate) in [(1e-310, 720.), (1e300, -710.)] {
        let r = J {
            v: ql_ad::Dual2::variable(rate, 0),
            dv: ql_ad::Dual2::one(),
        };
        let config = CollateralAccountConfig::zero_threshold(0.)
            .with_accrual_rate(r)
            .with_initial_balance(J::from_f64(balance))
            .with_mtas(J::from_f64(1e20), J::from_f64(1e20));
        let amount = simulate_collateral_account_cube(&cube, &config)
            .unwrap()
            .collateral_cube
            .data[0];
        let factor = (rate * 0.5).exp();
        let expected = balance * factor * factor;
        for x in [
            amount.v.val,
            amount.dv.val,
            amount.dv.d1[0],
            amount.dv.d2[0][0],
        ] {
            assert_close(x, expected, 1e-14, 0., "settled collateral");
        }
    }
    // Both exp(−800) and the cube of the seed are out of range.
    let seed = 1e105;
    let rate = J {
        v: ql_ad::Dual2::variable(0., 0) * seed - 800.,
        dv: ql_ad::Dual2::from_value(seed),
    };
    let cfg = CollateralAccountConfig::zero_threshold(0.)
        .with_accrual_rate(rate)
        .with_initial_balance(J::one())
        .with_mtas(J::one(), J::one());
    let c = simulate_collateral_account_cube(&cube, &cfg).unwrap();
    assert_close(
        c.collateral_cube.data[0].dv.d2[0][0],
        3.667_874_584_177_687e-33,
        1e-14,
        0.,
        "scaled seed",
    );
}

#[test]
fn collateral_settlement_depends_only_on_the_observed_prefix() {
    let balances = |dates, lag: f64| {
        let mut cube = NpvCube::new(1, dates, 1);
        cube.data.fill(100.);
        simulate_collateral_account_cube(&cube, &CollateralAccountConfig::zero_threshold(lag))
            .unwrap()
            .collateral_cube
            .data
    };
    for (request, lag, before) in [(0., 1_f64.next_up(), 1.), (0.25, 0.5, 0.75_f64.next_down())] {
        let short = balances(vec![request, before], lag);
        let long = balances(vec![request, before, request + lag], lag);
        assert_eq!(long, [0., 0., 100.]);
        assert_eq!(short, long[..2]);
    }

    // Both dates and lag are integral ticks. Adding the two rounded
    // operands as years would postpone the seventh call by one tick.
    let dt = 1.0 / 26.;
    let times = (1..=9).map(|k| k as f64 * dt).collect();
    let mut cube = NpvCube::new(1, times, 1);
    cube.data[6..].fill(100.);
    let cfg = CollateralAccountConfig::zero_threshold(2. * dt);
    let report = simulate_collateral_account_cube(&cube, &cfg).unwrap();
    assert_eq!(report.collateral_cube.data[6..], [0., 0., 100.]);
    // Grids can also be constructed by dividing integer counts by a basis.
    assert_eq!(balances(vec![0.1, 0.2, 0.3], 0.2), [0., 0., 100.]);
    // At tick three only the multiplication grid remains possible. An
    // observation just before the sixth tick must not release the transfer.
    let mut times: Vec<_> = (1..=6).map(|i| i as f64 * 0.1).collect();
    times.insert(5, 0.6);
    let mut cube = NpvCube::new(1, times, 1);
    cube.data[3..].fill(100.);
    let cfg = CollateralAccountConfig::zero_threshold(0.2);
    let report = simulate_collateral_account_cube(&cube, &cfg).unwrap();
    assert_eq!(report.collateral_cube.data[5..], [0., 100.]);
}

#[test]
fn deleting_the_largest_trade_preserves_the_remaining_signed_exposure() {
    let f = Dual::<1>::from_value;
    let spec = BilateralFundingSpec {
        lgd_counterparty: f(1.),
        lgd_own: f(1.),
        funding_borrow_spread: f(0.),
        funding_lend_spread: f(0.),
        collateral_pay_spread: f(0.),
        collateral_rec_spread: f(0.),
        close_out: XvaCloseOutConvention::RiskFree,
    };
    let allocate = |trades: &[NpvCube<Dual<1>>]| {
        try_allocate_netting_set_xva(
            trades,
            None,
            &[f(1.)],
            &[f(0.5)],
            &[f(0.5)],
            f(0.),
            f(0.),
            &spec,
            XvaAllocationMethod::IncrementalStandalone,
        )
        .unwrap()
    };
    let flat = |x| {
        let mut cube = NpvCube::new(1, vec![1.], 1);
        cube.data[0] = x;
        cube
    };
    for sign in [1., -1.] {
        let small = flat(Dual::variable(-sign, 0));
        let reference = allocate(std::slice::from_ref(&small));
        let large = flat(f(sign * 1e20));
        for i in [0, 1] {
            let mut trades = [large.clone(), small.clone()];
            trades.swap(0, i);
            let r = allocate(&trades);
            let a = &r.trade_allocations[i];
            for (actual, total, remaining) in [
                (
                    a.allocated_epe[0],
                    r.netting_set_epe[0],
                    reference.netting_set_epe[0],
                ),
                (
                    a.allocated_ene[0],
                    r.netting_set_ene[0],
                    reference.netting_set_ene[0],
                ),
                (a.cva, r.netting_set_xva.cva, reference.netting_set_xva.cva),
                (a.dva, r.netting_set_xva.dva, reference.netting_set_xva.dva),
            ] {
                let expected = total - remaining;
                assert_eq!((actual.val, actual.d), (expected.val, expected.d));
            }
        }
    }
}

#[test]
fn csa_retains_thresholds_and_settled_calls_across_offsetting_marks() {
    let c = Dual::<2>::from_value;
    for sign in [1., -1.] {
        let mut cube = NpvCube::new(1, vec![1., 2., 3., 4.], 1);
        cube.data = [1e20, 10., 10., 10.].map(|x| c(sign * x)).to_vec();
        let threshold = Dual::variable(4., 0);
        let ia = Dual::variable(1., 1);
        for lag in [0., 1.] {
            let config = CollateralAccountConfig::zero_threshold(lag)
                .with_thresholds(threshold, threshold)
                .with_independent_amount(ia);
            let report = simulate_collateral_account_cube(&cube, &config).unwrap();
            let k = lag as usize;
            let first = report.collateralized_exposure_cube.data[k];
            if lag == 0. {
                assert_eq!(first.into_parts(), (threshold * sign - ia).into_parts());
            }
            let settled = report.collateral_cube.data[1 + k];
            assert_eq!(settled.val, sign * 6. + 1.);
            assert_eq!(settled.d, [-sign, 1.]);
            assert_eq!(
                report.collateralized_exposure_cube.data[1 + k].into_parts(),
                (threshold * sign - ia).into_parts()
            );
        }
    }
}

#[test]
fn csa_preserves_small_net_trades_and_interest_at_settlement() {
    let trades = [1e20, 2., -1e20].map(|mark| {
        let mut c = NpvCube::new(1, vec![1.], 1);
        c.data.fill(mark);
        c
    });
    let cfg = CollateralAccountConfig::zero_threshold(0.).with_thresholds(100., 100.);
    let net = simulate_collateral_account_from_trade_cubes(&trades, &cfg).unwrap();
    assert_eq!(net.collateralized_exposure_cube.data[0], 2.);

    // At t=2 the reduction to five has been requested but earns no interest.
    // The full settled balance accrues one unit before the reduction at t=3.
    let mut cube = NpvCube::new(1, vec![1., 2., 3.], 1);
    cube.data = vec![1e20, 5., 5.];
    let cfg = CollateralAccountConfig::zero_threshold(1.).with_accrual_rate(1e-20);
    let r = simulate_collateral_account_cube(&cube, &cfg).unwrap();
    assert_eq!(r.collateral_cube.data, [0., 1e20, 6.]);
}

#[test]
fn test4_csa_collateral_account_mpor_lag_spike_and_asymmetric_rules() {
    // Biweekly grid over 10 steps (dt = 1/26 year ~ 14 days).
    let dt = 1.0 / 26.0;
    let times: Vec<f64> = (1..=10).map(|k| k as f64 * dt).collect();
    let mut cube = NpvCube::<f64>::try_new(1, times.clone(), 1).unwrap();
    // Path profile: flat 100, sudden spike to 500 at k=3 (t=4*dt), stays 500 through k=9.
    for k in 0..10 {
        let v = if k < 3 { 100.0 } else { 500.0 };
        cube.set(0, k, 0, v);
    }

    // 1. Zero-lag, zero-threshold, zero-MTA: exposure is identically 0 at every step.
    let cfg_nolag = CollateralAccountConfig::<f64>::zero_threshold(0.0);
    let sim_nolag = simulate_collateral_account_cube(&cube, &cfg_nolag).unwrap();
    for k in 0..10 {
        assert_close(
            sim_nolag.collateralized_exposure_cube.get(0, k, 0),
            0.0,
            1e-14,
            1e-12,
            "zero-lag exposure == 0",
        );
    }

    // 2. MPOR lag = 2 * dt: shock at k=3 creates exposure spike of 400 at k=3 and k=4,
    //    then collapses to 0 at k=5 when the MarginCall queued at k=3 settles!
    let cfg_lag =
        CollateralAccountConfig::<f64>::zero_threshold(2.0 * dt).with_initial_balance(100.0);
    let sim_lag = simulate_collateral_account_cube(&cube, &cfg_lag).unwrap();
    assert_close(
        sim_lag.collateralized_exposure_cube.get(0, 2, 0),
        0.0,
        1e-12,
        1e-12,
        "pre-shock",
    );
    assert_close(
        sim_lag.collateralized_exposure_cube.get(0, 3, 0),
        400.0,
        1e-12,
        1e-12,
        "MPOR spike k=3",
    );
    assert_close(
        sim_lag.collateralized_exposure_cube.get(0, 4, 0),
        400.0,
        1e-12,
        1e-12,
        "MPOR spike k=4",
    );
    assert_close(
        sim_lag.collateralized_exposure_cube.get(0, 5, 0),
        0.0,
        1e-12,
        1e-12,
        "post-settlement k=5",
    );
    assert_close(
        sim_lag.collateral_cube.get(0, 5, 0),
        500.0,
        1e-12,
        1e-12,
        "settled balance k=5",
    );

    // 3. Asymmetric thresholds, MTAs, IA, and AsymmetricCva lag mode.
    let mut asym_cube = NpvCube::<f64>::try_new(1, vec![0.25, 0.5, 0.75, 1.0], 1).unwrap();
    asym_cube.set(0, 0, 0, 120.0); // +IA(10) = 130 > H_call(50) => CSA = 80, > MTA_call(20) -> queued for t=0.5
    asym_cube.set(0, 1, 0, 120.0); // call of 80 settles => balance=80, exp=40
    asym_cube.set(0, 2, 0, -150.0); // +IA(10) = -140, H_post=30 => CSA = -110, shortfall = -190 -> AsymmetricCva settles immediately!
    asym_cube.set(0, 3, 0, -150.0);
    let cfg_asym = CollateralAccountConfig::<f64>::zero_threshold(0.25)
        .with_thresholds(50.0, 30.0)
        .with_mtas(20.0, 15.0)
        .with_independent_amount(10.0)
        .with_lag_mode(CollateralLagMode::AsymmetricCva);
    let sim_asym = simulate_collateral_account_cube(&asym_cube, &cfg_asym).unwrap();
    assert_close(
        sim_asym.collateral_cube.get(0, 0, 0),
        0.0,
        1e-12,
        1e-12,
        "asym call lagged at k=0",
    );
    assert_close(
        sim_asym.collateral_cube.get(0, 1, 0),
        80.0,
        1e-12,
        1e-12,
        "asym call settled at k=1",
    );
    assert_close(
        sim_asym.collateral_cube.get(0, 2, 0),
        -110.0,
        1e-12,
        1e-12,
        "asym post immediate at k=2",
    );

    // 4. Dual<2> derivative through CSA collateral balance & ArenaTape rollback_on_err.
    let mut dual_cube = NpvCube::<Dual<2>>::try_new(1, vec![0.5, 1.0], 1).unwrap();
    let v_dual = Dual::variable(200.0, 0);
    let h_dual = Dual::variable(50.0, 1);
    dual_cube.set(0, 0, 0, v_dual);
    dual_cube.set(0, 1, 0, v_dual);
    let dual_cfg =
        CollateralAccountConfig::<Dual<2>>::zero_threshold(0.0).with_thresholds(h_dual, h_dual);
    let dual_sim = simulate_collateral_account_cube(&dual_cube, &dual_cfg).unwrap();
    // C = V - H = 150 => dC/dV = 1, dC/dH = -1; E = V - C = H = 50 => dE/dV = 0, dE/dH = 1.
    assert_close(
        dual_sim.collateral_cube.get(0, 0, 0).d[0],
        1.0,
        1e-12,
        1e-12,
        "dC/dV",
    );
    assert_close(
        dual_sim.collateral_cube.get(0, 0, 0).d[1],
        -1.0,
        1e-12,
        1e-12,
        "dC/dH",
    );
    assert_close(
        dual_sim.collateralized_exposure_cube.get(0, 0, 0).d[0],
        0.0,
        1e-12,
        1e-12,
        "dE/dV",
    );
    assert_close(
        dual_sim.collateralized_exposure_cube.get(0, 0, 0).d[1],
        1.0,
        1e-12,
        1e-12,
        "dE/dH",
    );

    let guard = TapeScope::guard();
    let tv_h = TapeScope::with_active(|t| t.input(-5.0)); // invalid negative threshold
    let len_before = TapeScope::with_active(|t| t.ops.len());
    let mut tv_cube = NpvCube::<TapeVar<f64>>::try_new(1, vec![0.5], 1).unwrap();
    tv_cube.set(0, 0, 0, TapeVar::from_f64(100.0));
    let bad_cfg = CollateralAccountConfig::<TapeVar<f64>>::zero_threshold(0.0)
        .with_thresholds(tv_h, TapeVar::zero());
    assert!(simulate_collateral_account_cube(&tv_cube, &bad_cfg).is_err());
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), len_before);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn test5_netting_set_xva_allocation_exact_conservation_including_zero_vns() {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let curve = FlatForwardCurve::new(ref_date, 0.03);
    let hw = HullWhite1F {
        a: 0.05,
        sigma: 0.01,
    };
    let times = vec![0.25, 0.5, 1.0, 1.5, 2.0, 3.0];
    let n_paths = 64usize;

    // 3 offsetting swaps in the same legal netting set.
    let swap1 = NettingSetSwap {
        notional: 10_000_000.0,
        fixed_rate: 0.025,
        payment_times: vec![1.0, 2.0, 3.0],
        accruals: vec![1.0, 1.0, 1.0],
        is_payer: true,
    };
    let swap2 = NettingSetSwap {
        notional: 6_000_000.0,
        fixed_rate: 0.038,
        payment_times: vec![1.0, 2.0, 3.0],
        accruals: vec![1.0, 1.0, 1.0],
        is_payer: true,
    };
    let swap3_hedge = NettingSetSwap {
        notional: 8_000_000.0,
        fixed_rate: 0.030,
        payment_times: vec![1.0, 2.0, 3.0],
        accruals: vec![1.0, 1.0, 1.0],
        is_payer: false,
    };

    let mut c1 = simulate_hw1f_exposure_cube(&hw, &curve, &[swap1], &times, n_paths, 101);
    let mut c2 = simulate_hw1f_exposure_cube(&hw, &curve, &[swap2], &times, n_paths, 101);
    let mut c3 = simulate_hw1f_exposure_cube(&hw, &curve, &[swap3_hedge], &times, n_paths, 101);

    // Inject exact V_NS(t, omega) == 0 cases on paths 0 and 1 at k=2 so we explicitly exercise
    // the V_NS == 0 with C != 0 equal-share fallback!
    c1.set(0, 2, 0, 250_000.0);
    c2.set(0, 2, 0, -100_000.0);
    c3.set(0, 2, 0, -150_000.0); // sum == 0.0 exactly!
    c1.set(0, 2, 1, 0.0);
    c2.set(0, 2, 1, 0.0);
    c3.set(0, 2, 1, 0.0); // all zero trades with nonzero lagged collateral!

    let trade_cubes = vec![c1, c2, c3];
    let collat_cfg = CollateralAccountConfig::<f64>::zero_threshold(0.5)
        .with_initial_balance(75_000.0)
        .with_thresholds(25_000.0, 25_000.0);
    let collat_sim = simulate_collateral_account_from_trade_cubes(&trade_cubes, &collat_cfg)
        .expect("collateral simulation from trade cubes");
    // Ensure path 0 and path 1 at k=2 actually have C != 0 while V_NS == 0.
    assert!(collat_sim.collateral_cube.get(0, 2, 0).abs() > 1.0);
    assert!(collat_sim.collateral_cube.get(0, 2, 1).abs() > 1.0);

    let dfs: Vec<f64> = times.iter().map(|&t| (-0.03 * t).exp()).collect();
    let sc: Vec<f64> = times.iter().map(|&t| (-0.02 * t).exp()).collect();
    let sb: Vec<f64> = times.iter().map(|&t| (-0.012 * t).exp()).collect();
    let r_c = 0.40;
    let r_b = 0.40;

    for close_out in [
        XvaCloseOutConvention::RiskFree,
        XvaCloseOutConvention::Replacement,
    ] {
        let funding_spec = BilateralFundingSpec {
            lgd_counterparty: 1.0 - r_c,
            lgd_own: 1.0 - r_b,
            funding_borrow_spread: 0.008,
            funding_lend_spread: 0.004,
            collateral_pay_spread: 0.001,
            collateral_rec_spread: 0.001,
            close_out,
        };

        for method in [
            XvaAllocationMethod::MarginalPykhtinRosen,
            XvaAllocationMethod::RelativeFairValueNet,
            XvaAllocationMethod::RelativeFairValueGross,
        ] {
            for use_collat in [false, true] {
                let rep = try_allocate_netting_set_xva(
                    &trade_cubes,
                    use_collat.then_some(&collat_sim.collateral_cube),
                    &dfs,
                    &sc,
                    &sb,
                    r_c,
                    r_b,
                    &funding_spec,
                    method,
                )
                .expect("XVA allocation");

                let sum_cva: f64 = rep.trade_allocations.iter().map(|a| a.cva).sum();
                let sum_dva: f64 = rep.trade_allocations.iter().map(|a| a.dva).sum();
                let sum_fca: f64 = rep.trade_allocations.iter().map(|a| a.fca).sum();
                let sum_fba: f64 = rep.trade_allocations.iter().map(|a| a.fba).sum();
                let sum_colva: f64 = rep.trade_allocations.iter().map(|a| a.colva).sum();
                let sum_tot: f64 = rep.trade_allocations.iter().map(|a| a.total_xva).sum();

                assert_close(
                    sum_cva,
                    rep.netting_set_xva.cva,
                    1e-12,
                    1e-12,
                    "CVA conservation",
                );
                assert_close(
                    sum_dva,
                    rep.netting_set_xva.dva,
                    1e-12,
                    1e-12,
                    "DVA conservation",
                );
                assert_close(
                    sum_fca,
                    rep.netting_set_xva.fca,
                    1e-12,
                    1e-12,
                    "FCA conservation",
                );
                assert_close(
                    sum_fba,
                    rep.netting_set_xva.fba,
                    1e-12,
                    1e-12,
                    "FBA conservation",
                );
                assert_close(
                    sum_colva,
                    rep.netting_set_xva.colva,
                    1e-12,
                    1e-12,
                    "COLVA conservation",
                );
                assert_close(
                    sum_tot,
                    rep.netting_set_xva.total_xva,
                    1e-12,
                    1e-12,
                    "Total XVA conservation",
                );

                for k in 0..times.len() {
                    let sum_epe_k: f64 = rep
                        .trade_allocations
                        .iter()
                        .map(|a| a.allocated_epe[k])
                        .sum();
                    let sum_ene_k: f64 = rep
                        .trade_allocations
                        .iter()
                        .map(|a| a.allocated_ene[k])
                        .sum();
                    assert_close(
                        sum_epe_k,
                        rep.netting_set_epe[k],
                        1e-12,
                        1e-12,
                        "EPE[k] conservation",
                    );
                    assert_close(
                        sum_ene_k,
                        rep.netting_set_ene[k],
                        1e-12,
                        1e-12,
                        "ENE[k] conservation",
                    );
                }
            }
        }

        // IncrementalStandalone: verify netting benefit (sum standalone CVA > netted CVA)
        // and that incremental CVA of the offsetting hedge trade is negative or smaller than standalone.
        let inc_rep = try_allocate_netting_set_xva(
            &trade_cubes,
            None,
            &dfs,
            &sc,
            &sb,
            r_c,
            r_b,
            &funding_spec,
            XvaAllocationMethod::IncrementalStandalone,
        )
        .expect("IncrementalStandalone allocation");
        let sum_standalone_cva: f64 = inc_rep
            .trade_allocations
            .iter()
            .map(|a| a.standalone_cva)
            .sum();
        assert!(
            sum_standalone_cva > inc_rep.netting_set_xva.cva,
            "offsetting netting set must have positive netting benefit"
        );
        assert!(
            inc_rep.trade_allocations[2].cva < inc_rep.trade_allocations[2].standalone_cva,
            "hedge swap incremental CVA must be below its standalone CVA"
        );
    }
}

#[test]
fn test6_cg_xva_engine_reverse_mode_aad_vs_central_fd_and_tape_invariance() {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let market = CgXvaMarketInputs {
        reference_date: ref_date,
        zero_curves: vec![
            CgXvaZeroCurveSpec {
                ccy: "USD".into(),
                pillar_times: vec![0.5, 1.0, 2.0, 5.0],
                zero_rates: vec![0.042, 0.040, 0.038, 0.037],
            },
            CgXvaZeroCurveSpec {
                ccy: "EUR".into(),
                pillar_times: vec![0.5, 1.0, 2.0, 5.0],
                zero_rates: vec![0.028, 0.027, 0.026, 0.025],
            },
        ],
        ir_reversions: vec![0.05, 0.04],
        ir_vols: vec![0.010, 0.009],
        fx_spots: vec![1.10],
        fx_vols: vec![0.10],
        correlation: vec![
            vec![1.0, 0.45, -0.20],
            vec![0.45, 1.0, 0.25],
            vec![-0.20, 0.25, 1.0],
        ],
        cpty_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 3.0, 5.0],
            hazard_rates: vec![0.015, 0.020, 0.025],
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
    };

    // Multi-currency netting set covering all 3 CgXvaTradeSpec variants:
    // domestic vanilla swap + FX forward + constant-notional USD/EUR XCCY swap.
    let trades = vec![
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: 5_000_000.0,
            fixed_rate: 0.032, // ITM payer swap
            start_time: 0.0,
            payment_times: vec![1.0, 2.0, 3.0, 4.0],
            accruals: vec![1.0, 1.0, 1.0, 1.0],
            is_payer: true,
        }),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 2_000_000.0, 1.11, 2.0, true)),
        CgXvaTradeSpec::ConstNotionalXccy(CamConstNotionalXccyFixedFloat {
            foreign_ccy_idx: 1,
            domestic_notional: 3_300_000.0,
            foreign_notional: 3_000_000.0,
            start_time: 0.0,
            payment_times: vec![1.0, 2.0, 3.0],
            accruals: vec![1.0, 1.0, 1.0],
            domestic_leg: XccyLegKind::Floating { spread: 0.001 },
            foreign_leg: XccyLegKind::Fixed { rate: 0.028 },
            receive_foreign_leg: true,
            exchange_initial_notional: false,
            exchange_final_notional: true,
        }),
    ];
    let exposure_times = vec![0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5];

    for generator in [
        CamPathGenerator::PhiloxAntithetic,
        CamPathGenerator::SobolQmc,
    ] {
        let engine = CgXvaEngine::new(
            CgXvaConfig::default()
                .with_paths(128)
                .with_seed(2026_1206)
                .with_path_generator(generator)
                .with_mpor_years(10.0 / 252.0),
        );

        let base_val = engine
            .try_evaluate_cg_xva(&market, &trades, &exposure_times)
            .expect("primal CG XVA");
        let report = engine
            .try_compute_cg_xva_aad_greeks(&market, &trades, &exposure_times)
            .expect("AAD CG XVA Greeks");

        assert!(report.tape_ops > 0);
        assert_close(
            report.valuation.cva,
            base_val.cva,
            1e-13,
            1e-10,
            "AAD vs primal CVA",
        );
        assert_close(
            report.valuation.total_xva,
            base_val.total_xva,
            1e-13,
            1e-10,
            "AAD vs primal total_xva",
        );
        assert!(report.valuation.cva > 0.0);
        assert!(report.valuation.mva > 0.0);

        // Verify ALL counterparty CS01s are positive and own hazard sensitivity of CVA is negative.
        assert!(
            report
                .cva_gradients
                .cpty_cs01_1bp()
                .iter()
                .all(|&g| g >= 0.0)
        );
        assert!(report.cva_gradients.cpty_cs01_1bp().iter().sum::<f64>() > 0.0);
        assert!(
            report
                .cva_gradients
                .own_cs01_1bp()
                .iter()
                .all(|&g| g <= 0.0)
        );

        // Central finite-difference verification (< 1e-5 relative tolerance) across EVERY input!
        let h_rate = 1e-6;
        for c in 0..market.zero_curves.len() {
            for j in 0..market.zero_curves[c].zero_rates.len() {
                let mut m_up = market.clone();
                let mut m_dn = market.clone();
                m_up.zero_curves[c].zero_rates[j] += h_rate;
                m_dn.zero_curves[c].zero_rates[j] -= h_rate;
                let up = engine
                    .try_evaluate_cg_xva(&m_up, &trades, &exposure_times)
                    .unwrap();
                let dn = engine
                    .try_evaluate_cg_xva(&m_dn, &trades, &exposure_times)
                    .unwrap();
                let fd_cva = (up.cva - dn.cva) / (2.0 * h_rate);
                let fd_tot = (up.total_xva - dn.total_xva) / (2.0 * h_rate);
                assert_close(
                    report.cva_gradients.d_zero_rates[c][j],
                    fd_cva,
                    1e-5,
                    1e-4,
                    &format!("{generator:?} dCVA/dz[{c}][{j}]"),
                );
                assert_close(
                    report.total_xva_gradients.d_zero_rates[c][j],
                    fd_tot,
                    1e-5,
                    1e-4,
                    &format!("{generator:?} dTotalXVA/dz[{c}][{j}]"),
                );
            }
        }

        // FX spot gradient.
        let h_fx = 1e-6;
        let mut m_up = market.clone();
        let mut m_dn = market.clone();
        m_up.fx_spots[0] += h_fx;
        m_dn.fx_spots[0] -= h_fx;
        let up = engine
            .try_evaluate_cg_xva(&m_up, &trades, &exposure_times)
            .unwrap();
        let dn = engine
            .try_evaluate_cg_xva(&m_dn, &trades, &exposure_times)
            .unwrap();
        assert_close(
            report.cva_gradients.d_fx_spots[0],
            (up.cva - dn.cva) / (2.0 * h_fx),
            1e-5,
            1e-4,
            &format!("{generator:?} dCVA/dFX"),
        );
        assert_close(
            report.total_xva_gradients.d_fx_spots[0],
            (up.total_xva - dn.total_xva) / (2.0 * h_fx),
            1e-5,
            1e-4,
            &format!("{generator:?} dTotalXVA/dFX"),
        );

        // Counterparty & own hazard pillar rates (CS01).
        for j in 0..market.cpty_hazard.hazard_rates.len() {
            let mut m_up = market.clone();
            let mut m_dn = market.clone();
            m_up.cpty_hazard.hazard_rates[j] += h_rate;
            m_dn.cpty_hazard.hazard_rates[j] -= h_rate;
            let up = engine
                .try_evaluate_cg_xva(&m_up, &trades, &exposure_times)
                .unwrap();
            let dn = engine
                .try_evaluate_cg_xva(&m_dn, &trades, &exposure_times)
                .unwrap();
            assert_close(
                report.cva_gradients.d_cpty_hazard_rates[j],
                (up.cva - dn.cva) / (2.0 * h_rate),
                1e-5,
                1e-4,
                &format!("{generator:?} dCVA/dh_cpty[{j}]"),
            );
            assert_close(
                report.total_xva_gradients.d_cpty_hazard_rates[j],
                (up.total_xva - dn.total_xva) / (2.0 * h_rate),
                1e-5,
                1e-4,
                &format!("{generator:?} dTotalXVA/dh_cpty[{j}]"),
            );
        }
        for j in 0..market.own_hazard.hazard_rates.len() {
            let mut m_up = market.clone();
            let mut m_dn = market.clone();
            m_up.own_hazard.hazard_rates[j] += h_rate;
            m_dn.own_hazard.hazard_rates[j] -= h_rate;
            let up = engine
                .try_evaluate_cg_xva(&m_up, &trades, &exposure_times)
                .unwrap();
            let dn = engine
                .try_evaluate_cg_xva(&m_dn, &trades, &exposure_times)
                .unwrap();
            assert_close(
                report.cva_gradients.d_own_hazard_rates[j],
                (up.cva - dn.cva) / (2.0 * h_rate),
                1e-5,
                1e-4,
                &format!("{generator:?} dCVA/dh_own[{j}]"),
            );
            assert_close(
                report.total_xva_gradients.d_own_hazard_rates[j],
                (up.total_xva - dn.total_xva) / (2.0 * h_rate),
                1e-5,
                1e-4,
                &format!("{generator:?} dTotalXVA/dh_own[{j}]"),
            );
        }

        // Funding & IM spreads.
        type MarketBump = Box<dyn FnMut(&mut CgXvaMarketInputs<f64>, f64)>;
        let check_spread = |label: &str, aad_cva: f64, aad_tot: f64, mut bump: MarketBump| {
            let mut m_up = market.clone();
            let mut m_dn = market.clone();
            bump(&mut m_up, h_rate);
            bump(&mut m_dn, -h_rate);
            let up = engine
                .try_evaluate_cg_xva(&m_up, &trades, &exposure_times)
                .unwrap();
            let dn = engine
                .try_evaluate_cg_xva(&m_dn, &trades, &exposure_times)
                .unwrap();
            assert_close(
                aad_cva,
                (up.cva - dn.cva) / (2.0 * h_rate),
                1e-5,
                1e-4,
                &format!("{label} CVA"),
            );
            assert_close(
                aad_tot,
                (up.total_xva - dn.total_xva) / (2.0 * h_rate),
                1e-5,
                1e-4,
                &format!("{label} TotalXVA"),
            );
        };
        check_spread(
            "funding_borrow_spread",
            report.cva_gradients.d_funding_borrow_spread,
            report.total_xva_gradients.d_funding_borrow_spread,
            Box::new(|m, d| m.funding_borrow_spread += d),
        );
        check_spread(
            "funding_lend_spread",
            report.cva_gradients.d_funding_lend_spread,
            report.total_xva_gradients.d_funding_lend_spread,
            Box::new(|m, d| m.funding_lend_spread += d),
        );
        check_spread(
            "im_funding_spread",
            report.cva_gradients.d_im_funding_spread,
            report.total_xva_gradients.d_im_funding_spread,
            Box::new(|m, d| m.im_funding_spread += d),
        );
    }

    // Verify outer ArenaTape length invariance across both rollback_on_err and scoped AAD call!
    let guard = TapeScope::guard();
    let tv_anchor = TapeScope::with_active(|t| t.input(0.04));
    let _live = tv_anchor * TapeVar::from_f64(2.0);
    let len_before = TapeScope::with_active(|t| t.ops.len());

    let engine = CgXvaEngine::new(CgXvaConfig::default().with_paths(32));
    // 1. Scoped AAD call must leave outer tape completely untouched.
    let _aad_ok = engine
        .try_compute_cg_xva_aad_greeks(&market, &trades, &exposure_times)
        .expect("nested scoped AAD");
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), len_before);

    // 2. Direct TapeVar call failing validation must roll back active tape to exact length.
    let bad_tv_market = CgXvaMarketInputs {
        reference_date: ref_date,
        zero_curves: vec![CgXvaZeroCurveSpec {
            ccy: "USD".into(),
            pillar_times: vec![1.0, 2.0],
            zero_rates: vec![tv_anchor, tv_anchor + TapeVar::from_f64(0.01)],
        }],
        ir_reversions: vec![0.05],
        ir_vols: vec![0.01],
        fx_spots: vec![],
        fx_vols: vec![],
        correlation: vec![vec![1.0]],
        cpty_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0],
            hazard_rates: vec![TapeVar::from_f64(0.02)],
        },
        own_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0],
            hazard_rates: vec![TapeVar::from_f64(0.01)],
        },
        lgd_counterparty: TapeVar::from_f64(0.6),
        lgd_own: TapeVar::from_f64(0.6),
        funding_borrow_spread: TapeVar::from_f64(0.005),
        funding_lend_spread: TapeVar::from_f64(0.002),
        im_funding_spread: TapeVar::from_f64(0.004),
        csa_threshold: None,
    };
    // Trade references foreign_ccy_idx == 1 on a 1-ccy market -> Err after ZeroCurve ops pushed.
    let len_before_err = TapeScope::with_active(|t| t.ops.len());
    assert!(
        engine
            .try_evaluate_cg_xva(&bad_tv_market, &trades, &exposure_times)
            .is_err()
    );
    assert_eq!(
        TapeScope::with_active(|t| t.ops.len()),
        len_before_err,
        "try_evaluate_cg_xva must roll back active ArenaTape on error"
    );
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn test7_crif_canonicalization_label_stripping_param_dedup_and_empty_hazard_guard() {
    let mut fx_usd: BTreeMap<String, f64> = BTreeMap::new();
    fx_usd.insert("CNY".to_string(), 0.14);

    // 1. Offsetting FXVol with reversed pair ("USDEUR" vs "EUR/USD") and "USDCNH" vs "CNYUSD" must net to 0!
    let fx_vol_flat = vec![
        CrifRecord::new(
            "T1",
            SimmProductClass::RatesFx,
            CrifRiskType::FXVol,
            "USDEUR",
            "",
            "1y",
            "atm",
            "USD",
            2_500_000.0,
        ),
        CrifRecord::new(
            "T2",
            SimmProductClass::RatesFx,
            CrifRiskType::FXVol,
            "EUR/USD",
            "",
            "1Y",
            "25d",
            "USD",
            -2_500_000.0,
        ),
        CrifRecord::new(
            "T3",
            SimmProductClass::RatesFx,
            CrifRiskType::FXVol,
            "USDCNH",
            "",
            "2y",
            "",
            "USD",
            1_000_000.0,
        ),
        CrifRecord::new(
            "T4",
            SimmProductClass::RatesFx,
            CrifRiskType::FXVol,
            "CNY-USD",
            "",
            "2y",
            "",
            "USD",
            -1_000_000.0,
        ),
    ];
    let rpt_fx =
        try_evaluate_crif_simm_portfolio(&fx_vol_flat, SimmVersion::V2_8, "USD", &fx_usd).unwrap();
    assert!(
        rpt_fx.total_im.abs() < 1e-12,
        "offsetting canonicalized FXVol pairs must net to zero IM, got {}",
        rpt_fx.total_im
    );

    // 2. IRVol swaption rows with differing underlying tenors in label2 must net at label1,
    //    and IRCurve subcurves ("ois" vs "OIS") must normalize case-insensitively.
    let ir_vol_and_subcurve = vec![
        CrifRecord::new(
            "SWPT1",
            SimmProductClass::RatesFx,
            CrifRiskType::IRVol,
            "USD",
            "",
            "1y",
            "5y",
            "USD",
            1_000_000.0,
        ),
        CrifRecord::new(
            "SWPT2",
            SimmProductClass::RatesFx,
            CrifRiskType::IRVol,
            "USD",
            "",
            "1y",
            "10y",
            "USD",
            -1_000_000.0,
        ),
        CrifRecord::new(
            "IRS1",
            SimmProductClass::RatesFx,
            CrifRiskType::IRCurve,
            "USD",
            "1",
            "5y",
            "OIS",
            "USD",
            5_000_000.0,
        ),
        CrifRecord::new(
            "IRS2",
            SimmProductClass::RatesFx,
            CrifRiskType::IRCurve,
            "USD",
            "1",
            "5y",
            "ois",
            "USD",
            -5_000_000.0,
        ),
    ];
    let rpt_ir =
        try_evaluate_crif_simm_portfolio(&ir_vol_and_subcurve, SimmVersion::V2_8, "USD", &fx_usd)
            .unwrap();
    assert!(
        rpt_ir.total_im.abs() < 1e-12,
        "IRVol label2 and case-insensitive IRCurve label2 must net identically, got {}",
        rpt_ir.total_im
    );

    // 3. Duplicate identical ProductClassMultiplier and AddOnNotionalFactor rows deduplicate,
    //    while conflicting parameter rows return Err.
    let single_param = vec![
        CrifRecord::new(
            "T1",
            SimmProductClass::RatesFx,
            CrifRiskType::FX,
            "EUR",
            "",
            "",
            "",
            "USD",
            10_000_000.0,
        ),
        CrifRecord::new(
            "P1",
            SimmProductClass::RatesFx,
            CrifRiskType::ProductClassMultiplier,
            "RatesFX",
            "",
            "",
            "",
            "USD",
            1.25,
        ),
        CrifRecord::new(
            "A1",
            SimmProductClass::RatesFx,
            CrifRiskType::AddOnNotionalFactor,
            "BOOK_A",
            "",
            "",
            "",
            "USD",
            2.0,
        ),
        CrifRecord::new(
            "N1",
            SimmProductClass::RatesFx,
            CrifRiskType::Notional,
            "BOOK_A",
            "",
            "",
            "",
            "USD",
            5_000_000.0,
        ),
    ];
    let mut dup_param = single_param.clone();
    dup_param.push(single_param[1].clone());
    dup_param.push(single_param[2].clone());

    let r_single =
        try_evaluate_crif_simm_portfolio(&single_param, SimmVersion::V2_8, "USD", &fx_usd).unwrap();
    let r_dup =
        try_evaluate_crif_simm_portfolio(&dup_param, SimmVersion::V2_8, "USD", &fx_usd).unwrap();
    assert_close(
        r_dup.total_im,
        r_single.total_im,
        1e-14,
        1e-10,
        "dedup params",
    );

    let mut conflict_param = single_param.clone();
    let mut bad_mult = single_param[1].clone();
    bad_mult.amount = 1.50;
    conflict_param.push(bad_mult);
    assert!(
        try_evaluate_crif_simm_portfolio(&conflict_param, SimmVersion::V2_8, "USD", &fx_usd)
            .is_err()
    );

    // 4. Empty CgXvaHazardCurveSpec::survival_probability returns 1.0 without underflow panic.
    let empty_haz = CgXvaHazardCurveSpec::<f64> {
        pillar_times: vec![],
        hazard_rates: vec![],
    };
    assert_eq!(empty_haz.survival_probability(2.5), 1.0);
}

#[test]
fn duplicate_simm_parameters_must_agree_on_risk() {
    use ql_ad::Dual2;
    use ql_xva::CrifSimmError;

    fn evaluate<T: Real>(kind: CrifRiskType, a: T, b: T) -> Result<T, CrifSimmError> {
        let row = |rt, amount| {
            CrifRecord::new(
                "x",
                SimmProductClass::RatesFx,
                rt,
                "RatesFX",
                "",
                "",
                "",
                "USD",
                amount,
            )
        };
        let rows = [
            row(CrifRiskType::Notional, T::from_f64(5_000_000.)),
            row(kind, a),
            row(kind, b),
        ];
        try_evaluate_crif_simm_portfolio(&rows, SimmVersion::V2_8, "USD", &BTreeMap::new())
            .map(|report| report.total_im)
    }

    let x = Dual2::<1>::variable(2., 0);
    let im = evaluate(CrifRiskType::AddOnNotionalFactor, x, x).unwrap();
    assert_eq!((im.val, im.d1[0]), (100_000., 50_000.));
    let _guard = TapeScope::guard_with_hessian();
    let (a, b) = TapeScope::with_active(|t| (t.input(2.), t.input(2.)));
    for kind in [
        CrifRiskType::AddOnNotionalFactor,
        CrifRiskType::ProductClassMultiplier,
    ] {
        assert!(evaluate(kind, 2., 2. + 1e-12).is_ok());
        let mut changed = x;
        changed.d2[0][0] = 1.;
        for other in [Dual2::from_f64(2.), changed] {
            for (p, q) in [(x, other), (other, x)] {
                assert!(matches!(
                    evaluate(kind, p, q),
                    Err(CrifSimmError::InvalidRecord(_))
                ));
            }
        }
        assert!(evaluate(kind, a, a).is_ok());
        let before = TapeScope::with_active(|t| t.len());
        assert!(matches!(
            evaluate(kind, a, b),
            Err(CrifSimmError::InvalidRecord(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }
}

#[test]
fn signed_crif_and_schedule_offsets_preserve_price_and_active_risk() {
    use ql_ad::Dual2;
    let x = Dual2::<1>::variable(1., 0);
    let net = x * x;
    for offset in [Dual2::from_f64(1e17), (net - 1.) * 1e17] {
        let signed = [offset, net, -offset];
        for (version, weight) in [
            (SimmVersion::V2_6, 60.),
            (SimmVersion::V2_7, 61.),
            (SimmVersion::V2_8, 61.),
        ] {
            let inputs = signed.map(|a| {
                CrifRecord::new(
                    "x",
                    SimmProductClass::RatesFx,
                    CrifRiskType::IRCurve,
                    "USD",
                    "1",
                    "5y",
                    "OIS",
                    "USD",
                    a,
                )
            });
            let report =
                try_evaluate_crif_simm_portfolio(&inputs, version, "USD", &BTreeMap::new())
                    .unwrap();
            for side in [report.call, report.post] {
                assert_eq!(side.total_im.val, weight);
                assert!((side.total_im.d1[0] - 2. * weight).abs() < 1e-12);
                assert!((side.total_im.d2[0][0] - 2. * weight).abs() < 1e-12);
            }
        }
        let trades = signed.map(|a| ImScheduleTrade {
            trade_id: "x".into(),
            asset_class: ImScheduleAssetClass::Rates,
            notional: Dual2::from_f64(100.),
            present_value: a,
            maturity_years: 1.,
        });
        let schedule = try_evaluate_im_schedule(&trades).unwrap();
        let nrc = schedule.call.net_replacement_cost;
        assert_eq!((nrc.val, nrc.d1, nrc.d2), (1., [2.], [[2.]]));
        assert_eq!(schedule.post.net_replacement_cost.val, 0.);
    }
}

#[test]
fn same_name_vega_and_curvature_keep_their_distinct_expiry_offsets() {
    use CrifRiskType::*;
    use ql_ad::Dual2;
    let x = Dual2::<1>::variable(1., 0);
    for (rt, name, bucket) in [
        (EquityVol, "ACME", "11"),
        (CommodityVol, "GOLD", "1"),
        (FXVol, "EURUSD", ""),
        (InflationVol, "USD", ""),
    ] {
        for curvature in [false, true] {
            let run = |offset: Dual2<1>| {
                // One year has twice the curvature weight of two years.
                let opposite = if curvature { -offset * 2. } else { -offset };
                let records: Vec<_> = [offset, x * x, opposite]
                    .into_iter()
                    .zip(["1y", "2w", "2y"])
                    .map(|(a, t)| {
                        CrifRecord::new(
                            "x",
                            SimmProductClass::RatesFx,
                            rt,
                            name,
                            bucket,
                            t,
                            "",
                            "USD",
                            a,
                        )
                    })
                    .collect();
                let r = try_evaluate_crif_simm_portfolio(
                    &records,
                    SimmVersion::V2_8,
                    "USD",
                    &BTreeMap::new(),
                )
                .unwrap();
                let pc = &r.call.product_classes[&SimmProductClass::RatesFx];
                let risks = match rt {
                    EquityVol => pc.equity,
                    CommodityVol => pc.commodity,
                    FXVol => pc.fx,
                    _ => pc.interest_rate,
                };
                if curvature {
                    risks.curvature
                } else {
                    risks.vega
                }
            };
            let direct = run(Dual2::zero());
            for offset in [Dual2::from_f64(1e17), (x * x - 1.) * 1e17] {
                let got = run(offset);
                assert_eq!(got.val, direct.val, "{rt:?}");
                assert_eq!(got.d1, direct.d1, "{rt:?}");
                assert_eq!(got.d2, direct.d2, "{rt:?}");
            }
        }
    }
}

#[test]
fn concentration_root_can_fit_when_the_ratio_overflows() {
    use ql_ad::Dual2;
    let x = Dual2::<1>::variable(1e15, 0);
    let fx = 1e-310;
    let rec = CrifRecord::new(
        "x",
        SimmProductClass::RatesFx,
        CrifRiskType::IRCurve,
        "USD",
        "1",
        "5y",
        "OIS",
        "EUR",
        x,
    );
    let report = try_evaluate_crif_simm_portfolio(
        &[rec],
        SimmVersion::V2_8,
        "EUR",
        &BTreeMap::from([("USD".to_string(), Dual2::from_f64(fx))]),
    )
    .unwrap();
    let expected = 61. * x.val * x.val.sqrt() / (220e6 * fx).sqrt();
    let y = report.call.total_im;
    for (a, b) in [
        (y.val, expected),
        (y.d1[0], 1.5 * expected / x.val),
        (y.d2[0][0], 0.75 * expected / x.val / x.val),
    ] {
        assert!((a / b - 1.).abs() < 1e-13, "{a} {b}");
    }
}
