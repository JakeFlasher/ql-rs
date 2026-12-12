use ql_ad::{Dual, Real, TapeScope, TapeVar};
use ql_xva::{
    CrifRecord, CrifRiskType, PathwiseCreditQDelta, PathwiseDynamicSimmCalculator,
    PathwiseDynamicSimmConfig, PathwiseEquityDelta, PathwiseEquityVega, PathwiseFxDelta,
    PathwiseFxVega, PathwiseIrDelta, PathwiseIrVega, PathwiseSensitivitySlice,
    SaCcrSaCvaCrifGenerator, SaCvaHedge, SaCvaHedgeKind, SaCvaHedgeRecognition, SaCvaInput,
    SaCvaSpec, SaCvaWorkspace, SimmMvaQuadrature, SimmProductClass, SimmSide, SimmVersion,
    TradeRiskSensitivity, TradeSensitivitySnapshot, prepare_sa_cva, try_evaluate_crif_simm_side,
    try_evaluate_sa_cva,
};
use std::collections::BTreeMap;

fn assert_close(actual: f64, expected: f64, rel_tol: f64, abs_tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    let bound = abs_tol.max(rel_tol * expected.abs().max(actual.abs()));
    assert!(
        diff <= bound,
        "{label}: actual={actual:.12e}, expected={expected:.12e}, diff={diff:.3e} > bound={bound:.3e}"
    );
}

fn usd_fx_map<T: Real>(eur_usd: T, jpy_usd: T) -> BTreeMap<String, T> {
    let mut m = BTreeMap::new();
    m.insert("EUR".to_string(), eur_usd);
    m.insert("JPY".to_string(), jpy_usd);
    m
}

fn build_multi_asset_slice<T: Real>(scale: T, vega_sign: T) -> PathwiseSensitivitySlice<T> {
    let s = |v: f64| T::from_f64(v) * scale;
    let sv = |v: f64| T::from_f64(v) * scale * vega_sign;
    PathwiseSensitivitySlice {
        ir_deltas: vec![
            PathwiseIrDelta::new("USD", "1y", "OIS", "USD", s(120_000.0)),
            PathwiseIrDelta::new("USD", "5y", "OIS", "USD", s(350_000.0)),
            PathwiseIrDelta::new("USD", "10y", "Libor3m", "USD", s(-180_000.0)),
            PathwiseIrDelta::new("EUR", "5y", "OIS", "EUR", s(210_000.0)),
        ],
        ir_vegas: vec![
            PathwiseIrVega::new("USD", "5y", "USD", sv(85_000.0)),
            PathwiseIrVega::new("EUR", "10y", "EUR", sv(45_000.0)),
        ],
        fx_deltas: vec![
            PathwiseFxDelta::new("EUR", "USD", s(420_000.0)),
            PathwiseFxDelta::new("JPY", "USD", s(-190_000.0)),
        ],
        fx_vegas: vec![
            PathwiseFxVega::new("EURUSD", "1y", "USD", sv(35_000.0)),
            PathwiseFxVega::new("USDJPY", "6m", "USD", sv(20_000.0)),
        ],
        equity_deltas: vec![
            PathwiseEquityDelta::new("AAPL", "8", "USD", s(95_000.0)),
            PathwiseEquityDelta::new("SPX", "11", "USD", s(-60_000.0)),
        ],
        equity_vegas: vec![PathwiseEquityVega::new(
            "AAPL",
            "8",
            "1y",
            "USD",
            sv(18_000.0),
        )],
        credit_q_deltas: vec![
            PathwiseCreditQDelta::new("ACME", "1", "5y", "SNRFOR", "USD", s(70_000.0)),
            PathwiseCreditQDelta::new("BETA", "3", "10y", "SNRFOR", "USD", s(-30_000.0)),
        ],
        extra_crif_records: Vec::new(),
        fx_to_calc_ccy: BTreeMap::new(),
    }
}

#[test]
fn t0_exact_agreement_with_crif_simm_v28_and_versions() {
    let fx = usd_fx_map(1.12_f64, 1.0 / 148.0);
    let t0_slice = build_multi_asset_slice(1.0_f64, 1.0_f64);
    let t0_crif = t0_slice.to_crif_records("NETTING_SET");

    for version in [SimmVersion::V2_6, SimmVersion::V2_7, SimmVersion::V2_8] {
        for side in [SimmSide::Call, SimmSide::Post] {
            let direct = try_evaluate_crif_simm_side(&t0_crif, version, side, "USD", &fx)
                .expect("direct crif_simm");

            let cfg = PathwiseDynamicSimmConfig {
                version,
                side,
                calc_ccy: "USD".to_string(),
                quantile: 0.99,
                quadrature: SimmMvaQuadrature::Trapezoidal,
                anchor_im_t0: None,
                anchor_zero_guard: 1e-12,
                crif_already_side_signed: false,
            };
            let calc =
                PathwiseDynamicSimmCalculator::try_new(cfg, fx.clone()).expect("dynamic calc");

            let single = calc
                .try_evaluate_single_date(&t0_slice)
                .expect("single-date dynamic SIMM");
            assert_close(
                single.total_im,
                direct.total_im,
                1e-14,
                1e-10,
                &format!("single-date agreement {version:?}/{side:?}"),
            );

            // Multi-horizon, multi-path cube whose t_0 slice equals t0_slice on every path.
            let times = [0.0, 0.5, 1.0, 2.0];
            let path_scales = [
                [1.0, 1.0, 1.0, 1.0],
                [0.85, 0.95, 1.10, 1.25],
                [0.60, 0.75, 0.90, 1.15],
                [0.25, 0.35, 0.50, 0.70],
            ];
            let grid: Vec<Vec<PathwiseSensitivitySlice<f64>>> = path_scales
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|&sc| build_multi_asset_slice(sc, 1.0))
                        .collect()
                })
                .collect();
            let spreads = [0.0080; 4];
            let dfs = [1.0, 0.98, 0.96, 0.92];
            let surv = [1.0, 0.995, 0.988, 0.972];

            let rep = calc
                .try_evaluate(&times, &grid, &spreads, &dfs, &surv)
                .expect("pathwise evaluation");

            assert_close(
                rep.expected_im[0],
                direct.total_im,
                1e-14,
                1e-10,
                &format!("t0 expected_im agreement {version:?}/{side:?}"),
            );
            assert_close(
                rep.im_paths[0][0],
                direct.total_im,
                1e-14,
                1e-10,
                &format!("t0 path 0 agreement {version:?}/{side:?}"),
            );
            assert_close(
                rep.t0_unscaled_simm_report.total_im,
                direct.total_im,
                1e-14,
                1e-10,
                &format!("t0_unscaled_simm_report agreement {version:?}/{side:?}"),
            );
        }
    }
}

#[test]
fn scaling_invariance_anchor_scaling_and_zero_t0_smooth_guard() {
    let fx_usd = usd_fx_map(1.15_f64, 1.0 / 150.0);
    let times = [0.0, 0.5, 1.0, 1.5];
    let scales = [
        [0.10, 0.10, 0.10, 0.10, 0.10],
        [0.08, 0.10, 0.11, 0.13, 0.18],
        [0.05, 0.07, 0.09, 0.12, 0.16],
        [0.02, 0.03, 0.04, 0.06, 0.09],
    ];
    let build_grid = |mult: f64| -> Vec<Vec<PathwiseSensitivitySlice<f64>>> {
        scales
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&s| build_multi_asset_slice(s * mult, 1.0))
                    .collect()
            })
            .collect()
    };
    let spreads = [0.0075, 0.0080, 0.0085, 0.0090];
    let dfs = [1.0, 0.985, 0.970, 0.954];
    let surv = [1.0, 0.996, 0.991, 0.985];

    let calc = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig::default(),
        fx_usd.clone(),
    )
    .expect("base calc");

    // 1. Positive 1-homogeneity below concentration thresholds.
    let rep_base = calc
        .try_evaluate(&times, &build_grid(1.0), &spreads, &dfs, &surv)
        .expect("base");
    let lambda = 2.75;
    let rep_scaled = calc
        .try_evaluate(&times, &build_grid(lambda), &spreads, &dfs, &surv)
        .expect("scaled");
    assert_close(
        rep_scaled.mva,
        lambda * rep_base.mva,
        1e-12,
        1e-8,
        "below-threshold MVA linear scaling",
    );
    for k in 0..times.len() {
        assert_close(
            rep_scaled.expected_im[k],
            lambda * rep_base.expected_im[k],
            1e-12,
            1e-8,
            &format!("expected_im[{k}] linear scaling"),
        );
        assert_close(
            rep_scaled.quantile_im[k],
            lambda * rep_base.quantile_im[k],
            1e-12,
            1e-8,
            &format!("quantile_im[{k}] linear scaling"),
        );
    }

    // 2. Currency scaling invariance: USD vs EUR calculation currency.
    let eur_usd = 1.15_f64;
    let mut fx_eur = BTreeMap::new();
    fx_eur.insert("USD".to_string(), 1.0 / eur_usd);
    fx_eur.insert("JPY".to_string(), (1.0 / 150.0) / eur_usd);
    let calc_eur = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig {
            calc_ccy: "EUR".to_string(),
            ..PathwiseDynamicSimmConfig::default()
        },
        fx_eur,
    )
    .expect("eur calc");
    // Use pure IR/Equity/Credit slice (no FX delta on USD/EUR which switches domestic currency).
    let pure_ir_grid: Vec<Vec<PathwiseSensitivitySlice<f64>>> = scales
        .iter()
        .map(|row| {
            row.iter()
                .map(|&s| PathwiseSensitivitySlice {
                    ir_deltas: vec![
                        PathwiseIrDelta::new("USD", "5y", "OIS", "USD", 200_000.0 * s),
                        PathwiseIrDelta::new("EUR", "10y", "OIS", "EUR", 150_000.0 * s),
                    ],
                    equity_deltas: vec![PathwiseEquityDelta::new("AAPL", "8", "USD", 80_000.0 * s)],
                    ..PathwiseSensitivitySlice::default()
                })
                .collect()
        })
        .collect();
    let rep_ir_usd = calc
        .try_evaluate(&times, &pure_ir_grid, &spreads, &dfs, &surv)
        .expect("ir usd");
    let rep_ir_eur = calc_eur
        .try_evaluate(&times, &pure_ir_grid, &spreads, &dfs, &surv)
        .expect("ir eur");
    assert_close(
        rep_ir_eur.mva * eur_usd,
        rep_ir_usd.mva,
        1e-12,
        1e-8,
        "currency conversion invariance USD vs EUR",
    );

    // 3. Exact t0-IM anchor scaling.
    let target_im0 = rep_base.unscaled_im_t0 * 1.42;
    let calc_anchored = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig {
            anchor_im_t0: Some(target_im0),
            ..PathwiseDynamicSimmConfig::default()
        },
        fx_usd.clone(),
    )
    .expect("anchored calc");
    let rep_anchored = calc_anchored
        .try_evaluate(&times, &build_grid(1.0), &spreads, &dfs, &surv)
        .expect("anchored eval");
    assert_close(
        rep_anchored.anchor_scale,
        1.42,
        1e-13,
        1e-12,
        "anchor_scale",
    );
    assert_close(
        rep_anchored.expected_im[0],
        target_im0,
        1e-13,
        1e-8,
        "anchored t0 expected IM",
    );
    assert_close(
        rep_anchored.mva,
        rep_base.mva * 1.42,
        1e-13,
        1e-8,
        "anchored MVA scaling",
    );

    // 4. Smooth guard when unscaled t0 model IM == 0 (e.g. forward-starting trade).
    let mut zero_t0_grid = build_grid(1.0);
    for slice in &mut zero_t0_grid[0] {
        *slice = build_multi_asset_slice(0.0, 1.0);
    }
    let calc_zero_guard = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig {
            anchor_im_t0: Some(1_000_000.0),
            anchor_zero_guard: 1e-9,
            ..PathwiseDynamicSimmConfig::default()
        },
        fx_usd,
    )
    .expect("zero-guard calc");
    let rep_guarded = calc_zero_guard
        .try_evaluate(&times, &zero_t0_grid, &spreads, &dfs, &surv)
        .expect("guarded eval");
    assert_eq!(rep_guarded.unscaled_im_t0, 0.0);
    assert_close(
        rep_guarded.anchor_scale,
        1.0,
        1e-14,
        1e-14,
        "zero-t0 guard falls back cleanly to scale 1.0",
    );
    assert!(rep_guarded.mva.is_finite() && rep_guarded.mva > 0.0);
}

#[test]
fn call_vs_post_curvature_asymmetry_and_mva_spread_monotonicity() {
    let fx = usd_fx_map(1.10_f64, 1.0 / 145.0);
    let times = [0.0, 0.5, 1.0, 2.0];
    let grid: Vec<Vec<PathwiseSensitivitySlice<f64>>> = [1.0, 0.85, 0.65, 0.30]
        .iter()
        .map(|&s| {
            [0.8, 1.0, 1.3]
                .iter()
                .map(|&p| build_multi_asset_slice(s * p, 1.0))
                .collect()
        })
        .collect();
    let dfs = [1.0, 0.98, 0.96, 0.91];
    let surv = [1.0, 0.994, 0.986, 0.970];
    let spreads_lo = [0.0050; 4];
    let spreads_hi = [0.0120; 4];

    let calc_call = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig {
            side: SimmSide::Call,
            ..PathwiseDynamicSimmConfig::default()
        },
        fx.clone(),
    )
    .expect("call calc");
    let calc_post = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig {
            side: SimmSide::Post,
            ..PathwiseDynamicSimmConfig::default()
        },
        fx.clone(),
    )
    .expect("post calc");

    let rep_call_lo = calc_call
        .try_evaluate(&times, &grid, &spreads_lo, &dfs, &surv)
        .expect("call lo");
    let rep_call_hi = calc_call
        .try_evaluate(&times, &grid, &spreads_hi, &dfs, &surv)
        .expect("call hi");
    let rep_post_lo = calc_post
        .try_evaluate(&times, &grid, &spreads_lo, &dfs, &surv)
        .expect("post lo");

    // Curvature breaks Call/Post symmetry for strictly positive vegas: Call > Post.
    assert!(
        rep_call_lo.expected_im[0] > rep_post_lo.expected_im[0],
        "positive vega curvature must make Call IM ({}) > Post IM ({})",
        rep_call_lo.expected_im[0],
        rep_post_lo.expected_im[0]
    );
    assert!(
        rep_call_lo.mva > rep_post_lo.mva,
        "Call MVA ({}) must exceed Post MVA ({}) for positive vega portfolio",
        rep_call_lo.mva,
        rep_post_lo.mva
    );

    // Pure delta portfolio has exact Call == Post symmetry.
    let pure_delta_slice = PathwiseSensitivitySlice {
        ir_deltas: vec![PathwiseIrDelta::new("USD", "5y", "OIS", "USD", 250_000.0)],
        fx_deltas: vec![PathwiseFxDelta::new("EUR", "USD", 180_000.0)],
        ..PathwiseSensitivitySlice::default()
    };
    let d_call = calc_call
        .try_evaluate_single_date(&pure_delta_slice)
        .unwrap();
    let d_post = calc_post
        .try_evaluate_single_date(&pure_delta_slice)
        .unwrap();
    assert_close(
        d_call.total_im,
        d_post.total_im,
        1e-14,
        1e-10,
        "pure delta Call == Post",
    );

    // Strict MVA monotonicity in funding spread and exact trapezoidal integral check.
    assert!(
        rep_call_hi.mva > rep_call_lo.mva,
        "higher funding spread must strictly raise MVA"
    );
    assert_close(
        rep_call_hi.mva / rep_call_lo.mva,
        0.0120 / 0.0050,
        1e-13,
        1e-12,
        "constant-spread MVA linearity",
    );

    let mut manual_trap = 0.0;
    let mut manual_left = 0.0;
    let mut manual_right = 0.0;
    for k in 1..times.len() {
        let i_prev = spreads_lo[k - 1] * dfs[k - 1] * surv[k - 1] * rep_call_lo.expected_im[k - 1];
        let i_curr = spreads_lo[k] * dfs[k] * surv[k] * rep_call_lo.expected_im[k];
        let dt = times[k] - times[k - 1];
        manual_trap += 0.5 * (i_prev + i_curr) * dt;
        manual_left += i_prev * dt;
        manual_right += i_curr * dt;
    }
    assert_close(
        rep_call_lo.mva,
        manual_trap,
        1e-14,
        1e-10,
        "exact trapezoidal MVA integral",
    );

    let calc_left = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig {
            quadrature: SimmMvaQuadrature::LeftEndpoint,
            ..PathwiseDynamicSimmConfig::default()
        },
        fx.clone(),
    )
    .unwrap();
    let calc_right = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig {
            quadrature: SimmMvaQuadrature::RightEndpoint,
            ..PathwiseDynamicSimmConfig::default()
        },
        fx,
    )
    .unwrap();
    assert_close(
        calc_left
            .try_evaluate(&times, &grid, &spreads_lo, &dfs, &surv)
            .unwrap()
            .mva,
        manual_left,
        1e-14,
        1e-10,
        "exact left-endpoint MVA",
    );
    assert_close(
        calc_right
            .try_evaluate(&times, &grid, &spreads_lo, &dfs, &surv)
            .unwrap()
            .mva,
        manual_right,
        1e-14,
        1e-10,
        "exact right-endpoint MVA",
    );

    // Peak quantile IM exceeds expected IM for positively skewed path distribution.
    for k in 0..times.len() {
        assert!(
            rep_call_lo.quantile_im[k] >= rep_call_lo.expected_im[k],
            "99% quantile IM must be >= expected IM at horizon {k}"
        );
    }
}

#[test]
fn saccr_sacva_crif_generator_determinism_sign_and_end_to_end_pipeline() {
    let fx = usd_fx_map(1.10_f64, 1.0 / 150.0);

    let t1 = TradeSensitivitySnapshot {
        trade_id: "TR_B_SWAP".to_string(),
        netting_set_id: "NS_02".to_string(),
        product_class: SimmProductClass::RatesFx,
        notional: Some(10_000_000.0),
        notional_ccy: Some("EUR".to_string()),
        present_value: Some(125_000.0),
        pv_ccy: Some("EUR".to_string()),
        sensitivities: vec![
            TradeRiskSensitivity::new(
                CrifRiskType::IRCurve,
                "EUR",
                "1",
                "5y",
                "OIS",
                "EUR",
                140_000.0,
            ),
            TradeRiskSensitivity::new(CrifRiskType::IRVol, "EUR", "", "5y", "", "EUR", 30_000.0),
            TradeRiskSensitivity::new(CrifRiskType::FX, "EUR", "", "", "", "USD", 220_000.0),
        ],
    };
    let t2 = TradeSensitivitySnapshot {
        trade_id: "TR_A_EQ_CDS".to_string(),
        netting_set_id: "NS_01".to_string(),
        product_class: SimmProductClass::Equity,
        notional: Some(5_000_000.0),
        notional_ccy: Some("USD".to_string()),
        present_value: Some(-40_000.0),
        pv_ccy: Some("USD".to_string()),
        sensitivities: vec![
            TradeRiskSensitivity::new(CrifRiskType::Equity, "AAPL", "8", "", "", "USD", 85_000.0),
            TradeRiskSensitivity::new(
                CrifRiskType::EquityVol,
                "AAPL",
                "8",
                "1y",
                "",
                "USD",
                22_000.0,
            ),
            TradeRiskSensitivity::new(
                CrifRiskType::CreditQ,
                "ACME",
                "2",
                "5y",
                "SNRFOR",
                "USD",
                55_000.0,
            ),
            TradeRiskSensitivity::new(
                CrifRiskType::FXVol,
                "EUR/USD",
                "",
                "1y",
                "",
                "USD",
                18_000.0,
            ),
        ],
    };

    let gen_call = SaCcrSaCvaCrifGenerator::try_new("USD", SimmSide::Call).unwrap();
    let gen_post = SaCcrSaCvaCrifGenerator::try_new("USD", SimmSide::Post).unwrap();

    // Order-independence / determinism check.
    let out_12 = gen_call
        .try_generate(&[t1.clone(), t2.clone()], &fx)
        .unwrap();
    let out_21 = gen_call
        .try_generate(&[t2.clone(), t1.clone()], &fx)
        .unwrap();
    assert_eq!(out_12.crif_records, out_21.crif_records);
    assert_eq!(out_12.sa_cva_bucketed_inputs, out_21.sa_cva_bucketed_inputs);
    assert_eq!(out_12.netting_set_crif.len(), 2);
    // NS_01 comes strictly before NS_02 in sorted CRIF output.
    assert_eq!(out_12.crif_records[0].trade_id, "TR_A_EQ_CDS");

    // Sign convention check: Post negates directional sensitivities & PV, preserves Notional >= 0.
    let out_post = gen_post
        .try_generate(&[t1.clone(), t2.clone()], &fx)
        .unwrap();
    for (rc, rp) in out_12.crif_records.iter().zip(&out_post.crif_records) {
        assert_eq!(rc.risk_type, rp.risk_type);
        if rc.risk_type == CrifRiskType::Notional {
            assert_close(
                rc.amount,
                rp.amount,
                1e-14,
                1e-12,
                "Notional remains unsigned",
            );
            assert!(rp.amount >= 0.0);
        } else {
            assert_close(
                rp.amount,
                -rc.amount,
                1e-14,
                1e-12,
                "Post flips directional sensitivity sign",
            );
        }
    }

    // Evaluating Post-signed CRIF on Call side matches Call-signed CRIF on Post side!
    let simm_post_via_gen = try_evaluate_crif_simm_side(
        &out_post.crif_records,
        SimmVersion::V2_8,
        SimmSide::Call,
        "USD",
        &fx,
    )
    .unwrap();
    let simm_post_direct = try_evaluate_crif_simm_side(
        &out_12.crif_records,
        SimmVersion::V2_8,
        SimmSide::Post,
        "USD",
        &fx,
    )
    .unwrap();
    assert_close(
        simm_post_via_gen.total_im,
        simm_post_direct.total_im,
        1e-13,
        1e-8,
        "Post-signed CRIF matches crif_simm Post evaluation",
    );

    // End-to-end SA-CVA evaluation from generated spec + sensitivities.
    let prepared =
        prepare_sa_cva(&out_12.sa_cva_spec).expect("generated SA-CVA spec must be valid");
    let mut ws = SaCvaWorkspace::new(&prepared);
    let sa_cva_totals = try_evaluate_sa_cva(
        &prepared,
        SaCvaInput {
            cva: &out_12.sa_cva_cva_sensitivities,
            hedges: &[],
        },
        &mut ws,
    )
    .expect("SA-CVA evaluation from generated CRIF");
    assert!(sa_cva_totals.total.is_finite() && sa_cva_totals.total > 0.0);
    assert!(sa_cva_totals.delta > 0.0 && sa_cva_totals.vega > 0.0);

    // End-to-end feeding generated CRIF records into PathwiseDynamicSimmCalculator.
    let dyn_calc =
        PathwiseDynamicSimmCalculator::try_new(PathwiseDynamicSimmConfig::default(), fx.clone())
            .unwrap();
    let crif_grid = vec![vec![out_12.crif_records.clone()]; 2];
    let dyn_rep = dyn_calc
        .try_evaluate_from_crif_paths(
            &[0.0, 1.0],
            &crif_grid,
            None,
            &[0.01, 0.01],
            &[1.0, 0.96],
            &[1.0, 0.99],
        )
        .unwrap();
    let call_direct = try_evaluate_crif_simm_side(
        &out_12.crif_records,
        SimmVersion::V2_8,
        SimmSide::Call,
        "USD",
        &fx,
    )
    .unwrap();
    assert_close(
        dyn_rep.expected_im[0],
        call_direct.total_im,
        1e-13,
        1e-8,
        "from_crif_paths matches crif_simm",
    );

    // Strict validation checks.
    assert!(SaCcrSaCvaCrifGenerator::try_new("US", SimmSide::Call).is_err());
    let mut bad_neg_notional = t1.clone();
    bad_neg_notional.notional = Some(-100.0);
    assert!(gen_call.try_generate(&[bad_neg_notional], &fx).is_err());

    let mut bad_nan = t2.clone();
    bad_nan.sensitivities[0].amount = f64::NAN;
    assert!(gen_call.try_generate(&[bad_nan], &fx).is_err());

    let mut bad_ccy = t2.clone();
    bad_ccy.sensitivities[0].currency = "GBP".to_string(); // missing in fx map
    assert!(gen_call.try_generate(&[bad_ccy], &fx).is_err());

    let mut bad_pair = t2.clone();
    bad_pair.sensitivities[3].qualifier = "USDUSD".to_string();
    assert!(gen_call.try_generate(&[bad_pair], &fx).is_err());
}

#[test]
fn dual1_and_arena_tape_gradients_vs_central_fd_and_rollback_invariance() {
    // Parameter vector:
    // [0] ir_delta_usd_5y, [1] ir_vega_usd_5y, [2] fx_eur_usd, [3] funding_spread, [4] anchor_im0
    let base = [240_000.0_f64, 55_000.0, 1.12, 0.0085, 22_000_000.0];
    let times = [0.0, 0.5, 1.0];

    let eval = |p: [f64; 5]| -> f64 { eval_generic(p) };

    fn eval_generic<T: Real>(p: [T; 5]) -> T {
        let fx = usd_fx_map(p[2], T::from_f64(1.0 / 150.0));
        let cfg = PathwiseDynamicSimmConfig {
            version: SimmVersion::V2_8,
            side: SimmSide::Call,
            calc_ccy: "USD".to_string(),
            quantile: 0.90,
            quadrature: SimmMvaQuadrature::Trapezoidal,
            anchor_im_t0: Some(p[4]),
            anchor_zero_guard: 1e-12,
            crif_already_side_signed: false,
        };
        let calc = PathwiseDynamicSimmCalculator::try_new(cfg, fx).unwrap();
        let make_slice = |t_scale: f64, path_scale: f64| PathwiseSensitivitySlice {
            ir_deltas: vec![
                PathwiseIrDelta::new(
                    "USD",
                    "5y",
                    "OIS",
                    "USD",
                    p[0] * T::from_f64(t_scale * path_scale),
                ),
                PathwiseIrDelta::new(
                    "EUR",
                    "10y",
                    "OIS",
                    "EUR",
                    T::from_f64(120_000.0 * t_scale * path_scale),
                ),
            ],
            ir_vegas: vec![PathwiseIrVega::new(
                "USD",
                "5y",
                "USD",
                p[1] * T::from_f64(t_scale * path_scale),
            )],
            fx_deltas: vec![PathwiseFxDelta::new(
                "EUR",
                "USD",
                T::from_f64(180_000.0 * t_scale * path_scale),
            )],
            credit_q_deltas: vec![PathwiseCreditQDelta::new(
                "ACME",
                "1",
                "5y",
                "SNRFOR",
                "USD",
                T::from_f64(45_000.0 * t_scale * path_scale),
            )],
            ..PathwiseSensitivitySlice::default()
        };
        let grid = vec![
            vec![
                make_slice(1.0, 1.0),
                make_slice(1.0, 1.0),
                make_slice(1.0, 1.0),
            ],
            vec![
                make_slice(0.80, 0.85),
                make_slice(0.80, 1.00),
                make_slice(0.80, 1.25),
            ],
            vec![
                make_slice(0.45, 0.75),
                make_slice(0.45, 1.00),
                make_slice(0.45, 1.35),
            ],
        ];
        let spreads = [p[3], p[3] * T::from_f64(1.1), p[3] * T::from_f64(1.2)];
        let dfs = [T::one(), T::from_f64(0.98), T::from_f64(0.955)];
        let surv = [T::one(), T::from_f64(0.993), T::from_f64(0.982)];
        calc.try_evaluate(&[0.0, 0.5, 1.0], &grid, &spreads, &dfs, &surv)
            .unwrap()
            .mva
    }

    // 1. Dual<1> forward-mode derivatives vs central FD.
    let mut fd_grads = [0.0_f64; 5];
    for i in 0..5 {
        let h = 1e-5 * base[i].abs().max(1.0);
        let mut up = base;
        let mut dn = base;
        up[i] += h;
        dn[i] -= h;
        let fd = (eval(up) - eval(dn)) / (2.0 * h);
        fd_grads[i] = fd;

        let mut dual_p = base.map(Dual::<1>::from_value);
        dual_p[i] = Dual::<1>::variable(base[i], 0);
        let dual_out = eval_generic(dual_p);
        assert_close(
            dual_out.d[0],
            fd,
            1e-6,
            1e-5,
            &format!("PathwiseDynamicSimm Dual<1> param {i} vs FD"),
        );
    }

    // 2. ArenaTape reverse-mode gradient vs central FD.
    let guard = TapeScope::guard();
    let tv_p: [TapeVar<f64>; 5] = base.map(|v| TapeScope::with_active(|t| t.input(v)));
    let tv_out = eval_generic(tv_p);
    let tape_grad = TapeScope::gradient_from(tv_out);
    for i in 0..5 {
        assert_close(
            tape_grad.gradient(tv_p[i]),
            fd_grads[i],
            1e-6,
            1e-5,
            &format!("PathwiseDynamicSimm ArenaTape param {i} vs FD"),
        );
    }

    // 3. Zero-sensitivity finiteness in Dual<1> (no sqrt(0) NaN in AD lanes).
    let zero_fx = usd_fx_map(
        Dual::<1>::from_value(1.10),
        Dual::<1>::from_value(1.0 / 150.0),
    );
    let zero_calc = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig {
            anchor_im_t0: Some(Dual::<1>::from_value(100_000.0)),
            ..PathwiseDynamicSimmConfig::default()
        },
        zero_fx,
    )
    .unwrap();
    let zero_slice = PathwiseSensitivitySlice {
        ir_deltas: vec![PathwiseIrDelta::new(
            "USD",
            "5y",
            "OIS",
            "USD",
            Dual::<1>::variable(0.0, 0),
        )],
        ir_vegas: vec![PathwiseIrVega::new(
            "USD",
            "5y",
            "USD",
            Dual::<1>::variable(0.0, 0),
        )],
        ..PathwiseSensitivitySlice::default()
    };
    let zero_rep = zero_calc
        .try_evaluate(
            &times[..2],
            &[vec![zero_slice.clone()], vec![zero_slice]],
            &[Dual::<1>::from_value(0.01); 2],
            &[Dual::<1>::from_value(1.0), Dual::<1>::from_value(0.98)],
            &[Dual::<1>::from_value(1.0), Dual::<1>::from_value(0.99)],
        )
        .unwrap();
    assert_eq!(zero_rep.mva.val(), 0.0);
    assert!(zero_rep.mva.all_lanes_finite());
    assert!(zero_rep.anchor_scale.all_lanes_finite());

    // 4. TapeScope::rollback_on_err zero-leak verification on error paths.
    let tv_fx = usd_fx_map(tv_p[2], TapeVar::from_f64(1.0 / 150.0));
    let tv_calc =
        PathwiseDynamicSimmCalculator::try_new(PathwiseDynamicSimmConfig::default(), tv_fx.clone())
            .unwrap();

    // Error after path 0 succeeds and records tape ops: bad tenor on path 1.
    let good_slice = PathwiseSensitivitySlice {
        ir_deltas: vec![PathwiseIrDelta::new("USD", "5y", "OIS", "USD", tv_p[0])],
        ..PathwiseSensitivitySlice::default()
    };
    let bad_slice = PathwiseSensitivitySlice {
        ir_deltas: vec![PathwiseIrDelta::new("USD", "99y", "OIS", "USD", tv_p[0])],
        ..PathwiseSensitivitySlice::default()
    };
    let len_before = TapeScope::with_active(|t| t.len());
    let err_dyn = tv_calc.try_evaluate(
        &[0.0, 0.5],
        &[vec![good_slice.clone()], vec![bad_slice]],
        &[tv_p[3], tv_p[3]],
        &[TapeVar::from_f64(1.0), TapeVar::from_f64(0.98)],
        &[TapeVar::from_f64(1.0), TapeVar::from_f64(0.99)],
    );
    assert!(err_dyn.is_err());
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_before,
        "PathwiseDynamicSimmCalculator::try_evaluate must roll back ArenaTape on error"
    );

    // Same zero-leak verification for SaCcrSaCvaCrifGenerator::try_generate.
    let crif_gen = SaCcrSaCvaCrifGenerator::try_new("USD", SimmSide::Post).unwrap();
    let bad_trades = vec![
        TradeSensitivitySnapshot {
            trade_id: "GOOD_T".to_string(),
            netting_set_id: "NS1".to_string(),
            product_class: SimmProductClass::RatesFx,
            notional: Some(tv_p[0]),
            notional_ccy: Some("EUR".to_string()),
            present_value: Some(tv_p[1]),
            pv_ccy: Some("EUR".to_string()),
            sensitivities: vec![TradeRiskSensitivity::new(
                CrifRiskType::IRCurve,
                "EUR",
                "1",
                "5y",
                "OIS",
                "EUR",
                tv_p[0],
            )],
        },
        TradeSensitivitySnapshot {
            trade_id: "BAD_T".to_string(),
            netting_set_id: "NS1".to_string(),
            product_class: SimmProductClass::RatesFx,
            notional: None,
            notional_ccy: None,
            present_value: None,
            pv_ccy: None,
            sensitivities: vec![TradeRiskSensitivity::new(
                CrifRiskType::IRCurve,
                "EUR",
                "1",
                "INVALID_TENOR",
                "OIS",
                "EUR",
                tv_p[0],
            )],
        },
    ];
    let len_before_gen = TapeScope::with_active(|t| t.len());
    assert!(crif_gen.try_generate(&bad_trades, &tv_fx).is_err());
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_before_gen,
        "SaCcrSaCvaCrifGenerator::try_generate must roll back ArenaTape on error"
    );

    // Also confirm valid CrifRecord<TapeVar> works cleanly on the tape after rollbacks.
    let good_crif = vec![CrifRecord::new(
        "T1",
        SimmProductClass::RatesFx,
        CrifRiskType::IRCurve,
        "EUR",
        "1",
        "5y",
        "OIS",
        "EUR",
        tv_p[0],
    )];
    let ok_rep = tv_calc
        .try_evaluate_from_crif_paths(
            &[0.0, 1.0],
            &[vec![good_crif.clone()], vec![good_crif]],
            None,
            &[tv_p[3], tv_p[3]],
            &[TapeVar::from_f64(1.0), TapeVar::from_f64(0.96)],
            &[TapeVar::from_f64(1.0), TapeVar::from_f64(0.99)],
        )
        .unwrap();
    assert!(ok_rep.mva.val() > 0.0 && ok_rep.mva.all_lanes_finite());

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn anchor_scale_cubic_blend_zero_derivative_ulp_stability_and_tiny_eps() {
    let fx_f64 = usd_fx_map(1.10_f64, 1.0 / 150.0);
    let times = [0.0, 1.0];
    let spreads_f64 = [0.01, 0.01];
    let dfs_f64 = [1.0, 0.96];
    let surv_f64 = [1.0, 0.99];

    let nonzero_t1_f64 = PathwiseSensitivitySlice {
        ir_deltas: vec![PathwiseIrDelta::new("USD", "5y", "OIS", "USD", 250_000.0)],
        ..PathwiseSensitivitySlice::default()
    };

    // 1. Exact zero t0 model IM with Dual<1> derivative on t0 sensitivity and A = 1e6:
    //    g(0) = 1.0 and g'(0) = 0.0 (no A / eps^2 = 1e30 derivative blowup).
    let fx_d = usd_fx_map(
        Dual::<1>::from_value(1.10),
        Dual::<1>::from_value(1.0 / 150.0),
    );
    let calc_d = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig {
            anchor_im_t0: Some(Dual::<1>::from_value(1_000_000.0)),
            anchor_zero_guard: 1e-12,
            ..PathwiseDynamicSimmConfig::default()
        },
        fx_d.clone(),
    )
    .unwrap();
    let t0_zero_active = PathwiseSensitivitySlice {
        ir_deltas: vec![PathwiseIrDelta::new(
            "USD",
            "5y",
            "OIS",
            "USD",
            Dual::<1>::variable(0.0, 0),
        )],
        ..PathwiseSensitivitySlice::default()
    };
    let t1_const_d = PathwiseSensitivitySlice {
        ir_deltas: vec![PathwiseIrDelta::new(
            "USD",
            "5y",
            "OIS",
            "USD",
            Dual::<1>::from_value(250_000.0),
        )],
        ..PathwiseSensitivitySlice::default()
    };
    let rep_d = calc_d
        .try_evaluate(
            &times,
            &[vec![t0_zero_active.clone()], vec![t1_const_d.clone()]],
            &[Dual::<1>::from_value(0.01); 2],
            &[Dual::<1>::from_value(1.0), Dual::<1>::from_value(0.96)],
            &[Dual::<1>::from_value(1.0), Dual::<1>::from_value(0.99)],
        )
        .unwrap();
    assert_close(rep_d.anchor_scale.val(), 1.0, 1e-14, 1e-14, "g(0) == 1");
    assert_close(rep_d.anchor_scale.d[0], 0.0, 1e-14, 1e-14, "g'(0) == 0");

    // 2. Tiny ULP residual on t0 (~1e-16) must NOT spike anchor_scale to 1e14.
    let calc_f64 = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig {
            anchor_im_t0: Some(1_000_000.0),
            anchor_zero_guard: 1e-12,
            ..PathwiseDynamicSimmConfig::default()
        },
        fx_f64.clone(),
    )
    .unwrap();
    let t0_ulp = PathwiseSensitivitySlice {
        ir_deltas: vec![PathwiseIrDelta::new("USD", "5y", "OIS", "USD", 1e-18)],
        ..PathwiseSensitivitySlice::default()
    };
    let rep_ulp = calc_f64
        .try_evaluate(
            &times,
            &[vec![t0_ulp], vec![nonzero_t1_f64.clone()]],
            &spreads_f64,
            &dfs_f64,
            &surv_f64,
        )
        .unwrap();
    assert!(
        rep_ulp.unscaled_im_t0 > 0.0 && rep_ulp.unscaled_im_t0 < 1e-15,
        "expected ULP-level t0 model IM, got {}",
        rep_ulp.unscaled_im_t0
    );
    assert_close(
        rep_ulp.anchor_scale,
        1.0,
        1e-6,
        1e-6,
        "ULP residual does not spike anchor_scale",
    );

    // 3. Extremely small eps = 1e-200 (where eps^2 underflowed to 0.0/0.0 = NaN) stays exact.
    let calc_tiny_eps = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig {
            anchor_im_t0: Some(Dual::<1>::variable(1_000_000.0, 0)),
            anchor_zero_guard: 1e-200,
            ..PathwiseDynamicSimmConfig::default()
        },
        fx_d,
    )
    .unwrap();
    let t0_zero_const = PathwiseSensitivitySlice {
        ir_deltas: vec![PathwiseIrDelta::new(
            "USD",
            "5y",
            "OIS",
            "USD",
            Dual::<1>::from_value(0.0),
        )],
        ..PathwiseSensitivitySlice::default()
    };
    let rep_tiny = calc_tiny_eps
        .try_evaluate(
            &times,
            &[vec![t0_zero_const], vec![t1_const_d]],
            &[Dual::<1>::from_value(0.01); 2],
            &[Dual::<1>::from_value(1.0), Dual::<1>::from_value(0.96)],
            &[Dual::<1>::from_value(1.0), Dual::<1>::from_value(0.99)],
        )
        .unwrap();
    assert!(rep_tiny.anchor_scale.all_lanes_finite());
    assert_close(
        rep_tiny.anchor_scale.val(),
        1.0,
        1e-14,
        1e-14,
        "tiny eps=1e-200 anchor_scale == 1 (no NaN)",
    );
    assert_close(
        rep_tiny.anchor_scale.d[0],
        0.0,
        1e-14,
        1e-14,
        "tiny eps=1e-200 d(anchor_scale)/dA == 0 at x=0",
    );

    // 4. Transition-zone AD vs central FD wrt both t0 sensitivity and anchor_im_t0.
    //    Pick eps = 1e-4, A = 100.0 -> s = 1e-2, x ~ 0.05 (u ~ 5 <= 1e6).
    fn eval_transition<T: Real>(x_delta: T, anchor_a: T) -> T {
        let fx = usd_fx_map(T::from_f64(1.10), T::from_f64(1.0 / 150.0));
        let calc = PathwiseDynamicSimmCalculator::try_new(
            PathwiseDynamicSimmConfig {
                anchor_im_t0: Some(anchor_a),
                anchor_zero_guard: 1e-4,
                ..PathwiseDynamicSimmConfig::default()
            },
            fx,
        )
        .unwrap();
        let s0 = PathwiseSensitivitySlice {
            ir_deltas: vec![PathwiseIrDelta::new("USD", "5y", "OIS", "USD", x_delta)],
            ..PathwiseSensitivitySlice::default()
        };
        let s1 = PathwiseSensitivitySlice {
            ir_deltas: vec![PathwiseIrDelta::new(
                "USD",
                "5y",
                "OIS",
                "USD",
                T::from_f64(10.0),
            )],
            ..PathwiseSensitivitySlice::default()
        };
        calc.try_evaluate(
            &[0.0, 1.0],
            &[vec![s0], vec![s1]],
            &[T::from_f64(0.01); 2],
            &[T::one(), T::from_f64(0.96)],
            &[T::one(), T::from_f64(0.99)],
        )
        .unwrap()
        .anchor_scale
    }
    let (x0, a0) = (1e-3_f64, 100.0_f64);
    let hx = 1e-8;
    let ha = 1e-4;
    let fd_x = (eval_transition(x0 + hx, a0) - eval_transition(x0 - hx, a0)) / (2.0 * hx);
    let fd_a = (eval_transition(x0, a0 + ha) - eval_transition(x0, a0 - ha)) / (2.0 * ha);
    let ad_x = eval_transition(Dual::<1>::variable(x0, 0), Dual::<1>::from_value(a0));
    let ad_a = eval_transition(Dual::<1>::from_value(x0), Dual::<1>::variable(a0, 0));
    assert_close(ad_x.d[0], fd_x, 1e-6, 1e-6, "transition d(scale)/dx vs FD");
    assert_close(ad_a.d[0], fd_a, 1e-6, 1e-6, "transition d(scale)/dA vs FD");
}

#[test]
fn post_crif_generator_sa_cva_hedge_offset_and_no_curvature_double_flip() {
    let fx = usd_fx_map(1.12_f64, 1.0 / 148.0);
    // Portfolio with strong positive vegas so Call IM > Post IM strictly via curvature.
    let trades = vec![
        TradeSensitivitySnapshot {
            trade_id: "OPT_IR".to_string(),
            netting_set_id: "NS_1".to_string(),
            product_class: SimmProductClass::RatesFx,
            notional: Some(15_000_000.0),
            notional_ccy: Some("USD".to_string()),
            present_value: Some(200_000.0),
            pv_ccy: Some("USD".to_string()),
            sensitivities: vec![
                TradeRiskSensitivity::new(
                    CrifRiskType::IRCurve,
                    "USD",
                    "1",
                    "5y",
                    "OIS",
                    "USD",
                    180_000.0,
                ),
                TradeRiskSensitivity::new(
                    CrifRiskType::IRVol,
                    "USD",
                    "",
                    "5y",
                    "",
                    "USD",
                    160_000.0,
                ),
                TradeRiskSensitivity::new(
                    CrifRiskType::FXVol,
                    "EURUSD",
                    "",
                    "1y",
                    "",
                    "USD",
                    95_000.0,
                ),
            ],
        },
        TradeSensitivitySnapshot {
            trade_id: "OPT_EQ".to_string(),
            netting_set_id: "NS_1".to_string(),
            product_class: SimmProductClass::Equity,
            notional: Some(6_000_000.0),
            notional_ccy: Some("EUR".to_string()),
            present_value: Some(80_000.0),
            pv_ccy: Some("EUR".to_string()),
            sensitivities: vec![
                TradeRiskSensitivity::new(
                    CrifRiskType::Equity,
                    "SX5E",
                    "11",
                    "",
                    "",
                    "EUR",
                    110_000.0,
                ),
                TradeRiskSensitivity::new(
                    CrifRiskType::EquityVol,
                    "SX5E",
                    "11",
                    "1y",
                    "",
                    "EUR",
                    75_000.0,
                ),
            ],
        },
    ];

    let gen_call = SaCcrSaCvaCrifGenerator::try_new("USD", SimmSide::Call).unwrap();
    let gen_post = SaCcrSaCvaCrifGenerator::try_new("USD", SimmSide::Post).unwrap();
    let out_call = gen_call.try_generate(&trades, &fx).unwrap();
    let out_post = gen_post.try_generate(&trades, &fx).unwrap();

    // 1. Basel MAR50 SA-CVA sensitivities are strictly bank-perspective and identical across Call/Post.
    assert_eq!(
        out_post.sa_cva_bucketed_inputs,
        out_call.sa_cva_bucketed_inputs
    );
    assert_eq!(
        out_post.sa_cva_cva_sensitivities,
        out_call.sa_cva_cva_sensitivities
    );
    assert_eq!(out_post.netting_set_sa_cva, out_call.netting_set_sa_cva);

    // 2. Verify SA-CVA hedge offset parity: offsetting hedge reduces capital equally for Call and Post.
    let hedge = SaCvaHedge {
        trade_id: "CVA_HEDGE_1".to_string(),
        kind: SaCvaHedgeKind::MarketRisk,
        recognition: SaCvaHedgeRecognition::EligibleExternalWhole,
        credit_designation: None,
    };
    let spec_hedged = SaCvaSpec::new("USD", out_post.sa_cva_spec.factors.clone(), vec![hedge]);
    let prep_unhedged = prepare_sa_cva(&out_post.sa_cva_spec).unwrap();
    let prep_hedged = prepare_sa_cva(&spec_hedged).unwrap();
    let mut ws_u = SaCvaWorkspace::new(&prep_unhedged);
    let mut ws_h = SaCvaWorkspace::new(&prep_hedged);

    let unhedged_post = try_evaluate_sa_cva(
        &prep_unhedged,
        SaCvaInput {
            cva: &out_post.sa_cva_cva_sensitivities,
            hedges: &[],
        },
        &mut ws_u,
    )
    .unwrap();
    let hedged_call = try_evaluate_sa_cva(
        &prep_hedged,
        SaCvaInput {
            cva: &out_call.sa_cva_cva_sensitivities,
            hedges: &out_call.sa_cva_cva_sensitivities,
        },
        &mut ws_h,
    )
    .unwrap();
    let hedged_post = try_evaluate_sa_cva(
        &prep_hedged,
        SaCvaInput {
            cva: &out_post.sa_cva_cva_sensitivities,
            hedges: &out_call.sa_cva_cva_sensitivities,
        },
        &mut ws_h,
    )
    .unwrap();
    assert_close(
        hedged_post.total,
        hedged_call.total,
        1e-14,
        1e-12,
        "Post SA-CVA hedged capital matches Call exactly",
    );
    assert!(
        hedged_post.total < unhedged_post.total * 0.5,
        "eligible CVA hedge must sharply reduce SA-CVA capital (hedged={}, unhedged={})",
        hedged_post.total,
        unhedged_post.total
    );

    // 3. No double-negation of Post curvature in PathwiseDynamicSimmCalculator.
    let direct_call = try_evaluate_crif_simm_side(
        &out_call.crif_records,
        SimmVersion::V2_8,
        SimmSide::Call,
        "USD",
        &fx,
    )
    .unwrap();
    let direct_post = try_evaluate_crif_simm_side(
        &out_call.crif_records,
        SimmVersion::V2_8,
        SimmSide::Post,
        "USD",
        &fx,
    )
    .unwrap();
    assert!(
        direct_call.total_im > direct_post.total_im * 1.01,
        "test portfolio must exhibit clear Call ({}) > Post ({}) curvature asymmetry",
        direct_call.total_im,
        direct_post.total_im
    );

    let times = [0.0, 1.0];
    let spreads = [0.01, 0.01];
    let dfs = [1.0, 0.96];
    let surv = [1.0, 0.99];

    // (a) try_evaluate_from_generated_crif_paths with Post generator -> Post calculator.
    let calc_post = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig {
            side: SimmSide::Post,
            ..PathwiseDynamicSimmConfig::default()
        },
        fx.clone(),
    )
    .unwrap();
    let rep_gen_post = calc_post
        .try_evaluate_from_generated_crif_paths(
            &times,
            &[vec![out_post.clone()], vec![out_post.clone()]],
            None,
            &spreads,
            &dfs,
            &surv,
        )
        .unwrap();
    assert_eq!(rep_gen_post.side, SimmSide::Post);
    assert_eq!(rep_gen_post.t0_unscaled_simm_report.side, SimmSide::Post);
    assert_close(
        rep_gen_post.expected_im[0],
        direct_post.total_im,
        1e-13,
        1e-8,
        "generated Post CRIF -> Post calculator matches direct Post IM (no double-flip)",
    );

    // (b) try_evaluate_from_generated_crif_paths with Call generator -> Post calculator.
    let rep_gen_call_to_post = calc_post
        .try_evaluate_from_generated_crif_paths(
            &times,
            &[vec![out_call.clone()], vec![out_call.clone()]],
            None,
            &spreads,
            &dfs,
            &surv,
        )
        .unwrap();
    assert_close(
        rep_gen_call_to_post.expected_im[0],
        direct_post.total_im,
        1e-13,
        1e-8,
        "generated Call CRIF -> Post calculator matches direct Post IM",
    );

    // (c) try_evaluate_from_generated_crif_paths with Post generator -> Call calculator.
    let calc_call = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig {
            side: SimmSide::Call,
            ..PathwiseDynamicSimmConfig::default()
        },
        fx.clone(),
    )
    .unwrap();
    let rep_gen_post_to_call = calc_call
        .try_evaluate_from_generated_crif_paths(
            &times,
            &[vec![out_post.clone()], vec![out_post.clone()]],
            None,
            &spreads,
            &dfs,
            &surv,
        )
        .unwrap();
    assert_eq!(rep_gen_post_to_call.side, SimmSide::Call);
    assert_eq!(
        rep_gen_post_to_call.t0_unscaled_simm_report.side,
        SimmSide::Call
    );
    assert_close(
        rep_gen_post_to_call.expected_im[0],
        direct_call.total_im,
        1e-13,
        1e-8,
        "generated Post CRIF -> Call calculator matches direct Call IM",
    );

    // (d) try_evaluate_from_crif_paths with crif_already_side_signed: true on Post records.
    let calc_post_presigned = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig {
            side: SimmSide::Post,
            crif_already_side_signed: true,
            ..PathwiseDynamicSimmConfig::default()
        },
        fx,
    )
    .unwrap();
    let rep_presigned = calc_post_presigned
        .try_evaluate_from_crif_paths(
            &times,
            &[
                vec![out_post.crif_records.clone()],
                vec![out_post.crif_records],
            ],
            None,
            &spreads,
            &dfs,
            &surv,
        )
        .unwrap();
    assert_eq!(rep_presigned.side, SimmSide::Post);
    assert_eq!(rep_presigned.t0_unscaled_simm_report.side, SimmSide::Post);
    assert_close(
        rep_presigned.expected_im[0],
        direct_post.total_im,
        1e-13,
        1e-8,
        "pre-signed Post CRIF paths match direct Post IM",
    );
}

#[test]
fn sa_cva_cross_ccy_fx_vol_split_and_cnh_calc_ccy_normalization() {
    // 1. Cross-currency FXVol ("EURGBP" and "GBPEUR" with calc_ccy = "USD") splits 50/50
    //    across FX_VEGA_EUR and FX_VEGA_GBP regardless of pair ordering.
    let mut fx_usd = BTreeMap::new();
    fx_usd.insert("EUR".to_string(), 1.10_f64);
    fx_usd.insert("GBP".to_string(), 1.28_f64);

    let make_cross_trade = |pair: &str| TradeSensitivitySnapshot {
        trade_id: "CROSS_FXO".to_string(),
        netting_set_id: "NS_FX".to_string(),
        product_class: SimmProductClass::RatesFx,
        notional: None,
        notional_ccy: None,
        present_value: None,
        pv_ccy: None,
        sensitivities: vec![TradeRiskSensitivity::new(
            CrifRiskType::FXVol,
            pair,
            "",
            "1y",
            "",
            "USD",
            80_000.0,
        )],
    };

    let gen_usd = SaCcrSaCvaCrifGenerator::try_new("USD", SimmSide::Call).unwrap();
    let out_eurgbp = gen_usd
        .try_generate(&[make_cross_trade("EURGBP")], &fx_usd)
        .unwrap();
    let out_gbpeur = gen_usd
        .try_generate(&[make_cross_trade("GBP/EUR")], &fx_usd)
        .unwrap();

    assert_eq!(
        out_eurgbp.sa_cva_bucketed_inputs,
        out_gbpeur.sa_cva_bucketed_inputs
    );
    assert_eq!(out_eurgbp.sa_cva_bucketed_inputs.len(), 2);
    let by_id: BTreeMap<&str, f64> = out_eurgbp
        .sa_cva_bucketed_inputs
        .iter()
        .map(|b| (b.factor.factor_id.as_str(), b.sensitivity_calc_ccy))
        .collect();
    assert_close(
        by_id["FX_VEGA_EUR"],
        40_000.0,
        1e-14,
        1e-12,
        "cross FXVol 50% EUR leg",
    );
    assert_close(
        by_id["FX_VEGA_GBP"],
        40_000.0,
        1e-14,
        1e-12,
        "cross FXVol 50% GBP leg",
    );

    // Ensure generated cross-pair SA-CVA spec prepares and evaluates cleanly.
    let prepared = prepare_sa_cva(&out_eurgbp.sa_cva_spec).unwrap();
    let mut ws = SaCvaWorkspace::new(&prepared);
    let totals = try_evaluate_sa_cva(
        &prepared,
        SaCvaInput {
            cva: &out_eurgbp.sa_cva_cva_sensitivities,
            hedges: &[],
        },
        &mut ws,
    )
    .unwrap();
    assert!(totals.vega > 0.0 && totals.total.is_finite());

    // 2. calc_ccy = "CNH" normalizes to "CNY" in try_new, excluding domestic CNH FX delta
    //    and keeping CNH/USD FXVol solely on FX_VEGA_USD (100% weight).
    let gen_cnh = SaCcrSaCvaCrifGenerator::try_new("CNH", SimmSide::Call).unwrap();
    assert_eq!(gen_cnh.calc_ccy(), "CNY");

    let mut fx_cny = BTreeMap::new();
    fx_cny.insert("USD".to_string(), 7.25_f64);
    let cnh_trade = TradeSensitivitySnapshot {
        trade_id: "TR_CNH".to_string(),
        netting_set_id: "NS_CNH".to_string(),
        product_class: SimmProductClass::RatesFx,
        notional: None,
        notional_ccy: None,
        present_value: None,
        pv_ccy: None,
        sensitivities: vec![
            TradeRiskSensitivity::new(CrifRiskType::FX, "CNH", "", "", "", "CNH", 500_000.0),
            TradeRiskSensitivity::new(CrifRiskType::FX, "USD", "", "", "", "CNH", 200_000.0),
            TradeRiskSensitivity::new(
                CrifRiskType::FXVol,
                "CNH/USD",
                "",
                "1y",
                "",
                "CNH",
                60_000.0,
            ),
            TradeRiskSensitivity::new(
                CrifRiskType::IRCurve,
                "CNH",
                "2",
                "5y",
                "OIS",
                "CNH",
                120_000.0,
            ),
        ],
    };
    let out_cnh = gen_cnh.try_generate(&[cnh_trade], &fx_cny).unwrap();
    assert_eq!(out_cnh.calc_ccy, "CNY");
    let cnh_by_id: BTreeMap<&str, f64> = out_cnh
        .sa_cva_bucketed_inputs
        .iter()
        .map(|b| (b.factor.factor_id.as_str(), b.sensitivity_calc_ccy))
        .collect();
    assert!(
        !cnh_by_id.contains_key("FX_DELTA_CNY") && !cnh_by_id.contains_key("FX_DELTA_CNH"),
        "domestic CNH/CNY FX delta must be excluded from SA-CVA factors: {cnh_by_id:?}"
    );
    assert!(
        !cnh_by_id.contains_key("FX_VEGA_CNY"),
        "domestic leg of CNH/USD FXVol must not appear as foreign FX_VEGA_CNY: {cnh_by_id:?}"
    );
    assert_close(
        cnh_by_id["FX_DELTA_USD"],
        200_000.0,
        1e-14,
        1e-12,
        "foreign USD FX delta in CNY",
    );
    assert_close(
        cnh_by_id["FX_VEGA_USD"],
        60_000.0,
        1e-14,
        1e-12,
        "100% FXVol on USD leg when calc_ccy is normalized CNH->CNY",
    );
    assert_close(
        cnh_by_id["IR_DELTA_CNY_Y5"],
        120_000.0,
        1e-14,
        1e-12,
        "domestic normalized CNY IR curve treated as liquid 5Y tenor",
    );
}

#[test]
fn dynamic_simm_preserves_path_order_and_tied_quantile_derivatives() {
    let c = Dual::<1>::from_value;
    let calc = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig {
            quantile: 0.5,
            ..Default::default()
        },
        BTreeMap::new(),
    )
    .unwrap();
    let paths = [[8., 2., 4., 4., 4., 1.], [1., 9., 9., 3., 9., 2.]].map(|amounts| {
        amounts
            .into_iter()
            .enumerate()
            .map(|(i, val)| {
                vec![CrifRecord::new(
                    "A",
                    SimmProductClass::RatesFx,
                    CrifRiskType::AddOnFixedAmount,
                    "",
                    "",
                    "",
                    "",
                    "USD",
                    Dual { val, d: [i as f64] },
                )]
            })
            .collect()
    });
    let report = calc
        .try_evaluate_from_crif_paths(
            &[0., 1.],
            &paths,
            None,
            &[c(0.); 2],
            &[c(1.); 2],
            &[c(1.); 2],
        )
        .unwrap();
    assert_eq!(report.im_paths[0][0].val, 8.);
    assert_eq!(report.quantile_im[0].val, 4.);
    assert_eq!(report.quantile_im[0].d, [2.5]);
    assert_eq!(report.quantile_im[1].val, 6.);
    assert_eq!(report.quantile_im[1].d, [2.]);
}

#[test]
fn dynamic_simm_rejects_nonfinite_integrand_even_at_unused_endpoint() {
    let calc = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig::default(),
        usd_fx_map(1.1, 0.01),
    )
    .unwrap();
    let slice = build_multi_asset_slice(1.0, 1.0);
    assert!(
        calc.try_evaluate(&[0.], &[vec![slice]], &[f64::MAX], &[1.], &[1.])
            .is_err()
    );
}

#[test]
fn crif_rejects_overflow_in_converted_rows_and_local_bucket_totals() {
    let generator = SaCcrSaCvaCrifGenerator::try_new("USD", SimmSide::Call).unwrap();
    let fx = usd_fx_map(2.0, 0.01);
    let mut trade = TradeSensitivitySnapshot {
        trade_id: "T".into(),
        netting_set_id: "A".into(),
        product_class: SimmProductClass::RatesFx,
        notional: Some(f64::MAX),
        notional_ccy: Some("EUR".into()),
        present_value: None,
        pv_ccy: None,
        sensitivities: vec![],
    };
    assert!(
        generator
            .try_generate(std::slice::from_ref(&trade), &fx)
            .is_err()
    );
    trade.notional = None;
    trade.sensitivities.push(TradeRiskSensitivity::new(
        CrifRiskType::FX,
        "EUR",
        "",
        "",
        "",
        "USD",
        f64::MAX,
    ));
    let mut offset = trade.clone();
    offset.netting_set_id = "B".into();
    offset.sensitivities[0].amount = -f64::MAX;
    // The global sum remains finite, while the two A rows overflow together.
    assert!(
        generator
            .try_generate(&[trade.clone(), offset, trade], &fx)
            .is_err()
    );
}
