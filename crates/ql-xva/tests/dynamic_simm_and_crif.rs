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

    for (side, expected, matched, opposite) in [
        (SimmSide::Post, &direct_post, &out_post, &out_call),
        (SimmSide::Call, &direct_call, &out_call, &out_post),
    ] {
        let calc = PathwiseDynamicSimmCalculator::try_new(
            PathwiseDynamicSimmConfig {
                side,
                ..Default::default()
            },
            fx.clone(),
        )
        .unwrap();
        let evaluate = |slice: &ql_xva::GeneratedRegulatoryCrif| {
            calc.try_evaluate_from_generated_crif_paths(
                &times,
                &[vec![slice.clone()], vec![slice.clone()]],
                None,
                &spreads,
                &dfs,
                &surv,
            )
        };
        let report = evaluate(matched).unwrap();
        assert_eq!(report.side, side);
        assert_eq!(report.t0_unscaled_simm_report.side, side);
        assert_close(
            report.expected_im[0],
            expected.total_im,
            1e-13,
            1e-8,
            "matched generated CRIF side",
        );
        assert!(matches!(
            evaluate(opposite),
            Err(ql_xva::DynamicSimmCrifError::InvalidInput(_))
        ));
    }

    // The raw CRIF interface still accepts pre-signed Post records.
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
fn generated_simm_only_offsets_within_a_legal_set() {
    let c = Dual::<1>::from_value;
    let trade = |id: &str, set: &str, amount, multiplier| TradeSensitivitySnapshot {
        trade_id: id.into(),
        netting_set_id: set.into(),
        product_class: SimmProductClass::RatesFx,
        notional: None,
        notional_ccy: None,
        present_value: None,
        pv_ccy: None,
        sensitivities: vec![
            TradeRiskSensitivity::new(
                CrifRiskType::IRCurve,
                "USD",
                "1",
                "5y",
                "OIS",
                "USD",
                amount,
            ),
            TradeRiskSensitivity::new(
                CrifRiskType::ProductClassMultiplier,
                "RatesFX",
                "",
                "",
                "",
                "",
                c(multiplier),
            ),
        ],
    };
    for side in [SimmSide::Call, SimmSide::Post] {
        let generator = SaCcrSaCvaCrifGenerator::try_new("USD", side).unwrap();
        for (set, k, im, delta) in [
            ("A", 1., 0., 0.),
            ("B", 1., 12_200_000., 61.),
            ("B", 2., 18_300_000., 61.),
        ] {
            let generated = generator
                .try_generate(
                    &[
                        trade("T2", set, c(-100_000.), k),
                        trade("T1", "A", Dual::variable(100_000., 0), 1.),
                    ],
                    &BTreeMap::new(),
                )
                .unwrap();
            assert_eq!(generated.sa_cva_cva_sensitivities[0].val, 0.);
            let grid = vec![vec![generated]; 2];

            let calc = PathwiseDynamicSimmCalculator::try_new(
                PathwiseDynamicSimmConfig {
                    side,
                    ..Default::default()
                },
                BTreeMap::new(),
            )
            .unwrap();
            let r = calc
                .try_evaluate_from_generated_crif_paths(
                    &[0., 1.],
                    &grid,
                    None,
                    &[c(0.01); 2],
                    &[c(1.); 2],
                    &[c(1.); 2],
                )
                .unwrap();
            let first = &r.t0_unscaled_simm_report;
            let pc = &first.product_classes[&SimmProductClass::RatesFx];
            assert_eq!(first.side, side);
            assert_eq!(first.total_im.val, im);
            assert_eq!(pc.scaled_margin.val, im);
            assert_eq!(
                pc.interest_rate.delta.val,
                if set == "A" { 0. } else { 12_200_000. }
            );
            assert_eq!(pc.multiplier.val, (1. + k) / 2.);
            assert_close(r.mva.val, 0.01 * im, 1e-14, 1e-10, "legal-set MVA");
            assert_close(r.mva.d[0], 0.01 * delta, 1e-14, 1e-14, "legal-set MVA risk");
        }
    }
}

#[test]
fn generated_simm_checks_the_flat_and_grouped_risk_on_every_slice() {
    use ql_ad::Dual2;
    use ql_xva::{DynamicSimmCrifError, GeneratedRegulatoryCrif};
    type D = Dual2<1>;
    let c = D::from_f64;
    let mut trade = usd_five_year_row(0, D::variable(100_000., 0));
    trade.sensitivities[0].currency = "EUR".into();
    let generated = SaCcrSaCvaCrifGenerator::try_new("EUR", SimmSide::Call)
        .unwrap()
        .try_generate(&[trade], &BTreeMap::new())
        .unwrap();
    // Generated EUR amounts may still be translated to the calculator's USD.
    let calc = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig::default(),
        BTreeMap::from([("EUR".into(), c(1.25))]),
    )
    .unwrap();
    let price = |last: GeneratedRegulatoryCrif<D>| {
        calc.try_evaluate_from_generated_crif_paths(
            &[0., 1.],
            &[vec![generated.clone()], vec![last]],
            None,
            &[c(0.01); 2],
            &[c(1.); 2],
            &[c(1.); 2],
        )
    };
    let mva = price(generated.clone()).unwrap().mva;
    assert!((mva.d1[0] - 0.7625).abs() < 1e-14);
    let mut stale = generated.clone();
    stale.netting_set_crif.get_mut("ns").unwrap()[0].amount.d1[0] = 0.;
    let mut stale_hessian = generated.clone();
    stale_hessian.crif_records[0].amount.d2[0][0] = 1.;
    let mut bad = generated.clone();
    bad.crif_records[0].amount.d1[0] = f64::NAN;
    for invalid in [stale, stale_hessian, bad] {
        assert!(matches!(
            price(invalid),
            Err(DynamicSimmCrifError::InvalidInput(_))
        ));
    }
    let mut bad_currency = generated.clone();
    bad_currency.calc_ccy = "bad!".into();
    assert!(matches!(
        price(bad_currency),
        Err(DynamicSimmCrifError::InvalidCurrency(_))
    ));
    let mut wrong_currency = generated.clone();
    wrong_currency.calc_ccy = "USD".into();
    assert!(matches!(
        price(wrong_currency),
        Err(DynamicSimmCrifError::InvalidInput(_))
    ));
}

#[test]
fn generated_simm_late_side_or_netting_mismatch_restores_the_callers_tape() {
    let _guard = TapeScope::guard_with_hessian();
    let c = TapeVar::<f64>::from_f64;
    let x = TapeScope::with_active(|t| t.input(100_000.));
    let mut trade = usd_five_year_row(0, x);
    trade.sensitivities.push(TradeRiskSensitivity::new(
        CrifRiskType::AddOnFixedAmount,
        "FIXED",
        "",
        "",
        "",
        "USD",
        c(200.),
    ));
    let generate = |side| {
        SaCcrSaCvaCrifGenerator::try_new("USD", side)
            .unwrap()
            .try_generate(std::slice::from_ref(&trade), &BTreeMap::new())
            .unwrap()
    };
    let post = generate(SimmSide::Post);
    let calc = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig {
            side: SimmSide::Post,
            crif_already_side_signed: true,
            ..Default::default()
        },
        BTreeMap::new(),
    )
    .unwrap();
    let mut grid = vec![vec![post.clone(); 2]; 2];
    let price = |grid: &[Vec<ql_xva::GeneratedRegulatoryCrif<TapeVar<f64>>>]| {
        calc.try_evaluate_from_generated_crif_paths(
            &[0., 1.],
            grid,
            None,
            &[c(0.01); 2],
            &[c(1.); 2],
            &[c(1.); 2],
        )
    };
    let ok = price(&grid).unwrap();
    assert_eq!(ok.t0_unscaled_simm_report.fixed_addon.val(), 200.);
    assert_eq!(ok.t0_unscaled_simm_report.total_im.val(), 6_100_200.);
    let mut rerouted = post.clone();
    let ir = rerouted
        .netting_set_crif
        .get_mut("ns")
        .unwrap()
        .iter_mut()
        .find(|r| r.risk_type == CrifRiskType::IRCurve)
        .unwrap();
    ir.amount = TapeScope::with_active(|t| t.input(ir.amount.val()));
    let mut invalid = post;
    invalid.crif_records.clear();
    for bad in [generate(SimmSide::Call), invalid, rerouted] {
        grid[1][1] = bad;
        let before = TapeScope::with_active(|t| t.len());
        assert!(matches!(
            price(&grid),
            Err(ql_xva::DynamicSimmCrifError::InvalidInput(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        let slope = TapeScope::gradient_from(ok.mva).gradient(x);
        assert_close(slope, 0.61, 1e-13, 0., "retained MVA slope");
    }
}

#[test]
fn positive_crif_and_schedule_charges_preserve_offsetting_risk() {
    use ql_ad::Dual2;
    use ql_xva::{ImScheduleAssetClass, ImScheduleTrade, try_evaluate_im_schedule};
    fn charges<T: Real>(x: T) -> [T; 8] {
        let c = T::from_f64;
        let data = [1e16, 1., -1e16].map(|w| c(100.) + (x + x * x) * w);
        let row = |kind, qual: &str, amount| {
            CrifRecord::new(
                "x",
                SimmProductClass::RatesFx,
                kind,
                qual,
                "",
                "",
                "",
                "USD",
                amount,
            )
        };
        let fixed = data.map(|amount| row(CrifRiskType::AddOnFixedAmount, "fee", amount));
        let pricing = |rows: &[CrifRecord<T>]| {
            try_evaluate_crif_simm_side(
                rows,
                SimmVersion::V2_8,
                SimmSide::Call,
                "USD",
                &BTreeMap::new(),
            )
            .unwrap()
            .total_im
        };
        let n = |q: &str, a| row(CrifRiskType::Notional, q, a);
        let f = |q: &str| row(CrifRiskType::AddOnNotionalFactor, q, c(2.));
        let fees = pricing(&fixed);
        let n1 = pricing(&[n("A", data[0]), n("A", data[1]), n("A", data[2]), f("A")]);
        let n3 = pricing(&[
            n("A", data[0]),
            n("B", data[1]),
            n("C", data[2]),
            f("A"),
            f("B"),
            f("C"),
        ]);
        let sched = try_evaluate_im_schedule(&data.map(|notional| ImScheduleTrade {
            trade_id: "x".into(),
            asset_class: ImScheduleAssetClass::Rates,
            notional,
            present_value: c(0.),
            maturity_years: 1.,
        }))
        .unwrap();
        let sets = data
            .into_iter()
            .enumerate()
            .map(|(i, amount)| {
                let mut row = usd_five_year_row(i, amount);
                row.netting_set_id = format!("set-{i}");
                row
            })
            .collect::<Vec<_>>();
        let generated = SaCcrSaCvaCrifGenerator::try_new("USD", SimmSide::Call)
            .unwrap()
            .try_generate(&sets, &BTreeMap::new())
            .unwrap();
        let m = PathwiseDynamicSimmCalculator::try_new(
            PathwiseDynamicSimmConfig::default(),
            BTreeMap::new(),
        )
        .unwrap()
        .try_evaluate_from_generated_crif_paths(
            &[0., 1.],
            &[vec![generated.clone()], vec![generated]],
            None,
            &[c(0.01); 2],
            &[c(1.); 2],
            &[c(1.); 2],
        )
        .unwrap();
        [
            fees,
            n1,
            n3,
            sched.gross_margin,
            sched.asset_class_gross_margins[&ImScheduleAssetClass::Rates],
            m.unscaled_im_t0,
            m.t0_unscaled_simm_report.product_classes[&SimmProductClass::RatesFx].base_margin,
            m.mva,
        ]
    }

    let y = charges(Dual2::<1>::variable(0., 0));
    let scope = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(0.));
    let z = charges(x);
    let tape = scope.stop().unwrap();
    // Only the middle exposure survives the common shock. For this
    // linear book its slope is the charge per unit of the initial 300.
    for ((a, b), slope) in y
        .into_iter()
        .zip(z)
        .zip([1., 0.02, 0.02, 0.01, 0.01, 61., 61., 0.61])
    {
        let (_, g, h) = tape.value_grad_and_hessian(&b, &[x]);
        assert!((a.val - 300. * slope).abs() < 1e-10);
        for (first, second) in [(a.d1[0], a.d2[0][0]), (g[0], h[0][0])] {
            assert!((first - slope).abs() < 1e-13, "{first} vs {slope}");
            assert!(
                (second - 2. * slope).abs() < 1e-12,
                "{second} vs {}",
                2. * slope
            );
        }
    }
}

#[test]
fn direct_and_dynamic_crif_agree_on_fx_aliases_and_overrides() {
    use ql_xva::{CrifSimmError, DynamicSimmCrifError};
    let _guard = TapeScope::guard_with_hessian();
    let (x, y) = TapeScope::with_active(|t| (t.input(1.25), t.input(1.25)));
    let c = TapeVar::from_f64;
    let row = |ccy: &str| {
        CrifRecord::new(
            "fee",
            SimmProductClass::RatesFx,
            CrifRiskType::AddOnFixedAmount,
            "fee",
            "",
            "",
            "",
            ccy,
            c(1_000.),
        )
    };
    let direct = |ccy: &str, fx: &BTreeMap<String, TapeVar<f64>>| {
        try_evaluate_crif_simm_side(&[row(ccy)], SimmVersion::V2_8, SimmSide::Call, "USD", fx)
            .map(|report| report.total_im)
    };
    let base = BTreeMap::from([
        (" EUR ".into(), x),
        ("eUr".into(), x),
        ("CNH".into(), c(0.14)),
        ("cny".into(), c(0.15)),
        ("XTS".into(), c(0.6)),
    ]);
    let calc =
        PathwiseDynamicSimmCalculator::try_new(PathwiseDynamicSimmConfig::default(), base.clone())
            .unwrap();
    let price = |overrides| {
        calc.try_evaluate_from_crif_paths(
            &[0., 1.],
            &[vec![vec![row("eur")]], vec![vec![row("EUR")]]],
            Some(&[vec![BTreeMap::new()], vec![overrides]]),
            &[c(0.01); 2],
            &[c(1.); 2],
            &[c(1.); 2],
        )
    };
    let result = price(BTreeMap::from([(" eur ".into(), c(2.))])).unwrap();
    assert_eq!(
        result.im_paths[0][0].val(),
        direct("EUR", &base).unwrap().val()
    );
    assert_eq!(result.im_paths[1][0].val(), 2_000.);
    assert_eq!(TapeScope::gradient_from(result.mva).gradient(x), 5.);
    for (ccy, im) in [("CNH", 140.), ("CNY", 150.), ("xts", 600.)] {
        assert_eq!(direct(ccy, &base).unwrap().val(), im);
    }

    // Reject conflicting aliases within a single source, even at equal spots.
    for bad in [y, c(2.)] {
        let aliases = BTreeMap::from([("EUR".into(), x), ("eur".into(), bad)]);
        let before = TapeScope::with_active(|t| t.len());
        assert!(matches!(
            direct("EUR", &aliases),
            Err(CrifSimmError::InvalidRecord(_))
        ));
        assert!(matches!(
            price(aliases),
            Err(DynamicSimmCrifError::InvalidInput(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }
    let bogus = BTreeMap::from([("NOT_ISO".into(), c(1.25))]);
    assert!(matches!(
        direct("NOT_ISO", &bogus),
        Err(CrifSimmError::InvalidRecord(_))
    ));
    assert!(matches!(
        price(bogus),
        Err(DynamicSimmCrifError::InvalidCurrency(_))
    ));
}

#[test]
fn crif_currency_bucket_and_credit_tenor_consistency() {
    let fx = BTreeMap::from([("USD".to_string(), 7.)]);
    let calc = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig {
            calc_ccy: "CNH".into(),
            ..Default::default()
        },
        fx.clone(),
    )
    .unwrap();
    assert_eq!(calc.config().calc_ccy, "CNY");
    for code in ["CNH", "CNY"] {
        let row = CrifRecord::new(
            "x",
            SimmProductClass::RatesFx,
            CrifRiskType::FX,
            code,
            "",
            "",
            "",
            code,
            100_000.,
        );
        let r = try_evaluate_crif_simm_side(&[row], SimmVersion::V2_8, SimmSide::Call, "CNH", &fx)
            .unwrap();
        assert_eq!(r.total_im, 0.);
    }
    let vol = |bucket: &str| {
        let row = CrifRecord::new(
            "x",
            SimmProductClass::Equity,
            CrifRiskType::EquityVol,
            "IDX",
            bucket,
            "1y",
            "",
            "USD",
            100_000.,
        );
        try_evaluate_crif_simm_side(&[row], SimmVersion::V2_8, SimmSide::Call, "USD", &fx).unwrap()
    };
    assert_eq!(vol("012"), vol("12"));
    for rt in [CrifRiskType::CreditQ, CrifRiskType::CreditNonQ] {
        let row = CrifRecord::new(
            "x",
            SimmProductClass::Credit,
            rt,
            "Corp",
            "1",
            "bad",
            "",
            "USD",
            100_000.,
        );
        assert!(matches!(
            try_evaluate_crif_simm_side(&[row], SimmVersion::V2_8, SimmSide::Call, "USD", &fx),
            Err(ql_xva::CrifSimmError::UnknownLabel { .. })
        ));
    }
}

#[test]
fn crif_single_credit_vol_bucket_matches_generator_rules() {
    for (rt, max) in [
        (CrifRiskType::CreditVol, 12),
        (CrifRiskType::CreditVolNonQ, 2),
    ] {
        let eval = |bucket: &str| {
            let row = CrifRecord::new(
                "x",
                SimmProductClass::Credit,
                rt,
                "Corp",
                bucket,
                "1y",
                "",
                "USD",
                100_000.,
            );
            try_evaluate_crif_simm_side(
                &[row],
                SimmVersion::V2_8,
                SimmSide::Call,
                "USD",
                &BTreeMap::new(),
            )
        };
        assert_eq!(eval("").unwrap(), eval("1").unwrap());
        assert!(eval(&max.to_string()).is_ok());
        assert!(eval("Residual").is_ok());
        for bucket in ["abc", "0", &(max + 1).to_string()] {
            assert!(matches!(
                eval(bucket),
                Err(ql_xva::CrifSimmError::UnknownBucket { .. })
            ));
        }
    }
}

#[test]
fn dynamic_simm_rejects_increasing_bank_survival() {
    let calc = PathwiseDynamicSimmCalculator::try_new(
        PathwiseDynamicSimmConfig::default(),
        BTreeMap::new(),
    )
    .unwrap();
    let row = CrifRecord::new(
        "x",
        SimmProductClass::RatesFx,
        CrifRiskType::AddOnFixedAmount,
        "",
        "",
        "",
        "",
        "USD",
        1.,
    );
    let paths = vec![vec![vec![row]]; 2];
    let price =
        |q| calc.try_evaluate_from_crif_paths(&[0., 1.], &paths, None, &[1., 1.], &[1., 1.], q);
    assert_eq!(price(&[0.5, 0.5]).unwrap().mva, 0.5);
    assert!(price(&[0.1, 0.9]).is_err());
}

#[test]
fn crif_offsetting_subcurves_keep_extreme_but_finite_margin_and_risk() {
    // v2.8 USD 5y weight 61 and subcurve correlation 0.981. Net concentration is zero.
    let slope = 61. * (2.0_f64 * (1. - 0.981)).sqrt();
    for scale in [1e-300, 1e-200, 1., 1e200, 1e300] {
        let x = ql_ad::Dual2::<1>::variable(scale, 0);
        let rows = [("OIS", x), ("Libor3m", -x)].map(|(curve, amount)| {
            CrifRecord::new(
                "x",
                SimmProductClass::RatesFx,
                CrifRiskType::IRCurve,
                "USD",
                "1",
                "5y",
                curve,
                "USD",
                amount,
            )
        });
        let r = try_evaluate_crif_simm_side(
            &rows,
            SimmVersion::V2_8,
            SimmSide::Call,
            "USD",
            &BTreeMap::new(),
        )
        .unwrap();
        let delta = r.product_classes[&SimmProductClass::RatesFx]
            .interest_rate
            .delta;
        assert_close(r.total_im.val / scale, slope, 1e-13, 0., "subcurve margin");
        assert_close(r.total_im.d1[0], slope, 1e-13, 0., "subcurve slope");
        assert_eq!(r.total_im.val, delta.val);
        assert_close(
            r.total_im.d2[0][0],
            0.,
            0.,
            1e-12,
            "a spread scales linearly",
        );
    }
}

#[test]
fn crif_vega_nets_perfectly_correlated_tenors_before_squaring() {
    use CrifRiskType::{CommodityVol, EquityVol, FXVol};
    use SimmProductClass::{Commodity, Equity, RatesFx};
    for version in [SimmVersion::V2_6, SimmVersion::V2_7, SimmVersion::V2_8] {
        for (pc, rt, qualifier, bucket) in [
            (Equity, EquityVol, "NDX", "12"),
            (Equity, EquityVol, "XYZ", "1"),
            (Equity, EquityVol, "XYZ", "Residual"),
            (Commodity, CommodityVol, "WTI", "1"),
            (RatesFx, FXVol, "EUR/USD", ""),
        ] {
            let eval = |first, second| {
                let rows = [("1y", first), ("2y", second)].map(|(tenor, amount)| {
                    CrifRecord::new("x", pc, rt, qualifier, bucket, tenor, "", "USD", amount)
                });
                let r = try_evaluate_crif_simm_side(
                    &rows,
                    version,
                    SimmSide::Call,
                    "USD",
                    &BTreeMap::new(),
                )
                .unwrap();
                let class = &r.product_classes[&pc];
                let risk = match pc {
                    Equity => class.equity,
                    Commodity => class.commodity,
                    RatesFx => class.fx,
                    _ => unreachable!(),
                };
                (risk, r.total_im)
            };
            let x = Dual::<2>::variable;
            let (unit, _) = eval(x(1., 0), Dual::from_value(0.));
            let (risk, im) = eval(x(1e8, 0), x(1. - 1e8, 1));
            assert_close(risk.vega.val, unit.vega.val, 1e-13, 0., "net vega");
            for d in risk.vega.d {
                assert_close(d, unit.vega.d[0], 1e-13, 0., "tenor derivative");
            }
            if bucket == "12" {
                assert_eq!(risk.curvature.val, 0.);
                assert_eq!(im.val, risk.vega.val);
            } else {
                // The two-year curvature weight is half the one-year weight.
                let (r, _) = eval(x(1e8, 0), x(2. - 2e8, 1));
                let c = unit.curvature.val;
                assert!(c > 0.);
                assert_close(r.curvature.val, c, 5e-8, 0., "net curvature");
                assert_close(r.curvature.d[0], c, 1e-12, 0., "one-year derivative");
                assert_close(r.curvature.d[1], 0.5 * c, 1e-12, 0., "two-year derivative");
            }
        }
    }
}

#[test]
fn crif_curvature_keeps_other_names_when_one_tenor_pair_offsets() {
    let pc = SimmProductClass::Equity;
    let curvature = |offset| {
        let rows = [
            ("A", "1y", 1.),
            ("X", "1y", offset),
            ("X", "2y", -2. * offset),
        ]
        .map(|(name, tenor, v)| {
            CrifRecord::new(
                name,
                pc,
                CrifRiskType::EquityVol,
                name,
                "1",
                tenor,
                "",
                "USD",
                v,
            )
        });
        let report = try_evaluate_crif_simm_side(
            &rows,
            SimmVersion::V2_8,
            SimmSide::Call,
            "USD",
            &BTreeMap::new(),
        )
        .unwrap();
        report.product_classes[&pc].equity.curvature
    };
    assert_eq!(curvature(1e20), curvature(0.));
}

#[test]
fn crif_small_product_multiplier_preserves_other_risk_classes() {
    let c = Dual::<1>::from_value;
    let rp = SimmProductClass::RatesFx;
    for multiplier in [0., 1e-20, 1e-14, 0.5] {
        let rows = [
            CrifRecord::new(
                "x",
                rp,
                CrifRiskType::IRCurve,
                "USD",
                "1",
                "5y",
                "OIS",
                "USD",
                c(1e18),
            ),
            CrifRecord::new(
                "x",
                rp,
                CrifRiskType::ProductClassMultiplier,
                "",
                "",
                "",
                "",
                "",
                c(multiplier),
            ),
            CrifRecord::new(
                "y",
                SimmProductClass::Equity,
                CrifRiskType::Equity,
                "S",
                "1",
                "",
                "",
                "USD",
                Dual::variable(1., 0),
            ),
        ];
        let r = try_evaluate_crif_simm_side(
            &rows,
            SimmVersion::V2_8,
            SimmSide::Call,
            "USD",
            &BTreeMap::new(),
        )
        .unwrap();
        let concentrated = 61e18 * (1e18_f64 / 220e6).sqrt();
        assert_close(
            r.total_im.val,
            29. + concentrated * multiplier,
            1e-13,
            0.,
            "product-class sum",
        );
        assert_close(r.total_im.d[0], 29., 1e-13, 0., "small class risk");
    }
}

#[test]
fn crif_notional_factor_respects_percentage_units_before_overflow() {
    let rows = [
        CrifRecord::new(
            "x",
            SimmProductClass::RatesFx,
            CrifRiskType::Notional,
            "A",
            "",
            "",
            "",
            "USD",
            f64::MAX,
        ),
        CrifRecord::new(
            "x",
            SimmProductClass::RatesFx,
            CrifRiskType::AddOnNotionalFactor,
            "A",
            "",
            "",
            "",
            "",
            2.,
        ),
    ];
    let r = try_evaluate_crif_simm_side(
        &rows,
        SimmVersion::V2_8,
        SimmSide::Call,
        "USD",
        &BTreeMap::new(),
    )
    .unwrap();
    assert_eq!(r.total_im, 0.02 * f64::MAX);
}

#[test]
fn schedule_rejects_nonfinite_gross_replacement_cost_and_restores_tape() {
    use ql_xva::{ImScheduleAssetClass, ImScheduleTrade, try_evaluate_im_schedule};
    let _guard = TapeScope::guard();
    let v = TapeScope::with_active(|t| t.input(f64::MAX));
    let rows = [v, -v, v, -v].map(|present_value| ImScheduleTrade {
        trade_id: "T".into(),
        asset_class: ImScheduleAssetClass::Rates,
        notional: TapeVar::from_f64(100.),
        present_value,
        maturity_years: 1.,
    });
    let count = TapeScope::with_active(|t| t.len());
    assert!(try_evaluate_im_schedule(&rows).is_err());
    assert_eq!(count, TapeScope::with_active(|t| t.len()));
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

fn usd_five_year_row<T: Real>(i: usize, a: T) -> TradeSensitivitySnapshot<T> {
    TradeSensitivitySnapshot {
        trade_id: format!("trade-{i}"),
        netting_set_id: "ns".into(),
        product_class: SimmProductClass::RatesFx,
        notional: None,
        notional_ccy: None,
        present_value: None,
        pv_ccy: None,
        sensitivities: vec![TradeRiskSensitivity::new(
            CrifRiskType::IRCurve,
            "USD",
            "1",
            "5y",
            "OIS",
            "USD",
            a,
        )],
    }
}

#[test]
fn separate_simm_and_sa_cva_passes_keep_the_native_shock_units() {
    let generator = SaCcrSaCvaCrifGenerator::try_new("USD", SimmSide::Call).unwrap();
    let fx = BTreeMap::new();
    let run = |amount| {
        generator
            .try_generate(&[usd_five_year_row(0, amount)], &fx)
            .unwrap()
    };
    // ISDA SIMM C.22 uses the trade PV change under 1 bp.
    let trade = run(2.);
    let im = try_evaluate_crif_simm_side(
        &trade.crif_records,
        SimmVersion::V2_8,
        SimmSide::Call,
        "USD",
        &fx,
    )
    .unwrap();
    assert_eq!(im.total_im, 122.);
    // MAR50.56 uses the aggregate CVA change divided by the rate shock.
    let bank = run(0.003 / 0.0001);
    let p = prepare_sa_cva(&bank.sa_cva_spec).unwrap();
    let charge = try_evaluate_sa_cva(
        &p,
        SaCvaInput {
            cva: &bank.sa_cva_cva_sensitivities,
            hedges: &[],
        },
        &mut SaCvaWorkspace::new(&p),
    )
    .unwrap();
    assert_eq!(bank.sa_cva_cva_sensitivities, [30.]);
    assert!((charge.total - 0.222).abs() < 1e-14);
}

#[test]
fn signed_generated_crif_retains_a_single_dollar_and_bank_side_risk() {
    for side in [SimmSide::Call, SimmSide::Post] {
        let trades: Vec<_> = [1e17, 1., -1e17]
            .into_iter()
            .enumerate()
            .map(|(i, a)| usd_five_year_row(i, a))
            .collect();
        let generator = SaCcrSaCvaCrifGenerator::try_new("USD", side).unwrap();
        let output = generator.try_generate(&trades, &BTreeMap::new()).unwrap();
        assert_eq!(output.sa_cva_cva_sensitivities, vec![1.]);
        assert_eq!(output.netting_set_sa_cva["ns"][0].sensitivity_calc_ccy, 1.);
        let calc = PathwiseDynamicSimmCalculator::try_new(
            PathwiseDynamicSimmConfig {
                side,
                ..Default::default()
            },
            BTreeMap::new(),
        )
        .unwrap();
        let report = calc
            .try_evaluate_from_generated_crif_paths(
                &[0., 1.],
                &[vec![output.clone()], vec![output]],
                None,
                &[0.01; 2],
                &[1.; 2],
                &[1.; 2],
            )
            .unwrap();
        assert_eq!(report.expected_im, vec![61.; 2]);
        assert_eq!(report.mva, 0.61);
    }
}

#[test]
fn path_means_and_discounted_trapezoids_preserve_finite_money() {
    let run = |charge: f64, spread, df, np| {
        let fixed = CrifRecord::new(
            "x",
            SimmProductClass::RatesFx,
            CrifRiskType::AddOnFixedAmount,
            "",
            "",
            "",
            "",
            "USD",
            Dual::<1>::variable(charge, 0),
        );
        let calc =
            PathwiseDynamicSimmCalculator::try_new(Default::default(), BTreeMap::new()).unwrap();
        calc.try_evaluate_from_crif_paths(
            &[0., 1.],
            &vec![vec![vec![fixed]; np]; 2],
            None,
            &[Dual::from_f64(spread); 2],
            &[Dual::from_f64(df); 2],
            &[Dual::one(); 2],
        )
    };
    for (charge, spread, df, np, expected) in [
        (1e308, 0.01, 1., 2, 1e306),
        (1e308, 1., 1., 1, 1e308),
        (1e300, 1e-250, 1e-130, 1, 1e-80),
    ] {
        let r = run(charge, spread, df, np).unwrap();
        assert_eq!(r.expected_im[0].val, charge);
        assert_eq!(r.expected_im[0].d[0], 1.);
        assert!((r.mva.val / expected - 1.).abs() < 1e-13);
        assert_eq!(r.mva.d[0], spread * df);
    }
    assert!(run(1e308, 2., 1., 1).is_err());
}

#[test]
fn normal_mva_cash_can_hide_an_extreme_spread_derivative() {
    let c = ql_ad::Dual2::<1>::from_value;
    let x = ql_ad::Dual2::<1>::variable(1., 0);
    for (risk, df, charge) in [(1e307, 10., 0.01), (1e-250, 1e-130, 1e300)] {
        let fixed = CrifRecord::new(
            "x",
            SimmProductClass::RatesFx,
            CrifRiskType::AddOnFixedAmount,
            "",
            "",
            "",
            "",
            "USD",
            c(charge),
        );
        let calc =
            PathwiseDynamicSimmCalculator::try_new(Default::default(), BTreeMap::new()).unwrap();
        let spread = (x * x - 1.) * risk + 1.;
        let r = calc
            .try_evaluate_from_crif_paths(
                &[0., 1.],
                &vec![vec![vec![fixed]]; 2],
                None,
                &[spread; 2],
                &[c(df); 2],
                &[c(1.); 2],
            )
            .unwrap();
        let expected = charge * df;
        assert_eq!(r.mva.val, expected);
        for d in [r.mva.d1[0], r.mva.d2[0][0]] {
            assert!((d / (expected * risk * 2.) - 1.).abs() < 1e-13, "{d}");
        }
    }
}

#[test]
fn direct_and_generated_currency_qualifiers_enforce_the_same_syntax() {
    use CrifRiskType::*;
    use ql_xva::{CrifSimmError, DynamicSimmCrifError};
    let fx = BTreeMap::new();
    let generator = SaCcrSaCvaCrifGenerator::try_new("USD", SimmSide::Call).unwrap();
    for rt in [IRCurve, IRVol, Inflation, InflationVol, XCcyBasis, FX] {
        for code in ["", "US", "EU1", "EURUSD", "éU"] {
            let rec = CrifRecord::new(
                "x",
                SimmProductClass::RatesFx,
                rt,
                code,
                "",
                "5y",
                "",
                "USD",
                1.,
            );
            assert!(
                matches!(
                    try_evaluate_crif_simm_side(
                        &[rec],
                        SimmVersion::V2_8,
                        SimmSide::Call,
                        "USD",
                        &fx
                    ),
                    Err(CrifSimmError::InvalidRecord(_))
                ),
                "{rt:?} '{code}'"
            );
            let trade = TradeSensitivitySnapshot {
                trade_id: "x".into(),
                netting_set_id: "ns".into(),
                product_class: SimmProductClass::RatesFx,
                notional: None,
                notional_ccy: None,
                present_value: None,
                pv_ccy: None,
                sensitivities: vec![TradeRiskSensitivity::new(rt, code, "", "5y", "", "USD", 1.)],
            };
            assert!(matches!(
                generator.try_generate(&[trade], &fx),
                Err(DynamicSimmCrifError::InvalidCurrency(_))
            ));
        }
    }
}
