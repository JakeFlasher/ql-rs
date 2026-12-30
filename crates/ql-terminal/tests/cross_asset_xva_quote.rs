use ql_portfolio::MultiCurveMarketSnapshot;
use ql_terminal::ScenarioKind;
use ql_terminal::prelude::{
    AndreasenHugeCalibration, CamAmcCubeConfig, CamXccyLegKind, CrossAssetAmcCubeEngine,
    CrossAssetModel, CrossAssetXvaQuoteSnapshot, CrossAssetXvaWorkstation, DodgsonKainthModel,
    HolderExtensibleOptionSpec, MultiCurvePortfolioDag, PortfolioXccyLegKind,
};

fn bump_factor(
    market: &MultiCurveMarketSnapshot,
    factor_idx: usize,
    delta: f64,
) -> MultiCurveMarketSnapshot {
    let mut m = market.clone();
    let layout = m.risk_factor_layout();
    if factor_idx < layout.total_curve_quotes {
        for g in 0..m.curve_groups.len() {
            let range = layout.curve_quote_range(g);
            if range.contains(&factor_idx) {
                m.curve_groups[g].quotes[factor_idx - range.start] += delta;
                return m;
            }
        }
    }
    if factor_idx < layout.eq_spot_offset {
        m.fx_spots[factor_idx - layout.fx_spot_offset] += delta;
    } else if factor_idx < layout.ir_lgm_alpha_offset {
        m.eq_spots[factor_idx - layout.eq_spot_offset] += delta;
    } else if factor_idx < layout.fx_vol_offset {
        m.ir_lgm_alphas[factor_idx - layout.ir_lgm_alpha_offset] += delta;
    } else if factor_idx < layout.eq_vol_offset {
        m.fx_vols[factor_idx - layout.fx_vol_offset] += delta;
    } else if factor_idx < layout.correlation_offset {
        m.eq_vols[factor_idx - layout.eq_vol_offset] += delta;
    } else {
        m.correlations[factor_idx - layout.correlation_offset] += delta;
    }
    m
}

fn factor_fd_step(market: &MultiCurveMarketSnapshot, factor_idx: usize) -> f64 {
    let layout = market.risk_factor_layout();
    if factor_idx < layout.total_curve_quotes {
        1e-5
    } else if factor_idx < layout.eq_spot_offset {
        1e-4 // FX spot ~1.085
    } else if factor_idx < layout.ir_lgm_alpha_offset {
        1e-2 // EQ spot ~100
    } else if factor_idx < layout.fx_vol_offset {
        1e-5 // LGM alpha ~0.008
    } else {
        1e-4 // FX/EQ vols & correlations
    }
}

fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut esc = false;
    for ch in s.chars() {
        if esc {
            if ch == 'm' {
                esc = false;
            }
        } else if ch == '\x1b' {
            esc = true;
        } else {
            out.push(ch);
        }
    }
    out
}

#[test]
fn prelude_exports_new_models_and_disambiguates_xccy_leg_kind() {
    let _p = PortfolioXccyLegKind::Fixed { fixed_rate: 0.03 };
    let _c = CamXccyLegKind::Fixed { rate: 0.03_f64 };
    let _ = std::any::type_name::<AndreasenHugeCalibration>();
    let _ = std::any::type_name::<CrossAssetModel<f64>>();
    let _ = std::any::type_name::<DodgsonKainthModel<f64>>();
    let _ = std::any::type_name::<MultiCurvePortfolioDag>();
    let _ = std::any::type_name::<CrossAssetAmcCubeEngine>();
    let _ = std::any::type_name::<HolderExtensibleOptionSpec<f64>>();
    let _ = std::any::type_name::<CrossAssetXvaQuoteSnapshot>();
    let _ = std::any::type_name::<CrossAssetXvaWorkstation>();
}

#[test]
fn cross_asset_xva_workstation_evaluates_all_scenarios_and_caches_dag() {
    let mut ws = CrossAssetXvaWorkstation::new().with_cube_config(
        CamAmcCubeConfig::default()
            .with_paths(64, 32)
            .with_seeds(77, 78),
    );

    let scenarios = [
        ScenarioKind::Normal,
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
        ScenarioKind::CurveInversion,
    ];

    let mut snapshots = Vec::with_capacity(scenarios.len());
    for scenario in scenarios {
        ws.set_scenario(scenario);
        assert!(ws.snapshot().is_none());
        let snap = ws.evaluate().expect("scenario evaluation should succeed");
        snap.validate().expect("snapshot invariants should hold");
        assert_eq!(snap.scenario(), scenario);
        assert_eq!(snap.outputs().len(), 1);
        assert_eq!(snap.output("portfolio_npv"), Some(snap.portfolio_jet()));
        assert_eq!(snap.exposure_times().len(), 8);
        assert_eq!(snap.epe().len(), 8);
        assert_eq!(snap.ene().len(), 8);
        assert_eq!(snap.discounted_epe().len(), 8);
        assert_eq!(snap.discounted_ene().len(), 8);
        assert!(snap.epe().iter().any(|&x| x > 0.0) || snap.ene().iter().any(|&x| x > 0.0));
        assert!(snap.cva() >= 0.0 && snap.dva() >= 0.0);
        assert!(snap.fca() >= 0.0 && snap.fba() >= 0.0);
        assert!(snap.colva().is_finite() && snap.colva().abs() > 0.0);
        assert!(
            (snap.total_xva() - (snap.cva() - snap.dva() + snap.fca() - snap.fba() + snap.colva()))
                .abs()
                < 1e-9
        );
        assert!(snap.numeraire_xva().total_xva.is_finite());

        // Second evaluation on the exact same scenario hits the incremental DAG cache completely.
        let cached = ws.evaluate().expect("cached re-evaluation should succeed");
        assert_eq!(cached.dag_curve_groups_rebuilt(), 0);
        assert_eq!(cached.dag_trades_recomputed(), 0);
        assert_eq!(cached.value().to_bits(), snap.value().to_bits());
        assert_eq!(cached.gradient(), snap.gradient());
        assert_eq!(cached.hessian(), snap.hessian());

        snapshots.push(snap);
    }

    let normal = &snapshots[0];
    let rates_up = &snapshots[1];
    let eq_crash = &snapshots[2];
    let credit_wide = &snapshots[3];
    let stagflation = &snapshots[4];

    assert_ne!(normal.value().to_bits(), rates_up.value().to_bits());
    assert_ne!(normal.value().to_bits(), eq_crash.value().to_bits());
    assert_ne!(normal.value().to_bits(), credit_wide.value().to_bits());
    assert_ne!(normal.value().to_bits(), stagflation.value().to_bits());
    assert!(
        credit_wide.cva() > normal.cva(),
        "credit widening must increase CVA ({} vs {})",
        credit_wide.cva(),
        normal.cva()
    );
    assert!(
        credit_wide.fca() > normal.fca(),
        "funding spread widening must increase FCA ({} vs {})",
        credit_wide.fca(),
        normal.fca()
    );
}

#[test]
fn quote_jet_gradient_and_cross_currency_hessian_match_finite_differences() {
    let mut ws = CrossAssetXvaWorkstation::new().with_cube_config(
        CamAmcCubeConfig::default()
            .with_paths(32, 16)
            .with_seeds(91, 92),
    );
    let base_market = ws.scenario_market();
    let base_snap = ws
        .evaluate_market(&base_market)
        .expect("base snapshot evaluation");
    let grad = base_snap.gradient();
    let hess = base_snap.hessian();
    let n = base_snap.layout().total_factors;
    assert_eq!(grad.len(), n);
    assert_eq!(hess.len(), n);

    // 1. Verify Hessian symmetry everywhere.
    for (i, row) in hess.iter().enumerate() {
        assert_eq!(row.len(), n);
        for (j, &hij) in row.iter().enumerate() {
            let hji = hess[j][i];
            let tol = 1e-10 * (1.0 + hij.abs().max(hji.abs()));
            assert!(
                (hij - hji).abs() <= tol,
                "asymmetric Hessian at ({i}, {j}): {hij} vs {hji}"
            );
        }
    }

    // Helper evaluating pure portfolio NPV via a scratch DAG to keep FD fast and exact.
    let trades = ws.trades().to_vec();
    let mut fd_dag = MultiCurvePortfolioDag::new();
    let mut eval_npv = |mkt: &MultiCurveMarketSnapshot| -> f64 {
        fd_dag
            .evaluate_portfolio(&trades, mkt)
            .expect("FD market evaluation")
            .total_npv
    };
    let v0 = eval_npv(&base_market);
    assert!((v0 - base_snap.value()).abs() <= 1e-8 * (1.0 + v0.abs()));

    // 2. Check EVERY first-order quote delta against central finite differences.
    for (i, &g_i) in grad.iter().enumerate() {
        let h = factor_fd_step(&base_market, i);
        let vp = eval_npv(&bump_factor(&base_market, i, h));
        let vm = eval_npv(&bump_factor(&base_market, i, -h));
        let fd_grad = (vp - vm) / (2.0 * h);
        let tol = 1e-5 * (1.0 + fd_grad.abs().max(g_i.abs()));
        assert!(
            (g_i - fd_grad).abs() <= tol,
            "gradient mismatch for factor {i} ({}): jet={:.8e} vs fd={:.8e}",
            base_snap.factor_labels()[i],
            g_i,
            fd_grad
        );
    }

    // 3. Check key diagonal gammas and cross-currency / IR-FX / vanna-volga off-diagonal Hessians.
    let layout = base_snap.layout();
    let usd_ois_2y = layout.curve_quote_index(0, 1);
    let eur_ois_2y = layout.curve_quote_index(1, 1);
    let xccy_2y = layout.curve_quote_index(1, 5);
    let fx_spot = layout.fx_spot_index(0);
    let eq_spot = layout.eq_spot_index(0);
    let usd_lgm = layout.ir_lgm_alpha_index(0);
    let fx_vol = layout.fx_vol_index(0);

    let pairs = [
        (usd_ois_2y, usd_ois_2y),
        (eur_ois_2y, xccy_2y),
        (usd_ois_2y, fx_spot),
        (xccy_2y, fx_spot),
        (fx_spot, fx_spot),
        (fx_spot, fx_vol),
        (usd_ois_2y, fx_vol),
        (usd_lgm, fx_vol),
        (eq_spot, fx_spot),
    ];

    for (i, j) in pairs {
        let hi = factor_fd_step(&base_market, i) * 2.0;
        let hj = factor_fd_step(&base_market, j) * 2.0;
        let fd_hij = if i == j {
            let vp = eval_npv(&bump_factor(&base_market, i, hi));
            let vm = eval_npv(&bump_factor(&base_market, i, -hi));
            (vp - 2.0 * v0 + vm) / (hi * hi)
        } else {
            let m_pp = bump_factor(&bump_factor(&base_market, i, hi), j, hj);
            let m_pm = bump_factor(&bump_factor(&base_market, i, hi), j, -hj);
            let m_mp = bump_factor(&bump_factor(&base_market, i, -hi), j, hj);
            let m_mm = bump_factor(&bump_factor(&base_market, i, -hi), j, -hj);
            (eval_npv(&m_pp) - eval_npv(&m_pm) - eval_npv(&m_mp) + eval_npv(&m_mm))
                / (4.0 * hi * hj)
        };
        let jet_hij = hess[i][j];
        let tol = 2e-3 * (1.0 + fd_hij.abs().max(jet_hij.abs()));
        assert!(
            (jet_hij - fd_hij).abs() <= tol,
            "Hessian mismatch for ({}, {}): jet={:.8e} vs fd={:.8e}",
            base_snap.factor_labels()[i],
            base_snap.factor_labels()[j],
            jet_hij,
            fd_hij
        );
    }

    // Confirm genuine non-zero cross-currency & FX-vanna curvature!
    assert!(hess[xccy_2y][fx_spot].abs() > 1e3);
    assert!(hess[fx_spot][fx_vol].abs() > 1e3);
}

#[test]
fn render_frame_supports_plain_and_ansi_modes_across_scenarios() {
    let mut ws = CrossAssetXvaWorkstation::new().with_cube_config(
        CamAmcCubeConfig::default()
            .with_paths(48, 24)
            .with_seeds(55, 56),
    );

    // Uncached workstation render_frame still produces a complete valid frame.
    let uncached_plain = ws.render_frame(true);
    assert!(!uncached_plain.contains('\x1b'));
    assert!(!uncached_plain.contains("NaN") && !uncached_plain.contains("inf"));
    assert!(uncached_plain.contains("CROSS-ASSET USD/EUR XVA & QUOTE JET"));

    let normal_snap = ws.evaluate().expect("normal evaluation");
    let plain = normal_snap.render_frame(true);
    let ansi = normal_snap.render_frame(false);

    assert_eq!(plain, ws.render_frame(true));
    assert_eq!(ansi, ws.render_frame(false));
    assert!(
        !plain.contains('\x1b'),
        "plain frame must contain no ANSI escapes"
    );
    assert!(
        ansi.contains("\x1b[38;2;"),
        "ANSI frame must contain 24-bit truecolor escapes"
    );
    assert_eq!(
        strip_ansi(&ansi),
        plain,
        "ANSI and plain layouts must match structurally"
    );
    assert!(!plain.contains("NaN") && !plain.contains("inf"));

    for expected in [
        "CROSS-ASSET USD/EUR XVA & QUOTE JET",
        "BRAILLE CANVAS: EPE(+) / ENE(-) ENVELOPE",
        "MULTI-CURRENCY QUOTE-DELTA LADDER",
        "EXACT DUAL2 CROSS-GAMMA & CONVEXITY LADDER",
        "NORMAL",
        "CVA:",
        "DVA:",
        "FCA:",
        "FBA:",
        "ColVA:",
        "EUR/USD FX Spot",
    ] {
        assert!(
            plain.contains(expected),
            "missing `{expected}` in rendered frame:\n{plain}"
        );
    }
    assert!(
        plain
            .chars()
            .any(|c| ('\u{2801}'..='\u{28ff}').contains(&c)),
        "frame must contain active Braille plot dots"
    );

    ws.set_scenario(ScenarioKind::RatesPlus50Bp);
    let stressed_snap = ws.evaluate().expect("stressed evaluation");
    let stressed_plain = stressed_snap.render_frame(true);
    assert!(stressed_plain.contains("RATES +50BP"));
    assert_ne!(plain, stressed_plain);

    // Every frame row must stay uniformly box-aligned.
    let line_widths: Vec<usize> = plain.lines().map(|line| line.chars().count()).collect();
    assert!(line_widths.len() > 15);
    assert!(
        line_widths.iter().all(|&w| w == line_widths[0]),
        "misaligned frame row widths: {line_widths:?}\n{plain}"
    );
}

#[test]
fn uncollateralized_csa_and_malformed_market_guards() {
    let mut ws = CrossAssetXvaWorkstation::new()
        .with_csa(None)
        .with_cube_config(
            CamAmcCubeConfig::default()
                .with_paths(32, 16)
                .with_seeds(111, 112),
        );
    let snap = ws.evaluate().expect("uncollateralized evaluation");
    assert_eq!(snap.colva(), 0.0);
    for (a, b) in snap.epe().iter().zip(snap.gross_epe()) {
        assert!((a - b).abs() <= 1e-10 * (1.0 + a.abs()));
    }
    for (a, b) in snap.ene().iter().zip(snap.gross_ene()) {
        assert!((a - b).abs() <= 1e-10 * (1.0 + a.abs()));
    }

    let mut bad_market = ws.scenario_market();
    bad_market.fx_spots.clear();
    assert!(ws.evaluate_market(&bad_market).is_err());

    let mut bad_quote = ws.scenario_market();
    bad_quote.curve_groups[0].quotes[0] = f64::NAN;
    assert!(ws.evaluate_market(&bad_quote).is_err());

    // Shifting risk-factor block counts while preserving total_factors == 19 must be rejected.
    let mut shifted_layout = ws.scenario_market();
    shifted_layout.fx_spots.push(1.25);
    shifted_layout.correlations.pop();
    assert_eq!(shifted_layout.risk_factor_layout().total_factors, 19);
    assert!(ws.evaluate_market(&shifted_layout).is_err());

    // NumeraireDeflatedDomestic mode must produce identical undiscounted bilateral XVA & gross EPE/ENE.
    let mut ws_deflated = CrossAssetXvaWorkstation::new()
        .with_csa(None)
        .with_cube_config(
            CamAmcCubeConfig::default()
                .with_paths(32, 16)
                .with_seeds(111, 112)
                .with_value_mode(ql_xva::CamCubeValueMode::NumeraireDeflatedDomestic),
        );
    let snap_deflated = ws_deflated.evaluate().expect("deflated cube evaluation");
    assert!((snap_deflated.cva() - snap.cva()).abs() <= 1e-12 * (1.0 + snap.cva().abs()));
    assert!((snap_deflated.dva() - snap.dva()).abs() <= 1e-12 * (1.0 + snap.dva().abs()));
    for (a, b) in snap_deflated.gross_epe().iter().zip(snap.gross_epe()) {
        assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()));
    }
}

#[test]
fn quote_order_tracks_market_instruments_on_both_hessian_axes() {
    let mut ws = CrossAssetXvaWorkstation::new()
        .with_cube_config(CamAmcCubeConfig::default().with_paths(32, 16));
    let base = ws.evaluate().unwrap();
    let mut reordered = ws.scenario_market();
    let mut order: Vec<_> = (0..base.gradient().len()).collect();
    for (group, a, b) in [(0, 0, 1), (0, 1, 2), (1, 1, 4)] {
        let g = &mut reordered.curve_groups[group];
        g.instruments.swap(a, b);
        g.quotes.swap(a, b);
        let offset = base.layout().group_quote_offsets[group];
        order.swap(offset + a, offset + b);
    }
    let snap = ws.evaluate_market(&reordered).unwrap();
    assert!((snap.value() - base.value()).abs() < 1e-8);
    for (i, &oi) in order.iter().enumerate() {
        assert_eq!(snap.factor_labels()[i], base.factor_labels()[oi]);
        assert!((snap.gradient()[i] - base.gradient()[oi]).abs() < 1e-7);
        for (j, &oj) in order.iter().enumerate() {
            assert!((snap.hessian()[i][j] - base.hessian()[oi][oj]).abs() < 1e-6);
        }
    }
    assert_eq!(ws.snapshot(), Some(&base));
    assert_eq!(ws.evaluate().unwrap().portfolio_jet(), base.portfolio_jet());
}

#[test]
fn quote_scales_and_cam_all_in_follow_their_own_market_and_book() {
    let mut ws = CrossAssetXvaWorkstation::new()
        .with_cube_config(CamAmcCubeConfig::default().with_paths(32, 16));
    let mut market = ws.scenario_market();
    market.fx_spots[0] = 1.24;
    let quote = ws.evaluate_market(&market).unwrap();
    let fx = quote.layout().fx_spot_index(0);
    assert_eq!(quote.factor_scales()[fx], market.fx_spots[0] * 0.01);
    let bump = market.fx_spots[0] * 0.01;
    let pv = |sign: f64| {
        MultiCurvePortfolioDag::new()
            .evaluate_portfolio(ws.trades(), &bump_factor(&market, fx, sign * bump * 1e-4))
            .unwrap()
            .total_npv
    };
    let d1 = (pv(1.) - pv(-1.)) / (2e-4);
    assert!((quote.gradient()[fx] * quote.factor_scales()[fx] - d1).abs() < 1e-5);
    assert_eq!(quote.all_in_value(), quote.value() - quote.total_xva());
    let cam = quote.cam_t0_netting_set_value() - quote.numeraire_xva().total_xva;
    assert!(
        quote
            .render_frame(true)
            .lines()
            .any(|line| line.contains("CAM All-In") && line.contains(&format!("{cam:.2}")))
    );
    market.eq_spots[0] *= 0.83;
    let other = ws.evaluate_market(&market).unwrap();
    assert_ne!(other.value(), quote.value());
    assert_eq!(
        other.cam_t0_netting_set_value(),
        quote.cam_t0_netting_set_value()
    );
    assert_eq!(other.numeraire_xva(), quote.numeraire_xva());
}

#[test]
fn quotes_after_failed_layout_and_joint_changes_match_uncached_repricing() {
    let make = || {
        CrossAssetXvaWorkstation::new()
            .with_cube_config(CamAmcCubeConfig::default().with_paths(32, 16))
    };
    let mut ws = make();
    let base = ws.evaluate().unwrap();
    let mut market = ws.scenario_market();
    let mut bad = market.clone();
    bad.curve_groups[0].quotes[0] += 0.003;
    bad.eq_spots.push(50.0);
    bad.eq_vols.push(0.1);
    assert!(ws.evaluate_market(&bad).is_err());
    let restored = ws.evaluate().unwrap();
    assert_eq!(
        (
            restored.dag_curve_groups_rebuilt(),
            restored.dag_trades_recomputed()
        ),
        (0, 0)
    );
    assert_eq!(restored.portfolio_jet(), base.portfolio_jet());
    market.ir_lgm_reversions[0] += 0.017;
    let single = ws.evaluate_market(&market).unwrap();
    assert_ne!(single.value(), base.value());
    assert_ne!(
        single.cam_t0_netting_set_value(),
        base.cam_t0_netting_set_value()
    );
    market.curve_groups[1].quotes[4] -= 0.0007;
    market.fx_vols[0] *= 1.1;
    market.eq_vols[0] *= 1.05;
    let actual = ws.evaluate_market(&market).unwrap();
    let fresh = make().evaluate_market(&market).unwrap();
    assert_eq!(actual.portfolio_jet(), fresh.portfolio_jet());
    assert_eq!(
        actual.cam_t0_netting_set_value(),
        fresh.cam_t0_netting_set_value()
    );
    assert_eq!(actual.bilateral_xva(), fresh.bilateral_xva());
    assert_eq!(actual.numeraire_xva(), fresh.numeraire_xva());
}
