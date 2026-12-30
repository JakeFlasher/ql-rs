use ql_portfolio::MultiCurveMarketSnapshot;
use ql_terminal::prelude::{
    CirppCdsValuation, CrossAssetDimTarfDesk, CrossAssetDimTarfError, CrossAssetDimTarfSnapshot,
    CrossAssetStructuredQuotes, DimWwrCreditMigrationSummary, HistoricalParStressSummary,
    JyCirppCamSummary, KlsSabrSurfaceSummary,
};
use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};

#[test]
fn prelude_and_tab_152_exports_and_tab_count() {
    assert_eq!(TabId::TAB_COUNT, 155);
    assert_eq!(TabId::ALL.len(), 155);
    assert_eq!(TabId::ALL[151], TabId::CrossAssetJyCirppKlsDimTarfDesk);
    assert_eq!(
        TabId::CrossAssetJyCirppKlsDimTarfDesk.label(),
        "152 JY-CIRpp-CAM / KLS-SABR-CM / Reg-DIM-WWR-XVA / Par-Stress / APO-TARF / Index-CDS-FEP"
    );

    let _ = std::any::type_name::<CrossAssetDimTarfDesk>();
    let _ = std::any::type_name::<CrossAssetDimTarfSnapshot>();
    let _ = std::any::type_name::<CrossAssetDimTarfError>();
    let _ = std::any::type_name::<JyCirppCamSummary>();
    let _ = std::any::type_name::<KlsSabrSurfaceSummary>();
    let _ = std::any::type_name::<DimWwrCreditMigrationSummary>();
    let _ = std::any::type_name::<HistoricalParStressSummary>();
    let _ = std::any::type_name::<CrossAssetStructuredQuotes>();
    let _ = std::any::type_name::<CirppCdsValuation<f64>>();
}

#[test]
fn all_scenarios_evaluate_and_satisfy_financial_invariants() {
    let mut desk = CrossAssetDimTarfDesk::new();
    let scenarios = [
        ScenarioKind::Normal,
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
        ScenarioKind::CurveInversion,
    ];

    let mut snaps = Vec::with_capacity(scenarios.len());
    for scenario in scenarios {
        desk.set_scenario(scenario);
        assert!(desk.snapshot().is_none());
        let snap = desk
            .evaluate()
            .expect("CrossAssetDimTarfDesk evaluation should succeed");
        snap.validate()
            .expect("CrossAssetDimTarfSnapshot invariants must hold");
        assert_eq!(snap.ref_date().ymd(), (2026, 2, 2));
        assert_eq!(snap.scenario(), scenario);

        // 1. JY 2F Inflation, Shifted CIR++ Credit & Projected CAM
        let jc = snap.jy_cirpp_cam();
        assert!(jc.cirpp_feller_satisfied);
        assert!(jc.cirpp_survival_fit_error < 1e-12);
        assert!(jc.cirpp_cds_option_payer_fep >= jc.cirpp_cds_option_payer_ko);
        assert!(jc.projected_cam_state_dim < jc.full_cam_state_dim);
        assert!(
            jc.projection_cov_max_diff < 1e-12,
            "projected CAM covariance mismatch: {}",
            jc.projection_cov_max_diff
        );

        // 2. KLS Shifted-SABR PDE Density & Carr-Madan Arbitrage-Free Surface
        let ks = snap.kls_sabr_surface();
        assert!((ks.total_probability_1y - 1.0).abs() < 1e-10);
        assert!(ks.martingale_error_1y < 1e-10);
        assert!(ks.surface_arbitrage_free);
        assert!(!ks.has_calendar_arbitrage);
        assert!(ks.atm_shifted_black_vol_1y > 0.0);
        assert!(ks.atm_bachelier_vol_1y > 0.0);

        // 3. Regression vs Delta-Gamma DIM MVA, WWR Dynamic Credit XVA & Migration
        let dm = snap.dim_wwr_migration();
        assert!(dm.regression_mva > 0.0);
        assert!(dm.delta_gamma_mva > 0.0);
        assert!(dm.dim_adjusted_peak_epe < dm.unadjusted_peak_epe);
        assert!(dm.wwr_xva.cva > dm.wwr_xva.independent_cva);
        assert!(dm.wwr_xva.cva_wwr_uplift > 0.0);
        assert!(dm.credit_migration.credit_es >= dm.credit_migration.credit_var);

        // 4. Historical EWMA Simulation & Par-Stress Conversion
        let hp = snap.historical_par_stress();
        assert_eq!(hp.historical_report.scenarios.len(), 12);
        assert!(hp.historical_report.hs_es >= hp.historical_report.hs_var);
        assert!(hp.ir_exact_max_par_error < 1e-12);
        assert!(hp.credit_exact_max_par_error < 1e-12);
        assert!(hp.ir_exact_max_par_error <= hp.ir_linearized_max_par_error + 1e-14);
        assert!(hp.credit_exact_max_par_error <= hp.credit_linearized_max_par_error + 1e-14);

        // 5. Structured Quotes: APO/Swaption, Accumulator/TARF, Index CDS FEP, AvgOIS/BMA
        let sq = snap.structured_quotes();
        assert!(sq.commodity_apo.npv > 0.0);
        assert!(sq.commodity_swaption.npv > 0.0);
        assert!(
            sq.commodity_swaption_jam_gh_diff < 1e-9 * (1.0 + sq.commodity_swaption.npv),
            "Jamshidian vs GH mismatch: {}",
            sq.commodity_swaption_jam_gh_diff
        );
        assert!(sq.accumulator_grid_npv.is_finite());
        assert!(sq.tarf_grid_npv.is_finite());
        assert!(sq.index_cds_basis_multiplier > 1.0);
        assert!(sq.index_cds_option.npv > 0.0);
        assert!(sq.index_cds_option.fep_pv > 0.0);
        assert_eq!(sq.index_cds_decomposition.constituents.len(), 5);
        assert!(
            sq.index_cds_decomposition.cs01_conservation_error
                < 1e-10 * (1.0 + sq.index_cds_decomposition.total_index_cs01.abs())
        );
        assert!(sq.average_ois.fair_fixed_rate.expect("AvgOIS fair rate") > 0.0);
        let bma_ratio = sq
            .fixed_bma_swap
            .implied_bma_ratio
            .expect("implied BMA ratio");
        assert!(
            (bma_ratio - 0.72).abs() < 0.05,
            "unexpected implied BMA ratio: {bma_ratio}"
        );

        snaps.push(snap);
    }

    let normal = &snaps[0];
    let rates_up = &snaps[1];
    let eq_crash = &snaps[2];
    let credit_wide = &snaps[3];
    let stagflation = &snaps[4];

    // Economic comparative statics across scenarios:
    // 1. Stagflation raises JY 2Y ZCIIS fair rate and commodity APO/Swaption values.
    assert!(
        stagflation.jy_cirpp_cam().zciis_fair_rate_2y
            > normal.jy_cirpp_cam().zciis_fair_rate_2y + 0.01
    );
    assert!(
        stagflation.structured_quotes().commodity_apo.npv
            > normal.structured_quotes().commodity_apo.npv
    );
    assert!(
        stagflation.structured_quotes().commodity_swaption.npv
            > normal.structured_quotes().commodity_swaption.npv
    );

    // 2. Credit widening raises CIR++ CDS fair spread & option, WWR CVA, migration VaR, and Index CDS FEP.
    assert!(
        credit_wide.jy_cirpp_cam().cirpp_cds.fair_spread
            > normal.jy_cirpp_cam().cirpp_cds.fair_spread
    );
    assert!(
        credit_wide.jy_cirpp_cam().cirpp_cds_option_payer_fep
            > normal.jy_cirpp_cam().cirpp_cds_option_payer_fep
    );
    assert!(credit_wide.dim_wwr_migration().wwr_xva.cva > normal.dim_wwr_migration().wwr_xva.cva);
    assert!(
        credit_wide.dim_wwr_migration().wwr_xva.cva_wwr_uplift
            > normal.dim_wwr_migration().wwr_xva.cva_wwr_uplift
    );
    assert!(
        credit_wide.dim_wwr_migration().credit_migration.credit_var
            > normal.dim_wwr_migration().credit_migration.credit_var
    );
    assert!(
        credit_wide.structured_quotes().index_cds_option.fep_pv
            > normal.structured_quotes().index_cds_option.fep_pv
    );

    // 3. Equity crash lowers long Accumulator & TARF grid NPVs and raises KLS SABR ATM vol.
    assert!(
        eq_crash.structured_quotes().accumulator_grid_npv
            < normal.structured_quotes().accumulator_grid_npv
    );
    assert!(eq_crash.structured_quotes().tarf_grid_npv < normal.structured_quotes().tarf_grid_npv);
    assert!(
        eq_crash.kls_sabr_surface().atm_shifted_black_vol_1y
            > normal.kls_sabr_surface().atm_shifted_black_vol_1y
    );

    // 4. Rates +50bp raises Average OIS and Fixed BMA par rates.
    assert!(
        rates_up
            .structured_quotes()
            .average_ois
            .fair_fixed_rate
            .unwrap()
            > normal
                .structured_quotes()
                .average_ois
                .fair_fixed_rate
                .unwrap()
    );
    assert!(
        rates_up
            .structured_quotes()
            .fixed_bma_swap
            .fair_fixed_rate
            .unwrap()
            > normal
                .structured_quotes()
                .fixed_bma_swap
                .fair_fixed_rate
                .unwrap()
    );
}

#[test]
fn render_frame_is_deterministic_plain_ascii_and_box_aligned() {
    let mut desk = CrossAssetDimTarfDesk::new();

    let uncached = desk
        .render_frame()
        .expect("uncached render_frame should succeed");
    let snap = desk.evaluate().expect("evaluate should succeed");
    let cached = desk
        .render_frame()
        .expect("cached render_frame should succeed");
    let snap_frame = snap
        .render_frame()
        .expect("snapshot render_frame should succeed");

    assert_eq!(uncached, cached);
    assert_eq!(cached, snap_frame);
    assert!(cached.is_ascii(), "frame must be strictly plain ASCII");
    assert!(!cached.contains('\x1b'));
    assert!(!cached.contains("NaN") && !cached.contains("inf"));

    for token in [
        "CROSS-ASSET JY/CIR++ / KLS-SABR / DIM-WWR / PAR-STRESS / TARF DESK",
        "2026-02-02",
        "SCENARIO: NORMAL",
        "[1] JY 2F INFLATION / SHIFTED CIR++ CREDIT / PROJECTED CROSS-ASSET MODEL",
        "[2] KLS SHIFTED-SABR PDE DENSITY & CARR-MADAN SURFACE ARBITRAGE CHECK",
        "[3] REGRESSION vs DELTA-GAMMA DIM MVA / WWR DYNAMIC CREDIT XVA / MIGRATION",
        "[4] HISTORICAL EWMA SCENARIOS & PAR-STRESS CONVERSION (EXACT vs LINEARIZED)",
        "[5] LIVE STRUCTURED QUOTES (APO / SWPN / ACC / TARF / INDEX-CDS-FEP / OIS-BMA)",
        "ARB-FREE",
        "Commodity APO/Sw",
        "Exotics Grid",
        "Idx CDS Opt FEP",
        "AvgOIS / BMA",
    ] {
        assert!(
            cached.contains(token),
            "missing `{token}` in rendered frame:\n{cached}"
        );
    }

    let widths: Vec<usize> = cached.lines().map(str::len).collect();
    assert!(widths.len() >= 24);
    assert!(
        widths.iter().all(|&w| w == widths[0]),
        "misaligned ASCII border widths: {widths:?}\n{cached}"
    );

    desk.set_scenario(ScenarioKind::StagflationPlus150Bp);
    let stressed = desk.render_frame().expect("stressed render_frame");
    assert!(stressed.contains("SCENARIO: STAGFLATION +150BP"));
    assert_ne!(cached, stressed);
    for frame in [&cached, &stressed] {
        let mig_line = frame
            .lines()
            .find(|l| l.contains("Credit Migration"))
            .expect("Credit Migration row");
        assert!(
            mig_line.contains("Def:") && mig_line.trim_end_matches([' ', '|']).ends_with('%'),
            "Credit Migration row truncated: {mig_line}"
        );
        let cds_line = frame
            .lines()
            .find(|l| l.contains("Idx CDS Opt FEP"))
            .expect("Idx CDS Opt FEP row");
        assert!(
            cds_line.contains("Err:")
                && cds_line
                    .trim_end_matches([' ', '|'])
                    .chars()
                    .last()
                    .is_some_and(|c| c.is_ascii_digit()),
            "Idx CDS Opt FEP row truncated: {cds_line}"
        );
    }
}

#[test]
fn desk_workstation_tab_152_live_metric_reacts_smoothly_and_invalid_inputs_return_err() {
    let mut ws = DeskWorkstation::new();
    let scenarios = [
        ScenarioKind::Normal,
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
        ScenarioKind::CurveInversion,
    ];
    let mut values = Vec::with_capacity(scenarios.len());
    for scenario in scenarios {
        ws.set_scenario(scenario);
        let frame = ws.step_tick();
        let val = frame
            .tab_live_metric(TabId::CrossAssetJyCirppKlsDimTarfDesk)
            .expect("Tab 152 metric must be populated");
        assert!(
            val.is_finite(),
            "Tab 152 live metric must be finite in {scenario:?}"
        );
        values.push(val);
    }
    for i in 0..values.len() {
        for j in (i + 1)..values.len() {
            assert!(
                (values[i] - values[j]).abs() > 1e-9,
                "Tab 152 live metric did not react between {:?} ({}) and {:?} ({})",
                scenarios[i],
                values[i],
                scenarios[j],
                values[j]
            );
        }
    }

    // Malformed market inputs must return Err cleanly without panicking.
    let mut desk = CrossAssetDimTarfDesk::new();
    let base: MultiCurveMarketSnapshot = desk.scenario_market();

    let mut bad_fx = base.clone();
    bad_fx.fx_spots.clear();
    assert!(desk.evaluate_market(&bad_fx).is_err());

    let mut nan_quote = base.clone();
    nan_quote.curve_groups[0].quotes[0] = f64::NAN;
    assert!(desk.evaluate_market(&nan_quote).is_err());

    let mut neg_vol = base.clone();
    neg_vol.eq_vols[0] = -0.10;
    assert!(desk.evaluate_market(&neg_vol).is_err());

    let mut bad_corr = base;
    bad_corr.correlations[0] = 1.25;
    assert!(desk.evaluate_market(&bad_corr).is_err());
}

#[test]
fn dim_uncached_frame_rejects_bad_layout_before_pricing() {
    let mut desk = CrossAssetDimTarfDesk::new();
    desk.base_market_mut().eq_spots.push(50.0);
    desk.base_market_mut().eq_vols.push(0.1);
    assert_eq!(
        desk.render_frame().unwrap_err(),
        desk.evaluate().unwrap_err()
    );
}

#[test]
fn dim_kls_skew_uses_twenty_five_basis_points_each_side() {
    use ql_terminal::prelude::{KlsSabrGridConfig, KlsSabrParams, KlsSabrPdeDensity};
    let snap = CrossAssetDimTarfDesk::new().evaluate().unwrap();
    let k = snap.kls_sabr_surface();
    let f = k.forward_1y;
    let pde = KlsSabrPdeDensity::try_new(
        KlsSabrParams {
            forward: f,
            expiry: 1.,
            alpha: 0.24 * (f + 0.02).sqrt(),
            beta: 0.5,
            rho: -0.25,
            nu: 0.45,
            shift: 0.02,
        },
        KlsSabrGridConfig {
            z_steps: 56,
            t_steps: 18,
            n_std_dev: 5.,
        },
    )
    .unwrap();
    let skew = pde.implied_shifted_black_vol(f - 25e-4).unwrap()
        - pde.implied_shifted_black_vol(f + 25e-4).unwrap();
    assert!((skew - k.skew_25bp_1y).abs() < 1e-13);
}

#[test]
fn projected_cam_uses_the_supplied_correlation_and_rejects_indefinite_input() {
    let mut desk = CrossAssetDimTarfDesk::new();
    let mut m = desk.scenario_market();
    let mut trace = |rho| {
        m.correlations = vec![0.0, rho, 0.0];
        desk.evaluate_market(&m)
            .unwrap()
            .jy_cirpp_cam()
            .projected_step_cov_trace
    };
    // Linear Gaussian loadings make this variance affine in the Brownian correlation.
    let center = trace(0.0);
    let slope = trace(0.5) - trace(-0.5);
    assert!(slope.abs() > 1e-9);
    for rho in [0.75, -0.75] {
        assert!((trace(rho) - center - rho * slope).abs() < 1e-14);
    }
    m.correlations = vec![0.0, 0.99, 0.0];
    assert!(desk.evaluate_market(&m).is_err());
}

#[test]
fn live_usd_tenors_follow_each_books_cashflows_and_preserve_the_fixed_layout() {
    use ql_terminal::{
        CamImpliedSimmMtmDesk, cam_implied_simm_mtm_desk_live_metric as cam,
        cross_asset_jy_cirpp_kls_dim_tarf_desk_live_metric as dim,
    };
    let market = DeskWorkstation::new().base_market;
    let base = (dim(&market, 0.), cam(&market, 0.));
    assert!(base.0 > 0. && base.1 > 0.);
    for i in 0..6 {
        let mut bumped = market.clone();
        if i < 3 {
            bumped.ois_quotes[i] += 0.003;
        } else {
            bumped.fwd_quotes[i - 3] += 0.003;
        }
        let (dv, cv) = (dim(&bumped, 0.), cam(&bumped, 0.));
        assert!(dv > 0. && cv > 0.);
        assert!((cv - base.1).abs() > 1e-8, "CAM pillar {i}");
        if i == 5 {
            // The DIM book's sole 3M-forward swap ends after 18 months.
            assert!((dv - base.0).abs() < 1e-9);
        } else {
            assert!((dv - base.0).abs() > 1e-8, "DIM pillar {i}");
        }
    }
    for m in [
        CrossAssetDimTarfDesk::new().scenario_market(),
        CamImpliedSimmMtmDesk::new().scenario_market(),
    ] {
        assert_eq!(m.curve_groups[0].quotes, [0.0445, 0.043, 0.047, 0.0455]);
        assert_eq!(m.curve_groups[1].quotes, [0.0285, 0.0275]);
    }
}

#[test]
fn stressed_tab_marks_match_uncached_repricing_after_combined_edits() {
    use ql_terminal::{
        cam_implied_simm_mtm_desk_live_metric as cam,
        cross_asset_jy_cirpp_kls_dim_tarf_desk_live_metric as dim,
    };
    let mut ws = DeskWorkstation::new();
    ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let initial = ws.step_tick();
    ws.base_market.ois_quotes[2] += 0.001;
    ws.base_market.fwd_quotes[2] += 0.002;
    ws.base_market.eq_spot += 3.;
    ws.base_market.inflation_quotes[0].1 -= 0.001;
    for _ in 0..2 {
        let frame = ws.step_tick();
        for (tab, fresh) in [
            (
                TabId::CrossAssetJyCirppKlsDimTarfDesk,
                dim(frame.market(), 0.01),
            ),
            (
                TabId::CamImpliedDynamicSimmMtmXccyLgmCallableDesk,
                cam(frame.market(), 0.01),
            ),
        ] {
            assert!(fresh > 0.);
            assert_ne!(initial.tab_live_metric(tab), Some(fresh));
            assert_eq!(frame.tab_live_metric(tab), Some(fresh));
        }
    }
}

#[test]
fn unavailable_cds_option_does_not_publish_a_zero_mark() {
    let mut ws = DeskWorkstation::new();
    ws.base_market.ois_quotes[..2].fill(0.09);
    ws.base_market.fwd_quotes[..2].fill(0.0925);
    let frame = ws.step_tick();
    let tab = TabId::CrossAssetJyCirppKlsDimTarfDesk;
    assert_eq!(frame.tab_live_metric(tab), None);
    assert!(
        ws.render_dashboard(&frame, false)
            .contains(&format!("{}: n/a", tab.label()))
    );

    // In the two-pillar fixture invert the first segment far enough for
    // negative Jamshidian weights. The checked path still reports the cause.
    let mut desk = CrossAssetDimTarfDesk::new();
    let base = desk.evaluate().unwrap();
    let mut m = desk.scenario_market();
    m.curve_groups[0].quotes[..2].copy_from_slice(&[0.10, 0.02]);
    let err = desk.evaluate_market(&m).unwrap_err();
    assert!(err.message().contains("Jamshidian weights"));
    assert_eq!(desk.snapshot(), Some(&base));
    assert_eq!(desk.evaluate().unwrap(), base);
}

#[test]
fn cirpp_option_quote_excludes_front_end_protection_and_uses_risky_annuity() {
    use ql_terminal::prelude::{MultiCurvePortfolioDag, YieldTermStructure, black76_undiscounted};
    let mut desk = CrossAssetDimTarfDesk::new();
    let mut dag = MultiCurvePortfolioDag::new();
    dag.evaluate_portfolio(desk.trades(), &desk.scenario_market())
        .unwrap();
    let df = dag.cached_curve_group(0).unwrap().system.curves[0].discount_factor(1.);
    let snap = desk.evaluate().unwrap();
    let c = snap.jy_cirpp_cam();
    let annuity = 1e6 * c.cirpp_cds.risky_pv01;
    let ko = annuity
        * black76_undiscounted(
            c.cirpp_cds.fair_spread,
            0.0125,
            c.cirpp_cds_implied_vol,
            1.,
            true,
        );
    let fep = 1e6 * 0.60 * df * (1. - (-0.02_f64 * 1.03).exp());
    assert!((ko - c.cirpp_cds_option_payer_ko).abs() < 1e-8);
    assert!((ko + fep - c.cirpp_cds_option_payer_fep).abs() < 1e-8);
}
