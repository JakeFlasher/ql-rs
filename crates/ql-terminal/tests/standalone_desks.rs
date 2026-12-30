use ql_terminal::prelude::{Date, SotaCrossAssetDesk, Sprint5FrontierDesk};
use ql_terminal::{DeskKind, DeskWorkstation, ScenarioKind, render_desk_frame};

fn panel_number(frame: &str, name: &str) -> f64 {
    frame
        .lines()
        .find_map(|line| line.strip_prefix(name))
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

#[test]
fn sa_cva_applies_the_stress_once_to_the_scenario_quotes() {
    // One delta primitive, k * S * sigma². Equity IM and SA-CVA weights are 10% and 55%.
    for (scenario, sensitivity_scale, spot, variance) in [
        (ScenarioKind::Normal, 1., 100., 0.04),
        (ScenarioKind::RatesPlus50Bp, 1.15, 100., 0.04),
        (ScenarioKind::CurveInversion, 1.20, 100., 0.04),
        (ScenarioKind::EquityCrashMinus15Pct, 1.35, 85., 0.06),
        (ScenarioKind::CreditWideningPlus100Bp, 1.25, 100., 0.04),
        (ScenarioKind::StagflationPlus150Bp, 1.45, 100., 0.04),
    ] {
        let frame = render_desk_frame(DeskKind::SaCva, scenario, true).unwrap();
        let delta = sensitivity_scale * spot * variance;
        let im = panel_number(&frame, "initial_margin:");
        let capital = panel_number(&frame, "sa_cva_capital:");
        assert!((im - 0.1 * delta).abs() <= 5e-7, "{scenario:?} {im}");
        assert!(
            (capital - 0.55 * delta).abs() <= 5e-7,
            "{scenario:?} {capital}"
        );
    }
}

#[test]
fn checked_frontier_market_uses_the_callers_date_and_rejects_nonfinite_inputs() {
    let desk = Sprint5FrontierDesk::new();
    let mut market = DeskWorkstation::new().base_market;
    market.ref_date = Date::from_ymd(1970, 3, 5).unwrap();
    let snapshot = desk.evaluate_market(&market, 0.).unwrap();
    assert_eq!(snapshot.ref_date, market.ref_date);
    assert!(snapshot.render_frame().unwrap().contains("1970-03-05"));
    assert!(desk.evaluate_market(&market, f64::NAN).is_err());
    market.fwd_quotes[2] = f64::NAN;
    assert!(desk.evaluate_market(&market, 0.).is_err());
    market.fwd_quotes[2] = 0.027;
    market.eq_vol = f64::INFINITY;
    assert!(desk.evaluate_market(&market, 0.).is_err());
}

#[test]
fn frontier_frame_refreshes_the_public_components_and_checks_prices() {
    let mut s = Sprint5FrontierDesk::new().evaluate().unwrap();
    let expected = s.composite_live_metric + 2.;
    s.rates_inflation_sv.swpn_payer_pv += 20.;
    assert!((s.composite_live_metric() - expected).abs() < 1e-12);
    let frame = s.render_frame().unwrap();
    assert!(frame.contains(&format!("TAB #155 LIVE METRIC: {expected:>+12.4}")));
    assert!(frame.contains("mixed units"));
    assert!(frame.contains("Vega1%rel"));
    let bad: &[fn(&mut ql_terminal::Sprint5FrontierSnapshot)] = &[
        |s| s.credit_systemic.index_fair_spread_bp = -1.,
        |s| s.credit_systemic.mezz_fair_spread_bp = -1.,
        |s| s.dynamic_capital_kva.cva = -1.,
        |s| s.dynamic_capital_kva.kva = -1.,
        |s| s.mlqmc_levy.tclp_heston_call = -1.,
        |s| s.mlqmc_levy.sato_nig_put = -1.,
    ];
    for change in bad {
        let mut candidate = s.clone();
        change(&mut candidate);
        assert!(candidate.validate().is_err() && candidate.render_frame().is_err());
    }
    s.dynamic_capital_kva.total_xva = -2.;
    s.credit_systemic.equity_upfront = -0.02;
    s.validate().unwrap();
}

#[test]
fn cross_asset_frame_refreshes_the_public_components_and_flags_overflow() {
    let mut s = SotaCrossAssetDesk::new().evaluate().unwrap();
    let expected = s.composite_live_metric + 3.;
    s.cam_heston_sv.eq_quanto_call_1y += 3.;
    s.xva_csa_wwr_predeal.colva = -0.01;
    let frame = s.render_frame().unwrap();
    assert!(frame.contains(&format!("TAB #154 LIVE METRIC: {expected:>+12.4}")));
    assert!(frame.contains("mixed units"));
    s.ssrd_fmm_inflation.ssrd_oas_bps = 1e135;
    let large = s.render_frame().unwrap();
    let row = large
        .lines()
        .find(|line| line.contains("SSRD Bond & OAS"))
        .unwrap();
    assert!(row.contains("[truncated]") && !row.contains("999999999"));
    assert!(large.lines().all(|l| l.len() == 96));
    let mut invalid = s.clone();
    invalid.storage_swing_2f.storage_2f_extrinsic = invalid.storage_swing_2f.storage_2f_total + 1.;
    assert!(invalid.validate().is_err());
    s.xva_csa_wwr_predeal.kva_saccr = -0.01;
    assert!(s.validate().is_err() && s.render_frame().is_err());
}
