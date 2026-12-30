use ql_terminal::prelude::{PortfolioTrade, YieldTermStructure};
use ql_terminal::{
    ChartMode, ConvertibleDeskSnapshot, DeskWorkstation, ScenarioKind, TabId, WorkstationFrameData,
};
use std::sync::Arc;
use std::time::Instant;

fn panel(desk: &DeskWorkstation, face: f64, dirty: f64) -> ConvertibleDeskSnapshot {
    ConvertibleDeskSnapshot::new(
        desk.base_market.ref_date,
        desk.scenario,
        "TF",
        "bump",
        ccb::Currency::Cny,
        100.,
        face,
        dirty,
        1.,
        0.,
    )
}

#[test]
fn fallback_keeps_the_same_book_even_if_the_public_dag_changes() {
    let mut desk = DeskWorkstation::new();
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let prior = desk.step_tick();
    let marks = |frame: &WorkstationFrameData| {
        [
            "IRS 5Y PayFix",
            "Heston Call 1Y",
            "Autocall Note",
            "CONV-5Y-SHOUT",
            "SA-CCR EAD",
        ]
        .map(|label| {
            frame
                .blotter_rows
                .iter()
                .find(|r| r.0 == label)
                .map(|r| r.1)
        })
    };
    assert!(marks(&prior).iter().all(Option::is_some));
    let check = |frame: &WorkstationFrameData| {
        assert_eq!(frame.portfolio_warning, Some("Prior portfolio marks"));
        assert_eq!(frame.total_npv, prior.total_npv);
        assert_eq!(marks(frame), marks(&prior));
        assert_eq!(frame.eq_vega, prior.eq_vega);
        assert_eq!(frame.eq_delta, prior.eq_delta);
        assert_eq!(frame.ir_dv01_buckets, prior.ir_dv01_buckets);
        assert_eq!(frame.dag_recomputed_trades, 0);
        assert!(!frame.dag_curves_rebuilt);
    };

    // The convertible tree fails on both sets of curves at this volatility.
    desk.base_market.eq_vol = 1e-4;
    desk.dag.clear_all_caches();
    check(&desk.step_tick());
    desk.dag
        .try_evaluate_portfolio_typed(
            &[PortfolioTrade::IrsSwap {
                id: 0,
                notional: 1e9,
                fixed_rate: 0.25,
                maturity_years: 5,
            }],
            &desk.base_market,
        )
        .unwrap();
    check(&desk.step_tick());

    desk.base_market.eq_vol = prior.market().eq_vol;
    let repaired = desk.step_tick();
    assert_eq!(repaired.portfolio_warning, None);
    assert_eq!(marks(&repaired), marks(&prior));
    assert_eq!(repaired.total_npv, prior.total_npv);
}

#[test]
fn malformed_panels_cannot_replace_the_last_checked_snapshot() {
    let mut desk = DeskWorkstation::new();
    // Decimal clean and dirty quotes can differ by one rounding after subtraction.
    let mut quoted = panel(&desk, 100., 98.01);
    quoted.accrued_interest_per_100 = 0.02;
    quoted.clean_price_per_100 = 97.99;
    quoted.validate().unwrap();

    let valid = panel(&desk, 1e12, 100.);
    let zero_gross = panel(&desk, 0., 0.);
    desk.try_install_convertible_desk_snapshot(valid.clone())
        .unwrap();
    let mut mismatch = valid.clone();
    mismatch.total_cash_pv += 999_999.;
    let mut multiline = valid.clone();
    multiline.model.push_str("\nsecond");
    let mut escape = valid.clone();
    escape.governance_action = Some("\x1b[2J".to_owned());
    for bad in [zero_gross, mismatch, multiline, escape] {
        assert!(bad.validate().is_err(), "{bad:?}");
        assert!(desk.try_install_convertible_desk_snapshot(bad).is_err());
        assert_eq!(desk.convertible_desk_snapshot(), Some(&valid));
    }
}

#[test]
fn missing_marks_are_unavailable_in_every_panel() {
    let mut desk = DeskWorkstation::new();
    desk.npv_history.push(f64::NAN);
    let mut frame = desk.step_tick();
    frame.total_npv = f64::INFINITY;
    frame.fx_spot_delta = f64::NAN;
    frame.mva = f64::NAN;
    frame.ir_dv01_buckets.clear();
    frame.credit_cs01_buckets.clear();
    frame.blotter_rows.remove(0);
    for tab in [
        TabId::Market,
        TabId::Rates,
        TabId::Credit,
        TabId::Fx,
        TabId::Xva,
        TabId::Blotter,
    ] {
        assert_eq!(frame.tab_live_metric(tab), None, "{tab:?}");
    }
    frame.ir_dv01_buckets = vec![("1Y".into(), f64::INFINITY), ("2Y".into(), 5.)];
    frame.blotter_rows[0].1 = f64::NAN;
    let mut cb = panel(&desk, 1e6, 100.);
    cb.cds_quote_cs01_per_bp = Some(f64::NAN);
    frame.convertible_desk_snapshot = Some(cb.clone());
    let plain = desk.render_dashboard(&frame, false);
    let row = |label: &str| plain.lines().find(|line| line.contains(label)).unwrap();
    assert!(!plain.contains("NaN") && !plain.contains("inf"));
    assert!(row("Intraday PnL").contains("unavailable"));
    assert!(row("DAG DV01  1Y").contains("unavailable"));
    assert!(row("DAG DV01  2Y").contains("━━━━━━━━━━"));
    assert!(plain.contains("CDS Quote CS01/1bp: unavailable"));

    cb.model.push_str("\nsecond");
    frame.convertible_desk_snapshot = Some(cb);
    let malformed = desk.render_dashboard(&frame, false);
    assert!(malformed.contains("CB panel unavailable") && !malformed.contains("second"));
}

#[test]
fn stress_cache_refreshes_timing_and_releases_cleared_panels() {
    let mut desk = DeskWorkstation::new();
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let mut cb = panel(&desk, 1e6, 100.);
    let bindings = Arc::new(Vec::new());
    let saved = Arc::downgrade(&bindings);
    cb.netting_trade_bindings = Some(bindings);
    desk.try_install_convertible_desk_snapshot(cb).unwrap();

    let timed_tick = |desk: &mut DeskWorkstation| {
        let start = Instant::now();
        let frame = desk.step_tick();
        let micros = start.elapsed().as_secs_f64() * 1e6;
        assert!(frame.eval_micros > 0. && frame.eval_micros <= micros);
        let rendered = desk.render_dashboard(&frame, false);
        assert!(rendered.contains(&format!("Frame eval: {:>8.0} µs", frame.eval_micros)));
        assert_eq!(desk.render_dashboard(&frame, false), rendered);
        frame
    };
    let cold = timed_tick(&mut desk);
    desk.clear_convertible_snapshot();
    desk.set_chart_mode(ChartMode::RoughHestonAndFxSmiles);
    let refreshed = timed_tick(&mut desk);
    let cached = timed_tick(&mut desk);
    assert!(refreshed.convertible_desk_snapshot().is_none());
    assert!(cached.convertible_desk_snapshot().is_none());
    assert!(cold.convertible_desk_snapshot().is_some());
    drop(cold);
    assert!(saved.upgrade().is_none());
}

#[test]
fn allocation_tabs_include_risk_and_active_weight() {
    let mut desk = DeskWorkstation::new();
    for (scenario, other_bl_terms) in [
        (ScenarioKind::CreditWideningPlus100Bp, 226.55435257031894),
        (ScenarioKind::EquityCrashMinus15Pct, 167.03815549811546),
    ] {
        desk.set_scenario(scenario);
        let f = desk.step_tick();
        // Subtract the fixed contributions of the other products in each demo.
        let vol = f.tab_live_metric(TabId::JyInflationTbaBergomiNco).unwrap() - 2.5467700666086666;
        // Two-asset minimum variance for pairs (0,3) and (1,2), then their portfolios.
        let expected_vol = 0.007919275845037975;
        assert!((vol - expected_vol).abs() < 1e-9, "{vol}");
        let tilt = f
            .tab_live_metric(TabId::AswMf1fAndreasenHugeBessEp)
            .unwrap()
            - other_bl_terms;
        // Single relative view P = [1,-1], Pπ = -0.035, PΣP' = 0.11.
        let rate = desk.dag.cached_curve_system(f.market()).unwrap().curves[0].zero_rate(1.);
        let confidence = 0.65 + 0.1 * f.market().eq_vol;
        let expected_tilt = confidence * (0.03 + 0.1 * rate + 0.035) / (2.5 * 0.11);
        assert!(
            (tilt - expected_tilt).abs() < 1e-9,
            "{tilt} vs {expected_tilt}"
        );
    }
}

#[test]
fn a_missing_cpi_quote_uses_the_desk_default_before_the_stress() {
    let mut reference = DeskWorkstation::new();
    let mut desk = DeskWorkstation::new();
    let scenario = ScenarioKind::StagflationPlus150Bp;
    reference.set_scenario(scenario);
    desk.set_scenario(scenario);
    let explicit = reference.step_tick();

    let quotes = std::mem::take(&mut desk.base_market.inflation_quotes);
    let cold = desk.step_tick();
    assert!(desk.base_market.inflation_quotes.is_empty());
    desk.base_market.inflation_quotes = quotes;
    let restored = desk.step_tick();
    desk.base_market.inflation_quotes.clear();
    let warm = desk.step_tick();

    for (frame, adjusted) in [(&cold, true), (&restored, false), (&warm, true)] {
        assert_eq!(
            frame.portfolio_warning,
            adjusted.then_some("Market inputs adjusted")
        );
        assert_eq!(
            frame.market().inflation_quotes,
            explicit.market().inflation_quotes
        );
        assert_eq!(frame.market().inflation_quotes[0].1, 0.023 + 0.015);
        assert_eq!(frame.total_npv, explicit.total_npv);
        for tab in TabId::ALL {
            assert_eq!(
                frame.tab_live_metric(tab),
                explicit.tab_live_metric(tab),
                "{tab:?}"
            );
        }
    }
}
