#![allow(dead_code, unused_macros, unused_imports)]

use ql_portfolio::{MarketSnapshot, QccpClearingFrtbContext, QccpClearingQuoteCoordinate};
use ql_terminal::{DeskWorkstation, ScenarioKind};
use ql_xva::{
    QccpAccountEad, QccpClientProtection, QccpDefaultFund, QccpRegulatoryProfile, QccpSpec,
    QccpSubAccountIdentity,
};

pub fn rates_plus_50bp_market(desk: &DeskWorkstation) -> MarketSnapshot {
    let mut market = desk.base_market.clone();
    market.ois_quotes.iter_mut().for_each(|x| *x += 0.005);
    market.fwd_quotes.iter_mut().for_each(|x| *x += 0.005);
    market
}

pub fn sample_qccp() -> QccpSpec<f64> {
    QccpSpec {
        profile: QccpRegulatoryProfile::BaselCre54,
        accounts: vec![
            QccpAccountEad {
                account_id: "house-a".into(),
                member_id: "cm-a".into(),
                identity: QccpSubAccountIdentity::House,
                ead: 30.0,
                client_protection: None,
            },
            QccpAccountEad {
                account_id: "client-prot-a".into(),
                member_id: "cm-a".into(),
                identity: QccpSubAccountIdentity::Client,
                ead: 45.0,
                client_protection: Some(QccpClientProtection::Protected),
            },
            QccpAccountEad {
                account_id: "client-unprot-b".into(),
                member_id: "cm-b".into(),
                identity: QccpSubAccountIdentity::Client,
                ead: 25.0,
                client_protection: Some(QccpClientProtection::Unprotected),
            },
        ],
        default_funds: vec![
            QccpDefaultFund {
                member_id: "cm-a".into(),
                member_prefunded: 20.0,
                ccp_own_prefunded: 12.0,
            },
            QccpDefaultFund {
                member_id: "cm-b".into(),
                member_prefunded: 15.0,
                ccp_own_prefunded: 12.0,
            },
        ],
        non_qccp_cap: Some(5.0),
    }
}

pub fn sample_cny_frtb_context(
    desk: &DeskWorkstation,
    parameter_version: &str,
) -> QccpClearingFrtbContext {
    QccpClearingFrtbContext {
        as_of: desk.base_market.ref_date,
        scenario_tag: format!("{:?}", desk.scenario),
        reporting_currency: "CNY".into(),
        parameter_version: parameter_version.into(),
        quotes: vec![
            QccpClearingQuoteCoordinate {
                id: "cny-ois-2y".into(),
                raw_value: 0.022,
                unit: 0.01,
                display_bump: 1.0e-4,
            },
            QccpClearingQuoteCoordinate {
                id: "csi300-vol".into(),
                raw_value: 0.035,
                unit: 0.01,
                display_bump: 1.0e-4,
            },
        ],
    }
}

pub fn assert_context_binding_rejections<T, E>(
    from_report: impl Fn(MarketSnapshot, ScenarioKind, &str) -> Result<T, E>,
    market: &MarketSnapshot,
    scenario: ScenarioKind,
    valid_version: &str,
) {
    let mut bad_date_market = market.clone();
    bad_date_market.ref_date = bad_date_market.ref_date.add_days(1);
    assert!(from_report(bad_date_market, scenario, valid_version).is_err());
    assert!(from_report(market.clone(), ScenarioKind::RatesPlus50Bp, valid_version).is_err());
    for bad_ver in ["", "   ", "wrong-version"] {
        assert!(from_report(market.clone(), scenario, bad_ver).is_err());
    }
    let mut nan_market = market.clone();
    nan_market.eq_spot = f64::NAN;
    assert!(from_report(nan_market, scenario, valid_version).is_err());
}

macro_rules! assert_frtb_quote_api_signatures {
    (
        jet = $jet:ty;
        snap = $snap:ty;
        err = $err:ty;
        frame = $frame:ty;
        avail = $avail:ty;
        ws = $ws:ty;
        with_ctx = $with_ctx:ident;
        prepared = $prepared:ty;
        report = $report:ty;
        context = $context:ty;
        decision = $decision:ty;
        bound = $bound:ty;
    ) => {
        fn assert_static_val<T: 'static + Clone + std::fmt::Debug + PartialEq>() {}
        assert_static_val::<$jet>();
        assert_static_val::<$snap>();
        assert_static_val::<$frame>();
        assert_static_val::<$avail>();

        let _: fn(&$jet) -> &'static str = <$jet>::id;
        let _: fn(&$jet) -> &str = <$jet>::unit;
        let _: fn(&$jet) -> f64 = <$jet>::value;
        let _: fn(&$jet) -> &[f64] = <$jet>::gradient;
        let _: fn(&$jet) -> &[Vec<f64>] = <$jet>::hessian;
        let _: fn(&$jet) -> &[String] = <$jet>::quote_ids;
        let _: fn(&$jet) -> &str = <$jet>::parameter_version;
        let _: fn(&$jet) -> &'static str = <$jet>::proof_scope;
        let _: fn(&$jet) -> bool = <$jet>::branch_local_smooth;

        let _: fn(
            &$prepared,
            &$report,
            ql_portfolio::MarketSnapshot,
            ql_terminal::ScenarioKind,
            &str,
        ) -> Result<$snap, $err> = <$snap>::from_report::<2>;
        let _: fn(&$snap) -> &$context = <$snap>::context;
        let _: fn(&$snap) -> &[$jet] = <$snap>::outputs;
        let _: for<'a, 'b> fn(&'a $snap, &'b str) -> Option<&'a $jet> = <$snap>::output;
        let _: fn(&$snap) -> &ql_portfolio::MarketSnapshot = <$snap>::market_binding;
        let _: fn(&$snap) -> ql_terminal::ScenarioKind = <$snap>::scenario;
        let _: fn(&$snap) -> &str = <$snap>::parameter_version;
        let _: fn(&$snap) -> &'static str = <$snap>::proof_scope;
        let _: fn(&$snap) -> bool = <$snap>::branch_local_smooth;
        let _: fn(&$snap) -> Option<&ql_xva::QccpReport<f64>> = <$snap>::qccp;
        let _: fn(&$snap) -> &$decision = <$snap>::decision;
        let _: fn(&$snap) -> $bound = <$snap>::interval_proof;
        let _: fn(&$snap) -> String = <$snap>::render_panel;

        let _: fn(ql_terminal::DeskWorkstation, $context) -> $ws =
            ql_terminal::DeskWorkstation::$with_ctx;
        let _: fn(&$ws) -> &$context = <$ws>::current_context;
        let _: fn(&mut $ws, $context) = <$ws>::replace_context;
        let _: fn(&mut $ws, $snap) -> Result<(), $err> = <$ws>::install;
        let _: fn(&$ws) -> Option<&$snap> = <$ws>::snapshot;
        let _: fn(&mut $ws) = <$ws>::clear;
        let _: fn(&$ws) -> &ql_terminal::DeskWorkstation = <$ws>::inner;
        let _: fn($ws) -> ql_terminal::DeskWorkstation = <$ws>::into_inner;
        let _: fn(&mut $ws, ql_terminal::ScenarioKind) = <$ws>::set_scenario;
        let _: fn(&mut $ws) -> $frame = <$ws>::step_tick;
        let _: fn(&$ws, &$frame, bool) -> String = <$ws>::render_dashboard;
        let _ = |f: $frame| -> (
            ql_terminal::WorkstationFrameData,
            Option<std::sync::Arc<$snap>>,
            $avail,
        ) { (f.legacy, f.snapshot, f.availability) };
    };
}

macro_rules! assert_frtb_workstation_invalidation_lifecycle {
    (
        desk = $desk:expr,
        normal_ctx = $normal_ctx:expr,
        normal_snap = $normal_snap:expr,
        stress_desk = $stress_desk:expr,
        stress_ctx = $stress_ctx:expr,
        stress_snap = $stress_snap:expr,
        with_ctx = $with_ctx:ident,
        frame = $frame:ident,
        avail = $avail:ident,
        unavail_banner = $unavail_banner:literal,
        proposal_banner = $proposal_banner:literal $(,)?
    ) => {{
        let desk = $desk;
        let normal_ctx = $normal_ctx;
        let normal_snap = $normal_snap;
        let stress_desk = $stress_desk;
        let stress_ctx = $stress_ctx;
        let stress_snap = $stress_snap;

        // 1. Normal tick invalidation & DAG cache non-interference.
        let before_dag = (
            desk.dag.total_curve_recomputes,
            desk.dag.total_trade_recomputes,
            desk.dag.cached_trade_count(),
        );
        let mut ws = desk.$with_ctx(normal_ctx.clone());
        assert!(ws.snapshot().is_none());
        assert_eq!(ws.current_context(), &normal_ctx);
        ws.install(normal_snap.clone()).unwrap();
        assert_eq!(ws.snapshot(), Some(&normal_snap));
        assert_eq!(
            (
                ws.inner().dag.total_curve_recomputes,
                ws.inner().dag.total_trade_recomputes,
                ws.inner().dag.cached_trade_count(),
            ),
            before_dag
        );

        let normal_frame = ws.step_tick();
        assert_eq!(normal_frame.availability, <$avail>::Unavailable);
        assert!(normal_frame.snapshot.is_none());
        assert!(ws.snapshot().is_none());
        assert!(
            ws.render_dashboard(&normal_frame, false)
                .contains($unavail_banner)
        );

        // 2. Stressed scenario tick invalidation & Proposal dashboard rendering.
        let mut stress_ws = stress_desk.$with_ctx(stress_ctx.clone());
        assert!(stress_ws.install(normal_snap).is_err());
        stress_ws.install(stress_snap.clone()).unwrap();
        assert!(stress_ws.snapshot().is_some());

        let mut frame_desk = ql_terminal::DeskWorkstation::new();
        frame_desk.set_scenario(ql_terminal::ScenarioKind::RatesPlus50Bp);
        let proposal_frame = $frame {
            legacy: frame_desk.step_tick(),
            snapshot: Some(std::sync::Arc::new(stress_snap.clone())),
            availability: <$avail>::Proposal,
        };
        assert!(
            stress_ws
                .render_dashboard(&proposal_frame, false)
                .contains($proposal_banner)
        );

        let stressed_tick_frame = stress_ws.step_tick();
        assert_eq!(stressed_tick_frame.availability, <$avail>::Unavailable);
        assert!(stressed_tick_frame.snapshot.is_none());
        assert!(stress_ws.snapshot().is_none());

        // 3. replace_context, update_workstation (including no-op), set_scenario, clear, into_inner.
        stress_ws.install(stress_snap.clone()).unwrap();
        let mut alt_ctx = stress_ctx.clone();
        alt_ctx.quotes[0].raw_value += 0.001;
        stress_ws.replace_context(alt_ctx);
        assert!(stress_ws.snapshot().is_none());
        assert!(stress_ws.install(stress_snap.clone()).is_err());

        stress_ws.replace_context(stress_ctx);
        stress_ws.install(stress_snap.clone()).unwrap();
        stress_ws.update_workstation(|_inner| {});
        assert!(stress_ws.snapshot().is_none());

        stress_ws.install(stress_snap.clone()).unwrap();
        stress_ws.update_workstation(|inner| inner.base_market.eq_spot += 1.0);
        assert!(stress_ws.snapshot().is_none());
        assert!(stress_ws.install(stress_snap.clone()).is_err());

        stress_ws.update_workstation(|inner| inner.base_market.eq_spot -= 1.0);
        stress_ws.install(stress_snap.clone()).unwrap();
        stress_ws.set_scenario(ql_terminal::ScenarioKind::RatesPlus50Bp);
        assert!(stress_ws.snapshot().is_none());

        stress_ws.install(stress_snap.clone()).unwrap();
        stress_ws.clear();
        assert!(stress_ws.snapshot().is_none());

        stress_ws.install(stress_snap).unwrap();
        stress_ws.set_scenario(ql_terminal::ScenarioKind::EquityCrashMinus15Pct);
        assert!(stress_ws.snapshot().is_none());

        let recovered = stress_ws.into_inner();
        assert_eq!(
            recovered.scenario,
            ql_terminal::ScenarioKind::EquityCrashMinus15Pct
        );
    }};
}

pub(crate) use assert_frtb_quote_api_signatures;
pub(crate) use assert_frtb_workstation_invalidation_lifecycle;
