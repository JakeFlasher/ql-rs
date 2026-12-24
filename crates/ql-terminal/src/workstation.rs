use super::*;
use std::cell::RefCell;
use std::sync::Arc;

pub(super) const SWAP_5Y_ID: usize = 0;
pub(super) const HESTON_CALL_ID: usize = 3;
pub(super) const AUTOCALL_ID: usize = 5;
pub(super) const CONVERTIBLE_TRADE_ID: usize = 6;

/// Allocation-free dependency key for the exposure cube.
///
/// The cube model uses only the reference date, the first two OIS pillars and
/// equity volatility.  Keeping the key narrow avoids invalidating the cube on
/// unrelated quote/spot changes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ExposureCacheKey {
    ref_date: i32,
    ois0: u64,
    ois1: u64,
    eq_vol: u64,
}

impl ExposureCacheKey {
    #[inline]
    fn from_market(market: &MarketSnapshot) -> Self {
        let bits = ql_portfolio::canonical_f64_bits;
        Self {
            ref_date: market.ref_date.0,
            ois0: bits(market.ois_quotes[0]),
            ois1: bits(market.ois_quotes[1]),
            eq_vol: bits(market.eq_vol),
        }
    }
}

type InflationCacheValue = (DiscountCurve<f64>, CalibratedInflationCurve, bool);
#[derive(Clone, Debug, PartialEq, Eq)]
struct CreditCacheKey {
    ref_date_serial: i32,
    ois_quotes: [u64; 3],
    scenario: ScenarioKind,
}
type CreditMetricsValue = (Arc<Vec<(String, f64)>>, f64, f64, f64);
type CreditMetricsCacheValue = (Arc<Vec<(String, f64)>>, f64, f64, f64, bool);
#[derive(Clone, Debug, PartialEq, Eq)]
struct InflationCacheKey {
    ref_date_serial: i32,
    ois_quotes: [u64; 3],
    scenario: ScenarioKind,
    /// Exact structural dependency of the inflation helpers.  Keep labels and
    /// canonical float bits rather than a digest so a change to any quote
    /// cannot collide with a prior cache entry.
    inflation_quotes: Vec<(String, u64)>,
}
type InflationMetricsCacheValue = (f64, f64, bool);
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct XvaCacheKey {
    ref_date_serial: i32,
    ois0: u64,
    ois1: u64,
    scenario: ScenarioKind,
}

type XvaMetricsCacheValue = (f64, f64, f64);

fn get_or_insert_cached<K: PartialEq, V: Clone>(
    cell: &RefCell<Option<(K, V)>>,
    key: K,
    compute: impl FnOnce() -> V,
) -> V {
    if let Some((cached_key, value)) = cell.borrow().as_ref()
        && *cached_key == key
    {
        return value.clone();
    }
    let value = compute();
    *cell.borrow_mut() = Some((key, value.clone()));
    value
}

const DEFAULT_OIS_QUOTES: [f64; 3] = [0.02, 0.021, 0.022];
const DEFAULT_FWD_QUOTES: [f64; 3] = [0.025, 0.026, 0.027];

fn default_reference_date() -> Date {
    Date::from_ymd(2024, 1, 1).expect("valid workstation date")
}

fn sanitize_market_snapshot(s: &mut MarketSnapshot) -> bool {
    // All maturities through the book's longest swap must be representable.
    let mut adjusted = s.ref_date > Date::MAX.add_months(-20 * 12, false);
    if adjusted {
        s.ref_date = default_reference_date();
    }
    let mut sanitize = |value: &mut f64, lo, hi, default| {
        let next = finite_clamp(*value, lo, hi, default);
        adjusted |= next != *value;
        *value = next;
    };
    for (q, def) in s.ois_quotes.iter_mut().zip(DEFAULT_OIS_QUOTES) {
        sanitize(q, -0.04, 0.50, def);
    }
    for (q, def) in s.fwd_quotes.iter_mut().zip(DEFAULT_FWD_QUOTES) {
        sanitize(q, -0.04, 0.50, def);
    }
    for (_, z) in &mut s.inflation_quotes {
        sanitize(z, -0.90, 5.0, 0.023);
    }
    sanitize(&mut s.eq_spot, 1e-4, 1e6, 100.0);
    sanitize(&mut s.eq_vol, 1e-4, 5.0, 0.2);
    sanitize(&mut s.heston_params.v0, 1e-6, 4.0, 0.04);
    sanitize(&mut s.heston_params.kappa, 1e-4, 50.0, 1.5);
    sanitize(&mut s.heston_params.theta, 1e-6, 4.0, 0.04);
    sanitize(&mut s.heston_params.sigma_v, 1e-4, 5.0, 0.3);
    sanitize(&mut s.heston_params.rho, -0.999, 0.999, -0.7);
    adjusted
}

fn with_default_curves(market: &MarketSnapshot) -> MarketSnapshot {
    MarketSnapshot {
        ois_quotes: DEFAULT_OIS_QUOTES,
        fwd_quotes: DEFAULT_FWD_QUOTES,
        ..market.clone()
    }
}

fn scenario_inflation_quote_bump(market: &MarketSnapshot, scenario: ScenarioKind) -> f64 {
    let bump = if scenario == ScenarioKind::StagflationPlus150Bp {
        0.015
    } else {
        0.0
    };
    let expected_cpi: f64 = 0.023 + bump;
    let extra = market
        .inflation_quotes
        .first()
        .map(|(_, q)| {
            if !q.is_finite() || q.to_bits() == expected_cpi.to_bits() {
                0.0
            } else {
                *q - expected_cpi
            }
        })
        .unwrap_or(0.0);
    bump + extra
}

impl InflationCacheKey {
    #[inline]
    fn from_market(market: &MarketSnapshot, scenario: ScenarioKind) -> Self {
        Self {
            ref_date_serial: market.ref_date.0,
            ois_quotes: market.ois_quotes.map(ql_portfolio::canonical_f64_bits),
            scenario,
            inflation_quotes: market
                .inflation_quotes
                .iter()
                .map(|(label, quote)| (label.clone(), ql_portfolio::canonical_f64_bits(*quote)))
                .collect(),
        }
    }
}

struct MarketCacheEntry {
    scenario: ScenarioKind,
    tick_key: usize,
    base_market: MarketSnapshot,
    market: MarketSnapshot,
    adjusted: bool,
}

pub struct DeskWorkstation {
    pub dag: PortfolioDag,
    pub base_market: MarketSnapshot,
    pub scenario: ScenarioKind,
    pub chart_mode: ChartMode,
    pub npv_history: Vec<f64>,
    pub(super) trades: Vec<PortfolioTrade>,
    pub(super) last_summary: PortfolioRiskSummary,
    pub(super) tick: usize,
    /// Scenario snapshots are immutable within a tick.  Keep the last one in
    /// a small deterministic cache rather than rebuilding/cloning it for
    /// every telemetry helper.
    market_cache: RefCell<Option<MarketCacheEntry>>,
    credit_metrics_cache: RefCell<Option<(CreditCacheKey, CreditMetricsCacheValue)>>,
    inflation_metrics_cache: RefCell<Option<(InflationCacheKey, InflationMetricsCacheValue)>>,
    inflation_cache: RefCell<Option<(InflationCacheKey, InflationCacheValue)>>,
    exposure_cache: RefCell<Option<(ExposureCacheKey, Arc<ql_xva::NpvCube<f64>>)>>,
    xva_metrics_cache: RefCell<Option<(XvaCacheKey, XvaMetricsCacheValue)>>,
    mva_cache: RefCell<Option<(ExposureCacheKey, f64)>>,
    /// Completed telemetry frames keyed by immutable scenario/market state.
    /// A small vector keeps iteration deterministic and avoids hash overhead.
    pub(super) scenario_frame_cache: Vec<WorkstationFrameData>,
    convertible_desk_snapshot: Option<ConvertibleDeskSnapshot>,
    convertible_quote_novation_snapshot:
        Option<crate::scenario::ConvertibleQuoteNovationDeskSnapshot>,
    convertible_multi_pillar_quote_snapshot:
        Option<crate::curve_quote::ConvertibleMultiPillarQuoteDeskSnapshot>,
    convertible_cross_factor_stress_snapshot:
        Option<crate::scenario::ConvertibleCrossFactorStressDeskSnapshot>,
    convertible_predeal_snapshot: Option<crate::scenario::ConvertiblePreDealDeskSnapshot>,
    convertible_credit_stress_snapshot:
        Option<crate::scenario::ConvertibleCreditStressDeskSnapshot>,
    capital_quote_frame: Option<crate::capital_quote::CapitalQuoteFrameV15>,
    convertible_margin_risk:
        Option<std::sync::Arc<ql_portfolio::ConvertibleNettingSetMarginRiskReport>>,
    convertible_snapshot_market: Option<MarketSnapshot>,
    convertible_snapshot_base_market: Option<MarketSnapshot>,
}
impl DeskWorkstation {
    pub(super) fn workstation_netting_set_swap(fixed_rate: f64) -> NettingSetSwap {
        NettingSetSwap {
            notional: 1_000_000.0,
            fixed_rate,
            payment_times: (1..=5).map(|x| x as f64).collect(),
            accruals: vec![1.0; 5],
            is_payer: true,
        }
    }

    pub fn new() -> Self {
        let market = MarketSnapshot {
            ref_date: default_reference_date(),
            ois_quotes: DEFAULT_OIS_QUOTES,
            fwd_quotes: DEFAULT_FWD_QUOTES,
            inflation_quotes: vec![("CPI".to_string(), 0.023)],
            heston_params: HestonParams {
                v0: 0.04,
                kappa: 1.5,
                theta: 0.04,
                sigma_v: 0.3,
                rho: -0.7,
            },
            eq_spot: 100.0,
            eq_vol: 0.2,
        };
        let program =
            ql_scripting::BytecodeProgram::compile(&ql_scripting::ScriptedProduct::autocallable(
                vec![0.25, 0.5, 0.75, 1.0],
                105.0,
                95.0,
                0.04,
                100.0,
                85.0,
                2.0,
            ));
        let trades = vec![
            PortfolioTrade::IrsSwap {
                id: SWAP_5Y_ID,
                notional: 1_000_000.0,
                fixed_rate: 0.02,
                maturity_years: 5,
            },
            PortfolioTrade::IrsSwap {
                id: 1,
                notional: 1_000_000.0,
                fixed_rate: 0.021,
                maturity_years: 10,
            },
            PortfolioTrade::IrsSwap {
                id: 2,
                notional: 1_000_000.0,
                fixed_rate: 0.022,
                maturity_years: 20,
            },
            PortfolioTrade::HestonEuropeanOption {
                id: HESTON_CALL_ID,
                strike: 100.0,
                expiry: 1.0,
                is_call: true,
                notional: 1.0,
            },
            PortfolioTrade::HestonEuropeanOption {
                id: 4,
                strike: 100.0,
                expiry: 2.0,
                is_call: false,
                notional: 1.0,
            },
            PortfolioTrade::ScriptedNote {
                id: AUTOCALL_ID,
                program,
                expiry: 1.0,
            },
            PortfolioTrade::ConvertibleBond {
                id: CONVERTIBLE_TRADE_ID,
                notional: 5_000_000.0,
                maturity_tenor_idx: 2,
                conversion_ratio: 1.0,
                coupon_rate: 0.02,
                credit_spread: 0.015,
                call_price: Some(130.0),
                put_price: Some(95.0),
                steps: 24,
            },
        ];
        let mut dag = PortfolioDag::new();
        let summary = dag.evaluate_portfolio(&market, &trades);
        let mut desk = Self {
            dag,
            base_market: market,
            scenario: ScenarioKind::Normal,
            chart_mode: ChartMode::YieldAndInflationCurves,
            npv_history: Vec::new(),
            trades,
            last_summary: summary,
            tick: 0,
            market_cache: RefCell::new(None),
            credit_metrics_cache: RefCell::new(None),
            inflation_metrics_cache: RefCell::new(None),
            inflation_cache: RefCell::new(None),
            exposure_cache: RefCell::new(None),
            xva_metrics_cache: RefCell::new(None),
            mva_cache: RefCell::new(None),
            scenario_frame_cache: Vec::new(),
            convertible_desk_snapshot: None,
            convertible_cross_factor_stress_snapshot: None,
            convertible_quote_novation_snapshot: None,
            convertible_multi_pillar_quote_snapshot: None,
            convertible_predeal_snapshot: None,
            convertible_credit_stress_snapshot: None,
            capital_quote_frame: None,
            convertible_margin_risk: None,
            convertible_snapshot_market: None,
            convertible_snapshot_base_market: None,
        };
        // Opening and subsequent marks must include the same positions.
        let (_, _, _, cds_npv) = desk.credit_metrics(&desk.base_market, desk.scenario);
        let (_, inflation_npv) = desk.inflation_metrics(&desk.base_market, desk.scenario);
        desk.npv_history
            .push(desk.last_summary.total_npv + cds_npv + inflation_npv);
        desk
    }
    pub(super) fn evaluate_scenario_portfolio(
        &mut self,
        market: &MarketSnapshot,
    ) -> (PortfolioRiskSummary, Option<&'static str>) {
        let bump = self.scenario_credit_bump();
        let mut bumped;
        let trades = if bump == 0.0 {
            &self.trades
        } else {
            bumped = self.trades.clone();
            for trade in &mut bumped {
                if let PortfolioTrade::ConvertibleBond { credit_spread, .. } = trade {
                    *credit_spread += bump;
                }
            }
            &bumped
        };
        let mut evaluate = |m: &MarketSnapshot| self.dag.try_evaluate_portfolio_typed(trades, m);
        if let Ok(summary) = evaluate(market) {
            (summary, None)
        } else if let Ok(summary) = evaluate(&with_default_curves(market)) {
            (summary, Some("Default portfolio curves"))
        } else {
            (self.last_summary.clone(), Some("Prior portfolio marks"))
        }
    }

    fn clear_derived_convertible_proposals(&mut self) {
        self.convertible_credit_stress_snapshot = None;
        self.capital_quote_frame = None;
        self.convertible_cross_factor_stress_snapshot = None;
        self.convertible_quote_novation_snapshot = None;
        self.convertible_multi_pillar_quote_snapshot = None;
    }

    fn matches_live_market(&self, bound: &MarketSnapshot) -> bool {
        ql_portfolio::same_market_snapshot(bound, &self.scenario_market())
    }

    fn matches_live_binding(
        &self,
        scenario: ScenarioKind,
        as_of: Date,
        bound: &MarketSnapshot,
    ) -> bool {
        let market = self.scenario_market();
        scenario == self.scenario
            && as_of == market.ref_date
            && ql_portfolio::same_market_snapshot(bound, &market)
    }

    pub fn set_scenario(&mut self, scenario: ScenarioKind) {
        if self.scenario != scenario {
            self.invalidate_convertible_desk_snapshot();
        }
        self.scenario = scenario;
    }
    pub fn set_chart_mode(&mut self, mode: ChartMode) {
        self.chart_mode = mode;
    }

    /// Install a frozen CCB panel for the current scenario/market.  Installing
    /// is opt-in and never changes legacy DAG totals.
    pub fn install_convertible_desk_snapshot(&mut self, snapshot: ConvertibleDeskSnapshot) {
        let market = self.scenario_market();
        self.convertible_snapshot_market = Some(market);
        self.convertible_snapshot_base_market = Some(self.base_market.clone());
        self.convertible_margin_risk = None;
        self.convertible_predeal_snapshot = None;
        self.clear_derived_convertible_proposals();
        self.convertible_desk_snapshot = Some(snapshot);
    }

    /// Reject stale/scenario-mismatched panels atomically, without changing DAG totals.
    pub fn try_install_convertible_desk_snapshot(
        &mut self,
        snapshot: ConvertibleDeskSnapshot,
    ) -> Result<(), &'static str> {
        snapshot.validate()?;
        if snapshot.as_of != self.scenario_market().ref_date || snapshot.scenario != self.scenario {
            return Err("convertible snapshot date/scenario does not match live market");
        }
        if let Some(report) = &snapshot.netting_set_xva {
            snapshot.clone().with_netting_set_xva(report.clone())?;
        }
        if let Some(report) = &snapshot.netting_set_xva_risk {
            snapshot.clone().with_netting_set_xva_risk(report.clone())?;
        }
        self.install_convertible_desk_snapshot(snapshot);
        Ok(())
    }

    pub fn try_install_convertible_netting_margin_snapshot(
        &mut self,
        wrapped: crate::scenario::ConvertibleMarginDeskSnapshot,
    ) -> Result<(), &'static str> {
        let checked = wrapped
            .snapshot
            .clone()
            .with_netting_set_margin_risk(wrapped.margin_risk.clone())?;
        if checked.snapshot != wrapped.snapshot {
            return Err("margin payload differs from installed XVA risk");
        }
        self.try_install_convertible_desk_snapshot(wrapped.snapshot)?;
        self.convertible_margin_risk = Some(wrapped.margin_risk);
        Ok(())
    }

    pub fn try_install_convertible_predeal_snapshot(
        &mut self,
        snapshot: crate::scenario::ConvertiblePreDealDeskSnapshot,
    ) -> Result<(), &'static str> {
        snapshot.validate()?;
        if snapshot.desks.iter().any(|d| {
            d.snapshot.as_of != self.scenario_market().ref_date
                || d.snapshot.scenario != self.scenario
        }) {
            return Err("pre-deal date/scenario differs from live market");
        }
        self.try_install_convertible_netting_margin_snapshot(snapshot.desks[0].clone())?;
        self.convertible_predeal_snapshot = Some(snapshot);
        Ok(())
    }

    pub fn try_install_convertible_cross_factor_stress_snapshot(
        &mut self,
        snapshot: crate::scenario::ConvertibleCrossFactorStressDeskSnapshot,
    ) -> Result<(), &'static str> {
        snapshot.validate()?;
        if !self.matches_live_market(&snapshot.market_binding)
            || snapshot.snapshot.scenario != self.scenario
        {
            return Err("cross-factor proposal differs from current market/scenario");
        }
        self.try_install_convertible_desk_snapshot(snapshot.snapshot.clone())?;
        self.convertible_cross_factor_stress_snapshot = Some(snapshot);
        Ok(())
    }
    pub fn convertible_cross_factor_stress_snapshot(
        &self,
    ) -> Option<&crate::scenario::ConvertibleCrossFactorStressDeskSnapshot> {
        self.convertible_desk_snapshot()?;
        self.convertible_cross_factor_stress_snapshot
            .as_ref()
            .filter(|s| self.matches_live_market(&s.market_binding))
    }

    /// Atomic, proposal-only install: validation precedes any replacement.
    pub fn try_install_convertible_quote_novation_snapshot(
        &mut self,
        snapshot: crate::scenario::ConvertibleQuoteNovationDeskSnapshot,
    ) -> Result<(), &'static str> {
        snapshot.validate()?;
        self.try_install_convertible_cross_factor_stress_snapshot(snapshot.base.clone())?;
        self.convertible_quote_novation_snapshot = Some(snapshot);
        Ok(())
    }
    pub fn convertible_quote_novation_snapshot(
        &self,
    ) -> Option<&crate::scenario::ConvertibleQuoteNovationDeskSnapshot> {
        let base = self.convertible_cross_factor_stress_snapshot()?;
        self.convertible_quote_novation_snapshot
            .as_ref()
            .filter(|s| &s.base == base)
    }
    pub fn clear_convertible_quote_novation_snapshot(&mut self) {
        self.convertible_quote_novation_snapshot = None;
    }

    /// Atomically install the owned multi-pillar quote proposal.  Installing
    /// never executes a compression/novation decision or mutates the portfolio
    /// DAG; any market/scenario change invalidates it with the other desk
    /// snapshots.
    pub fn try_install_convertible_multi_pillar_quote_snapshot(
        &mut self,
        snapshot: crate::curve_quote::ConvertibleMultiPillarQuoteDeskSnapshot,
    ) -> Result<(), &'static str> {
        snapshot.validate()?;
        let base = snapshot.base();
        if !self.matches_live_binding(
            base.snapshot.scenario,
            base.market_binding.ref_date,
            &base.market_binding,
        ) {
            return Err("multi-pillar quote snapshot differs from current market/scenario");
        }
        self.convertible_multi_pillar_quote_snapshot = Some(snapshot);
        Ok(())
    }

    pub fn convertible_multi_pillar_quote_snapshot(
        &self,
    ) -> Option<&crate::curve_quote::ConvertibleMultiPillarQuoteDeskSnapshot> {
        self.convertible_multi_pillar_quote_snapshot
            .as_ref()
            .filter(|s| {
                s.base().snapshot.scenario == self.scenario
                    && self.matches_live_market(&s.base().market_binding)
            })
    }

    pub fn clear_convertible_multi_pillar_quote_snapshot(&mut self) {
        self.convertible_multi_pillar_quote_snapshot = None;
    }

    /// The owned snapshot freezes its quotes and spec. Normal quotes also
    /// expire on the next tick, even when the live market is unchanged.
    pub fn try_install_convertible_capital_quote_snapshot_v15(
        &mut self,
        snapshot: crate::capital_quote::CapitalQuoteSnapshotV15,
    ) -> Result<(), &'static str> {
        snapshot.validate()?;
        if !self.matches_live_binding(snapshot.scenario, snapshot.as_of, &snapshot.market_binding) {
            return Err("capital quote snapshot differs from current market/scenario");
        }
        // Expire the old panel now so its next-tick cleanup cannot discard the new quote.
        self.clear_stale_convertible_snapshots(&snapshot.market_binding);
        self.capital_quote_frame = Some(crate::capital_quote::CapitalQuoteFrameV15 {
            snapshot,
            tick: self.tick,
        });
        Ok(())
    }

    pub fn install_convertible_capital_quote_snapshot_v15(
        &mut self,
        snapshot: crate::capital_quote::CapitalQuoteSnapshotV15,
    ) {
        if self
            .try_install_convertible_capital_quote_snapshot_v15(snapshot)
            .is_err()
        {
            self.clear_convertible_capital_quote_snapshot_v15();
        }
    }

    pub fn convertible_capital_quote_snapshot_v15(
        &self,
    ) -> Option<&crate::capital_quote::CapitalQuoteSnapshotV15> {
        let frame = self.capital_quote_frame.as_ref()?;
        let snapshot = &frame.snapshot;
        if snapshot.scenario == ScenarioKind::Normal && frame.tick != self.tick {
            return None;
        }
        self.matches_live_binding(snapshot.scenario, snapshot.as_of, &snapshot.market_binding)
            .then_some(snapshot)
    }

    pub fn clear_convertible_capital_quote_snapshot_v15(&mut self) {
        self.capital_quote_frame = None;
    }

    pub fn try_install_convertible_capital_quote_snapshot(
        &mut self,
        snapshot: crate::capital_quote::CapitalQuoteSnapshot,
    ) -> Result<(), crate::capital_quote::CapitalQuoteSnapshotError> {
        self.try_install_convertible_capital_quote_snapshot_v15(snapshot)
    }

    pub fn install_convertible_capital_quote_snapshot(
        &mut self,
        snapshot: crate::capital_quote::CapitalQuoteSnapshot,
    ) {
        self.install_convertible_capital_quote_snapshot_v15(snapshot);
    }

    pub fn convertible_capital_quote_snapshot(
        &self,
    ) -> Option<&crate::capital_quote::CapitalQuoteSnapshot> {
        self.convertible_capital_quote_snapshot_v15()
    }

    pub fn clear_convertible_capital_quote_snapshot(&mut self) {
        self.clear_convertible_capital_quote_snapshot_v15();
    }

    pub fn clear_convertible_credit_stress_snapshot(&mut self) {
        self.clear_derived_convertible_proposals();
    }
    pub fn try_install_convertible_credit_stress_snapshot(
        &mut self,
        snapshot: crate::scenario::ConvertibleCreditStressDeskSnapshot,
    ) -> Result<(), &'static str> {
        snapshot.validate()?;
        if !self.matches_live_market(&snapshot.market_binding)
            || snapshot
                .desks
                .iter()
                .any(|d| d.snapshot.scenario != self.scenario)
        {
            return Err("credit stress differs from current market/scenario");
        }
        self.try_install_convertible_netting_margin_snapshot(snapshot.desks[0].clone())?;
        self.convertible_credit_stress_snapshot = Some(snapshot);
        Ok(())
    }
    pub fn convertible_credit_stress_snapshot(
        &self,
    ) -> Option<&crate::scenario::ConvertibleCreditStressDeskSnapshot> {
        self.convertible_desk_snapshot()?;
        self.convertible_credit_stress_snapshot
            .as_ref()
            .filter(|s| self.matches_live_market(&s.market_binding))
    }

    pub fn convertible_predeal_snapshot(
        &self,
    ) -> Option<&crate::scenario::ConvertiblePreDealDeskSnapshot> {
        self.convertible_desk_snapshot()?;
        if self
            .convertible_snapshot_market
            .as_ref()
            .is_none_or(|bound| !self.matches_live_market(bound))
        {
            return None;
        }
        self.convertible_predeal_snapshot.as_ref()
    }

    pub fn convertible_netting_margin_snapshot(
        &self,
    ) -> Option<crate::scenario::ConvertibleMarginDeskSnapshot> {
        let snapshot = self.convertible_desk_snapshot()?.clone();
        let margin_risk = self.convertible_margin_risk.as_ref()?.clone();
        Some(crate::scenario::ConvertibleMarginDeskSnapshot {
            snapshot,
            margin_risk,
        })
    }

    pub fn try_install_convertible_netting_risk_snapshot(
        &mut self,
        snapshot: ConvertibleDeskSnapshot,
    ) -> Result<(), &'static str> {
        if snapshot.netting_set_xva_risk.is_none() {
            return Err("missing netting risk payload");
        }
        self.try_install_convertible_desk_snapshot(snapshot)
    }

    /// Alias retained for integrations that use the shorter name.
    pub fn install_convertible_snapshot(&mut self, snapshot: ConvertibleDeskSnapshot) {
        self.install_convertible_desk_snapshot(snapshot);
    }

    pub fn set_convertible_desk_snapshot(&mut self, snapshot: ConvertibleDeskSnapshot) {
        self.install_convertible_desk_snapshot(snapshot);
    }

    /// Lower a resolved CCB book report into the frozen desk panel without
    /// touching the legacy portfolio DAG.  Optional diagnostics stay
    /// unavailable rather than being represented as zero.
    pub fn install_resolved_convertible_book_snapshot(
        &mut self,
        book: &ql_portfolio::ResolvedConvertibleBookValuation,
        model: impl Into<String>,
        risk_method: impl Into<String>,
        accrued_interest_per_100: f64,
        cds_quote_cs01_per_bp: Option<f64>,
    ) {
        let dirty = book.per_100(book.total_cash_pv);
        let mut snapshot = ConvertibleDeskSnapshot::new(
            book.valuation_date,
            self.scenario,
            model,
            risk_method,
            book.currency.clone(),
            book.face_per_unit,
            book.signed_face_notional,
            dirty,
            accrued_interest_per_100,
            book.total_parallel_hazard_01,
        );
        snapshot.gross_face_notional = book.gross_face_notional;
        snapshot.net_face_notional = book.net_face_notional;
        snapshot.total_cash_pv = book.total_cash_pv;
        snapshot.cds_quote_cs01_per_bp = cds_quote_cs01_per_bp;
        self.install_convertible_desk_snapshot(snapshot);
    }

    /// Evaluate the supplied scenario's resolved book/panel now, then install a frozen
    /// snapshot. Scenario/market changes invalidate it; no silent reuse/refit occurs.
    pub fn install_convertible_book_with_frontier(
        &mut self,
        positions: &[ql_portfolio::ResolvedConvertiblePosition<'_>],
        frontier_specs: &[Option<ql_portfolio::ConvertiblePositionFrontierSpec<'_>>],
        panel: Option<ql_portfolio::ConvertiblePanelCalibrationSpec<'_>>,
    ) -> Result<ql_portfolio::ConvertibleBookFrontierValuation, ql_portfolio::ConvertibleBookError>
    {
        let analysis = ql_portfolio::evaluate_resolved_convertible_book_with_frontier(
            positions,
            frontier_specs,
            panel,
        )?;
        let book = &analysis.book;
        let accrued_cash = positions
            .iter()
            .map(|p| ccb::accrued_interest_per_100(p.contract) / 100.0 * p.signed_face_notional)
            .sum();
        let mut snapshot = ConvertibleDeskSnapshot::try_from_book_cash(
            book.valuation_date,
            self.scenario,
            "canonical CCB + side-by-side frontier",
            "same-model bump",
            book.currency.clone(),
            book.face_per_unit,
            book.net_face_notional,
            book.gross_face_notional,
            book.total_cash_pv,
            accrued_cash,
            book.total_parallel_hazard_01,
        )
        .map_err(ql_portfolio::ConvertibleBookError::Numerical)?;
        snapshot.set_frontier_analysis(Arc::new(analysis.clone()));
        self.try_install_convertible_desk_snapshot(snapshot)
            .map_err(ql_portfolio::ConvertibleBookError::Numerical)?;
        Ok(analysis)
    }

    pub fn invalidate_convertible_desk_snapshot(&mut self) {
        self.convertible_desk_snapshot = None;
        self.convertible_margin_risk = None;
        self.convertible_predeal_snapshot = None;
        self.convertible_snapshot_market = None;
        self.convertible_snapshot_base_market = None;
        self.clear_derived_convertible_proposals();
    }

    pub fn clear_convertible_snapshot(&mut self) {
        self.invalidate_convertible_desk_snapshot();
    }

    pub fn clear_convertible_desk_snapshot(&mut self) {
        self.invalidate_convertible_desk_snapshot();
    }

    pub fn convertible_desk_snapshot(&self) -> Option<&ConvertibleDeskSnapshot> {
        let snapshot = self
            .convertible_desk_snapshot
            .as_ref()
            .filter(|snapshot| snapshot.scenario == self.scenario)?;
        if self
            .convertible_snapshot_base_market
            .as_ref()
            .is_some_and(|bound| !ql_portfolio::same_market_snapshot(bound, &self.base_market))
            || self
                .convertible_snapshot_market
                .as_ref()
                .is_some_and(|bound| {
                    self.scenario != ScenarioKind::Normal
                        && !ql_portfolio::same_market_snapshot(bound, &self.scenario_market())
                })
        {
            return None;
        }
        Some(snapshot)
    }

    fn clear_stale_convertible_snapshots(&mut self, market: &MarketSnapshot) {
        let market_changed = self
            .convertible_snapshot_market
            .as_ref()
            .is_some_and(|bound| !ql_portfolio::same_market_snapshot(bound, market));
        let scenario_changed = self
            .convertible_desk_snapshot
            .as_ref()
            .is_some_and(|snapshot| snapshot.scenario != self.scenario);
        let base_changed = self
            .convertible_snapshot_base_market
            .as_ref()
            .is_some_and(|bound| !ql_portfolio::same_market_snapshot(bound, &self.base_market));
        if scenario_changed
            || base_changed
            || (market_changed && self.scenario != ScenarioKind::Normal)
        {
            self.invalidate_convertible_desk_snapshot();
        } else if market_changed {
            self.convertible_predeal_snapshot = None;
            self.clear_derived_convertible_proposals();
        }
    }

    pub(super) fn active_convertible_desk_snapshot(
        &mut self,
        market: &MarketSnapshot,
    ) -> Option<ConvertibleDeskSnapshot> {
        self.clear_stale_convertible_snapshots(market);
        self.convertible_desk_snapshot.clone()
    }
    /// Credit-sensitive telemetry bump shared by every live-metric wrapper.
    pub(super) fn scenario_credit_bump(&self) -> f64 {
        Self::scenario_credit_bump_for(self.scenario)
    }
    pub(super) fn scenario_credit_bump_for(scenario: ScenarioKind) -> f64 {
        match scenario {
            ScenarioKind::CreditWideningPlus100Bp => 0.01,
            ScenarioKind::StagflationPlus150Bp => 0.005,
            _ => 0.0,
        }
    }
    pub(super) fn scenario_market(&self) -> MarketSnapshot {
        self.scenario_market_with_status().0
    }

    pub(super) fn scenario_market_with_status(&self) -> (MarketSnapshot, bool) {
        // Normal deliberately follows the tiny intraday spot drift; stressed
        // scenarios are invariant across ticks and therefore use a constant
        // key.  The cache is interior-mutable because most pricing helpers are
        // intentionally shared (`&self`) read-only operations.
        let tick_key = if matches!(self.scenario, ScenarioKind::Normal) {
            self.tick
        } else {
            0
        };
        if let Some(entry) = self.market_cache.borrow().as_ref()
            && entry.scenario == self.scenario
            && entry.tick_key == tick_key
            && ql_portfolio::same_market_snapshot(&entry.base_market, &self.base_market)
        {
            return (entry.market.clone(), entry.adjusted);
        }
        let mut s = self.base_market.clone();
        let mut adjusted = sanitize_market_snapshot(&mut s);
        match self.scenario {
            ScenarioKind::Normal => s.eq_spot += self.tick as f64 * 0.0001,
            ScenarioKind::RatesPlus50Bp => {
                s.ois_quotes.iter_mut().for_each(|x| *x += 0.005);
                s.fwd_quotes.iter_mut().for_each(|x| *x += 0.005);
            }
            ScenarioKind::CurveInversion => {
                const TWIST: [f64; 3] = [0.0100, 0.0040, -0.0025];
                for (q, shift) in s.ois_quotes.iter_mut().zip(TWIST) {
                    *q += shift;
                }
                for (q, shift) in s.fwd_quotes.iter_mut().zip(TWIST) {
                    *q += shift;
                }
            }
            ScenarioKind::EquityCrashMinus15Pct => {
                s.eq_spot *= 0.85;
                s.heston_params.v0 *= 1.5;
                s.eq_vol *= 1.5_f64.sqrt();
            }
            ScenarioKind::CreditWideningPlus100Bp => {}
            ScenarioKind::StagflationPlus150Bp => {
                s.ois_quotes.iter_mut().for_each(|x| *x += 0.0025);
                for (_, z) in &mut s.inflation_quotes {
                    *z += 0.015;
                }
            }
        }
        adjusted |= sanitize_market_snapshot(&mut s);
        *self.market_cache.borrow_mut() = Some(MarketCacheEntry {
            scenario: self.scenario,
            tick_key,
            base_market: self.base_market.clone(),
            market: s.clone(),
            adjusted,
        });
        (s, adjusted)
    }
    pub(super) fn credit_metrics(
        &self,
        market: &MarketSnapshot,
        scenario: ScenarioKind,
    ) -> CreditMetricsValue {
        let (buckets, jtd, hz, npv, _) = self.credit_metrics_with_status(market, scenario);
        (buckets, jtd, hz, npv)
    }

    pub(super) fn credit_metrics_with_status(
        &self,
        market: &MarketSnapshot,
        scenario: ScenarioKind,
    ) -> CreditMetricsCacheValue {
        let key = CreditCacheKey {
            ref_date_serial: market.ref_date.0,
            ois_quotes: market.ois_quotes.map(ql_portfolio::canonical_f64_bits),
            scenario,
        };
        get_or_insert_cached(&self.credit_metrics_cache, key, || {
            let d = market.ref_date;
            let mats = [1.0, 2.0, 3.0, 5.0, 10.0];
            let quotes: Vec<_> = mats
                .iter()
                .enumerate()
                .map(|(i, &maturity_years)| CdsQuote {
                    maturity_years,
                    par_spread: 0.01 + i as f64 * 0.001 + Self::scenario_credit_bump_for(scenario),
                })
                .collect();
            let (curves, mut used_fallback) = self.active_curve_system_with_status(market);
            let active_ois = &curves.curves[0];
            let mut discount = DiscountCurve::new(
                d,
                mats.to_vec(),
                mats.iter()
                    .map(|&t| active_ois.discount_factor(t).val())
                    .collect(),
            );
            let calibrated = CalibratedCreditCurve::bootstrap(d, discount.clone(), 0.4, &quotes)
                .unwrap_or_else(|_| {
                    used_fallback = true;
                    let default_curves =
                        ql_portfolio::build_curve_system(&with_default_curves(market));
                    discount = DiscountCurve::new(
                        d,
                        mats.to_vec(),
                        mats.iter()
                            .map(|&t| default_curves.curves[0].discount_factor(t).val())
                            .collect(),
                    );
                    CalibratedCreditCurve::bootstrap(d, discount.clone(), 0.4, &quotes)
                        .expect("default workstation credit calibration")
                });
            let cds = CreditDefaultSwap {
                side: ProtectionSide::Buyer,
                notional: 1_000_000.0,
                running_spread: 0.005,
                recovery_rate: 0.4,
                payment_times: (1..=20).map(|i| i as f64 / 4.0).collect(),
                accrual_fractions: vec![0.25; 20],
            };
            let (_, cs01) = calibrated.value_and_par_cs01(|curve| {
                let dc = discount.to_ad_curve(
                    &discount
                        .discounts
                        .iter()
                        .map(|&x| ql_ad::TapeVar::from_f64(x))
                        .collect::<Vec<_>>(),
                );
                IsdaCdsEngine::price(&cds, &dc, curve).npv
            });
            let labels = ["1Y", "2Y", "3Y", "5Y", "10Y"];
            let buckets = Arc::new(
                cs01.iter()
                    .zip(labels)
                    .map(|(x, label)| (label.to_string(), *x))
                    .collect(),
            );
            let jtd = CalibratedCreditCurve::jump_to_default(&cds, 0.0);
            let cds_npv = IsdaCdsEngine::price(&cds, &discount, &calibrated.curve).npv;
            (
                buckets,
                jtd,
                calibrated.curve.hazard_rates.iter().sum(),
                cds_npv,
                used_fallback,
            )
        })
    }

    fn bootstrap_inflation_curve(
        &self,
        market: &MarketSnapshot,
        scenario: ScenarioKind,
        pillars: &[(f64, f64)],
    ) -> InflationCacheValue {
        let d = market.ref_date;
        let (curves, mut used_fallback) = self.active_curve_system_with_status(market);
        let active_ois = &curves.curves[0];
        let discount = DiscountCurve::new(
            d,
            pillars.iter().map(|&(t, _)| t).collect(),
            pillars
                .iter()
                .map(|&(t, _)| active_ois.discount_factor(t).val())
                .collect(),
        );
        let quote_bump = scenario_inflation_quote_bump(market, scenario);
        let quotes: Vec<_> = pillars
            .iter()
            .map(|&(t, base)| {
                let raw = base + quote_bump;
                let clamped = finite_clamp(raw, -1.0 + 1e-4, 5.0, base);
                used_fallback |= clamped != raw;
                (t, clamped)
            })
            .collect();
        let seasonality = Self::workstation_seasonality();
        let curve = CalibratedInflationCurve::bootstrap_with_seasonality(
            d,
            100.0,
            discount.clone(),
            &quotes,
            Some(seasonality),
        )
        .or_else(|_| {
            used_fallback = true;
            let fallback_quotes: Vec<_> = pillars.to_vec();
            CalibratedInflationCurve::bootstrap_with_seasonality(
                d,
                100.0,
                discount.clone(),
                &fallback_quotes,
                Some(seasonality),
            )
        })
        .expect("default workstation inflation pillars");
        (discount, curve, used_fallback)
    }

    pub(super) fn inflation_metrics(
        &self,
        market: &MarketSnapshot,
        scenario: ScenarioKind,
    ) -> (f64, f64) {
        let (delta, npv, _) = self.inflation_metrics_with_status(market, scenario);
        (delta, npv)
    }

    pub(super) fn inflation_metrics_with_status(
        &self,
        market: &MarketSnapshot,
        scenario: ScenarioKind,
    ) -> InflationMetricsCacheValue {
        let key = InflationCacheKey::from_market(market, scenario);
        get_or_insert_cached(&self.inflation_metrics_cache, key, || {
            let (discount, curve, used_fallback) = self.bootstrap_inflation_curve(
                market,
                scenario,
                &[(1.0, 0.02), (2.0, 0.022), (5.0, 0.025)],
            );
            let swap = ZeroCouponInflationSwap {
                notional: 1_000_000.0,
                fixed_rate: 0.021,
                maturity_years: 3.0,
                target_month: Some(7),
                pay_fixed: true,
            };
            let (npv, delta) = curve.value_and_par_inflation_delta(|c| {
                let dc = discount.to_ad_curve(
                    &discount
                        .discounts
                        .iter()
                        .map(|&x| ql_ad::TapeVar::from_f64(x))
                        .collect::<Vec<_>>(),
                );
                swap.npv(&dc, c)
            });
            (delta.iter().sum::<f64>() * 1e-4, npv, used_fallback)
        })
    }

    fn workstation_seasonality() -> MultiplicativeSeasonality {
        let mut factors = [1.0; 12];
        for (i, factor) in factors.iter_mut().enumerate().take(11) {
            *factor = 1.0 + 0.006 * (i as f64 - 5.5) / 5.5;
        }
        factors[11] = 1.0 / factors[..11].iter().product::<f64>();
        MultiplicativeSeasonality::new(factors).expect("seasonality")
    }

    pub(super) fn inflation_calibration(
        &self,
        market: &MarketSnapshot,
        scenario: ScenarioKind,
    ) -> (DiscountCurve<f64>, CalibratedInflationCurve) {
        let key = InflationCacheKey::from_market(market, scenario);
        let (discount, curve, _) = get_or_insert_cached(&self.inflation_cache, key, || {
            self.bootstrap_inflation_curve(
                market,
                scenario,
                &[(1.0, 0.02), (2.0, 0.022), (5.0, 0.025), (10.0, 0.027)],
            )
        });
        (discount, curve)
    }

    pub(super) fn active_curve_system(
        &self,
        market: &MarketSnapshot,
    ) -> Arc<ql_curves::CalibratedCurveSystem> {
        self.active_curve_system_with_status(market).0
    }

    pub(super) fn active_curve_system_with_status(
        &self,
        market: &MarketSnapshot,
    ) -> (Arc<ql_curves::CalibratedCurveSystem>, bool) {
        if let Some(cached) = self.dag.cached_curve_system(market) {
            return (cached, false);
        }
        match ql_portfolio::try_build_curve_system_typed(market) {
            Ok(curves) => (curves, false),
            Err(_) => {
                let fallback = with_default_curves(market);
                let curves = self
                    .dag
                    .cached_curve_system(&fallback)
                    .unwrap_or_else(|| ql_portfolio::build_curve_system(&fallback));
                (curves, true)
            }
        }
    }

    pub(super) fn exposure_cube_for_snapshot(
        &self,
        market: &MarketSnapshot,
    ) -> Arc<ql_xva::NpvCube<f64>> {
        let key = ExposureCacheKey::from_market(market);
        get_or_insert_cached(&self.exposure_cache, key, || {
            Arc::new(self.exposure_cube_for_market(market))
        })
    }

    pub(super) fn hw1f_exposure_setup(
        market: &MarketSnapshot,
        sigma: f64,
    ) -> (FlatForwardCurve<f64>, HullWhite1F<f64>, NettingSetSwap) {
        (
            FlatForwardCurve::new(market.ref_date, market.ois_quotes[0]),
            HullWhite1F { a: 0.05, sigma },
            Self::workstation_netting_set_swap(market.ois_quotes[1]),
        )
    }

    pub(super) fn exposure_cube_for_market(&self, market: &MarketSnapshot) -> ql_xva::NpvCube<f64> {
        let (curve, model, swap) = Self::hw1f_exposure_setup(market, 0.01 + 0.25 * market.eq_vol);
        let times: [f64; 16] = std::array::from_fn(|k| (k + 1) as f64 * 5.0 / 16.0);
        simulate_hw1f_exposure_cube(&model, &curve, &[swap], &times, 64, 17)
    }

    pub(super) fn xva_metrics(
        &self,
        market: &MarketSnapshot,
        scenario: ScenarioKind,
    ) -> (f64, f64, f64) {
        let key = XvaCacheKey {
            ref_date_serial: market.ref_date.0,
            ois0: ql_portfolio::canonical_f64_bits(market.ois_quotes[0]),
            ois1: ql_portfolio::canonical_f64_bits(market.ois_quotes[1]),
            scenario,
        };
        get_or_insert_cached(&self.xva_metrics_cache, key, || {
            let (curve, model, swap) = Self::hw1f_exposure_setup(market, 0.01);
            let cube =
                simulate_hw1f_exposure_cube(&model, &curve, &[swap], &[1.0, 2.0, 3.0, 4.0], 32, 17);
            let hazard = 0.02 + Self::scenario_credit_bump_for(scenario);
            let report = compute_xva(&cube, &curve, None, hazard, 0.6, 0.015, 0.6, 0.005);
            (report.cva.val(), report.dva.val(), report.fva.val())
        })
    }

    pub(super) fn mva_metric(&self, market: &MarketSnapshot) -> f64 {
        let key = ExposureCacheKey::from_market(market);
        get_or_insert_cached(&self.mva_cache, key, || {
            let (curve, model, swap) =
                Self::hw1f_exposure_setup(market, 0.01 + 0.25 * market.eq_vol);
            let times: [f64; 12] = std::array::from_fn(|k| (k + 1) as f64 * 5.0 / 12.0);
            ql_xva::compute_chebyshev_dim_and_mva(&model, &curve, &[swap], &times, 64, 6, 0.01, 29)
                .mva
        })
    }
}

impl Default for DeskWorkstation {
    fn default() -> Self {
        Self::new()
    }
}

/// An opt-in proposal view. The live non-market context is independent of the
/// installed immutable snapshot; no legacy workstation fields are changed.
pub struct SaCvaWorkstationV16 {
    inner: DeskWorkstation,
    current_context: Arc<ql_portfolio::SaCvaCollateralContextV16>,
    installed: Option<Arc<crate::SaCvaQuoteSnapshotV16>>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaCvaAvailabilityV16 {
    Unavailable,
    Proposal,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaWorkstationFrameV16 {
    pub legacy: WorkstationFrameData,
    pub snapshot: Option<Arc<crate::SaCvaQuoteSnapshotV16>>,
    pub availability: SaCvaAvailabilityV16,
}
impl DeskWorkstation {
    pub fn with_sa_cva_context_v16(
        self,
        context: ql_portfolio::SaCvaCollateralContextV16,
    ) -> SaCvaWorkstationV16 {
        SaCvaWorkstationV16 {
            inner: self,
            current_context: Arc::new(context),
            installed: None,
        }
    }

    pub fn with_sa_cva_context(
        self,
        context: ql_portfolio::SaCvaCollateralContext,
    ) -> SaCvaWorkstation {
        self.with_sa_cva_context_v16(context)
    }
}
impl SaCvaWorkstationV16 {
    pub fn current_context(&self) -> &ql_portfolio::SaCvaCollateralContextV16 {
        &self.current_context
    }
    pub fn replace_context(&mut self, context: ql_portfolio::SaCvaCollateralContextV16) {
        self.clear();
        self.current_context = Arc::new(context);
    }
    pub fn install(&mut self, snapshot: crate::SaCvaQuoteSnapshotV16) -> Result<(), &'static str> {
        let market = self.inner.scenario_market();
        if snapshot.context() != self.current_context.as_ref()
            || snapshot.scenario() != self.inner.scenario
            || !ql_portfolio::same_market_snapshot(snapshot.market_binding(), &market)
        {
            return Err("SA-CVA proposal differs from live context/market");
        }
        self.installed = Some(Arc::new(snapshot));
        Ok(())
    }
    pub fn snapshot(&self) -> Option<&crate::SaCvaQuoteSnapshotV16> {
        self.installed.as_deref()
    }
    pub fn clear(&mut self) {
        self.installed = None;
    }
    pub fn inner(&self) -> &DeskWorkstation {
        &self.inner
    }
    pub fn into_inner(self) -> DeskWorkstation {
        self.inner
    }
    pub fn update_workstation<R>(&mut self, update: impl FnOnce(&mut DeskWorkstation) -> R) -> R {
        self.clear();
        update(&mut self.inner)
    }
    pub fn set_scenario(&mut self, scenario: ScenarioKind) {
        if self.inner.scenario != scenario {
            self.clear();
        }
        self.inner.set_scenario(scenario);
    }
    pub fn step_tick(&mut self) -> SaCvaWorkstationFrameV16 {
        if self.inner.scenario == ScenarioKind::Normal {
            self.clear();
        }
        let legacy = self.inner.step_tick();
        if self.installed.as_ref().is_some_and(|s| {
            s.scenario() != legacy.scenario
                || !ql_portfolio::same_market_snapshot(s.market_binding(), &legacy.market)
        }) {
            self.clear();
        }
        let availability = if self.installed.is_some() {
            SaCvaAvailabilityV16::Proposal
        } else {
            SaCvaAvailabilityV16::Unavailable
        };
        SaCvaWorkstationFrameV16 {
            legacy,
            snapshot: self.installed.clone(),
            availability,
        }
    }
    pub fn render_dashboard(&self, frame: &SaCvaWorkstationFrameV16, ansi_color: bool) -> String {
        let mut text = self.inner.render_dashboard(&frame.legacy, ansi_color);
        if let Some(s) = &frame.snapshot {
            text.push_str(&s.render_panel());
        } else {
            text.push_str("\nSA-CVA V16 proposal unavailable (not installed or invalidated)\n");
        }
        text
    }
}

macro_rules! impl_frtb_proposal_workstation {
    (
        $(#[$doc:meta])*
        struct $name:ident;
        context = $context:ty;
        snapshot = $snapshot:ty;
        error = $error:ty;
        frame = $frame:path;
        availability = $availability:path;
        with_context = $with_ctx:ident;
        install_err = $install_err:literal;
        unavailable_msg = $unavailable_msg:literal;
    ) => {
        $(#[$doc])*
        pub struct $name {
            inner: DeskWorkstation,
            current_context: Arc<$context>,
            installed: Option<Arc<$snapshot>>,
        }

        impl DeskWorkstation {
            pub fn $with_ctx(self, context: $context) -> $name {
                $name {
                    inner: self,
                    current_context: Arc::new(context),
                    installed: None,
                }
            }
        }

        impl $name {
            pub fn current_context(&self) -> &$context {
                &self.current_context
            }

            pub fn replace_context(&mut self, context: $context) {
                self.clear();
                self.current_context = Arc::new(context);
            }

            pub fn install(&mut self, snapshot: $snapshot) -> Result<(), $error> {
                let market = self.inner.scenario_market();
                if snapshot.context() != self.current_context.as_ref()
                    || snapshot.scenario() != self.inner.scenario
                    || snapshot.parameter_version() != self.current_context.parameter_version
                    || snapshot.context().as_of != market.ref_date
                    || !ql_portfolio::same_market_snapshot(snapshot.market_binding(), &market)
                {
                    return Err($install_err);
                }
                self.installed = Some(Arc::new(snapshot));
                Ok(())
            }

            pub fn snapshot(&self) -> Option<&$snapshot> {
                self.installed.as_deref()
            }

            pub fn clear(&mut self) {
                self.installed = None;
            }

            pub fn inner(&self) -> &DeskWorkstation {
                &self.inner
            }

            pub fn into_inner(self) -> DeskWorkstation {
                self.inner
            }

            pub fn update_workstation<R>(
                &mut self,
                update: impl FnOnce(&mut DeskWorkstation) -> R,
            ) -> R {
                self.clear();
                update(&mut self.inner)
            }

            pub fn set_scenario(&mut self, scenario: ScenarioKind) {
                self.clear();
                self.inner.set_scenario(scenario);
            }

            pub fn step_tick(&mut self) -> $frame {
                self.clear();
                let legacy = self.inner.step_tick();
                $frame {
                    legacy,
                    snapshot: None,
                    availability: <$availability>::Unavailable,
                }
            }

            pub fn render_dashboard(&self, frame: &$frame, ansi_color: bool) -> String {
                let mut text = self.inner.render_dashboard(&frame.legacy, ansi_color);
                if let Some(s) = &frame.snapshot {
                    text.push_str(&s.render_panel());
                } else {
                    text.push_str($unavailable_msg);
                }
                text
            }
        }
    };
}

impl_frtb_proposal_workstation! {
    /// Opt-in proposal view for Basel MAR21/MAR23 FRTB-SbM and CRE54 QCCP clearing capital.
    ///
    /// The live non-market context is independent of any installed immutable proposal,
    /// and every tick, scenario change, context replacement, or workstation mutation
    /// clears the proposal before mutating live state.
    struct FrtbQccpWorkstationV17;
    context = ql_portfolio::QccpClearingFrtbContextV17;
    snapshot = crate::FrtbQccpQuoteSnapshotV17;
    error = &'static str;
    frame = crate::FrtbQccpWorkstationFrameV17;
    availability = crate::FrtbQccpAvailabilityV17;
    with_context = with_frtb_qccp_context_v17;
    install_err = "FRTB/QCCP proposal differs from live context/market";
    unavailable_msg = "\nFRTB/QCCP V17 proposal unavailable (not installed or invalidated)\n";
}

impl DeskWorkstation {
    pub fn with_frtb_qccp_context(
        self,
        context: ql_portfolio::QccpClearingFrtbContext,
    ) -> FrtbQccpWorkstation {
        self.with_frtb_qccp_context_v17(context)
    }
}

pub use self::{
    FrtbQccpWorkstationV17 as FrtbQccpWorkstation, SaCvaAvailabilityV16 as SaCvaAvailability,
    SaCvaWorkstationFrameV16 as SaCvaWorkstationFrame, SaCvaWorkstationV16 as SaCvaWorkstation,
};

impl_frtb_proposal_workstation! {
    /// Opt-in proposal view for unified Basel `MAR21/MAR22/MAR23` `FRTB-SA` (`SbM + RRAO + DRC`)
    /// and `CRE54` / NFRA `QCCP` central-clearing capital.
    ///
    /// The live non-market context is independent of any installed immutable proposal,
    /// and every tick, scenario change, context replacement, or workstation mutation
    /// clears the proposal before mutating live state.
    struct FrtbDrcWorkstation;
    context = ql_portfolio::QccpClearingFrtbContext;
    snapshot = crate::FrtbDrcQuoteSnapshot;
    error = crate::FrtbDrcQuoteSnapshotError;
    frame = crate::FrtbDrcWorkstationFrame;
    availability = crate::FrtbDrcAvailability;
    with_context = with_frtb_drc_context;
    install_err = "FRTB-DRC/QCCP proposal differs from live context/market";
    unavailable_msg = "\nFRTB-SA/DRC/QCCP proposal unavailable (not installed or invalidated)\n";
}

impl_frtb_proposal_workstation! {
    /// Opt-in proposal view for unified Basel `MAR21/MAR22` `FRTB-CTP`, `MAR30–MAR33` `FRTB-IMA/SA`
    /// desk election, `MAR31/MAR33` `NMRF` vendor subscription, and `CRE54` `QCCP` clearing capital.
    ///
    /// The live non-market context is independent of any installed immutable proposal,
    /// and every tick, scenario change, context replacement, or workstation mutation
    /// clears the proposal before mutating live state.
    struct FrtbCtpImaWorkstation;
    context = ql_portfolio::QccpClearingFrtbContext;
    snapshot = crate::FrtbCtpImaQuoteSnapshot;
    error = crate::FrtbCtpImaQuoteSnapshotError;
    frame = crate::FrtbCtpImaWorkstationFrame;
    availability = crate::FrtbCtpImaAvailability;
    with_context = with_frtb_ctp_ima_context;
    install_err = "FRTB-CTP-IMA/QCCP proposal differs from live context/market";
    unavailable_msg = "\nFRTB-CTP/IMA/QCCP proposal unavailable (not installed or invalidated)\n";
}
