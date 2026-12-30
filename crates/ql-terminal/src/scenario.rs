use crate::TabId;
use ql_math::scaled_math::mul_ratio;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ScenarioKind {
    Normal,
    RatesPlus50Bp,
    CurveInversion,
    EquityCrashMinus15Pct,
    CreditWideningPlus100Bp,
    StagflationPlus150Bp,
}
impl ScenarioKind {
    #[allow(non_upper_case_globals)]
    pub const RatesParallelPlus50Bp: Self = Self::RatesPlus50Bp;
    #[allow(non_upper_case_globals)]
    pub const VolShockPlus5Pts: Self = Self::EquityCrashMinus15Pct;
    #[allow(non_upper_case_globals)]
    pub const CreditSpreadWidening100Bp: Self = Self::CreditWideningPlus100Bp;
    pub fn next(self) -> Self {
        match self {
            Self::Normal => Self::RatesPlus50Bp,
            Self::RatesPlus50Bp => Self::CurveInversion,
            Self::CurveInversion => Self::EquityCrashMinus15Pct,
            Self::EquityCrashMinus15Pct => Self::CreditWideningPlus100Bp,
            Self::CreditWideningPlus100Bp => Self::StagflationPlus150Bp,
            Self::StagflationPlus150Bp => Self::Normal,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Normal => "NORMAL",
            Self::RatesPlus50Bp => "RATES +50BP",
            Self::CurveInversion => "CURVE INVERSION",
            Self::EquityCrashMinus15Pct => "EQUITY -15%",
            Self::CreditWideningPlus100Bp => "CREDIT +100BP",
            Self::StagflationPlus150Bp => "STAGFLATION +150BP",
        }
    }
}
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ChartMode {
    YieldAndInflationCurves,
    RoughHestonAndFxSmiles,
    XvaExposureProfile,
}
impl ChartMode {
    pub fn next(self) -> Self {
        match self {
            Self::YieldAndInflationCurves => Self::RoughHestonAndFxSmiles,
            Self::RoughHestonAndFxSmiles => Self::XvaExposureProfile,
            Self::XvaExposureProfile => Self::YieldAndInflationCurves,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::YieldAndInflationCurves => "Yield & Inflation Curves",
            Self::RoughHestonAndFxSmiles => "Rough Heston & FX Smiles",
            Self::XvaExposureProfile => "XVA Exposure Profile",
        }
    }
}

/// Frozen, opt-in CCB desk diagnostics.  The snapshot is deliberately
/// separate from the synthetic legacy book totals so hazard and CDS quote
/// sensitivities cannot be mixed or counted twice.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleDeskSnapshot {
    pub as_of: ql_time::Date,
    pub scenario: ScenarioKind,
    pub model: String,
    pub risk_method: String,
    pub currency: ccb::Currency,
    pub face_per_unit: f64,
    pub signed_face_notional: f64,
    pub net_face_notional: f64,
    pub gross_face_notional: f64,
    pub total_cash_pv: f64,
    /// Typed, position-ordered detail behind the optional frontier display labels.
    pub frontier_analysis: Option<std::sync::Arc<ql_portfolio::ConvertibleBookFrontierValuation>>,
    pub netting_set_xva: Option<std::sync::Arc<ql_portfolio::ConvertibleNettingSetXvaReport>>,
    pub netting_set_xva_risk:
        Option<std::sync::Arc<ql_portfolio::ConvertibleNettingSetXvaRiskReport>>,
    /// Financial identity supplied by the desk's resolved book, not inferred from aggregate faces.
    pub netting_trade_bindings:
        Option<std::sync::Arc<Vec<ql_portfolio::ConvertibleNettingTradeBinding>>>,
    pub dirty_price_per_100: f64,
    pub clean_price_per_100: f64,
    pub accrued_interest_per_100: f64,
    pub hazard_cs01_per_bp: f64,
    pub cds_quote_cs01_per_bp: Option<f64>,
    pub calibration_rank: Option<usize>,
    pub calibration_converged: Option<bool>,
    pub governance_action: Option<String>,
    pub structural_comparison_basis: Option<String>,
    pub lsmc_standard_error: Option<f64>,
}

/// Additive wrapper preserves the public `ConvertibleDeskSnapshot` literal contract.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleMarginDeskSnapshot {
    pub snapshot: ConvertibleDeskSnapshot,
    pub margin_risk: std::sync::Arc<ql_portfolio::ConvertibleNettingSetMarginRiskReport>,
}
impl ConvertibleMarginDeskSnapshot {
    pub fn margin_risk_rows(&self) -> Vec<(String, String)> {
        let m = &self.margin_risk;
        vec![
            (
                "SensitivityDeltaProxy MVA / exogenous KVA (cash)".into(),
                format!("{} / {}", m.mva, m.kva),
            ),
            (
                "Dynamic total cost / all-in (MVA counted once)".into(),
                format!("{} / {}", m.total_cost, m.all_in_value),
            ),
        ]
    }
}

fn same_book_amount(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 16. * f64::EPSILON * a.abs().max(b.abs())
}

impl ConvertibleDeskSnapshot {
    pub(crate) fn valid_display_labels(&self) -> bool {
        !self.model.trim().is_empty()
            && !self.risk_method.trim().is_empty()
            && [
                Some(self.model.as_str()),
                Some(self.risk_method.as_str()),
                self.governance_action.as_deref(),
                self.structural_comparison_basis.as_deref(),
            ]
            .into_iter()
            .flatten()
            .all(|label| !label.contains(char::is_control))
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.valid_display_labels()
            || [
                self.face_per_unit,
                self.signed_face_notional,
                self.net_face_notional,
                self.gross_face_notional,
                self.total_cash_pv,
                self.dirty_price_per_100,
                self.clean_price_per_100,
                self.accrued_interest_per_100,
                self.hazard_cs01_per_bp,
            ]
            .iter()
            .any(|x| !x.is_finite())
            || self.face_per_unit <= 0.0
            || self.gross_face_notional < self.net_face_notional.abs()
            || self.signed_face_notional != self.net_face_notional
            || self.cds_quote_cs01_per_bp.is_some_and(|x| !x.is_finite())
            || self
                .lsmc_standard_error
                .is_some_and(|x| !x.is_finite() || x < 0.0)
        {
            return Err("invalid convertible desk fields");
        }
        let denominator = if self.net_face_notional == 0.0 {
            self.gross_face_notional
        } else {
            self.net_face_notional
        };
        let dirty = if denominator == 0.0 {
            0.0
        } else {
            mul_ratio(100., self.total_cash_pv, denominator)
        };
        // A quoted clean price can differ by one rounding. Check the
        // accrued amount as well when subtraction cancels the clean price.
        let clean = self.dirty_price_per_100 - self.accrued_interest_per_100;
        if ((clean - self.clean_price_per_100).abs()
            > f64::EPSILON * self.clean_price_per_100.abs()
            && !same_book_amount(
                self.dirty_price_per_100 - self.clean_price_per_100,
                self.accrued_interest_per_100,
            ))
            || !same_book_amount(self.dirty_price_per_100, dirty)
            || (self.gross_face_notional == 0.0
                && (self.total_cash_pv != 0.0 || self.accrued_interest_per_100 != 0.0))
        {
            return Err("inconsistent convertible cash/per-100 normalization");
        }
        if let Some(frontier) = &self.frontier_analysis {
            let b = &frontier.book;
            if b.valuation_date != self.as_of
                || b.currency != self.currency
                || !same_book_amount(b.net_face_notional, self.net_face_notional)
                || !same_book_amount(b.gross_face_notional, self.gross_face_notional)
                || !same_book_amount(b.total_cash_pv, self.total_cash_pv)
            {
                return Err("frontier report differs from desk book");
            }
        }
        if let Some(report) = &self.netting_set_xva {
            self.clone().with_netting_set_xva(report.clone())?;
        }
        if let Some(report) = &self.netting_set_xva_risk {
            self.clone().with_netting_set_xva_risk(report.clone())?;
        }
        Ok(())
    }

    pub fn with_netting_set_xva(
        mut self,
        report: std::sync::Arc<ql_portfolio::ConvertibleNettingSetXvaReport>,
    ) -> Result<Self, &'static str> {
        report
            .validate()
            .map_err(|_| "invalid netting XVA report")?;
        if !(self.total_cash_pv - report.total_xva()).is_finite() {
            return Err("netting all-in desk value overflow");
        }
        if let Some(bindings) = &self.netting_trade_bindings
            && !report.trade_cva_contributions.is_empty()
            && (bindings.len() != report.trade_cva_contributions.len()
                || bindings
                    .iter()
                    .zip(&report.trade_cva_contributions)
                    .any(|(a, b)| {
                        a.trade_id != b.trade_id || a.signed_face_notional != b.signed_face_notional
                    }))
        {
            return Err("netting trade identities do not match the bound book");
        }
        if report.gross_face_notional < report.net_face_notional.abs()
            || self.as_of != report.as_of
            || self.currency != report.currency
            || !same_book_amount(self.net_face_notional, report.net_face_notional)
            || !same_book_amount(self.gross_face_notional, report.gross_face_notional)
        {
            return Err("netting XVA does not match snapshot date, currency or book notionals");
        }
        self.netting_set_xva_risk = None;
        self.netting_set_xva = Some(report);
        Ok(self)
    }

    /// Bind the ordered live book before attaching model risk; changing it invalidates XVA payloads.
    pub fn with_netting_set_trades(
        mut self,
        trades: &[ql_portfolio::ConvertibleNettingSetTradeSpec<'_>],
    ) -> Result<Self, &'static str> {
        let (net, gross) = ql_portfolio::ConvertibleNettingSetTradeSpec::face_totals(trades)
            .map_err(|_| "netting book does not match desk identity/notionals")?;
        if trades.is_empty()
            || net != self.net_face_notional
            || gross != self.gross_face_notional
            || trades.iter().any(|t| {
                t.prepared.contract().valuation_date != self.as_of
                    || t.prepared.market().currency != self.currency
            })
        {
            return Err("netting book does not match desk identity/notionals");
        }
        self.netting_trade_bindings =
            Some(std::sync::Arc::new(trades.iter().map(Into::into).collect()));
        self.netting_set_xva = None;
        self.netting_set_xva_risk = None;
        Ok(self)
    }

    pub fn with_netting_set_xva_risk(
        mut self,
        report: std::sync::Arc<ql_portfolio::ConvertibleNettingSetXvaRiskReport>,
    ) -> Result<Self, &'static str> {
        report
            .validate()
            .map_err(|_| "invalid netting XVA risk report")?;
        if self
            .netting_trade_bindings
            .as_deref()
            .is_none_or(|b| *b != report.trade_bindings)
        {
            return Err("netting risk requires the same typed resolved book binding");
        }
        if self
            .netting_set_xva
            .as_ref()
            .is_some_and(|base| **base != report.base)
        {
            return Err("netting risk base differs from attached XVA");
        }
        self = self.with_netting_set_xva(std::sync::Arc::new(report.base.clone()))?;
        self.netting_set_xva_risk = Some(report);
        Ok(self)
    }

    /// Opt-in nonregulatory sensitivity-IM and exogenous capital. Validate the
    /// complete typed binding before replacing any installed payload.
    pub fn with_netting_set_margin_risk(
        mut self,
        report: std::sync::Arc<ql_portfolio::ConvertibleNettingSetMarginRiskReport>,
    ) -> Result<ConvertibleMarginDeskSnapshot, &'static str> {
        report
            .validate()
            .map_err(|_| "invalid dynamic margin/capital report")?;
        if self
            .netting_trade_bindings
            .as_deref()
            .is_none_or(|b| *b != report.xva_risk.trade_bindings)
        {
            return Err("margin risk requires the same typed resolved book binding");
        }
        self.netting_set_xva = None;
        self = self.with_netting_set_xva_risk(std::sync::Arc::new(report.xva_risk.clone()))?;
        Ok(ConvertibleMarginDeskSnapshot {
            snapshot: self,
            margin_risk: report,
        })
    }

    /// Frozen, separately labelled diagnostics; never added to legacy DAG Greeks or totals.
    pub fn netting_risk_rows(&self) -> Vec<(String, String)> {
        let Some(r) = &self.netting_set_xva_risk else {
            return Vec::new();
        };
        let mut rows = vec![
            (
                "Frozen netting CVA / DVA / FVA (cash)".into(),
                format!("{} / {} / {}", r.base.cva, r.base.dva, r.base.fva),
            ),
            (
                "Risk scope / exercise".into(),
                format!("{:?} / {:?}", r.scope, r.exercise_semantics),
            ),
            (
                "Direct calls / outside-domain queries".into(),
                format!(
                    "{} / {}",
                    r.work.direct_fallback_calls, r.work.out_of_domain_queries
                ),
            ),
        ];
        for s in &r.sensitivities {
            use ql_portfolio::NettingXvaRiskFactor as F;
            let (unit, scale) = match s.factor {
                F::IssuerParallelHazard { .. } | F::CounterpartyBaseHazard | F::OwnHazardRate => {
                    ("per hazard bp", 1e-4)
                }
                F::DomesticParallelZeroRate
                | F::BorrowFundingSpread
                | F::LendFundingSpread
                | F::ImFundingSpread
                | F::CapitalCostRate => ("per rate/spread bp", 1e-4),
                F::LogSpot { .. } => ("per log spot", 1.0),
                F::EquityFlatVolatility { .. } => ("per volatility point", 0.01),
            };
            rows.push((
                format!("{:?} ({unit}, {:?})", s.factor, s.status),
                format!(
                    "CVA/DVA/FCA/FBA/IMFC/FVA: {:?}; conditional SE: {:?}",
                    s.derivative.map(|x| x.scaled(scale).components()),
                    s.standard_error.map(|x| x.scaled(scale).components())
                ),
            ));
        }
        for a in &r.allocations {
            rows.push((
                format!(
                    "{} per-face marginal / signed Euler / removal ({:?})",
                    a.trade_id, a.status
                ),
                format!(
                    "{:?} / {:?} / {:?}",
                    a.marginal_per_face.components(),
                    a.euler.map(|x| x.components()),
                    a.removal.map(|x| x.components())
                ),
            ));
        }
        rows
    }

    pub(crate) fn set_frontier_analysis(
        &mut self,
        analysis: std::sync::Arc<ql_portfolio::ConvertibleBookFrontierValuation>,
    ) {
        if let Some(calibration) = &analysis.calibration {
            self.calibration_rank = Some(calibration.report.data_jacobian_rank);
            self.calibration_converged = Some(calibration.report.converged);
            self.risk_method = format!("same-model bump; panel {}", calibration.quote_risk_status);
        }
        let mut bases = Vec::new();
        let mut actions = Vec::new();
        for (i, frontier) in analysis.frontier.iter().enumerate() {
            let Some(frontier) = frontier else { continue };
            if let Some(c) = &frontier.comparison {
                bases.push(format!(
                    "position {i} {}: {:+.6} {:?} vs {}; {:?}",
                    frontier.engine,
                    c.signed_cash_basis,
                    self.currency,
                    c.baseline,
                    frontier.state_mode
                ));
            } else if let Err(reason) = &frontier.report {
                bases.push(format!(
                    "position {i} {} unavailable: {reason}",
                    frontier.engine
                ));
            }
            if let Ok(ql_portfolio::ConvertibleFrontierReport::GovernanceGame {
                config,
                result,
                reference,
            }) = &frontier.report
            {
                if let Err(reason) = reference {
                    bases.push(format!(
                        "position {i} governance reference unavailable: {reason}"
                    ));
                }
                actions.push(format!("position {i}: issuer {:?}, holder {:?}; EGM {}; waiver {:?}; {:?}; bounded exact grid",
                    result.initial_issuer_action, result.initial_holder_action,
                    result.egm_reset_approved_at_spot, result.optimal_waiver_days_at_spot, config.issuer_objective));
            }
            if let Ok(ql_portfolio::ConvertibleFrontierReport::EndogenousBpsReset(result)) =
                &frontier.report
            {
                actions.push(format!("position {i}: issuer {:?}, holder {:?}; EGM {}; BPS floor {:.6}; reset probability {:.6}",
                    result.initial_issuer_action, result.initial_holder_action,
                    result.egm_reset_approved_at_spot, result.initial_statutory_floor,
                    result.reset_approval_probability));
            }
        }
        self.structural_comparison_basis = (!bases.is_empty()).then(|| bases.join("; "));
        self.governance_action = (!actions.is_empty()).then(|| actions.join("; "));
        self.frontier_analysis = Some(analysis);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        as_of: ql_time::Date,
        scenario: ScenarioKind,
        model: impl Into<String>,
        risk_method: impl Into<String>,
        currency: ccb::Currency,
        face_per_unit: f64,
        signed_face_notional: f64,
        dirty_price_per_100: f64,
        accrued_interest_per_100: f64,
        hazard_cs01_per_bp: f64,
    ) -> Self {
        Self {
            as_of,
            scenario,
            model: model.into(),
            risk_method: risk_method.into(),
            currency,
            face_per_unit,
            signed_face_notional,
            net_face_notional: signed_face_notional,
            gross_face_notional: signed_face_notional.abs(),
            total_cash_pv: mul_ratio(signed_face_notional, dirty_price_per_100, 100.),
            frontier_analysis: None,
            netting_set_xva: None,
            netting_set_xva_risk: None,
            netting_trade_bindings: None,
            dirty_price_per_100,
            clean_price_per_100: dirty_price_per_100 - accrued_interest_per_100,
            accrued_interest_per_100,
            hazard_cs01_per_bp,
            cds_quote_cs01_per_bp: None,
            calibration_rank: None,
            calibration_converged: None,
            governance_action: None,
            structural_comparison_basis: None,
            lsmc_standard_error: None,
        }
    }

    /// Legacy cash constructor: accrued_cash is PER UNIT, cash_pv is the whole book.
    /// With no gross notional supplied, zero-net displays use one face unit.
    /// Book callers should use try_from_book_cash with their actual gross face.
    #[allow(clippy::too_many_arguments)]
    pub fn from_cash(
        as_of: ql_time::Date,
        scenario: ScenarioKind,
        model: impl Into<String>,
        risk_method: impl Into<String>,
        currency: ccb::Currency,
        face_per_unit: f64,
        signed_face_notional: f64,
        cash_pv: f64,
        accrued_cash: f64,
        hazard_cs01_per_bp: f64,
    ) -> Self {
        let gross = if signed_face_notional == 0.0 {
            face_per_unit.abs()
        } else {
            signed_face_notional.abs()
        };
        let denominator = if signed_face_notional == 0.0 {
            gross
        } else {
            signed_face_notional
        };
        let dirty = if denominator == 0.0 && cash_pv == 0.0 {
            0.0
        } else {
            mul_ratio(100., cash_pv, denominator)
        };
        let accrued = mul_ratio(100., accrued_cash, face_per_unit);
        let mut snapshot = Self::new(
            as_of,
            scenario,
            model,
            risk_method,
            currency,
            face_per_unit,
            signed_face_notional,
            dirty,
            accrued,
            hazard_cs01_per_bp,
        );
        snapshot.gross_face_notional = gross;
        snapshot.total_cash_pv = cash_pv;
        snapshot
    }

    /// Checked book-cash constructor. Accrued cash and PV are both signed BOOK totals.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_book_cash(
        as_of: ql_time::Date,
        scenario: ScenarioKind,
        model: impl Into<String>,
        risk_method: impl Into<String>,
        currency: ccb::Currency,
        face_per_unit: f64,
        net_face_notional: f64,
        gross_face_notional: f64,
        total_cash_pv: f64,
        total_accrued_cash: f64,
        hazard_cs01_per_bp: f64,
    ) -> Result<Self, &'static str> {
        if [
            face_per_unit,
            net_face_notional,
            gross_face_notional,
            total_cash_pv,
            total_accrued_cash,
            hazard_cs01_per_bp,
        ]
        .iter()
        .any(|x| !x.is_finite())
            || face_per_unit <= 0.0
            || gross_face_notional < net_face_notional.abs()
            || (gross_face_notional == 0.0 && (total_cash_pv != 0.0 || total_accrued_cash != 0.0))
        {
            return Err("invalid convertible book cash/notional units");
        }
        let denominator = if net_face_notional == 0.0 {
            gross_face_notional
        } else {
            net_face_notional
        };
        let per_100 = |cash| {
            if denominator == 0.0 {
                0.0
            } else {
                mul_ratio(100., cash, denominator)
            }
        };
        let mut snapshot = Self::new(
            as_of,
            scenario,
            model,
            risk_method,
            currency,
            face_per_unit,
            net_face_notional,
            per_100(total_cash_pv),
            per_100(total_accrued_cash),
            hazard_cs01_per_bp,
        );
        if !snapshot.dirty_price_per_100.is_finite()
            || !snapshot.clean_price_per_100.is_finite()
            || !snapshot.accrued_interest_per_100.is_finite()
        {
            return Err("convertible per-100 diagnostic overflow");
        }
        snapshot.gross_face_notional = gross_face_notional;
        snapshot.total_cash_pv = total_cash_pv;
        snapshot.validate()?;
        Ok(snapshot)
    }
}

pub(crate) const IRS_ROW: &str = "IRS 5Y PayFix";
pub(crate) const BARRIER_ROW: &str = "EXOT-BAR-DN-OUT-1Y";
pub(crate) const COMMODITY_ROW: &str = "CMDTY-WTI-SS2F-1Y";
pub(crate) const LEVY_ROW: &str = "LEVY-VG-COS-1Y";
pub(crate) const TF_BOND_ROW: &str = "CONV-TF-BOND-3Y";
pub(crate) const EQUITY_ES_ROW: &str = "Equity Δ ES 97.5% 1d";

macro_rules! define_workstation_frame_data {
    (
        @base [ $($base_var:ident => $base_label:literal,)* ]
        @specialized [ $($spec_var:ident => $spec_label:literal => $field:ident $(=> $eval:path)?,)* ]
    ) => {
        #[derive(Clone, Debug, PartialEq)]
        pub struct WorkstationFrameData {
            pub tick: usize,
            pub scenario: ScenarioKind,
            pub chart_mode: ChartMode,
            /// Display-only substitutions used to obtain this portfolio mark.
            pub portfolio_warning: Option<&'static str>,
            pub(crate) market: ql_portfolio::MarketSnapshot,
            pub(crate) chart: (ChartMode, std::sync::Arc<crate::BrailleCanvas>),
            /// Time to build this frame, including chart and cache work, before rendering.
            pub eval_micros: f64,
            pub dag_recomputed_trades: usize,
            pub dag_total_trades: usize,
            pub dag_curves_rebuilt: bool,
            pub total_npv: f64,
            pub intraday_pnl: f64,
            pub(crate) npv_sparkline: String,
            pub eq_delta: f64,
            /// One-year Heston call PV sensitivity to its initial volatility.
            pub eq_vega: f64,
            /// Representative 25-delta FX smile call, per unit of spot.
            pub fx_spot_delta: f64,
            pub inflation_par_delta_sum: f64,
            pub cva: f64,
            pub dva: f64,
            pub fva: f64,
            pub mva: f64,
            /// Illustrative bucket weights with SIMM cross-class aggregation.
            pub simm_initial_margin: f64,
            /// Calibrated portfolio trade rate buckets, excluding the CDS and CPI overlays.
            pub ir_dv01_buckets: Vec<(String, f64)>,
            pub credit_cs01_buckets: Vec<(String, f64)>,
            pub jump_to_default: f64,
            $(pub $field: f64,)*
            pub blotter_rows: Vec<(String, f64, String)>,
            pub convertible_desk_snapshot: Option<ConvertibleDeskSnapshot>,
            /// Short alias retained for callers that used the original proposal
            /// spelling before the field was named explicitly.
            pub convertible_snapshot: Option<ConvertibleDeskSnapshot>,
        }

        impl WorkstationFrameData {
            /// Read-only view of the scenario-shocked market snapshot captured in this frame.
            pub fn market(&self) -> &ql_portfolio::MarketSnapshot {
                &self.market
            }

            pub fn convertible_desk_snapshot(&self) -> Option<&ConvertibleDeskSnapshot> {
                self.convertible_desk_snapshot
                    .as_ref()
                    .or(self.convertible_snapshot.as_ref())
            }

            /// Returns the cached value, or None when the model has no finite mark.
            ///
            /// Base tabs expose book measures or representative blotter marks.
            /// Multi-model tabs combine outputs in different units for telemetry.
            pub fn tab_live_metric(&self, tab: TabId) -> Option<f64> {
                let mark = |label: &str| {
                    self.blotter_rows.iter().find(|row| row.0 == label).map(|row| row.1)
                };
                let ladder = |buckets: &[(String, f64)]| {
                    (!buckets.is_empty()).then(|| buckets.iter().map(|(_, value)| *value).sum())
                };
                match tab {
                    TabId::Market => Some(self.total_npv),
                    TabId::Rates => ladder(&self.ir_dv01_buckets),
                    TabId::Credit => ladder(&self.credit_cs01_buckets),
                    TabId::Inflation => Some(self.inflation_par_delta_sum),
                    TabId::Fx => Some(self.fx_spot_delta),
                    TabId::Equities => Some(self.eq_delta),
                    TabId::Volatility => Some(self.eq_vega),
                    // The exposure engine reports DVA as a positive benefit.
                    TabId::Xva => Some(self.cva - self.dva + self.fva + self.mva),
                    TabId::Portfolio => Some(self.total_npv),
                    TabId::Exotics => mark(BARRIER_ROW),
                    TabId::Commodities => mark(COMMODITY_ROW),
                    TabId::Levy => mark(LEVY_ROW),
                    TabId::FixedIncome => mark(TF_BOND_ROW),
                    TabId::MonteCarlo => Some(self.slv_rough_worst_of_metric),
                    TabId::Analytics => mark(EQUITY_ES_ROW),
                    TabId::Blotter => mark(IRS_ROW),
                    $(TabId::$spec_var => Some(self.$field),)*
                }.filter(|value| value.is_finite())
            }
        }
    };
}

crate::tabs::for_each_tab!(define_workstation_frame_data);

/// Proposal only: installation never executes trades, collateral calls or novations.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertiblePreDealDeskSnapshot {
    pub desks: Vec<ConvertibleMarginDeskSnapshot>,
    pub predeal: std::sync::Arc<ql_portfolio::ConvertibleBatchPreDealXvaReport>,
}
impl ConvertiblePreDealDeskSnapshot {
    pub fn validate(&self) -> Result<(), &'static str> {
        self.predeal
            .validate()
            .map_err(|_| "invalid pre-deal financial report")?;
        if self.desks.len() != self.predeal.bases.len() || self.desks.is_empty() {
            return Err("pre-deal desk count mismatch");
        }
        let first = &self.desks[0].snapshot;
        for (desk, base) in self.desks.iter().zip(&self.predeal.bases) {
            let checked = desk
                .snapshot
                .clone()
                .with_netting_set_margin_risk(desk.margin_risk.clone())?;
            if checked != *desk
                || desk.margin_risk != *base
                || desk.snapshot.as_of != first.as_of
                || desk.snapshot.scenario != first.scenario
                || desk.snapshot.currency != first.currency
            {
                return Err("pre-deal base, currency, scenario or financial binding mismatch");
            }
        }
        Ok(())
    }
    pub fn predeal_rows(&self) -> Vec<(String, String)> {
        let mut rows = vec![(
            "Pre-deal proposal / search".into(),
            format!("{:?}", self.predeal.status),
        )];
        if let Some(selected) = &self.predeal.selected {
            rows.push((
                "Selected routes (joint ledger, not standalone sum)".into(),
                selected.selected_route_ids.join(", "),
            ));
            for (label, value) in [
                "CVA",
                "DVA benefit",
                "FCA",
                "FBA benefit",
                "MVA",
                "FVA = FCA - FBA + MVA",
                "KVA",
                "Clean PV",
                "Total XVA cost",
                "All-in before fees",
            ]
            .into_iter()
            .zip(selected.incremental.components())
            {
                rows.push((format!("Incremental {label} (cash)"), format!("{value:.8}")));
            }
            rows.push((
                "Execution fees / all-in after fees (cash)".into(),
                format!("{} / {}", selected.execution_fee, selected.all_in_value),
            ));
            for row in &self.predeal.rows {
                if selected.selected_route_ids.contains(&row.route.route_id) {
                    let source = row.route.source.as_ref().map_or("new deal", |(s, _)| {
                        self.predeal.bases[*s].xva_risk.base.netting_set_id.as_str()
                    });
                    let destination = &self.predeal.bases[row.route.destination]
                        .xva_risk
                        .base
                        .netting_set_id;
                    rows.push((
                        format!("{}: {source} → {destination}", row.candidate_id),
                        format!(
                            "signed face {}; fee {}",
                            row.route.signed_face, row.route.execution_fee
                        ),
                    ));
                }
            }
            for set in &selected.sets {
                rows.push((
                    format!(
                        "{}: base → augmented cost (cash)",
                        set.base.xva_risk.base.netting_set_id
                    ),
                    format!("{} → {}", set.base.total_cost, set.augmented.total_cost()),
                ));
                for (id, face) in &set.signed_movements {
                    rows.push((
                        format!(
                            "{} / {id}: signed face",
                            set.base.xva_risk.base.netting_set_id
                        ),
                        face.to_string(),
                    ));
                }
                for greek in &set.sensitivities {
                    use ql_portfolio::NettingXvaRiskFactor as F;
                    let (units, numerator, denominator) = match &greek.factor {
                        F::LogSpot { equity_id } => (
                            "delta / spot unit",
                            1.0,
                            set.base
                                .xva_risk
                                .trade_bindings
                                .iter()
                                .find(|t| &t.equity_id == equity_id)
                                .map_or(f64::NAN, |t| t.market.spot),
                        ),
                        F::EquityFlatVolatility { .. } => ("vega / vol point", 0.01, 1.0),
                        F::IssuerParallelHazard { .. }
                        | F::CounterpartyBaseHazard
                        | F::OwnHazardRate => ("hazard CS01 / bp; not CDS", 1e-4, 1.0),
                        _ => ("rate/spread / bp", 1e-4, 1.0),
                    };
                    rows.push((
                        format!(
                            "{} / {:?} ({units})",
                            set.base.xva_risk.base.netting_set_id, greek.factor
                        ),
                        greek.derivative.map_or_else(
                            || "unavailable".into(),
                            |v| {
                                let value = v.total_cost() / denominator * numerator;
                                if value.is_finite() {
                                    format!("{} ({:?})", value, greek.status)
                                } else {
                                    "unavailable (unit overflow)".into()
                                }
                            },
                        ),
                    ));
                }
            }
        }
        rows
    }
}

/// Immutable proposal, bound to the full workstation market rather than its date alone.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCreditStressDeskSnapshot {
    pub market_binding: ql_portfolio::MarketSnapshot,
    pub desks: Vec<ConvertibleMarginDeskSnapshot>,
    pub stress: std::sync::Arc<ql_portfolio::ConvertibleCreditStressReport>,
    pub compression: Option<std::sync::Arc<ql_portfolio::ConvertibleCompressionReport>>,
}
impl ConvertibleCreditStressDeskSnapshot {
    pub fn validate(&self) -> Result<(), &'static str> {
        self.stress
            .validate()
            .map_err(|_| "invalid credit stress report")?;
        if self.desks.is_empty() || self.desks.len() != self.stress.bases.len() {
            return Err("credit desk dimension mismatch");
        }
        let first = &self.desks[0].snapshot;
        for (desk, base) in self.desks.iter().zip(&self.stress.bases) {
            if desk
                .snapshot
                .clone()
                .with_netting_set_margin_risk(desk.margin_risk.clone())?
                != *desk
                || desk.margin_risk != *base
                || desk.snapshot.as_of != self.market_binding.ref_date
                || desk.snapshot.scenario != first.scenario
                || desk.snapshot.currency != first.currency
            {
                return Err("credit desk baseline or market binding mismatch");
            }
        }
        if let Some(c) = &self.compression {
            c.validate().map_err(|_| "invalid compression proposal")?;
            if c.selected_stress
                .as_ref()
                .is_some_and(|r| r != self.stress.as_ref())
            {
                return Err("compression selection differs from displayed stress");
            }
        }
        Ok(())
    }
    pub fn credit_stress_rows(&self) -> Vec<(String, String)> {
        let mut rows = vec![(
            "Credit stress (proposal only; no trades/collateral executed)".into(),
            "W/C/I Shapley, signed cash cost changes".into(),
        )];
        for s in &self.stress.scenarios {
            rows.push((
                format!("{} mask {} credit source", s.scenario_id, s.toggle_mask),
                format!("{:?}", s.grade_sources),
            ));
            rows.push((
                format!("{} MVA / KVA / total cost change", s.scenario_id),
                format!(
                    "{} / {} / {}",
                    s.incremental.xva.im_funding_cost,
                    s.incremental.kva,
                    s.incremental.total_cost()
                ),
            ));
            for p in &s.proposed_profiles {
                rows.push((
                    format!(
                        "{} {} effective receive/post thresholds; native times",
                        s.scenario_id, p.netting_set_id
                    ),
                    format!(
                        "{:?} / {:?}; {:?}",
                        p.expected_receive_threshold, p.expected_post_threshold, p.times
                    ),
                ));
                rows.push((
                    format!("{} VM transfers (cash)", p.netting_set_id),
                    format!("{:?}", p.expected_vm_transfer),
                ));
                rows.push((
                    format!("{} VM; posted/received IM; stages", p.netting_set_id),
                    format!(
                        "{:?}; {:?}/{:?}; {:?}/{:?}",
                        p.expected_vm_received,
                        p.expected_posted_im,
                        p.expected_received_im,
                        p.receive_stage_probability,
                        p.post_stage_probability
                    ),
                ));
            }
            rows.push((
                format!("{} contractual notice/stages", s.scenario_id),
                format!("{:?}", s.step_downs),
            ));
            for ((id, g), (_, se)) in s
                .incremental_spot_gammas
                .iter()
                .zip(&s.gamma_standard_errors)
            {
                rows.push((
                    format!("{} {} spot gamma cash/spot-unit²", s.scenario_id, id),
                    format!(
                        "{:?}; {:?}; paired SE {:?}",
                        g.derivative.map(|v| v.total_cost()),
                        g.status,
                        se
                    ),
                ));
            }
        }
        for a in &self.stress.attributions {
            rows.push((
                format!(
                    "{:?} incremental attribution (negative = benefit)",
                    a.switch
                ),
                format!("{:?}", a.incremental.components()),
            ));
        }
        if let Some(c) = &self.compression {
            rows.push((
                "Compression removals / capacities / completeness".into(),
                format!(
                    "{:?} / {:?} / {:?}",
                    c.selected_removed_lots, c.capacity_slack_by_leg, c.status
                ),
            ));
            rows.push((
                "Settlement cash / fees / objective".into(),
                format!(
                    "{:?} / {:?} / {:?}",
                    c.settlement_cash, c.execution_cost, c.objective
                ),
            ));
        }
        rows
    }
}

/// Frozen proposal bound to the complete live market; never an executed book.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleCrossFactorStressDeskSnapshot {
    pub market_binding: ql_portfolio::MarketSnapshot,
    pub snapshot: ConvertibleDeskSnapshot,
    pub spot_block: Option<std::sync::Arc<ql_portfolio::ConvertibleSpotBlockReport<2>>>,
    pub compression: Option<std::sync::Arc<ql_portfolio::ConvertibleCompressionReport>>,
    pub curvature: Option<std::sync::Arc<ql_portfolio::ConvertibleCrossFactorCurvatureSummary>>,
    pub compression_hedge: Option<std::sync::Arc<ql_portfolio::ConvertibleCompressionHedgeReport>>,
}
impl ConvertibleCrossFactorStressDeskSnapshot {
    pub fn validate(&self) -> Result<(), &'static str> {
        self.snapshot.validate()?;
        let h = &self.market_binding.heston_params;
        if [h.v0, h.kappa, h.theta, h.sigma_v]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
            || !h.rho.is_finite()
            || h.rho.abs() > 1.0
            || self
                .market_binding
                .inflation_quotes
                .iter()
                .any(|(id, v)| id.trim().is_empty() || !v.is_finite())
        {
            return Err("invalid cross-factor market parameters");
        }
        if self.market_binding.ref_date != self.snapshot.as_of
            || !self.market_binding.eq_spot.is_finite()
            || self.market_binding.eq_spot <= 0.0
            || !self.market_binding.eq_vol.is_finite()
            || self.market_binding.eq_vol < 0.0
            || self
                .market_binding
                .ois_quotes
                .iter()
                .chain(&self.market_binding.fwd_quotes)
                .any(|x| !x.is_finite())
        {
            return Err("invalid cross-factor market binding");
        }
        let check = |r: &ql_portfolio::ConvertibleCrossFactorCurvatureSummary| {
            r.validate().map_err(|_| "invalid cross-factor curvature")?;
            if r.as_of != self.snapshot.as_of || r.currency != self.snapshot.currency {
                return Err("cross-factor date/currency mismatch");
            }
            Ok(())
        };
        if let Some(r) = &self.curvature {
            check(r)?;
            if self
                .snapshot
                .netting_set_xva
                .as_ref()
                .is_none_or(|b| b.netting_set_id != r.netting_set_id)
            {
                return Err("curvature requires the bound legal netting set");
            }
        }
        if let Some(r) = &self.spot_block
            && (self
                .snapshot
                .netting_set_xva
                .as_ref()
                .is_none_or(|b| b.netting_set_id != r.netting_set_id)
                || [r.baseline.values, r.proposed.values, r.incremental.values]
                    .iter()
                    .flat_map(|v| v.components())
                    .any(|v| !v.is_finite())
                || [&r.baseline, &r.proposed, &r.incremental].iter().any(|v| {
                    v.deltas.iter().chain(v.gammas.iter().flatten()).any(|c| {
                        c.derivative
                            .is_some_and(|v| v.components().iter().any(|x| !x.is_finite()))
                    })
                }))
        {
            return Err("invalid or unbound spot block");
        }
        if let Some(r) = &self.compression {
            r.validate().map_err(|_| "invalid compression proposal")?;
            if r.selected_stress.as_ref().is_some_and(|s| {
                s.bases.iter().any(|b| {
                    b.xva_risk.base.as_of != self.snapshot.as_of
                        || b.xva_risk.base.currency != self.snapshot.currency
                })
            }) {
                return Err("compression date/currency mismatch");
            }
        }
        if let Some(r) = &self.compression_hedge {
            r.validate()
                .map_err(|_| "invalid compression/hedge proposal")?;
            for winner in &r.winner {
                check(winner)?;
            }
            if let Some(curvature) = &self.curvature
                && !r.winner.iter().any(|w| w == curvature.as_ref())
            {
                return Err("displayed curvature differs from selected proposal");
            }
        }
        Ok(())
    }
    pub fn cross_factor_rows(&self) -> Vec<(String, String)> {
        let mut rows = vec![(
            "Cross-factor stress".into(),
            "Proposal only; no trades/collateral executed".into(),
        )];
        if let Some(r) = &self.curvature {
            rows.push((
                "Joint factors / total cost / all-in".into(),
                format!("{:?} / {} / {}", r.factors, r.values[8], r.values[9]),
            ));
        }
        if let Some(r) = &self.compression_hedge {
            rows.push((
                "Removed lots / hedge quantities / objective".into(),
                format!(
                    "{:?} / {:?} / {:?}",
                    r.selected_removed_lots, r.selected_hedge_quantities, r.objective
                ),
            ));
        }
        rows
    }
}

/// Reduced-state market-quote risk and an optional, unexecuted legal-set proposal.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertibleQuoteNovationDeskSnapshot {
    pub base: ConvertibleCrossFactorStressDeskSnapshot,
    pub pullback: std::sync::Arc<ql_portfolio::ConvertibleQuotePullback>,
    pub channels: Option<[ql_portfolio::ConvertibleQuoteJet; 10]>,
    pub proposal: Option<std::sync::Arc<ql_portfolio::ConvertibleQuoteNovationReport>>,
    /// Original legal books, not the proposed residual books.
    pub legal_sets: Vec<std::sync::Arc<ql_portfolio::ConvertibleNettingSetXvaRiskReport>>,
}
impl ConvertibleQuoteNovationDeskSnapshot {
    pub fn validate(&self) -> Result<(), &'static str> {
        self.base.validate()?;
        self.pullback
            .validate()
            .map_err(|_| "invalid quote pullback")?;
        if self.pullback.as_of != Some(self.base.snapshot.as_of)
            || self.pullback.currency.as_ref() != Some(&self.base.snapshot.currency)
        {
            return Err("quote map date/currency differs from desk binding");
        }
        if let Some(channels) = &self.channels {
            for c in channels {
                c.validate(self.pullback.quote_ids.len())
                    .map_err(|_| "invalid quote channel")?;
            }
        }
        if let (Some(channels), Some(primitive)) = (&self.channels, &self.base.curvature) {
            if self
                .pullback
                .summary_channels(primitive)
                .map_err(|_| "invalid displayed quote map")?
                != *channels
            {
                return Err("displayed channels do not pull back the bound primitive report");
            }
        } else if self.channels.is_some()
            && (self.proposal.is_none()
                || self.proposal.as_ref().is_some_and(|p| p.winner.is_none()))
        {
            return Err("quote channels require a bound primitive report or proposal");
        }
        for set in &self.legal_sets {
            set.validate().map_err(|_| "invalid quote legal book")?;
            if set.base.as_of != self.base.snapshot.as_of
                || set.base.currency != self.base.snapshot.currency
            {
                return Err("quote legal book date/currency mismatch");
            }
        }
        if let Some(proposal) = &self.proposal {
            proposal
                .validate()
                .map_err(|_| "invalid quote novation proposal")?;
            if !proposal
                .pullbacks
                .iter()
                .any(|p| p == self.pullback.as_ref())
            {
                return Err("displayed pullback not bound to proposal");
            }
            if let Some(w) = &proposal.winner {
                for set in &w.sets {
                    if set.primitive.as_of != self.base.snapshot.as_of
                        || set.primitive.currency != self.base.snapshot.currency
                        || !self.legal_sets.iter().any(|b| {
                            b.base.netting_set_id == set.primitive.netting_set_id
                                && b.base.counterparty_id == set.counterparty_id
                                && b.trade_bindings == set.original_bindings
                        })
                    {
                        return Err("quote proposal requires the complete original legal books");
                    }
                }
                if self
                    .channels
                    .as_ref()
                    .is_some_and(|c| !w.sets.iter().any(|s| &s.quotes == c))
                {
                    return Err("displayed quote channels differ from selected proposal");
                }
            }
        }
        Ok(())
    }
}
