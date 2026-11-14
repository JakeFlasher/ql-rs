use crate::TabId;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ScenarioKind {
    Normal,
    RatesPlus50Bp,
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
            Self::RatesPlus50Bp => Self::EquityCrashMinus15Pct,
            Self::EquityCrashMinus15Pct => Self::CreditWideningPlus100Bp,
            Self::CreditWideningPlus100Bp => Self::StagflationPlus150Bp,
            Self::StagflationPlus150Bp => Self::Normal,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Normal => "NORMAL",
            Self::RatesPlus50Bp => "RATES +50BP",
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

impl ConvertibleDeskSnapshot {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.model.trim().is_empty()
            || self.risk_method.trim().is_empty()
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
        let near = |a: f64, b: f64| (a - b).abs() <= 1e-6 * (1.0 + a.abs().max(b.abs()));
        let denominator = if self.net_face_notional == 0.0 {
            self.gross_face_notional
        } else {
            self.net_face_notional
        };
        let dirty = if denominator == 0.0 {
            0.0
        } else {
            100.0 * (self.total_cash_pv / denominator)
        };
        if !near(
            self.dirty_price_per_100 - self.clean_price_per_100,
            self.accrued_interest_per_100,
        ) || !near(self.dirty_price_per_100, dirty)
            || (self.gross_face_notional == 0.0 && self.total_cash_pv != 0.0)
        {
            return Err("inconsistent convertible cash/per-100 normalization");
        }
        if let Some(frontier) = &self.frontier_analysis {
            let b = &frontier.book;
            if b.valuation_date != self.as_of
                || b.currency != self.currency
                || !near(b.net_face_notional, self.net_face_notional)
                || !near(b.gross_face_notional, self.gross_face_notional)
                || !b.total_cash_pv.is_finite()
                || !near(b.total_cash_pv, self.total_cash_pv)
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

    #[allow(clippy::collapsible_if)]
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
        if let Some(bindings) = &self.netting_trade_bindings {
            if !report.trade_cva_contributions.is_empty()
                && (bindings.len() != report.trade_cva_contributions.len()
                    || bindings
                        .iter()
                        .zip(&report.trade_cva_contributions)
                        .any(|(a, b)| {
                            a.trade_id != b.trade_id
                                || a.signed_face_notional != b.signed_face_notional
                        }))
            {
                return Err("netting trade identities do not match the bound book");
            }
        }
        let near = |a: f64, b: f64| {
            a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0)
        };
        if report.gross_face_notional < report.net_face_notional.abs()
            || self.as_of != report.as_of
            || self.currency != report.currency
            || !near(self.net_face_notional, report.net_face_notional)
            || !near(self.gross_face_notional, report.gross_face_notional)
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
        let net: f64 = trades.iter().map(|t| t.signed_face_notional).sum();
        let gross: f64 = trades.iter().map(|t| t.signed_face_notional.abs()).sum();
        if trades.is_empty()
            || !net.is_finite()
            || !gross.is_finite()
            || net != self.net_face_notional
            || gross != self.gross_face_notional
            || trades.iter().any(|t| {
                t.prepared.contract().valuation_date != self.as_of
                    || t.prepared.market().currency != self.currency
            })
        {
            return Err("netting book does not match desk identity/notionals");
        }
        self.netting_trade_bindings = Some(std::sync::Arc::new(
            trades
                .iter()
                .map(|t| ql_portfolio::ConvertibleNettingTradeBinding {
                    trade_id: t.trade_id.into(),
                    issuer_id: t.issuer_id.into(),
                    equity_id: t.equity_id.into(),
                    signed_face_notional: t.signed_face_notional,
                    contract: t.prepared.contract().clone(),
                    market: t.prepared.market().clone(),
                    model: *t.prepared.model(),
                    payoff: t.payoff.clone(),
                })
                .collect(),
        ));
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
            total_cash_pv: dirty_price_per_100 / 100.0 * signed_face_notional,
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
            100.0 * (cash_pv / denominator)
        };
        let accrued = 100.0 * accrued_cash / face_per_unit.max(f64::MIN_POSITIVE);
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
                100.0 * (cash / denominator)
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
        Ok(snapshot)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct WorkstationFrameData {
    pub tick: usize,
    pub scenario: ScenarioKind,
    pub chart_mode: ChartMode,
    /// Immutable market snapshot used to evaluate and render this frame.
    /// Keeping it with the frame prevents chart-cache lookups from selecting
    /// a canvas for a different tick after entries are evicted.
    pub(crate) market: ql_portfolio::MarketSnapshot,
    pub eval_micros: f64,
    pub dag_recomputed_trades: usize,
    pub dag_total_trades: usize,
    pub dag_curves_rebuilt: bool,
    pub total_npv: f64,
    pub intraday_pnl: f64,
    pub eq_delta: f64,
    pub eq_vega: f64,
    pub fx_spot_delta: f64,
    pub inflation_par_delta_sum: f64,
    pub cva: f64,
    pub dva: f64,
    pub fva: f64,
    pub mva: f64,
    pub simm_initial_margin: f64,
    pub ir_dv01_buckets: Vec<(String, f64)>,
    pub credit_cs01_buckets: Vec<(String, f64)>,
    pub jump_to_default: f64,
    pub american_hybrid_metric: f64,
    pub bl_risk_parity_metric: f64,
    pub bermudan_sabr_metric: f64,
    pub sacc_swing_qp_metric: f64,
    pub slv_rough_worst_of_metric: f64,
    pub frtb_cvar_execution_metric: f64,
    pub vix_parisian_robust_metric: f64,
    pub double_heston_tarf_coco_hrp_metric: f64,
    pub jy_tba_bergomi_nco_metric: f64,
    pub cheyette_cmo_qrh_evar_metric: f64,
    pub asw_mf1f_ah_bess_ep_metric: f64,
    pub mtmxccs_colva_zabr_weather_enb_metric: f64,
    pub burnout_cmcds_quintic_afv_cs_schur_metric: f64,
    pub sinhou_mb_rbergomi_choi_afs_expectile_metric: f64,
    pub monotone_convex_clark_saccr_rvol_cartea_paleologo_metric: f64,
    pub krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_metric: f64,
    pub rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_propagator_nco_dml_metric: f64,
    pub mbs_rmv_mo_sig_garch_rie_gp_ierp_metric: f64,
    pub kalman_vecm_hj_ifrs9_cpt_hasbrouck_fv_lando_lppl_cbarb_causal_malliavin_metric: f64,
    pub mf_rates_wildcard_ctd_pivot_tarf_bergomi_metric: f64,
    pub cochrane_ftpl_g2_twist_essvi_offshore_cb_metric: f64,
    pub bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_metric: f64,
    pub veronesi_conv_lando_gen_gatheral_corridor_metric: f64,
    pub romer_taylor_damodaran_crp_christoffersen_var_metric: f64,
    pub fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_metric: f64,
    pub cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_metric: f64,
    pub rebonato_cms_leland_toft_ascot_pool_roll_rie_metric: f64,
    pub tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_metric: f64,
    pub hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_metric: f64,
    pub brigo_csa_ctd_callable_oas_jlt_corridor_lsm_metric: f64,
    pub brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_metric: f64,
    pub hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_metric: f64,
    pub brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_metric: f64,
    pub brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_metric: f64,
    pub andersen_cms_special_repo_cds_upfront_ssr_kva_crack_metric: f64,
    pub darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_metric: f64,
    pub henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_metric: f64,
    pub brigo_diff_swap_callable_muni_bkm_skew_break_cva_metric: f64,
    pub andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_metric: f64,
    pub litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_metric: f64,
    pub piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_metric: f64,
    pub gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_metric: f64,
    pub kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_metric: f64,
    pub jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_metric: f64,
    pub lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_metric: f64,
    pub jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_metric:
        f64,
    pub bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_metric:
        f64,
    pub andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_metric:
        f64,
    pub piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_metric:
        f64,
    pub mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_metric:
        f64,
    pub ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_metric:
        f64,
    pub smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_metric:
        f64,
    pub mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_metric:
        f64,
    pub hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_metric:
        f64,
    pub mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_metric:
        f64,
    pub filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_metric:
        f64,
    pub lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_metric:
        f64,
    pub cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_metric:
        f64,
    pub bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_metric:
        f64,
    pub hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_metric:
        f64,
    pub klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_metric:
        f64,
    pub bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_metric:
        f64,
    pub gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_metric:
        f64,
    pub nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_metric:
        f64,
    pub wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_metric:
        f64,
    pub duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_metric:
        f64,
    pub bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_metric:
        f64,
    pub ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_metric:
        f64,
    pub ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_metric:
        f64,
    pub dai_singleton_yang_regime_term_structure_bongaerts_de_jong_driessen_bond_liquidity_chen_collin_dufresne_goldstein_habit_credit_neuberger_realized_skewness_swap_metric:
        f64,
    pub froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_metric:
        f64,
    pub balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_metric:
        f64,
    pub bekaert_cho_moreno_new_keynesian_yield_stanton_heterogeneous_mbs_burnout_friewald_jankowitsch_subrahmanyam_bond_illiquidity_santa_clara_yan_jump_intensity_rp_metric:
        f64,
    pub duffee_hidden_factor_term_premium_longstaff_callable_treasury_puzzle_coval_jurek_stafford_catastrophe_tranche_dew_becker_giglio_forward_variance_claim_metric:
        f64,
    pub ahn_dittmar_gallant_quadratic_term_structure_dunn_mcconnell_gnma_mbs_prepayment_feldhutter_schaefer_credit_spread_myth_carr_wu_short_maturity_smile_tail_metric:
        f64,
    pub bauer_hamilton_robust_bond_premia_lou_yan_zhang_treasury_auction_concession_giesecke_incomplete_info_cdo_todorov_jump_variance_risk_premium_metric:
        f64,
    pub crump_eusepi_moench_survey_term_structure_chernov_dunn_longstaff_macro_prepayment_mbs_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_buraschi_jackwerth_option_smile_spanning_metric:
        f64,
    pub abrahams_adrian_crump_moench_yu_real_nominal_yield_stein_backdoor_equity_convertible_mortensen_correlated_affine_cdo_feunou_jahan_parvar_okou_downside_vrp_metric:
        f64,
    pub bansal_shaliastovich_bond_uncertainty_kang_pflueger_corporate_inflation_oehmke_zawadowski_cds_anatomy_garleanu_pedersen_poteshman_demand_option_metric:
        f64,
    pub boenkost_schmidt_xccy_basis_ammann_kind_wilde_convertible_andersen_sidenius_basu_recursive_cdo_bekaert_hoerova_vix_variance_premium_metric:
        f64,
    pub fontaine_garcia_bond_liquidity_kitsul_wright_inflation_density_hull_predescu_white_cds_rating_basis_cont_da_fonseca_implied_surface_metric:
        f64,
    pub hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_metric:
        f64,
    pub hordahl_tristani_vestin_macro_yield_schwartz_torous_proportional_hazards_mbs_duffie_pedersen_singleton_sovereign_spread_dumas_fleming_whaley_implied_vol_function_metric:
        f64,
    pub filipovic_trolle_interbank_risk_korkeamaki_moore_convertible_call_kalemanova_schmid_werner_nig_cdo_egloff_leippold_wu_varswap_term_metric:
        f64,
    pub diebold_rudebusch_aruoba_macro_yield_kau_keenan_muller_epperson_mortgage_augustin_sovereign_cds_slope_foresi_wu_crashophobia_smirk_metric:
        f64,
    pub schrimpf_sushko_rfr_credit_spread_acharya_carpenter_hostile_call_bond_burtschell_gregory_laurent_random_recovery_cdo_filipovic_gourier_mancini_quadratic_varswap_metric:
        f64,
    pub joslin_le_singleton_macro_canonical_yield_downing_stanton_wallace_two_factor_mbs_junge_trolle_cds_liquidity_beta_carr_wu_near_term_implied_vol_metric:
        f64,
    pub corradin_maddaloni_special_repo_scarcity_brennan_kraus_volatility_signaling_convertible_cousin_jeanblanc_laurent_markovian_contagion_cdo_kallsen_muhle_karbe_voss_affine_variance_option_metric:
        f64,
    pub rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_metric:
        f64,
    pub eisenschmidt_tapking_interbank_liquidity_basis_king_mauer_callable_bond_refunding_efficiency_duffie_eckner_horel_saita_frailty_correlated_default_cont_kokholm_spot_variance_levy_varswap_metric:
        f64,
    pub chernov_mueller_hidden_survey_inflation_yield_boudoukh_whitelaw_richardson_stanton_mbs_pricing_blanco_brennan_marsh_cds_price_discovery_deuschel_friz_jacquier_violante_tail_smile_metric:
        f64,
    pub taylor_williams_black_swan_libor_ois_basis_constantinides_warrant_convertible_dilution_brigo_pallavicini_torresetti_gpl_cdo_javaheri_wilmott_haug_garch_volswap_convexity_metric:
        f64,
    pub mcandrews_sarkar_wang_taf_interbank_basis_dunn_spatt_due_on_sale_prepayment_penalty_ericsson_reneby_barrier_corporate_security_friz_gerhold_gulisashvili_sturm_refined_wing_smile_metric:
        f64,
    pub campbell_sunderam_viceira_nominal_bond_hedge_leland_agency_cost_risk_management_debt_buhler_trapp_bond_cds_liquidity_basis_sepp_svjj_realized_variance_option_metric:
        f64,
    pub gyntelberg_wooldridge_trimmed_interbank_fixing_lewis_convertible_forcing_call_dilution_okane_livesey_base_correlation_tranche_benaim_friz_regular_variation_smile_wing_metric:
        f64,
    pub kozicki_tinsley_shifting_endpoint_term_structure_badoer_james_long_term_corporate_gap_filling_packer_zhu_cds_restructuring_clause_premium_kaeck_alexander_non_affine_variance_swap_metric:
        f64,
    pub gefang_koop_potter_libor_ois_decomposition_fuster_lo_willen_intermediary_mortgage_spread_schonbucher_schubert_copula_intensity_jump_forde_jacquier_lee_small_time_heston_smile_metric:
        f64,
    pub orphanides_wei_evolving_macro_term_structure_mauer_lewellen_tax_timing_callable_bond_hilscher_pollet_wilson_equity_to_cds_lead_lag_kozhan_neuberger_schneider_skew_risk_premium_metric:
        f64,
    pub schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_metric:
        f64,
    pub chun_survey_monetary_policy_term_structure_sarkar_callable_bond_refunding_probability_siriwardane_dealer_capital_cds_spread_demeterfi_derman_kamal_zou_varswap_strike_grid_metric:
        f64,
    pub dubecq_monfort_renne_roussellet_quadratic_interbank_basis_mcconnell_schwartz_lyon_convertible_note_graziano_rogers_markov_cdo_tranche_figueroa_lopez_olafsson_short_time_levy_smile_metric:
        f64,
    pub smith_taylor_policy_rule_term_structure_narayanan_lim_zero_coupon_call_provision_cao_yu_zhong_option_implied_cds_spread_little_pant_discrete_dividend_varswap_pde_metric:
        f64,
    pub jarrow_protter_liquidity_supply_term_structure_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_glasserman_suchintabandid_correlation_copula_cdo_tranche_gobet_miri_asymptotic_time_dependent_heston_smile_metric:
        f64,
    pub gallmeyer_hollifield_zin_taylor_rule_term_structure_ho_singer_sinking_fund_delivery_option_tang_yan_liquidity_characteristics_cds_spread_neuberger_log_contract_realized_variance_aggregation_metric:
        f64,
    pub kijima_tanaka_linear_basis_multi_curve_swap_lau_kwok_credit_spread_reset_convertible_schloegl_okane_distributional_tranche_loss_lorig_pagliarani_pascucci_explicit_implied_vols_metric:
        f64,
    pub ireland_macro_no_arbitrage_term_structure_dunn_spatt_callable_refinancing_cost_cap_subrahmanyam_tang_wang_cds_inception_credit_risk_zhu_lian_heston_discrete_variance_swap_metric:
        f64,
    pub filipovic_trolle_interbank_risk_term_structure_stanton_rational_prepayment_heterogeneous_mbs_shelton_semi_analytic_cdo_saddlepoint_gulisashvili_asymptotic_wing_tail_smile_metric:
        f64,
    pub bekaert_engstrom_grenadier_moody_investor_term_structure_jordan_jorgensen_kuipers_callable_puttable_bond_zhang_zhou_zhu_equity_volatility_jump_cds_spread_zheng_kwok_generalized_corridor_variance_swap_metric:
        f64,
    pub angelini_nobili_picillo_interbank_borrower_lender_spread_mayers_sequential_financing_convertible_call_hull_predescu_white_structural_passage_cdo_tranche_fukasawa_normalizing_transformation_smile_metric:
        f64,
    pub jardet_monfort_pegoraro_near_cointegrated_term_structure_king_callable_coupon_bond_agency_tax_value_acharya_johnson_informed_bank_cds_lead_lag_broadie_kaya_exact_affine_integrated_variance_metric:
        f64,
    pub bech_klee_fed_funds_bargaining_basis_archer_ling_mcgill_collateral_income_constrained_mbs_herbertsson_matrix_analytic_contagion_cdo_tranche_tehranchi_long_maturity_asymptotic_smile_metric:
        f64,
    pub bansal_zhou_regime_switching_term_structure_asquith_mullins_convertible_call_cash_flow_advantage_carr_wu_joint_stock_option_cds_valuation_crosby_davis_ratio_generalized_variance_swap_metric:
        f64,
    pub hamilton_daily_reserve_maintenance_fed_funds_mattey_wallace_housing_price_dispersion_mbs_burnout_longstaff_rajan_three_factor_portfolio_credit_cdo_backus_foresi_wu_gram_charlier_yield_option_smile_metric:
        f64,
    pub buraschi_jiltsov_monetary_habit_inflation_risk_premium_kish_livingston_callable_debt_determinants_value_forte_pena_stock_implied_cds_price_discovery_carr_pelts_convexity_free_implied_volatility_surface_metric:
        f64,
    pub afonso_lagos_otc_fed_funds_search_bargaining_ambrose_buttimer_embedded_mortgage_default_prepayment_krekel_distressed_stochastic_recovery_cdo_tranche_romano_touzi_correlated_stochastic_vol_smile_metric:
        f64,
    pub monfort_pegoraro_switching_varma_term_structure_loncarski_ter_horst_veld_convertible_arbitrage_delta_norden_weber_stock_cds_bond_co_movement_lead_keller_ressel_muhle_karbe_variance_option_asymptotics_metric:
        f64,
    pub furfine_interbank_overnight_credit_tiering_lacour_little_borrower_credit_migration_prepayment_tarashev_zhu_correlation_misspecification_cdo_tranche_durrleman_spot_dynamics_local_implied_vol_surface_metric:
        f64,
    pub ang_piazzesi_wei_yield_curve_gdp_growth_forecast_sarkar_hong_callable_corporate_bond_effective_duration_jorion_zhang_intra_industry_cds_credit_contagion_jacquier_roome_forward_start_implied_vol_asymptotics_metric:
        f64,
    pub poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_metric:
        f64,
    pub bernanke_reinhart_sack_monetary_policy_alternatives_yield_choi_getmansky_tookes_convertible_arbitrage_liquidity_das_hanouna_sarin_accounting_transparency_cds_spread_howison_rafailidis_rasmussen_volatility_derivatives_pde_metric:
        f64,
    pub carpenter_demiralp_liquidity_effect_reserve_balances_titman_torous_commercial_mortgage_contingent_claims_finger_one_factor_creditmetrics_cdo_granularity_antonov_konikov_spector_free_boundary_sabr_smile_metric:
        f64,
    pub kuttner_monetary_policy_surprises_bill_bond_yield_bliss_ronn_callable_treasury_implied_volatility_spread_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis_swishchuk_markov_modulated_stochastic_vol_variance_swap_metric:
        f64,
    pub bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing_mortensen_intensity_gamma_structural_cdo_tranche_castagna_mercurio_consistent_vanna_volga_fx_smile_metric:
        f64,
    pub fleming_remolona_macro_announcement_yield_curve_response_green_risk_shifting_convertible_warrant_debt_bai_wu_firm_fundamentals_anchored_cds_spread_elliott_siu_chan_regime_switching_heston_volatility_swap_metric:
        f64,
    pub ashcraft_mcandrews_skeie_precautionary_reserves_interbank_hendershott_van_order_contingent_claims_mortgage_refinancing_pykhtin_multi_factor_gaussian_copula_granularity_cdo_fouque_lorig_sircar_second_order_multiscale_vol_smile_metric:
        f64,
    pub balduzzi_bertola_foresi_target_change_term_structure_vu_nonconvertible_bond_call_delay_wealth_transfer_qiu_yu_endogenous_dealer_depth_cds_liquidity_bernard_cui_discrete_sampling_variance_swap_asymptotics_metric:
        f64,
    pub demiralp_preslopsky_whitesell_fed_funds_intraday_regime_constantinides_competitive_block_warrant_conversion_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo_derman_kani_stochastic_implied_tree_surface_drift_metric:
        f64,
    pub poole_rasche_thornton_market_anticipation_monetary_policy_ederington_stock_refunding_call_optimal_delay_yield_campbell_taksler_idiosyncratic_equity_volatility_credit_spread_itkin_carr_generalized_power_levy_variance_swap_metric:
        f64,
    pub clouse_dow_discount_window_stigma_fixed_cost_fed_funds_mcconnell_singh_rational_prepayment_cmo_tranche_valuation_gibson_synthetic_cdo_tranche_correlation_leverage_britten_jones_neuberger_option_implied_stochastic_vol_metric:
        f64,
    pub backus_zin_reverse_engineering_arma_yield_curve_crabbe_callable_corporate_bond_interest_rate_uncertainty_rutkowski_armstrong_credit_default_swaption_fep_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap_metric:
        f64,
    pub ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_metric:
        f64,
    pub ang_piazzesi_bergomi_gordy_pykhtin_kunitomo_gibson_bauer_bekaert_kalkbrener_obizhaeva_bns_merton_metric:
        f64,
    pub blotter_rows: Vec<(String, f64, String)>,
    pub convertible_desk_snapshot: Option<ConvertibleDeskSnapshot>,
    /// Short alias retained for callers that used the original proposal
    /// spelling before the field was named explicitly.
    pub convertible_snapshot: Option<ConvertibleDeskSnapshot>,
}

impl WorkstationFrameData {
    pub fn convertible_desk_snapshot(&self) -> Option<&ConvertibleDeskSnapshot> {
        self.convertible_desk_snapshot
            .as_ref()
            .or(self.convertible_snapshot.as_ref())
    }
}

impl WorkstationFrameData {
    /// Returns the cached value associated with a logical dashboard tab.
    ///
    /// Base tabs expose a representative book-level value; specialized tabs
    /// expose the exact metric computed during [`crate::DeskWorkstation::step_tick`].
    pub fn tab_live_metric(&self, tab: TabId) -> Option<f64> {
        match tab {
            TabId::Market => Some(self.total_npv),
            TabId::Rates => Some(self.ir_dv01_buckets.iter().map(|(_, value)| *value).sum()),
            TabId::Credit => Some(self.credit_cs01_buckets.iter().map(|(_, value)| *value).sum()),
            TabId::Inflation => Some(self.inflation_par_delta_sum),
            TabId::Fx => Some(self.fx_spot_delta),
            TabId::Equities => Some(self.eq_delta),
            TabId::Volatility => Some(self.eq_vega),
            TabId::Xva => Some(self.cva + self.dva + self.fva + self.mva),
            TabId::Portfolio => Some(self.total_npv),
            TabId::Exotics => Some(self.vix_parisian_robust_metric),
            TabId::Commodities => Some(self.mtmxccs_colva_zabr_weather_enb_metric),
            TabId::Levy => Some(self.sinhou_mb_rbergomi_choi_afs_expectile_metric),
            TabId::FixedIncome => Some(self.bermudan_sabr_metric),
            TabId::MonteCarlo => Some(self.slv_rough_worst_of_metric),
            TabId::Analytics => Some(self.frtb_cvar_execution_metric),
            TabId::Blotter => self.blotter_rows.first().map(|(_, value, _)| *value),
            TabId::AmericanHybrid => Some(self.american_hybrid_metric),
            TabId::BlRiskParity => Some(self.bl_risk_parity_metric),
            TabId::BermudanVolIft => Some(self.bermudan_sabr_metric),
            TabId::SaCcrSwingQp => Some(self.sacc_swing_qp_metric),
            TabId::SlvRoughWorstOf => Some(self.slv_rough_worst_of_metric),
            TabId::FrtbCvarExecution => Some(self.frtb_cvar_execution_metric),
            TabId::MonotoneConvexVixParisianRobust => Some(self.vix_parisian_robust_metric),
            TabId::DoubleHestonTarfCocoHrp => Some(self.double_heston_tarf_coco_hrp_metric),
            TabId::JyInflationTbaBergomiNco => Some(self.jy_tba_bergomi_nco_metric),
            TabId::CheyetteCmoQrhBaseCorrCdar => Some(self.cheyette_cmo_qrh_evar_metric),
            TabId::AswMf1fAndreasenHugeBessEp => Some(self.asw_mf1f_ah_bess_ep_metric),
            TabId::MtmXccsColvaZabrPdvWeatherEnb => Some(self.mtmxccs_colva_zabr_weather_enb_metric),
            TabId::BurnoutCmcdsQuinticAfvCsSchur => Some(self.burnout_cmcds_quintic_afv_cs_schur_metric),
            TabId::SinHouMbRBergomiChoiAfsExpectile => Some(self.sinhou_mb_rbergomi_choi_afs_expectile_metric),
            TabId::MonotoneConvexClarkSaccrRvolCartea => Some(self.monotone_convex_clark_saccr_rvol_cartea_paleologo_metric),
            TabId::KrdLpiCocoBergomi2fCgmyGueantMeucci => Some(self.krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_metric),
            TabId::RkhsFmmVvLsvJltCtdQrhParisianAidNco => Some(self.rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_propagator_nco_dml_metric),
            TabId::MbsIoPoRmvMoXvaDilutionSigGarchPot => Some(self.mbs_rmv_mo_sig_garch_rie_gp_ierp_metric),
            TabId::KalmanRtsVecmHjSdfIfrs9CptHasbrouck => Some(self.kalman_vecm_hj_ifrs9_cpt_hasbrouck_fv_lando_lppl_cbarb_causal_malliavin_metric),
            TabId::MfRatesWildcardCtdPivotTarfBergomi => Some(self.mf_rates_wildcard_ctd_pivot_tarf_bergomi_metric),
            TabId::CochraneFtplG2TwistEssviOffshoreCb => Some(self.cochrane_ftpl_g2_twist_essvi_offshore_cb_metric),
            TabId::BcbsIrrbbTurfusRfrBaranMtmBourgeyBg => Some(self.bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_metric),
            TabId::VeronesiConvLandoGenGatheralCorridor => Some(self.veronesi_conv_lando_gen_gatheral_corridor_metric),
            TabId::RomerTaylorDamodaranCrpChristoffersenVar => Some(self.romer_taylor_damodaran_crp_christoffersen_var_metric),
            TabId::FabozziKrdCmoPacAsquithCbAsc470Colva => Some(self.fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_metric),
            TabId::CheyetteCapletAdbNdirsZabrQrhCmcdsAdi => Some(self.cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_metric),
            TabId::RebonatoCmsLelandToftAscotPoolRollRie => Some(self.rebonato_cms_leland_toft_ascot_pool_roll_rie_metric),
            TabId::TuckmanRepoBkFvaDecsIoPoKylePinGjrLppl => Some(self.tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_metric),
            TabId::HaganWestCtdSwitchAfvCbKthDefaultSaCva => Some(self.hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_metric),
            TabId::BrigoCsaCtdCallableOasJltCorridorLsm => Some(self.brigo_csa_ctd_callable_oas_jlt_corridor_lsm_metric),
            TabId::BrigoNssKrdTipsFloorRmvTriangleStickyLv => Some(self.brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_metric),
            TabId::HaganWestTensionPacCmoFamaMacBethAsviBgk => Some(self.hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_metric),
            TabId::BrigoXccyMtmSpecPoolMarshallOlkinVixVvix => Some(self.brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_metric),
            TabId::BrigoOisFallbackCollaredFrnCdsFepSparkPrdc => Some(self.brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_metric),
            TabId::AndersenCmsSpecialRepoCdsUpfrontSsrKvaCrack => Some(self.andersen_cms_special_repo_cds_upfront_ssr_kva_crack_metric),
            TabId::DarbyshireStepOisCbSoftCallCdxSkewMalzFly => Some(self.darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_metric),
            TabId::HenrardTenorBasisMsrRecaptureCdoBaseCorrKiko => Some(self.henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_metric),
            TabId::BrigoDiffSwapCallableMuniBkmSkewBreakCva => Some(self.brigo_diff_swap_callable_muni_bkm_skew_break_cva_metric),
            TabId::AndersenSofrFutHayreMbsPedersenCdxDupireLv => Some(self.andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_metric),
            TabId::LittermanScheinkmanPcaFlyTfSplitCbDoubleTCdoLeeWings => Some(self.litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_metric),
            TabId::PiterbargCollateralOptTuckmanRolldownMertonKmvBartlettSabr => Some(self.piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_metric),
            TabId::GswSvenssonCurveFabozziMbsEsfVasicekGordyIrbCarrWuVol => Some(self.gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_metric),
            TabId::KimWrightShadowBrennanSchwartzCbDuffieSingletonRmvFukasawaGamma => Some(self.kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_metric),
            TabId::JpsUnspannedMacroKalotayRefundingHullWhiteNtdDermanSticky => Some(self.jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_metric),
            TabId::LyashenkoFmmCapletTuckmanCpiSeasonalityBrigoAlfonsiCirFouqueSv => Some(self.lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_metric),
            TabId::JszCanonicalGdtsmTsiveriotisFernandesCbLaurentGregoryCdoBroadieJainVarswap => Some(self.jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_metric),
            TabId::BianchettiTwoCurveQuantoBdtCallableBondSchonbucherCdsSwaptionBatesSvj => Some(self.bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_metric),
            TabId::AndersenPiterbargCmsSpreadFabozziZBondCmoDuffieGarleanuAffineCdoCarrLee => Some(self.andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_metric),
            TabId::PiterbargCtdCollateralTuckmanMakeWholeBondBrigoMoriniCmcdsHaganShiftedSabr => Some(self.piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_metric),
            TabId::MercurioFvaMultiCurveSwapIngersollContingentCallCbHullWhiteImpliedCopulaCdoGatheralJacquierSviJw => Some(self.mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_metric),
            TabId::AmetranoBianchettiTenorBasisFabozziHayreIoPoStripHullBrigoWwrCdsBossensVannaVolgaBarrier => Some(self.ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_metric),
            TabId::SmithWilsonUfrKalotayWilliamsFabozziCallableSchonbucherClaytonCdoBuehlerVarianceCurve => Some(self.smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_metric),
            TabId::McCullochTaxCurveAndersenBuffumCbOkaneRecoveryLockCdsDermanKaniImpliedTree => Some(self.mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_metric),
            TabId::HaganWestMonotoneConvexFabozziEffectiveDurationOasFryeAltmanDownturnLgdGatheralJacquierSviArbitrage => Some(self.hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_metric),
            TabId::MercurioRussoIborOisBasisJarrowYildirimYoyInflationDuffieLandoHybridCdsBayerFrizGatheralRoughSkew => Some(self.mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_metric),
            TabId::FilipovicLarssonTrolleLinearRationalDuffieKrishnamurthySpecialRepoDuffieSaitaWangStochasticDefaultCarrMadanNeubergerLogContract => Some(self.filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_metric),
            TabId::LyashenkoMercurioRfrInArrearsPennacchiSundaresanCocoAt1PedersenBrigoCdsIndexFepBroadieJainSeppSvjVolswap => Some(self.lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_metric),
            TabId::CieslakPovalaTrendInflationCycleGabaixKrishnamurthyVigneronMbsOasErraisGieseckeGoldbergHawkesCreditMartinBondarenkoSvixLowerBound => Some(self.cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_metric),
            TabId::BianchettiMercurioMultiCurveFraQuantoAcharyaAmihudBharathLiquidityStressBrigoAlfonsiCorrelatedCirCdsFukasawaAsymptoticSkewVarswap => Some(self.bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_metric),
            TabId::HansonSteinGreenwoodVayanosDurationSupplyFleckensteinLongstaffLustigTipsPuzzleCollinDufresneGoldsteinYangSuperSeniorCdoTodorovOptionSpotVolatility => Some(self.hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_metric),
            TabId::KlinglerSyrstadSofrRepoSpikeLongstaffMithalNeisCdsBondBasisPanSingletonSovereignCdsMedvedevScailletShortMaturitySmile => Some(self.klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_metric),
            TabId::BauerRudebuschQeSignalingBoyarchenkoFusterLuccaMbsOasAzizpourGieseckeSchwenklerDefaultClusteringBollerslevTodorovJumpFear => Some(self.bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_metric),
            TabId::GurkaynakSackSwansonFomcPathBaoPanWangBondIlliquidityCollinDufresneGoldsteinMartinCreditDeterminantsAndersenFusariTodorovLeftTail => Some(self.gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_metric),
            TabId::NakamuraSteinssonFomcInfoDickNielsenFeldhutterLandoIlliquidityBerndtDuffieCreditPremiaChristoffersenHestonJacobsVarianceKernel => Some(self.nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_metric),
            TabId::WrightInflationUncertaintyDamicoFanKitsulTipsLiquidityCulpNozawaVeronesiPseudoFirmBollerslevTodorovXuTailPredictability => Some(self.wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_metric),
            TabId::DuffieSingletonSwapSpreadChenLesmondWeiLotIlliquidityGieseckeLongstaffSchaeferStrebulaevDefaultRegimeDrechslerYaronUncertaintyJumpVrp => Some(self.duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_metric),
            TabId::BikbovChernovMacroYieldKrishnamurthyVissingJorgensenTreasuryConvenienceBhamraKuehnStrebulaevCreditEquityPanImplicitJumpFearVrp => Some(self.bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_metric),
            TabId::AngPiazzesiMacroVarHeKellyManelaIntermediaryBondHackbarthMiaoMorellecRegimeCreditBatesTwoFactorCrashSkew => Some(self.ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_metric),
            TabId::LudvigsonNgMacroPcaBondGurkaynakSackWrightTipsBreakevenEomHelwegeHuangStructuralSpreadBakshiCaoChenSvjRateSmile => Some(self.ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_metric),
            TabId::DaiSingletonYangRegimeTermStructureBongaertsDeJongDriessenBondLiquidityChenCollinDufresneGoldsteinHabitCreditNeubergerRealizedSkewnessSwap => Some(self.dai_singleton_yang_regime_term_structure_bongaerts_de_jong_driessen_bond_liquidity_chen_collin_dufresne_goldstein_habit_credit_neuberger_realized_skewness_swap_metric),
            TabId::FrootSurveyExpectationsHypothesisDengQuigleyVanOrderMbsHazardEricssonJacobsOviedoCdsDeterminantsBondarenkoPriceWeightedVariance => Some(self.froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_metric),
            TabId::BalduzziDasForesiSundaramCentralTendencyCampbellCoccoMortgageChoiceCremersDriessenMaenhoutOptionCreditAitSahaliaKaramanManciniVarswapTerm => Some(self.balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_metric),
            TabId::BekaertChoMorenoNewKeynesianYieldStantonHeterogeneousMbsBurnoutFriewaldJankowitschSubrahmanyamBondIlliquiditySantaClaraYanJumpIntensityRp => Some(self.bekaert_cho_moreno_new_keynesian_yield_stanton_heterogeneous_mbs_burnout_friewald_jankowitsch_subrahmanyam_bond_illiquidity_santa_clara_yan_jump_intensity_rp_metric),
            TabId::DuffeeHiddenFactorTermPremiumLongstaffCallableTreasuryPuzzleCovalJurekStaffordCatastropheTrancheDewBeckerGiglioForwardVarianceClaim => Some(self.duffee_hidden_factor_term_premium_longstaff_callable_treasury_puzzle_coval_jurek_stafford_catastrophe_tranche_dew_becker_giglio_forward_variance_claim_metric),
            TabId::AhnDittmarGallantQuadraticTermStructureDunnMcconnellGnmaMbsPrepaymentFeldhutterSchaeferCreditSpreadMythCarrWuShortMaturitySmileTail => Some(self.ahn_dittmar_gallant_quadratic_term_structure_dunn_mcconnell_gnma_mbs_prepayment_feldhutter_schaefer_credit_spread_myth_carr_wu_short_maturity_smile_tail_metric),
            TabId::BauerHamiltonRobustBondPremiaLouYanZhangTreasuryAuctionConcessionGieseckeIncompleteInfoCdoTodorovJumpVarianceRiskPremium => Some(self.bauer_hamilton_robust_bond_premia_lou_yan_zhang_treasury_auction_concession_giesecke_incomplete_info_cdo_todorov_jump_variance_risk_premium_metric),
            TabId::CrumpEusepiMoenchSurveyTermStructureChernovDunnLongstaffMacroPrepaymentMbsBenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsBuraschiJackwerthOptionSmileSpanning => Some(self.crump_eusepi_moench_survey_term_structure_chernov_dunn_longstaff_macro_prepayment_mbs_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_buraschi_jackwerth_option_smile_spanning_metric),
            TabId::AbrahamsAdrianCrumpMoenchYuRealNominalYieldSteinBackdoorEquityConvertibleMortensenCorrelatedAffineCdoFeunouJahanParvarOkouDownsideVrp => Some(self.abrahams_adrian_crump_moench_yu_real_nominal_yield_stein_backdoor_equity_convertible_mortensen_correlated_affine_cdo_feunou_jahan_parvar_okou_downside_vrp_metric),
            TabId::BansalShaliastovichBondUncertaintyKangPfluegerCorporateInflationOehmkeZawadowskiCdsAnatomyGarleanuPedersenPoteshmanDemandOption => Some(self.bansal_shaliastovich_bond_uncertainty_kang_pflueger_corporate_inflation_oehmke_zawadowski_cds_anatomy_garleanu_pedersen_poteshman_demand_option_metric),
            TabId::BoenkostSchmidtXccyBasisAmmannKindWildeConvertibleAndersenSideniusBasuRecursiveCdoBekaertHoerovaVixVariancePremium => Some(self.boenkost_schmidt_xccy_basis_ammann_kind_wilde_convertible_andersen_sidenius_basu_recursive_cdo_bekaert_hoerova_vix_variance_premium_metric),
            TabId::FontaineGarciaBondLiquidityKitsulWrightInflationDensityHullPredescuWhiteCdsRatingBasisContDaFonsecaImpliedSurface => Some(self.fontaine_garcia_bond_liquidity_kitsul_wright_inflation_density_hull_predescu_white_cds_rating_basis_cont_da_fonseca_implied_surface_metric),
            TabId::HuPanWangTreasuryNoiseHeMilbradtEndogenousBondLiquidityCousinLaurentLocalIntensityCdoGatheralJaissonRosenbaumRoughVol => Some(self.hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_metric),
            TabId::HordahlTristaniVestinMacroYieldSchwartzTorousProportionalHazardsMbsDuffiePedersenSingletonSovereignSpreadDumasFlemingWhaleyImpliedVolFunction => Some(self.hordahl_tristani_vestin_macro_yield_schwartz_torous_proportional_hazards_mbs_duffie_pedersen_singleton_sovereign_spread_dumas_fleming_whaley_implied_vol_function_metric),
            TabId::FilipovicTrolleInterbankRiskKorkeamakiMooreConvertibleCallKalemanovaSchmidWernerNigCdoEgloffLeippoldWuVarswapTerm => Some(self.filipovic_trolle_interbank_risk_korkeamaki_moore_convertible_call_kalemanova_schmid_werner_nig_cdo_egloff_leippold_wu_varswap_term_metric),
            TabId::DieboldRudebuschAruobaMacroYieldKauKeenanMullerEppersonMortgageAugustinSovereignCdsSlopeForesiWuCrashophobiaSmirk => Some(self.diebold_rudebusch_aruoba_macro_yield_kau_keenan_muller_epperson_mortgage_augustin_sovereign_cds_slope_foresi_wu_crashophobia_smirk_metric),
            TabId::SchrimpfSushkoRfrCreditSpreadAcharyaCarpenterHostileCallBondBurtschellGregoryLaurentRandomRecoveryCdoFilipovicGourierManciniQuadraticVarswap => Some(self.schrimpf_sushko_rfr_credit_spread_acharya_carpenter_hostile_call_bond_burtschell_gregory_laurent_random_recovery_cdo_filipovic_gourier_mancini_quadratic_varswap_metric),
            TabId::JoslinLeSingletonMacroCanonicalYieldDowningStantonWallaceTwoFactorMbsJungeTrolleCdsLiquidityBetaCarrWuNearTermImpliedVol => Some(self.joslin_le_singleton_macro_canonical_yield_downing_stanton_wallace_two_factor_mbs_junge_trolle_cds_liquidity_beta_carr_wu_near_term_implied_vol_metric),
            TabId::CorradinMaddaloniSpecialRepoScarcityBrennanKrausVolatilitySignalingConvertibleCousinJeanblancLaurentMarkovianContagionCdoKallsenMuhleKarbeVossAffineVarianceOption => Some(self.corradin_maddaloni_special_repo_scarcity_brennan_kraus_volatility_signaling_convertible_cousin_jeanblanc_laurent_markovian_contagion_cdo_kallsen_muhle_karbe_voss_affine_variance_option_metric),
            TabId::RudebuschWuMacroTaylorYieldCurveDuarteMortgageConvexityHedgingVolBerndtDouglasDuffieFergusonCdsRiskPremiumAlosLeonVivesShortTimeMallavinSkew => Some(self.rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_metric),
            TabId::EisenschmidtTapkingInterbankLiquidityBasisKingMauerCallableBondRefundingEfficiencyDuffieEcknerHorelSaitaFrailtyCorrelatedDefaultContKokholmSpotVarianceLevyVarswap => Some(self.eisenschmidt_tapking_interbank_liquidity_basis_king_mauer_callable_bond_refunding_efficiency_duffie_eckner_horel_saita_frailty_correlated_default_cont_kokholm_spot_variance_levy_varswap_metric),
            TabId::ChernovMuellerHiddenSurveyInflationYieldBoudoukhWhitelawRichardsonStantonMbsPricingBlancoBrennanMarshCdsPriceDiscoveryDeuschelFrizJacquierViolanteTailSmile => Some(self.chernov_mueller_hidden_survey_inflation_yield_boudoukh_whitelaw_richardson_stanton_mbs_pricing_blanco_brennan_marsh_cds_price_discovery_deuschel_friz_jacquier_violante_tail_smile_metric),
            TabId::TaylorWilliamsBlackSwanLiborOisBasisConstantinidesWarrantConvertibleDilutionBrigoPallaviciniTorresettiGplCdoJavaheriWilmottHaugGarchVolswapConvexity => Some(self.taylor_williams_black_swan_libor_ois_basis_constantinides_warrant_convertible_dilution_brigo_pallavicini_torresetti_gpl_cdo_javaheri_wilmott_haug_garch_volswap_convexity_metric),
            TabId::McAndrewsSarkarWangTafInterbankBasisDunnSpattDueOnSalePrepaymentPenaltyEricssonRenebyBarrierCorporateSecurityFrizGerholdGulisashviliSturmRefinedWingSmile => Some(self.mcandrews_sarkar_wang_taf_interbank_basis_dunn_spatt_due_on_sale_prepayment_penalty_ericsson_reneby_barrier_corporate_security_friz_gerhold_gulisashvili_sturm_refined_wing_smile_metric),
            TabId::CampbellSunderamViceiraNominalBondHedgeLelandAgencyCostRiskManagementDebtBuhlerTrappBondCdsLiquidityBasisSeppSvjjRealizedVarianceOption => Some(self.campbell_sunderam_viceira_nominal_bond_hedge_leland_agency_cost_risk_management_debt_buhler_trapp_bond_cds_liquidity_basis_sepp_svjj_realized_variance_option_metric),
            TabId::GyntelbergWooldridgeTrimmedInterbankFixingLewisConvertibleForcingCallDilutionOKaneLiveseyBaseCorrelationTrancheBenaimFrizRegularVariationSmileWing => Some(self.gyntelberg_wooldridge_trimmed_interbank_fixing_lewis_convertible_forcing_call_dilution_okane_livesey_base_correlation_tranche_benaim_friz_regular_variation_smile_wing_metric),
            TabId::KozickiTinsleyShiftingEndpointTermStructureBadoerJamesLongTermCorporateGapFillingPackerZhuCdsRestructuringClausePremiumKaeckAlexanderNonAffineVarianceSwap => Some(self.kozicki_tinsley_shifting_endpoint_term_structure_badoer_james_long_term_corporate_gap_filling_packer_zhu_cds_restructuring_clause_premium_kaeck_alexander_non_affine_variance_swap_metric),
            TabId::GefangKoopPotterLiborOisDecompositionFusterLoWillenIntermediaryMortgageSpreadSchonbucherSchubertCopulaIntensityJumpFordeJacquierLeeSmallTimeHestonSmile => Some(self.gefang_koop_potter_libor_ois_decomposition_fuster_lo_willen_intermediary_mortgage_spread_schonbucher_schubert_copula_intensity_jump_forde_jacquier_lee_small_time_heston_smile_metric),
            TabId::OrphanidesWeiEvolvingMacroTermStructureMauerLewellenTaxTimingCallableBondHilscherPolletWilsonEquityToCdsLeadLagKozhanNeubergerSchneiderSkewRiskPremium => Some(self.orphanides_wei_evolving_macro_term_structure_mauer_lewellen_tax_timing_callable_bond_hilscher_pollet_wilson_equity_to_cds_lead_lag_kozhan_neuberger_schneider_skew_risk_premium_metric),
            TabId::SchwarzMindTheGapLiquidityCreditSpreadChakrabortyYilmazAdverseSelectionConvertibleFreyBackhausInteractingIntensityCdoDeMarcoHillairetJacquierAtomZeroSmile => Some(self.schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_metric),
            TabId::ChunSurveyMonetaryPolicyTermStructureSarkarCallableBondRefundingProbabilitySiriwardaneDealerCapitalCdsSpreadDemeterfiDermanKamalZouVarswapStrikeGrid => Some(self.chun_survey_monetary_policy_term_structure_sarkar_callable_bond_refunding_probability_siriwardane_dealer_capital_cds_spread_demeterfi_derman_kamal_zou_varswap_strike_grid_metric),
            TabId::DubecqMonfortRenneRousselletQuadraticInterbankBasisMcConnellSchwartzLyonConvertibleNoteGrazianoRogersMarkovCdoTrancheFigueroaLopezOlafssonShortTimeLevySmile => Some(self.dubecq_monfort_renne_roussellet_quadratic_interbank_basis_mcconnell_schwartz_lyon_convertible_note_graziano_rogers_markov_cdo_tranche_figueroa_lopez_olafsson_short_time_levy_smile_metric),
            TabId::SmithTaylorPolicyRuleTermStructureNarayananLimZeroCouponCallProvisionCaoYuZhongOptionImpliedCdsSpreadLittlePantDiscreteDividendVarswapPde => Some(self.smith_taylor_policy_rule_term_structure_narayanan_lim_zero_coupon_call_provision_cao_yu_zhong_option_implied_cds_spread_little_pant_discrete_dividend_varswap_pde_metric),
            TabId::JarrowProtterLiquiditySupplyTermStructureBoudoukhRichardsonSmithWhitelawMbsConvexityDensityGlassermanSuchintabandidCorrelationCopulaCdoTrancheGobetMiriAsymptoticTimeDependentHestonSmile => Some(self.jarrow_protter_liquidity_supply_term_structure_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_glasserman_suchintabandid_correlation_copula_cdo_tranche_gobet_miri_asymptotic_time_dependent_heston_smile_metric),
            TabId::GallmeyerHollifieldZinTaylorRuleTermStructureHoSingerSinkingFundDeliveryOptionTangYanLiquidityCharacteristicsCdsSpreadNeubergerLogContractRealizedVarianceAggregation => Some(self.gallmeyer_hollifield_zin_taylor_rule_term_structure_ho_singer_sinking_fund_delivery_option_tang_yan_liquidity_characteristics_cds_spread_neuberger_log_contract_realized_variance_aggregation_metric),
            TabId::KijimaTanakaLinearBasisMultiCurveSwapLauKwokCreditSpreadResetConvertibleSchloeglOkaneDistributionalTrancheLossLorigPagliaraniPascucciExplicitImpliedVols => Some(self.kijima_tanaka_linear_basis_multi_curve_swap_lau_kwok_credit_spread_reset_convertible_schloegl_okane_distributional_tranche_loss_lorig_pagliarani_pascucci_explicit_implied_vols_metric),
            TabId::IrelandMacroNoArbitrageTermStructureDunnSpattCallableRefinancingCostCapSubrahmanyamTangWangCdsInceptionCreditRiskZhuLianHestonDiscreteVarianceSwap => Some(self.ireland_macro_no_arbitrage_term_structure_dunn_spatt_callable_refinancing_cost_cap_subrahmanyam_tang_wang_cds_inception_credit_risk_zhu_lian_heston_discrete_variance_swap_metric),
            TabId::FilipovicTrolleInterbankRiskTermStructureStantonRationalPrepaymentHeterogeneousMbsSheltonSemiAnalyticCdoSaddlepointGulisashviliAsymptoticWingTailSmile => Some(self.filipovic_trolle_interbank_risk_term_structure_stanton_rational_prepayment_heterogeneous_mbs_shelton_semi_analytic_cdo_saddlepoint_gulisashvili_asymptotic_wing_tail_smile_metric),
            TabId::BekaertEngstromGrenadierMoodyInvestorTermStructureJordanJorgensenKuipersCallablePuttableBondZhangZhouZhuEquityVolatilityJumpCdsSpreadZhengKwokGeneralizedCorridorVarianceSwap => Some(self.bekaert_engstrom_grenadier_moody_investor_term_structure_jordan_jorgensen_kuipers_callable_puttable_bond_zhang_zhou_zhu_equity_volatility_jump_cds_spread_zheng_kwok_generalized_corridor_variance_swap_metric),
            TabId::AngeliniNobiliPicilloInterbankBorrowerLenderSpreadMayersSequentialFinancingConvertibleCallHullPredescuWhiteStructuralPassageCdoTrancheFukasawaNormalizingTransformationSmile => Some(self.angelini_nobili_picillo_interbank_borrower_lender_spread_mayers_sequential_financing_convertible_call_hull_predescu_white_structural_passage_cdo_tranche_fukasawa_normalizing_transformation_smile_metric),
            TabId::JardetMonfortPegoraroNearCointegratedTermStructureKingCallableCouponBondAgencyTaxValueAcharyaJohnsonInformedBankCdsLeadLagBroadieKayaExactAffineIntegratedVariance => Some(self.jardet_monfort_pegoraro_near_cointegrated_term_structure_king_callable_coupon_bond_agency_tax_value_acharya_johnson_informed_bank_cds_lead_lag_broadie_kaya_exact_affine_integrated_variance_metric),
            TabId::BechKleeFedFundsBargainingBasisArcherLingMcgillCollateralIncomeConstrainedMbsHerbertssonMatrixAnalyticContagionCdoTrancheTehranchiLongMaturityAsymptoticSmile => Some(self.bech_klee_fed_funds_bargaining_basis_archer_ling_mcgill_collateral_income_constrained_mbs_herbertsson_matrix_analytic_contagion_cdo_tranche_tehranchi_long_maturity_asymptotic_smile_metric),
            TabId::BansalZhouRegimeSwitchingTermStructureAsquithMullinsConvertibleCallCashFlowAdvantageCarrWuJointStockOptionCdsValuationCrosbyDavisRatioGeneralizedVarianceSwap => Some(self.bansal_zhou_regime_switching_term_structure_asquith_mullins_convertible_call_cash_flow_advantage_carr_wu_joint_stock_option_cds_valuation_crosby_davis_ratio_generalized_variance_swap_metric),
            TabId::HamiltonDailyReserveMaintenanceFedFundsMatteyWallaceHousingPriceDispersionMbsBurnoutLongstaffRajanThreeFactorPortfolioCreditCdoBackusForesiWuGramCharlierYieldOptionSmile => Some(self.hamilton_daily_reserve_maintenance_fed_funds_mattey_wallace_housing_price_dispersion_mbs_burnout_longstaff_rajan_three_factor_portfolio_credit_cdo_backus_foresi_wu_gram_charlier_yield_option_smile_metric),
            TabId::BuraschiJiltsovMonetaryHabitInflationRiskPremiumKishLivingstonCallableDebtDeterminantsValueFortePenaStockImpliedCdsPriceDiscoveryCarrPeltsConvexityFreeImpliedVolatilitySurface => Some(self.buraschi_jiltsov_monetary_habit_inflation_risk_premium_kish_livingston_callable_debt_determinants_value_forte_pena_stock_implied_cds_price_discovery_carr_pelts_convexity_free_implied_volatility_surface_metric),
            TabId::AfonsoLagosOtcFedFundsSearchBargainingAmbroseButtimerEmbeddedMortgageDefaultPrepaymentKrekelDistressedStochasticRecoveryCdoTrancheRomanoTouziCorrelatedStochasticVolSmile => Some(self.afonso_lagos_otc_fed_funds_search_bargaining_ambrose_buttimer_embedded_mortgage_default_prepayment_krekel_distressed_stochastic_recovery_cdo_tranche_romano_touzi_correlated_stochastic_vol_smile_metric),
            TabId::MonfortPegoraroSwitchingVarmaTermStructureLoncarskiTerHorstVeldConvertibleArbitrageDeltaNordenWeberStockCdsBondCoMovementLeadKellerResselMuhleKarbeVarianceOptionAsymptotics => Some(self.monfort_pegoraro_switching_varma_term_structure_loncarski_ter_horst_veld_convertible_arbitrage_delta_norden_weber_stock_cds_bond_co_movement_lead_keller_ressel_muhle_karbe_variance_option_asymptotics_metric),
            TabId::FurfineInterbankOvernightCreditTieringLacourLittleBorrowerCreditMigrationPrepaymentTarashevZhuCorrelationMisspecificationCdoTrancheDurrlemanSpotDynamicsLocalImpliedVolSurface => Some(self.furfine_interbank_overnight_credit_tiering_lacour_little_borrower_credit_migration_prepayment_tarashev_zhu_correlation_misspecification_cdo_tranche_durrleman_spot_dynamics_local_implied_vol_surface_metric),
            TabId::AngPiazzesiWeiYieldCurveGdpGrowthForecastSarkarHongCallableCorporateBondEffectiveDurationJorionZhangIntraIndustryCdsCreditContagionJacquierRoomeForwardStartImpliedVolAsymptotics => Some(self.ang_piazzesi_wei_yield_curve_gdp_growth_forecast_sarkar_hong_callable_corporate_bond_effective_duration_jorion_zhang_intra_industry_cds_credit_contagion_jacquier_roome_forward_start_implied_vol_asymptotics_metric),
            TabId::PooleWhitesellCorridorReserveDemandGreenShovenInterestRateLockInMortgageDurationChapovskyRennieTavaresStochasticIntensityCdoRenMadanQianCalibratedLocalStochasticVol => Some(self.poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_metric),
            TabId::BernankeReinhartSackMonetaryPolicyAlternativesYieldChoiGetmanskyTookesConvertibleArbitrageLiquidityDasHanounaSarinAccountingTransparencyCdsSpreadHowisonRafailidisRasmussenVolatilityDerivativesPde => Some(self.bernanke_reinhart_sack_monetary_policy_alternatives_yield_choi_getmansky_tookes_convertible_arbitrage_liquidity_das_hanouna_sarin_accounting_transparency_cds_spread_howison_rafailidis_rasmussen_volatility_derivatives_pde_metric),
            TabId::CarpenterDemiralpLiquidityEffectReserveBalancesTitmanTorousCommercialMortgageContingentClaimsFingerOneFactorCreditmetricsCdoGranularityAntonovKonikovSpectorFreeBoundarySabrSmile => Some(self.carpenter_demiralp_liquidity_effect_reserve_balances_titman_torous_commercial_mortgage_contingent_claims_finger_one_factor_creditmetrics_cdo_granularity_antonov_konikov_spector_free_boundary_sabr_smile_metric),
            TabId::KuttnerMonetaryPolicySurprisesBillBondYieldBlissRonnCallableTreasuryImpliedVolatilitySpreadNashikkarSubrahmanyamMahantiLatentLiquidityCdsBasisSwishchukMarkovModulatedStochasticVolVarianceSwap => Some(self.kuttner_monetary_policy_surprises_bill_bond_yield_bliss_ronn_callable_treasury_implied_volatility_spread_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis_swishchuk_markov_modulated_stochastic_vol_variance_swap_metric),
            TabId::BartoliniBertolaPratiDayToDayMonetaryPolicyFedFundsCaplinFreemanTracyCollateralDamageRegionalMbsRefinancingMortensenIntensityGammaStructuralCdoTrancheCastagnaMercurioConsistentVannaVolgaFxSmile => Some(self.bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing_mortensen_intensity_gamma_structural_cdo_tranche_castagna_mercurio_consistent_vanna_volga_fx_smile_metric),
            TabId::FlemingRemolonaMacroAnnouncementYieldCurveResponseGreenRiskShiftingConvertibleWarrantDebtBaiWuFirmFundamentalsAnchoredCdsSpreadElliottSiuChanRegimeSwitchingHestonVolatilitySwap => Some(self.fleming_remolona_macro_announcement_yield_curve_response_green_risk_shifting_convertible_warrant_debt_bai_wu_firm_fundamentals_anchored_cds_spread_elliott_siu_chan_regime_switching_heston_volatility_swap_metric),
            TabId::AshcraftMcAndrewsSkeiePrecautionaryReservesInterbankHendershottVanOrderContingentClaimsMortgageRefinancingPykhtinMultiFactorGaussianCopulaGranularityCdoFouqueLorigSircarSecondOrderMultiscaleVolSmile => Some(self.ashcraft_mcandrews_skeie_precautionary_reserves_interbank_hendershott_van_order_contingent_claims_mortgage_refinancing_pykhtin_multi_factor_gaussian_copula_granularity_cdo_fouque_lorig_sircar_second_order_multiscale_vol_smile_metric),
            TabId::BalduzziBertolaForesiTargetChangeTermStructureVuNonconvertibleBondCallDelayWealthTransferQiuYuEndogenousDealerDepthCdsLiquidityBernardCuiDiscreteSamplingVarianceSwapAsymptotics => Some(self.balduzzi_bertola_foresi_target_change_term_structure_vu_nonconvertible_bond_call_delay_wealth_transfer_qiu_yu_endogenous_dealer_depth_cds_liquidity_bernard_cui_discrete_sampling_variance_swap_asymptotics_metric),
            TabId::DemiralpPreslopskyWhitesellFedFundsIntradayRegimeConstantinidesCompetitiveBlockWarrantConversionGordyAsymptoticSingleRiskFactorPortfolioInvariantCdoDermanKaniStochasticImpliedTreeSurfaceDrift => Some(self.demiralp_preslopsky_whitesell_fed_funds_intraday_regime_constantinides_competitive_block_warrant_conversion_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo_derman_kani_stochastic_implied_tree_surface_drift_metric),
            TabId::PooleRascheThorntonMarketAnticipationMonetaryPolicyEderingtonStockRefundingCallOptimalDelayYieldCampbellTakslerIdiosyncraticEquityVolatilityCreditSpreadItkinCarrGeneralizedPowerLevyVarianceSwap => Some(self.poole_rasche_thornton_market_anticipation_monetary_policy_ederington_stock_refunding_call_optimal_delay_yield_campbell_taksler_idiosyncratic_equity_volatility_credit_spread_itkin_carr_generalized_power_levy_variance_swap_metric),
            TabId::ClouseDowDiscountWindowStigmaFixedCostFedFundsMcConnellSinghRationalPrepaymentCmoTrancheValuationGibsonSyntheticCdoTrancheCorrelationLeverageBrittenJonesNeubergerOptionImpliedStochasticVol => Some(self.clouse_dow_discount_window_stigma_fixed_cost_fed_funds_mcconnell_singh_rational_prepayment_cmo_tranche_valuation_gibson_synthetic_cdo_tranche_correlation_leverage_britten_jones_neuberger_option_implied_stochastic_vol_metric),
            TabId::BackusZinReverseEngineeringArmaYieldCurveCrabbeCallableCorporateBondInterestRateUncertaintyRutkowskiArmstrongCreditDefaultSwaptionFepCuiKirkbyNguyenGeneralStochasticVolDiscreteVarswap => Some(self.backus_zin_reverse_engineering_arma_yield_curve_crabbe_callable_corporate_bond_interest_rate_uncertainty_rutkowski_armstrong_credit_default_swaption_fep_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap_metric),
            TabId::HoSaundersDealerInterestRateMarginInterbankSpreadMikkelsonConvertibleDebtForcedConversionSignalingFreyMcNeilDependentDefaultsLatentVariableCdoRubinsteinImpliedBinomialTreeEdgeworthSmile => Some(self.ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_metric),
            TabId::AngPiazzesiBergomiGordyPykhtinKunitomoGibsonBauerBekaertKalkbrenerObizhaevaBnsMerton => Some(self.ang_piazzesi_bergomi_gordy_pykhtin_kunitomo_gibson_bauer_bekaert_kalkbrener_obizhaeva_bns_merton_metric),
        }
    }
}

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
    #[allow(clippy::collapsible_if)]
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
        if let Some(r) = &self.spot_block {
            if self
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
                })
            {
                return Err("invalid or unbound spot block");
            }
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
            if let Some(curvature) = &self.curvature {
                if !r.winner.iter().any(|w| w == curvature.as_ref()) {
                    return Err("displayed curvature differs from selected proposal");
                }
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
