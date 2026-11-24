//! Owned proposal snapshot for unified Basel `MAR21.58–61` / `MAR22.36–45` `FRTB-CTP`,
//! `MAR30–MAR33` `FRTB-IMA / SA` desk election, `MAR31.12` / `MAR33.16–17` `NMRF` vendor
//! data-feed subscription, single-reverse-pass `(date, trade)` DAG Euler attribution, and
//! `CRE54` `QCCP` central-clearing capital.
//!
//! Generic `Dual2<Q>` derivative width is validated and converted into owned `'static`
//! scalar-output quote jets so an installed proposal never borrows its prepared grid.

use crate::{MarketSnapshot, ScenarioKind, WorkstationFrameData};
use ql_ad::Dual2;
use ql_portfolio::{
    FRTB_CTP_IMA_PROOF_SCOPE, FrtbCtpImaBnbReport, FrtbCtpImaBound, FrtbCtpImaDecision,
    FrtbImaDeskEulerAttribution, PreparedFrtbCtpImaBnb, QccpClearingFrtbCapStatus,
    QccpClearingFrtbContext, QccpClearingFrtbRoute, QccpClearingFrtbSearchStatus,
};
use ql_xva::{
    FrtbCtpBucketReport, FrtbCtpDrcReport, FrtbCtpPositionReport, FrtbSecSbmReport,
    FrtbSecSbmScenarioBreakdown, ImaDagAttributionReport, QccpMemberCharge, QccpReport,
};
use std::collections::BTreeSet;
use std::sync::Arc;

/// Canonical 22 output jet identifiers for `FRTB-CTP + IMA/SA + NMRF + QCCP` proposals.
pub const FRTB_CTP_IMA_OUTPUT_NAMES: [&str; 22] = [
    "ctp_sbm_delta",
    "ctp_sbm_vega",
    "ctp_sbm_curvature",
    "ctp_sbm_low",
    "ctp_sbm_medium",
    "ctp_sbm_high",
    "ctp_sbm_charge",
    "ctp_drc_long_jtd",
    "ctp_drc_abs_short_jtd",
    "ctp_drc_charge",
    "ctp_drc_rwa",
    "ima_c_a",
    "amber_plat_surcharge_h",
    "nmrf_ses_capital",
    "drc_ima_capital",
    "sa_fallback_capital",
    "ima_acr_capital",
    "market_risk_capital",
    "qccp_capital",
    "total_regulatory_capital",
    "execution_and_vendor_cost",
    "objective",
];

/// Proof-scope tag certifying outward-rounded IEEE-754 interval branch-and-bound over
/// `FRTB-CTP + IMA/SA + NMRF + QCCP`.
pub const FRTB_CTP_IMA_QCCP_PROOF_SCOPE: &str = FRTB_CTP_IMA_PROOF_SCOPE;

/// Validation error returned when constructing or installing a [`FrtbCtpImaQuoteSnapshot`].
pub type FrtbCtpImaQuoteSnapshotError = &'static str;

/// Owned `'static` second-order scalar-output quote jet extracted from a certified `Dual2<Q>` winner.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbCtpImaOutputJet {
    id: &'static str,
    unit: String,
    value: f64,
    gradient: Vec<f64>,
    hessian: Vec<Vec<f64>>,
    quote_ids: Arc<[String]>,
    parameter_version: Arc<str>,
    proof_scope: &'static str,
    branch_local_smooth: bool,
}

impl FrtbCtpImaOutputJet {
    pub fn id(&self) -> &'static str {
        self.id
    }

    pub fn unit(&self) -> &str {
        &self.unit
    }

    pub fn value(&self) -> f64 {
        self.value
    }

    pub fn gradient(&self) -> &[f64] {
        &self.gradient
    }

    pub fn hessian(&self) -> &[Vec<f64>] {
        &self.hessian
    }

    pub fn quote_ids(&self) -> &[String] {
        &self.quote_ids
    }

    pub fn parameter_version(&self) -> &str {
        &self.parameter_version
    }

    pub fn proof_scope(&self) -> &'static str {
        self.proof_scope
    }

    pub fn branch_local_smooth(&self) -> bool {
        self.branch_local_smooth
    }
}

/// Proposal availability state on a [`FrtbCtpImaWorkstationFrame`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrtbCtpImaAvailability {
    Unavailable,
    Proposal,
}

/// Combined live workstation frame and optional `FRTB-CTP + IMA/SA + NMRF + QCCP` proposal.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbCtpImaWorkstationFrame {
    pub legacy: WorkstationFrameData,
    pub snapshot: Option<Arc<FrtbCtpImaQuoteSnapshot>>,
    pub availability: FrtbCtpImaAvailability,
}

/// Owned `'static` regulatory quote snapshot for `FRTB-CTP + IMA/SA + NMRF + QCCP`.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbCtpImaQuoteSnapshot {
    context: Arc<QccpClearingFrtbContext>,
    outputs: Vec<FrtbCtpImaOutputJet>,
    market_binding: MarketSnapshot,
    scenario: ScenarioKind,
    parameter_version: Arc<str>,
    proof_scope: &'static str,
    branch_local_smooth: bool,
    ctp_drc: FrtbCtpDrcReport<f64>,
    ctp_sbm: FrtbSecSbmReport<f64>,
    qccp: Option<QccpReport<f64>>,
    ima_dag_attribution: ImaDagAttributionReport,
    desk_euler_attributions: Vec<FrtbImaDeskEulerAttribution>,
    nmrf_bucket_ids: Vec<String>,
    nmrf_vendor_costs: Vec<f64>,
    ctp_hedge_ids: Vec<String>,
    decision: FrtbCtpImaDecision,
    cap_status: QccpClearingFrtbCapStatus,
    interval_proof: FrtbCtpImaBound,
    market_risk_enclosure: FrtbCtpImaBound,
    ctp_drc_enclosure: FrtbCtpImaBound,
    ctp_sbm_enclosure: FrtbCtpImaBound,
    ima_acr_enclosure: FrtbCtpImaBound,
    qccp_enclosure: Option<FrtbCtpImaBound>,
}

fn near(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()))
}

fn valid_bound(bound: FrtbCtpImaBound) -> bool {
    bound.lo().is_finite() && bound.hi().is_finite() && bound.lo() <= bound.hi()
}

fn validate_jet<const Q: usize>(jet: &Dual2<Q>) -> Result<(), FrtbCtpImaQuoteSnapshotError> {
    if !jet.val.is_finite() {
        return Err("non-finite FRTB-CTP-IMA/QCCP jet value");
    }
    if jet.d1.iter().any(|x| !x.is_finite()) {
        return Err("non-finite FRTB-CTP-IMA/QCCP jet gradient");
    }
    for i in 0..Q {
        for j in 0..Q {
            let v = jet.d2[i][j];
            if !v.is_finite() {
                return Err("non-finite FRTB-CTP-IMA/QCCP jet Hessian");
            }
            if j < i && !near(v, jet.d2[j][i]) {
                return Err("nonsymmetric FRTB-CTP-IMA/QCCP jet Hessian");
            }
        }
    }
    Ok(())
}

fn same_jet<const Q: usize>(a: &Dual2<Q>, b: &Dual2<Q>) -> bool {
    if !near(a.val, b.val) {
        return false;
    }
    for i in 0..Q {
        if !near(a.d1[i], b.d1[i]) {
            return false;
        }
        for j in 0..Q {
            if !near(a.d2[i][j], b.d2[i][j]) {
                return false;
            }
        }
    }
    true
}

fn validate_market(market: &MarketSnapshot) -> Result<(), FrtbCtpImaQuoteSnapshotError> {
    if market.ois_quotes.iter().any(|x| !x.is_finite())
        || market.fwd_quotes.iter().any(|x| !x.is_finite())
        || market
            .inflation_quotes
            .iter()
            .any(|(id, q)| id.trim().is_empty() || !q.is_finite())
        || ![
            market.eq_spot,
            market.eq_vol,
            market.heston_params.v0,
            market.heston_params.kappa,
            market.heston_params.theta,
            market.heston_params.sigma_v,
            market.heston_params.rho,
        ]
        .into_iter()
        .all(f64::is_finite)
    {
        return Err("non-finite market binding");
    }
    Ok(())
}

fn scalar_sec_scenario<const Q: usize>(
    s: &FrtbSecSbmScenarioBreakdown<Dual2<Q>>,
) -> FrtbSecSbmScenarioBreakdown<f64> {
    FrtbSecSbmScenarioBreakdown {
        delta: s.delta.val,
        vega: s.vega.val,
        curvature: s.curvature.val,
        total: s.total.val,
    }
}

fn scalar_ctp_sbm<const Q: usize>(s: &FrtbSecSbmReport<Dual2<Q>>) -> FrtbSecSbmReport<f64> {
    FrtbSecSbmReport {
        risk_class: s.risk_class,
        low: scalar_sec_scenario(&s.low),
        medium: scalar_sec_scenario(&s.medium),
        high: scalar_sec_scenario(&s.high),
        charge: s.charge.val,
        rwa: s.rwa.val,
    }
}

fn scalar_ctp_drc<const Q: usize>(d: &FrtbCtpDrcReport<Dual2<Q>>) -> FrtbCtpDrcReport<f64> {
    FrtbCtpDrcReport {
        positions: d
            .positions
            .iter()
            .map(|p| FrtbCtpPositionReport {
                position_id: p.position_id.clone(),
                bucket_id: p.bucket_id,
                pool_id: p.pool_id.clone(),
                is_long: p.is_long,
                maturity_weight: p.maturity_weight,
                drc_fractional_weight: p.drc_fractional_weight.val,
                gross_maturity_scaled_jtd: p.gross_maturity_scaled_jtd.val,
                net_maturity_scaled_jtd: p.net_maturity_scaled_jtd.val,
            })
            .collect(),
        buckets: d
            .buckets
            .iter()
            .map(|b| FrtbCtpBucketReport {
                bucket_id: b.bucket_id,
                sum_long_jtd: b.sum_long_jtd.val,
                sum_abs_short_jtd: b.sum_abs_short_jtd.val,
                weighted_long_jtd: b.weighted_long_jtd.val,
                weighted_short_jtd: b.weighted_short_jtd.val,
                raw_weighted_net: b.raw_weighted_net.val,
                drc_b: b.drc_b.val,
            })
            .collect(),
        portfolio_hbr: d.portfolio_hbr.val,
        total_long_jtd: d.total_long_jtd.val,
        total_abs_short_jtd: d.total_abs_short_jtd.val,
        total_drc: d.total_drc.val,
        total_rwa: d.total_rwa.val,
    }
}

fn scalar_qccp<const Q: usize>(q: &QccpReport<Dual2<Q>>) -> QccpReport<f64> {
    QccpReport {
        profile: q.profile,
        k_ccp: q.k_ccp.val,
        members: q
            .members
            .iter()
            .map(|m| QccpMemberCharge {
                account_id: m.account_id.clone(),
                member_id: m.member_id.clone(),
                identity: m.identity,
                ead: m.ead.val,
                trade_exposure_risk_weight: m.trade_exposure_risk_weight.val,
                trade_exposure_capital: m.trade_exposure_capital.val,
                default_fund_capital: m.default_fund_capital.val,
                k_cm: m.k_cm.val,
                cap_applied: m.cap_applied,
            })
            .collect(),
        total_trade_exposure_capital: q.total_trade_exposure_capital.val,
        total_default_fund_capital: q.total_default_fund_capital.val,
        uncapped_k_cm: q.uncapped_k_cm.val,
        total_k_cm: q.total_k_cm.val,
        non_qccp_cap: q.non_qccp_cap.map(|cap| cap.val),
        cap_applied: q.cap_applied,
        non_differentiable: q.non_differentiable,
    }
}

fn output_unit(ccy: &str, id: &str) -> String {
    let suffix = match id {
        "ctp_drc_long_jtd" | "ctp_drc_abs_short_jtd" => "JTD",
        "ctp_drc_rwa" => "RWA",
        "execution_and_vendor_cost" => "cost",
        "objective" => "objective",
        _ => "capital",
    };
    format!("{ccy} {suffix}")
}

impl FrtbCtpImaQuoteSnapshot {
    /// Validates and constructs an owned `'static` snapshot using `report.context.parameter_version`.
    pub fn from_solved<const Q: usize>(
        prepared: &PreparedFrtbCtpImaBnb<Q>,
        report: &FrtbCtpImaBnbReport<Q>,
        market_binding: MarketSnapshot,
        scenario: ScenarioKind,
    ) -> Result<Self, FrtbCtpImaQuoteSnapshotError> {
        Self::from_report(
            prepared,
            report,
            market_binding,
            scenario,
            &report.context.parameter_version,
        )
    }

    /// Validates all structural, `Dual2<Q>`, `CTP`, `IMA` DAG Euler, `CRE54` `QCCP`, and
    /// outward-rounded interval invariants before converting `report` into an owned snapshot.
    pub fn from_report<const Q: usize>(
        prepared: &PreparedFrtbCtpImaBnb<Q>,
        report: &FrtbCtpImaBnbReport<Q>,
        market_binding: MarketSnapshot,
        scenario: ScenarioKind,
        parameter_version: &str,
    ) -> Result<Self, FrtbCtpImaQuoteSnapshotError> {
        validate_market(&market_binding)?;
        if Q == 0 || report.context.quotes.len() != Q {
            return Err("FRTB-CTP-IMA/QCCP quote dimension mismatch");
        }
        let mut seen_quote_ids = BTreeSet::new();
        for q in &report.context.quotes {
            if q.id.trim().is_empty()
                || !seen_quote_ids.insert(q.id.as_str())
                || !q.raw_value.is_finite()
                || !q.unit.is_finite()
                || q.unit <= 0.0
                || !q.display_bump.is_finite()
                || q.display_bump <= 0.0
            {
                return Err("FRTB-CTP-IMA/QCCP invalid quote coordinate metadata");
            }
        }
        if prepared.topology_digest() != report.topology_digest
            || prepared.cardinality() != report.full_cardinality
            || prepared.context() != &report.context
            || report.proof_scope != FRTB_CTP_IMA_PROOF_SCOPE
        {
            return Err("FRTB-CTP-IMA/QCCP source report does not match prepared topology");
        }
        if report.status != QccpClearingFrtbSearchStatus::GlobalGridOptimum
            || report.full_cardinality == 0
            || report.visited_leaves.checked_add(report.pruned_leaves)
                != Some(report.full_cardinality)
            || report.pruned_by_cap.checked_add(report.pruned_by_bound)
                != Some(report.pruned_leaves)
        {
            return Err("FRTB-CTP-IMA/QCCP report is not a certified global grid optimum");
        }
        if parameter_version.trim().is_empty()
            || report.context.parameter_version != parameter_version
            || report.context.as_of != market_binding.ref_date
            || report.context.scenario_tag != format!("{scenario:?}")
            || report.context.reporting_currency.len() != 3
            || !report
                .context
                .reporting_currency
                .bytes()
                .all(|b| b.is_ascii_uppercase())
        {
            return Err("FRTB-CTP-IMA/QCCP context/date/scenario/version binding mismatch");
        }

        let w = report
            .winner
            .as_ref()
            .ok_or("FRTB-CTP-IMA/QCCP proposal has no feasible winner")?;
        if !w.financial_bits_equal
            || w.decision.rank >= report.full_cardinality
            || w.decision.ctp_hedge_index >= prepared.axes().ctp_hedge_lots.len()
            || w.decision.ctp_hedge_lots.len() != prepared.ctp_hedges().len()
            || w.decision.ctp_hedge_lots
                != prepared.axes().ctp_hedge_lots[w.decision.ctp_hedge_index]
            || w.decision.ctp_hedge_lots.iter().any(|x| !x.is_finite())
            || w.decision.quote_hedge_coordinates.len() != Q
            || w.decision
                .quote_hedge_coordinates
                .iter()
                .any(|x| !x.is_finite())
            || !prepared.axes().routes.contains(&w.decision.route)
            || !prepared
                .axes()
                .desk_ima_masks
                .contains(&w.decision.desk_ima_mask)
            || !prepared
                .axes()
                .nmrf_subscription_masks
                .contains(&w.decision.nmrf_subscription_mask)
            || !prepared
                .axes()
                .client_account_routes
                .contains(&w.decision.client_account_route)
            || !prepared
                .axes()
                .default_fund_routes
                .contains(&w.decision.default_fund_route)
        {
            return Err("FRTB-CTP-IMA/QCCP winner parity or decision metadata invalid");
        }

        for jet in [
            &w.objective,
            &w.total_regulatory_capital,
            &w.market_risk_capital,
            &w.ctp_drc_capital,
            &w.ctp_sbm_capital,
            &w.ima_acr_capital,
            &w.ima_c_a,
            &w.amber_plat_surcharge_h,
            &w.nmrf_ses_capital,
            &w.drc_ima_capital,
            &w.sa_fallback_capital,
            &w.execution_and_vendor_cost,
        ] {
            validate_jet(jet)?;
        }

        // 1. Validate CTP SbM scenarios, Hessians, and binding scenario charge.
        for sc in [&w.ctp_sbm.low, &w.ctp_sbm.medium, &w.ctp_sbm.high] {
            validate_jet(&sc.delta)?;
            validate_jet(&sc.vega)?;
            validate_jet(&sc.curvature)?;
            validate_jet(&sc.total)?;
            if sc.delta.val < 0.0
                || sc.vega.val < 0.0
                || sc.curvature.val < 0.0
                || !near(sc.delta.val + sc.vega.val + sc.curvature.val, sc.total.val)
            {
                return Err("FRTB-CTP-IMA/QCCP CTP SbM scenario component identity failed");
            }
        }
        validate_jet(&w.ctp_sbm.charge)?;
        validate_jet(&w.ctp_sbm.rwa)?;
        let binding_sc = if w.ctp_sbm.low.total.val >= w.ctp_sbm.medium.total.val
            && w.ctp_sbm.low.total.val >= w.ctp_sbm.high.total.val
        {
            &w.ctp_sbm.low
        } else if w.ctp_sbm.medium.total.val >= w.ctp_sbm.high.total.val {
            &w.ctp_sbm.medium
        } else {
            &w.ctp_sbm.high
        };
        if w.ctp_sbm.charge.val < 0.0
            || w.ctp_sbm.rwa.val < 0.0
            || !near(binding_sc.total.val, w.ctp_sbm.charge.val)
            || !near(w.ctp_sbm.charge.val * 12.5, w.ctp_sbm.rwa.val)
            || !same_jet(&w.ctp_sbm_capital, &w.ctp_sbm.charge)
        {
            return Err("FRTB-CTP-IMA/QCCP CTP SbM binding scenario or RWA identity failed");
        }

        // 2. Validate CTP DRC positions, portfolio HBR, 0.5-floored bucket DRCs, and RWA.
        validate_jet(&w.ctp_drc.portfolio_hbr)?;
        validate_jet(&w.ctp_drc.total_long_jtd)?;
        validate_jet(&w.ctp_drc.total_abs_short_jtd)?;
        validate_jet(&w.ctp_drc.total_drc)?;
        validate_jet(&w.ctp_drc.total_rwa)?;
        if !(0.0..=1.0).contains(&w.ctp_drc.portfolio_hbr.val)
            || w.ctp_drc.total_long_jtd.val < 0.0
            || w.ctp_drc.total_abs_short_jtd.val < 0.0
            || w.ctp_drc.total_drc.val < 0.0
            || w.ctp_drc.total_rwa.val < 0.0
        {
            return Err("FRTB-CTP-IMA/QCCP CTP HBR or JTD domain check failed");
        }
        for pos in &w.ctp_drc.positions {
            if !pos.maturity_weight.is_finite() || pos.maturity_weight <= 0.0 {
                return Err("FRTB-CTP-IMA/QCCP invalid CTP DRC position maturity weight");
            }
            validate_jet(&pos.drc_fractional_weight)?;
            validate_jet(&pos.gross_maturity_scaled_jtd)?;
            validate_jet(&pos.net_maturity_scaled_jtd)?;
        }
        let mut bucket_long_sum = 0.0;
        let mut bucket_short_sum = 0.0;
        let mut bucket_drc_b_sum = 0.0;
        for b in &w.ctp_drc.buckets {
            validate_jet(&b.sum_long_jtd)?;
            validate_jet(&b.sum_abs_short_jtd)?;
            validate_jet(&b.weighted_long_jtd)?;
            validate_jet(&b.weighted_short_jtd)?;
            validate_jet(&b.raw_weighted_net)?;
            validate_jet(&b.drc_b)?;
            let expected_raw =
                b.weighted_long_jtd.val - w.ctp_drc.portfolio_hbr.val * b.weighted_short_jtd.val;
            let expected_drc_b = b.raw_weighted_net.val.max(0.5 * b.raw_weighted_net.val);
            if b.sum_long_jtd.val < 0.0
                || b.sum_abs_short_jtd.val < 0.0
                || b.weighted_long_jtd.val < 0.0
                || b.weighted_short_jtd.val < 0.0
                || !near(expected_raw, b.raw_weighted_net.val)
                || !near(expected_drc_b, b.drc_b.val)
            {
                return Err("FRTB-CTP-IMA/QCCP CTP bucket 0.5-floored DRC identity failed");
            }
            bucket_long_sum += b.sum_long_jtd.val;
            bucket_short_sum += b.sum_abs_short_jtd.val;
            bucket_drc_b_sum += b.drc_b.val;
        }
        let denom_jtd = w.ctp_drc.total_long_jtd.val + w.ctp_drc.total_abs_short_jtd.val;
        let hbr_ok = if denom_jtd > 0.0 {
            near(
                w.ctp_drc.portfolio_hbr.val * denom_jtd,
                w.ctp_drc.total_long_jtd.val,
            )
        } else {
            near(w.ctp_drc.portfolio_hbr.val, 0.0)
        };
        if !hbr_ok
            || !near(bucket_long_sum, w.ctp_drc.total_long_jtd.val)
            || !near(bucket_short_sum, w.ctp_drc.total_abs_short_jtd.val)
            || !near(bucket_drc_b_sum.max(0.0), w.ctp_drc.total_drc.val)
            || !near(w.ctp_drc.total_drc.val * 12.5, w.ctp_drc.total_rwa.val)
            || !same_jet(&w.ctp_drc_capital, &w.ctp_drc.total_drc)
        {
            return Err("FRTB-CTP-IMA/QCCP CTP DRC aggregation or RWA identity failed");
        }

        // 3. Validate FRTB-IMA statutory capital and single-pass DAG Euler conservation.
        let dag = &w.ima_dag_attribution;
        if w.ima_c_a.val < 0.0
            || w.amber_plat_surcharge_h.val < 0.0
            || w.nmrf_ses_capital.val < 0.0
            || w.drc_ima_capital.val < 0.0
            || w.sa_fallback_capital.val < 0.0
            || w.ima_acr_capital.val < 0.0
            || !near(
                w.ima_c_a.val
                    + w.amber_plat_surcharge_h.val
                    + w.drc_ima_capital.val
                    + w.sa_fallback_capital.val,
                w.ima_acr_capital.val,
            )
        {
            return Err("FRTB-CTP-IMA/QCCP IMA statutory ACR decomposition failed");
        }
        if ![
            dag.acr_total,
            dag.c_a,
            dag.imcc_current,
            dag.ses_current,
            dag.amber_plat_surcharge_h,
            dag.drc_ima,
            dag.sa_fallback,
            dag.frozen_prior_history_acr,
            dag.euler_reconstruction_sum,
            dag.euler_conservation_residual,
        ]
        .into_iter()
        .all(f64::is_finite)
            || dag.euler_conservation_residual < 0.0
            || dag.euler_conservation_residual > 1e-8
            || dag.trade_acr_attributions.is_empty()
            || dag.trade_acr_attributions.iter().any(|x| !x.is_finite())
            || dag
                .trade_imcc_current_attributions
                .iter()
                .any(|x| !x.is_finite())
            || dag
                .trade_ses_current_attributions
                .iter()
                .any(|x| !x.is_finite())
            || dag
                .scope_ratio_cancellation_residuals
                .iter()
                .any(|x| !x.is_finite())
        {
            return Err("FRTB-CTP-IMA/QCCP IMA DAG attribution finiteness or residual failed");
        }
        if w.desk_euler_attributions.len() != prepared.desks().len() {
            return Err("FRTB-CTP-IMA/QCCP desk Euler attribution length mismatch");
        }
        let mut desk_euler_sum = 0.0;
        for (d_idx, (desk_spec, (desk_id, zone, elected_ima, euler_acr))) in prepared
            .desks()
            .iter()
            .zip(&w.desk_euler_attributions)
            .enumerate()
        {
            let expected_elected = ((w.decision.desk_ima_mask >> d_idx) & 1) == 1;
            if desk_id != &desk_spec.desk_id
                || *zone != desk_spec.plat_zone
                || *elected_ima != expected_elected
                || (!zone.is_ima_eligible() && *elected_ima)
                || !euler_acr.is_finite()
            {
                return Err("FRTB-CTP-IMA/QCCP desk PLAT/election/Euler metadata mismatch");
            }
            desk_euler_sum += *euler_acr;
        }
        let trade_euler_sum: f64 = dag.trade_acr_attributions.iter().sum();
        if !near(dag.acr_total, w.ima_acr_capital.val)
            || !near(dag.c_a, w.ima_c_a.val)
            || !near(dag.amber_plat_surcharge_h, w.amber_plat_surcharge_h.val)
            || !near(dag.drc_ima, w.drc_ima_capital.val)
            || !near(dag.sa_fallback, w.sa_fallback_capital.val)
            || !near(
                trade_euler_sum + dag.frozen_prior_history_acr,
                dag.euler_reconstruction_sum,
            )
            || !near(dag.euler_reconstruction_sum, w.ima_acr_capital.val)
            || !near(
                desk_euler_sum + dag.frozen_prior_history_acr,
                w.ima_acr_capital.val,
            )
        {
            return Err("FRTB-CTP-IMA/QCCP IMA DAG Euler conservation identity failed");
        }

        // 4. Validate QCCP vs Bilateral clearing route and CRE54.40 cap identities.
        let (qccp_k_cm_val, qccp_cap_jet) = match w.decision.route {
            QccpClearingFrtbRoute::Qccp => {
                let (Some(q), Some(q_cap), Some(q_enc)) =
                    (&w.qccp, &w.qccp_capital, w.qccp_enclosure)
                else {
                    return Err("FRTB-CTP-IMA/QCCP cleared winner missing QCCP report/enclosure");
                };
                validate_jet(&q.k_ccp)?;
                validate_jet(&q.total_trade_exposure_capital)?;
                validate_jet(&q.total_default_fund_capital)?;
                validate_jet(&q.uncapped_k_cm)?;
                validate_jet(&q.total_k_cm)?;
                validate_jet(q_cap)?;
                if let Some(ref cap) = q.non_qccp_cap {
                    validate_jet(cap)?;
                    if cap.val < 0.0
                        || q.cap_applied != (cap.val < q.uncapped_k_cm.val)
                        || !near(q.total_k_cm.val, q.uncapped_k_cm.val.min(cap.val))
                    {
                        return Err("FRTB-CTP-IMA/QCCP CRE54.40 cap identity failed");
                    }
                } else if q.cap_applied || !near(q.total_k_cm.val, q.uncapped_k_cm.val) {
                    return Err("FRTB-CTP-IMA/QCCP uncapped K_CM identity failed");
                }
                let mut member_trade_sum = 0.0;
                let mut member_df_sum = 0.0;
                for m in &q.members {
                    validate_jet(&m.ead)?;
                    validate_jet(&m.trade_exposure_risk_weight)?;
                    validate_jet(&m.trade_exposure_capital)?;
                    validate_jet(&m.default_fund_capital)?;
                    validate_jet(&m.k_cm)?;
                    if m.ead.val < 0.0
                        || m.trade_exposure_risk_weight.val < 0.0
                        || m.trade_exposure_capital.val < 0.0
                        || m.default_fund_capital.val < 0.0
                        || m.k_cm.val < 0.0
                        || m.cap_applied != q.cap_applied
                        || !near(
                            m.ead.val * 0.08 * m.trade_exposure_risk_weight.val,
                            m.trade_exposure_capital.val,
                        )
                        || !near(
                            m.trade_exposure_capital.val + m.default_fund_capital.val,
                            m.k_cm.val,
                        )
                    {
                        return Err("FRTB-CTP-IMA/QCCP clearing member capital identity failed");
                    }
                    member_trade_sum += m.trade_exposure_capital.val;
                    member_df_sum += m.default_fund_capital.val;
                }
                let expected_cap_status = if q.cap_applied {
                    QccpClearingFrtbCapStatus::CapApplied
                } else {
                    QccpClearingFrtbCapStatus::NotCapped
                };
                if w.cap_status != expected_cap_status
                    || q.k_ccp.val < 0.0
                    || q.total_trade_exposure_capital.val < 0.0
                    || q.total_default_fund_capital.val < 0.0
                    || q.total_k_cm.val < 0.0
                    || !near(member_trade_sum, q.total_trade_exposure_capital.val)
                    || !near(member_df_sum, q.total_default_fund_capital.val)
                    || !near(
                        q.total_trade_exposure_capital.val + q.total_default_fund_capital.val,
                        q.uncapped_k_cm.val,
                    )
                    || !same_jet(q_cap, &q.total_k_cm)
                    || !valid_bound(q_enc)
                    || !q_enc.contains(q_cap.val)
                {
                    return Err("FRTB-CTP-IMA/QCCP cleared capital or enclosure identity failed");
                }
                (q.total_k_cm.val, *q_cap)
            }
            QccpClearingFrtbRoute::Bilateral => {
                if w.qccp.is_some()
                    || w.qccp_capital.is_some()
                    || w.qccp_enclosure.is_some()
                    || w.cap_status != QccpClearingFrtbCapStatus::NotApplicable
                {
                    return Err("FRTB-CTP-IMA/QCCP bilateral winner carries unexpected QCCP state");
                }
                (0.0, Dual2::<Q>::from_value(0.0))
            }
        };

        // 5. Validate unified market risk, regulatory capital, cap, objective, and enclosures.
        if w.execution_and_vendor_cost.val < 0.0
            || !near(
                w.ctp_drc_capital.val + w.ctp_sbm_capital.val + w.ima_acr_capital.val,
                w.market_risk_capital.val,
            )
            || !near(
                w.market_risk_capital.val + qccp_k_cm_val,
                w.total_regulatory_capital.val,
            )
            || !near(
                w.total_regulatory_capital.val + w.execution_and_vendor_cost.val,
                w.objective.val,
            )
        {
            return Err("FRTB-CTP-IMA/QCCP total capital or objective aggregation identity failed");
        }
        if let Some(cap) = prepared.capital_cap()
            && w.total_regulatory_capital.val.next_down() > cap
        {
            return Err("FRTB-CTP-IMA/QCCP winner violates hard regulatory capital_cap");
        }

        let incumbent = report
            .incumbent_enclosure
            .ok_or("FRTB-CTP-IMA/QCCP report missing incumbent enclosure")?;
        let domain_lo = report
            .search_domain_lower_bound
            .ok_or("FRTB-CTP-IMA/QCCP report missing search domain lower bound")?;
        if !domain_lo.is_finite()
            || !valid_bound(w.interval_proof)
            || !valid_bound(w.market_risk_enclosure)
            || !valid_bound(w.ctp_drc_enclosure)
            || !valid_bound(w.ctp_sbm_enclosure)
            || !valid_bound(w.ima_acr_enclosure)
            || !valid_bound(incumbent)
            || !w.interval_proof.contains(w.objective.val)
            || !w.market_risk_enclosure.contains(w.market_risk_capital.val)
            || !w.ctp_drc_enclosure.contains(w.ctp_drc_capital.val)
            || !w.ctp_sbm_enclosure.contains(w.ctp_sbm_capital.val)
            || !w.ima_acr_enclosure.contains(w.ima_acr_capital.val)
            || !incumbent.contains(w.objective.val)
            || domain_lo > w.objective.val
        {
            return Err("FRTB-CTP-IMA/QCCP outward-rounded interval enclosure check failed");
        }

        let branch_local_smooth = !w.qccp.as_ref().is_some_and(|q| q.non_differentiable);
        let quote_ids: Arc<[String]> = report
            .context
            .quotes
            .iter()
            .map(|q| q.id.clone())
            .collect::<Vec<_>>()
            .into();
        let param_ver: Arc<str> = Arc::from(parameter_version);

        let raw_jets: [Dual2<Q>; 22] = [
            binding_sc.delta,
            binding_sc.vega,
            binding_sc.curvature,
            w.ctp_sbm.low.total,
            w.ctp_sbm.medium.total,
            w.ctp_sbm.high.total,
            w.ctp_sbm_capital,
            w.ctp_drc.total_long_jtd,
            w.ctp_drc.total_abs_short_jtd,
            w.ctp_drc_capital,
            w.ctp_drc.total_rwa,
            w.ima_c_a,
            w.amber_plat_surcharge_h,
            w.nmrf_ses_capital,
            w.drc_ima_capital,
            w.sa_fallback_capital,
            w.ima_acr_capital,
            w.market_risk_capital,
            qccp_cap_jet,
            w.total_regulatory_capital,
            w.execution_and_vendor_cost,
            w.objective,
        ];
        let ccy = &report.context.reporting_currency;
        let outputs = FRTB_CTP_IMA_OUTPUT_NAMES
            .iter()
            .zip(raw_jets.iter())
            .map(|(&id, jet)| FrtbCtpImaOutputJet {
                id,
                unit: output_unit(ccy, id),
                value: jet.val,
                gradient: jet.d1.to_vec(),
                hessian: jet.d2.iter().map(|row| row.to_vec()).collect(),
                quote_ids: Arc::clone(&quote_ids),
                parameter_version: Arc::clone(&param_ver),
                proof_scope: FRTB_CTP_IMA_QCCP_PROOF_SCOPE,
                branch_local_smooth,
            })
            .collect();

        let nmrf_bucket_ids = prepared
            .nmrf_options()
            .iter()
            .map(|opt| opt.bucket_id.clone())
            .collect();
        let nmrf_vendor_costs = prepared
            .nmrf_options()
            .iter()
            .map(|opt| opt.vendor_subscription_cost)
            .collect();
        let ctp_hedge_ids = prepared
            .ctp_hedges()
            .iter()
            .map(|h| h.hedge_id.clone())
            .collect();

        Ok(Self {
            context: Arc::new(report.context.clone()),
            outputs,
            market_binding,
            scenario,
            parameter_version: param_ver,
            proof_scope: FRTB_CTP_IMA_QCCP_PROOF_SCOPE,
            branch_local_smooth,
            ctp_drc: scalar_ctp_drc(&w.ctp_drc),
            ctp_sbm: scalar_ctp_sbm(&w.ctp_sbm),
            qccp: w.qccp.as_ref().map(scalar_qccp),
            ima_dag_attribution: w.ima_dag_attribution.clone(),
            desk_euler_attributions: w.desk_euler_attributions.clone(),
            nmrf_bucket_ids,
            nmrf_vendor_costs,
            ctp_hedge_ids,
            decision: w.decision.clone(),
            cap_status: w.cap_status,
            interval_proof: w.interval_proof,
            market_risk_enclosure: w.market_risk_enclosure,
            ctp_drc_enclosure: w.ctp_drc_enclosure,
            ctp_sbm_enclosure: w.ctp_sbm_enclosure,
            ima_acr_enclosure: w.ima_acr_enclosure,
            qccp_enclosure: w.qccp_enclosure,
        })
    }

    pub fn context(&self) -> &QccpClearingFrtbContext {
        &self.context
    }

    pub fn outputs(&self) -> &[FrtbCtpImaOutputJet] {
        &self.outputs
    }

    pub fn output(&self, id: &str) -> Option<&FrtbCtpImaOutputJet> {
        self.outputs.iter().find(|j| j.id == id)
    }

    pub fn market_binding(&self) -> &MarketSnapshot {
        &self.market_binding
    }

    pub fn scenario(&self) -> ScenarioKind {
        self.scenario
    }

    pub fn parameter_version(&self) -> &str {
        &self.parameter_version
    }

    pub fn proof_scope(&self) -> &'static str {
        self.proof_scope
    }

    pub fn branch_local_smooth(&self) -> bool {
        self.branch_local_smooth
    }

    pub fn ctp_drc(&self) -> &FrtbCtpDrcReport<f64> {
        &self.ctp_drc
    }

    pub fn ctp_sbm(&self) -> &FrtbSecSbmReport<f64> {
        &self.ctp_sbm
    }

    pub fn qccp(&self) -> Option<&QccpReport<f64>> {
        self.qccp.as_ref()
    }

    pub fn ima_dag_attribution(&self) -> &ImaDagAttributionReport {
        &self.ima_dag_attribution
    }

    pub fn desk_euler_attributions(&self) -> &[FrtbImaDeskEulerAttribution] {
        &self.desk_euler_attributions
    }

    pub fn nmrf_bucket_ids(&self) -> &[String] {
        &self.nmrf_bucket_ids
    }

    pub fn ctp_hedge_ids(&self) -> &[String] {
        &self.ctp_hedge_ids
    }

    pub fn decision(&self) -> &FrtbCtpImaDecision {
        &self.decision
    }

    pub fn cap_status(&self) -> QccpClearingFrtbCapStatus {
        self.cap_status
    }

    pub fn interval_proof(&self) -> FrtbCtpImaBound {
        self.interval_proof
    }

    pub fn market_risk_enclosure(&self) -> FrtbCtpImaBound {
        self.market_risk_enclosure
    }

    pub fn ctp_drc_enclosure(&self) -> FrtbCtpImaBound {
        self.ctp_drc_enclosure
    }

    pub fn ctp_sbm_enclosure(&self) -> FrtbCtpImaBound {
        self.ctp_sbm_enclosure
    }

    pub fn ima_acr_enclosure(&self) -> FrtbCtpImaBound {
        self.ima_acr_enclosure
    }

    pub fn qccp_enclosure(&self) -> Option<FrtbCtpImaBound> {
        self.qccp_enclosure
    }

    pub fn render_panel(&self) -> String {
        use std::fmt::Write;
        let smoothness = if self.branch_local_smooth {
            "branch-local smooth"
        } else {
            "non-smooth/kinked"
        };
        let ccy = &self.context.reporting_currency;
        let qccp_enc_str = match self.qccp_enclosure {
            Some(enc) => format!("[{:.9}, {:.9}]", enc.lo(), enc.hi()),
            None => "N/A (Bilateral)".to_owned(),
        };

        // 1. Proposal header & 6 outward-rounded interval enclosures.
        let mut text = format!(
            "\nFRTB-CTP/IMA/QCCP — proposal only / route={:?} / ctp_hedge_idx={} / desk_mask=0x{:x} / nmrf_mask=0x{:x} / rank={}\n\
             scope={} | version={} | cap_status={:?} | [{}]\n\
             interval_proof=[{:.9}, {:.9}] | market_risk_enclosure=[{:.9}, {:.9}] | ctp_drc_enclosure=[{:.9}, {:.9}]\n\
             ctp_sbm_enclosure=[{:.9}, {:.9}] | ima_acr_enclosure=[{:.9}, {:.9}] | qccp_enclosure={}\n",
            self.decision.route,
            self.decision.ctp_hedge_index,
            self.decision.desk_ima_mask,
            self.decision.nmrf_subscription_mask,
            self.decision.rank,
            self.proof_scope,
            self.parameter_version,
            self.cap_status,
            smoothness,
            self.interval_proof.lo(),
            self.interval_proof.hi(),
            self.market_risk_enclosure.lo(),
            self.market_risk_enclosure.hi(),
            self.ctp_drc_enclosure.lo(),
            self.ctp_drc_enclosure.hi(),
            self.ctp_sbm_enclosure.lo(),
            self.ctp_sbm_enclosure.hi(),
            self.ima_acr_enclosure.lo(),
            self.ima_acr_enclosure.hi(),
            qccp_enc_str,
        );

        // 2. PLAT Green/Amber/Red/BacktestDisqualified desk election & Euler ACR table.
        text.push_str("[PLAT Desk Election & Euler ACR]\n");
        for (desk_id, zone, elected_ima, euler_acr) in &self.desk_euler_attributions {
            let election = if *elected_ima { "IMA" } else { "SA" };
            let _ = writeln!(
                text,
                "  desk={} | plat={:?} | election={} | euler_acr={:.6} {}",
                desk_id, zone, election, euler_acr, ccy
            );
        }

        // 3. NMRF real-price vendor feed subscription table.
        text.push_str("[NMRF Vendor Feed Subscriptions]\n");
        if self.nmrf_bucket_ids.is_empty() {
            text.push_str("  (no NMRF candidate vendor buckets)\n");
        } else {
            for (b_idx, bucket_id) in self.nmrf_bucket_ids.iter().enumerate() {
                let subscribed = ((self.decision.nmrf_subscription_mask >> b_idx) & 1) == 1;
                let status = if subscribed {
                    "Subscribed (RFET)"
                } else {
                    "Unsubscribed (SES)"
                };
                let fee = self.nmrf_vendor_costs.get(b_idx).copied().unwrap_or(0.0);
                let _ = writeln!(
                    text,
                    "  bucket={} | status={} | vendor_fee={:.6} {}",
                    bucket_id, status, fee, ccy
                );
            }
        }

        // 4. CTP HBR & bucket 0.5-floored DRC table.
        let _ = writeln!(
            text,
            "[CTP HBR & 0.5-Floored Bucket DRC] portfolio_hbr={:.6} | long_jtd={:.6} | abs_short_jtd={:.6} | total_drc={:.6} | total_rwa={:.6}",
            self.ctp_drc.portfolio_hbr,
            self.ctp_drc.total_long_jtd,
            self.ctp_drc.total_abs_short_jtd,
            self.ctp_drc.total_drc,
            self.ctp_drc.total_rwa,
        );
        if !self.ctp_hedge_ids.is_empty() {
            text.push_str("  ctp_hedges:");
            for (hid, &lots) in self.ctp_hedge_ids.iter().zip(&self.decision.ctp_hedge_lots) {
                let _ = write!(text, " {}={:.4}", hid, lots);
            }
            text.push('\n');
        }
        for b in &self.ctp_drc.buckets {
            let _ = writeln!(
                text,
                "  ctp_bucket={} | sum_long_jtd={:.6} | sum_abs_short_jtd={:.6} | raw_weighted_net={:.6} | drc_b(0.5-floor)={:.6}",
                b.bucket_id, b.sum_long_jtd, b.sum_abs_short_jtd, b.raw_weighted_net, b.drc_b,
            );
        }

        // 5. (desk, trade) single-pass DAG Euler attribution summary.
        let _ = writeln!(
            text,
            "[DAG Euler Attribution Summary] trades={} | desks={} | acr_total={:.6} | euler_sum={:.6} | frozen_prior_59d={:.6} | euler_conservation_residual={:.3e}",
            self.ima_dag_attribution.trade_acr_attributions.len(),
            self.desk_euler_attributions.len(),
            self.ima_dag_attribution.acr_total,
            self.ima_dag_attribution.euler_reconstruction_sum,
            self.ima_dag_attribution.frozen_prior_history_acr,
            self.ima_dag_attribution.euler_conservation_residual,
        );
        text.push_str("  trade_euler_acr:");
        for (m, &val) in self
            .ima_dag_attribution
            .trade_acr_attributions
            .iter()
            .enumerate()
        {
            let _ = write!(text, " t{}={:.6}", m, val);
        }
        text.push('\n');

        // 6. QCCP clearing member charge breakdown + all 22 output jets.
        if let Some(q) = &self.qccp {
            let _ = writeln!(
                text,
                "[QCCP Clearing Member Breakdown] profile={:?} | k_ccp={:.6} | trade_cap={:.6} | df_cap={:.6} | uncapped_k_cm={:.6} | total_k_cm={:.6} | cap_applied={}",
                q.profile,
                q.k_ccp,
                q.total_trade_exposure_capital,
                q.total_default_fund_capital,
                q.uncapped_k_cm,
                q.total_k_cm,
                q.cap_applied,
            );
            for m in &q.members {
                let _ = writeln!(
                    text,
                    "  account={} | member={} | identity={:?} | ead={:.6} | rw={:.6} | trade_cap={:.6} | df_cap={:.6} | k_cm={:.6}",
                    m.account_id,
                    m.member_id,
                    m.identity,
                    m.ead,
                    m.trade_exposure_risk_weight,
                    m.trade_exposure_capital,
                    m.default_fund_capital,
                    m.k_cm,
                );
            }
        } else {
            text.push_str(
                "[QCCP Clearing Member Breakdown] route=Bilateral (no QCCP clearing charge)\n",
            );
        }

        for jet in &self.outputs {
            let _ = writeln!(
                text,
                "{}: {:.6} {} [{}]",
                jet.id, jet.value, jet.unit, smoothness
            );
        }
        text
    }
}
