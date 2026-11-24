//! Owned proposal snapshot for unified Basel `MAR21/MAR22/MAR23` `FRTB-SA` (`SbM + RRAO + DRC`)
//! and `CRE54` / NFRA `QCCP` central-clearing capital.
//!
//! Generic `Dual2<Q>` derivative width is validated and converted into owned `'static`
//! scalar-output quote jets so an installed proposal never borrows its prepared grid.

use crate::{MarketSnapshot, ScenarioKind, WorkstationFrameData};
use ql_ad::Dual2;
use ql_portfolio::{
    FRTB_DRC_CLEARING_PROOF_SCOPE, FrtbDrcClearingBnbReport, FrtbDrcClearingBound,
    FrtbDrcClearingDecision, PreparedFrtbDrcClearingBnb, QccpClearingFrtbCapStatus,
    QccpClearingFrtbContext, QccpClearingFrtbRoute, QccpClearingFrtbSearchStatus,
};
use ql_xva::{
    FrtbDrcBucketReport, FrtbDrcObligorReport, FrtbDrcPositionReport, FrtbDrcReport,
    FrtbRraoReport, FrtbSbmReport, FrtbSbmScenarioCharge, QccpMemberCharge, QccpReport,
};
use std::collections::BTreeSet;
use std::sync::Arc;

pub const FRTB_DRC_QCCP_OUTPUT_NAMES: [&str; 20] = [
    "sbm_delta",
    "sbm_vega",
    "sbm_curvature",
    "sbm_low",
    "sbm_medium",
    "sbm_high",
    "sbm_charge",
    "rrao_exotic",
    "rrao_other",
    "drc_gross_long_jtd",
    "drc_gross_abs_short_jtd",
    "drc_charge",
    "drc_rwa",
    "market_risk_capital",
    "k_ccp",
    "qccp_trade_capital",
    "qccp_df_capital",
    "k_cm",
    "qccp_capital",
    "objective",
];

pub const FRTB_DRC_QCCP_PROOF_SCOPE: &str = FRTB_DRC_CLEARING_PROOF_SCOPE;
pub type FrtbDrcQuoteSnapshotError = &'static str;

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbDrcOutputJet {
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

impl FrtbDrcOutputJet {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrtbDrcAvailability {
    Unavailable,
    Proposal,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbDrcWorkstationFrame {
    pub legacy: WorkstationFrameData,
    pub snapshot: Option<Arc<FrtbDrcQuoteSnapshot>>,
    pub availability: FrtbDrcAvailability,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbDrcQuoteSnapshot {
    context: Arc<QccpClearingFrtbContext>,
    outputs: Vec<FrtbDrcOutputJet>,
    market_binding: MarketSnapshot,
    scenario: ScenarioKind,
    parameter_version: Arc<str>,
    proof_scope: &'static str,
    branch_local_smooth: bool,
    sbm: FrtbSbmReport<f64>,
    drc: FrtbDrcReport<f64>,
    qccp: Option<QccpReport<f64>>,
    decision: FrtbDrcClearingDecision,
    interval_proof: FrtbDrcClearingBound,
    market_risk_enclosure: FrtbDrcClearingBound,
    drc_enclosure: FrtbDrcClearingBound,
    qccp_enclosure: Option<FrtbDrcClearingBound>,
}

fn near(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()))
}

fn valid_bound(bound: FrtbDrcClearingBound) -> bool {
    bound.lo().is_finite() && bound.hi().is_finite() && bound.lo() <= bound.hi()
}

fn validate_jet<const Q: usize>(jet: &Dual2<Q>) -> Result<(), FrtbDrcQuoteSnapshotError> {
    if !jet.val.is_finite() {
        return Err("non-finite FRTB-DRC/QCCP jet value");
    }
    if jet.d1.iter().any(|x| !x.is_finite()) {
        return Err("non-finite FRTB-DRC/QCCP jet gradient");
    }
    for i in 0..Q {
        for j in 0..Q {
            let v = jet.d2[i][j];
            if !v.is_finite() {
                return Err("non-finite FRTB-DRC/QCCP jet Hessian");
            }
            if j < i && !near(v, jet.d2[j][i]) {
                return Err("nonsymmetric FRTB-DRC/QCCP jet Hessian");
            }
        }
    }
    Ok(())
}

fn validate_market(market: &MarketSnapshot) -> Result<(), FrtbDrcQuoteSnapshotError> {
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

fn scalar_scenario<const Q: usize>(
    s: &FrtbSbmScenarioCharge<Dual2<Q>>,
) -> FrtbSbmScenarioCharge<f64> {
    FrtbSbmScenarioCharge {
        delta: s.delta.val,
        vega: s.vega.val,
        curvature: s.curvature.val,
        total: s.total.val,
    }
}

fn scalar_sbm<const Q: usize>(s: &FrtbSbmReport<Dual2<Q>>) -> FrtbSbmReport<f64> {
    FrtbSbmReport {
        profile: s.profile,
        low: scalar_scenario(&s.low),
        medium: scalar_scenario(&s.medium),
        high: scalar_scenario(&s.high),
        charge: s.charge.val,
        rrao: FrtbRraoReport {
            exotic_residual_charge: s.rrao.exotic_residual_charge.val,
            other_residual_charge: s.rrao.other_residual_charge.val,
            total: s.rrao.total.val,
        },
        non_differentiable: s.non_differentiable,
        kinks: s.kinks.clone(),
    }
}

fn scalar_drc<const Q: usize>(d: &FrtbDrcReport<Dual2<Q>>) -> FrtbDrcReport<f64> {
    FrtbDrcReport {
        profile: d.profile,
        positions: d
            .positions
            .iter()
            .map(|p| FrtbDrcPositionReport {
                position_id: p.position_id.clone(),
                obligor_id: p.obligor_id.clone(),
                bucket: p.bucket,
                seniority: p.seniority,
                is_long: p.is_long,
                lgd: p.lgd,
                maturity_weight: p.maturity_weight,
                raw_jtd: p.raw_jtd.val,
                gross_jtd: p.gross_jtd.val,
                maturity_scaled_jtd: p.maturity_scaled_jtd.val,
            })
            .collect(),
        obligors: d
            .obligors
            .iter()
            .map(|o| FrtbDrcObligorReport {
                bucket: o.bucket,
                obligor_id: o.obligor_id.clone(),
                credit_quality: o.credit_quality,
                sovereign_zero_rw_exempt: o.sovereign_zero_rw_exempt,
                default_risk_weight: o.default_risk_weight,
                gross_long_jtd: o.gross_long_jtd.val,
                gross_abs_short_jtd: o.gross_abs_short_jtd.val,
                net_long_jtd: o.net_long_jtd.val,
                net_abs_short_jtd: o.net_abs_short_jtd.val,
            })
            .collect(),
        buckets: d
            .buckets
            .iter()
            .map(|b| FrtbDrcBucketReport {
                bucket: b.bucket,
                sum_long_jtd: b.sum_long_jtd.val,
                sum_abs_short_jtd: b.sum_abs_short_jtd.val,
                hedge_benefit_ratio_wts: b.hedge_benefit_ratio_wts.val,
                weighted_long_jtd: b.weighted_long_jtd.val,
                weighted_short_jtd: b.weighted_short_jtd.val,
                raw_drc: b.raw_drc.val,
                drc_charge: b.drc_charge.val,
            })
            .collect(),
        total_drc: d.total_drc.val,
        total_rwa: d.total_rwa.val,
        non_differentiable: d.non_differentiable,
        kinks: d.kinks.clone(),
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
        "drc_gross_long_jtd" | "drc_gross_abs_short_jtd" => "JTD",
        "drc_rwa" => "RWA",
        "objective" => "objective",
        _ => "capital",
    };
    format!("{ccy} {suffix}")
}

impl FrtbDrcQuoteSnapshot {
    pub fn from_report<const Q: usize>(
        prepared: &PreparedFrtbDrcClearingBnb<Q>,
        report: &FrtbDrcClearingBnbReport<Q>,
        market_binding: MarketSnapshot,
        scenario: ScenarioKind,
        parameter_version: &str,
    ) -> Result<Self, FrtbDrcQuoteSnapshotError> {
        validate_market(&market_binding)?;
        if Q == 0 || report.context.quotes.len() != Q {
            return Err("FRTB-DRC/QCCP quote dimension mismatch");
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
                return Err("FRTB-DRC/QCCP invalid quote coordinate metadata");
            }
        }
        if prepared.topology_digest() != report.topology_digest
            || prepared.cardinality() != report.full_cardinality
            || prepared.context() != &report.context
            || report.proof_scope != FRTB_DRC_CLEARING_PROOF_SCOPE
        {
            return Err("FRTB-DRC/QCCP source report does not match prepared topology");
        }
        if report.status != QccpClearingFrtbSearchStatus::GlobalGridOptimum
            || report.uncertified_nodes != 0
            || report.full_cardinality == 0
            || report.searched_prefix != report.full_cardinality
            || report.priced_leaves.checked_add(report.pruned_leaves)
                != Some(report.full_cardinality)
        {
            return Err("FRTB-DRC/QCCP report is not a certified global grid optimum");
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
            return Err("FRTB-DRC/QCCP context/date/scenario/version binding mismatch");
        }

        let w = report
            .winner
            .as_ref()
            .ok_or("FRTB-DRC/QCCP proposal has no feasible winner")?;
        if !w.financial_bits_equal
            || w.decision.rank >= report.full_cardinality
            || w.decision.overlay_id.trim().is_empty()
            || w.decision.quote_hedge_coordinates.len() != Q
            || w.decision
                .quote_hedge_coordinates
                .iter()
                .any(|x| !x.is_finite())
        {
            return Err("FRTB-DRC/QCCP winner parity or decision metadata invalid");
        }

        validate_jet(&w.objective)?;
        validate_jet(&w.market_risk_capital)?;
        validate_jet(&w.drc_gross_long_jtd)?;
        validate_jet(&w.drc_gross_abs_short_jtd)?;

        for sc in [&w.sbm.low, &w.sbm.medium, &w.sbm.high] {
            validate_jet(&sc.delta)?;
            validate_jet(&sc.vega)?;
            validate_jet(&sc.curvature)?;
            validate_jet(&sc.total)?;
            if sc.delta.val < 0.0
                || sc.vega.val < 0.0
                || sc.curvature.val < 0.0
                || !near(sc.delta.val + sc.vega.val + sc.curvature.val, sc.total.val)
            {
                return Err("FRTB-DRC/QCCP SbM scenario component identity failed");
            }
        }
        validate_jet(&w.sbm.charge)?;
        validate_jet(&w.sbm.rrao.exotic_residual_charge)?;
        validate_jet(&w.sbm.rrao.other_residual_charge)?;
        validate_jet(&w.sbm.rrao.total)?;
        if w.sbm.rrao.exotic_residual_charge.val < 0.0
            || w.sbm.rrao.other_residual_charge.val < 0.0
            || !near(
                w.sbm.rrao.exotic_residual_charge.val + w.sbm.rrao.other_residual_charge.val,
                w.sbm.rrao.total.val,
            )
        {
            return Err("FRTB-DRC/QCCP RRAO identity failed");
        }
        let binding_sc = if w.sbm.low.total.val >= w.sbm.medium.total.val
            && w.sbm.low.total.val >= w.sbm.high.total.val
        {
            &w.sbm.low
        } else if w.sbm.medium.total.val >= w.sbm.high.total.val {
            &w.sbm.medium
        } else {
            &w.sbm.high
        };
        if !near(binding_sc.total.val, w.sbm.charge.val) {
            return Err("FRTB-DRC/QCCP SbM charge does not match binding scenario");
        }

        validate_jet(&w.drc.total_drc)?;
        validate_jet(&w.drc.total_rwa)?;
        for pos in &w.drc.positions {
            if !pos.lgd.is_finite() || !pos.maturity_weight.is_finite() {
                return Err("FRTB-DRC/QCCP non-finite DRC position metadata");
            }
            validate_jet(&pos.raw_jtd)?;
            validate_jet(&pos.gross_jtd)?;
            validate_jet(&pos.maturity_scaled_jtd)?;
        }
        let mut obligor_long_sum = 0.0;
        let mut obligor_short_sum = 0.0;
        for ob in &w.drc.obligors {
            if !ob.default_risk_weight.is_finite() || ob.default_risk_weight < 0.0 {
                return Err("FRTB-DRC/QCCP invalid DRC obligor risk weight");
            }
            validate_jet(&ob.gross_long_jtd)?;
            validate_jet(&ob.gross_abs_short_jtd)?;
            validate_jet(&ob.net_long_jtd)?;
            validate_jet(&ob.net_abs_short_jtd)?;
            if ob.gross_long_jtd.val < 0.0
                || ob.gross_abs_short_jtd.val < 0.0
                || ob.net_long_jtd.val < 0.0
                || ob.net_abs_short_jtd.val < 0.0
            {
                return Err("FRTB-DRC/QCCP negative DRC obligor JTD magnitude");
            }
            obligor_long_sum += ob.gross_long_jtd.val;
            obligor_short_sum += ob.gross_abs_short_jtd.val;
        }
        let mut bucket_drc_sum = 0.0;
        for b in &w.drc.buckets {
            validate_jet(&b.sum_long_jtd)?;
            validate_jet(&b.sum_abs_short_jtd)?;
            validate_jet(&b.hedge_benefit_ratio_wts)?;
            validate_jet(&b.weighted_long_jtd)?;
            validate_jet(&b.weighted_short_jtd)?;
            validate_jet(&b.raw_drc)?;
            validate_jet(&b.drc_charge)?;
            if b.drc_charge.val < 0.0 || !near(b.drc_charge.val, b.raw_drc.val.max(0.0)) {
                return Err("FRTB-DRC/QCCP bucket DRC floor identity failed");
            }
            bucket_drc_sum += b.drc_charge.val;
        }
        if w.drc.total_drc.val < 0.0
            || w.drc.total_rwa.val < 0.0
            || !near(w.drc.total_drc.val * 12.5, w.drc.total_rwa.val)
            || w.drc_gross_long_jtd.val < 0.0
            || w.drc_gross_abs_short_jtd.val < 0.0
            || !near(obligor_long_sum, w.drc_gross_long_jtd.val)
            || !near(obligor_short_sum, w.drc_gross_abs_short_jtd.val)
            || !near(bucket_drc_sum, w.drc.total_drc.val)
        {
            return Err("FRTB-DRC/QCCP DRC capital or JTD aggregation identity failed");
        }
        if !near(
            w.sbm.charge.val + w.sbm.rrao.total.val + w.drc.total_drc.val,
            w.market_risk_capital.val,
        ) {
            return Err("FRTB-DRC/QCCP unified market risk capital identity failed");
        }

        let incumbent = report
            .incumbent_enclosure
            .ok_or("FRTB-DRC/QCCP report missing incumbent enclosure")?;
        let domain_lo = report
            .search_domain_lower_bound
            .ok_or("FRTB-DRC/QCCP report missing search domain lower bound")?;
        if !domain_lo.is_finite()
            || !valid_bound(w.interval_proof)
            || !valid_bound(w.market_risk_enclosure)
            || !valid_bound(w.drc_enclosure)
            || !valid_bound(incumbent)
            || !w.interval_proof.contains(w.objective.val)
            || !w.market_risk_enclosure.contains(w.market_risk_capital.val)
            || !w.drc_enclosure.contains(w.drc.total_drc.val)
            || !incumbent.contains(w.objective.val)
            || domain_lo > w.interval_proof.hi()
        {
            return Err("FRTB-DRC/QCCP interval or component enclosure failed");
        }

        let zero_jet = Dual2::<Q>::from_value(0.0);
        let (k_ccp_jet, qccp_trade_jet, qccp_df_jet, k_cm_jet, qccp_cap_jet) = match w
            .decision
            .route
        {
            QccpClearingFrtbRoute::Qccp => {
                let (Some(q), Some(q_cap), Some(q_enc)) =
                    (&w.qccp, &w.qccp_capital, w.qccp_enclosure)
                else {
                    return Err("FRTB-DRC/QCCP cleared winner missing QCCP report or enclosure");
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
                        return Err("FRTB-DRC/QCCP CRE54.40 cap identity failed");
                    }
                } else if q.cap_applied || !near(q.total_k_cm.val, q.uncapped_k_cm.val) {
                    return Err("FRTB-DRC/QCCP uncapped K_CM identity failed");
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
                        return Err("FRTB-DRC/QCCP clearing member capital identity failed");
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
                    || !near(q_cap.val, w.market_risk_capital.val + q.total_k_cm.val)
                    || !valid_bound(q_enc)
                    || !q_enc.contains(q_cap.val)
                    || w.objective.val + 1e-12 < q_cap.val
                {
                    return Err("FRTB-DRC/QCCP cleared capital or enclosure identity failed");
                }
                (
                    q.k_ccp,
                    q.total_trade_exposure_capital,
                    q.total_default_fund_capital,
                    q.total_k_cm,
                    *q_cap,
                )
            }
            QccpClearingFrtbRoute::Bilateral => {
                if w.qccp.is_some()
                    || w.qccp_capital.is_some()
                    || w.qccp_enclosure.is_some()
                    || w.cap_status != QccpClearingFrtbCapStatus::NotApplicable
                    || w.objective.val + 1e-12 < w.market_risk_capital.val
                {
                    return Err("FRTB-DRC/QCCP bilateral winner carries unexpected QCCP state");
                }
                (zero_jet, zero_jet, zero_jet, zero_jet, zero_jet)
            }
        };

        let branch_local_smooth = !w.sbm.non_differentiable
            && !w.drc.non_differentiable
            && !w.qccp.as_ref().is_some_and(|q| q.non_differentiable);
        let quote_ids: Arc<[String]> = report
            .context
            .quotes
            .iter()
            .map(|q| q.id.clone())
            .collect::<Vec<_>>()
            .into();
        let param_ver: Arc<str> = Arc::from(parameter_version);
        let raw_jets: [Dual2<Q>; 20] = [
            binding_sc.delta,
            binding_sc.vega,
            binding_sc.curvature,
            w.sbm.low.total,
            w.sbm.medium.total,
            w.sbm.high.total,
            w.sbm.charge,
            w.sbm.rrao.exotic_residual_charge,
            w.sbm.rrao.other_residual_charge,
            w.drc_gross_long_jtd,
            w.drc_gross_abs_short_jtd,
            w.drc.total_drc,
            w.drc.total_rwa,
            w.market_risk_capital,
            k_ccp_jet,
            qccp_trade_jet,
            qccp_df_jet,
            k_cm_jet,
            qccp_cap_jet,
            w.objective,
        ];
        let ccy = &report.context.reporting_currency;
        let outputs = FRTB_DRC_QCCP_OUTPUT_NAMES
            .iter()
            .zip(raw_jets.iter())
            .map(|(&id, jet)| FrtbDrcOutputJet {
                id,
                unit: output_unit(ccy, id),
                value: jet.val,
                gradient: jet.d1.to_vec(),
                hessian: jet.d2.iter().map(|row| row.to_vec()).collect(),
                quote_ids: Arc::clone(&quote_ids),
                parameter_version: Arc::clone(&param_ver),
                proof_scope: FRTB_DRC_QCCP_PROOF_SCOPE,
                branch_local_smooth,
            })
            .collect();

        Ok(Self {
            context: Arc::new(report.context.clone()),
            outputs,
            market_binding,
            scenario,
            parameter_version: param_ver,
            proof_scope: FRTB_DRC_QCCP_PROOF_SCOPE,
            branch_local_smooth,
            sbm: scalar_sbm(&w.sbm),
            drc: scalar_drc(&w.drc),
            qccp: w.qccp.as_ref().map(scalar_qccp),
            decision: w.decision.clone(),
            interval_proof: w.interval_proof,
            market_risk_enclosure: w.market_risk_enclosure,
            drc_enclosure: w.drc_enclosure,
            qccp_enclosure: w.qccp_enclosure,
        })
    }

    pub fn context(&self) -> &QccpClearingFrtbContext {
        &self.context
    }

    pub fn outputs(&self) -> &[FrtbDrcOutputJet] {
        &self.outputs
    }

    pub fn output(&self, id: &str) -> Option<&FrtbDrcOutputJet> {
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

    pub fn sbm(&self) -> &FrtbSbmReport<f64> {
        &self.sbm
    }

    pub fn drc(&self) -> &FrtbDrcReport<f64> {
        &self.drc
    }

    pub fn qccp(&self) -> Option<&QccpReport<f64>> {
        self.qccp.as_ref()
    }

    pub fn decision(&self) -> &FrtbDrcClearingDecision {
        &self.decision
    }

    pub fn interval_proof(&self) -> FrtbDrcClearingBound {
        self.interval_proof
    }

    pub fn market_risk_enclosure(&self) -> FrtbDrcClearingBound {
        self.market_risk_enclosure
    }

    pub fn drc_enclosure(&self) -> FrtbDrcClearingBound {
        self.drc_enclosure
    }

    pub fn qccp_enclosure(&self) -> Option<FrtbDrcClearingBound> {
        self.qccp_enclosure
    }

    pub fn render_panel(&self) -> String {
        use std::fmt::Write;
        let smoothness = if self.branch_local_smooth {
            "branch-local smooth"
        } else {
            "non-smooth/kinked"
        };
        let mut text = format!(
            "\nFRTB-SA/DRC/QCCP — proposal only / route={:?} / book={:?} / lot={} / overlay={} / rank={}\nscope={} | version={} | [{}]\ninterval_proof=[{:.9}, {:.9}] | market_risk_enclosure=[{:.9}, {:.9}] | drc_enclosure=[{:.9}, {:.9}]\n",
            self.decision.route,
            self.decision.book,
            self.decision.compression_lot,
            self.decision.overlay_id,
            self.decision.rank,
            self.proof_scope,
            self.parameter_version,
            smoothness,
            self.interval_proof.lo(),
            self.interval_proof.hi(),
            self.market_risk_enclosure.lo(),
            self.market_risk_enclosure.hi(),
            self.drc_enclosure.lo(),
            self.drc_enclosure.hi(),
        );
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
