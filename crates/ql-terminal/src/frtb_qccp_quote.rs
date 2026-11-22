//! Owned proposal snapshot for Basel MAR21/MAR23 FRTB-SbM and CRE54 QCCP clearing capital.
//!
//! Generic `Dual2<Q>` derivative width is validated and converted into owned `'static`
//! scalar-output quote jets so an installed proposal never borrows its prepared grid.

use crate::{MarketSnapshot, ScenarioKind, WorkstationFrameData};
use ql_ad::Dual2;
use ql_portfolio::{
    PreparedQccpClearingFrtbBnbV17, QCCP_CLEARING_FRTB_PROOF_SCOPE_V17,
    QccpClearingFrtbBnbReportV17, QccpClearingFrtbBoundV17, QccpClearingFrtbCapStatusV17,
    QccpClearingFrtbContextV17, QccpClearingFrtbDecisionV17, QccpClearingFrtbRouteV17,
    QccpClearingFrtbSearchStatusV17,
};
use ql_xva::{
    FrtbRraoReportV17, FrtbSbmReportV17, FrtbSbmScenarioChargeV17, QccpMemberChargeV17,
    QccpReportV17,
};
use std::collections::BTreeSet;
use std::sync::Arc;

pub const FRTB_QCCP_OUTPUT_NAMES_V17: [&str; 16] = [
    "sbm_delta",
    "sbm_vega",
    "sbm_curvature",
    "sbm_low",
    "sbm_medium",
    "sbm_high",
    "sbm_charge",
    "rrao_exotic",
    "rrao_other",
    "k_ccp",
    "qccp_trade_capital",
    "qccp_df_capital",
    "k_cm",
    "bilateral_capital",
    "qccp_capital",
    "objective",
];

pub const FRTB_QCCP_PROOF_SCOPE_V17: &str = QCCP_CLEARING_FRTB_PROOF_SCOPE_V17;

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbQccpOutputJetV17 {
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

impl FrtbQccpOutputJetV17 {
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
pub enum FrtbQccpAvailabilityV17 {
    Unavailable,
    Proposal,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbQccpWorkstationFrameV17 {
    pub legacy: WorkstationFrameData,
    pub snapshot: Option<Arc<FrtbQccpQuoteSnapshotV17>>,
    pub availability: FrtbQccpAvailabilityV17,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbQccpQuoteSnapshotV17 {
    context: Arc<QccpClearingFrtbContextV17>,
    outputs: Vec<FrtbQccpOutputJetV17>,
    market_binding: MarketSnapshot,
    scenario: ScenarioKind,
    parameter_version: Arc<str>,
    proof_scope: &'static str,
    branch_local_smooth: bool,
    sbm: FrtbSbmReportV17<f64>,
    qccp: Option<QccpReportV17<f64>>,
    decision: QccpClearingFrtbDecisionV17,
    interval_proof: QccpClearingFrtbBoundV17,
}

fn near(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()))
}

fn valid_bound(bound: QccpClearingFrtbBoundV17) -> bool {
    bound.lo().is_finite() && bound.hi().is_finite() && bound.lo() <= bound.hi()
}

fn validate_jet<const Q: usize>(jet: &Dual2<Q>) -> Result<(), &'static str> {
    if !jet.val.is_finite() {
        return Err("non-finite FRTB/QCCP jet value");
    }
    if jet.d1.iter().any(|x| !x.is_finite()) {
        return Err("non-finite FRTB/QCCP jet gradient");
    }
    for i in 0..Q {
        for j in 0..Q {
            let v = jet.d2[i][j];
            if !v.is_finite() {
                return Err("non-finite FRTB/QCCP jet Hessian");
            }
            if j < i && !near(v, jet.d2[j][i]) {
                return Err("nonsymmetric FRTB/QCCP jet Hessian");
            }
        }
    }
    Ok(())
}

fn validate_market(market: &MarketSnapshot) -> Result<(), &'static str> {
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
    s: &FrtbSbmScenarioChargeV17<Dual2<Q>>,
) -> FrtbSbmScenarioChargeV17<f64> {
    FrtbSbmScenarioChargeV17 {
        delta: s.delta.val,
        vega: s.vega.val,
        curvature: s.curvature.val,
        total: s.total.val,
    }
}

fn scalar_sbm<const Q: usize>(s: &FrtbSbmReportV17<Dual2<Q>>) -> FrtbSbmReportV17<f64> {
    FrtbSbmReportV17 {
        profile: s.profile,
        low: scalar_scenario(&s.low),
        medium: scalar_scenario(&s.medium),
        high: scalar_scenario(&s.high),
        charge: s.charge.val,
        rrao: FrtbRraoReportV17 {
            exotic_residual_charge: s.rrao.exotic_residual_charge.val,
            other_residual_charge: s.rrao.other_residual_charge.val,
            total: s.rrao.total.val,
        },
        non_differentiable: s.non_differentiable,
        kinks: s.kinks.clone(),
    }
}

fn scalar_qccp<const Q: usize>(q: &QccpReportV17<Dual2<Q>>) -> QccpReportV17<f64> {
    QccpReportV17 {
        profile: q.profile,
        k_ccp: q.k_ccp.val,
        members: q
            .members
            .iter()
            .map(|m| QccpMemberChargeV17 {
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

impl FrtbQccpQuoteSnapshotV17 {
    pub fn from_report<const Q: usize>(
        prepared: &PreparedQccpClearingFrtbBnbV17<Q>,
        report: &QccpClearingFrtbBnbReportV17<Q>,
        market_binding: MarketSnapshot,
        scenario: ScenarioKind,
        parameter_version: &str,
    ) -> Result<Self, &'static str> {
        validate_market(&market_binding)?;
        if Q == 0 || report.context.quotes.len() != Q {
            return Err("FRTB/QCCP quote dimension mismatch");
        }
        if prepared.topology_digest() != report.topology_digest
            || prepared.cardinality() != report.full_cardinality
            || prepared.context() != &report.context
            || report.proof_scope != QCCP_CLEARING_FRTB_PROOF_SCOPE_V17
        {
            return Err("FRTB/QCCP source report does not match prepared topology");
        }
        if report.status != QccpClearingFrtbSearchStatusV17::GlobalGridOptimum
            || report.uncertified_nodes != 0
            || report.full_cardinality == 0
            || report.searched_prefix != report.full_cardinality
            || report.priced_leaves.checked_add(report.pruned_leaves)
                != Some(report.full_cardinality)
        {
            return Err("FRTB/QCCP report is not a certified global grid optimum");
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
            return Err("FRTB/QCCP context/date/scenario/version binding mismatch");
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
                return Err("FRTB/QCCP invalid quote coordinate metadata");
            }
        }
        let w = report
            .winner
            .as_ref()
            .ok_or("FRTB/QCCP proposal has no feasible winner")?;
        if !w.financial_bits_equal
            || w.decision.rank >= report.full_cardinality
            || w.decision.quote_hedge_coordinates.len() != Q
            || w.decision
                .quote_hedge_coordinates
                .iter()
                .any(|x| !x.is_finite())
        {
            return Err("FRTB/QCCP winner parity or decision metadata invalid");
        }
        validate_jet(&w.objective)?;
        validate_jet(&w.bilateral_capital)?;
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
                return Err("FRTB/QCCP SbM scenario component identity failed");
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
            || !near(
                w.sbm.charge.val + w.sbm.rrao.total.val,
                w.bilateral_capital.val,
            )
        {
            return Err("FRTB/QCCP bilateral/RRAO capital identity failed");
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
            return Err("FRTB/QCCP SbM charge does not match binding scenario");
        }

        let incumbent = report
            .incumbent_enclosure
            .ok_or("FRTB/QCCP report missing incumbent enclosure")?;
        let domain_lo = report
            .search_domain_lower_bound
            .ok_or("FRTB/QCCP report missing search domain lower bound")?;
        if !domain_lo.is_finite()
            || !valid_bound(w.interval_proof)
            || !valid_bound(w.bilateral_enclosure)
            || !valid_bound(incumbent)
            || !w.interval_proof.contains(w.objective.val)
            || !w.bilateral_enclosure.contains(w.bilateral_capital.val)
            || !incumbent.contains(w.objective.val)
            || domain_lo > w.interval_proof.hi()
        {
            return Err("FRTB/QCCP interval or component enclosure failed");
        }

        let zero_jet = Dual2::<Q>::from_value(0.0);
        let (k_ccp_jet, qccp_trade_jet, qccp_df_jet, k_cm_jet, qccp_cap_jet) =
            match w.decision.route {
                QccpClearingFrtbRouteV17::Qccp => {
                    let (Some(q), Some(q_cap), Some(q_enc)) =
                        (&w.qccp, &w.qccp_capital, w.qccp_enclosure)
                    else {
                        return Err("FRTB/QCCP cleared winner missing QCCP report or enclosure");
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
                            return Err("FRTB/QCCP CRE54.40 cap identity failed");
                        }
                    } else if q.cap_applied || !near(q.total_k_cm.val, q.uncapped_k_cm.val) {
                        return Err("FRTB/QCCP uncapped K_CM identity failed");
                    }
                    for m in &q.members {
                        validate_jet(&m.ead)?;
                        validate_jet(&m.trade_exposure_risk_weight)?;
                        validate_jet(&m.trade_exposure_capital)?;
                        validate_jet(&m.default_fund_capital)?;
                        validate_jet(&m.k_cm)?;
                    }
                    let expected_cap_status = if q.cap_applied {
                        QccpClearingFrtbCapStatusV17::CapApplied
                    } else {
                        QccpClearingFrtbCapStatusV17::NotCapped
                    };
                    if w.cap_status != expected_cap_status
                        || q.k_ccp.val < 0.0
                        || q.total_trade_exposure_capital.val < 0.0
                        || q.total_default_fund_capital.val < 0.0
                        || q.total_k_cm.val < 0.0
                        || !near(
                            q.total_trade_exposure_capital.val + q.total_default_fund_capital.val,
                            q.uncapped_k_cm.val,
                        )
                        || !near(q_cap.val, w.bilateral_capital.val + q.total_k_cm.val)
                        || !valid_bound(q_enc)
                        || !q_enc.contains(q_cap.val)
                        || w.objective.val + 1e-12 < q_cap.val
                    {
                        return Err("FRTB/QCCP cleared capital or enclosure identity failed");
                    }
                    (
                        q.k_ccp,
                        q.total_trade_exposure_capital,
                        q.total_default_fund_capital,
                        q.total_k_cm,
                        *q_cap,
                    )
                }
                QccpClearingFrtbRouteV17::Bilateral => {
                    if w.qccp.is_some()
                        || w.qccp_capital.is_some()
                        || w.qccp_enclosure.is_some()
                        || w.cap_status != QccpClearingFrtbCapStatusV17::NotApplicable
                        || w.objective.val + 1e-12 < w.bilateral_capital.val
                    {
                        return Err("FRTB/QCCP bilateral winner carries unexpected QCCP state");
                    }
                    (zero_jet, zero_jet, zero_jet, zero_jet, zero_jet)
                }
            };

        let branch_local_smooth =
            !w.sbm.non_differentiable && !w.qccp.as_ref().is_some_and(|q| q.non_differentiable);
        let quote_ids: Arc<[String]> = report
            .context
            .quotes
            .iter()
            .map(|q| q.id.clone())
            .collect::<Vec<_>>()
            .into();
        let param_ver: Arc<str> = Arc::from(parameter_version);
        let raw_jets: [Dual2<Q>; 16] = [
            binding_sc.delta,
            binding_sc.vega,
            binding_sc.curvature,
            w.sbm.low.total,
            w.sbm.medium.total,
            w.sbm.high.total,
            w.sbm.charge,
            w.sbm.rrao.exotic_residual_charge,
            w.sbm.rrao.other_residual_charge,
            k_ccp_jet,
            qccp_trade_jet,
            qccp_df_jet,
            k_cm_jet,
            w.bilateral_capital,
            qccp_cap_jet,
            w.objective,
        ];
        let ccy = &report.context.reporting_currency;
        let outputs = FRTB_QCCP_OUTPUT_NAMES_V17
            .iter()
            .zip(raw_jets.iter())
            .enumerate()
            .map(|(idx, (&id, jet))| FrtbQccpOutputJetV17 {
                id,
                unit: format!("{ccy} {}", if idx == 15 { "objective" } else { "capital" }),
                value: jet.val,
                gradient: jet.d1.to_vec(),
                hessian: jet.d2.iter().map(|row| row.to_vec()).collect(),
                quote_ids: Arc::clone(&quote_ids),
                parameter_version: Arc::clone(&param_ver),
                proof_scope: FRTB_QCCP_PROOF_SCOPE_V17,
                branch_local_smooth,
            })
            .collect();

        Ok(Self {
            context: Arc::new(report.context.clone()),
            outputs,
            market_binding,
            scenario,
            parameter_version: param_ver,
            proof_scope: FRTB_QCCP_PROOF_SCOPE_V17,
            branch_local_smooth,
            sbm: scalar_sbm(&w.sbm),
            qccp: w.qccp.as_ref().map(scalar_qccp),
            decision: w.decision.clone(),
            interval_proof: w.interval_proof,
        })
    }

    pub fn context(&self) -> &QccpClearingFrtbContextV17 {
        &self.context
    }

    pub fn outputs(&self) -> &[FrtbQccpOutputJetV17] {
        &self.outputs
    }

    pub fn output(&self, id: &str) -> Option<&FrtbQccpOutputJetV17> {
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

    pub fn sbm(&self) -> &FrtbSbmReportV17<f64> {
        &self.sbm
    }

    pub fn qccp(&self) -> Option<&QccpReportV17<f64>> {
        self.qccp.as_ref()
    }

    pub fn decision(&self) -> &QccpClearingFrtbDecisionV17 {
        &self.decision
    }

    pub fn interval_proof(&self) -> QccpClearingFrtbBoundV17 {
        self.interval_proof
    }

    pub fn render_panel(&self) -> String {
        use std::fmt::Write;
        let smoothness = if self.branch_local_smooth {
            "branch-local smooth"
        } else {
            "non-smooth/kinked"
        };
        let mut text = format!(
            "\nFRTB/QCCP V17 — proposal only / route={:?} / book={:?} / lot={} / rank={}\nscope={} | version={} | [{}]\ninterval_proof=[{:.9}, {:.9}]\n",
            self.decision.route,
            self.decision.book,
            self.decision.compression_lot,
            self.decision.rank,
            self.proof_scope,
            self.parameter_version,
            smoothness,
            self.interval_proof.lo(),
            self.interval_proof.hi(),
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

pub type FrtbQccpQuoteSnapshotError = &'static str;
pub use self::{
    FRTB_QCCP_OUTPUT_NAMES_V17 as FRTB_QCCP_OUTPUT_NAMES,
    FRTB_QCCP_PROOF_SCOPE_V17 as FRTB_QCCP_PROOF_SCOPE,
    FrtbQccpAvailabilityV17 as FrtbQccpAvailability, FrtbQccpOutputJetV17 as FrtbQccpOutputJet,
    FrtbQccpQuoteSnapshotV17 as FrtbQccpQuoteSnapshot,
    FrtbQccpWorkstationFrameV17 as FrtbQccpWorkstationFrame,
};
