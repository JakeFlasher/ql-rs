//! Owned proposal snapshot; scalar-output quote jets, never mislabeled pillar jets.
use crate::{MarketSnapshot, ScenarioKind};
use ql_portfolio::*;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaOutputJetV16 {
    id: &'static str,
    unit: String,
    scope: &'static str,
    smooth: bool,
    value: f64,
    gradient: Vec<f64>,
    hessian: Vec<Vec<f64>>,
    coordinates: Arc<[SaCvaQuoteCoordinateV16]>,
}
impl SaCvaOutputJetV16 {
    pub fn id(&self) -> &'static str {
        self.id
    }
    pub fn unit(&self) -> &str {
        &self.unit
    }
    pub fn scope(&self) -> &'static str {
        self.scope
    }
    pub fn smooth(&self) -> bool {
        self.smooth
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
    pub fn coordinates(&self) -> &[SaCvaQuoteCoordinateV16] {
        &self.coordinates
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaQuoteSnapshotV16 {
    context: Arc<SaCvaCollateralContextV16>,
    market_binding: MarketSnapshot,
    scenario: ScenarioKind,
    outputs: Vec<SaCvaOutputJetV16>,
    decision: SaCvaDecisionV16,
    legal_sets: Vec<SaCvaLegalNumbersV16>,
    attribution: Vec<SaCvaAttributionV16>,
    unallocated_market: SaCvaAttributionV16,
    remaining_inventory: Vec<f64>,
    pledged_inventory: Vec<f64>,
    buckets: Vec<ql_xva::SaCvaBucketNumbersV16<f64>>,
    delta_by_class: [f64; 6],
    vega_by_class: [f64; 6],
    status: SaCvaCollateralSearchStatusV16,
    full_cardinality: usize,
    searched_prefix: usize,
    objective_enclosure: SaCvaBoundV16,
    domain_lower_bound: f64,
    non_differentiable: bool,
    decision_tie: bool,
}
impl SaCvaQuoteSnapshotV16 {
    pub fn from_report<const Q: usize>(
        prepared: &PreparedSaCvaCollateralGridV16<Q>,
        report: &SaCvaCollateralReportV16<Q>,
        market_binding: MarketSnapshot,
        scenario: ScenarioKind,
    ) -> Result<Self, &'static str> {
        crate::frtb_quote_common::validate_market(&market_binding)?;
        report
            .validate()
            .map_err(|_| "invalid SA-CVA source report")?;
        let c = prepared.context();
        if &report.context != c
            || report.full_cardinality != prepared.cardinality()
            || c.as_of != market_binding.ref_date
            || c.scenario_tag != format!("{scenario:?}")
        {
            return Err("SA-CVA source context mismatch");
        }
        let w = report
            .winner
            .as_ref()
            .ok_or("SA-CVA proposal has no feasible winner")?;
        let coordinates: Arc<[SaCvaQuoteCoordinateV16]> = c.quotes.clone().into();
        let outputs = w
            .outputs
            .iter()
            .enumerate()
            .map(|(i, j)| SaCvaOutputJetV16 {
                id: SA_CVA_OUTPUT_NAMES_V16[i],
                unit: format!(
                    "{} {}",
                    c.reporting_currency,
                    if matches!(i, 4..=10) { "stock" } else { "PV" }
                ),
                scope: SA_CVA_MODEL_SCOPE_V16,
                smooth: !w.non_differentiable && !w.decision_tie,
                value: j.val,
                gradient: j.d1.to_vec(),
                hessian: j.d2.iter().map(|row| row.to_vec()).collect(),
                coordinates: Arc::clone(&coordinates),
            })
            .collect();
        Ok(Self {
            context: Arc::new(c.clone()),
            market_binding,
            scenario,
            outputs,
            decision: w.decision.clone(),
            legal_sets: w.legal_sets.clone(),
            attribution: w.attribution.clone(),
            unallocated_market: w.unallocated_market.clone(),
            remaining_inventory: w.remaining_inventory.clone(),
            pledged_inventory: w.pledged_inventory.clone(),
            buckets: w.sa_buckets.clone(),
            delta_by_class: w.sa_delta_by_class,
            vega_by_class: w.sa_vega_by_class,
            status: report.status,
            full_cardinality: report.full_cardinality,
            searched_prefix: report.searched_prefix,
            objective_enclosure: report
                .incumbent_enclosure
                .ok_or("missing objective enclosure")?,
            domain_lower_bound: report
                .search_domain_lower_bound
                .ok_or("missing domain proof")?,
            non_differentiable: w.non_differentiable,
            decision_tie: w.decision_tie,
        })
    }
    pub fn context(&self) -> &SaCvaCollateralContextV16 {
        &self.context
    }
    pub fn outputs(&self) -> &[SaCvaOutputJetV16] {
        &self.outputs
    }
    pub fn output(&self, id: &str) -> Option<&SaCvaOutputJetV16> {
        self.outputs.iter().find(|j| j.id == id)
    }
    pub fn market_binding(&self) -> &MarketSnapshot {
        &self.market_binding
    }
    pub fn scenario(&self) -> ScenarioKind {
        self.scenario
    }
    pub fn decision(&self) -> &SaCvaDecisionV16 {
        &self.decision
    }
    pub fn legal_sets(&self) -> &[SaCvaLegalNumbersV16] {
        &self.legal_sets
    }
    pub fn attribution(&self) -> &[SaCvaAttributionV16] {
        &self.attribution
    }
    pub fn unallocated_market(&self) -> &SaCvaAttributionV16 {
        &self.unallocated_market
    }
    pub fn status(&self) -> SaCvaCollateralSearchStatusV16 {
        self.status
    }
    pub fn objective_enclosure(&self) -> SaCvaBoundV16 {
        self.objective_enclosure
    }
    pub fn proof_scope(&self) -> &'static str {
        SA_CVA_PROOF_SCOPE_V16
    }
    pub fn model_scope(&self) -> &'static str {
        SA_CVA_MODEL_SCOPE_V16
    }
    pub fn render_panel(&self) -> String {
        use std::fmt::Write;
        let mut text = format!(
            "\nSA-CVA V16 — proposal only / {:?}\nNonnegative pro-rata capital/KVA attribution (not Euler)\n{}\n",
            self.status,
            self.model_scope()
        );
        for j in &self.outputs {
            let _ = writeln!(
                text,
                "{}: {:.6} {} [{}]",
                j.id,
                j.value,
                j.unit,
                if j.smooth {
                    "branch-local smooth"
                } else {
                    "non-smooth/tied decision"
                }
            );
        }
        let _ = writeln!(
            text,
            "unallocated_market: capital {:.6}, KVA {:.6}",
            self.unallocated_market.required_capital, self.unallocated_market.kva
        );
        text
    }
}

pub type SaCvaQuoteSnapshotError = &'static str;
pub use self::{SaCvaOutputJetV16 as SaCvaOutputJet, SaCvaQuoteSnapshotV16 as SaCvaQuoteSnapshot};
