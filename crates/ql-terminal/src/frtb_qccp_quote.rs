//! Owned proposal snapshot for Basel MAR21/MAR23 FRTB-SbM and CRE54 QCCP clearing capital.
//!
//! Generic `Dual2<Q>` derivative width is validated and converted into owned `'static`
//! scalar-output quote jets so an installed proposal never borrows its prepared grid.

use crate::frtb_quote_common::{
    QccpRouteCheck, context_quote_ids, define_frtb_quote_surface, near, scalar_qccp, scalar_sbm,
    smoothness_label, validate_enclosures, validate_jets, validate_qccp_cre54_route,
    validate_sbm_report,
};
use crate::{MarketSnapshot, ScenarioKind};
use ql_ad::Dual2;
use ql_portfolio::{
    PreparedQccpClearingFrtbBnbV17, QCCP_CLEARING_FRTB_PROOF_SCOPE_V17,
    QccpClearingFrtbBnbReportV17, QccpClearingFrtbBoundV17, QccpClearingFrtbContextV17,
    QccpClearingFrtbDecisionV17,
};
use ql_xva::{FrtbSbmReportV17, QccpReportV17};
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

define_frtb_quote_surface! {
    output_jet = FrtbQccpOutputJetV17;
    availability = FrtbQccpAvailabilityV17;
    frame = FrtbQccpWorkstationFrameV17;
    snapshot = FrtbQccpQuoteSnapshotV17;
    context = QccpClearingFrtbContextV17;
    decision = QccpClearingFrtbDecisionV17;
    bound = QccpClearingFrtbBoundV17;
    source = (PreparedQccpClearingFrtbBnbV17, QccpClearingFrtbBnbReportV17, QccpClearingFrtbWinnerV17);
    replay = (evaluate_qccp_clearing_frtb_decision_v17, compare_qccp_clearing_frtb_reports_v17);
    proof = (QCCP_CLEARING_FRTB_PROOF_SCOPE_V17, "FRTB/QCCP");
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

impl FrtbQccpQuoteSnapshotV17 {
    pub fn from_report<const Q: usize>(
        prepared: &PreparedQccpClearingFrtbBnbV17<Q>,
        report: &QccpClearingFrtbBnbReportV17<Q>,
        market_binding: MarketSnapshot,
        scenario: ScenarioKind,
        parameter_version: &str,
    ) -> Result<Self, &'static str> {
        let w = Self::checked_winner(
            prepared,
            report,
            &market_binding,
            scenario,
            parameter_version,
        )?;
        validate_jets(&[&w.objective, &w.bilateral_capital])?;
        let [sbm_delta, sbm_vega, sbm_curvature] = validate_sbm_report(&w.sbm)?;
        if !near(
            w.sbm.charge.val + w.sbm.rrao.total.val,
            w.bilateral_capital.val,
        ) {
            return Err("FRTB/QCCP bilateral/RRAO capital identity failed");
        }
        validate_enclosures(
            report.incumbent_enclosure.map(|b| (b.lo(), b.hi())),
            report.search_domain_lower_bound,
            w.objective.val,
            w.interval_proof.hi(),
            &[
                (
                    (w.interval_proof.lo(), w.interval_proof.hi()),
                    w.objective.val,
                ),
                (
                    (w.bilateral_enclosure.lo(), w.bilateral_enclosure.hi()),
                    w.bilateral_capital.val,
                ),
            ],
        )?;
        let [
            k_ccp_jet,
            qccp_trade_jet,
            qccp_df_jet,
            k_cm_jet,
            qccp_cap_jet,
        ] = validate_qccp_cre54_route(
            w.decision.route,
            w.cap_status,
            w.qccp.as_ref(),
            w.qccp_capital.as_ref(),
            w.qccp_enclosure.map(|b| (b.lo(), b.hi())),
            QccpRouteCheck::Additive {
                base_capital: w.bilateral_capital.val,
                objective: w.objective.val,
            },
        )?;

        let branch_local_smooth =
            !w.sbm.non_differentiable && !w.qccp.as_ref().is_some_and(|q| q.non_differentiable);
        let param_ver: Arc<str> = Arc::from(parameter_version);
        let raw_jets: [&Dual2<Q>; 16] = [
            sbm_delta,
            sbm_vega,
            sbm_curvature,
            &w.sbm.low.total,
            &w.sbm.medium.total,
            &w.sbm.high.total,
            &w.sbm.charge,
            &w.sbm.rrao.exotic_residual_charge,
            &w.sbm.rrao.other_residual_charge,
            k_ccp_jet,
            qccp_trade_jet,
            qccp_df_jet,
            k_cm_jet,
            &w.bilateral_capital,
            qccp_cap_jet,
            &w.objective,
        ];
        let ccy = &report.context.reporting_currency;
        let outputs = FrtbQccpOutputJetV17::build_all(
            FRTB_QCCP_OUTPUT_NAMES_V17,
            &raw_jets,
            context_quote_ids(&report.context),
            Arc::clone(&param_ver),
            FRTB_QCCP_PROOF_SCOPE_V17,
            branch_local_smooth,
            |id| {
                format!(
                    "{ccy} {}",
                    if id == "objective" {
                        "objective"
                    } else {
                        "capital"
                    }
                )
            },
        );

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

    pub fn sbm(&self) -> &FrtbSbmReportV17<f64> {
        &self.sbm
    }

    pub fn render_panel(&self) -> String {
        let smoothness = smoothness_label(self.branch_local_smooth);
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
        self.append_output_jets(&mut text, smoothness);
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
