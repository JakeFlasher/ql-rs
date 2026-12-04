//! Owned proposal snapshot for unified Basel `MAR21/MAR22/MAR23` `FRTB-SA` (`SbM + RRAO + DRC`)
//! and `CRE54` / NFRA `QCCP` central-clearing capital.
//!
//! Generic `Dual2<Q>` derivative width is validated and converted into owned `'static`
//! scalar-output quote jets so an installed proposal never borrows its prepared grid.

use crate::frtb_quote_common::{
    QccpRouteCheck, context_quote_ids, define_frtb_quote_surface, near, scalar_qccp, scalar_sbm,
    smoothness_label, validate_enclosures, validate_jets, validate_qccp_cre54_route,
    validate_qccp_frtb_context, validate_sbm_report,
};
use crate::{MarketSnapshot, ScenarioKind};
use ql_ad::Dual2;
use ql_portfolio::{
    FRTB_DRC_CLEARING_PROOF_SCOPE, FrtbDrcClearingBnbReport, FrtbDrcClearingBound,
    FrtbDrcClearingDecision, PreparedFrtbDrcClearingBnb, QccpClearingFrtbContext,
    QccpClearingFrtbSearchStatus,
};
use ql_xva::{
    FrtbDrcBucketReport, FrtbDrcObligorReport, FrtbDrcPositionReport, FrtbDrcReport, FrtbSbmReport,
    QccpReport,
};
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

define_frtb_quote_surface! {
    output_jet = FrtbDrcOutputJet;
    availability = FrtbDrcAvailability;
    frame = FrtbDrcWorkstationFrame;
    snapshot = FrtbDrcQuoteSnapshot;
    context = QccpClearingFrtbContext;
    decision = FrtbDrcClearingDecision;
    bound = FrtbDrcClearingBound;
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
        let status_ok = report.status == QccpClearingFrtbSearchStatus::GlobalGridOptimum
            && report.uncertified_nodes == 0
            && report.full_cardinality != 0
            && report.searched_prefix == report.full_cardinality
            && report.priced_leaves.checked_add(report.pruned_leaves)
                == Some(report.full_cardinality);
        validate_qccp_frtb_context::<Q>(
            (
                prepared.topology_digest(),
                prepared.cardinality(),
                prepared.context(),
            ),
            (
                report.topology_digest,
                report.full_cardinality,
                &report.context,
                report.proof_scope,
                status_ok,
            ),
            FRTB_DRC_CLEARING_PROOF_SCOPE,
            &market_binding,
            scenario,
            parameter_version,
        )?;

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

        validate_jets(&[
            &w.objective,
            &w.market_risk_capital,
            &w.drc_gross_long_jtd,
            &w.drc_gross_abs_short_jtd,
            &w.drc.total_drc,
            &w.drc.total_rwa,
        ])?;

        let [sbm_delta, sbm_vega, sbm_curvature] = validate_sbm_report(&w.sbm)?;

        for pos in &w.drc.positions {
            if !pos.lgd.is_finite() || !pos.maturity_weight.is_finite() {
                return Err("FRTB-DRC/QCCP non-finite DRC position metadata");
            }
            validate_jets(&[&pos.raw_jtd, &pos.gross_jtd, &pos.maturity_scaled_jtd])?;
        }
        let (mut obligor_long_sum, mut obligor_short_sum) = (0.0, 0.0);
        for ob in &w.drc.obligors {
            if !ob.default_risk_weight.is_finite() || ob.default_risk_weight < 0.0 {
                return Err("FRTB-DRC/QCCP invalid DRC obligor risk weight");
            }
            validate_jets(&[
                &ob.gross_long_jtd,
                &ob.gross_abs_short_jtd,
                &ob.net_long_jtd,
                &ob.net_abs_short_jtd,
            ])?;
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
            validate_jets(&[
                &b.sum_long_jtd,
                &b.sum_abs_short_jtd,
                &b.hedge_benefit_ratio_wts,
                &b.weighted_long_jtd,
                &b.weighted_short_jtd,
                &b.raw_drc,
                &b.drc_charge,
            ])?;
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
                    (w.market_risk_enclosure.lo(), w.market_risk_enclosure.hi()),
                    w.market_risk_capital.val,
                ),
                (
                    (w.drc_enclosure.lo(), w.drc_enclosure.hi()),
                    w.drc.total_drc.val,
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
                base_capital: w.market_risk_capital.val,
                objective: w.objective.val,
                check_member_identities: true,
            },
        )?;

        let branch_local_smooth = !w.sbm.non_differentiable
            && !w.drc.non_differentiable
            && !w.qccp.as_ref().is_some_and(|q| q.non_differentiable);
        let param_ver: Arc<str> = Arc::from(parameter_version);
        let raw_jets: [Dual2<Q>; 20] = [
            sbm_delta,
            sbm_vega,
            sbm_curvature,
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
        let outputs = FrtbDrcOutputJet::build_all(
            FRTB_DRC_QCCP_OUTPUT_NAMES,
            &raw_jets,
            context_quote_ids(&report.context),
            Arc::clone(&param_ver),
            FRTB_DRC_QCCP_PROOF_SCOPE,
            branch_local_smooth,
            |id| output_unit(ccy, id),
        );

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

    pub fn sbm(&self) -> &FrtbSbmReport<f64> {
        &self.sbm
    }

    pub fn drc(&self) -> &FrtbDrcReport<f64> {
        &self.drc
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
        let smoothness = smoothness_label(self.branch_local_smooth);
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
        self.append_output_jets(&mut text, smoothness);
        text
    }
}
