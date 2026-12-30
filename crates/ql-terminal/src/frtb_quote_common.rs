//! Shared validation, scalar projection, output-jet, getter, and panel helpers for FRTB/QCCP quote snapshots.

use crate::{MarketSnapshot, ScenarioKind};
use ql_ad::Dual2;
use ql_portfolio::{QccpClearingFrtbCapStatus, QccpClearingFrtbContext, QccpClearingFrtbRoute};
use ql_xva::{
    FrtbRraoReportV17, FrtbSbmReportV17, FrtbSbmScenarioChargeV17, FrtbSecSbmReport,
    QccpMemberChargeV17, QccpReportV17,
};
use std::collections::BTreeSet;
use std::sync::Arc;

macro_rules! define_frtb_quote_surface {
    (
        $(#[$jet_meta:meta])*
        output_jet = $jet:ident;
        $(#[$avail_meta:meta])*
        availability = $avail:ident;
        $(#[$frame_meta:meta])*
        frame = $frame:ident;
        snapshot = $snap:ident;
        context = $ctx:ty;
        decision = $decision:ty;
        bound = $bound:ty;
        source = ($prepared:ident, $report:ident, $winner:ident);
        replay = ($evaluate:ident, $compare:ident);
        proof = ($scope:ident, $label:literal);
    ) => {
        $(#[$jet_meta])*
        #[derive(Clone, Debug, PartialEq)]
        pub struct $jet {
            id: &'static str,
            unit: String,
            value: f64,
            gradient: Vec<f64>,
            hessian: Vec<Vec<f64>>,
            quote_ids: std::sync::Arc<[String]>,
            parameter_version: std::sync::Arc<str>,
            proof_scope: &'static str,
            branch_local_smooth: bool,
        }

        impl $jet {
            pub(crate) fn build_all<const Q: usize, const N: usize>(
                names: [&'static str; N],
                raw_jets: &[&ql_ad::Dual2<Q>; N],
                quote_ids: std::sync::Arc<[String]>,
                parameter_version: std::sync::Arc<str>,
                proof_scope: &'static str,
                branch_local_smooth: bool,
                mut unit_for: impl FnMut(&'static str) -> String,
            ) -> Vec<Self> {
                names
                    .iter()
                    .zip(raw_jets.iter())
                    .map(|(&id, jet)| Self {
                        id,
                        unit: unit_for(id),
                        value: jet.val,
                        gradient: jet.d1.to_vec(),
                        hessian: jet.d2.iter().map(|row| row.to_vec()).collect(),
                        quote_ids: std::sync::Arc::clone(&quote_ids),
                        parameter_version: std::sync::Arc::clone(&parameter_version),
                        proof_scope,
                        branch_local_smooth,
                    })
                    .collect()
            }

            pub fn id(&self) -> &'static str { self.id }
            pub fn unit(&self) -> &str { &self.unit }
            pub fn value(&self) -> f64 { self.value }
            pub fn gradient(&self) -> &[f64] { &self.gradient }
            pub fn hessian(&self) -> &[Vec<f64>] { &self.hessian }
            pub fn quote_ids(&self) -> &[String] { &self.quote_ids }
            pub fn parameter_version(&self) -> &str { &self.parameter_version }
            pub fn proof_scope(&self) -> &'static str { self.proof_scope }
            pub fn branch_local_smooth(&self) -> bool { self.branch_local_smooth }
        }

        $(#[$avail_meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $avail {
            Unavailable,
            Proposal,
        }

        $(#[$frame_meta])*
        #[derive(Clone, Debug, PartialEq)]
        pub struct $frame {
            pub legacy: $crate::WorkstationFrameData,
            pub snapshot: Option<std::sync::Arc<$snap>>,
            pub availability: $avail,
        }

        impl $snap {
            // Validate search accounting and replay only the selected rank.
            // Scalar identities alone miss stale gradients, Hessians and labels.
            #[inline(never)]
            fn checked_winner<'r, const Q: usize>(
                prepared: &ql_portfolio::$prepared<Q>,
                report: &'r ql_portfolio::$report<Q>,
                market: &$crate::MarketSnapshot,
                scenario: $crate::ScenarioKind,
                parameter_version: &str,
            ) -> Result<&'r ql_portfolio::$winner<Q>, &'static str> {
                $crate::frtb_quote_common::validate_qccp_frtb_context::<Q>(
                    (prepared.topology_digest(), prepared.cardinality(), prepared.context()),
                    (
                        report.topology_digest,
                        report.full_cardinality,
                        &report.context,
                        report.proof_scope,
                        report.status == ql_portfolio::QccpClearingFrtbSearchStatus::GlobalGridOptimum,
                    ),
                    $scope, market, scenario, parameter_version,
                )?;

                const MISMATCH: &str = concat!($label, " winner parity or decision metadata invalid");
                let w = report.winner.as_ref()
                    .ok_or(concat!($label, " proposal has no feasible winner"))?;
                if w.decision.rank >= report.full_cardinality
                    || report.incumbent_enclosure != Some(w.interval_proof)
                {
                    return Err(MISMATCH);
                }
                if !Self::matches_replay(report, ql_portfolio::$evaluate(prepared, w.decision.rank)) {
                    return Err(MISMATCH);
                }
                Ok(w)
            }

            // Evaluate before constructing the reference report so the wide
            // dual-number pricing and comparison frames do not overlap.
            #[inline(never)]
            fn matches_replay<const Q: usize, E>(
                report: &ql_portfolio::$report<Q>,
                priced: Result<Option<ql_portfolio::$winner<Q>>, E>,
            ) -> bool {
                let Ok(winner) = priced else {
                    return false;
                };
                let replay = ql_portfolio::$report {
                    context: report.context.clone(),
                    winner,
                    ..*report
                };
                ql_portfolio::$compare(&replay, report)
                    .is_ok_and(|parity| parity.financial_bits_equal)
            }

            pub fn context(&self) -> &$ctx { &self.context }
            pub fn outputs(&self) -> &[$jet] { &self.outputs }
            pub fn output(&self, id: &str) -> Option<&$jet> {
                self.outputs.iter().find(|j| j.id == id)
            }
            pub fn market_binding(&self) -> &$crate::MarketSnapshot { &self.market_binding }
            pub fn scenario(&self) -> $crate::ScenarioKind { self.scenario }
            pub fn parameter_version(&self) -> &str { &self.parameter_version }
            pub fn proof_scope(&self) -> &'static str { self.proof_scope }
            pub fn branch_local_smooth(&self) -> bool { self.branch_local_smooth }
            pub fn qccp(&self) -> Option<&ql_xva::QccpReport<f64>> { self.qccp.as_ref() }
            pub fn decision(&self) -> &$decision { &self.decision }
            pub fn interval_proof(&self) -> $bound { self.interval_proof }

            pub(crate) fn append_output_jets(&self, text: &mut String, smoothness: &str) {
                use std::fmt::Write;
                for jet in &self.outputs {
                    let _ = writeln!(text, "{}: {:.6} {} [{}]", jet.id, jet.value, jet.unit, smoothness);
                }
            }
        }
    };
}

pub(crate) use define_frtb_quote_surface;

pub(crate) fn near(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()))
}

pub(crate) fn same_jet<const Q: usize>(a: &Dual2<Q>, b: &Dual2<Q>) -> bool {
    near(a.val, b.val)
        && (0..Q).all(|i| near(a.d1[i], b.d1[i]) && (0..Q).all(|j| near(a.d2[i][j], b.d2[i][j])))
}

pub(crate) fn valid_bound(lo: f64, hi: f64) -> bool {
    lo.is_finite() && hi.is_finite() && lo <= hi
}

fn bound_contains((lo, hi): (f64, f64), x: f64) -> bool {
    valid_bound(lo, hi) && x.is_finite() && lo <= x && x <= hi
}

pub(crate) fn validate_jet<const Q: usize>(jet: &Dual2<Q>) -> Result<(), &'static str> {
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

pub(crate) fn validate_jets<const Q: usize>(jets: &[&Dual2<Q>]) -> Result<(), &'static str> {
    for jet in jets {
        validate_jet(jet)?;
    }
    Ok(())
}

pub(crate) fn validate_market(market: &MarketSnapshot) -> Result<(), &'static str> {
    if market.ois_quotes.iter().any(|x| !x.is_finite())
        || market.fwd_quotes.iter().any(|x| !x.is_finite())
        || market
            .inflation_quotes
            .iter()
            .any(|(id, q)| id.trim().is_empty() || !q.is_finite())
        || !market.eq_spot.is_finite()
        || !market.eq_vol.is_finite()
    {
        return Err("non-finite market binding");
    }
    if market.eq_spot <= 0.0 || market.eq_vol < 0.0 || !market.heston_params.is_valid() {
        return Err("invalid equity or Heston market binding");
    }
    Ok(())
}

pub(crate) fn validate_qccp_frtb_context<const Q: usize>(
    prepared: (u64, usize, &QccpClearingFrtbContext),
    report: (u64, usize, &QccpClearingFrtbContext, &str, bool),
    expected_scope: &'static str,
    market_binding: &MarketSnapshot,
    scenario: ScenarioKind,
    parameter_version: &str,
) -> Result<(), &'static str> {
    validate_market(market_binding)?;
    let (prep_digest, prep_card, prep_ctx) = prepared;
    let (rep_digest, rep_card, ctx, rep_scope, status_ok) = report;
    if Q == 0 || ctx.quotes.len() != Q {
        return Err("FRTB/QCCP quote dimension mismatch");
    }
    let mut seen = BTreeSet::new();
    for q in &ctx.quotes {
        if q.id.trim().is_empty()
            || !seen.insert(q.id.as_str())
            || !q.raw_value.is_finite()
            || !q.unit.is_finite()
            || q.unit <= 0.0
            || !q.display_bump.is_finite()
            || q.display_bump <= 0.0
        {
            return Err("FRTB/QCCP invalid quote coordinate metadata");
        }
    }
    if prep_digest != rep_digest
        || prep_card != rep_card
        || prep_ctx != ctx
        || rep_scope != expected_scope
    {
        return Err("FRTB/QCCP source report does not match prepared topology");
    }
    if !status_ok {
        return Err("FRTB/QCCP report is not a certified global grid optimum");
    }
    if parameter_version.trim().is_empty()
        || ctx.parameter_version != parameter_version
        || ctx.as_of != market_binding.ref_date
        || ctx.scenario_tag != format!("{scenario:?}")
        || ctx.reporting_currency.len() != 3
        || !ctx
            .reporting_currency
            .bytes()
            .all(|b| b.is_ascii_uppercase())
    {
        return Err("FRTB/QCCP context/date/scenario/version binding mismatch");
    }
    Ok(())
}

/// Validates low/medium/high SbM scenario jets and returns the binding scenario's `[delta, vega, curvature]`.
fn validate_sbm_three_scenarios<'a, const Q: usize>(
    scenarios: [[&'a Dual2<Q>; 4]; 3],
    charge: &Dual2<Q>,
) -> Result<[&'a Dual2<Q>; 3], &'static str> {
    for [delta, vega, curvature, total] in scenarios {
        validate_jets(&[delta, vega, curvature, total])?;
        if delta.val < 0.0
            || vega.val < 0.0
            || curvature.val < 0.0
            || !near(delta.val + vega.val + curvature.val, total.val)
        {
            return Err("FRTB/QCCP SbM scenario component identity failed");
        }
    }
    validate_jet(charge)?;
    let [low, med, high] = scenarios;
    let binding = if low[3].val >= med[3].val && low[3].val >= high[3].val {
        low
    } else if med[3].val >= high[3].val {
        med
    } else {
        high
    };
    if !near(binding[3].val, charge.val) {
        return Err("FRTB/QCCP SbM charge does not match binding scenario");
    }
    Ok([binding[0], binding[1], binding[2]])
}

pub(crate) fn validate_sbm_report<const Q: usize>(
    sbm: &FrtbSbmReportV17<Dual2<Q>>,
) -> Result<[&Dual2<Q>; 3], &'static str> {
    fn sc<const Q: usize>(s: &FrtbSbmScenarioChargeV17<Dual2<Q>>) -> [&Dual2<Q>; 4] {
        [&s.delta, &s.vega, &s.curvature, &s.total]
    }
    let binding =
        validate_sbm_three_scenarios([sc(&sbm.low), sc(&sbm.medium), sc(&sbm.high)], &sbm.charge)?;
    validate_jets(&[
        &sbm.rrao.exotic_residual_charge,
        &sbm.rrao.other_residual_charge,
        &sbm.rrao.total,
    ])?;
    if sbm.rrao.exotic_residual_charge.val < 0.0
        || sbm.rrao.other_residual_charge.val < 0.0
        || !near(
            sbm.rrao.exotic_residual_charge.val + sbm.rrao.other_residual_charge.val,
            sbm.rrao.total.val,
        )
    {
        return Err("FRTB/QCCP RRAO identity failed");
    }
    Ok(binding)
}

pub(crate) fn validate_sec_sbm_scenarios<const Q: usize>(
    sbm: &FrtbSecSbmReport<Dual2<Q>>,
) -> Result<[&Dual2<Q>; 3], &'static str> {
    fn sc<const Q: usize>(s: &ql_xva::FrtbSecSbmScenarioBreakdown<Dual2<Q>>) -> [&Dual2<Q>; 4] {
        [&s.delta, &s.vega, &s.curvature, &s.total]
    }
    validate_sbm_three_scenarios([sc(&sbm.low), sc(&sbm.medium), sc(&sbm.high)], &sbm.charge)
}

pub(crate) fn validate_enclosures(
    incumbent: Option<(f64, f64)>,
    domain_lo: Option<f64>,
    objective_val: f64,
    domain_upper: f64,
    checks: &[((f64, f64), f64)],
) -> Result<(), &'static str> {
    let incumbent = incumbent.ok_or("FRTB/QCCP report missing incumbent enclosure")?;
    let domain_lo = domain_lo.ok_or("FRTB/QCCP report missing search domain lower bound")?;
    if !domain_lo.is_finite()
        || !bound_contains(incumbent, objective_val)
        || domain_lo > domain_upper
        || checks.iter().any(|&(b, val)| !bound_contains(b, val))
    {
        return Err("FRTB/QCCP interval or component enclosure failed");
    }
    Ok(())
}

pub(crate) enum QccpRouteCheck {
    Additive { base_capital: f64, objective: f64 },
    StandaloneKcm,
}

pub(crate) fn validate_qccp_cre54_route<'a, const Q: usize>(
    route: QccpClearingFrtbRoute,
    cap_status: QccpClearingFrtbCapStatus,
    qccp: Option<&'a QccpReportV17<Dual2<Q>>>,
    qccp_capital: Option<&'a Dual2<Q>>,
    qccp_enclosure: Option<(f64, f64)>,
    check: QccpRouteCheck,
) -> Result<[&'a Dual2<Q>; 5], &'static str> {
    match route {
        QccpClearingFrtbRoute::Qccp => {
            let (Some(q), Some(q_cap), Some(q_enc)) = (qccp, qccp_capital, qccp_enclosure) else {
                return Err("FRTB/QCCP cleared winner missing QCCP report or enclosure");
            };
            validate_jets(&[
                &q.k_ccp,
                &q.total_trade_exposure_capital,
                &q.total_default_fund_capital,
                &q.uncapped_k_cm,
                &q.total_k_cm,
                q_cap,
            ])?;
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
            let (mut member_trade_sum, mut member_df_sum) = (0.0, 0.0);
            for m in &q.members {
                validate_jets(&[
                    &m.ead,
                    &m.trade_exposure_risk_weight,
                    &m.trade_exposure_capital,
                    &m.default_fund_capital,
                    &m.k_cm,
                ])?;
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
                    return Err("FRTB/QCCP clearing member capital identity failed");
                }
                member_trade_sum += m.trade_exposure_capital.val;
                member_df_sum += m.default_fund_capital.val;
            }
            let expected_cap_status = if q.cap_applied {
                QccpClearingFrtbCapStatus::CapApplied
            } else {
                QccpClearingFrtbCapStatus::NotCapped
            };
            let cap_relation_ok = match check {
                QccpRouteCheck::Additive {
                    base_capital,
                    objective,
                } => {
                    near(q_cap.val, base_capital + q.total_k_cm.val)
                        && objective + 1e-12 >= q_cap.val
                }
                QccpRouteCheck::StandaloneKcm => same_jet(q_cap, &q.total_k_cm),
            };
            if cap_status != expected_cap_status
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
                || !cap_relation_ok
                || !bound_contains(q_enc, q_cap.val)
            {
                return Err("FRTB/QCCP cleared capital or enclosure identity failed");
            }
            Ok([
                &q.k_ccp,
                &q.total_trade_exposure_capital,
                &q.total_default_fund_capital,
                &q.total_k_cm,
                q_cap,
            ])
        }
        QccpClearingFrtbRoute::Bilateral => {
            let bilateral_obj_bad = matches!(
                check,
                QccpRouteCheck::Additive {
                    base_capital,
                    objective,
                } if objective + 1e-12 < base_capital
            );
            if qccp.is_some()
                || qccp_capital.is_some()
                || qccp_enclosure.is_some()
                || cap_status != QccpClearingFrtbCapStatus::NotApplicable
                || bilateral_obj_bad
            {
                return Err("FRTB/QCCP bilateral winner carries unexpected QCCP state");
            }
            Ok([&Dual2 {
                val: 0.,
                d1: [0.; Q],
                d2: [[0.; Q]; Q],
            }; 5])
        }
    }
}

pub(crate) fn context_quote_ids(ctx: &QccpClearingFrtbContext) -> Arc<[String]> {
    ctx.quotes
        .iter()
        .map(|q| q.id.clone())
        .collect::<Vec<_>>()
        .into()
}

pub(crate) fn smoothness_label(branch_local_smooth: bool) -> &'static str {
    if branch_local_smooth {
        "branch-local smooth"
    } else {
        "non-smooth/kinked"
    }
}

pub(crate) fn scalar_scenario<const Q: usize>(
    s: &FrtbSbmScenarioChargeV17<Dual2<Q>>,
) -> FrtbSbmScenarioChargeV17<f64> {
    FrtbSbmScenarioChargeV17 {
        delta: s.delta.val,
        vega: s.vega.val,
        curvature: s.curvature.val,
        total: s.total.val,
    }
}

pub(crate) fn scalar_sbm<const Q: usize>(s: &FrtbSbmReportV17<Dual2<Q>>) -> FrtbSbmReportV17<f64> {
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

pub(crate) fn scalar_qccp<const Q: usize>(q: &QccpReportV17<Dual2<Q>>) -> QccpReportV17<f64> {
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
