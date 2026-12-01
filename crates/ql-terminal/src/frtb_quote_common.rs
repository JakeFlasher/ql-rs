//! Shared validation, scalar projection, and output-jet scaffolding for FRTB/QCCP quote snapshots.

use crate::MarketSnapshot;
use ql_ad::Dual2;
use ql_xva::{
    FrtbRraoReportV17, FrtbSbmReportV17, FrtbSbmScenarioChargeV17, QccpMemberChargeV17,
    QccpReportV17,
};

macro_rules! define_frtb_output_jet {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Clone, Debug, PartialEq)]
        pub struct $name {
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

        impl $name {
            pub(crate) fn from_dual2<const Q: usize>(
                id: &'static str,
                unit: String,
                jet: &ql_ad::Dual2<Q>,
                quote_ids: std::sync::Arc<[String]>,
                parameter_version: std::sync::Arc<str>,
                proof_scope: &'static str,
                branch_local_smooth: bool,
            ) -> Self {
                Self {
                    id,
                    unit,
                    value: jet.val,
                    gradient: jet.d1.to_vec(),
                    hessian: jet.d2.iter().map(|row| row.to_vec()).collect(),
                    quote_ids,
                    parameter_version,
                    proof_scope,
                    branch_local_smooth,
                }
            }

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
    };
}

pub(crate) use define_frtb_output_jet;

pub(crate) fn near(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()))
}

pub(crate) fn validate_jet<const Q: usize>(
    jet: &Dual2<Q>,
    errs: [&'static str; 4],
) -> Result<(), &'static str> {
    if !jet.val.is_finite() {
        return Err(errs[0]);
    }
    if jet.d1.iter().any(|x| !x.is_finite()) {
        return Err(errs[1]);
    }
    for i in 0..Q {
        for j in 0..Q {
            let v = jet.d2[i][j];
            if !v.is_finite() {
                return Err(errs[2]);
            }
            if j < i && !near(v, jet.d2[j][i]) {
                return Err(errs[3]);
            }
        }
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
