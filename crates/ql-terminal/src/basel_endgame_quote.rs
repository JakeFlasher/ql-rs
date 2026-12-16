//! Owned Basel Endgame quote snapshots suitable for terminal/workstation feeds.
use crate::workstation::DeskWorkstation;
use ql_ad::Dual2;
pub use ql_portfolio::BaselEndgamePillar1Spec;
use ql_portfolio::{BaselEndgameBnbReport, solve_basel_endgame_pillar1_bnb};
pub use ql_xva::BaselEndgameSpec;
use std::fmt;
#[derive(Clone, Debug, PartialEq)]
pub struct BaselEndgameQuoteSnapshot {
    pub channels: [(&'static str, f64); 26],
    pub branch: &'static str,
    pub candidate_index: Option<usize>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct BaselEndgameOutputJet<const Q: usize> {
    pub channels: [(&'static str, Dual2<Q>); 26],
    pub branch: &'static str,
}
pub struct BaselEndgameWorkstation {
    pub desk: DeskWorkstation,
    pub snapshot: Option<BaselEndgameQuoteSnapshot>,
}
impl fmt::Debug for BaselEndgameWorkstation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BaselEndgameWorkstation")
            .field("snapshot", &self.snapshot)
            .finish_non_exhaustive()
    }
}
fn name(i: usize) -> &'static str {
    match i {
        0 => "rwa_floor",
        1 => "output_floor_binding",
        2 => "leverage_ratio",
        3 => "leverage_deficit",
        4 => "hqla",
        5 => "lcr",
        6 => "nsfr",
        7 => "nsfr_asset",
        8 => "nsfr_liability",
        9 => "capital_requirement",
        10 => "qccp_capital",
        11 => "rbc_standard",
        12 => "rbc_model",
        13 => "tem",
        14 => "hqla_level1",
        15 => "hqla_level2a",
        16 => "hqla_level2b",
        17 => "outflows",
        18 => "inflows",
        19 => "asf",
        20 => "rsf",
        21 => "pfe",
        22 => "derivative_asset",
        23 => "derivative_liability",
        24 => "collateral_vm",
        _ => "capital_buffer",
    }
}
impl<const Q: usize> BaselEndgameOutputJet<Q> {
    pub fn zero() -> Self {
        Self {
            channels: core::array::from_fn(|i| (name(i), Dual2::from_value(0.0))),
            branch: "none",
        }
    }
}
impl BaselEndgameQuoteSnapshot {
    pub fn from_report<const Q: usize>(r: &BaselEndgameBnbReport<Q>) -> Self {
        let mut c = [("", 0.0); 26];
        for (i, x) in c.iter_mut().enumerate() {
            x.0 = name(i);
        }
        if let Some(w) = &r.winner {
            c[0].1 = w.capital_requirement.val / 0.08;
            c[4].1 = w.hqla.val;
            c[5].1 = w.lcr.val;
            c[6].1 = w.nsfr.val;
            c[9].1 = w.capital_requirement.val;
        }
        Self {
            channels: c,
            branch: r.winner.as_ref().map_or("none", |w| match w.branch {
                ql_xva::BaselEndgameBranch::T0 => "T0",
                ql_xva::BaselEndgameBranch::T40 => "T40",
                ql_xva::BaselEndgameBranch::T15 => "T15",
                ql_xva::BaselEndgameBranch::Both => "both",
            }),
            candidate_index: r.winner.as_ref().map(|w| w.candidate_index),
        }
    }

    /// Build a complete 26-channel snapshot using both the B&B winner report and
    /// the originating Pillar-1 candidate specification.
    pub fn from_report_and_spec<const Q: usize>(
        r: &BaselEndgameBnbReport<Q>,
        spec: &BaselEndgamePillar1Spec,
    ) -> Self {
        let mut snap = Self::from_report(r);
        if let Some(w) = &r.winner
            && let Some(candidate) = spec.candidates.get(w.candidate_index)
            && let Ok(eval) = ql_xva::try_evaluate_basel_endgame(candidate)
        {
            let net_deriv = (candidate.derivative_liability - candidate.derivative_asset).max(0.0);
            let tem = candidate.total_exposure + candidate.pfe + net_deriv;
            let qccp_capital = if candidate.ccp_client_cleared {
                0.02 * 0.08 * (candidate.pfe + net_deriv)
            } else {
                0.0
            };
            let c = &mut snap.channels;
            c[0].1 = eval.rwa_floor;
            c[1].1 = if eval.output_floor_binding { 1.0 } else { 0.0 };
            c[2].1 = eval.leverage_ratio;
            c[3].1 = eval.leverage_deficit;
            c[4].1 = eval.hqla;
            c[5].1 = eval.lcr;
            c[6].1 = eval.nsfr;
            c[7].1 = eval.nsfr_asset;
            c[8].1 = eval.nsfr_liability;
            c[9].1 = eval.capital_requirement;
            c[10].1 = qccp_capital;
            c[11].1 = candidate.rwa_standard * 0.08;
            c[12].1 = candidate.rwa_model * 0.08;
            c[13].1 = tem;
            c[14].1 = candidate.hqla_level1;
            c[15].1 = candidate.hqla_level2a;
            c[16].1 = candidate.hqla_level2b;
            c[17].1 = candidate.outflows;
            c[18].1 = candidate.inflows;
            c[19].1 = candidate.asf;
            c[20].1 = candidate.rsf;
            c[21].1 = candidate.pfe;
            c[22].1 = candidate.derivative_asset;
            c[23].1 = candidate.derivative_liability;
            c[24].1 = candidate.collateral_vm;
            c[25].1 = (candidate.tier1_capital - eval.capital_requirement).max(0.0);
        }
        snap
    }
}
impl DeskWorkstation {
    pub fn with_basel_endgame_context<const Q: usize>(
        self,
        spec: &BaselEndgamePillar1Spec,
    ) -> Result<BaselEndgameWorkstation, String> {
        let r = solve_basel_endgame_pillar1_bnb::<Q>(spec).map_err(|e| e.to_string())?;
        Ok(BaselEndgameWorkstation {
            desk: self,
            snapshot: Some(BaselEndgameQuoteSnapshot::from_report_and_spec(&r, spec)),
        })
    }
}
impl BaselEndgameWorkstation {
    pub fn snapshot(&self) -> Option<&BaselEndgameQuoteSnapshot> {
        self.snapshot.as_ref()
    }
    pub fn into_inner(self) -> DeskWorkstation {
        self.desk
    }
}
