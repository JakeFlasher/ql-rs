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
const CHANNELS: [&str; 26] = [
    "rwa_floor",
    "output_floor_binding",
    "leverage_ratio",
    "leverage_deficit",
    "hqla",
    "lcr",
    "nsfr",
    "nsfr_asset",
    "nsfr_liability",
    "capital_requirement",
    "qccp_capital",
    "rbc_standard",
    "rbc_model",
    "tem",
    "hqla_level1",
    "hqla_level2a",
    "hqla_level2b",
    "outflows",
    "inflows",
    "asf",
    "rsf",
    "pfe",
    "derivative_asset",
    "derivative_liability",
    "collateral_vm",
    "capital_buffer",
];

impl<const Q: usize> BaselEndgameOutputJet<Q> {
    pub fn zero() -> Self {
        Self {
            channels: CHANNELS.map(|name| (name, Dual2::from_value(0.))),
            branch: "none",
        }
    }
}
impl BaselEndgameQuoteSnapshot {
    /// Only the winner's four reported metrics are available here. Other
    /// channels stay zero until the originating specification is provided.
    pub fn from_report<const Q: usize>(r: &BaselEndgameBnbReport<Q>) -> Self {
        let mut c = CHANNELS.map(|name| (name, 0.));
        if let Some(w) = &r.winner {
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

    /// Complete a snapshot from its originating specification. If the selected
    /// candidate is absent, invalid or disagrees with the reported metrics,
    /// keep the partial snapshot from [`Self::from_report`].
    pub fn from_report_and_spec<const Q: usize>(
        r: &BaselEndgameBnbReport<Q>,
        spec: &BaselEndgamePillar1Spec,
    ) -> Self {
        let mut snap = Self::from_report(r);
        if let Some(w) = &r.winner
            && let Some(candidate) = spec.candidates.get(w.candidate_index)
            && let Ok(eval) = ql_xva::try_evaluate_basel_endgame(candidate)
            && spec.capital_cap.is_finite()
            && eval.capital_requirement <= spec.capital_cap
            && eval.capital_requirement == w.capital_requirement.val
            && eval.branch == w.branch
            && eval.hqla == w.hqla.val
            && eval.lcr == w.lcr.val
            && eval.nsfr == w.nsfr.val
        {
            // Separate 2% risk-weight scenario for the designated cleared
            // exposure. The caller has already resolved any exclusions.
            let qccp_capital = if candidate.ccp_client_cleared {
                0.02 * 0.08 * candidate.derivative_exposure()
            } else {
                0.0
            };
            let c = &mut snap.channels;
            c[0].1 = eval.rwa_floor;
            c[1].1 = if eval.output_floor_binding { 1.0 } else { 0.0 };
            c[2].1 = eval.leverage_ratio;
            c[3].1 = eval.leverage_deficit;
            c[7].1 = eval.nsfr_asset;
            c[8].1 = eval.nsfr_liability;
            c[10].1 = qccp_capital;
            c[11].1 = candidate.rwa_standard * 0.08;
            c[12].1 = candidate.rwa_model * 0.08;
            c[13].1 = candidate.leverage_exposure();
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
    /// A valid search with no candidate below or at the cap has no quote.
    pub fn with_basel_endgame_context<const Q: usize>(
        self,
        spec: &BaselEndgamePillar1Spec,
    ) -> Result<BaselEndgameWorkstation, String> {
        let r = solve_basel_endgame_pillar1_bnb::<Q>(spec).map_err(|e| e.to_string())?;
        Ok(BaselEndgameWorkstation {
            desk: self,
            snapshot: r
                .winner
                .as_ref()
                .map(|_| BaselEndgameQuoteSnapshot::from_report_and_spec(&r, spec)),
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
