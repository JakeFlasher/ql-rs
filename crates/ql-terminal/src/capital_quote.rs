//! Owned, installable SA-CCR/capital quote snapshots.

use crate::{MarketSnapshot, ScenarioKind};
use ql_portfolio::{
    CapitalCertifiedIntervalV15, CapitalMarginReportV15, CapitalMarginSearchStatusV15,
};
use ql_time::Date;
use ql_xva::sa_ccr_capital_v15::RegulatoryProfileV15;

#[derive(Clone, Debug, PartialEq)]
pub struct CapitalNettingSetSnapshotV15 {
    pub netting_set_id: String,
    pub replacement_cost: f64,
    pub addon_aggregate: f64,
    pub multiplier: f64,
    pub pfe: f64,
    pub ead: f64,
    pub ccr_rwa: f64,
    pub cva: f64,
    pub frtb: f64,
    pub kva: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CapitalQuoteSnapshotV15 {
    pub as_of: Date,
    pub scenario: ScenarioKind,
    pub market_binding: MarketSnapshot,
    pub profile: RegulatoryProfileV15,
    pub alpha: f64,
    pub netting_sets: Vec<CapitalNettingSetSnapshotV15>,
    pub k_ccr: f64,
    pub k_ba_cva: f64,
    pub k_sa_cva: f64,
    pub kva: f64,
    pub mva: f64,
    pub total_rwa: f64,
    /// V15 search proxy, EAD + DRC + RRAO. The snapshot contains no LEV30 calculation.
    pub leverage_exposure: f64,
    pub total_rc: f64,
    pub total_pfe: f64,
    pub total_ead: f64,
    pub required_capital: f64,
    pub capital_ratio_requirement: f64,
    pub cva_rwa: f64,
    pub market_rwa: f64,
    pub cap_status: (bool, bool, bool),
    pub quote_ids: Vec<String>,
    pub quote_values: Vec<f64>,
    pub quote_gradients: Vec<Vec<f64>>,
    pub quote_hessians: Vec<Vec<Vec<f64>>>,
    pub interval_proof: CapitalCertifiedIntervalV15,
    pub proof_status: CapitalMarginSearchStatusV15,
    pub winning_rank: Option<usize>,
    pub spec_key: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CapitalQuoteFrameV15 {
    pub snapshot: CapitalQuoteSnapshotV15,
    pub tick: usize,
}

pub struct CapitalQuoteSnapshotBuildV15<'a> {
    pub as_of: Date,
    pub scenario: ScenarioKind,
    pub market_binding: MarketSnapshot,
    pub report: &'a CapitalMarginReportV15,
    pub quote_ids: Vec<String>,
    pub quote_values: Vec<f64>,
    pub quote_gradients: Vec<Vec<f64>>,
    pub quote_hessians: Vec<Vec<Vec<f64>>>,
    pub spec_key: u64,
}

fn near(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 2e-10 * (1.0 + a.abs().max(b.abs()))
}

fn finite_nonnegative(x: f64) -> bool {
    x.is_finite() && x >= 0.0
}

impl CapitalQuoteSnapshotV15 {
    pub fn from_report(input: CapitalQuoteSnapshotBuildV15<'_>) -> Result<Self, &'static str> {
        let CapitalQuoteSnapshotBuildV15 {
            as_of,
            scenario,
            market_binding,
            report,
            quote_ids,
            quote_values,
            quote_gradients,
            quote_hessians,
            spec_key,
        } = input;
        let kva = report
            .try_per_csa_kva()
            .map_err(|_| "invalid capital source report")?;
        if report.winning_rank.is_none() {
            return Err("invalid capital source objective or totals");
        }
        let netting_sets = report
            .netting_sets
            .iter()
            .enumerate()
            .map(|(idx, set)| CapitalNettingSetSnapshotV15 {
                netting_set_id: set.netting_set_id.clone(),
                replacement_cost: set.replacement_cost,
                addon_aggregate: set.addon_aggregate,
                multiplier: set.multiplier,
                pfe: set.pfe,
                ead: set.ead,
                ccr_rwa: set.ccr_rwa,
                cva: report.per_csa_cva_capital[idx],
                frtb: report.per_csa_frtb_capital[idx],
                kva: kva[idx],
            })
            .collect();
        let snapshot = Self {
            as_of,
            scenario,
            market_binding,
            profile: report.profile,
            alpha: report.profile.alpha(),
            netting_sets,
            k_ccr: report.ccr_rwa,
            k_ba_cva: report.ba_cva_capital,
            k_sa_cva: 0.0,
            kva: report.kva_charge,
            mva: 0.0,
            total_rwa: report.ccr_rwa + report.cva_rwa + report.market_rwa,
            leverage_exposure: report.leverage_exposure,
            total_rc: report.total_rc,
            total_pfe: report.total_pfe,
            total_ead: report.total_ead,
            required_capital: report.required_capital,
            capital_ratio_requirement: report.capital_ratio_requirement,
            cva_rwa: report.cva_rwa,
            market_rwa: report.market_rwa,
            cap_status: report.cap_status,
            quote_ids,
            quote_values,
            quote_gradients,
            quote_hessians,
            interval_proof: report.interval_proof,
            proof_status: report.status,
            winning_rank: report.winning_rank,
            spec_key,
        };
        snapshot.validate()?;
        Ok(snapshot)
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        crate::frtb_quote_common::validate_market(&self.market_binding)?;
        if self.winning_rank.is_none()
            || self.proof_status == CapitalMarginSearchStatusV15::InfeasibleGrid
            || self.cap_status != (true, true, true)
        {
            return Err("capital quote requires a feasible winner");
        }
        if self.as_of != self.market_binding.ref_date
            || !self.alpha.is_finite()
            || self.alpha <= 0.0
            || self.quote_ids.len() != self.quote_values.len()
            || self.quote_ids.iter().enumerate().any(|(i, id)| {
                id.trim().is_empty() || self.quote_ids[..i].iter().any(|other| other == id)
            })
            || self.quote_values.iter().any(|x| !x.is_finite())
            || self.quote_gradients.len() != self.quote_ids.len()
            || self.quote_hessians.len() != self.quote_ids.len()
            || self
                .quote_gradients
                .iter()
                .any(|row| row.len() != self.quote_ids.len() || row.iter().any(|x| !x.is_finite()))
            || self.quote_hessians.iter().any(|matrix| {
                matrix.len() != self.quote_ids.len()
                    || matrix.iter().any(|row| {
                        row.len() != self.quote_ids.len() || row.iter().any(|x| !x.is_finite())
                    })
            })
            || !finite_nonnegative(self.k_ccr)
            || !finite_nonnegative(self.k_ba_cva)
            || !finite_nonnegative(self.k_sa_cva)
            || !finite_nonnegative(self.kva)
            || !finite_nonnegative(self.mva)
            || !finite_nonnegative(self.total_rwa)
            || !finite_nonnegative(self.leverage_exposure)
            || !finite_nonnegative(self.total_rc)
            || !finite_nonnegative(self.total_pfe)
            || !finite_nonnegative(self.total_ead)
            || !finite_nonnegative(self.required_capital)
            || !finite_nonnegative(self.capital_ratio_requirement)
            || self.capital_ratio_requirement > 1.0
            || !finite_nonnegative(self.cva_rwa)
            || !finite_nonnegative(self.market_rwa)
        {
            return Err("invalid capital quote snapshot fields");
        }
        for matrix in &self.quote_hessians {
            for (i, row) in matrix.iter().enumerate() {
                for (j, &value) in row.iter().enumerate() {
                    if !near(value, matrix[j][i]) {
                        return Err("nonsymmetric quote Hessian");
                    }
                }
            }
        }
        if !near(self.alpha, self.profile.alpha())
            || !near(self.cva_rwa, 12.5 * (self.k_ba_cva + self.k_sa_cva))
            || !near(self.total_rwa, self.k_ccr + self.cva_rwa + self.market_rwa)
            || !near(
                self.leverage_exposure,
                self.total_ead + self.market_rwa / 12.5,
            )
            || (self.required_capital == 0.0 && self.kva != 0.0)
            || !near(
                self.netting_sets.iter().map(|s| s.replacement_cost).sum(),
                self.total_rc,
            )
            || !near(
                self.netting_sets.iter().map(|s| s.pfe).sum(),
                self.total_pfe,
            )
            || !near(
                self.netting_sets.iter().map(|s| s.ccr_rwa).sum(),
                self.k_ccr,
            )
            || !near(
                self.netting_sets.iter().map(|set| set.ead).sum(),
                self.total_ead,
            )
            || !near(
                self.netting_sets.iter().map(|set| set.cva).sum(),
                self.k_ba_cva,
            )
            || !near(
                self.required_capital,
                self.total_rwa * self.capital_ratio_requirement,
            )
        {
            return Err("invalid capital total identity");
        }
        if !self.netting_sets.is_empty() {
            let set_frtb: f64 = self.netting_sets.iter().map(|set| set.frtb).sum();
            let set_kva: f64 = self.netting_sets.iter().map(|set| set.kva).sum();
            if !near(set_frtb * 12.5, self.market_rwa) || !near(set_kva, self.kva) {
                return Err("invalid capital total identity");
            }
        }
        for (i, set) in self.netting_sets.iter().enumerate() {
            if set.netting_set_id.trim().is_empty()
                || self.netting_sets[..i]
                    .iter()
                    .any(|other| other.netting_set_id == set.netting_set_id)
                || !near(set.pfe, set.multiplier * set.addon_aggregate)
                || !finite_nonnegative(set.replacement_cost)
                || !finite_nonnegative(set.addon_aggregate)
                || !(self.profile.pfe_floor()..=1.0).contains(&set.multiplier)
                || !finite_nonnegative(set.pfe)
                || !finite_nonnegative(set.ead)
                || !finite_nonnegative(set.ccr_rwa)
                || !finite_nonnegative(set.cva)
                || !finite_nonnegative(set.frtb)
                || !finite_nonnegative(set.kva)
                || !near(set.ead, self.alpha * (set.replacement_cost + set.pfe))
            {
                return Err("invalid capital netting-set identity");
            }
        }
        // The objective includes a nonnegative execution cost. A detached
        // snapshot only retains the capital part and the objective enclosure.
        if self
            .interval_proof
            .hi()
            .is_none_or(|hi| hi < self.required_capital)
        {
            return Err("capital quote interval is uncertified");
        }
        Ok(())
    }

    pub fn quote_key_bits(&self) -> Vec<u64> {
        self.quote_values
            .iter()
            .map(|x| ql_portfolio::canonical_f64_bits(*x))
            .collect()
    }
}

impl CapitalQuoteFrameV15 {
    pub fn validate(&self) -> Result<(), CapitalQuoteSnapshotError> {
        self.snapshot.validate()
    }
}

pub type CapitalQuoteSnapshotError = &'static str;
pub use self::{
    CapitalNettingSetSnapshotV15 as CapitalNettingSetSnapshot,
    CapitalQuoteFrameV15 as CapitalQuoteFrame,
    CapitalQuoteSnapshotBuildV15 as CapitalQuoteSnapshotBuild,
    CapitalQuoteSnapshotV15 as CapitalQuoteSnapshot,
};
