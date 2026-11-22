//! Owned, installable SA-CCR/capital quote snapshots.

use crate::{MarketSnapshot, ScenarioKind};
use ql_ad::Real;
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
        report
            .validate()
            .map_err(|_| "invalid capital source report")?;
        if report.winning_rank.is_none()
            || !finite_nonnegative(report.frtb_drc_capital)
            || !finite_nonnegative(report.frtb_rrao_capital)
            || (report.required_capital == 0.0 && report.kva_charge != 0.0)
            || report
                .scalar_leaf_capital
                .is_none_or(|x| !near(x, report.required_capital))
            || report
                .objective_total
                .is_none_or(|objective| !report.interval_proof.contains(objective))
            || report.per_csa_capital.len() != report.netting_sets.len()
            || report
                .per_csa_capital
                .iter()
                .zip(&report.netting_sets)
                .any(|(capital, set)| {
                    !near(*capital, set.ccr_rwa * report.capital_ratio_requirement)
                })
            || !near(report.cva_rwa, report.ba_cva_capital * 12.5)
            || !near(
                report.market_rwa,
                (report.frtb_drc_capital + report.frtb_rrao_capital) * 12.5,
            )
            || !near(
                report.leverage_exposure,
                report.total_ead + report.frtb_drc_capital + report.frtb_rrao_capital,
            )
            || report.netting_sets.iter().any(|set| {
                !set.net_mtm_v.all_lanes_finite() || !set.net_collateral_c.all_lanes_finite()
            })
        {
            return Err("invalid capital source objective or totals");
        }
        let bases: Vec<f64> = report
            .netting_sets
            .iter()
            .enumerate()
            .map(|(i, set)| {
                set.ccr_rwa
                    + 12.5 * (report.per_csa_cva_capital[i] + report.per_csa_frtb_capital[i])
            })
            .collect();
        if bases.iter().any(|x| !finite_nonnegative(*x)) {
            return Err("invalid KVA attribution base");
        }
        let maximum = bases.iter().copied().fold(0.0, f64::max);
        let mut kva = vec![0.0; bases.len()];
        if maximum > 0.0 {
            let scaled: Vec<_> = bases.iter().map(|x| x / maximum).collect();
            let sum: f64 = scaled.iter().sum();
            let residual = scaled.iter().position(|x| *x == 1.0).unwrap();
            let mut remaining = report.kva_charge;
            for (i, weight) in scaled.into_iter().enumerate() {
                if i != residual {
                    kva[i] = (report.kva_charge * (weight / sum)).min(remaining);
                    remaining -= kva[i];
                }
            }
            kva[residual] = remaining;
        }
        let netting_sets = report
            .netting_sets
            .iter()
            .enumerate()
            .map(|(idx, set)| CapitalNettingSetSnapshotV15 {
                netting_set_id: set.netting_set_id.clone(),
                replacement_cost: set.replacement_cost.val(),
                addon_aggregate: set.addon_aggregate.val(),
                multiplier: set.multiplier.val(),
                pfe: set.pfe.val(),
                ead: set.ead.val(),
                ccr_rwa: set.ccr_rwa.val(),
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
        {
            return Err("invalid capital total identity");
        }
        let set_ead = self.netting_sets.iter().map(|set| set.ead).sum::<f64>();
        if !near(set_ead, self.total_ead)
            || !near(
                self.required_capital,
                self.total_rwa * self.capital_ratio_requirement,
            )
        {
            return Err("invalid capital total identity");
        }
        if !self.netting_sets.is_empty() {
            let set_cva: f64 = self.netting_sets.iter().map(|set| set.cva).sum();
            let set_frtb: f64 = self.netting_sets.iter().map(|set| set.frtb).sum();
            if !near(set_cva, self.k_ba_cva) || !near(set_frtb * 12.5, self.market_rwa) {
                return Err("invalid capital total identity");
            }
        }
        if !self.netting_sets.is_empty() {
            let set_kva: f64 = self.netting_sets.iter().map(|set| set.kva).sum();
            if !near(set_kva, self.kva) {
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
                || !finite_nonnegative(set.multiplier)
                || set.multiplier > 1.0 + 1e-12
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
        match self.interval_proof {
            CapitalCertifiedIntervalV15::Finite { lo, hi }
                if lo.is_finite() && hi.is_finite() && lo <= hi => {}
            _ => return Err("capital quote interval is uncertified"),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeskWorkstation;
    use ql_portfolio::CapitalMarginSearchStatusV15;
    use ql_xva::sa_ccr_capital_v15::SaCcrNettingSetReportV15;

    fn market() -> MarketSnapshot {
        MarketSnapshot {
            ref_date: Date::from_ymd(2024, 1, 1).expect("valid test date"),
            ois_quotes: [0.02, 0.021, 0.022],
            fwd_quotes: [0.025, 0.026, 0.027],
            inflation_quotes: vec![("CPI".to_owned(), 0.023)],
            heston_params: ql_models::HestonParams {
                v0: 0.04,
                kappa: 1.5,
                theta: 0.04,
                sigma_v: 0.3,
                rho: -0.7,
            },
            eq_spot: 100.0,
            eq_vol: 0.2,
        }
    }

    fn report() -> CapitalMarginReportV15 {
        let profile = RegulatoryProfileV15::BaselIII2023;
        let alpha = profile.alpha();
        let set_data = [("csa-a", 10.0, 5.0, 10.0), ("csa-b", 20.0, 10.0, 20.0)];
        let netting_sets = set_data
            .into_iter()
            .map(|(id, replacement_cost, pfe, ccr_rwa)| {
                let ead = alpha * (replacement_cost + pfe);
                SaCcrNettingSetReportV15 {
                    netting_set_id: id.to_owned(),
                    net_mtm_v: replacement_cost,
                    net_collateral_c: 0.0,
                    replacement_cost,
                    addon_aggregate: pfe,
                    multiplier: 1.0,
                    pfe,
                    ead,
                    ccr_rwa,
                    non_differentiable: false,
                }
            })
            .collect::<Vec<_>>();
        let total_rc = 30.0;
        let total_pfe = 15.0;
        let total_ead = alpha * (total_rc + total_pfe);
        let ccr_rwa = 30.0;
        let capital_ratio_requirement = 0.08;
        let ba_cva_capital = 3.0;
        let frtb_drc_capital = 4.0;
        let frtb_rrao_capital = 2.0;
        let cva_rwa = 12.5 * ba_cva_capital;
        let market_rwa = 12.5 * (frtb_drc_capital + frtb_rrao_capital);
        let required_capital = (ccr_rwa + cva_rwa + market_rwa) * capital_ratio_requirement;
        let kva_charge = 6.5;
        CapitalMarginReportV15 {
            status: CapitalMarginSearchStatusV15::GlobalGridOptimum,
            total_points: 1,
            priced_leaves: 1,
            pruned_points: 0,
            uncertified_nodes: 0,
            winning_rank: Some(0),
            winner_rank: Some(0),
            winning_decision: None,
            objective_total: Some(required_capital),
            scalar_leaf_capital: Some(required_capital),
            interval_proof: CapitalCertifiedIntervalV15::point(required_capital),
            per_csa_capital: vec![0.8, 1.6],
            per_csa_cva_capital: vec![1.0, 2.0],
            per_csa_frtb_capital: vec![2.0, 4.0],
            per_csa_lower_bounds: vec![
                CapitalCertifiedIntervalV15::point(0.8),
                CapitalCertifiedIntervalV15::point(1.6),
            ],
            parity_diff: 0.0,
            financial_bits_equal: true,
            netting_sets,
            total_rc,
            total_pfe,
            total_ead,
            ccr_rwa,
            ba_cva_capital,
            cva_rwa,
            frtb_drc_capital,
            frtb_rrao_capital,
            market_rwa,
            required_capital,
            kva_charge,
            profile,
            cap_status: (true, true, true),
            leverage_exposure: total_ead + frtb_drc_capital + frtb_rrao_capital,
            capital_ratio_requirement,
        }
    }

    fn snapshot(market_binding: MarketSnapshot, scenario: ScenarioKind) -> CapitalQuoteSnapshotV15 {
        let report = report();
        CapitalQuoteSnapshotV15::from_report(CapitalQuoteSnapshotBuildV15 {
            as_of: market_binding.ref_date,
            scenario,
            market_binding,
            report: &report,
            quote_ids: vec!["spot".to_owned()],
            quote_values: vec![100.0],
            quote_gradients: vec![vec![1.0]],
            quote_hessians: vec![vec![vec![0.0]]],
            spec_key: 17,
        })
        .expect("valid capital quote snapshot")
    }

    #[test]
    fn multi_csa_cva_frtb_and_kva_are_attributed_and_validate() {
        let snapshot = snapshot(market(), ScenarioKind::Normal);
        assert_eq!(snapshot.netting_sets.len(), 2);
        assert_eq!(
            snapshot
                .netting_sets
                .iter()
                .map(|set| set.cva)
                .collect::<Vec<_>>(),
            vec![1.0, 2.0]
        );
        assert_eq!(
            snapshot
                .netting_sets
                .iter()
                .map(|set| set.frtb)
                .collect::<Vec<_>>(),
            vec![2.0, 4.0]
        );
        assert!(near(
            snapshot.netting_sets.iter().map(|set| set.cva).sum(),
            snapshot.k_ba_cva
        ));
        assert!(near(
            snapshot
                .netting_sets
                .iter()
                .map(|set| set.frtb)
                .sum::<f64>()
                * 12.5,
            snapshot.market_rwa
        ));
        let set_kva: f64 = snapshot.netting_sets.iter().map(|set| set.kva).sum();
        assert!(near(set_kva, snapshot.kva));
        assert!(near(snapshot.netting_sets[0].kva, snapshot.kva / 3.0));
        assert!(near(snapshot.netting_sets[1].kva, snapshot.kva * 2.0 / 3.0));
        snapshot.validate().expect("pro-rata KVA identity");
    }

    #[test]
    fn capital_quote_cache_tracks_normal_ticks_and_stressed_scenario_identity() {
        let mut workstation = DeskWorkstation::new();
        let normal = snapshot(workstation.base_market.clone(), ScenarioKind::Normal);
        workstation
            .try_install_convertible_capital_quote_snapshot_v15(normal)
            .expect("install normal capital quote");
        assert!(
            workstation
                .convertible_capital_quote_snapshot_v15()
                .is_some()
        );

        workstation.step_tick();
        assert!(
            workstation
                .convertible_capital_quote_snapshot_v15()
                .is_none()
        );

        workstation.set_scenario(ScenarioKind::RatesPlus50Bp);
        let mut stressed_market = workstation.base_market.clone();
        stressed_market
            .ois_quotes
            .iter_mut()
            .for_each(|quote| *quote += 0.005);
        stressed_market
            .fwd_quotes
            .iter_mut()
            .for_each(|quote| *quote += 0.005);
        let stressed = snapshot(stressed_market, ScenarioKind::RatesPlus50Bp);
        workstation
            .try_install_convertible_capital_quote_snapshot_v15(stressed)
            .expect("install stressed capital quote");
        workstation.step_tick();
        assert!(
            workstation
                .convertible_capital_quote_snapshot_v15()
                .is_some()
        );

        workstation.set_scenario(ScenarioKind::EquityCrashMinus15Pct);
        assert!(
            workstation
                .convertible_capital_quote_snapshot_v15()
                .is_none()
        );
    }

    #[test]
    fn capital_quote_validation_rejects_corrupted_ead_and_uncertified_interval() {
        let valid = snapshot(market(), ScenarioKind::Normal);

        let mut corrupted_ead = valid.clone();
        corrupted_ead.netting_sets[0].ead += 1.0;
        assert_eq!(
            corrupted_ead.validate(),
            Err("invalid capital total identity")
        );

        for corrupt_cva in [true, false] {
            let mut corrupted = valid.clone();
            if corrupt_cva {
                corrupted.netting_sets[0].cva += 1.0;
            } else {
                corrupted.netting_sets[0].frtb += 1.0;
            }
            assert_eq!(corrupted.validate(), Err("invalid capital total identity"));
            for set in &mut corrupted.netting_sets {
                if corrupt_cva {
                    set.cva = f64::MAX;
                } else {
                    set.frtb = f64::MAX;
                }
            }
            assert_eq!(corrupted.validate(), Err("invalid capital total identity"));
        }

        let mut uncertified = valid;
        uncertified.interval_proof = CapitalCertifiedIntervalV15::Uncertified;
        assert_eq!(
            uncertified.validate(),
            Err("capital quote interval is uncertified")
        );
    }
}
