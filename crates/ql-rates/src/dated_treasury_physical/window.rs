//! Adapted multi-notice physical Treasury forward delivery under a common GSR numeraire.

use super::rollback::{ExactSum, ExpRow, StageSpec, loading_to_key, solve_adapted_window};
use super::{TreasuryPhysicalError, TreasuryPhysicalQuote, abs, finite, of, outward, validate};
use crate::{DatedGsrModel, TreasuryQualityError};
use ql_ad::ScaledJetCoeff as Wide;
use ql_curves::{CashflowDiscount, YieldTermStructure};
use ql_instruments::DatedTreasuryFuture;
use ql_math::gaussian_envelope::GaussianEnvelopeOptions;
use ql_time::{Date, DayCounter};
use std::collections::BTreeMap;

/// A single legal physical delivery opportunity in an adapted multi-notice window.
///
/// At `intention_date` ($\theta_j$) the short irrevocably elects opportunity $j$ or defers to
/// $\theta_{j+1}$. Once elected, at `issue_election_date` ($q_j \ge \theta_j$) the short nominates
/// the best eligible issue for physical settlement on `delivery_date` ($D_j \ge q_j$). The final
/// opportunity in a window is compulsory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreasuryDeliveryOpportunity {
    pub intention_date: Date,
    pub issue_election_date: Date,
    pub delivery_date: Date,
}

impl TreasuryDeliveryOpportunity {
    pub const fn new(intention_date: Date, issue_election_date: Date, delivery_date: Date) -> Self {
        Self {
            intention_date,
            issue_election_date,
            delivery_date,
        }
    }

    pub const fn same_day(intention_date: Date, delivery_date: Date) -> Self {
        Self {
            intention_date,
            issue_election_date: intention_date,
            delivery_date,
        }
    }
}

/// Certified valuation of an adapted multi-notice physical Treasury forward.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreasuryDeliveryWindowValue {
    /// Present value on `contract_face` in currency at `reference_date`.
    pub seller_npv: f64,
    /// Present value per 100 contract face in currency points at `reference_date`.
    pub seller_npv_100: f64,
    /// Certified absolute error bound on `seller_npv` in whole-contract currency.
    pub npv_error_bound: f64,
    /// Certified absolute error bound on `seller_npv_100` in points per 100.
    pub npv_100_error_bound: f64,
    /// Total cell / point evaluations used across inner and outer rollback.
    pub intervals: usize,
}

#[derive(Clone, Debug)]
struct PreparedFlow {
    pv_100: Wide,
    h_q: f64,
    /// Signed $Q^{T^*}$ loading at $\theta_r$ for each $r \in 0..=j$.
    h_at_theta: Vec<f64>,
}

#[derive(Clone, Debug)]
struct PreparedIssue {
    bond_id: u32,
    cf: f64,
    ai_100: f64,
    p0_delivery: f64,
    h_q_delivery: f64,
    /// Signed $Q^{T^*}$ loading of $P(\theta_r, D_j) / P(\theta_r, T^*)$ for each $r \in 0..=j$.
    h_delivery_at_theta: Vec<f64>,
    flows: Vec<PreparedFlow>,
}

#[derive(Clone, Debug)]
struct PreparedOpportunity {
    p0_delivery: f64,
    y_theta_pos: bool,
    rho_in: f64,
    s_in: f64,
    rho_next: f64,
    s_next: f64,
    issues: Vec<PreparedIssue>,
}

/// Pre-validated physical Treasury forward basket over an adapted multi-notice schedule.
#[derive(Clone, Debug)]
pub struct PreparedTreasuryDeliveryWindow {
    reference_date: Date,
    contract_face: f64,
    numeraire_time: f64,
    all_deterministic: bool,
    opportunities: Vec<TreasuryDeliveryOpportunity>,
    stages: Vec<PreparedOpportunity>,
}

impl PreparedTreasuryDeliveryWindow {
    /// Prepare an adapted physical delivery window using `model.forward_measure_time()`
    /// (extended to $\max_j t(D_j)$ if the model horizon is shorter than the last delivery).
    pub fn new<C: YieldTermStructure<f64> + ?Sized>(
        contract: &DatedTreasuryFuture,
        model: &DatedGsrModel,
        common_curve: &C,
        curve_clock: &DayCounter,
        opportunities: &[TreasuryDeliveryOpportunity],
    ) -> std::result::Result<Self, TreasuryQualityError> {
        let max_d_time = max_delivery_time(model, opportunities)?;
        let t_star = model.forward_measure_time().max(max_d_time);
        Self::build(
            contract,
            model,
            common_curve,
            curve_clock,
            opportunities,
            t_star,
        )
    }

    /// Prepare an adapted physical delivery window with an explicit terminal numeraire horizon
    /// $T^* \ge \max_j t(D_j)$ (`N(t) = P(t, T^*)`).
    pub fn with_numeraire_time<C: YieldTermStructure<f64> + ?Sized>(
        contract: &DatedTreasuryFuture,
        model: &DatedGsrModel,
        common_curve: &C,
        curve_clock: &DayCounter,
        opportunities: &[TreasuryDeliveryOpportunity],
        numeraire_time: f64,
    ) -> std::result::Result<Self, TreasuryQualityError> {
        let max_d_time = max_delivery_time(model, opportunities)?;
        if !numeraire_time.is_finite() || numeraire_time <= 0.0 || numeraire_time < max_d_time {
            return Err(TreasuryQualityError::InvalidDates);
        }
        Self::build(
            contract,
            model,
            common_curve,
            curve_clock,
            opportunities,
            numeraire_time,
        )
    }

    fn build<C: YieldTermStructure<f64> + ?Sized>(
        contract: &DatedTreasuryFuture,
        model: &DatedGsrModel,
        common_curve: &C,
        curve_clock: &DayCounter,
        opportunities: &[TreasuryDeliveryOpportunity],
        t_star: f64,
    ) -> std::result::Result<Self, TreasuryQualityError> {
        let as_of = model.reference_date();
        let dfs = CashflowDiscount::new(common_curve, curve_clock, as_of)?;
        let rebound = if model.forward_measure_time() == t_star {
            model.clone()
        } else {
            model.with_forward_measure_time(t_star)?
        };

        let m = opportunities.len();
        let mut t_theta = Vec::with_capacity(m);
        let mut t_q = Vec::with_capacity(m);
        let mut t_d = Vec::with_capacity(m);
        let mut p0_theta = Vec::with_capacity(m);
        let mut p0_q = Vec::with_capacity(m);
        let mut p0_d = Vec::with_capacity(m);

        for (j, opp) in opportunities.iter().enumerate() {
            if opp.intention_date < as_of
                || opp.issue_election_date < opp.intention_date
                || opp.delivery_date < opp.issue_election_date
                || (j > 0 && opportunities[j - 1].intention_date >= opp.intention_date)
            {
                return Err(TreasuryQualityError::InvalidDates);
            }
            let th = rebound.time_from_reference(opp.intention_date)?;
            let q = rebound.time_from_reference(opp.issue_election_date)?;
            let d = rebound.time_from_reference(opp.delivery_date)?;
            let p_th = dfs.at(opp.intention_date)?;
            let p_q = dfs.at(opp.issue_election_date)?;
            let p_d = dfs.at(opp.delivery_date)?;

            if q < th
                || d < q
                || (q == th && opp.issue_election_date != opp.intention_date && p_q != p_th)
                || (d == q && opp.delivery_date != opp.issue_election_date && p_d != p_q)
                || (j > 0
                    && (th < t_theta[j - 1] || (th == t_theta[j - 1] && p_th != p0_theta[j - 1])))
            {
                return Err(TreasuryQualityError::Numerical);
            }
            t_theta.push(th);
            t_q.push(q);
            t_d.push(d);
            p0_theta.push(p_th);
            p0_q.push(p_q);
            p0_d.push(p_d);
        }

        let max_q_time = t_q.iter().copied().fold(0.0, f64::max);
        let (unit_model, vol_scale) = normalized_vol_model(&rebound, max_q_time)?;
        let sd_theta: Vec<Wide> = t_theta
            .iter()
            .map(|&t| state_sd(&unit_model, vol_scale, t))
            .collect::<std::result::Result<_, _>>()?;
        let sd_q: Vec<Wide> = t_q
            .iter()
            .map(|&t| state_sd(&unit_model, vol_scale, t))
            .collect::<std::result::Result<_, _>>()?;

        let all_deterministic = sd_theta.iter().chain(&sd_q).all(|s| s.is_zero());
        let mut stages = Vec::with_capacity(m);

        for j in 0..m {
            let opp = opportunities[j];
            let eligible: Vec<_> = contract
                .deliverables()
                .iter()
                .filter(|b| b.delivery_dates.binary_search(&opp.delivery_date).is_ok())
                .collect();
            if eligible.is_empty() {
                return Err(TreasuryQualityError::NoEligibleIssues);
            }

            let (rho_in, s_in) = exact_transition(&unit_model, t_theta[j], t_q[j])?;
            let (rho_next, s_next) = if j + 1 < m {
                exact_transition(&unit_model, t_theta[j], t_theta[j + 1])?
            } else {
                (1.0, 0.0)
            };

            let h_q_delivery = signed_loading(&unit_model, sd_q[j], t_q[j], t_d[j], t_star)?;
            let mut h_delivery_at_theta = Vec::with_capacity(j + 1);
            for r in 0..=j {
                h_delivery_at_theta.push(signed_loading(
                    &unit_model,
                    sd_theta[r],
                    t_theta[r],
                    t_d[j],
                    t_star,
                )?);
            }

            let mut issues = Vec::with_capacity(eligible.len());
            for issue in eligible {
                let face = issue.bond.outstanding_face(opp.delivery_date)?;
                let cf = issue.conversion_factor;
                let ai_100 = issue.bond.accrued_per_100(opp.delivery_date)?;
                if !ai_100.is_finite() || !cf.is_finite() || cf <= 0.0 {
                    return Err(TreasuryQualityError::Numerical);
                }

                let mut flows = Vec::new();
                for cash in issue.bond.entitled_cashflows(opp.delivery_date)? {
                    if cash.amount < 0.0 {
                        return Err(TreasuryQualityError::InvalidCash);
                    }
                    if cash.amount == 0.0 {
                        continue;
                    }
                    let tu = rebound.time_from_reference(cash.payment_date)?;
                    let pu = dfs.at(cash.payment_date)?;
                    if tu < t_d[j]
                        || (tu == t_d[j] && cash.payment_date != opp.delivery_date && pu != p0_d[j])
                    {
                        return Err(TreasuryQualityError::Numerical);
                    }
                    let pv_100 = of(cash.amount) / face * 100.0 * pu;
                    let pv_f = pv_100.to_f64();
                    if !pv_f.is_finite() || pv_f <= 0.0 {
                        return Err(TreasuryQualityError::Numerical);
                    }
                    let h_q = signed_loading(&unit_model, sd_q[j], t_q[j], tu, t_star)?;
                    let mut h_at_theta = Vec::with_capacity(j + 1);
                    for r in 0..=j {
                        h_at_theta.push(signed_loading(
                            &unit_model,
                            sd_theta[r],
                            t_theta[r],
                            tu,
                            t_star,
                        )?);
                    }
                    flows.push(PreparedFlow {
                        pv_100,
                        h_q,
                        h_at_theta,
                    });
                }
                if flows.is_empty() {
                    return Err(TreasuryQualityError::InvalidCash);
                }
                issues.push(PreparedIssue {
                    bond_id: issue.bond_id,
                    cf,
                    ai_100,
                    p0_delivery: p0_d[j],
                    h_q_delivery,
                    h_delivery_at_theta: h_delivery_at_theta.clone(),
                    flows,
                });
            }

            stages.push(PreparedOpportunity {
                p0_delivery: p0_d[j],
                y_theta_pos: !sd_theta[j].is_zero(),
                rho_in,
                s_in,
                rho_next,
                s_next,
                issues,
            });
        }

        Ok(Self {
            reference_date: as_of,
            contract_face: contract.contract_face(),
            numeraire_time: t_star,
            all_deterministic,
            opportunities: opportunities.to_vec(),
            stages,
        })
    }

    pub fn reference_date(&self) -> Date {
        self.reference_date
    }

    pub fn contract_face(&self) -> f64 {
        self.contract_face
    }

    pub fn numeraire_time(&self) -> f64 {
        self.numeraire_time
    }

    pub fn opportunities(&self) -> &[TreasuryDeliveryOpportunity] {
        &self.opportunities
    }

    pub fn eligible_bond_ids(&self, opportunity_index: usize) -> Option<Vec<u32>> {
        self.stages
            .get(opportunity_index)
            .map(|s| s.issues.iter().map(|i| i.bond_id).collect())
    }

    fn evaluate_100(
        &self,
        strike_100: f64,
        options: GaussianEnvelopeOptions,
    ) -> std::result::Result<(Wide, Wide, usize), TreasuryPhysicalError> {
        validate(options)?;
        if !strike_100.is_finite() {
            return Err(TreasuryPhysicalError::Terms);
        }

        if self.all_deterministic {
            return self.evaluate_deterministic_100(strike_100, options.abs_tolerance);
        }

        let specs = self.build_stage_specs(strike_100)?;
        solve_adapted_window(&specs, options)
    }

    fn evaluate_deterministic_100(
        &self,
        strike_100: f64,
        abs_tolerance: f64,
    ) -> std::result::Result<(Wide, Wide, usize), TreasuryPhysicalError> {
        let mut u_next: Option<ExactSum> = None;
        for st in self.stages.iter().rev() {
            let mut b_best: Option<ExactSum> = None;
            for iss in &st.issues {
                let mut sum = ExactSum::default();
                push_invoice_limbs(&mut sum, strike_100, iss.cf, iss.ai_100, iss.p0_delivery)?;
                for f in &iss.flows {
                    sum.add_wide(-of(f.pv_100.hi).scale_exp2(f.pv_100.exp2));
                    sum.add_wide(-of(f.pv_100.lo).scale_exp2(f.pv_100.exp2));
                }
                if b_best.as_ref().is_none_or(|cur| sum.gt(cur)) {
                    b_best = Some(sum);
                }
            }
            let b = b_best.unwrap();
            u_next = Some(match u_next {
                None => b,
                Some(c) => {
                    if b.gt(&c) {
                        b
                    } else {
                        c
                    }
                }
            });
        }
        let (mid, rad) = u_next.unwrap().to_wide_with_rad();
        if outward(rad, true)? > abs_tolerance {
            return Err(TreasuryPhysicalError::Numerical);
        }
        Ok((mid, rad, 1))
    }

    fn build_stage_specs(
        &self,
        strike_100: f64,
    ) -> std::result::Result<Vec<StageSpec>, TreasuryPhysicalError> {
        let m = self.stages.len();
        let mut out = Vec::with_capacity(m);

        for j in 0..m {
            let st = &self.stages[j];
            let mut rows_q = Vec::with_capacity(st.issues.len());
            let mut pos_q_map: BTreeMap<i64, ExactSum> = BTreeMap::new();
            let mut rows_theta = Vec::with_capacity(st.issues.len());

            for iss in &st.issues {
                push_positive_invoice_upper(
                    pos_q_map
                        .entry(loading_to_key(iss.h_q_delivery))
                        .or_default(),
                    strike_100,
                    iss.cf,
                    iss.ai_100,
                    iss.p0_delivery,
                )?;
                let rq = build_issue_row_at_q(iss, strike_100)?;
                rows_q.push(rq);
                rows_theta.push(build_issue_row_at_theta(iss, strike_100, j)?);
            }

            let mut reach_rows = Vec::new();
            let mut pos_th_map: BTreeMap<i64, ExactSum> = BTreeMap::new();
            for st_k in &self.stages[j..m] {
                for iss in &st_k.issues {
                    push_positive_invoice_upper(
                        pos_th_map
                            .entry(loading_to_key(iss.h_delivery_at_theta[j]))
                            .or_default(),
                        strike_100,
                        iss.cf,
                        iss.ai_100,
                        iss.p0_delivery,
                    )?;
                    let rk = build_issue_row_at_theta(iss, strike_100, j)?;
                    reach_rows.push(rk);
                }
            }

            out.push(StageSpec {
                y_theta_pos: st.y_theta_pos,
                rho_in: st.rho_in,
                s_in: st.s_in,
                rho_next: st.rho_next,
                s_next: st.s_next,
                rows_q,
                rows_theta,
                reachable_theta_rows: reach_rows,
                pos_theta_row: ExpRow::from_grouped(pos_th_map)?,
                pos_q_row: ExpRow::from_grouped(pos_q_map)?,
            });
        }
        Ok(out)
    }

    /// Price the seller's adapted physical forward value at fixed clean quote `strike_100`
    /// (in points per 100 before conversion factors).
    ///
    /// `options.abs_tolerance` bounds `seller_npv_100` (present value points per 100 contract face);
    /// whole-contract `seller_npv` scales by `contract_face / 100.0`.
    pub fn value(
        &self,
        strike_100: f64,
        options: GaussianEnvelopeOptions,
    ) -> std::result::Result<TreasuryDeliveryWindowValue, TreasuryPhysicalError> {
        let (mid_100, rad_100, intervals) = self.evaluate_100(strike_100, options)?;
        let seller_npv_100 = finite(mid_100)?;
        let err_100 = outward(rad_100 + abs(mid_100 - of(seller_npv_100)), true)?;

        let lot = of(self.contract_face) / 100.0;
        let mid_lot = mid_100 * lot;
        let seller_npv = finite(mid_lot)?;
        let err_lot = outward(rad_100 * lot + abs(mid_lot - of(seller_npv)), true)?;

        Ok(TreasuryDeliveryWindowValue {
            seller_npv,
            seller_npv_100: if seller_npv_100 == 0.0 {
                0.0
            } else {
                seller_npv_100
            },
            npv_error_bound: err_lot,
            npv_100_error_bound: err_100,
            intervals,
        })
    }

    /// Solve for the fair fixed clean physical invoice quote `K` (`seller_npv == 0`).
    ///
    /// Brackets the monotone, convex nominal currency PV by verified opposite-sign cash enclosures
    /// and refines to quote-point accuracy `options.abs_tolerance` within total budget
    /// `options.max_intervals`.
    pub fn fair_quote(
        &self,
        options: GaussianEnvelopeOptions,
    ) -> std::result::Result<TreasuryPhysicalQuote, TreasuryPhysicalError> {
        validate(options)?;

        // Static fixed-(j, i) par quote upper bound and certified global upper slope bound S_sum.
        let mut static_min = f64::INFINITY;
        let mut s_sum = Wide::ZERO;
        let mut min_cf_p0 = f64::INFINITY;
        for st in &self.stages {
            let mut max_cf_j = 0.0f64;
            for iss in &st.issues {
                max_cf_j = max_cf_j.max(iss.cf);
                min_cf_p0 = min_cf_p0.min(iss.cf * st.p0_delivery);
                let mut cash_pv = Wide::ZERO;
                for f in &iss.flows {
                    cash_pv = cash_pv + f.pv_100;
                }
                let par_ij = finite((cash_pv / st.p0_delivery - of(iss.ai_100)) / iss.cf)?;
                static_min = static_min.min(par_ij);
            }
            s_sum = s_sum + of(max_cf_j) * st.p0_delivery;
        }
        let s_upper = outward(s_sum * (1.0 + 16.0 * f64::EPSILON), true)?;
        if !static_min.is_finite() || !s_upper.is_finite() || s_upper <= 0.0 || min_cf_p0 <= 0.0 {
            return Err(TreasuryPhysicalError::Numerical);
        }

        let mut k_lo = f64::NEG_INFINITY;
        let mut k_hi = f64::INFINITY;
        // Track best verified bracket endpoints with their certified cash upper bounds (for convexity).
        let mut left_pt: Option<(f64, f64, f64)> = None; // (k, v_lo, v_hi <= 0)
        let mut right_pt: Option<(f64, f64, f64)> = None; // (k, v_lo >= 0, v_hi)

        let mut k = static_min;
        let mut down_step = (static_min.abs() * 0.01).max(1.0);
        let mut up_step = (static_min.abs() * 0.01).max(1.0);
        let mut intervals = 0usize;
        let mut evaluations = 0usize;
        let mut probe = 0usize;
        let mut refinement = 1.0f64;
        let mut secant_count = 0usize;
        let mut same_right_streak = 0u32;
        let mut same_left_streak = 0u32;

        while intervals < options.max_intervals {
            let floor_cash = (options.abs_tolerance * min_cf_p0 * 0.125).max(f64::from_bits(1));
            let span = if k_lo.is_finite() && k_hi.is_finite() {
                (k_hi - k_lo).max(0.0)
            } else {
                static_min.abs().max(1.0)
            };
            let coarse_cash = (span * min_cf_p0 * 0.02).min(f64::MAX) * refinement;
            let eps_cash = floor_cash.max(coarse_cash);

            let (mid_w, rad_w, used) = self.evaluate_100(
                k,
                GaussianEnvelopeOptions {
                    abs_tolerance: eps_cash,
                    max_intervals: options.max_intervals - intervals,
                },
            )?;
            intervals = intervals
                .checked_add(used.max(1))
                .ok_or(TreasuryPhysicalError::WorkLimit)?;
            evaluations += 1;

            let v_lo_w = mid_w - rad_w;
            let v_hi_w = mid_w + rad_w;
            let v_lo = outward(v_lo_w, false)?;
            let v_hi = outward(v_hi_w, true)?;

            if v_hi_w.hi <= 0.0 {
                // Certified V(k) <= 0 => k <= K*, plus global upper-slope bound K* >= k + (-v_hi)/s_upper!
                let bumped = outward(of(k) + (-v_hi_w) / s_upper, false)?;
                k_lo = k_lo.max(k).max(bumped);
                if left_pt.is_none_or(|(pk, _, _)| k >= pk) {
                    left_pt = Some((k, v_lo, v_hi));
                }
                same_left_streak += 1;
                same_right_streak = 0;
            }
            if v_lo_w.hi >= 0.0 {
                // Certified V(k) >= 0 => K* <= k, plus global upper-slope bound K* <= k - v_lo/s_upper!
                let bumped = outward(of(k) - v_lo_w / s_upper, true)?;
                k_hi = k_hi.min(k).min(bumped);
                if right_pt.is_none_or(|(pk, _, _)| k <= pk) {
                    right_pt = Some((k, v_lo, v_hi));
                }
                same_right_streak += 1;
                same_left_streak = 0;
            }

            // Certified convexity lower bound when both sides are verified:
            // V(K) is convex on [ka, kb] with V(ka) <= va_hi <= 0 < vb_lo <= V(kb) <= vb_hi.
            if let (Some((ka, _, va_hi)), Some((kb, _, vb_hi))) = (left_pt, right_pt)
                && ka < kb
                && va_hi < 0.0
                && vb_hi > 0.0
            {
                let num = of(-va_hi) * (of(kb) - of(ka));
                let den = of(vb_hi) - of(va_hi);
                if den.hi > 0.0 {
                    let conv_lo = outward(of(ka) + num / den, false)?;
                    if conv_lo <= k_hi {
                        k_lo = k_lo.max(conv_lo);
                    }
                }
            }

            if k_hi < k_lo {
                return Err(TreasuryPhysicalError::Numerical);
            }

            if k_lo.is_finite() && k_hi.is_finite() {
                let next = k_lo.midpoint(k_hi);
                let d1 = of(next) - of(k_lo);
                let d2 = of(k_hi) - of(next);
                let e = outward(if (d1 - d2).hi > 0.0 { d1 } else { d2 }, true)?;
                if e <= options.abs_tolerance {
                    return Ok(TreasuryPhysicalQuote {
                        quote_100: if next == 0.0 { 0.0 } else { next },
                        error_bound: e,
                        evaluations,
                        intervals,
                    });
                }

                let ambiguous = v_lo_w.hi <= 0.0 && v_hi_w.hi >= 0.0;
                if ambiguous && e > 4.0 * options.abs_tolerance {
                    // Secant landed very close to the root while one side of [k_lo, k_hi] is still wide:
                    // tighten cash tolerance and probe toward whichever bracket endpoint is farther!
                    refinement = (refinement * 0.125).max(1e-4);
                    let width_est =
                        ((v_hi - v_lo).abs() / min_cf_p0).max(options.abs_tolerance * 0.875);
                    let candidate = if (k_hi - k) >= (k - k_lo) {
                        k + width_est.min(0.5 * (k_hi - k))
                    } else {
                        k - width_est.min(0.5 * (k - k_lo))
                    };
                    if k_lo < candidate && candidate < k_hi && candidate != k {
                        k = candidate;
                        continue;
                    }
                }
                let stalled = next == k || (ambiguous && e <= 4.0 * options.abs_tolerance);
                if stalled {
                    let side = if probe % 2 == 0 { k_hi } else { k_lo };
                    let offset = (side - next).abs().min(options.abs_tolerance * 0.875);
                    let candidate = next + offset.copysign(side - next);
                    probe += 1;
                    if probe.is_multiple_of(2) {
                        refinement *= 0.25;
                    }
                    if candidate == k
                        || candidate == next
                        || !(k_lo < candidate && candidate < k_hi)
                    {
                        if k_lo.next_up() >= k_hi {
                            return Err(TreasuryPhysicalError::Numerical);
                        }
                        k = if side == k_lo {
                            k_lo.midpoint(next)
                        } else {
                            k_hi.midpoint(next)
                        };
                    } else {
                        k = candidate;
                    }
                    continue;
                }

                probe = 0;
                // Safeguarded Illinois secant inside [k_lo, k_hi], alternating with bisection every 4 steps.
                secant_count += 1;
                if secant_count % 4 != 0
                    && let (Some((ka, va_lo, va_hi)), Some((kb, vb_lo, vb_hi))) =
                        (left_pt, right_pt)
                    && ka < kb
                {
                    let mut fa = 0.5 * (va_lo + va_hi);
                    let mut fb = 0.5 * (vb_lo + vb_hi);
                    if same_right_streak >= 2 {
                        fa *= 0.5f64.powi((same_right_streak - 1).min(8) as i32);
                    } else if same_left_streak >= 2 {
                        fb *= 0.5f64.powi((same_left_streak - 1).min(8) as i32);
                    }
                    if fa < 0.0 && fb > 0.0 {
                        let sec = ka + (kb - ka) * (-fa) / (fb - fa);
                        let margin = 0.02 * (k_hi - k_lo);
                        let clamped = sec.clamp(k_lo + margin, k_hi - margin);
                        if k_lo < clamped && clamped < k_hi && clamped != k {
                            k = clamped;
                            continue;
                        }
                    }
                }
                k = next;
                continue;
            }

            // Still searching for an initial verified opposite-sign bracket!
            if !k_lo.is_finite() && !k_hi.is_finite() {
                // Trial at k gave an enclosure straddling zero [v_lo < 0 < v_hi]!
                // Probe k - offset and k + offset with tighter cash tolerance to lock both signs!
                let offset = options.abs_tolerance * 0.875;
                refinement *= 0.25;
                k = if probe % 2 == 0 {
                    probe += 1;
                    (static_min - offset).min(static_min.next_down())
                } else {
                    probe += 1;
                    (static_min + offset).max(static_min.next_up())
                };
            } else if !k_lo.is_finite() {
                // Have k_hi (V >= 0), need k_lo (V <= 0): step downward!
                let est = if v_hi > 0.0 {
                    (2.0 * v_hi / min_cf_p0).max(options.abs_tolerance * 2.0)
                } else {
                    options.abs_tolerance * 2.0
                };
                let step = est.max(down_step);
                k = k_hi - step;
                down_step = step * 4.0;
            } else {
                // Have k_lo (V <= 0), need k_hi (V >= 0): step upward!
                let est = if v_lo < 0.0 {
                    (2.0 * (-v_lo) / min_cf_p0).max(options.abs_tolerance * 2.0)
                } else {
                    options.abs_tolerance * 2.0
                };
                let step = est.max(up_step);
                k = k_lo + step;
                up_step = step * 4.0;
            }
        }

        Err(TreasuryPhysicalError::WorkLimit)
    }
}

fn max_delivery_time(
    model: &DatedGsrModel,
    opportunities: &[TreasuryDeliveryOpportunity],
) -> std::result::Result<f64, TreasuryQualityError> {
    if opportunities.is_empty() {
        return Err(TreasuryQualityError::InvalidDates);
    }
    let as_of = model.reference_date();
    let mut max_d = 0.0f64;
    for opp in opportunities {
        if opp.intention_date < as_of
            || opp.issue_election_date < opp.intention_date
            || opp.delivery_date < opp.issue_election_date
        {
            return Err(TreasuryQualityError::InvalidDates);
        }
        max_d = max_d.max(model.time_from_reference(opp.delivery_date)?);
    }
    Ok(max_d)
}

fn normalized_vol_model(
    model: &DatedGsrModel,
    horizon: f64,
) -> std::result::Result<(DatedGsrModel, f64), TreasuryQualityError> {
    let starts = std::iter::once(0.0).chain(model.step_times().iter().copied());
    let max_sigma = starts
        .clone()
        .zip(model.volatilities())
        .take_while(|(t, _)| *t < horizon)
        .map(|(_, &s)| s)
        .fold(0.0, f64::max);
    if max_sigma == 0.0 {
        return Ok((model.clone(), 0.0));
    }
    let v_end = model.state_variance(horizon);
    if v_end.is_normal() {
        return Ok((model.clone(), 1.0));
    }
    let sigmas = starts
        .zip(model.volatilities())
        .map(|(start, &s)| if start < horizon { s / max_sigma } else { 0.0 })
        .collect();
    Ok((model.with_volatilities(sigmas)?, max_sigma))
}

fn state_sd(
    unit_model: &DatedGsrModel,
    vol_scale: f64,
    t: f64,
) -> std::result::Result<Wide, TreasuryQualityError> {
    if vol_scale == 0.0 || t <= 0.0 {
        return Ok(Wide::ZERO);
    }
    let v = unit_model.state_variance(t);
    if !v.is_finite() || v < 0.0 {
        return Err(TreasuryQualityError::Numerical);
    }
    if v == 0.0 {
        return Ok(Wide::ZERO);
    }
    Ok(of(v.sqrt()) * vol_scale)
}

fn exact_transition(
    unit_model: &DatedGsrModel,
    from: f64,
    to: f64,
) -> std::result::Result<(f64, f64), TreasuryQualityError> {
    if to <= from {
        return Ok((1.0, 0.0));
    }
    let y_to = unit_model.state_variance(to);
    if !y_to.is_finite() || y_to < 0.0 {
        return Err(TreasuryQualityError::Numerical);
    }
    if y_to == 0.0 {
        return Ok((0.0, 0.0));
    }
    let v_step = unit_model.conditional_variance(from, to);
    if !v_step.is_finite() || v_step < 0.0 {
        return Err(TreasuryQualityError::Numerical);
    }
    let y_from = if from <= 0.0 {
        0.0
    } else {
        unit_model.state_variance(from)
    };
    if v_step == 0.0 {
        // Zero innovation variance on [from, to]: standardized state is preserved identically!
        return Ok((if y_from > 0.0 { 1.0 } else { 0.0 }, 0.0));
    }
    let sd = (v_step / y_to).sqrt().min(1.0);
    let rho = if y_from <= 0.0 {
        0.0
    } else {
        let dec = unit_model.mean_reversion_decay(from, to);
        if !dec.is_finite() || dec <= 0.0 {
            return Err(TreasuryQualityError::Numerical);
        }
        (dec * (y_from / y_to).sqrt()).min(1.0)
    };
    if !rho.is_finite() || !sd.is_finite() {
        return Err(TreasuryQualityError::Numerical);
    }
    Ok((rho, sd))
}

/// Computes signed loading $(G(t, u) - G(t, T^*)) \sqrt{y(t)}$ without subtraction cancellation.
fn signed_loading(
    unit_model: &DatedGsrModel,
    sd_t: Wide,
    t: f64,
    u: f64,
    t_star: f64,
) -> std::result::Result<f64, TreasuryQualityError> {
    if sd_t.is_zero() || u == t_star {
        return Ok(0.0);
    }
    let (lo, hi, sign) = if u > t_star {
        (t_star, u, 1.0)
    } else {
        (u, t_star, -1.0)
    };
    let decay = if lo <= t {
        1.0
    } else {
        unit_model.mean_reversion_decay(t, lo)
    };
    let after = unit_model.g_factor(lo, hi);
    if !decay.is_finite() || decay <= 0.0 || !after.is_finite() || after <= 0.0 {
        return Err(TreasuryQualityError::Numerical);
    }
    let hw = of(sign * decay) * after * sd_t;
    let h = hw.to_f64();
    if !h.is_finite() || (h == 0.0 && !hw.is_zero()) {
        return Err(TreasuryQualityError::Numerical);
    }
    Ok(h)
}

fn push_positive_invoice_upper(
    sum: &mut ExactSum,
    strike_100: f64,
    cf: f64,
    ai_100: f64,
    p0_delivery: f64,
) -> std::result::Result<(), TreasuryPhysicalError> {
    let mut inv = ExactSum::default();
    push_invoice_limbs(&mut inv, strike_100, cf, ai_100, p0_delivery)?;
    let (mid, rad) = inv.to_wide_with_rad();
    let upper = mid + rad;
    if upper.hi > 0.0 {
        sum.add_wide(upper);
    }
    Ok(())
}

fn push_invoice_limbs(
    sum: &mut ExactSum,
    strike_100: f64,
    cf: f64,
    ai_100: f64,
    p0_delivery: f64,
) -> std::result::Result<(), TreasuryPhysicalError> {
    // Keep clean strike K * CF separate from accrued AI before discounting so neither leg rounds
    // away a tiny opposite-sign residual!
    let clean = of(strike_100) * cf;
    let clean_hi = finite(clean)?;
    let clean_rem = clean - of(clean_hi);
    let clean_lo = finite(clean_rem)?;
    let disc = of(p0_delivery);
    for limb in [
        of(clean_hi) * disc,
        of(clean_lo) * disc,
        (clean_rem - of(clean_lo)) * disc,
        of(ai_100) * disc,
    ] {
        sum.add_wide(of(limb.hi).scale_exp2(limb.exp2));
        sum.add_wide(of(limb.lo).scale_exp2(limb.exp2));
    }
    Ok(())
}

fn build_issue_row_at_q(
    iss: &PreparedIssue,
    strike_100: f64,
) -> std::result::Result<ExpRow, TreasuryPhysicalError> {
    let mut groups: BTreeMap<i64, ExactSum> = BTreeMap::new();
    push_invoice_limbs(
        groups.entry(loading_to_key(iss.h_q_delivery)).or_default(),
        strike_100,
        iss.cf,
        iss.ai_100,
        iss.p0_delivery,
    )?;
    for f in &iss.flows {
        let e = groups.entry(loading_to_key(f.h_q)).or_default();
        e.add_wide(-of(f.pv_100.hi).scale_exp2(f.pv_100.exp2));
        e.add_wide(-of(f.pv_100.lo).scale_exp2(f.pv_100.exp2));
    }
    ExpRow::from_grouped(groups)
}

fn build_issue_row_at_theta(
    iss: &PreparedIssue,
    strike_100: f64,
    theta_idx: usize,
) -> std::result::Result<ExpRow, TreasuryPhysicalError> {
    let mut groups: BTreeMap<i64, ExactSum> = BTreeMap::new();
    push_invoice_limbs(
        groups
            .entry(loading_to_key(iss.h_delivery_at_theta[theta_idx]))
            .or_default(),
        strike_100,
        iss.cf,
        iss.ai_100,
        iss.p0_delivery,
    )?;
    for f in &iss.flows {
        let e = groups
            .entry(loading_to_key(f.h_at_theta[theta_idx]))
            .or_default();
        e.add_wide(-of(f.pv_100.hi).scale_exp2(f.pv_100.exp2));
        e.add_wide(-of(f.pv_100.lo).scale_exp2(f.pv_100.exp2));
    }
    ExpRow::from_grouped(groups)
}
