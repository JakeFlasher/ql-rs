//! Adapted multi-notice physical Treasury forward delivery under a common GSR numeraire.

use super::rollback::{ExactSum, ExpRow, StageSpec, loading_to_key, solve_adapted_window};
use super::{
    TreasuryPhysicalError, TreasuryPhysicalQuote, abs, finite, of, outward, quote_midpoint,
    validate,
};
use crate::dated_treasury_quality::interval_width;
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
    flows: Vec<PreparedFlow>,
}

#[derive(Clone, Debug)]
struct PreparedOpportunity {
    p0_delivery: f64,
    h_q_delivery: f64,
    h_delivery_at_theta: Vec<f64>,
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
    deterministic_choice: bool,
    cash_error: Wide,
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
        // Standardized shocks are independent of the numeraire. The
        // requested horizon enters the signed bond loadings directly.
        let m = opportunities.len();
        let mut t_theta = Vec::with_capacity(m);
        let mut t_q = Vec::with_capacity(m);
        let mut t_d = Vec::with_capacity(m);
        let mut p0_theta = Vec::with_capacity(m);
        let mut p0_d = Vec::with_capacity(m);

        for (j, opp) in opportunities.iter().enumerate() {
            let th = model.time_from_reference(opp.intention_date)?;
            let q = model.time_from_reference(opp.issue_election_date)?;
            let d = model.time_from_reference(opp.delivery_date)?;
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
            p0_d.push(p_d);
        }

        // The last delivery is compulsory. Condition its issue selection
        // directly on the preceding decision by the tower property.
        t_theta[m - 1] = t_q[m - 1];
        let widths = |times: &[f64]| {
            times
                .iter()
                .map(|&t| interval_width(model, 0., t))
                .collect::<std::result::Result<Vec<_>, _>>()
        };
        let sd_theta = widths(&t_theta)?;
        let sd_q = widths(&t_q)?;

        let mut cash_error = Wide::ZERO;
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

            // With a single issue the delayed nomination has no optionality.
            let (rho_in, s_in) = if eligible.len() == 1 {
                (1., 0.)
            } else {
                exact_transition(model, t_theta[j], t_q[j], sd_theta[j], sd_q[j])?
            };
            let (rho_next, s_next) = if j + 1 < m {
                exact_transition(
                    model,
                    t_theta[j],
                    t_theta[j + 1],
                    sd_theta[j],
                    sd_theta[j + 1],
                )?
            } else {
                (1.0, 0.0)
            };

            let h_q_delivery = signed_loading(model, sd_q[j], t_q[j], t_d[j], t_star)?;
            let mut h_delivery_at_theta = Vec::with_capacity(j + 1);
            for r in 0..=j {
                h_delivery_at_theta.push(signed_loading(
                    model,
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
                    let tu = model.time_from_reference(cash.payment_date)?;
                    let pu = dfs.at(cash.payment_date)?;
                    if tu < t_d[j]
                        || (tu == t_d[j] && cash.payment_date != opp.delivery_date && pu != p0_d[j])
                    {
                        return Err(TreasuryQualityError::Numerical);
                    }
                    let (pv_100, rad) = super::discounted_points(cash.amount, face, pu);
                    cash_error = cash_error + rad;
                    let pv_f = pv_100.to_f64();
                    if !pv_f.is_finite() || pv_f <= 0.0 {
                        return Err(TreasuryQualityError::Numerical);
                    }
                    let h_q = signed_loading(model, sd_q[j], t_q[j], tu, t_star)?;
                    let mut h_at_theta = Vec::with_capacity(j + 1);
                    for r in 0..=j {
                        h_at_theta.push(signed_loading(
                            model,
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
                    flows,
                });
            }

            stages.push(PreparedOpportunity {
                p0_delivery: p0_d[j],
                h_q_delivery,
                h_delivery_at_theta,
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
            deterministic_choice: (m == 1 && stages[0].issues.len() == 1)
                || stages.iter().all(|st| !st.y_theta_pos && st.s_in == 0.),
            cash_error: cash_error * (1. + 16. * f64::EPSILON),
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

        let budget = outward(of(options.abs_tolerance) - self.cash_error, false)?;
        if budget <= 0. {
            return Err(TreasuryPhysicalError::Numerical);
        }
        let (mid, rad, work) = if self.deterministic_choice {
            let mut best: Option<ExactSum> = None;
            for stage in self.stages.iter().rev() {
                for issue in &stage.issues {
                    let mut cash = stage.invoice(issue, strike_100);
                    for f in &issue.flows {
                        cash.add_wide(-f.pv_100);
                    }
                    if best.as_ref().is_none_or(|cur| cash.gt(cur)) {
                        best = Some(cash);
                    }
                }
            }
            let (mid, rad) = best.unwrap().to_wide_with_rad();
            if outward(rad, true)? > budget {
                return Err(TreasuryPhysicalError::Numerical);
            }
            (mid, rad, 1)
        } else {
            let specs = self.build_stage_specs(strike_100)?;
            solve_adapted_window(
                &specs,
                GaussianEnvelopeOptions {
                    abs_tolerance: budget,
                    ..options
                },
            )?
        };
        Ok((mid, rad + self.cash_error, work))
    }

    fn build_stage_specs(
        &self,
        strike_100: f64,
    ) -> std::result::Result<Vec<StageSpec>, TreasuryPhysicalError> {
        let m = self.stages.len();
        let mut out = Vec::with_capacity(m);

        for j in 0..m {
            let st = &self.stages[j];
            let mut rows_q = Vec::new();
            let mut pos_q_map = BTreeMap::new();
            if st.s_in > 0. {
                for iss in &st.issues {
                    rows_q.push(st.row(iss, strike_100, None, &mut pos_q_map)?);
                }
            }
            let mut reach_rows = Vec::new();
            let mut pos_th_map = BTreeMap::new();
            for reachable in &self.stages[j..] {
                for iss in &reachable.issues {
                    reach_rows.push(reachable.row(iss, strike_100, Some(j), &mut pos_th_map)?);
                }
            }

            out.push(StageSpec {
                y_theta_pos: st.y_theta_pos,
                rho_in: st.rho_in,
                s_in: st.s_in,
                rho_next: st.rho_next,
                s_next: st.s_next,
                rows_q,
                issue_count: st.issues.len(),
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

        if err_100 > options.abs_tolerance {
            return Err(TreasuryPhysicalError::Numerical);
        }
        let (seller_npv, err_lot) = super::lot_value(mid_100, rad_100, self.contract_face)?;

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
                min_cf_p0 = min_cf_p0.min(outward(of(iss.cf) * st.p0_delivery, false)?);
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

            // In a deterministic maximum of affine invoices, every slope
            // exceeds min(CF*P). A single residual certifies a near-exact root.
            if self.deterministic_choice {
                let err = outward((abs(mid_w) + rad_w) / min_cf_p0, true)?;
                if err <= options.abs_tolerance {
                    return Ok(TreasuryPhysicalQuote {
                        quote_100: k,
                        error_bound: err,
                        evaluations,
                        intervals,
                    });
                }
            }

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
                let (next, e) = quote_midpoint(k_lo, k_hi)?;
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
                    let mut fa = va_lo.midpoint(va_hi);
                    let mut fb = vb_lo.midpoint(vb_hi);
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
    for (j, opp) in opportunities.iter().enumerate() {
        if (j > 0 && opportunities[j - 1].intention_date >= opp.intention_date)
            || opp.intention_date < as_of
            || opp.issue_election_date < opp.intention_date
            || opp.delivery_date < opp.issue_election_date
        {
            return Err(TreasuryQualityError::InvalidDates);
        }
        max_d = max_d.max(model.time_from_reference(opp.delivery_date)?);
    }
    Ok(max_d)
}

fn exact_transition(
    model: &DatedGsrModel,
    from: f64,
    to: f64,
    sd_from: Wide,
    sd_to: Wide,
) -> std::result::Result<(f64, f64), TreasuryQualityError> {
    if to == from {
        return Ok((1., 0.));
    }
    if sd_to.is_zero() {
        return Ok((0., 0.));
    }
    if sd_from.is_zero() {
        return Ok((0., 1.));
    }
    // With no new shock a nonzero standardized state is preserved.
    let innovation = interval_width(model, from, to)?;
    if innovation.is_zero() {
        return Ok((1., 0.));
    }
    let sd = (innovation / sd_to).to_f64();
    let rho = (sd_from * model.mean_reversion_decay(from, to) / sd_to).to_f64();
    if !rho.is_finite() || !sd.is_finite() || rho <= 0. || sd <= 0. {
        return Err(TreasuryQualityError::Numerical);
    }
    Ok((rho.min(1.), sd.min(1.)))
}

/// Computes signed loading $(G(t, u) - G(t, T^*)) \sqrt{y(t)}$ without subtraction cancellation.
fn signed_loading(
    model: &DatedGsrModel,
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
        model.mean_reversion_decay(t, lo)
    };
    let after = model.g_factor(lo, hi);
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

impl PreparedOpportunity {
    fn invoice(&self, issue: &PreparedIssue, strike: f64) -> ExactSum {
        let mut sum = ExactSum::default();
        // Keep conversion and accrued interest separate through discounting.
        sum.add_product(of(strike) * issue.cf, self.p0_delivery);
        sum.add_wide(of(issue.ai_100) * self.p0_delivery);
        sum
    }

    // None selects the issue-election state. Some(j) projects the same
    // deflated cash onto the earlier intention state for stage j.
    fn row(
        &self,
        issue: &PreparedIssue,
        strike: f64,
        theta: Option<usize>,
        upper: &mut BTreeMap<i64, ExactSum>,
    ) -> Result<ExpRow, TreasuryPhysicalError> {
        let key = |h_q: f64, h_theta: &[f64]| loading_to_key(theta.map_or(h_q, |j| h_theta[j]));
        let delivery = key(self.h_q_delivery, &self.h_delivery_at_theta);
        let invoice = self.invoice(issue, strike);
        let (mid, rad) = invoice.to_wide_with_rad();
        let bound = mid + rad;
        if bound.hi > 0. {
            upper.entry(delivery).or_default().add_wide(bound);
        }
        let mut groups = BTreeMap::from([(delivery, invoice)]);
        for f in &issue.flows {
            groups
                .entry(key(f.h_q, &f.h_at_theta))
                .or_default()
                .add_wide(-f.pv_100);
        }
        ExpRow::from_grouped(groups)
    }
}
