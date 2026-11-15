//! Certified interval branch-and-bound for multi-CSA capital decisions.
//!
//! The interval type is intentionally small and strict: an operation that
//! cannot prove a finite enclosure returns `Uncertified`, and callers must
//! evaluate or split that node rather than pruning it.

use ql_ad::Real;
use ql_xva::sa_ccr_capital_v15::{
    RegulatoryProfileV15, SaCcrAssetClassV15, SaCcrCapStatusV15, SaCcrCapitalCapsV15,
    SaCcrCapitalV15Report, SaCcrCapitalV15Spec, SaCcrNettingSetReportV15, SaCcrNettingSetSpecV15,
    SaCcrOptionKindV15, SaCcrTradeV15, try_evaluate_sa_ccr_capital_v15,
};
use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::ops::{Add, Div, Mul, Sub};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CapitalCertifiedIntervalV15 {
    Finite { lo: f64, hi: f64 },
    Uncertified,
}

impl CapitalCertifiedIntervalV15 {
    pub fn finite(lo: f64, hi: f64) -> Self {
        if lo.is_finite() && hi.is_finite() && lo <= hi {
            if lo == 0.0 && hi == 0.0 {
                return Self::raw(0.0, 0.0);
            }
            Self::raw(lo.next_down(), hi.next_up())
        } else {
            Self::Uncertified
        }
    }

    pub fn point(value: f64) -> Self {
        Self::raw(value, value)
    }

    pub fn lo(self) -> Option<f64> {
        match self {
            Self::Finite { lo, .. } => Some(lo),
            Self::Uncertified => None,
        }
    }

    pub fn hi(self) -> Option<f64> {
        match self {
            Self::Finite { hi, .. } => Some(hi),
            Self::Uncertified => None,
        }
    }

    pub fn contains(self, value: f64) -> bool {
        match self {
            Self::Finite { lo, hi } => value.is_finite() && lo <= value && value <= hi,
            Self::Uncertified => false,
        }
    }

    pub fn add_interval(self, other: Self) -> Self {
        match (self, other) {
            (Self::Finite { lo: a, hi: b }, Self::Finite { lo: c, hi: d })
                if a.is_finite()
                    && b.is_finite()
                    && c.is_finite()
                    && d.is_finite()
                    && a <= b
                    && c <= d =>
            {
                if a == 0.0 && b == 0.0 {
                    return Self::raw(c, d);
                }
                if c == 0.0 && d == 0.0 {
                    return Self::raw(a, b);
                }
                Self::raw(a.add_outward_down(c), b.add_outward_up(d))
            }
            _ => Self::Uncertified,
        }
    }

    pub fn sub_interval(self, other: Self) -> Self {
        match (self, other) {
            (Self::Finite { lo: a, hi: b }, Self::Finite { lo: c, hi: d })
                if a.is_finite()
                    && b.is_finite()
                    && c.is_finite()
                    && d.is_finite()
                    && a <= b
                    && c <= d =>
            {
                if c == 0.0 && d == 0.0 {
                    return Self::raw(a, b);
                }
                if a == 0.0 && b == 0.0 {
                    return Self::raw(-d, -c);
                }
                Self::raw(a.sub_outward_down(d), b.sub_outward_up(c))
            }
            _ => Self::Uncertified,
        }
    }

    #[inline(always)]
    pub fn mul_interval(self, other: Self) -> Self {
        match (self, other) {
            (Self::Finite { lo: a, hi: b }, Self::Finite { lo: c, hi: d })
                if a.is_finite()
                    && b.is_finite()
                    && c.is_finite()
                    && d.is_finite()
                    && a <= b
                    && c <= d =>
            {
                if a >= 0.0 && c >= 0.0 {
                    return match (mul_outward_down(a, c), mul_outward_up(b, d)) {
                        (Some(lo), Some(hi)) => Self::raw(lo, hi),
                        _ => Self::Uncertified,
                    };
                }
                let lower = [
                    mul_outward_down(a, c),
                    mul_outward_down(a, d),
                    mul_outward_down(b, c),
                    mul_outward_down(b, d),
                ];
                let upper = [
                    mul_outward_up(a, c),
                    mul_outward_up(a, d),
                    mul_outward_up(b, c),
                    mul_outward_up(b, d),
                ];
                endpoint_bounds(lower, upper)
            }
            _ => Self::Uncertified,
        }
    }

    #[inline(always)]
    pub fn div_interval(self, other: Self) -> Self {
        match (self, other) {
            (Self::Finite { lo: a, hi: b }, Self::Finite { lo: c, hi: d })
                if a.is_finite()
                    && b.is_finite()
                    && c.is_finite()
                    && d.is_finite()
                    && a <= b
                    && c <= d =>
            {
                if c <= 0.0 && d >= 0.0 {
                    return Self::Uncertified;
                }
                if c > 0.0 {
                    let lower_denominator = if a >= 0.0 { d } else { c };
                    let upper_denominator = if b <= 0.0 { d } else { c };
                    return match (
                        div_outward_down(a, lower_denominator),
                        div_outward_up(b, upper_denominator),
                    ) {
                        (Some(lo), Some(hi)) => Self::raw(lo, hi),
                        _ => Self::Uncertified,
                    };
                }
                let lower = [
                    div_outward_down(a, c),
                    div_outward_down(a, d),
                    div_outward_down(b, c),
                    div_outward_down(b, d),
                ];
                let upper = [
                    div_outward_up(a, c),
                    div_outward_up(a, d),
                    div_outward_up(b, c),
                    div_outward_up(b, d),
                ];
                endpoint_bounds(lower, upper)
            }
            _ => Self::Uncertified,
        }
    }

    pub fn sqrt(self) -> Self {
        match self {
            Self::Finite { lo, hi } if lo >= 0.0 => {
                Self::raw(lo.sqrt().next_down(), hi.sqrt().next_up())
            }
            _ => Self::Uncertified,
        }
    }

    pub fn exp(self) -> Self {
        let Self::Finite { lo, hi } = self else {
            return Self::Uncertified;
        };
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Self::Uncertified;
        }
        // Reject the rounded log boundary even when exp(log(MAX)) rounds down.
        if hi >= f64::MAX.ln() {
            return Self::Uncertified;
        }
        let e_lo = lo.exp();
        let e_hi = hi.exp();
        if !e_lo.is_finite()
            || !e_hi.is_finite()
            || e_lo < f64::MIN_POSITIVE
            || e_hi < f64::MIN_POSITIVE
        {
            return Self::Uncertified;
        }
        let lower = if lo == 0.0 {
            1.0
        } else {
            e_lo.next_down().next_down().max(0.0)
        };
        let upper = if hi == 0.0 {
            1.0
        } else {
            e_hi.next_up().next_up()
        };
        if !lower.is_finite() || !upper.is_finite() {
            return Self::Uncertified;
        }
        Self::raw(lower, upper)
    }

    pub fn hull(self, other: Self) -> Self {
        match (self, other) {
            (Self::Finite { lo: a, hi: b }, Self::Finite { lo: c, hi: d }) => {
                Self::raw(a.min(c).next_down(), b.max(d).next_up())
            }
            _ => Self::Uncertified,
        }
    }

    pub fn abs_interval(self) -> Self {
        match self {
            Self::Finite { lo, hi } if lo >= 0.0 => Self::raw(lo, hi),
            Self::Finite { lo, hi } if hi <= 0.0 => Self::raw((-hi).next_down(), (-lo).next_up()),
            Self::Finite { lo, hi } => Self::raw(0.0, lo.abs().max(hi.abs()).next_up()),
            Self::Uncertified => Self::Uncertified,
        }
    }

    pub fn max_zero(self) -> Self {
        match self {
            Self::Finite { hi, .. } if hi < 0.0 => Self::point(0.0),
            Self::Finite { lo, hi } if lo >= 0.0 => Self::raw(lo, hi),
            Self::Finite { .. } => Self::Uncertified,
            Self::Uncertified => Self::Uncertified,
        }
    }

    pub fn raw(lo: f64, hi: f64) -> Self {
        if lo.is_finite() && hi.is_finite() && lo <= hi {
            Self::Finite { lo, hi }
        } else {
            Self::Uncertified
        }
    }
}

fn endpoint_bounds(
    lower: [Option<f64>; 4],
    upper: [Option<f64>; 4],
) -> CapitalCertifiedIntervalV15 {
    let Some(lo) = lower
        .into_iter()
        .try_fold(f64::INFINITY, |a, b| b.map(|b| a.min(b)))
    else {
        return CapitalCertifiedIntervalV15::Uncertified;
    };
    let Some(hi) = upper
        .into_iter()
        .try_fold(f64::NEG_INFINITY, |a, b| b.map(|b| a.max(b)))
    else {
        return CapitalCertifiedIntervalV15::Uncertified;
    };
    CapitalCertifiedIntervalV15::raw(lo, hi)
}

// A rounded zero is exact only when an operand is zero. Preserve the sign of
// a nonzero exact result that underflows below the smallest subnormal.
fn round_endpoint(value: f64, exact_zero: bool, negative: bool, up: bool) -> Option<f64> {
    if !value.is_finite() {
        return None;
    }
    let rounded = if value == 0.0 {
        if exact_zero || negative == up {
            0.0
        } else if up {
            f64::from_bits(1)
        } else {
            -f64::from_bits(1)
        }
    } else if up {
        value.next_up()
    } else {
        value.next_down()
    };
    rounded.is_finite().then_some(rounded)
}

fn mul_outward_down(x: f64, y: f64) -> Option<f64> {
    round_endpoint(
        x * y,
        x == 0.0 || y == 0.0,
        x.is_sign_negative() != y.is_sign_negative(),
        false,
    )
}

fn mul_outward_up(x: f64, y: f64) -> Option<f64> {
    round_endpoint(
        x * y,
        x == 0.0 || y == 0.0,
        x.is_sign_negative() != y.is_sign_negative(),
        true,
    )
}

fn div_outward_down(x: f64, y: f64) -> Option<f64> {
    round_endpoint(
        x / y,
        x == 0.0,
        x.is_sign_negative() != y.is_sign_negative(),
        false,
    )
}

fn div_outward_up(x: f64, y: f64) -> Option<f64> {
    round_endpoint(
        x / y,
        x == 0.0,
        x.is_sign_negative() != y.is_sign_negative(),
        true,
    )
}

impl Add for CapitalCertifiedIntervalV15 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        CapitalCertifiedIntervalV15::add_interval(self, rhs)
    }
}

impl Sub for CapitalCertifiedIntervalV15 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        CapitalCertifiedIntervalV15::sub_interval(self, rhs)
    }
}

impl Mul for CapitalCertifiedIntervalV15 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self::Output {
        CapitalCertifiedIntervalV15::mul_interval(self, rhs)
    }
}

impl Div for CapitalCertifiedIntervalV15 {
    type Output = Self;
    fn div(self, rhs: Self) -> Self::Output {
        CapitalCertifiedIntervalV15::div_interval(self, rhs)
    }
}

trait OutwardOps {
    fn add_outward_down(self, rhs: Self) -> Self;
    fn add_outward_up(self, rhs: Self) -> Self;
    fn sub_outward_down(self, rhs: Self) -> Self;
    fn sub_outward_up(self, rhs: Self) -> Self;
}

impl OutwardOps for f64 {
    fn add_outward_down(self, rhs: Self) -> Self {
        (self + rhs).next_down()
    }
    fn add_outward_up(self, rhs: Self) -> Self {
        (self + rhs).next_up()
    }
    fn sub_outward_down(self, rhs: Self) -> Self {
        (self - rhs).next_down()
    }
    fn sub_outward_up(self, rhs: Self) -> Self {
        (self - rhs).next_up()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CapitalMarginDecisionV15 {
    pub csa_id: String,
    pub compression_lots: Vec<u32>,
    pub novation_lots: Vec<u32>,
    pub fx_hedge_index: usize,
    pub forward_hedge_index: usize,
    pub basis_hedge_index: usize,
    pub cds_hedge_index: usize,
    pub irs_hedge_index: usize,
    pub option_hedge_index: usize,
    pub objective_total: f64,
    pub mixed_radix_rank: usize,
}

impl Default for CapitalMarginDecisionV15 {
    fn default() -> Self {
        Self {
            csa_id: String::new(),
            compression_lots: Vec::new(),
            novation_lots: Vec::new(),
            fx_hedge_index: 0,
            forward_hedge_index: 0,
            basis_hedge_index: 0,
            cds_hedge_index: 0,
            irs_hedge_index: 0,
            option_hedge_index: 0,
            objective_total: 0.0,
            mixed_radix_rank: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CapitalMarginBnbSpecV15 {
    pub capital_specs: Vec<SaCcrCapitalV15Spec<f64>>,
    pub decisions: Vec<CapitalMarginDecisionV15>,
    pub max_evaluations: usize,
}

impl CapitalMarginBnbSpecV15 {
    pub fn new(
        capital_specs: Vec<SaCcrCapitalV15Spec<f64>>,
        decisions: Vec<CapitalMarginDecisionV15>,
        max_evaluations: usize,
    ) -> Self {
        Self {
            capital_specs,
            decisions,
            max_evaluations,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapitalMarginSearchStatusV15 {
    GlobalGridOptimum,
    BudgetLimitedBestFound,
    InfeasibleGrid,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CapitalMarginLeafV15 {
    pub objective_total: f64,
    pub capital: f64,
    pub per_csa_capital: Vec<f64>,
    pub report: SaCcrCapitalV15Report<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CapitalMarginReportV15 {
    pub status: CapitalMarginSearchStatusV15,
    pub total_points: usize,
    pub priced_leaves: usize,
    pub pruned_points: usize,
    pub uncertified_nodes: usize,
    pub winning_rank: Option<usize>,
    pub winner_rank: Option<usize>,
    pub winning_decision: Option<CapitalMarginDecisionV15>,
    pub objective_total: Option<f64>,
    pub scalar_leaf_capital: Option<f64>,
    pub interval_proof: CapitalCertifiedIntervalV15,
    pub per_csa_capital: Vec<f64>,
    pub per_csa_cva_capital: Vec<f64>,
    pub per_csa_frtb_capital: Vec<f64>,
    pub per_csa_lower_bounds: Vec<CapitalCertifiedIntervalV15>,
    pub parity_diff: f64,
    pub financial_bits_equal: bool,
    pub netting_sets: Vec<ql_xva::sa_ccr_capital_v15::SaCcrNettingSetReportV15<f64>>,
    pub total_rc: f64,
    pub total_pfe: f64,
    pub total_ead: f64,
    pub ccr_rwa: f64,
    pub ba_cva_capital: f64,
    pub cva_rwa: f64,
    pub frtb_drc_capital: f64,
    pub frtb_rrao_capital: f64,
    pub market_rwa: f64,
    pub required_capital: f64,
    pub kva_charge: f64,
    pub profile: RegulatoryProfileV15,
    pub cap_status: (bool, bool, bool),
    pub leverage_exposure: f64,
    pub capital_ratio_requirement: f64,
}

fn equal_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

fn set_financials(set: &SaCcrNettingSetReportV15<f64>) -> [f64; 8] {
    [
        set.net_mtm_v,
        set.net_collateral_c,
        set.replacement_cost,
        set.addon_aggregate,
        set.multiplier,
        set.pfe,
        set.ead,
        set.ccr_rwa,
    ]
}

impl CapitalMarginReportV15 {
    pub fn financial_bits_equal(&self, other: &Self) -> bool {
        self.objective_total.map(f64::to_bits) == other.objective_total.map(f64::to_bits)
            && self.scalar_leaf_capital.map(f64::to_bits)
                == other.scalar_leaf_capital.map(f64::to_bits)
            && self.winning_rank == other.winning_rank
            && self.winning_decision == other.winning_decision
            && self.profile == other.profile
            && self.cap_status == other.cap_status
            && equal_bits(&self.per_csa_capital, &other.per_csa_capital)
            && equal_bits(&self.per_csa_cva_capital, &other.per_csa_cva_capital)
            && equal_bits(&self.per_csa_frtb_capital, &other.per_csa_frtb_capital)
            && equal_bits(&self.financial_totals(), &other.financial_totals())
            && self.netting_sets.len() == other.netting_sets.len()
            && self
                .netting_sets
                .iter()
                .zip(&other.netting_sets)
                .all(|(a, b)| {
                    a.netting_set_id == b.netting_set_id
                        && a.non_differentiable == b.non_differentiable
                        && equal_bits(&set_financials(a), &set_financials(b))
                })
    }

    fn financial_totals(&self) -> [f64; 13] {
        [
            self.total_rc,
            self.total_pfe,
            self.total_ead,
            self.ccr_rwa,
            self.ba_cva_capital,
            self.cva_rwa,
            self.frtb_drc_capital,
            self.frtb_rrao_capital,
            self.market_rwa,
            self.required_capital,
            self.kva_charge,
            self.leverage_exposure,
            self.capital_ratio_requirement,
        ]
    }

    pub fn validate(&self) -> Result<(), CapitalMarginErrorV15> {
        let accounted = self.priced_leaves.saturating_add(self.pruned_points);
        let budget_complete = match self.status {
            CapitalMarginSearchStatusV15::InfeasibleGrid => true,
            CapitalMarginSearchStatusV15::GlobalGridOptimum
            | CapitalMarginSearchStatusV15::BudgetLimitedBestFound => {
                accounted == self.total_points
            }
        };
        if (!matches!(self.status, CapitalMarginSearchStatusV15::InfeasibleGrid)
            && self.total_points == 0)
            || accounted > self.total_points
            || !budget_complete
            || self
                .per_csa_capital
                .iter()
                .any(|x| !x.is_finite() || *x < 0.0)
            || self.per_csa_lower_bounds.len() != self.per_csa_capital.len()
            || self
                .per_csa_lower_bounds
                .iter()
                .zip(&self.per_csa_capital)
                .any(|(bound, value)| !bound.contains(*value))
        {
            return Err(CapitalMarginErrorV15::Capital(
                "invalid capital/margin report counts or values".into(),
            ));
        }
        for (values, total) in [
            (&self.per_csa_cva_capital, self.ba_cva_capital),
            (
                &self.per_csa_frtb_capital,
                self.frtb_drc_capital + self.frtb_rrao_capital,
            ),
        ] {
            if values.len() != self.netting_sets.len()
                || values.iter().any(|v| !v.is_finite() || *v < 0.0)
                || (!values.is_empty()
                    && (!total.is_finite()
                        || (values.iter().sum::<f64>() - total).abs()
                            > 8.0 * f64::EPSILON * values.len() as f64 * total.abs().max(1.0)))
            {
                return Err(CapitalMarginErrorV15::Capital(
                    "invalid per-CSA capital attribution".into(),
                ));
            }
        }
        Ok(())
    }

    pub fn validate_against(&self, other: &Self) -> Result<(), CapitalMarginErrorV15> {
        self.validate()?;
        other.validate()?;
        if !self.financial_bits_equal(other) {
            return Err(CapitalMarginErrorV15::Capital(
                "capital/margin reports differ in financial bits".into(),
            ));
        }
        Ok(())
    }
}

impl CapitalCertifiedIntervalV15 {
    pub fn is_certified(self) -> bool {
        matches!(self, Self::Finite { .. })
    }

    pub fn is_uncertified(self) -> bool {
        matches!(self, Self::Uncertified)
    }
}

#[derive(Clone, Debug, Error, PartialEq)]
pub enum CapitalMarginErrorV15 {
    #[error("capital/margin decision grid is empty")]
    EmptyGrid,
    #[error("capital/margin decision grid is too large")]
    CardinalityOverflow,
    #[error("capital/margin leaf evaluation failed: {0}")]
    Capital(String),
}

#[derive(Clone, Copy, Debug)]
struct CapitalMarginCandidateV15 {
    objective_total: f64,
    capital: f64,
    cap_feasible: bool,
}

fn better(
    a: &CapitalMarginCandidateV15,
    adec: &CapitalMarginDecisionV15,
    arank: usize,
    b: &CapitalMarginCandidateV15,
    bdec: &CapitalMarginDecisionV15,
    brank: usize,
) -> bool {
    let novation_count =
        |d: &CapitalMarginDecisionV15| d.novation_lots.iter().map(|&x| u64::from(x)).sum::<u64>();
    let compression_count = |d: &CapitalMarginDecisionV15| {
        d.compression_lots
            .iter()
            .map(|&x| u64::from(x))
            .sum::<u64>()
    };
    (
        a.objective_total.total_cmp(&b.objective_total),
        novation_count(adec).cmp(&novation_count(bdec)),
        compression_count(adec).cmp(&compression_count(bdec)),
        adec.mixed_radix_rank.cmp(&bdec.mixed_radix_rank),
        arank.cmp(&brank),
    ) < (
        Ordering::Equal,
        Ordering::Equal,
        Ordering::Equal,
        Ordering::Equal,
        Ordering::Equal,
    )
}

fn evaluate_leaf(
    prepared: &PreparedCapitalMarginGridV15,
    index: usize,
) -> Result<CapitalMarginCandidateV15, CapitalMarginErrorV15> {
    let (grid, candidate) = prepared.grid_at(index);
    let (capital, cap_feasible) = grid.evaluate_candidate_fast(candidate)?;
    let objective_total = capital + prepared.decision_objectives[index];
    if !objective_total.is_finite() {
        return Err(CapitalMarginErrorV15::Capital(
            "non-finite objective".into(),
        ));
    }
    Ok(CapitalMarginCandidateV15 {
        objective_total,
        capital,
        cap_feasible,
    })
}

fn attribute_capital(total: f64, weights: &[f64], fallback: &[f64]) -> Vec<f64> {
    let mut result = vec![0.0; weights.len()];
    if total == 0.0 || weights.is_empty() {
        return result;
    }
    let mut maximum = weights.iter().copied().fold(0.0, f64::max);
    let weights = if maximum == 0.0 {
        maximum = fallback.iter().copied().fold(0.0, f64::max);
        fallback
    } else {
        weights
    };
    let scaled: Vec<f64> = weights
        .iter()
        .map(|w| if maximum > 0.0 { w / maximum } else { 1.0 })
        .collect();
    let sum: f64 = scaled.iter().sum();
    let remainder_index = scaled.iter().position(|w| *w == 1.0).unwrap_or(0);
    let mut remaining = total;
    for (i, w) in scaled.into_iter().enumerate() {
        if i != remainder_index {
            result[i] = (total * (w / sum)).min(remaining);
            remaining -= result[i];
        }
    }
    result[remainder_index] = remaining;
    result
}

fn report_from_best(
    spec: &CapitalMarginBnbSpecV15,
    prepared: &PreparedCapitalMarginGridV15,
    best: Option<(usize, CapitalMarginCandidateV15)>,
    priced: usize,
    pruned: usize,
    uncertified: usize,
    root_bounds: Option<SaCcrCapitalBoxBoundsV15>,
) -> Result<CapitalMarginReportV15, CapitalMarginErrorV15> {
    let has_best = best.is_some();
    let rank = best.map(|(rank, _)| rank);
    let objective_total = best.map(|(_, candidate)| candidate.objective_total);
    let scalar_leaf_capital = best.map(|(_, candidate)| candidate.capital);
    let report = rank
        .map(|winner| {
            let (grid, index) = prepared.grid_at(winner);
            grid.evaluate(index)
        })
        .transpose()?;
    let winning_ratio = rank.map_or(0.08, |winner| {
        let (grid, index) = prepared.grid_at(winner);
        grid.values::<1>(0, index)[0]
    });
    let per_csa: Vec<_> = report
        .as_ref()
        .map(|report| {
            report
                .netting_sets
                .iter()
                .map(|set| set.ccr_rwa * winning_ratio)
                .collect()
        })
        .unwrap_or_default();
    let proof = rank
        .and_then(|winner| {
            let cost = CapitalCertifiedIntervalV15::point(prepared.decision_objectives[winner]);
            // A certified root box already encloses the winner, including each CSA.
            let bounds = root_bounds
                .filter(|bounds| {
                    (bounds.required_capital + cost).is_certified()
                        && bounds.per_csa_capital.len() == per_csa.len()
                        && bounds
                            .per_csa_capital
                            .iter()
                            .all(|bound| bound.is_certified())
                })
                .or_else(|| prepared.box_bounds(winner, winner + 1, true));
            bounds.map(|bounds| {
                let objective = bounds.required_capital + cost;
                let per_csa = bounds
                    .per_csa_capital
                    .into_iter()
                    .zip(per_csa.iter().copied())
                    .map(|(bound, value)| {
                        if bound.is_certified() {
                            bound
                        } else {
                            CapitalCertifiedIntervalV15::finite(value, value)
                        }
                    })
                    .collect();
                (objective, per_csa)
            })
        })
        .unwrap_or((CapitalCertifiedIntervalV15::Uncertified, Vec::new()));
    let lower = if proof.1.len() == per_csa.len() {
        proof.1.clone()
    } else {
        per_csa
            .iter()
            .copied()
            .map(|value| CapitalCertifiedIntervalV15::finite(value, value))
            .collect()
    };
    let (netting_sets, totals, profile, cap_status, leverage_exposure, capital_ratio_requirement) =
        report
            .map(|report| {
                (
                    report.netting_sets,
                    (
                        report.total_rc,
                        report.total_pfe,
                        report.total_ead,
                        report.ccr_rwa,
                        report.ba_cva_capital,
                        report.cva_rwa,
                        report.frtb_drc_capital,
                        report.frtb_rrao_capital,
                        report.market_rwa,
                        report.required_capital,
                        report.kva_charge,
                    ),
                    report.profile,
                    (
                        report.cap_status.ead_ok,
                        report.cap_status.rwa_ok,
                        report.cap_status.leverage_ok,
                    ),
                    report.leverage_exposure,
                    winning_ratio,
                )
            })
            .unwrap_or_else(|| {
                (
                    Vec::new(),
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                    RegulatoryProfileV15::BaselIII2023,
                    (false, false, false),
                    0.0,
                    0.08,
                )
            });
    let eads: Vec<_> = netting_sets.iter().map(|set| set.ead).collect();
    let cva_weights: Vec<_> = rank
        .map(|winner| {
            let (grid, candidate) = prepared.grid_at(winner);
            netting_sets
                .iter()
                .zip(&grid.netting_sets)
                .map(|(set, topology)| set.ead * grid.cva_scale(topology, candidate))
                .collect()
        })
        .unwrap_or_default();
    let per_csa_cva_capital = attribute_capital(totals.4, &cva_weights, &eads);
    let per_csa_frtb_capital = attribute_capital(totals.6 + totals.7, &eads, &eads);
    Ok(CapitalMarginReportV15 {
        status: if !has_best {
            CapitalMarginSearchStatusV15::InfeasibleGrid
        } else if spec.max_evaluations < spec.decisions.len() {
            CapitalMarginSearchStatusV15::BudgetLimitedBestFound
        } else {
            CapitalMarginSearchStatusV15::GlobalGridOptimum
        },
        total_points: spec.max_evaluations.min(spec.decisions.len()),
        priced_leaves: priced,
        pruned_points: pruned,
        uncertified_nodes: uncertified,
        winning_rank: rank,
        winner_rank: rank,
        winning_decision: rank.map(|x| spec.decisions[x].clone()),
        objective_total,
        scalar_leaf_capital,
        interval_proof: proof.0,
        per_csa_capital: per_csa,
        per_csa_cva_capital,
        per_csa_frtb_capital,
        per_csa_lower_bounds: lower,
        parity_diff: 0.0,
        financial_bits_equal: true,
        netting_sets,
        total_rc: totals.0,
        total_pfe: totals.1,
        total_ead: totals.2,
        ccr_rwa: totals.3,
        ba_cva_capital: totals.4,
        cva_rwa: totals.5,
        frtb_drc_capital: totals.6,
        frtb_rrao_capital: totals.7,
        market_rwa: totals.8,
        required_capital: totals.9,
        kva_charge: totals.10,
        profile,
        cap_status,
        leverage_exposure,
        capital_ratio_requirement,
    })
}

#[derive(Clone, Debug)]
struct SourceBindingTapeV15 {
    words: Vec<u64>,
    bytes: Vec<u8>,
    capital_spec_count: usize,
    single_grid_template: bool,
}

trait SourceBindingVisitorV15 {
    fn words<const N: usize>(&mut self, values: [u64; N]) -> bool;
    fn bytes(&mut self, values: &[u8]) -> bool;
    fn lots(&mut self, values: &[u32]) -> bool;
}

impl SourceBindingVisitorV15 for SourceBindingTapeV15 {
    fn words<const N: usize>(&mut self, values: [u64; N]) -> bool {
        self.words.extend_from_slice(&values);
        true
    }

    fn bytes(&mut self, values: &[u8]) -> bool {
        self.bytes.extend_from_slice(values);
        true
    }

    fn lots(&mut self, values: &[u32]) -> bool {
        let (pairs, tail) = values.as_chunks::<2>();
        self.words.extend(
            pairs
                .iter()
                .map(|&[a, b]| u64::from(a) | (u64::from(b) << 32)),
        );
        self.words
            .extend(tail.iter().map(|&value| u64::from(value)));
        true
    }
}

struct SourceBindingReaderV15<'a> {
    words: &'a [u64],
    bytes: &'a [u8],
}

impl SourceBindingVisitorV15 for SourceBindingReaderV15<'_> {
    #[inline(always)]
    fn words<const N: usize>(&mut self, values: [u64; N]) -> bool {
        let Some((expected, rest)) = self.words.split_first_chunk::<N>() else {
            return false;
        };
        self.words = rest;
        let mut diff = 0;
        for (&expected, &value) in expected.iter().zip(&values) {
            diff |= expected ^ value;
        }
        diff == 0
    }

    #[inline(always)]
    fn bytes(&mut self, values: &[u8]) -> bool {
        let Some((expected, rest)) = self.bytes.split_at_checked(values.len()) else {
            return false;
        };
        self.bytes = rest;
        // XOR reductions avoid memcmp; an overlapping final word covers short tails.
        let len = values.len();
        if len >= 8 {
            let (a, tail) = expected.as_chunks::<8>();
            let (b, _) = values.as_chunks::<8>();
            let mut diff = 0;
            for (&a, &b) in a.iter().zip(b) {
                diff |= u64::from_ne_bytes(a) ^ u64::from_ne_bytes(b);
            }
            if !tail.is_empty() {
                diff |= u64::from_ne_bytes(expected[len - 8..].try_into().unwrap())
                    ^ u64::from_ne_bytes(values[len - 8..].try_into().unwrap());
            }
            diff == 0
        } else if len >= 4 {
            let head = u32::from_ne_bytes(expected[..4].try_into().unwrap())
                ^ u32::from_ne_bytes(values[..4].try_into().unwrap());
            let tail = u32::from_ne_bytes(expected[len - 4..].try_into().unwrap())
                ^ u32::from_ne_bytes(values[len - 4..].try_into().unwrap());
            head | tail == 0
        } else if len >= 2 {
            let head = u16::from_ne_bytes(expected[..2].try_into().unwrap())
                ^ u16::from_ne_bytes(values[..2].try_into().unwrap());
            let tail = u16::from_ne_bytes(expected[len - 2..].try_into().unwrap())
                ^ u16::from_ne_bytes(values[len - 2..].try_into().unwrap());
            head | tail == 0
        } else {
            len == 0 || expected[0] == values[0]
        }
    }

    #[inline(always)]
    fn lots(&mut self, values: &[u32]) -> bool {
        let Some((expected, rest)) = self.words.split_at_checked(values.len().div_ceil(2)) else {
            return false;
        };
        self.words = rest;
        let (pairs, tail) = values.as_chunks::<2>();
        let mut diff = 0;
        for (&word, &[a, b]) in expected.iter().zip(pairs) {
            diff |= word ^ (u64::from(a) | (u64::from(b) << 32));
        }
        if let [value] = tail {
            diff |= expected[pairs.len()] ^ u64::from(*value);
        }
        diff == 0
    }
}

// One schema serves recording and comparison, including unused fields and NaN payloads.
fn visit_source_binding_v15(
    spec: &CapitalMarginBnbSpecV15,
    sink: &mut impl SourceBindingVisitorV15,
) -> bool {
    if !sink.words([
        spec.max_evaluations as u64,
        spec.decisions.len() as u64,
        spec.capital_specs.len() as u64,
    ]) {
        return false;
    }
    for decision in &spec.decisions {
        if !sink.words([
            decision.csa_id.len() as u64,
            decision.compression_lots.len() as u64,
            decision.novation_lots.len() as u64,
            decision.fx_hedge_index as u64,
            decision.forward_hedge_index as u64,
            decision.basis_hedge_index as u64,
            decision.cds_hedge_index as u64,
            decision.irs_hedge_index as u64,
            decision.option_hedge_index as u64,
            decision.objective_total.to_bits(),
            decision.mixed_radix_rank as u64,
        ]) || !sink.bytes(decision.csa_id.as_bytes())
            || !sink.lots(&decision.compression_lots)
            || !sink.lots(&decision.novation_lots)
        {
            return false;
        }
    }
    for capital in &spec.capital_specs {
        if !sink.words([
            capital.capital_ratio_requirement.to_bits(),
            capital.kva_hurdle_rate.to_bits(),
            capital.kva_horizon_years.to_bits(),
            capital.kva_discount_factor.to_bits(),
            capital.caps.max_total_ead.unwrap_or(0.0).to_bits(),
            capital.caps.max_total_rwa.unwrap_or(0.0).to_bits(),
            capital.caps.max_leverage_exposure.unwrap_or(0.0).to_bits(),
            capital.netting_sets.len() as u64,
            capital.frtb_positions.len() as u64,
            capital.profile as u64
                | (u64::from(capital.caps.max_total_ead.is_some()) << 8)
                | (u64::from(capital.caps.max_total_rwa.is_some()) << 9)
                | (u64::from(capital.caps.max_leverage_exposure.is_some()) << 10),
        ]) {
            return false;
        }
        for set in &capital.netting_sets {
            if !sink.words([
                set.cva_bucket_risk_weight.to_bits(),
                set.counterparty_rw_ccr.to_bits(),
                set.effective_maturity_years.to_bits(),
                set.netting_set_id.len() as u64,
                set.counterparty_id.len() as u64,
                set.trades.len() as u64,
                u64::from(set.margin.is_some()),
            ]) || !sink.bytes(set.netting_set_id.as_bytes())
                || !sink.bytes(set.counterparty_id.as_bytes())
            {
                return false;
            }
            if let Some(margin) = &set.margin
                && !sink.words([
                    margin.collateral_held_reporting.to_bits(),
                    margin.threshold_reporting.to_bits(),
                    margin.mta_reporting.to_bits(),
                    margin.nica_reporting.to_bits(),
                    margin.mpor_business_days as u64,
                    u64::from(margin.margined),
                ])
            {
                return false;
            }
            for trade in &set.trades {
                if !sink.words([
                    trade.adjusted_notional_reporting.to_bits(),
                    trade.supervisory_delta_sign.to_bits(),
                    trade.option_underlying_price.to_bits(),
                    trade.option_strike.to_bits(),
                    trade.start_years.to_bits(),
                    trade.end_years.to_bits(),
                    trade.mtm_reporting.to_bits(),
                    trade.option_volatility_override.unwrap_or(0.0).to_bits(),
                    trade.trade_id.len() as u64,
                    trade.netting_set_id.len() as u64,
                    trade.hedging_set.len() as u64,
                    trade.risk_factor_id.len() as u64,
                    trade.asset_class as u64
                        | (u64::from(trade.credit_or_equity_rating_bucket) << 8)
                        | ((trade.option_kind as u64) << 16)
                        | (u64::from(trade.option_volatility_override.is_some()) << 24),
                ]) || !sink.bytes(trade.trade_id.as_bytes())
                    || !sink.bytes(trade.netting_set_id.as_bytes())
                    || !sink.bytes(trade.hedging_set.as_bytes())
                    || !sink.bytes(trade.risk_factor_id.as_bytes())
                {
                    return false;
                }
            }
        }
        for position in &capital.frtb_positions {
            if !sink.words([
                position.bucket_risk_weight.to_bits(),
                position.lgd.to_bits(),
                position.notional_or_face.to_bits(),
                position.market_value.to_bits(),
                position.rrao_notional.to_bits(),
                position.rrao_exotic_weight.to_bits(),
                position.position_id.len() as u64,
                position.obligor_id.len() as u64,
                u64::from(position.is_long_credit_exposure),
            ]) || !sink.bytes(position.position_id.as_bytes())
                || !sink.bytes(position.obligor_id.as_bytes())
            {
                return false;
            }
        }
    }
    true
}

impl SourceBindingTapeV15 {
    fn record(spec: &CapitalMarginBnbSpecV15) -> Self {
        let mut tape = Self {
            words: Vec::new(),
            bytes: Vec::new(),
            capital_spec_count: spec.capital_specs.len(),
            single_grid_template: spec.capital_specs.len() == 1,
        };
        visit_source_binding_v15(spec, &mut tape);
        tape
    }

    fn matches(&self, spec: &CapitalMarginBnbSpecV15) -> bool {
        let mut reader = SourceBindingReaderV15 {
            words: &self.words,
            bytes: &self.bytes,
        };
        self.capital_spec_count == spec.capital_specs.len()
            && visit_source_binding_v15(spec, &mut reader)
            && reader.words.is_empty()
            && reader.bytes.is_empty()
    }
}

/// Immutable static topology and raw candidate columns shared by both searches.
#[derive(Clone, Debug)]
pub struct PreparedCapitalMarginGridV15 {
    source: SourceBindingTapeV15,
    decision_objectives: Vec<f64>,
    grids: Vec<CompiledCapitalGridV15>,
}

impl PreparedCapitalMarginGridV15 {
    /// Number of compiled topologies shared by the prepared candidates.
    pub fn compiled_grid_count(&self) -> usize {
        self.grids.len()
    }

    fn check_binding(&self, spec: &CapitalMarginBnbSpecV15) -> Result<(), CapitalMarginErrorV15> {
        if !self.source.matches(spec) {
            return Err(CapitalMarginErrorV15::Capital(
                "prepared capital grid does not match its specification".into(),
            ));
        }
        Ok(())
    }

    fn grid_at(&self, rank: usize) -> (&CompiledCapitalGridV15, usize) {
        if self.source.single_grid_template {
            (&self.grids[0], 0)
        } else if self.grids.len() == 1 {
            (&self.grids[0], rank)
        } else {
            (&self.grids[rank], 0)
        }
    }

    fn box_bounds(
        &self,
        start: usize,
        end: usize,
        need_per_csa: bool,
    ) -> Option<SaCcrCapitalBoxBoundsV15> {
        if self.grids.len() == 1 {
            let (start, end) = if self.source.single_grid_template {
                (0, 1)
            } else {
                (start, end)
            };
            return self.grids[0].box_bounds_range(start, end, need_per_csa);
        }
        let mut bounds = self
            .grids
            .get(start)?
            .box_bounds_range(0, 1, need_per_csa)?;
        for grid in &self.grids[start + 1..end] {
            let next = grid.box_bounds_range(0, 1, false)?;
            bounds.required_capital = bounds.required_capital.hull(next.required_capital);
            bounds.cap_infeasible &= next.cap_infeasible;
        }
        if end - start > 1 {
            bounds.per_csa_capital.clear();
        }
        Some(bounds)
    }

    fn subrange_bounds(&self, start: usize, end: usize) -> CapitalMarginSubrangeBoundsV15 {
        if end - start == 1 {
            // Capital is nonnegative: a singleton needs no nonlinear box just to be visited.
            return CapitalMarginSubrangeBoundsV15 {
                capital: CapitalCertifiedIntervalV15::Uncertified,
                objective: CapitalCertifiedIntervalV15::raw(
                    self.decision_objectives[start],
                    f64::MAX,
                ),
                cap_infeasible: false,
            };
        }
        capital_margin_subrange_bounds_from_box(
            self.box_bounds(start, end, false).as_ref(),
            &self.decision_objectives[start..end],
        )
    }
}

pub fn prepare_capital_margin_grid_v15(
    spec: &CapitalMarginBnbSpecV15,
) -> Result<PreparedCapitalMarginGridV15, CapitalMarginErrorV15> {
    if spec.decisions.is_empty() || spec.capital_specs.is_empty() {
        return Err(CapitalMarginErrorV15::EmptyGrid);
    }
    if spec.capital_specs.len() != 1 && spec.capital_specs.len() != spec.decisions.len() {
        return Err(CapitalMarginErrorV15::CardinalityOverflow);
    }
    if spec
        .decisions
        .iter()
        .any(|d| !d.objective_total.is_finite() || d.objective_total < 0.0)
    {
        return Err(CapitalMarginErrorV15::Capital(
            "decision objective must be finite and non-negative".into(),
        ));
    }
    let budget = spec.max_evaluations.min(spec.decisions.len());
    let mut grids = Vec::new();
    if budget > 0 {
        let count = if spec.capital_specs.len() == 1 {
            1
        } else {
            budget
        };
        let specs = &spec.capital_specs[..count];
        if let Some(grid) = CompiledCapitalGridV15::compile(specs) {
            grids.push(grid);
        } else {
            // Heterogeneous candidates still get immutable, checked tables.
            for capital_spec in specs {
                grids.push(
                    CompiledCapitalGridV15::compile(std::slice::from_ref(capital_spec))
                        .ok_or_else(|| {
                            CapitalMarginErrorV15::Capital("invalid capital specification".into())
                        })?,
                );
            }
        }
    }
    Ok(PreparedCapitalMarginGridV15 {
        source: SourceBindingTapeV15::record(spec),
        decision_objectives: spec
            .decisions
            .iter()
            .map(|decision| decision.objective_total)
            .collect(),
        grids,
    })
}

pub fn solve_capital_margin_exhaustive_v15(
    spec: &CapitalMarginBnbSpecV15,
) -> Result<CapitalMarginReportV15, CapitalMarginErrorV15> {
    let prepared = prepare_capital_margin_grid_v15(spec)?;
    solve_capital_margin_exhaustive_prepared_v15(spec, &prepared)
}

pub fn solve_capital_margin_exhaustive_prepared_v15(
    spec: &CapitalMarginBnbSpecV15,
    prepared: &PreparedCapitalMarginGridV15,
) -> Result<CapitalMarginReportV15, CapitalMarginErrorV15> {
    prepared.check_binding(spec)?;
    let budget = spec.max_evaluations.min(spec.decisions.len());
    let mut best: Option<(usize, CapitalMarginCandidateV15)> = None;
    for rank in 0..budget {
        let leaf = evaluate_leaf(prepared, rank)?;
        if leaf.cap_feasible
            && best.as_ref().is_none_or(|(current_rank, current)| {
                better(
                    &leaf,
                    &spec.decisions[rank],
                    rank,
                    current,
                    &spec.decisions[*current_rank],
                    *current_rank,
                )
            })
        {
            best = Some((rank, leaf));
        }
    }
    report_from_best(spec, prepared, best, budget, 0, 0, None)
}

pub fn solve_capital_margin_bnb_v15(
    spec: &CapitalMarginBnbSpecV15,
) -> Result<CapitalMarginReportV15, CapitalMarginErrorV15> {
    let prepared = prepare_capital_margin_grid_v15(spec)?;
    solve_capital_margin_bnb_prepared_v15(spec, &prepared)
}

pub fn solve_capital_margin_bnb_prepared_v15(
    spec: &CapitalMarginBnbSpecV15,
    prepared: &PreparedCapitalMarginGridV15,
) -> Result<CapitalMarginReportV15, CapitalMarginErrorV15> {
    prepared.check_binding(spec)?;
    let budget = spec.max_evaluations.min(spec.decisions.len());
    let mut best: Option<(usize, CapitalMarginCandidateV15)> = None;
    let mut priced = 0usize;
    let mut pruned = 0usize;
    let mut uncertified = 0usize;

    fn visit(
        spec: &CapitalMarginBnbSpecV15,
        prepared: &PreparedCapitalMarginGridV15,
        range: (usize, usize),
        mut bounds: CapitalMarginSubrangeBoundsV15,
        state: &mut CapitalMarginBnbState<'_>,
    ) -> Result<(), CapitalMarginErrorV15> {
        let (start, end) = range;
        if bounds.cap_infeasible
            || matches!((bounds.objective.lo(), state.best.as_ref()),
                (Some(lo), Some((_, current))) if lo > current.objective_total)
        {
            *state.pruned += end - start;
            return Ok(());
        }
        if end - start == 1 {
            let leaf = evaluate_leaf(prepared, start)?;
            *state.priced += 1;
            if leaf.cap_feasible
                && state.best.as_ref().is_none_or(|(current_rank, current)| {
                    better(
                        &leaf,
                        &spec.decisions[start],
                        start,
                        current,
                        &spec.decisions[*current_rank],
                        *current_rank,
                    )
                })
            {
                *state.best = Some((start, leaf));
            }
            return Ok(());
        }
        // A parent's capital enclosure also certifies every child. Refine only
        // when it cannot prune against an incumbent; ranking needs just cost hulls.
        if state.best.is_some() {
            bounds = prepared.subrange_bounds(start, end);
            if bounds.cap_infeasible
                || matches!((bounds.objective.lo(), state.best.as_ref()),
                    (Some(lo), Some((_, current))) if lo > current.objective_total)
            {
                *state.pruned += end - start;
                return Ok(());
            }
        }
        if bounds.objective.is_uncertified() {
            *state.uncertified += 1;
        }
        let child_bounds = |start, end| {
            if end - start == 1 {
                prepared.subrange_bounds(start, end)
            } else {
                CapitalMarginSubrangeBoundsV15 {
                    capital: bounds.capital,
                    objective: bounds.capital
                        + hull_f64::<true>(&prepared.decision_objectives[start..end]),
                    cap_infeasible: bounds.cap_infeasible,
                }
            }
        };
        let mid = start + (end - start) / 2;
        let left_bounds = child_bounds(start, mid);
        let right_bounds = child_bounds(mid, end);
        let left_first = match (left_bounds.objective.lo(), right_bounds.objective.lo()) {
            (Some(a), Some(b)) => a <= b,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => true,
        };
        let children = if left_first {
            [((start, mid), left_bounds), ((mid, end), right_bounds)]
        } else {
            [((mid, end), right_bounds), ((start, mid), left_bounds)]
        };
        for (range, bounds) in children {
            visit(spec, prepared, range, bounds, state)?;
        }
        Ok(())
    }

    let root_bounds = if budget > 1 {
        prepared.box_bounds(0, budget, prepared.grids.len() == 1)
    } else {
        None
    };
    if budget > 0 {
        let bounds = if budget == 1 {
            prepared.subrange_bounds(0, budget)
        } else {
            capital_margin_subrange_bounds_from_box(
                root_bounds.as_ref(),
                &prepared.decision_objectives[..budget],
            )
        };
        visit(
            spec,
            prepared,
            (0, budget),
            bounds,
            &mut CapitalMarginBnbState {
                best: &mut best,
                priced: &mut priced,
                pruned: &mut pruned,
                uncertified: &mut uncertified,
            },
        )?;
    }
    report_from_best(
        spec,
        prepared,
        best,
        priced,
        pruned,
        uncertified,
        root_bounds,
    )
}

pub fn pfe_multiplier_interval_v15(
    profile: RegulatoryProfileV15,
    v: CapitalCertifiedIntervalV15,
    collateral: CapitalCertifiedIntervalV15,
    addon: CapitalCertifiedIntervalV15,
) -> CapitalCertifiedIntervalV15 {
    let numerator = v.sub_interval(collateral);
    let Some(addon_lo) = addon.lo() else {
        return CapitalCertifiedIntervalV15::Uncertified;
    };
    let Some(addon_hi) = addon.hi() else {
        return CapitalCertifiedIntervalV15::Uncertified;
    };
    if addon_lo <= 0.0 {
        if addon_lo == 0.0 && addon_hi == 0.0 && numerator.is_certified() {
            let (
                CapitalCertifiedIntervalV15::Finite { lo: v_lo, hi: v_hi },
                CapitalCertifiedIntervalV15::Finite { lo: c_lo, hi: c_hi },
            ) = (v, collateral)
            else {
                return CapitalCertifiedIntervalV15::Uncertified;
            };
            return if v_hi < c_lo {
                CapitalCertifiedIntervalV15::point(profile.pfe_floor())
            } else if v_lo >= c_hi {
                CapitalCertifiedIntervalV15::point(1.0)
            } else {
                CapitalCertifiedIntervalV15::Uncertified
            };
        }
        return CapitalCertifiedIntervalV15::Uncertified;
    }
    let denominator = CapitalCertifiedIntervalV15::point(2.0)
        * CapitalCertifiedIntervalV15::point(profile.pfe_gamma())
        * addon;
    let ratio = numerator.div_interval(denominator);
    let CapitalCertifiedIntervalV15::Finite { lo, hi } = ratio else {
        return CapitalCertifiedIntervalV15::Uncertified;
    };
    if lo >= 0.0 {
        return CapitalCertifiedIntervalV15::point(1.0);
    }
    // min(1, floor + gamma * exp(x)) saturates at x = 0.
    let exponential = CapitalCertifiedIntervalV15::raw(lo, hi.min(0.0)).exp();
    let floor = CapitalCertifiedIntervalV15::point(profile.pfe_floor());
    let gamma = CapitalCertifiedIntervalV15::point(profile.pfe_gamma());
    let raw = floor.add_interval(gamma.mul_interval(exponential));
    match raw {
        CapitalCertifiedIntervalV15::Finite { lo, hi } => {
            CapitalCertifiedIntervalV15::raw(lo.min(1.0).next_down(), hi.min(1.0).next_up())
        }
        CapitalCertifiedIntervalV15::Uncertified => CapitalCertifiedIntervalV15::Uncertified,
    }
}

pub fn verify_capital_interval_enclosure_v15(
    interval: CapitalCertifiedIntervalV15,
    value: f64,
) -> bool {
    interval.contains(value)
}

fn hull_f64<const VALIDATED: bool>(values: &[f64]) -> CapitalCertifiedIntervalV15 {
    // Immutable prepared coordinates and decision costs have already passed validation.
    debug_assert!(!VALIDATED || values.iter().all(|value| value.is_finite()));
    if let [value] = values {
        return CapitalCertifiedIntervalV15::finite(*value, *value);
    }
    // Independent lanes permit SIMD min/max reductions without reassociating arithmetic.
    let mut lo = [f64::INFINITY; 4];
    let mut hi = [f64::NEG_INFINITY; 4];
    let mut valid = [true; 4];
    let (chunks, tail) = values.as_chunks::<4>();
    for chunk in chunks {
        for (lane, &value) in chunk.iter().enumerate() {
            if !VALIDATED {
                valid[lane] &= value.abs() <= f64::MAX;
            }
            if value < lo[lane] {
                lo[lane] = value;
            }
            if value > hi[lane] {
                hi[lane] = value;
            }
        }
    }
    for &value in tail {
        if !VALIDATED {
            valid[0] &= value.abs() <= f64::MAX;
        }
        if value < lo[0] {
            lo[0] = value;
        }
        if value > hi[0] {
            hi[0] = value;
        }
    }
    if VALIDATED || valid.into_iter().all(|valid| valid) {
        CapitalCertifiedIntervalV15::finite(
            lo.into_iter().fold(f64::INFINITY, f64::min),
            hi.into_iter().fold(f64::NEG_INFINITY, f64::max),
        )
    } else {
        CapitalCertifiedIntervalV15::Uncertified
    }
}

#[derive(Clone, Debug)]
struct SaCcrCapitalBoxBoundsV15 {
    required_capital: CapitalCertifiedIntervalV15,
    per_csa_capital: Vec<CapitalCertifiedIntervalV15>,
    cap_infeasible: bool,
}

#[derive(Clone, Debug)]
struct CapitalMarginSubrangeBoundsV15 {
    capital: CapitalCertifiedIntervalV15,
    objective: CapitalCertifiedIntervalV15,
    cap_infeasible: bool,
}

struct CapitalMarginBnbState<'a> {
    best: &'a mut Option<(usize, CapitalMarginCandidateV15)>,
    priced: &'a mut usize,
    pruned: &'a mut usize,
    uncertified: &'a mut usize,
}

fn nonneg_max_zero(interval: CapitalCertifiedIntervalV15) -> CapitalCertifiedIntervalV15 {
    match interval {
        CapitalCertifiedIntervalV15::Finite { lo: _, hi } if hi <= 0.0 => {
            CapitalCertifiedIntervalV15::point(0.0)
        }
        CapitalCertifiedIntervalV15::Finite { lo, hi } => {
            let lower = if lo <= 0.0 {
                0.0
            } else {
                lo.next_down().max(0.0)
            };
            CapitalCertifiedIntervalV15::raw(lower, hi.next_up())
        }
        CapitalCertifiedIntervalV15::Uncertified => CapitalCertifiedIntervalV15::Uncertified,
    }
}

fn max_interval(
    left: CapitalCertifiedIntervalV15,
    right: CapitalCertifiedIntervalV15,
) -> CapitalCertifiedIntervalV15 {
    match (left, right) {
        (
            CapitalCertifiedIntervalV15::Finite {
                lo: left_lo,
                hi: left_hi,
            },
            CapitalCertifiedIntervalV15::Finite {
                lo: right_lo,
                hi: right_hi,
            },
        ) => CapitalCertifiedIntervalV15::raw(
            left_lo.max(right_lo).next_down(),
            left_hi.max(right_hi).next_up(),
        ),
        _ => CapitalCertifiedIntervalV15::Uncertified,
    }
}

fn sqr_nonneg(interval: CapitalCertifiedIntervalV15) -> CapitalCertifiedIntervalV15 {
    match interval {
        CapitalCertifiedIntervalV15::Finite { lo, hi } => {
            let upper = lo.abs().max(hi.abs());
            if !upper.is_finite() {
                return CapitalCertifiedIntervalV15::Uncertified;
            }
            if upper == 0.0 {
                return CapitalCertifiedIntervalV15::point(0.0);
            }
            let lower = if lo <= 0.0 && hi >= 0.0 {
                0.0
            } else if lo > 0.0 {
                lo * lo
            } else {
                hi * hi
            };
            let upper = upper * upper;
            if !lower.is_finite() || !upper.is_finite() {
                CapitalCertifiedIntervalV15::Uncertified
            } else {
                CapitalCertifiedIntervalV15::raw(lower.next_down().max(0.0), upper.next_up())
            }
        }
        CapitalCertifiedIntervalV15::Uncertified => CapitalCertifiedIntervalV15::Uncertified,
    }
}

fn sqrt_nonneg(interval: CapitalCertifiedIntervalV15) -> CapitalCertifiedIntervalV15 {
    match nonneg_max_zero(interval) {
        CapitalCertifiedIntervalV15::Finite { lo, hi: 0.0 } => {
            CapitalCertifiedIntervalV15::point(lo)
        }
        CapitalCertifiedIntervalV15::Finite { lo, hi } => {
            CapitalCertifiedIntervalV15::raw(lo.sqrt().next_down().max(0.0), hi.sqrt().next_up())
        }
        CapitalCertifiedIntervalV15::Uncertified => CapitalCertifiedIntervalV15::Uncertified,
    }
}

fn step_down(mut value: f64, steps: usize) -> f64 {
    for _ in 0..steps {
        value = value.next_down();
    }
    value
}

fn step_up(mut value: f64, steps: usize) -> f64 {
    for _ in 0..steps {
        value = value.next_up();
    }
    value
}

fn scalar_maturity_factor(tau: f64, margined: bool, mpor: f64) -> f64 {
    if margined {
        1.5 * (mpor / 250.0).sqrt()
    } else {
        tau.clamp(10.0 / 250.0, 1.0).sqrt()
    }
}

fn scalar_option_delta(kind: u8, sign: f64, vol: f64, tau: f64, f: f64, k: f64) -> f64 {
    if kind == 1 << SaCcrOptionKindV15::Linear as u8 {
        return sign;
    }
    let bought = kind
        & ((1 << SaCcrOptionKindV15::BoughtCall as u8)
            | (1 << SaCcrOptionKindV15::BoughtPut as u8))
        != 0;
    let call = kind
        & ((1 << SaCcrOptionKindV15::BoughtCall as u8) | (1 << SaCcrOptionKindV15::SoldCall as u8))
        != 0;
    let st = vol.max(0.0) * tau.max(10.0 / 250.0).sqrt();
    let phi = if call { 1.0 } else { -1.0 };
    if st <= 1e-14 {
        return if bought { phi } else { -phi };
    }
    let d1 = ((f.max(1e-300) / k.max(1e-300)).ln() + 0.5 * st * st) / st;
    let delta = (d1 * phi).norm_cdf() * phi;
    if bought { delta } else { -delta }
}

fn validate_box_spec_scalars(spec: &SaCcrCapitalV15Spec<f64>) -> bool {
    if (spec.netting_sets.is_empty() && spec.frtb_positions.is_empty())
        || !spec.capital_ratio_requirement.is_finite()
        || spec.capital_ratio_requirement < 0.0
        || !spec.kva_hurdle_rate.is_finite()
        || spec.kva_hurdle_rate < 0.0
        || !spec.kva_horizon_years.is_finite()
        || spec.kva_horizon_years < 0.0
        || !spec.kva_discount_factor.is_finite()
        || spec.kva_discount_factor < 0.0
    {
        return false;
    }
    if [
        spec.caps.max_total_ead,
        spec.caps.max_total_rwa,
        spec.caps.max_leverage_exposure,
    ]
    .into_iter()
    .any(|cap| cap.is_some_and(|value| !value.is_finite() || value < 0.0))
    {
        return false;
    }
    for netting_set in &spec.netting_sets {
        if netting_set.netting_set_id.trim().is_empty()
            || netting_set.counterparty_id.trim().is_empty()
            || !netting_set.cva_bucket_risk_weight.is_finite()
            || netting_set.cva_bucket_risk_weight < 0.0
            || !netting_set.counterparty_rw_ccr.is_finite()
            || netting_set.counterparty_rw_ccr < 0.0
            || !netting_set.effective_maturity_years.is_finite()
            || netting_set.effective_maturity_years < 0.0
        {
            return false;
        }
        for trade in &netting_set.trades {
            if trade.trade_id.trim().is_empty()
                || trade.netting_set_id != netting_set.netting_set_id
                || trade.hedging_set.trim().is_empty()
                || trade.risk_factor_id.trim().is_empty()
                || !trade.adjusted_notional_reporting.is_finite()
                || trade.adjusted_notional_reporting < 0.0
                || !trade.supervisory_delta_sign.is_finite()
                || !trade.option_underlying_price.is_finite()
                || !trade.mtm_reporting.is_finite()
                || !trade.start_years.is_finite()
                || !trade.end_years.is_finite()
                || trade.start_years < 0.0
                || trade.end_years < trade.start_years
            {
                return false;
            }
            if !matches!(trade.option_kind, SaCcrOptionKindV15::Linear)
                && (trade.option_underlying_price <= 0.0
                    || !trade.option_strike.is_finite()
                    || trade.option_strike <= 0.0)
            {
                return false;
            }
            if trade
                .option_volatility_override
                .is_some_and(|value| !value.is_finite() || value < 0.0)
            {
                return false;
            }
        }
        if let Some(margin) = &netting_set.margin
            && (!margin.collateral_held_reporting.is_finite()
                || !margin.threshold_reporting.is_finite()
                || !margin.mta_reporting.is_finite()
                || !margin.nica_reporting.is_finite()
                || margin.threshold_reporting < 0.0
                || margin.mta_reporting < 0.0
                || margin.mpor_business_days < 10)
        {
            return false;
        }
    }
    for position in &spec.frtb_positions {
        if position.position_id.trim().is_empty()
            || position.obligor_id.trim().is_empty()
            || !position.bucket_risk_weight.is_finite()
            || position.bucket_risk_weight < 0.0
            || !position.lgd.is_finite()
            || !(0.0..=1.0).contains(&position.lgd)
            || !position.notional_or_face.is_finite()
            || position.notional_or_face < 0.0
            || !position.market_value.is_finite()
            || !position.rrao_notional.is_finite()
            || !position.rrao_exotic_weight.is_finite()
            || !(0.0..=0.01).contains(&position.rrao_exotic_weight)
        {
            return false;
        }
    }
    true
}

fn validate_box_spec(spec: &SaCcrCapitalV15Spec<f64>, require_identifiers: bool) -> bool {
    if !validate_box_spec_scalars(spec) {
        return false;
    }
    if !require_identifiers {
        return true;
    }
    // Borrow identifiers during the one-time topology pass.  The sets are
    // intentionally &str sets: no String cloning is needed for validation.
    let mut set_ids = BTreeSet::<&str>::new();
    let mut trade_ids = BTreeSet::<&str>::new();
    for netting_set in &spec.netting_sets {
        if !set_ids.insert(netting_set.netting_set_id.as_str()) {
            return false;
        }
        for trade in &netting_set.trades {
            if !trade_ids.insert(trade.trade_id.as_str()) {
                return false;
            }
        }
    }
    let mut position_ids = BTreeSet::<&str>::new();
    for position in &spec.frtb_positions {
        if !position_ids.insert(position.position_id.as_str()) {
            return false;
        }
    }
    !set_ids.is_empty() || !trade_ids.is_empty() || !position_ids.is_empty()
}

fn static_topology_matches(
    first: &SaCcrCapitalV15Spec<f64>,
    other: &SaCcrCapitalV15Spec<f64>,
) -> bool {
    if first.profile != other.profile
        || first.netting_sets.len() != other.netting_sets.len()
        || first.frtb_positions.len() != other.frtb_positions.len()
    {
        return false;
    }
    for (left, right) in first.netting_sets.iter().zip(&other.netting_sets) {
        if left.netting_set_id != right.netting_set_id
            || left.counterparty_id != right.counterparty_id
            || left.margin.as_ref().map(|margin| margin.margined)
                != right.margin.as_ref().map(|margin| margin.margined)
            || left.trades.len() != right.trades.len()
        {
            return false;
        }
        for (left_trade, right_trade) in left.trades.iter().zip(&right.trades) {
            if left_trade.trade_id != right_trade.trade_id
                || left_trade.netting_set_id != right_trade.netting_set_id
                || left_trade.asset_class != right_trade.asset_class
                || left_trade.hedging_set != right_trade.hedging_set
                || left_trade.risk_factor_id != right_trade.risk_factor_id
                || left_trade.credit_or_equity_rating_bucket
                    != right_trade.credit_or_equity_rating_bucket
            {
                return false;
            }
        }
    }
    first
        .frtb_positions
        .iter()
        .zip(&other.frtb_positions)
        .all(|(left, right)| {
            left.position_id == right.position_id
                && left.obligor_id == right.obligor_id
                && left.is_long_credit_exposure == right.is_long_credit_exposure
        })
}

#[derive(Clone, Copy, Debug)]
enum CompiledTradeKindV15 {
    InterestRate(usize),
    ForeignExchange(usize),
    Other(usize, usize),
}

#[derive(Clone, Copy, Debug)]
struct CompiledTradeTopologyV15 {
    kind: CompiledTradeKindV15,
    supervisory_factor: f64,
    input_offset: usize,
    option_column: usize,
}

#[derive(Clone, Debug)]
struct CompiledOtherGroupV15 {
    correlation: f64,
    risk_factor_count: usize,
    entity_offset: usize,
}

#[derive(Clone, Debug)]
struct CompiledNettingSetTopologyV15 {
    netting_set_id: String,
    counterparty_index: usize,
    margined: bool,
    ir_count: usize,
    fx_count: usize,
    ir_offset: usize,
    fx_offset: usize,
    input_offset: usize,
    other_groups: Vec<CompiledOtherGroupV15>,
    trades: Vec<CompiledTradeTopologyV15>,
}

#[derive(Clone, Copy, Debug)]
struct CompiledFrtbPositionTopologyV15 {
    obligor_index: usize,
    is_long: bool,
    input_offset: usize,
}

#[derive(Clone, Debug)]
struct CompiledCapitalGridV15 {
    profile: RegulatoryProfileV15,
    netting_sets: Vec<CompiledNettingSetTopologyV15>,
    frtb_positions: Vec<CompiledFrtbPositionTopologyV15>,
    counterparties: usize,
    obligors: usize,
    candidates: usize,
    numeric_len: usize,
    // Each raw coordinate occupies numeric[column * candidates..(column + 1) * candidates].
    numeric: Vec<f64>,
    // One-hot enum coordinates make range presence masks a contiguous OR reduction.
    option_kinds: Vec<u8>,
}

fn probe_effective_netting_set_weights(
    profile: RegulatoryProfileV15,
    raw_rw_ccr: f64,
    raw_cva_rw: f64,
) -> Option<(f64, f64)> {
    // The checked regulatory mappings canonicalize either sign of zero.
    let raw_rw_ccr = if raw_rw_ccr == 0.0 { 0.0 } else { raw_rw_ccr };
    let raw_cva_rw = if raw_cva_rw == 0.0 { 0.0 } else { raw_cva_rw };
    let report = try_evaluate_sa_ccr_capital_v15(&SaCcrCapitalV15Spec {
        profile,
        capital_ratio_requirement: 0.0,
        kva_hurdle_rate: 0.0,
        kva_horizon_years: 0.0,
        kva_discount_factor: 1.0,
        netting_sets: vec![SaCcrNettingSetSpecV15 {
            netting_set_id: "probe".into(),
            counterparty_id: "probe".into(),
            cva_bucket_risk_weight: raw_cva_rw,
            counterparty_rw_ccr: raw_rw_ccr,
            effective_maturity_years: 1.0,
            margin: None,
            trades: vec![SaCcrTradeV15 {
                trade_id: "probe".into(),
                netting_set_id: "probe".into(),
                asset_class: SaCcrAssetClassV15::ForeignExchange,
                hedging_set: "probe".into(),
                risk_factor_id: "probe".into(),
                credit_or_equity_rating_bucket: 0,
                adjusted_notional_reporting: 0.0,
                supervisory_delta_sign: 1.0,
                option_kind: SaCcrOptionKindV15::Linear,
                option_underlying_price: 1.0,
                option_strike: 1.0,
                option_volatility_override: None,
                start_years: 0.0,
                end_years: 1.0,
                mtm_reporting: 1.0,
            }],
        }],
        frtb_positions: Vec::new(),
        caps: SaCcrCapitalCapsV15 {
            max_total_ead: None,
            max_total_rwa: None,
            max_leverage_exposure: None,
        },
    })
    .ok()?;
    let df = RegulatoryProfileV15::cva_maturity_discount_factor(1.0);
    let rw_ccr = if raw_rw_ccr == 0.0 {
        raw_rw_ccr
    } else {
        report.ccr_rwa / report.total_ead
    };
    let cva_rw = if raw_cva_rw == 0.0 {
        raw_cva_rw
    } else {
        report.ba_cva_capital
            / (profile.cva_discount_scalar() * (report.total_ead / profile.alpha()) * df)
    };
    // Inverting a rounded charge can lose one ULP. Recover the input or a
    // canonical NFRA coefficient only when it reproduces the probe bit-for-bit.
    let canonical = [0.75, 0.40, 0.007, 0.025, 0.035];
    let rw_ccr = std::iter::once(raw_rw_ccr)
        .chain(canonical.into_iter().filter(|_| raw_rw_ccr != 0.0))
        .find(|w| (report.total_ead * w).to_bits() == report.ccr_rwa.to_bits())
        .unwrap_or(rw_ccr);
    let cva_rw = std::iter::once(raw_cva_rw)
        .chain(canonical.into_iter().filter(|_| raw_cva_rw != 0.0))
        .find(|w| {
            let sc = (report.total_ead / profile.alpha()) * (w * df);
            (profile.cva_discount_scalar() * (sc * sc * 0.25 + sc * sc * 0.75).sqrt()).to_bits()
                == report.ba_cva_capital.to_bits()
        })
        .unwrap_or(cva_rw);
    (rw_ccr.is_finite() && cva_rw.is_finite()).then_some((rw_ccr, cva_rw))
}

fn scalar_max(a: f64, b: f64, nondiff: &mut bool) -> f64 {
    if a > b {
        a
    } else if b > a {
        b
    } else {
        *nondiff = true;
        a
    }
}

fn scalar_sqrt_nonnegative(x: f64, nondiff: &mut bool) -> f64 {
    if x < 0.0 {
        *nondiff = true;
        0.0
    } else if x == 0.0 {
        0.0
    } else {
        x.sqrt()
    }
}

impl CompiledNettingSetTopologyV15 {
    fn scalar_addon(&self, profile: RegulatoryProfileV15, numeric: &[f64]) -> (f64, bool) {
        let mut addon = 0.0;
        let mut nondiff = false;
        for hs in 0..self.ir_count {
            let values = &numeric[self.ir_offset + hs * 3..self.ir_offset + hs * 3 + 3];
            let q = values[0] * values[0]
                + values[1] * values[1]
                + values[2] * values[2]
                + 1.4 * values[0] * values[1]
                + 1.4 * values[1] * values[2]
                + 0.6 * values[0] * values[2];
            addon += scalar_sqrt_nonnegative(q, &mut nondiff)
                * profile.supervisory_factor(SaCcrAssetClassV15::InterestRate, 0);
        }
        for amount in &numeric[self.fx_offset..self.fx_offset + self.fx_count] {
            addon +=
                amount.abs() * profile.supervisory_factor(SaCcrAssetClassV15::ForeignExchange, 0);
        }
        for group in &self.other_groups {
            let entities =
                &numeric[group.entity_offset..group.entity_offset + group.risk_factor_count];
            let sum_e = entities.iter().fold(0.0, |sum, e| sum + e);
            let sum_e_sq = entities.iter().fold(0.0, |sum, e| sum + e * e);
            let rho = group.correlation;
            let q = (sum_e * rho) * (sum_e * rho) + sum_e_sq * (1.0 - rho * rho);
            addon += scalar_sqrt_nonnegative(q, &mut nondiff);
        }
        (addon, nondiff)
    }
}

impl CompiledCapitalGridV15 {
    #[inline]
    fn values<const N: usize>(&self, offset: usize, index: usize) -> [f64; N] {
        std::array::from_fn(|column| self.numeric[(offset + column) * self.candidates + index])
    }

    fn cva_scale(&self, topology: &CompiledNettingSetTopologyV15, index: usize) -> f64 {
        let [cva_rw, maturity] = self.values::<2>(topology.input_offset + 1, index);
        cva_rw * maturity * RegulatoryProfileV15::cva_maturity_discount_factor(maturity)
    }

    fn evaluate(&self, index: usize) -> Result<SaCcrCapitalV15Report<f64>, CapitalMarginErrorV15> {
        self.evaluate_inner::<true>(index)
    }

    fn evaluate_candidate_fast(&self, index: usize) -> Result<(f64, bool), CapitalMarginErrorV15> {
        let report = self.evaluate_inner::<false>(index)?;
        Ok((report.required_capital, report.cap_status.is_feasible()))
    }

    // Both paths preserve the checked engine's floating-point operation order.
    // Only the winner materializes strings and netting-set reports.
    fn evaluate_inner<const REPORT: bool>(
        &self,
        index: usize,
    ) -> Result<SaCcrCapitalV15Report<f64>, CapitalMarginErrorV15> {
        let [ratio, hurdle, horizon, discount, cap_ead, cap_rwa, cap_lev] =
            self.values::<7>(0, index);
        let mut reports = Vec::with_capacity(if REPORT { self.netting_sets.len() } else { 0 });
        let mut numeric_stack = [0.0; 32];
        let mut numeric_heap;
        let numeric = if self.numeric_len <= numeric_stack.len() {
            &mut numeric_stack[..self.numeric_len]
        } else {
            numeric_heap = vec![0.0; self.numeric_len];
            numeric_heap.as_mut_slice()
        };
        let mut total_rc = 0.0;
        let mut total_pfe = 0.0;
        let mut total_ead = 0.0;
        let mut ccr_rwa = 0.0;
        let mut cva_stack = [0.0; 8];
        let mut cva_heap;
        let cva_by_cp = if self.counterparties <= cva_stack.len() {
            &mut cva_stack[..self.counterparties]
        } else {
            cva_heap = vec![0.0; self.counterparties];
            cva_heap.as_mut_slice()
        };
        let mut nondiff = false;
        for topology in &self.netting_sets {
            let [
                rw_ccr,
                cva_rw,
                maturity,
                collateral,
                threshold,
                mta,
                nica,
                mpor,
            ] = self.values::<8>(topology.input_offset, index);
            let mut v = 0.0;
            for trade in &topology.trades {
                let [notional, sign, f, k, vol, start, end, mtm] =
                    self.values::<8>(trade.input_offset, index);
                let kind = self.option_kinds[trade.option_column * self.candidates + index];
                let tau = end - start;
                let amount = notional
                    * scalar_option_delta(kind, sign, vol, tau, f, k)
                    * scalar_maturity_factor(tau, topology.margined, mpor);
                let (bucket, amount) = match trade.kind {
                    CompiledTradeKindV15::InterestRate(hs) => {
                        let bucket = if end < 1.0 {
                            0
                        } else if end <= 5.0 {
                            1
                        } else {
                            2
                        };
                        (topology.ir_offset + hs * 3 + bucket, amount)
                    }
                    CompiledTradeKindV15::ForeignExchange(hs) => (topology.fx_offset + hs, amount),
                    CompiledTradeKindV15::Other(group, rf) => (
                        topology.other_groups[group].entity_offset + rf,
                        amount * trade.supervisory_factor,
                    ),
                };
                numeric[bucket] += amount;
                v += mtm;
            }
            let (addon, mut ns_nondiff) = topology.scalar_addon(self.profile, numeric);
            let net_vm = v - collateral;
            let rc = if topology.margined {
                scalar_max(
                    scalar_max(net_vm, threshold + mta - nica, &mut ns_nondiff),
                    0.0,
                    &mut ns_nondiff,
                )
            } else {
                scalar_max(net_vm, 0.0, &mut ns_nondiff)
            };
            let floor = self.profile.pfe_floor();
            let gamma = self.profile.pfe_gamma();
            let multiplier = if addon == 0.0 {
                if net_vm < 0.0 {
                    floor
                } else {
                    ns_nondiff |= net_vm == 0.0;
                    1.0
                }
            } else {
                let argument = net_vm / (2.0 * gamma * addon);
                if argument > 700.0 {
                    1.0
                } else {
                    let raw = floor + gamma * argument.exp();
                    if raw >= 1.0 {
                        ns_nondiff |= raw == 1.0;
                        1.0
                    } else {
                        raw
                    }
                }
            };
            let pfe = multiplier * addon;
            let ead = self.profile.alpha() * (rc + pfe);
            let rwa = ead * rw_ccr;
            let cva_term = (ead / self.profile.alpha())
                * (cva_rw
                    * maturity
                    * RegulatoryProfileV15::cva_maturity_discount_factor(maturity));
            if addon < 0.0 || ![addon, ead, rwa, cva_term].iter().all(|v| v.is_finite()) {
                return Err(CapitalMarginErrorV15::Capital(
                    "non-finite SA-CCR output".into(),
                ));
            }
            total_rc += rc;
            total_pfe += pfe;
            total_ead += ead;
            ccr_rwa += rwa;
            cva_by_cp[topology.counterparty_index] += cva_term;
            nondiff |= ns_nondiff;
            if REPORT {
                reports.push(SaCcrNettingSetReportV15 {
                    netting_set_id: topology.netting_set_id.clone(),
                    net_mtm_v: v,
                    net_collateral_c: collateral,
                    replacement_cost: rc,
                    addon_aggregate: addon,
                    multiplier,
                    pfe,
                    ead,
                    ccr_rwa: rwa,
                    non_differentiable: ns_nondiff,
                });
            }
        }
        let mut sum_sc = 0.0;
        let mut sum_sc_sq = 0.0;
        for &sc in cva_by_cp.iter() {
            sum_sc += sc;
            sum_sc_sq += sc * sc;
        }
        let ba_cva = if self.counterparties == 0 {
            0.0
        } else {
            self.profile.cva_discount_scalar()
                * scalar_sqrt_nonnegative(sum_sc * sum_sc * 0.25 + sum_sc_sq * 0.75, &mut nondiff)
        };
        let mut obligor_stack = [(0.0, 0.0); 8];
        let mut obligor_heap;
        let by_obligor = if self.obligors <= obligor_stack.len() {
            &mut obligor_stack[..self.obligors]
        } else {
            obligor_heap = vec![(0.0, 0.0); self.obligors];
            obligor_heap.as_mut_slice()
        };
        let mut rrao = 0.0;
        for topology in &self.frtb_positions {
            let [weight, lgd, notional, market, rrao_notional, rrao_weight] =
                self.values::<6>(topology.input_offset, index);
            let jtd = scalar_max(notional * lgd + market, 0.0, &mut nondiff) * weight;
            let (long, short) = &mut by_obligor[topology.obligor_index];
            if topology.is_long {
                *long += jtd;
            } else {
                *short += jtd;
            }
            rrao += rrao_notional.abs() * rrao_weight;
        }
        let mut drc = 0.0;
        for &(long, short) in by_obligor.iter() {
            let total = long + short;
            if total == 0.0 {
                continue;
            }
            let raw_ratio = long / total;
            nondiff |= raw_ratio == 1.0;
            let hedge_ratio = raw_ratio.min(1.0);
            drc += scalar_max(long - hedge_ratio * short, 0.0, &mut nondiff);
        }
        let market_rwa = (drc + rrao) * 12.5;
        let cva_rwa = ba_cva * 12.5;
        let total_rwa = ccr_rwa + cva_rwa + market_rwa;
        let leverage_exposure = total_ead + drc + rrao;
        let required_capital = total_rwa * ratio;
        let kva_charge = (discount * (hurdle * horizon)) * required_capital;
        let mut cap_check = |value: f64, limit: f64| {
            if limit.is_finite() {
                nondiff |= (value - limit).abs() <= f64::EPSILON * limit.abs().max(1.0);
                value <= limit
            } else {
                true
            }
        };
        let cap_status = SaCcrCapStatusV15 {
            ead_ok: cap_check(total_ead, cap_ead),
            rwa_ok: cap_check(total_rwa, cap_rwa),
            leverage_ok: cap_check(leverage_exposure, cap_lev),
        };
        if ![
            total_rc,
            total_pfe,
            total_ead,
            ccr_rwa,
            ba_cva,
            cva_rwa,
            drc,
            rrao,
            market_rwa,
            total_rwa,
            leverage_exposure,
            required_capital,
            kva_charge,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(CapitalMarginErrorV15::Capital(
                "non-finite capital output".into(),
            ));
        }
        Ok(SaCcrCapitalV15Report {
            profile: self.profile,
            netting_sets: reports,
            total_rc,
            total_pfe,
            total_ead,
            ccr_rwa,
            ba_cva_capital: ba_cva,
            cva_rwa,
            frtb_drc_capital: drc,
            frtb_rrao_capital: rrao,
            market_rwa,
            total_rwa,
            leverage_exposure,
            required_capital,
            kva_charge,
            cap_status,
            non_differentiable: nondiff,
        })
    }
}

fn clamp_interval(
    interval: CapitalCertifiedIntervalV15,
    lower: f64,
    upper: f64,
) -> CapitalCertifiedIntervalV15 {
    match interval {
        CapitalCertifiedIntervalV15::Finite { lo, hi } => {
            CapitalCertifiedIntervalV15::raw(lo.clamp(lower, upper), hi.clamp(lower, upper))
        }
        CapitalCertifiedIntervalV15::Uncertified => CapitalCertifiedIntervalV15::Uncertified,
    }
}

fn option_d1_interval(
    log_moneyness: CapitalCertifiedIntervalV15,
    st: CapitalCertifiedIntervalV15,
) -> CapitalCertifiedIntervalV15 {
    use CapitalCertifiedIntervalV15 as Iv;
    let (Iv::Finite { lo: l, hi: h }, Iv::Finite { lo: a, hi: b }) = (log_moneyness, st) else {
        return Iv::Uncertified;
    };
    if a <= 0.0 || !(0.5 * b * b).is_finite() {
        return Iv::Uncertified;
    }
    let endpoint =
        |log: f64, st: f64| Iv::point(log) / Iv::point(st) + Iv::point(0.5) * Iv::point(st);
    // d1 increases with L. For L <= 0 it increases with st; for L > 0
    // it is convex, with its only stationary point at st = sqrt(2L).
    let lower = if l <= 0.0 {
        endpoint(l, a).lo()
    } else {
        let root = (Iv::point(2.0) * Iv::point(l)).sqrt();
        match (root.lo(), root.hi()) {
            (Some(lo), Some(hi)) if hi >= a && lo <= b => Some(lo),
            (Some(_), Some(_)) => endpoint(l, a)
                .lo()
                .zip(endpoint(l, b).lo())
                .map(|(x, y)| x.min(y)),
            _ => None,
        }
    };
    let upper = if h <= 0.0 {
        endpoint(h, b).hi()
    } else {
        endpoint(h, a)
            .hi()
            .zip(endpoint(h, b).hi())
            .map(|(x, y)| x.max(y))
    };
    let (Some(lower), Some(upper)) = (lower, upper) else {
        return Iv::Uncertified;
    };
    // Cover the checked scalar's ((L + 0.5*st*st) / st) rounding,
    // including cancellation near d1 = 0, rather than just widening d1 in ULPs.
    let scale = Iv::point(l.abs().max(h.abs())) / Iv::point(a) + Iv::point(0.5) * Iv::point(b);
    let Some(error) = (scale * Iv::point(16.0 * f64::EPSILON)).hi() else {
        return Iv::Uncertified;
    };
    Iv::raw(lower.sub_outward_down(error), upper.add_outward_up(error))
}

fn option_probability_interval(
    underlying: CapitalCertifiedIntervalV15,
    strike: CapitalCertifiedIntervalV15,
    st: CapitalCertifiedIntervalV15,
    call: bool,
) -> CapitalCertifiedIntervalV15 {
    use CapitalCertifiedIntervalV15 as Iv;
    let ratio =
        clamp_interval(underlying, 1e-300, f64::MAX) / clamp_interval(strike, 1e-300, f64::MAX);
    let Iv::Finite { lo, hi } = ratio else {
        return Iv::raw(0.0, 1.0);
    };
    if lo <= 0.0 {
        return Iv::raw(0.0, 1.0);
    }
    let log = Iv::raw(step_down(lo.ln(), 4), step_up(hi.ln(), 4));
    let d1 = option_d1_interval(log, st);
    let d1 = if call { d1 } else { Iv::point(0.0) - d1 };
    match d1 {
        Iv::Finite { lo, hi } => Iv::raw(
            step_down(lo.norm_cdf(), 8).max(0.0),
            step_up(hi.norm_cdf(), 8).min(1.0),
        ),
        Iv::Uncertified => Iv::raw(0.0, 1.0),
    }
}

fn cva_scale_interval(
    weight: CapitalCertifiedIntervalV15,
    maturity: CapitalCertifiedIntervalV15,
) -> CapitalCertifiedIntervalV15 {
    use CapitalCertifiedIntervalV15 as Iv;
    let Iv::Finite { lo, hi } = clamp_interval(maturity, 0.0, f64::MAX) else {
        return Iv::Uncertified;
    };
    let scale = |m: Iv, polynomial: bool| {
        let x = Iv::point(0.05) * m;
        let df = if polynomial {
            Iv::point(1.0) - Iv::point(0.025) * m + x * x / Iv::point(6.0)
                - x * x * x / Iv::point(24.0)
        } else {
            (Iv::point(1.0) - (Iv::point(0.0) - x).exp()) / x
        };
        weight * m * df
    };
    if hi <= 1e-4 {
        scale(Iv::raw(lo, hi), true)
    } else if lo > 1e-4 {
        scale(Iv::raw(lo, hi), false)
    } else {
        scale(Iv::raw(lo, 1e-4), true).hull(scale(Iv::raw(1e-4, hi), false))
    }
}

impl CompiledCapitalGridV15 {
    fn option_kind_mask(&self, trade: &CompiledTradeTopologyV15, start: usize, end: usize) -> u8 {
        let offset = trade.option_column * self.candidates;
        self.option_kinds[offset + start..offset + end]
            .iter()
            .fold(0, |mask, &kind| mask | kind)
    }

    fn trade_delta_interval(
        &self,
        trade: &CompiledTradeTopologyV15,
        start: usize,
        end: usize,
        tau: CapitalCertifiedIntervalV15,
        mask: u8,
    ) -> CapitalCertifiedIntervalV15 {
        use CapitalCertifiedIntervalV15 as Iv;
        let linear = 1 << SaCcrOptionKindV15::Linear as u8;
        let sign = if mask & linear != 0 {
            self.hull(trade.input_offset + 1, start, end)
        } else {
            Iv::Uncertified
        };
        if mask == linear {
            return sign;
        }
        let vol = clamp_interval(self.hull(trade.input_offset + 4, start, end), 0.0, f64::MAX);
        let st = vol * sqrt_nonneg(clamp_interval(tau, 10.0 / 250.0, f64::MAX));
        let (st_lo, st_hi) = match st {
            Iv::Finite { lo, hi } => (lo.max(0.0), hi),
            Iv::Uncertified => {
                return if mask & linear != 0 {
                    sign.hull(Iv::raw(-1.0, 1.0))
                } else {
                    Iv::raw(-1.0, 1.0)
                };
            }
        };
        let f = self.hull(trade.input_offset + 2, start, end);
        // Linear strikes may be unused NaNs/infinities; every other column was validated.
        let k = hull_f64::<false>(self.column(trade.input_offset + 3, start, end));
        let mut result = (mask & linear != 0).then_some(sign);
        for kind in [
            SaCcrOptionKindV15::BoughtCall,
            SaCcrOptionKindV15::SoldCall,
            SaCcrOptionKindV15::BoughtPut,
            SaCcrOptionKindV15::SoldPut,
        ] {
            if mask & (1 << kind as u8) == 0 {
                continue;
            }
            let call = matches!(
                kind,
                SaCcrOptionKindV15::BoughtCall | SaCcrOptionKindV15::SoldCall
            );
            let positive = matches!(
                kind,
                SaCcrOptionKindV15::BoughtCall | SaCcrOptionKindV15::SoldPut
            );
            let probability = if st_hi <= 1e-14 {
                Iv::point(1.0)
            } else {
                let probability =
                    option_probability_interval(f, k, Iv::raw(st_lo.max(1e-14), st_hi), call);
                if st_lo <= 1e-14 {
                    probability.hull(Iv::point(1.0))
                } else {
                    probability
                }
            };
            let delta = if positive {
                probability
            } else {
                Iv::point(0.0) - probability
            };
            result = Some(result.map_or(delta, |current| current.hull(delta)));
        }
        result.unwrap_or(Iv::Uncertified)
    }

    fn accumulate_trade_intervals(
        &self,
        topology: &CompiledNettingSetTopologyV15,
        start: usize,
        end: usize,
        numeric: &mut [CapitalCertifiedIntervalV15],
    ) -> CapitalCertifiedIntervalV15 {
        use CapitalCertifiedIntervalV15 as Iv;
        let mut v = Iv::point(0.0);
        let margined_maturity = if topology.margined {
            Iv::point(1.5)
                * sqrt_nonneg(self.hull(topology.input_offset + 7, start, end) / Iv::point(250.0))
        } else {
            Iv::point(0.0)
        };
        for trade in &topology.trades {
            let mask = self.option_kind_mask(trade, start, end);
            let needs_tau = !topology.margined || mask != 1 << SaCcrOptionKindV15::Linear as u8;
            let end_years =
                if needs_tau || matches!(trade.kind, CompiledTradeKindV15::InterestRate(_)) {
                    self.hull(trade.input_offset + 6, start, end)
                } else {
                    Iv::point(0.0)
                };
            let tau = if needs_tau {
                end_years - self.hull(trade.input_offset + 5, start, end)
            } else {
                Iv::point(0.0)
            };
            let maturity = if topology.margined {
                margined_maturity
            } else {
                sqrt_nonneg(clamp_interval(tau, 10.0 / 250.0, 1.0))
            };
            let delta = self.trade_delta_interval(trade, start, end, tau, mask);
            let amount = self.hull(trade.input_offset, start, end) * delta * maturity;
            v = v + self.hull(trade.input_offset + 7, start, end);
            match trade.kind {
                CompiledTradeKindV15::InterestRate(hs) => {
                    let Iv::Finite { lo, hi } = end_years else {
                        return Iv::Uncertified;
                    };
                    let present = [lo < 1.0, hi >= 1.0 && lo <= 5.0, hi > 5.0];
                    let amount = if present.into_iter().filter(|&yes| yes).count() > 1 {
                        match amount {
                            Iv::Finite { lo, hi } => Iv::raw(lo.min(0.0), hi.max(0.0)),
                            Iv::Uncertified => Iv::Uncertified,
                        }
                    } else {
                        amount
                    };
                    for (bucket, present) in present.into_iter().enumerate() {
                        if present {
                            let slot = &mut numeric[topology.ir_offset + hs * 3 + bucket];
                            *slot = *slot + amount;
                        }
                    }
                }
                CompiledTradeKindV15::ForeignExchange(hs) => {
                    let slot = &mut numeric[topology.fx_offset + hs];
                    *slot = *slot + amount;
                }
                CompiledTradeKindV15::Other(group, rf) => {
                    let slot = &mut numeric[topology.other_groups[group].entity_offset + rf];
                    *slot = *slot + amount * Iv::point(trade.supervisory_factor);
                }
            }
        }
        v
    }
}

fn write_columns<const N: usize>(
    numeric: &mut [f64],
    candidates: usize,
    index: usize,
    offset: usize,
    values: [f64; N],
) {
    for (column, value) in values.into_iter().enumerate() {
        numeric[(offset + column) * candidates + index] = value;
    }
}

impl CompiledCapitalGridV15 {
    fn compile(specs: &[SaCcrCapitalV15Spec<f64>]) -> Option<Self> {
        let first = specs.first()?;
        if !validate_box_spec(first, true) {
            return None;
        }
        for other in specs.iter().skip(1) {
            // All identifiers and topology are inherited from the validated
            // first spec, so this pass only checks scalar inputs.
            if !validate_box_spec_scalars(other) || !static_topology_matches(first, other) {
                return None;
            }
        }

        let mut counterparty_ids = BTreeSet::<&str>::new();
        for netting_set in &first.netting_sets {
            counterparty_ids.insert(netting_set.counterparty_id.as_str());
        }
        let counterparty_ids = counterparty_ids.into_iter().collect::<Vec<_>>();
        let mut netting_sets = Vec::with_capacity(first.netting_sets.len());
        let mut numeric_len = 0usize;
        let mut input_len = 7usize;
        let mut option_columns = 0usize;
        for netting_set in &first.netting_sets {
            let input_offset = input_len;
            input_len = input_len.checked_add(8)?;
            let counterparty_index = counterparty_ids
                .iter()
                .position(|id| *id == netting_set.counterparty_id.as_str())?;
            let mut ir_ids = BTreeSet::<&str>::new();
            let mut fx_ids = BTreeSet::<&str>::new();
            let mut other_ids = BTreeSet::<(SaCcrAssetClassV15, &str)>::new();
            for trade in &netting_set.trades {
                match trade.asset_class {
                    SaCcrAssetClassV15::InterestRate => {
                        ir_ids.insert(trade.hedging_set.as_str());
                    }
                    SaCcrAssetClassV15::ForeignExchange => {
                        fx_ids.insert(trade.hedging_set.as_str());
                    }
                    asset_class => {
                        other_ids.insert((asset_class, trade.hedging_set.as_str()));
                    }
                }
            }
            let ir_ids = ir_ids.into_iter().collect::<Vec<_>>();
            let fx_ids = fx_ids.into_iter().collect::<Vec<_>>();
            let other_ids = other_ids.into_iter().collect::<Vec<_>>();
            let mut other_groups = Vec::with_capacity(other_ids.len());
            let mut risk_factor_ids = Vec::with_capacity(other_ids.len());
            for (asset_class, hedging_set) in &other_ids {
                let mut risk_factors = BTreeSet::<&str>::new();
                for trade in &netting_set.trades {
                    if trade.asset_class == *asset_class && trade.hedging_set == *hedging_set {
                        risk_factors.insert(trade.risk_factor_id.as_str());
                    }
                }
                other_groups.push(CompiledOtherGroupV15 {
                    correlation: first.profile.correlation(*asset_class),
                    risk_factor_count: risk_factors.len(),
                    entity_offset: 0,
                });
                risk_factor_ids.push(risk_factors.into_iter().collect::<Vec<_>>());
            }
            let ir_offset = numeric_len;
            numeric_len = numeric_len.saturating_add(ir_ids.len().saturating_mul(3));
            let fx_offset = numeric_len;
            numeric_len = numeric_len.saturating_add(fx_ids.len());
            for group in &mut other_groups {
                group.entity_offset = numeric_len;
                numeric_len = numeric_len.saturating_add(group.risk_factor_count);
            }
            let mut trades = Vec::with_capacity(netting_set.trades.len());
            for trade in &netting_set.trades {
                let kind = match trade.asset_class {
                    SaCcrAssetClassV15::InterestRate => CompiledTradeKindV15::InterestRate(
                        ir_ids
                            .iter()
                            .position(|id| *id == trade.hedging_set.as_str())?,
                    ),
                    SaCcrAssetClassV15::ForeignExchange => CompiledTradeKindV15::ForeignExchange(
                        fx_ids
                            .iter()
                            .position(|id| *id == trade.hedging_set.as_str())?,
                    ),
                    asset_class => {
                        let group_index = other_ids.iter().position(|(class, set)| {
                            *class == asset_class && *set == trade.hedging_set.as_str()
                        })?;
                        let risk_factor_index = risk_factor_ids[group_index]
                            .binary_search(&trade.risk_factor_id.as_str())
                            .ok()?;
                        CompiledTradeKindV15::Other(group_index, risk_factor_index)
                    }
                };
                trades.push(CompiledTradeTopologyV15 {
                    kind,
                    input_offset: input_len,
                    option_column: option_columns,
                    supervisory_factor: first.profile.supervisory_factor(
                        trade.asset_class,
                        trade.credit_or_equity_rating_bucket,
                    ),
                });
                input_len = input_len.checked_add(8)?;
                option_columns = option_columns.checked_add(1)?;
            }
            let margined = netting_set
                .margin
                .as_ref()
                .is_some_and(|margin| margin.margined);
            netting_sets.push(CompiledNettingSetTopologyV15 {
                netting_set_id: netting_set.netting_set_id.clone(),
                counterparty_index,
                margined,
                input_offset,
                ir_count: ir_ids.len(),
                fx_count: fx_ids.len(),
                ir_offset,
                fx_offset,
                other_groups,
                trades,
            });
        }

        let mut obligor_ids = BTreeSet::<&str>::new();
        for position in &first.frtb_positions {
            obligor_ids.insert(position.obligor_id.as_str());
        }
        let obligor_ids = obligor_ids.into_iter().collect::<Vec<_>>();
        let mut frtb_positions = Vec::with_capacity(first.frtb_positions.len());
        for position in &first.frtb_positions {
            frtb_positions.push(CompiledFrtbPositionTopologyV15 {
                obligor_index: obligor_ids
                    .iter()
                    .position(|id| *id == position.obligor_id.as_str())?,
                is_long: position.is_long_credit_exposure,
                input_offset: input_len,
            });
            input_len = input_len.checked_add(6)?;
        }

        let candidates = specs.len();
        let mut numeric = vec![0.0; input_len.checked_mul(candidates)?];
        let mut option_kinds = vec![0; option_columns.checked_mul(candidates)?];
        let mut weights = Vec::<((f64, f64), (f64, f64))>::new();
        for (index, spec) in specs.iter().enumerate() {
            write_columns(
                &mut numeric,
                candidates,
                index,
                0,
                [
                    spec.capital_ratio_requirement,
                    spec.kva_hurdle_rate,
                    spec.kva_horizon_years,
                    spec.kva_discount_factor,
                    spec.caps.max_total_ead.unwrap_or(f64::INFINITY),
                    spec.caps.max_total_rwa.unwrap_or(f64::INFINITY),
                    spec.caps.max_leverage_exposure.unwrap_or(f64::INFINITY),
                ],
            );
            for (netting_set, topology) in spec.netting_sets.iter().zip(&netting_sets) {
                let raw = (
                    netting_set.counterparty_rw_ccr,
                    netting_set.cva_bucket_risk_weight,
                );
                let (rw_ccr, cva_rw) = if let Some((_, effective)) =
                    weights.iter().find(|(key, _)| {
                        key.0.to_bits() == raw.0.to_bits() && key.1.to_bits() == raw.1.to_bits()
                    }) {
                    *effective
                } else {
                    let effective =
                        probe_effective_netting_set_weights(spec.profile, raw.0, raw.1)?;
                    weights.push((raw, effective));
                    effective
                };
                let margin = netting_set.margin.as_ref();
                write_columns(
                    &mut numeric,
                    candidates,
                    index,
                    topology.input_offset,
                    [
                        rw_ccr,
                        cva_rw,
                        netting_set.effective_maturity_years,
                        margin.map_or(0.0, |m| m.collateral_held_reporting),
                        margin.map_or(0.0, |m| m.threshold_reporting),
                        margin.map_or(0.0, |m| m.mta_reporting),
                        margin.map_or(0.0, |m| m.nica_reporting),
                        margin.map_or(0.0, |m| m.mpor_business_days as f64),
                    ],
                );
                for (trade, topology) in netting_set.trades.iter().zip(&topology.trades) {
                    write_columns(
                        &mut numeric,
                        candidates,
                        index,
                        topology.input_offset,
                        [
                            trade.adjusted_notional_reporting,
                            trade.supervisory_delta_sign,
                            trade.option_underlying_price,
                            trade.option_strike,
                            trade.option_volatility_override.unwrap_or(0.0),
                            trade.start_years,
                            trade.end_years,
                            trade.mtm_reporting,
                        ],
                    );
                    option_kinds[topology.option_column * candidates + index] =
                        1 << trade.option_kind as u8;
                }
            }
            for (position, topology) in spec.frtb_positions.iter().zip(&frtb_positions) {
                write_columns(
                    &mut numeric,
                    candidates,
                    index,
                    topology.input_offset,
                    [
                        position.bucket_risk_weight,
                        position.lgd,
                        position.notional_or_face,
                        position.market_value,
                        position.rrao_notional,
                        position.rrao_exotic_weight,
                    ],
                );
            }
        }
        Some(Self {
            profile: first.profile,
            netting_sets,
            frtb_positions,
            counterparties: counterparty_ids.len(),
            obligors: obligor_ids.len(),
            candidates,
            numeric_len,
            numeric,
            option_kinds,
        })
    }

    fn column(&self, column: usize, start: usize, end: usize) -> &[f64] {
        let offset = column * self.candidates;
        &self.numeric[offset + start..offset + end]
    }

    fn hull(&self, column: usize, start: usize, end: usize) -> CapitalCertifiedIntervalV15 {
        hull_f64::<true>(self.column(column, start, end))
    }

    fn box_bounds_range(
        &self,
        start: usize,
        end: usize,
        need_per_csa: bool,
    ) -> Option<SaCcrCapitalBoxBoundsV15> {
        if start >= end || end > self.candidates {
            return None;
        }
        let ratio_iv = self.hull(0, start, end);
        let zero = CapitalCertifiedIntervalV15::point(0.0);
        let mut numeric_stack = [zero; 32];
        let mut numeric_heap;
        let numeric = if self.numeric_len <= numeric_stack.len() {
            &mut numeric_stack[..self.numeric_len]
        } else {
            numeric_heap = vec![zero; self.numeric_len];
            numeric_heap.as_mut_slice()
        };
        let mut total_ead = zero;
        let mut ccr_rwa = zero;
        let mut cva_stack = [zero; 8];
        let mut cva_heap;
        let cva_by_cp = if self.counterparties <= cva_stack.len() {
            &mut cva_stack[..self.counterparties]
        } else {
            cva_heap = vec![zero; self.counterparties];
            cva_heap.as_mut_slice()
        };
        let mut per_csa_capital = Vec::with_capacity(if need_per_csa {
            self.netting_sets.len()
        } else {
            0
        });
        for topology in &self.netting_sets {
            let column = |offset| self.hull(topology.input_offset + offset, start, end);
            let rw_iv = column(0);
            let cva_scale_iv = cva_scale_interval(column(1), column(2));
            let c_iv = column(3);
            let threshold_iv = if topology.margined {
                column(4) + column(5) - column(6)
            } else {
                zero
            };
            let v_iv = self.accumulate_trade_intervals(topology, start, end, numeric);
            let net_vm_iv = v_iv.sub_interval(c_iv);
            let rc_iv = if topology.margined {
                nonneg_max_zero(max_interval(net_vm_iv, threshold_iv))
            } else {
                nonneg_max_zero(net_vm_iv)
            };

            let mut addon_iv = zero;
            for hs_idx in 0..topology.ir_count {
                let offset = topology.ir_offset + hs_idx * 3;
                let buckets = &numeric[offset..offset + 3];
                let q = sqr_nonneg(buckets[0])
                    .add_interval(sqr_nonneg(buckets[1]))
                    .add_interval(sqr_nonneg(buckets[2]))
                    .add_interval(
                        CapitalCertifiedIntervalV15::point(1.4)
                            .mul_interval(buckets[0])
                            .mul_interval(buckets[1]),
                    )
                    .add_interval(
                        CapitalCertifiedIntervalV15::point(1.4)
                            .mul_interval(buckets[1])
                            .mul_interval(buckets[2]),
                    )
                    .add_interval(
                        CapitalCertifiedIntervalV15::point(0.6)
                            .mul_interval(buckets[0])
                            .mul_interval(buckets[2]),
                    );
                addon_iv = addon_iv.add_interval(
                    sqrt_nonneg(q).mul_interval(CapitalCertifiedIntervalV15::point(
                        self.profile
                            .supervisory_factor(SaCcrAssetClassV15::InterestRate, 0),
                    )),
                );
            }
            for hs_idx in 0..topology.fx_count {
                let amount = numeric[topology.fx_offset + hs_idx];
                addon_iv = addon_iv.add_interval(
                    amount
                        .abs_interval()
                        .mul_interval(CapitalCertifiedIntervalV15::point(
                            self.profile
                                .supervisory_factor(SaCcrAssetClassV15::ForeignExchange, 0),
                        )),
                );
            }
            for group in &topology.other_groups {
                let mut sum_e = zero;
                let mut sum_e_sq = zero;
                for rf_idx in 0..group.risk_factor_count {
                    let entity = numeric[group.entity_offset + rf_idx];
                    sum_e = sum_e.add_interval(entity);
                    sum_e_sq = sum_e_sq.add_interval(sqr_nonneg(entity));
                }
                let rho = CapitalCertifiedIntervalV15::point(group.correlation);
                let q = sqr_nonneg(sum_e.mul_interval(rho)).add_interval(sum_e_sq.mul_interval(
                    CapitalCertifiedIntervalV15::point(1.0).sub_interval(sqr_nonneg(rho)),
                ));
                addon_iv = addon_iv.add_interval(sqrt_nonneg(q));
            }
            let addon_iv = nonneg_max_zero(addon_iv);
            // Signed bucket hulls can include zero. The multiplier remains in
            // [floor, 1] there, without dividing by a box containing zero.
            let pfe_iv = if addon_iv.lo() == Some(0.0) {
                addon_iv * CapitalCertifiedIntervalV15::raw(self.profile.pfe_floor(), 1.0)
            } else {
                sa_ccr_pfe_interval_v15(self.profile, v_iv, c_iv, addon_iv)
            };
            let pfe_iv = nonneg_max_zero(pfe_iv);
            let rc_plus_pfe = nonneg_max_zero(rc_iv.add_interval(pfe_iv));
            let ead_k =
                CapitalCertifiedIntervalV15::point(self.profile.alpha()).mul_interval(rc_plus_pfe);
            let rwa_k = ead_k.mul_interval(rw_iv);
            total_ead = total_ead.add_interval(ead_k);
            ccr_rwa = ccr_rwa.add_interval(rwa_k);
            if need_per_csa {
                per_csa_capital.push(rwa_k.mul_interval(ratio_iv));
            }
            let cva_term =
                (ead_k / CapitalCertifiedIntervalV15::point(self.profile.alpha())) * cva_scale_iv;
            let cp = topology.counterparty_index;
            cva_by_cp[cp] = cva_by_cp[cp].add_interval(cva_term);
        }

        let mut sum_sc = CapitalCertifiedIntervalV15::point(0.0);
        let mut sum_sc_sq = CapitalCertifiedIntervalV15::point(0.0);
        for value in cva_by_cp.iter().copied() {
            sum_sc = sum_sc.add_interval(value);
            sum_sc_sq = sum_sc_sq.add_interval(sqr_nonneg(value));
        }
        let ba_cva = if cva_by_cp.is_empty() {
            CapitalCertifiedIntervalV15::point(0.0)
        } else {
            CapitalCertifiedIntervalV15::point(self.profile.cva_discount_scalar()).mul_interval(
                sqrt_nonneg(
                    sqr_nonneg(sum_sc)
                        .mul_interval(CapitalCertifiedIntervalV15::point(0.25))
                        .add_interval(
                            sum_sc_sq.mul_interval(CapitalCertifiedIntervalV15::point(0.75)),
                        ),
                ),
            )
        };

        let mut obligor_stack = [(zero, zero); 8];
        let mut obligor_heap;
        let by_obligor = if self.obligors <= obligor_stack.len() {
            &mut obligor_stack[..self.obligors]
        } else {
            obligor_heap = vec![(zero, zero); self.obligors];
            obligor_heap.as_mut_slice()
        };
        let mut rrao = CapitalCertifiedIntervalV15::point(0.0);
        for topology in &self.frtb_positions {
            let column = |offset| self.hull(topology.input_offset + offset, start, end);
            let jtd = nonneg_max_zero(column(2) * column(1) + column(3)) * column(0);
            let jtd = nonneg_max_zero(jtd);
            let rrao_term = column(4).abs_interval() * column(5);
            let (long, short) = &mut by_obligor[topology.obligor_index];
            if topology.is_long {
                *long = long.add_interval(jtd);
            } else {
                *short = short.add_interval(jtd);
            }
            rrao = rrao.add_interval(rrao_term);
        }
        let mut drc = CapitalCertifiedIntervalV15::point(0.0);
        for &(long, short) in by_obligor.iter() {
            let long = nonneg_max_zero(long);
            let short = nonneg_max_zero(short);
            let (
                CapitalCertifiedIntervalV15::Finite { lo: l_lo, hi: l_hi },
                CapitalCertifiedIntervalV15::Finite { lo: s_lo, hi: s_hi },
            ) = (long, short)
            else {
                return None;
            };
            if l_hi == 0.0 {
                continue;
            }
            let o_lo = if l_lo == 0.0 {
                0.0
            } else {
                step_down(l_lo * (l_lo / (l_lo + s_hi).next_up()), 4).max(0.0)
            };
            // Divide first: squaring would overflow/underflow for otherwise valid JTDs.
            let denominator = (l_hi + s_lo).next_down();
            let o_hi = if denominator <= 0.0 {
                l_hi
            } else {
                step_up(l_hi * (l_hi / denominator), 4)
            };
            if !o_lo.is_finite() || !o_hi.is_finite() {
                return None;
            }
            let error = (8.0 * f64::EPSILON * l_hi).next_up();
            drc = drc.add_interval(CapitalCertifiedIntervalV15::raw(
                (o_lo - error).next_down().max(0.0),
                (o_hi + error).next_up(),
            ));
        }
        let cva_rwa = ba_cva.mul_interval(CapitalCertifiedIntervalV15::point(12.5));
        let market_rwa = drc
            .add_interval(rrao)
            .mul_interval(CapitalCertifiedIntervalV15::point(12.5));
        let total_rwa = ccr_rwa.add_interval(cva_rwa).add_interval(market_rwa);
        let leverage_exposure = total_ead.add_interval(drc).add_interval(rrao);
        let required_capital = total_rwa.mul_interval(ratio_iv);
        let cap_limits = |which: usize| {
            let maximum = self
                .column(4 + which, start, end)
                .iter()
                .copied()
                .fold(0.0, f64::max);
            maximum.is_finite().then_some(maximum)
        };
        let cap_infeasible = [
            (cap_limits(0), total_ead),
            (cap_limits(1), total_rwa),
            (cap_limits(2), leverage_exposure),
        ]
        .into_iter()
        .any(|(limit, interval)| {
            limit.is_some() && interval.lo().is_some_and(|lo| lo > limit.unwrap())
        });
        Some(SaCcrCapitalBoxBoundsV15 {
            required_capital,
            per_csa_capital,
            cap_infeasible,
        })
    }
}

fn sa_ccr_capital_box_bounds_v15(
    specs: &[SaCcrCapitalV15Spec<f64>],
) -> Option<SaCcrCapitalBoxBoundsV15> {
    CompiledCapitalGridV15::compile(specs)?.box_bounds_range(0, specs.len(), false)
}

fn capital_margin_subrange_bounds_from_box(
    bounds: Option<&SaCcrCapitalBoxBoundsV15>,
    objectives: &[f64],
) -> CapitalMarginSubrangeBoundsV15 {
    let Some(bounds) = bounds else {
        return CapitalMarginSubrangeBoundsV15 {
            capital: CapitalCertifiedIntervalV15::Uncertified,
            objective: CapitalCertifiedIntervalV15::Uncertified,
            cap_infeasible: false,
        };
    };
    CapitalMarginSubrangeBoundsV15 {
        capital: bounds.required_capital,
        objective: bounds.required_capital + hull_f64::<true>(objectives),
        cap_infeasible: bounds.cap_infeasible,
    }
}

fn capital_margin_subrange_bounds_v15(
    specs: &[SaCcrCapitalV15Spec<f64>],
    decisions: &[CapitalMarginDecisionV15],
) -> CapitalMarginSubrangeBoundsV15 {
    if decisions.is_empty()
        || (specs.len() != 1 && specs.len() != decisions.len())
        || decisions
            .iter()
            .any(|decision| !decision.objective_total.is_finite() || decision.objective_total < 0.0)
    {
        return CapitalMarginSubrangeBoundsV15 {
            capital: CapitalCertifiedIntervalV15::Uncertified,
            objective: CapitalCertifiedIntervalV15::Uncertified,
            cap_infeasible: false,
        };
    }
    let objectives: Vec<_> = decisions
        .iter()
        .map(|decision| decision.objective_total)
        .collect();
    capital_margin_subrange_bounds_from_box(
        sa_ccr_capital_box_bounds_v15(specs).as_ref(),
        &objectives,
    )
}

/// Compute a sound outward-rounded objective enclosure for a contiguous
/// decision subcube.  An uncertified result is intentionally conservative:
/// branch-and-bound must split the node rather than prune it.
pub fn capital_margin_subrange_interval_v15(
    specs: &[SaCcrCapitalV15Spec<f64>],
    decisions: &[CapitalMarginDecisionV15],
) -> CapitalCertifiedIntervalV15 {
    capital_margin_subrange_bounds_v15(specs, decisions).objective
}

pub fn capital_margin_interval_lower_bound_v15(
    spec: &SaCcrCapitalV15Spec<f64>,
) -> Result<CapitalCertifiedIntervalV15, CapitalMarginErrorV15> {
    sa_ccr_capital_box_bounds_v15(std::slice::from_ref(spec))
        .map(|bounds| bounds.required_capital)
        .filter(|interval| interval.is_certified())
        .ok_or_else(|| CapitalMarginErrorV15::Capital("capital interval is uncertified".into()))
}

pub fn sa_ccr_pfe_interval_v15(
    profile: RegulatoryProfileV15,
    net_mtm: CapitalCertifiedIntervalV15,
    collateral: CapitalCertifiedIntervalV15,
    addon: CapitalCertifiedIntervalV15,
) -> CapitalCertifiedIntervalV15 {
    let addon = nonneg_max_zero(addon);
    let multiplier = pfe_multiplier_interval_v15(profile, net_mtm, collateral, addon);
    multiplier.mul_interval(addon)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ql_xva::sa_ccr_capital_v15::FrtbJumpToDefaultPositionV15;

    #[test]
    fn exponential_enclosures_reject_underflow_and_overflow() {
        type Iv = CapitalCertifiedIntervalV15;
        for interval in [
            Iv::point(-1000.0),
            Iv::point(-730.0),
            Iv::raw(-730.0, 0.0),
            Iv::point(710.0),
            Iv::point(f64::MAX.ln()),
            Iv::Uncertified,
            Iv::Finite { lo: 1.0, hi: 0.0 },
            Iv::Finite {
                lo: f64::NEG_INFINITY,
                hi: 0.0,
            },
            Iv::Finite {
                lo: 0.0,
                hi: f64::INFINITY,
            },
            Iv::Finite {
                lo: f64::NAN,
                hi: 0.0,
            },
            Iv::Finite {
                lo: 0.0,
                hi: f64::NAN,
            },
        ] {
            assert!(interval.exp().is_uncertified(), "{interval:?}");
        }
        for (lo, hi) in [(-50.0_f64, 2.5_f64), (-708.0, 709.0)] {
            assert_eq!(
                Iv::raw(lo, hi).exp(),
                Iv::raw(
                    lo.exp().next_down().next_down(),
                    hi.exp().next_up().next_up()
                )
            );
        }
        for zero in [0.0, -0.0] {
            assert_eq!(Iv::point(zero).exp(), Iv::point(1.0));
        }
        assert!(cva_scale_interval(Iv::point(0.02), Iv::point(20_000.0)).is_uncertified());
    }

    #[test]
    fn hulls_and_monotone_endpoint_fast_paths_preserve_bits() {
        let zero = CapitalCertifiedIntervalV15::point(0.0);
        assert_eq!(hull_f64::<false>(&[0.0; 8]), zero);
        assert!(hull_f64::<false>(&[0.0, f64::NAN, 0.0]).is_uncertified());
        let intervals = [
            zero,
            CapitalCertifiedIntervalV15::point(-0.0),
            CapitalCertifiedIntervalV15::raw(f64::from_bits(1), f64::MIN_POSITIVE),
            CapitalCertifiedIntervalV15::raw(0.5, 2.0),
            CapitalCertifiedIntervalV15::raw(f64::MAX / 2.0, f64::MAX),
            CapitalCertifiedIntervalV15::raw(-f64::MIN_POSITIVE, -f64::from_bits(1)),
            CapitalCertifiedIntervalV15::raw(-2.0, -0.5),
            CapitalCertifiedIntervalV15::raw(-2.0, 2.0),
            CapitalCertifiedIntervalV15::raw(-f64::MAX, -f64::MAX / 2.0),
        ];
        let bits = |interval: CapitalCertifiedIntervalV15| {
            (
                interval.lo().map(f64::to_bits),
                interval.hi().map(f64::to_bits),
            )
        };
        for left in intervals {
            for right in intervals {
                let (a, b) = (left.lo().unwrap(), left.hi().unwrap());
                let (c, d) = (right.lo().unwrap(), right.hi().unwrap());
                let expected = endpoint_bounds(
                    [
                        mul_outward_down(a, c),
                        mul_outward_down(a, d),
                        mul_outward_down(b, c),
                        mul_outward_down(b, d),
                    ],
                    [
                        mul_outward_up(a, c),
                        mul_outward_up(a, d),
                        mul_outward_up(b, c),
                        mul_outward_up(b, d),
                    ],
                );
                assert_eq!(bits(left.mul_interval(right)), bits(expected));
                if c > 0.0 {
                    let expected = endpoint_bounds(
                        [
                            div_outward_down(a, c),
                            div_outward_down(a, d),
                            div_outward_down(b, c),
                            div_outward_down(b, d),
                        ],
                        [
                            div_outward_up(a, c),
                            div_outward_up(a, d),
                            div_outward_up(b, c),
                            div_outward_up(b, d),
                        ],
                    );
                    assert_eq!(bits(left.div_interval(right)), bits(expected));
                }
            }
        }
    }

    #[test]
    fn zero_interval_addition_and_subtraction_are_exact_and_validate_operands() {
        type Iv = CapitalCertifiedIntervalV15;
        for zero in [Iv::point(0.0), Iv::point(-0.0)] {
            for interval in [
                zero,
                Iv::raw(-2.0, 3.0),
                Iv::raw(f64::from_bits(1), f64::MIN_POSITIVE),
                Iv::raw(-f64::MAX, f64::MAX),
            ] {
                assert_eq!(zero.add_interval(interval), interval);
                assert_eq!(interval.add_interval(zero), interval);
                assert_eq!(interval.sub_interval(zero), interval);
                assert_eq!(
                    zero.sub_interval(interval),
                    Iv::raw(-interval.hi().unwrap(), -interval.lo().unwrap())
                );
            }
            for invalid in [
                Iv::Uncertified,
                Iv::Finite { lo: 1.0, hi: 0.0 },
                Iv::Finite {
                    lo: f64::NAN,
                    hi: 1.0,
                },
                Iv::Finite {
                    lo: 0.0,
                    hi: f64::NAN,
                },
                Iv::Finite {
                    lo: f64::NEG_INFINITY,
                    hi: 1.0,
                },
                Iv::Finite {
                    lo: 0.0,
                    hi: f64::INFINITY,
                },
            ] {
                assert!(zero.add_interval(invalid).is_uncertified());
                assert!(invalid.add_interval(zero).is_uncertified());
                assert!(zero.sub_interval(invalid).is_uncertified());
                assert!(invalid.sub_interval(zero).is_uncertified());
            }
        }
        assert_eq!(
            Iv::point(1.0).add_interval(Iv::point(2.0)),
            Iv::raw(3.0_f64.next_down(), 3.0_f64.next_up())
        );
        assert_eq!(
            Iv::point(1.0).sub_interval(Iv::point(1.0)),
            Iv::raw(-f64::from_bits(1), f64::from_bits(1))
        );
    }

    fn capital_spec(counterparties: usize, obligors: usize) -> SaCcrCapitalV15Spec<f64> {
        SaCcrCapitalV15Spec {
            profile: RegulatoryProfileV15::BaselIII2023,
            capital_ratio_requirement: 0.08,
            kva_hurdle_rate: 0.05,
            kva_horizon_years: 1.0,
            kva_discount_factor: 1.0,
            netting_sets: (0..counterparties)
                .map(|cp| SaCcrNettingSetSpecV15 {
                    netting_set_id: format!("csa-{cp}"),
                    counterparty_id: format!("cp-{cp}"),
                    cva_bucket_risk_weight: 0.02,
                    counterparty_rw_ccr: 0.65,
                    effective_maturity_years: 1.0,
                    margin: None,
                    trades: (0..counterparties)
                        .map(|rf| SaCcrTradeV15 {
                            trade_id: format!("trade-{cp}-{rf}"),
                            netting_set_id: format!("csa-{cp}"),
                            asset_class: SaCcrAssetClassV15::CreditSingleName,
                            hedging_set: "credit".into(),
                            risk_factor_id: format!("rf-{rf}"),
                            credit_or_equity_rating_bucket: 0,
                            adjusted_notional_reporting: 1_000_000.0 + 10_000.0 * rf as f64,
                            supervisory_delta_sign: if rf % 2 == 0 { 1.0 } else { -1.0 },
                            option_kind: SaCcrOptionKindV15::Linear,
                            option_underlying_price: 1.0,
                            option_strike: 1.0,
                            option_volatility_override: None,
                            start_years: 0.0,
                            end_years: 1.0,
                            mtm_reporting: 20_000.0,
                        })
                        .collect(),
                })
                .collect(),
            frtb_positions: (0..2 * obligors)
                .map(|position| FrtbJumpToDefaultPositionV15 {
                    position_id: format!("position-{position}"),
                    obligor_id: format!("obligor-{}", position / 2),
                    bucket_risk_weight: 0.35,
                    lgd: 0.6,
                    notional_or_face: 1_500_000.0,
                    market_value: 75_000.0,
                    is_long_credit_exposure: position % 2 == 0,
                    rrao_notional: 100_000.0,
                    rrao_exotic_weight: 0.001,
                })
                .collect(),
            caps: SaCcrCapitalCapsV15 {
                max_total_ead: None,
                max_total_rwa: None,
                max_leverage_exposure: None,
            },
        }
    }

    #[test]
    fn exponential_underflow_splits_uncertified_nodes_and_prices_the_exact_winner() {
        use ql_xva::sa_ccr_capital_v15::SaCcrMarginAgreementV15;
        type Iv = CapitalCertifiedIntervalV15;
        let count = 8;
        let specs = (0..count)
            .map(|rank| {
                let mut spec = capital_spec(1, 0);
                let set = &mut spec.netting_sets[0];
                set.margin = Some(SaCcrMarginAgreementV15 {
                    margined: true,
                    collateral_held_reporting: 10_000_000.0,
                    threshold_reporting: 0.0,
                    mta_reporting: 0.0,
                    nica_reporting: 0.0,
                    mpor_business_days: 10,
                });
                set.trades[0].adjusted_notional_reporting -= 50_000.0 * rank as f64;
                let checked = try_evaluate_sa_ccr_capital_v15(&spec).unwrap();
                let set = &checked.netting_sets[0];
                assert!(
                    (set.net_mtm_v - set.net_collateral_c)
                        / (2.0 * spec.profile.pfe_gamma() * set.addon_aggregate)
                        < -800.0
                );
                assert_eq!(set.multiplier.to_bits(), spec.profile.pfe_floor().to_bits());
                let v = Iv::point(set.net_mtm_v);
                let c = Iv::point(set.net_collateral_c);
                let addon = Iv::point(set.addon_aggregate);
                assert!(pfe_multiplier_interval_v15(spec.profile, v, c, addon).is_uncertified());
                assert!(sa_ccr_pfe_interval_v15(spec.profile, v, c, addon).is_uncertified());
                spec
            })
            .collect();
        let decisions = (0..count)
            .map(|rank| CapitalMarginDecisionV15 {
                mixed_radix_rank: rank,
                ..CapitalMarginDecisionV15::default()
            })
            .collect();
        let problem = CapitalMarginBnbSpecV15::new(specs, decisions, count);
        let prepared = prepare_capital_margin_grid_v15(&problem).unwrap();
        assert_eq!(prepared.compiled_grid_count(), 1);
        assert!(
            prepared
                .subrange_bounds(0, count)
                .objective
                .is_uncertified()
        );
        let exhaustive = solve_capital_margin_exhaustive_prepared_v15(&problem, &prepared).unwrap();
        let bnb = solve_capital_margin_bnb_prepared_v15(&problem, &prepared).unwrap();
        exhaustive.validate_against(&bnb).unwrap();
        assert!(exhaustive.financial_bits_equal(&bnb));
        assert_eq!((exhaustive.parity_diff, bnb.parity_diff), (0.0, 0.0));
        assert_eq!(bnb.status, CapitalMarginSearchStatusV15::GlobalGridOptimum);
        assert_eq!(bnb.winning_rank, Some(count - 1));
        assert_eq!(bnb.uncertified_nodes, count - 1);
        assert_eq!((bnb.priced_leaves, bnb.pruned_points), (count, 0));
    }

    #[test]
    fn source_binding_is_exact_for_every_field_word_and_utf8_byte() {
        use ql_xva::sa_ccr_capital_v15::SaCcrMarginAgreementV15;
        for len in 0..80 {
            let original: Vec<_> = (0..len).map(|i| i as u8).collect();
            let matches = |bytes: &[u8]| {
                SourceBindingReaderV15 {
                    words: &[],
                    bytes: &original,
                }
                .bytes(bytes)
            };
            assert!(matches(&original));
            for offset in 0..len {
                let mut changed = original.clone();
                changed[offset] ^= 1;
                assert!(!matches(&changed));
            }
        }
        let mut capital = capital_spec(1, 1);
        capital.netting_sets[0].margin = Some(SaCcrMarginAgreementV15 {
            margined: true,
            collateral_held_reporting: 100.0,
            threshold_reporting: 2.0,
            mta_reporting: 1.0,
            nica_reporting: -0.0,
            mpor_business_days: 10,
        });
        capital.netting_sets[0].trades[0].option_strike = f64::from_bits(0x7ff8_0000_0000_1234);
        capital.netting_sets[0].trades[0].option_volatility_override = Some(-0.0);
        capital.caps = SaCcrCapitalCapsV15 {
            max_total_ead: Some(1e12),
            max_total_rwa: Some(1e12),
            max_leverage_exposure: Some(1e12),
        };
        let decision = CapitalMarginDecisionV15 {
            csa_id: "abcdefgh-人民币-\0-tail".into(),
            compression_lots: vec![0, 1, u32::MAX],
            novation_lots: vec![2, 3],
            objective_total: -0.0,
            ..CapitalMarginDecisionV15::default()
        };
        let problem = CapitalMarginBnbSpecV15::new(vec![capital; 2], vec![decision; 2], 1);
        let prepared = prepare_capital_margin_grid_v15(&problem).unwrap();
        assert!(prepared.check_binding(&problem.clone()).is_ok());
        // Every tape slot is read, including word/tail bytes, embedded NULs and UTF-8.
        for index in 0..prepared.source.words.len() {
            let mut tape = prepared.source.clone();
            tape.words[index] ^= 1;
            assert!(!tape.matches(&problem), "word {index}");
        }
        for index in 0..prepared.source.bytes.len() {
            let mut tape = prepared.source.clone();
            tape.bytes[index] ^= 1;
            assert!(!tape.matches(&problem), "byte {index}");
        }
        macro_rules! changed {
            ($edit:expr) => {{
                let mut changed = problem.clone();
                let edit: fn(&mut CapitalMarginBnbSpecV15) = $edit;
                edit(&mut changed);
                assert!(
                    prepared.check_binding(&changed).is_err(),
                    "{}",
                    stringify!($edit)
                );
            }};
        }
        macro_rules! flipped {
            ($($field:tt)+) => {
                changed!(|p| { let value = &mut p.$($field)+; *value = f64::from_bits(value.to_bits() ^ 1); });
            };
        }
        changed!(|p| p.max_evaluations += 1);
        changed!(|p| {
            p.decisions.pop();
        });
        changed!(|p| {
            p.capital_specs.pop();
        });
        changed!(|p| p.decisions[0].csa_id.replace_range(..1, "z"));
        changed!(|p| p.decisions[0].csa_id.push('x'));
        changed!(|p| p.decisions[0].compression_lots[2] ^= 1);
        changed!(|p| p.decisions[0].compression_lots.push(0));
        changed!(|p| p.decisions[0].novation_lots[1] ^= 1);
        changed!(|p| p.decisions[0].novation_lots.clear());
        changed!(|p| p.decisions[0].fx_hedge_index += 1);
        changed!(|p| p.decisions[0].forward_hedge_index += 1);
        changed!(|p| p.decisions[0].basis_hedge_index += 1);
        changed!(|p| p.decisions[0].cds_hedge_index += 1);
        changed!(|p| p.decisions[0].irs_hedge_index += 1);
        changed!(|p| p.decisions[0].option_hedge_index += 1);
        changed!(|p| p.decisions[0].mixed_radix_rank += 1);
        changed!(|p| p.decisions[0].objective_total = 0.0);
        flipped!(decisions[1].objective_total);
        changed!(|p| p.capital_specs[0].profile = RegulatoryProfileV15::NfraOrder4_2023);
        flipped!(capital_specs[0].capital_ratio_requirement);
        flipped!(capital_specs[0].kva_hurdle_rate);
        flipped!(capital_specs[0].kva_horizon_years);
        flipped!(capital_specs[0].kva_discount_factor);
        changed!(|p| p.capital_specs[0].caps.max_total_ead = None);
        changed!(|p| p.capital_specs[0].caps.max_total_ead = Some(1e12 + 1.0));
        changed!(|p| p.capital_specs[0].caps.max_total_rwa = Some(1e12 + 1.0));
        changed!(|p| p.capital_specs[0].caps.max_leverage_exposure = Some(1e12 + 1.0));
        changed!(|p| p.capital_specs[0].netting_sets.clear());
        changed!(|p| p.capital_specs[0].frtb_positions.clear());
        changed!(|p| p.capital_specs[0].netting_sets[0].netting_set_id.push('x'));
        changed!(|p| p.capital_specs[0].netting_sets[0].counterparty_id.push('x'));
        flipped!(capital_specs[0].netting_sets[0].counterparty_rw_ccr);
        flipped!(capital_specs[0].netting_sets[0].cva_bucket_risk_weight);
        flipped!(capital_specs[0].netting_sets[0].effective_maturity_years);
        changed!(|p| p.capital_specs[0].netting_sets[0].margin = None);
        changed!(|p| p.capital_specs[0].netting_sets[0]
            .margin
            .as_mut()
            .unwrap()
            .margined = false);
        changed!(|p| p.capital_specs[0].netting_sets[0]
            .margin
            .as_mut()
            .unwrap()
            .mpor_business_days += 1);
        flipped!(
            capital_specs[0].netting_sets[0]
                .margin
                .as_mut()
                .unwrap()
                .collateral_held_reporting
        );
        flipped!(
            capital_specs[0].netting_sets[0]
                .margin
                .as_mut()
                .unwrap()
                .threshold_reporting
        );
        flipped!(
            capital_specs[0].netting_sets[0]
                .margin
                .as_mut()
                .unwrap()
                .mta_reporting
        );
        changed!(|p| p.capital_specs[0].netting_sets[0]
            .margin
            .as_mut()
            .unwrap()
            .nica_reporting = 0.0);
        changed!(|p| p.capital_specs[0].netting_sets[0].trades.clear());
        changed!(|p| p.capital_specs[0].netting_sets[0].trades[0]
            .trade_id
            .push('x'));
        changed!(|p| p.capital_specs[0].netting_sets[0].trades[0]
            .netting_set_id
            .push('x'));
        changed!(|p| p.capital_specs[0].netting_sets[0].trades[0]
            .hedging_set
            .push('x'));
        changed!(|p| p.capital_specs[0].netting_sets[0].trades[0]
            .risk_factor_id
            .push('x'));
        changed!(
            |p| p.capital_specs[0].netting_sets[0].trades[0].asset_class =
                SaCcrAssetClassV15::Commodity
        );
        changed!(
            |p| p.capital_specs[0].netting_sets[0].trades[0].credit_or_equity_rating_bucket += 1
        );
        changed!(
            |p| p.capital_specs[0].netting_sets[0].trades[0].option_kind =
                SaCcrOptionKindV15::BoughtPut
        );
        changed!(
            |p| p.capital_specs[0].netting_sets[0].trades[0].option_volatility_override = None
        );
        changed!(
            |p| p.capital_specs[0].netting_sets[0].trades[0].option_volatility_override = Some(0.0)
        );
        flipped!(capital_specs[0].netting_sets[0].trades[0].adjusted_notional_reporting);
        flipped!(capital_specs[0].netting_sets[0].trades[0].supervisory_delta_sign);
        flipped!(capital_specs[0].netting_sets[0].trades[0].option_underlying_price);
        flipped!(capital_specs[0].netting_sets[0].trades[0].option_strike);
        flipped!(capital_specs[0].netting_sets[0].trades[0].start_years);
        flipped!(capital_specs[0].netting_sets[0].trades[0].end_years);
        flipped!(capital_specs[0].netting_sets[0].trades[0].mtm_reporting);
        changed!(|p| p.capital_specs[0].frtb_positions[0].position_id.push('x'));
        changed!(|p| p.capital_specs[0].frtb_positions[0].obligor_id.push('x'));
        changed!(|p| p.capital_specs[0].frtb_positions[0].is_long_credit_exposure = false);
        flipped!(capital_specs[0].frtb_positions[0].bucket_risk_weight);
        flipped!(capital_specs[0].frtb_positions[0].lgd);
        flipped!(capital_specs[0].frtb_positions[0].notional_or_face);
        flipped!(capital_specs[0].frtb_positions[0].market_value);
        flipped!(capital_specs[0].frtb_positions[0].rrao_notional);
        flipped!(capital_specs[0].frtb_positions[0].rrao_exotic_weight);
        flipped!(capital_specs[1].frtb_positions[1].rrao_exotic_weight);
    }

    fn assert_fast_checked_parity(
        grid: &CompiledCapitalGridV15,
        rank: usize,
        spec: &SaCcrCapitalV15Spec<f64>,
    ) {
        let checked = try_evaluate_sa_ccr_capital_v15(spec).unwrap();
        let report = grid.evaluate(rank).unwrap();
        let (capital, feasible) = grid.evaluate_candidate_fast(rank).unwrap();
        assert_eq!(capital.to_bits(), checked.required_capital.to_bits());
        assert_eq!(capital.to_bits(), report.required_capital.to_bits());
        assert_eq!(feasible, checked.cap_status.is_feasible());
        assert_eq!(report.cap_status, checked.cap_status);
        assert_eq!(report.non_differentiable, checked.non_differentiable);
        let totals = |r: &SaCcrCapitalV15Report<f64>| {
            [
                r.total_rc,
                r.total_pfe,
                r.total_ead,
                r.ccr_rwa,
                r.ba_cva_capital,
                r.cva_rwa,
                r.frtb_drc_capital,
                r.frtb_rrao_capital,
                r.market_rwa,
                r.total_rwa,
                r.leverage_exposure,
                r.required_capital,
                r.kva_charge,
            ]
            .map(f64::to_bits)
        };
        assert_eq!(totals(&report), totals(&checked));
        for (a, b) in report.netting_sets.iter().zip(&checked.netting_sets) {
            assert_eq!(a.netting_set_id, b.netting_set_id);
            assert_eq!(a.non_differentiable, b.non_differentiable);
            assert!(equal_bits(&set_financials(a), &set_financials(b)));
        }
    }

    #[test]
    fn raw_columns_and_stack_heap_evaluations_preserve_checked_bits() {
        use ql_xva::sa_ccr_capital_v15::SaCcrMarginAgreementV15;
        let kinds = [
            SaCcrOptionKindV15::Linear,
            SaCcrOptionKindV15::BoughtCall,
            SaCcrOptionKindV15::SoldCall,
            SaCcrOptionKindV15::BoughtPut,
            SaCcrOptionKindV15::SoldPut,
        ];
        let classes = [
            SaCcrAssetClassV15::InterestRate,
            SaCcrAssetClassV15::ForeignExchange,
            SaCcrAssetClassV15::CreditSingleName,
            SaCcrAssetClassV15::CreditIndex,
            SaCcrAssetClassV15::EquitySingleName,
            SaCcrAssetClassV15::EquityIndex,
            SaCcrAssetClassV15::Commodity,
        ];
        for profile in [
            RegulatoryProfileV15::BaselIII2023,
            RegulatoryProfileV15::NfraOrder4_2023,
        ] {
            for (counterparties, obligors) in [(0, 1), (1, 0), (4, 4), (8, 8), (9, 9)] {
                for margin_mode in 0..3 {
                    let specs: Vec<_> = (0..5)
                        .map(|rank| {
                            let mut spec = capital_spec(counterparties, obligors);
                            spec.profile = profile;
                            for set in &mut spec.netting_sets {
                                if rank == 0 {
                                    set.counterparty_rw_ccr = -0.0;
                                    set.cva_bucket_risk_weight = -0.0;
                                }
                                set.effective_maturity_years =
                                    [0.0, 1e-4, 1e-4_f64.next_up(), 1.0, 5.0][rank];
                                if margin_mode > 0 {
                                    set.margin = Some(SaCcrMarginAgreementV15 {
                                        margined: margin_mode == 2,
                                        collateral_held_reporting: 150_000.0 * rank as f64,
                                        threshold_reporting: 100.0,
                                        mta_reporting: 50.0,
                                        nica_reporting: 25.0,
                                        mpor_business_days: 10 + rank,
                                    });
                                }
                                for (slot, trade) in set.trades.iter_mut().enumerate() {
                                    trade.asset_class = classes[slot % classes.len()];
                                    trade.option_kind = kinds[(slot + rank) % kinds.len()];
                                    trade.option_volatility_override =
                                        [None, Some(0.0), Some(1e-15), Some(0.2), Some(4.0)][rank];
                                    trade.start_years = 0.1 * rank as f64;
                                    trade.end_years = [0.5, 1.0, 5.0, 6.0, 12.0][(slot + rank) % 5];
                                    trade.option_underlying_price = 0.5 + 0.3 * rank as f64;
                                    trade.option_strike = 0.8 + 0.02 * slot as f64;
                                    trade.adjusted_notional_reporting += rank as f64 * 100_000.0;
                                    trade.mtm_reporting *= rank as f64 - 2.0;
                                }
                            }
                            for (slot, position) in spec.frtb_positions.iter_mut().enumerate() {
                                position.market_value = if rank < 2 {
                                    -position.notional_or_face * position.lgd - rank as f64
                                } else {
                                    1000.0 * rank as f64
                                };
                                position.rrao_exotic_weight =
                                    if slot % 2 == 0 { 0.0 } else { 0.001 };
                            }
                            let checked = try_evaluate_sa_ccr_capital_v15(&spec).unwrap();
                            spec.caps.max_total_ead = Some(checked.total_ead);
                            spec.caps.max_total_rwa = Some(if rank % 2 == 0 {
                                checked.total_rwa
                            } else {
                                checked.total_rwa.next_down().max(0.0)
                            });
                            spec.caps.max_leverage_exposure = Some(checked.leverage_exposure);
                            spec
                        })
                        .collect();
                    let grid = CompiledCapitalGridV15::compile(&specs).unwrap();
                    for (rank, spec) in specs.iter().enumerate() {
                        assert_fast_checked_parity(&grid, rank, spec);
                        for (topology, set) in grid.netting_sets.iter().zip(&spec.netting_sets) {
                            for (topology, trade) in topology.trades.iter().zip(&set.trades) {
                                assert_eq!(
                                    grid.values::<1>(topology.input_offset, rank)[0].to_bits(),
                                    trade.adjusted_notional_reporting.to_bits()
                                );
                            }
                        }
                    }
                    let bounds = grid.box_bounds_range(0, specs.len(), true).unwrap();
                    for spec in &specs {
                        let checked = try_evaluate_sa_ccr_capital_v15(spec).unwrap();
                        assert!(
                            bounds.required_capital.contains(checked.required_capital),
                            "{bounds:?}, {checked:?}"
                        );
                        for (bound, set) in bounds.per_csa_capital.iter().zip(&checked.netting_sets)
                        {
                            assert!(bound.contains(set.ccr_rwa * spec.capital_ratio_requirement));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn frtb_enclosures_preserve_extreme_scales_and_cancellation() {
        for (long, short) in [
            (f64::from_bits(1), 0.0),
            (1e-180, 0.0),
            (1.0, 1e100),
            (1e160, 0.0),
        ] {
            let mut spec = capital_spec(0, 1);
            for (position, notional) in spec.frtb_positions.iter_mut().zip([long, short]) {
                position.notional_or_face = notional;
                position.market_value = 0.0;
                position.lgd = 1.0;
                position.bucket_risk_weight = 1.0;
                position.rrao_notional = 0.0;
            }
            let grid = CompiledCapitalGridV15::compile(std::slice::from_ref(&spec)).unwrap();
            assert_fast_checked_parity(&grid, 0, &spec);
            let checked = try_evaluate_sa_ccr_capital_v15(&spec).unwrap();
            let bounds = grid.box_bounds_range(0, 1, false).unwrap();
            assert!(
                bounds.required_capital.contains(checked.required_capital),
                "{bounds:?}, {checked:?}"
            );
        }
    }

    #[test]
    fn option_enclosures_cover_convex_stationary_points_and_saturation() {
        type Iv = CapitalCertifiedIntervalV15;
        for (l, h, a, b) in [
            (-5.0, -0.1, 0.01, 4.0),
            (-1.0, 2.0, 0.1, 5.0),
            (2.0, 3.0, 0.5, 4.0),
            (2.0, 2.0, 3.0, 4.0),
            (2.0, 2.0, 0.1, 0.2),
            (-2.0, -2.0, 2.0_f64.next_down(), 2.0_f64.next_up()),
        ] {
            let interval = option_d1_interval(Iv::raw(l, h), Iv::raw(a, b));
            for i in 0..65 {
                for j in 0..65 {
                    let log = l + (h - l) * i as f64 / 64.0;
                    let st = a + (b - a) * j as f64 / 64.0;
                    let d1 = (log + 0.5 * st * st) / st;
                    assert!(
                        interval.contains(d1),
                        "{interval:?}, L={log}, st={st}, d1={d1}"
                    );
                }
            }
        }
        let interior = option_d1_interval(Iv::point(2.0), Iv::raw(0.5, 4.0));
        assert!(interior.contains(2.0));
        assert!(interior.lo().unwrap() > 1.99);
        assert!(interior.hi().unwrap() < 4.26);
        let kinds = [
            SaCcrOptionKindV15::Linear,
            SaCcrOptionKindV15::BoughtCall,
            SaCcrOptionKindV15::SoldCall,
            SaCcrOptionKindV15::BoughtPut,
            SaCcrOptionKindV15::SoldPut,
        ];
        let specs: Vec<_> = (0..50)
            .map(|rank| {
                let mut spec = capital_spec(1, 0);
                let trade = &mut spec.netting_sets[0].trades[0];
                trade.option_kind = kinds[rank % 5];
                if trade.option_kind == SaCcrOptionKindV15::Linear {
                    trade.option_strike = if rank % 2 == 0 {
                        f64::NAN
                    } else {
                        f64::INFINITY
                    };
                }
                trade.option_volatility_override = Some(
                    [
                        0.0,
                        1e-14_f64.next_down(),
                        1e-14,
                        1e-14_f64.next_up(),
                        0.01,
                        0.2,
                        1.0,
                        2.0,
                        4.0,
                        8.0,
                    ][rank / 5],
                );
                trade.option_underlying_price = [0.01, 0.8, 1.0, 2.0, 10.0][rank % 5];
                trade.supervisory_delta_sign = if rank % 2 == 0 { -1.0 } else { 1.0 };
                spec
            })
            .collect();
        let grid = CompiledCapitalGridV15::compile(&specs).unwrap();
        let trade = &grid.netting_sets[0].trades[0];
        for start in 0..specs.len() {
            for end in start + 1..=specs.len() {
                let interval = grid.trade_delta_interval(
                    trade,
                    start,
                    end,
                    Iv::point(1.0),
                    grid.option_kind_mask(trade, start, end),
                );
                for spec in &specs[start..end] {
                    let trade = &spec.netting_sets[0].trades[0];
                    let delta = scalar_option_delta(
                        1 << trade.option_kind as u8,
                        trade.supervisory_delta_sign,
                        trade.option_volatility_override.unwrap_or(0.0),
                        1.0,
                        trade.option_underlying_price,
                        trade.option_strike,
                    );
                    assert!(interval.contains(delta), "{interval:?}, {trade:?}, {delta}");
                }
            }
        }
    }

    #[test]
    fn broadcast_and_heterogeneous_grids_keep_decision_ranges_and_exact_winners() {
        let decisions: Vec<_> = (0..7)
            .map(|rank| CapitalMarginDecisionV15 {
                objective_total: 1e9 * (rank as f64 - 3.0).powi(2),
                mixed_radix_rank: rank,
                ..CapitalMarginDecisionV15::default()
            })
            .collect();
        let capital = capital_spec(1, 1);
        let heterogeneous: Vec<_> = (0..decisions.len())
            .map(|rank| {
                let mut spec = capital_spec(1 + rank % 2, 1);
                spec.profile = if rank % 2 == 0 {
                    RegulatoryProfileV15::BaselIII2023
                } else {
                    RegulatoryProfileV15::NfraOrder4_2023
                };
                spec
            })
            .collect();
        for specs in [vec![capital], heterogeneous] {
            for budget in [0, 1, 3, 7] {
                let problem =
                    CapitalMarginBnbSpecV15::new(specs.clone(), decisions.clone(), budget);
                let prepared = prepare_capital_margin_grid_v15(&problem).unwrap();
                if budget > 0 {
                    assert_eq!(
                        prepared.grids.len(),
                        if specs.len() == 1 { 1 } else { budget }
                    );
                    assert!(prepared.grids.iter().all(|grid| grid.candidates == 1));
                    for rank in 0..budget {
                        let (grid, candidate) = prepared.grid_at(rank);
                        let spec = &specs[if specs.len() == 1 { 0 } else { rank }];
                        assert_fast_checked_parity(grid, candidate, spec);
                        let bound = prepared.subrange_bounds(rank, budget);
                        let objective = try_evaluate_sa_ccr_capital_v15(spec)
                            .unwrap()
                            .required_capital
                            + decisions[rank].objective_total;
                        assert!(bound.objective.contains(objective));
                    }
                }
                let exhaustive =
                    solve_capital_margin_exhaustive_prepared_v15(&problem, &prepared).unwrap();
                let bnb = solve_capital_margin_bnb_prepared_v15(&problem, &prepared).unwrap();
                exhaustive.validate_against(&bnb).unwrap();
                assert_eq!(bnb.priced_leaves + bnb.pruned_points, budget);
            }
        }
    }

    #[test]
    fn varying_option_kinds_share_one_grid_and_remain_bound_to_the_source() {
        let kinds = [
            SaCcrOptionKindV15::Linear,
            SaCcrOptionKindV15::BoughtCall,
            SaCcrOptionKindV15::BoughtPut,
            SaCcrOptionKindV15::SoldCall,
            SaCcrOptionKindV15::SoldPut,
        ];
        let specs = kinds.map(|kind| {
            let mut capital = capital_spec(1, 1);
            capital.netting_sets[0].trades[0].option_kind = kind;
            capital.netting_sets[0].trades[0].option_volatility_override = Some(0.2);
            capital
        });
        let mut problem = CapitalMarginBnbSpecV15::new(
            specs.to_vec(),
            vec![CapitalMarginDecisionV15::default(); kinds.len()],
            kinds.len(),
        );
        let prepared = prepare_capital_margin_grid_v15(&problem).unwrap();
        assert_eq!(prepared.grids.len(), 1);
        for (index, capital) in specs.iter().enumerate() {
            let checked = try_evaluate_sa_ccr_capital_v15(capital).unwrap();
            let compiled = prepared.grids[0].evaluate(index).unwrap();
            assert_eq!(
                compiled.required_capital.to_bits(),
                checked.required_capital.to_bits()
            );
            assert!(equal_bits(
                &set_financials(&compiled.netting_sets[0]),
                &set_financials(&checked.netting_sets[0]),
            ));
        }
        let exhaustive = solve_capital_margin_exhaustive_prepared_v15(&problem, &prepared).unwrap();
        let bnb = solve_capital_margin_bnb_prepared_v15(&problem, &prepared).unwrap();
        exhaustive.validate_against(&bnb).unwrap();
        problem.capital_specs[1].netting_sets[0].trades[0].option_kind =
            SaCcrOptionKindV15::SoldCall;
        assert!(prepared.check_binding(&problem).is_err());
    }

    #[test]
    fn bucket_box_encloses_joint_extrema_beyond_candidate_addons() {
        let mut first = capital_spec(1, 0);
        let trade = first.netting_sets[0].trades[0].clone();
        first.netting_sets[0].trades = [
            (SaCcrAssetClassV15::InterestRate, 0.5),
            (SaCcrAssetClassV15::InterestRate, 2.0),
            (SaCcrAssetClassV15::InterestRate, 6.0),
            (SaCcrAssetClassV15::ForeignExchange, 1.0),
            (SaCcrAssetClassV15::CreditSingleName, 1.0),
            (SaCcrAssetClassV15::CreditSingleName, 1.0),
            (SaCcrAssetClassV15::EquityIndex, 1.0),
            (SaCcrAssetClassV15::EquityIndex, 1.0),
            (SaCcrAssetClassV15::Commodity, 1.0),
            (SaCcrAssetClassV15::Commodity, 1.0),
        ]
        .into_iter()
        .enumerate()
        .map(|(index, (asset_class, end_years))| SaCcrTradeV15 {
            trade_id: format!("trade-{index}"),
            risk_factor_id: format!("rf-{index}"),
            asset_class,
            end_years,
            adjusted_notional_reporting: if index % 2 == 0 { 1e6 } else { 2e6 },
            ..trade.clone()
        })
        .collect();
        let mut second = first.clone();
        let mut joint_extrema = first.clone();
        for (second, joint) in second.netting_sets[0]
            .trades
            .iter_mut()
            .zip(&mut joint_extrema.netting_sets[0].trades)
        {
            second.adjusted_notional_reporting = 3e6 - second.adjusted_notional_reporting;
            joint.adjusted_notional_reporting = 2e6;
        }
        let specs = [first, second];
        let grid = CompiledCapitalGridV15::compile(&specs).unwrap();
        let bounds = grid.box_bounds_range(0, specs.len(), false).unwrap();
        let joint = try_evaluate_sa_ccr_capital_v15(&joint_extrema).unwrap();
        for capital in &specs {
            let checked = try_evaluate_sa_ccr_capital_v15(capital).unwrap();
            assert!(bounds.required_capital.contains(checked.required_capital));
            assert!(joint.required_capital > checked.required_capital);
        }
        assert!(bounds.required_capital.contains(joint.required_capital));
    }

    #[test]
    fn lazy_bounds_preserve_proofs_across_stack_and_heap_topologies() {
        for (counterparties, obligors) in [(0, 1), (1, 0), (8, 8), (9, 9)] {
            let capital = capital_spec(counterparties, obligors);
            let checked = try_evaluate_sa_ccr_capital_v15(&capital).unwrap();
            let decisions = (0..7)
                .map(|rank| CapitalMarginDecisionV15 {
                    objective_total: 1e9 * (rank as f64 - 2.0).powi(2),
                    mixed_radix_rank: rank,
                    ..CapitalMarginDecisionV15::default()
                })
                .collect::<Vec<_>>();
            for budget in [0, 1, 3, 7] {
                let problem = CapitalMarginBnbSpecV15::new(
                    vec![capital.clone(); decisions.len()],
                    decisions.clone(),
                    budget,
                );
                let prepared = prepare_capital_margin_grid_v15(&problem).unwrap();
                let exhaustive =
                    solve_capital_margin_exhaustive_prepared_v15(&problem, &prepared).unwrap();
                let bnb = solve_capital_margin_bnb_prepared_v15(&problem, &prepared).unwrap();
                exhaustive.validate_against(&bnb).unwrap();
                if budget == 0 {
                    assert_eq!((bnb.priced_leaves, bnb.pruned_points), (0, 0));
                    continue;
                }
                assert_eq!((bnb.priced_leaves, bnb.pruned_points), (1, budget - 1));
                assert_eq!(
                    bnb.required_capital.to_bits(),
                    checked.required_capital.to_bits()
                );
                let bounds = prepared.box_bounds(0, budget, false).unwrap();
                let proof = prepared.box_bounds(0, budget, true).unwrap();
                let bits = |interval: CapitalCertifiedIntervalV15| {
                    (
                        interval.lo().map(f64::to_bits),
                        interval.hi().map(f64::to_bits),
                    )
                };
                assert_eq!(bits(bounds.required_capital), bits(proof.required_capital));
                assert_eq!(bounds.cap_infeasible, proof.cap_infeasible);
                assert_eq!(bounds.per_csa_capital.capacity(), 0);
                assert!(bounds.required_capital.contains(checked.required_capital));
                assert_eq!(proof.per_csa_capital.len(), counterparties);
                for (bound, set) in proof.per_csa_capital.iter().zip(&checked.netting_sets) {
                    assert!(bound.contains(set.ccr_rwa * capital.capital_ratio_requirement));
                }
            }
        }
    }
}
