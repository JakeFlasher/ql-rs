//! Bilateral/QCCP routing and trading/banking-book certified interval branch-and-bound.
//!
//! Topologies are validated and compiled once. Exhaustive and branch-and-bound
//! solvers share the exact generic leaf evaluator over `f64` and `Dual2<Q>`, while
//! full-grid branch-and-bound prunes suboptimal or cap-infeasible subtrees via
//! outward-rounded IEEE-754 interval enclosures without instantiating `Dual2<Q>`.

use ql_ad::{Dual2, Real, ScaledJetCoeff};
use ql_time::Date;
use ql_xva::{
    FrtbSbmBucketV17, FrtbSbmInterBucketCorrelationV17, FrtbSbmQccpErrorV17,
    FrtbSbmRegulatoryProfileV17, FrtbSbmReportV17, FrtbSbmRiskClassV17, FrtbSbmRiskTypeV17,
    FrtbSbmScenarioV17, FrtbSbmSpecV17, QccpAccountEadV17, QccpClientProtectionV17,
    QccpDefaultFundV17, QccpRegulatoryProfileV17, QccpReportV17, QccpSpecV17,
    QccpSubAccountIdentityV17, scenario_correlation_v17, try_compute_frtb_sbm_v17,
    try_compute_qccp_v17,
};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Range;

pub const QCCP_CLEARING_FRTB_PROOF_SCOPE_V17: &str = "qccp_clearing_frtb_outward_interval_bnb_v17";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QccpClearingFrtbRouteV17 {
    Bilateral,
    Qccp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QccpClearingFrtbBookV17 {
    Trading,
    Banking,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QccpClearingFrtbSearchStatusV17 {
    GlobalGridOptimum,
    InfeasibleGrid,
    BudgetLimited,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QccpClearingFrtbCapStatusV17 {
    NotApplicable,
    NotCapped,
    CapApplied,
    CapInfeasible,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QccpClearingQuoteCoordinateV17 {
    pub id: String,
    pub raw_value: f64,
    pub unit: f64,
    pub display_bump: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QccpClearingFrtbContextV17 {
    pub as_of: Date,
    pub scenario_tag: String,
    pub reporting_currency: String,
    pub parameter_version: String,
    pub quotes: Vec<QccpClearingQuoteCoordinateV17>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QccpClearingFrtbAxesV17 {
    pub routes: Vec<QccpClearingFrtbRouteV17>,
    pub books: Vec<QccpClearingFrtbBookV17>,
    pub compression_lots: Vec<u32>,
    pub quote_hedges: Vec<Vec<f64>>,
    pub client_account_routes: Vec<Option<usize>>,
    pub default_fund_routes: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QccpClearingFrtbBnbSpecV17<const Q: usize> {
    pub context: QccpClearingFrtbContextV17,
    pub sbm: FrtbSbmSpecV17<f64>,
    pub qccp: QccpSpecV17<f64>,
    pub axes: QccpClearingFrtbAxesV17,
    pub capital_cap: Option<f64>,
}

/// Private outward-rounded IEEE-754 binary64 interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Iv {
    Finite { lo: f64, hi: f64 },
    Uncertified,
}

impl Iv {
    #[inline]
    pub(super) fn raw(lo: f64, hi: f64) -> Self {
        if lo.is_finite() && hi.is_finite() && lo <= hi {
            Self::Finite {
                lo: if lo == 0.0 { 0.0 } else { lo },
                hi: if hi == 0.0 { 0.0 } else { hi },
            }
        } else {
            Self::Uncertified
        }
    }

    #[inline]
    pub(super) fn point(x: f64) -> Self {
        Self::raw(x, x)
    }

    #[inline]
    pub(super) fn hull(self, other: Self) -> Self {
        match (self, other) {
            (Self::Finite { lo: a, hi: b }, Self::Finite { lo: c, hi: d }) => {
                Self::raw(a.min(c), b.max(d))
            }
            _ => Self::Uncertified,
        }
    }

    #[inline]
    pub(super) fn add(self, other: Self) -> Self {
        match (self, other) {
            (Self::Finite { lo: a, hi: b }, Self::Finite { lo: c, hi: d }) => {
                if a == 0.0 && b == 0.0 {
                    return Self::raw(c, d);
                }
                if c == 0.0 && d == 0.0 {
                    return Self::raw(a, b);
                }
                match (add_down(a, c), add_up(b, d)) {
                    (Some(lo), Some(hi)) => Self::raw(lo, hi),
                    _ => Self::Uncertified,
                }
            }
            _ => Self::Uncertified,
        }
    }

    #[inline]
    pub(super) fn sub(self, other: Self) -> Self {
        match (self, other) {
            (Self::Finite { lo: a, hi: b }, Self::Finite { lo: c, hi: d }) => {
                if c == 0.0 && d == 0.0 {
                    return Self::raw(a, b);
                }
                if a == 0.0 && b == 0.0 {
                    return Self::raw(-d, -c);
                }
                match (sub_down(a, d), sub_up(b, c)) {
                    (Some(lo), Some(hi)) => Self::raw(lo, hi),
                    _ => Self::Uncertified,
                }
            }
            _ => Self::Uncertified,
        }
    }

    #[inline]
    pub(super) fn neg(self) -> Self {
        match self {
            Self::Finite { lo, hi } => Self::raw(-hi, -lo),
            Self::Uncertified => Self::Uncertified,
        }
    }

    #[inline]
    pub(super) fn mul(self, other: Self) -> Self {
        match (self, other) {
            (Self::Finite { lo: a, hi: b }, Self::Finite { lo: c, hi: d }) => {
                if (a == 0.0 && b == 0.0) || (c == 0.0 && d == 0.0) {
                    return Self::point(0.0);
                }
                if a >= 0.0 && c >= 0.0 {
                    return match (mul_down(a, c), mul_up(b, d)) {
                        (Some(lo), Some(hi)) => Self::raw(lo.max(0.0), hi),
                        _ => Self::Uncertified,
                    };
                }
                let ls = [
                    mul_down(a, c),
                    mul_down(a, d),
                    mul_down(b, c),
                    mul_down(b, d),
                ];
                let us = [mul_up(a, c), mul_up(a, d), mul_up(b, c), mul_up(b, d)];
                let Some(lo) = ls
                    .into_iter()
                    .try_fold(f64::INFINITY, |acc, x| x.map(|v| acc.min(v)))
                else {
                    return Self::Uncertified;
                };
                let Some(hi) = us
                    .into_iter()
                    .try_fold(f64::NEG_INFINITY, |acc, x| x.map(|v| acc.max(v)))
                else {
                    return Self::Uncertified;
                };
                Self::raw(lo, hi)
            }
            _ => Self::Uncertified,
        }
    }

    #[inline]
    pub(super) fn square(self) -> Self {
        match self {
            Self::Finite { lo: 0.0, hi: 0.0 } => Self::point(0.0),
            Self::Finite { lo, hi } if lo >= 0.0 => match (mul_down(lo, lo), mul_up(hi, hi)) {
                (Some(l), Some(u)) => Self::raw(l.max(0.0), u),
                _ => Self::Uncertified,
            },
            Self::Finite { lo, hi } if hi <= 0.0 => match (mul_down(hi, hi), mul_up(lo, lo)) {
                (Some(l), Some(u)) => Self::raw(l.max(0.0), u),
                _ => Self::Uncertified,
            },
            Self::Finite { lo, hi } => match (mul_up(lo, lo), mul_up(hi, hi)) {
                (Some(u1), Some(u2)) => Self::raw(0.0, u1.max(u2)),
                _ => Self::Uncertified,
            },
            Self::Uncertified => Self::Uncertified,
        }
    }

    #[inline]
    pub(super) fn div(self, other: Self) -> Self {
        match (self, other) {
            (Self::Finite { lo: a, hi: b }, Self::Finite { lo: c, hi: d }) => {
                if c <= 0.0 && d >= 0.0 {
                    return Self::Uncertified;
                }
                if a == 0.0 && b == 0.0 {
                    return Self::point(0.0);
                }
                if c > 0.0 && a >= 0.0 {
                    return match (div_down(a, d), div_up(b, c)) {
                        (Some(lo), Some(hi)) => Self::raw(lo.max(0.0), hi),
                        _ => Self::Uncertified,
                    };
                }
                let ls = [
                    div_down(a, c),
                    div_down(a, d),
                    div_down(b, c),
                    div_down(b, d),
                ];
                let us = [div_up(a, c), div_up(a, d), div_up(b, c), div_up(b, d)];
                let Some(lo) = ls
                    .into_iter()
                    .try_fold(f64::INFINITY, |acc, x| x.map(|v| acc.min(v)))
                else {
                    return Self::Uncertified;
                };
                let Some(hi) = us
                    .into_iter()
                    .try_fold(f64::NEG_INFINITY, |acc, x| x.map(|v| acc.max(v)))
                else {
                    return Self::Uncertified;
                };
                Self::raw(lo, hi)
            }
            _ => Self::Uncertified,
        }
    }

    #[inline]
    pub(super) fn sqrt_strictly_positive(self) -> Self {
        match self {
            Self::Finite { lo, hi } if lo > 0.0 => {
                let l = lo.sqrt().next_down().max(0.0);
                let u = hi.sqrt().next_up();
                Self::raw(l, u)
            }
            _ => Self::Uncertified,
        }
    }

    #[inline]
    pub(super) fn max_val(self, other: Self) -> Self {
        match (self, other) {
            (Self::Finite { lo: a, hi: b }, Self::Finite { lo: c, hi: d }) => {
                Self::raw(a.max(c), b.max(d))
            }
            _ => Self::Uncertified,
        }
    }

    #[inline]
    pub(super) fn min_val(self, other: Self) -> Self {
        match (self, other) {
            (Self::Finite { lo: a, hi: b }, Self::Finite { lo: c, hi: d }) => {
                Self::raw(a.min(c), b.min(d))
            }
            _ => Self::Uncertified,
        }
    }
}

#[inline]
fn add_down(a: f64, b: f64) -> Option<f64> {
    let s = a + b;
    if !s.is_finite() {
        return None;
    }
    let d = s.next_down();
    d.is_finite().then_some(d)
}

#[inline]
fn add_up(a: f64, b: f64) -> Option<f64> {
    let s = a + b;
    if !s.is_finite() {
        return None;
    }
    let u = s.next_up();
    u.is_finite().then_some(u)
}

#[inline]
fn sub_down(a: f64, b: f64) -> Option<f64> {
    let s = a - b;
    if !s.is_finite() {
        return None;
    }
    let d = s.next_down();
    d.is_finite().then_some(d)
}

#[inline]
fn sub_up(a: f64, b: f64) -> Option<f64> {
    let s = a - b;
    if !s.is_finite() {
        return None;
    }
    let u = s.next_up();
    u.is_finite().then_some(u)
}

#[inline]
fn mul_down(a: f64, b: f64) -> Option<f64> {
    let p = a * b;
    if !p.is_finite() {
        return None;
    }
    let d = p.next_down();
    d.is_finite().then_some(d)
}

#[inline]
fn mul_up(a: f64, b: f64) -> Option<f64> {
    let p = a * b;
    if !p.is_finite() {
        return None;
    }
    let u = p.next_up();
    u.is_finite().then_some(u)
}

#[inline]
fn div_down(a: f64, b: f64) -> Option<f64> {
    let q = a / b;
    if !q.is_finite() {
        return None;
    }
    let d = q.next_down();
    d.is_finite().then_some(d)
}

#[inline]
fn div_up(a: f64, b: f64) -> Option<f64> {
    let q = a / b;
    if !q.is_finite() {
        return None;
    }
    let u = q.next_up();
    u.is_finite().then_some(u)
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct PreparedMemberGroup {
    pub(super) member_prefunded: f64,
    pub(super) account_indices: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PreparedQccpClearingFrtbBnbV17<const Q: usize> {
    context: QccpClearingFrtbContextV17,
    sbm: FrtbSbmSpecV17<f64>,
    qccp: QccpSpecV17<f64>,
    axes: QccpClearingFrtbAxesV17,
    capital_cap: Option<f64>,
    cardinality: usize,
    topology_digest: u64,
    base_rrao_total: f64,
    u_per_hedge: Vec<Vec<Iv>>,
    hedge_quad_per_hedge: Vec<Iv>,
    best_hedge_idx: usize,
    qccp_groups: Vec<PreparedMemberGroup>,
    qccp_ccp_prefunded: f64,
}

impl<const Q: usize> PreparedQccpClearingFrtbBnbV17<Q> {
    pub fn cardinality(&self) -> usize {
        self.cardinality
    }

    pub fn context(&self) -> &QccpClearingFrtbContextV17 {
        &self.context
    }

    pub fn topology_digest(&self) -> u64 {
        self.topology_digest
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct QccpClearingFrtbDecisionV17 {
    pub route: QccpClearingFrtbRouteV17,
    pub book: QccpClearingFrtbBookV17,
    pub compression_lot: u32,
    pub quote_hedge_coordinates: Vec<f64>,
    pub client_account_route: Option<usize>,
    pub default_fund_route: usize,
    pub rank: usize,
}

/// Opaque outward-rounded IEEE-754 enclosure. Values can only be constructed by
/// the interval evaluator in this module, preventing forged proof endpoints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QccpClearingFrtbBoundV17 {
    lo: f64,
    hi: f64,
}

impl QccpClearingFrtbBoundV17 {
    pub fn lo(self) -> f64 {
        self.lo
    }

    pub fn hi(self) -> f64 {
        self.hi
    }

    pub fn endpoints(self) -> (f64, f64) {
        (self.lo, self.hi)
    }

    pub fn contains(self, x: f64) -> bool {
        x.is_finite() && self.lo <= x && x <= self.hi
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct QccpClearingFrtbWinnerV17<const Q: usize> {
    pub decision: QccpClearingFrtbDecisionV17,
    pub objective: Dual2<Q>,
    pub bilateral_capital: Dual2<Q>,
    pub qccp_capital: Option<Dual2<Q>>,
    pub sbm: FrtbSbmReportV17<Dual2<Q>>,
    pub qccp: Option<QccpReportV17<Dual2<Q>>>,
    pub interval_proof: QccpClearingFrtbBoundV17,
    pub bilateral_enclosure: QccpClearingFrtbBoundV17,
    pub qccp_enclosure: Option<QccpClearingFrtbBoundV17>,
    pub cap_status: QccpClearingFrtbCapStatusV17,
    pub financial_bits_equal: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QccpClearingFrtbBnbReportV17<const Q: usize> {
    pub context: QccpClearingFrtbContextV17,
    pub proof_scope: &'static str,
    pub topology_digest: u64,
    pub full_cardinality: usize,
    pub searched_prefix: usize,
    pub priced_leaves: usize,
    pub pruned_leaves: usize,
    pub uncertified_nodes: usize,
    pub status: QccpClearingFrtbSearchStatusV17,
    pub winner: Option<QccpClearingFrtbWinnerV17<Q>>,
    pub search_domain_lower_bound: Option<f64>,
    pub incumbent_enclosure: Option<QccpClearingFrtbBoundV17>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QccpClearingFrtbParityV17 {
    pub parity_diff: f64,
    pub financial_bits_equal: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum QccpClearingFrtbBnbErrorV17 {
    InvalidInput(String),
    CardinalityOverflow,
    NonFiniteInput(String),
    UncertifiedBound(String),
    Financial(String),
}

impl fmt::Display for QccpClearingFrtbBnbErrorV17 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(s) => write!(f, "invalid input: {s}"),
            Self::CardinalityOverflow => write!(f, "topology cardinality overflow"),
            Self::NonFiniteInput(s) => write!(f, "non-finite input: {s}"),
            Self::UncertifiedBound(s) => write!(f, "uncertified interval bound: {s}"),
            Self::Financial(s) => write!(f, "financial failure: {s}"),
        }
    }
}

impl std::error::Error for QccpClearingFrtbBnbErrorV17 {}

pub(super) fn invalid<T>(msg: impl Into<String>) -> Result<T, QccpClearingFrtbBnbErrorV17> {
    Err(QccpClearingFrtbBnbErrorV17::InvalidInput(msg.into()))
}

pub(super) fn non_finite<T>(msg: impl Into<String>) -> Result<T, QccpClearingFrtbBnbErrorV17> {
    Err(QccpClearingFrtbBnbErrorV17::NonFiniteInput(msg.into()))
}

pub(super) fn map_xva_prepare_err(
    prefix: &str,
    err: FrtbSbmQccpErrorV17,
) -> QccpClearingFrtbBnbErrorV17 {
    match err {
        FrtbSbmQccpErrorV17::NonFiniteInput(s) => {
            QccpClearingFrtbBnbErrorV17::NonFiniteInput(format!("{prefix}: {s}"))
        }
        FrtbSbmQccpErrorV17::Numerical(s) => {
            QccpClearingFrtbBnbErrorV17::Financial(format!("{prefix}: {s}"))
        }
        other => QccpClearingFrtbBnbErrorV17::InvalidInput(format!("{prefix}: {other}")),
    }
}

pub(super) fn map_xva_leaf_err(err: FrtbSbmQccpErrorV17) -> QccpClearingFrtbBnbErrorV17 {
    match err {
        FrtbSbmQccpErrorV17::NonFiniteInput(s) => QccpClearingFrtbBnbErrorV17::NonFiniteInput(s),
        other => QccpClearingFrtbBnbErrorV17::Financial(other.to_string()),
    }
}

#[inline]
pub(super) fn canonical_f64_bits(x: f64) -> u64 {
    if x == 0.0 {
        0.0_f64.to_bits()
    } else {
        x.to_bits()
    }
}

#[inline]
pub(super) fn canon_f64_cmp(a: f64, b: f64) -> Ordering {
    let ca = if a == 0.0 { 0.0 } else { a };
    let cb = if b == 0.0 { 0.0 } else { b };
    ca.total_cmp(&cb)
}

pub(super) fn checked_product<I: IntoIterator<Item = usize>>(
    values: I,
) -> Result<usize, QccpClearingFrtbBnbErrorV17> {
    values.into_iter().try_fold(1usize, |a, b| {
        a.checked_mul(b)
            .ok_or(QccpClearingFrtbBnbErrorV17::CardinalityOverflow)
    })
}

pub(super) fn dedup_routes(mut v: Vec<QccpClearingFrtbRouteV17>) -> Vec<QccpClearingFrtbRouteV17> {
    v.sort();
    v.dedup();
    v
}

pub(super) fn dedup_books(mut v: Vec<QccpClearingFrtbBookV17>) -> Vec<QccpClearingFrtbBookV17> {
    v.sort();
    v.dedup();
    v
}

pub(super) fn dedup_lots(mut v: Vec<u32>) -> Vec<u32> {
    v.sort_unstable();
    v.dedup();
    v
}

pub(super) fn dedup_accounts(mut v: Vec<Option<usize>>) -> Vec<Option<usize>> {
    v.sort_by_key(|x| x.unwrap_or(usize::MAX));
    v.dedup();
    v
}

pub(super) fn dedup_funds(mut v: Vec<usize>) -> Vec<usize> {
    v.sort_unstable();
    v.dedup();
    v
}

pub(super) fn dedup_hedges(mut v: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    v.sort_by(|a, b| {
        a.iter()
            .map(|x| canonical_f64_bits(*x))
            .cmp(b.iter().map(|x| canonical_f64_bits(*x)))
    });
    v.dedup_by(|a, b| {
        a.len() == b.len()
            && a.iter()
                .zip(b.iter())
                .all(|(x, y)| canonical_f64_bits(*x) == canonical_f64_bits(*y))
    });
    v
}

/// Deterministic 64-bit FNV-1a hasher over structural fields and canonical IEEE-754 bits.
pub(super) struct Fnv1a64(u64);

impl Fnv1a64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    #[inline]
    pub(super) fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    #[inline]
    pub(super) fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    #[inline]
    pub(super) fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    #[inline]
    pub(super) fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    pub(super) fn write_i32(&mut self, v: i32) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    pub(super) fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    pub(super) fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }

    #[inline]
    pub(super) fn write_f64(&mut self, v: f64) {
        self.write_u64(canonical_f64_bits(v));
    }

    #[inline]
    pub(super) fn write_str(&mut self, s: &str) {
        self.write_usize(s.len());
        self.write_bytes(s.as_bytes());
    }

    #[inline]
    pub(super) fn write_f64_slice(&mut self, xs: &[f64]) {
        self.write_usize(xs.len());
        for &x in xs {
            self.write_f64(x);
        }
    }

    #[inline]
    pub(super) fn finish(self) -> u64 {
        self.0
    }
}

pub(super) fn risk_class_tag(c: FrtbSbmRiskClassV17) -> u8 {
    match c {
        FrtbSbmRiskClassV17::Girr => 1,
        FrtbSbmRiskClassV17::CsrNonSec => 2,
        FrtbSbmRiskClassV17::Equity => 3,
        FrtbSbmRiskClassV17::Commodity => 4,
        FrtbSbmRiskClassV17::Fx => 5,
    }
}

fn digest<const Q: usize>(
    spec: &QccpClearingFrtbBnbSpecV17<Q>,
    axes: &QccpClearingFrtbAxesV17,
) -> u64 {
    let mut h = Fnv1a64::new();
    h.write_usize(Q);
    let (y, m, d) = spec.context.as_of.ymd();
    h.write_i32(y);
    h.write_u8(m);
    h.write_u8(d);
    h.write_str(&spec.context.scenario_tag);
    h.write_str(&spec.context.reporting_currency);
    h.write_str(&spec.context.parameter_version);
    h.write_usize(spec.context.quotes.len());
    for q in &spec.context.quotes {
        h.write_str(&q.id);
        h.write_f64(q.raw_value);
        h.write_f64(q.unit);
        h.write_f64(q.display_bump);
    }

    h.write_u8(match spec.sbm.profile {
        FrtbSbmRegulatoryProfileV17::BaselMar21 => 1,
        FrtbSbmRegulatoryProfileV17::NfraOrder4Annex14V17 => 2,
    });
    h.write_usize(spec.sbm.buckets.len());
    for b in &spec.sbm.buckets {
        h.write_u8(risk_class_tag(b.risk_class));
        h.write_u32(b.bucket_id);
        h.write_f64_slice(&b.delta_sensitivities);
        h.write_f64_slice(&b.delta_risk_weights);
        h.write_f64_slice(&b.vega_sensitivities);
        h.write_f64_slice(&b.vega_risk_weights);
        h.write_f64_slice(&b.curvature_up_pnl);
        h.write_f64_slice(&b.curvature_down_pnl);
        h.write_f64_slice(&b.curvature_shock_weights);
        h.write_f64_slice(&b.intra_bucket_corr);
    }
    h.write_usize(spec.sbm.inter_bucket_corr.len());
    for c in &spec.sbm.inter_bucket_corr {
        h.write_u8(risk_class_tag(c.risk_class));
        h.write_u32(c.left_bucket);
        h.write_u32(c.right_bucket);
        h.write_f64(c.rho);
    }
    h.write_f64_slice(&spec.sbm.exotic_residual_notionals);
    h.write_f64_slice(&spec.sbm.other_residual_notionals);

    h.write_u8(match spec.qccp.profile {
        QccpRegulatoryProfileV17::BaselCre54 => 1,
        QccpRegulatoryProfileV17::NfraOrder4Annex10V17 => 2,
    });
    h.write_usize(spec.qccp.accounts.len());
    for a in &spec.qccp.accounts {
        h.write_str(&a.account_id);
        h.write_str(&a.member_id);
        h.write_u8(match a.identity {
            QccpSubAccountIdentityV17::Client => 1,
            QccpSubAccountIdentityV17::House => 2,
        });
        h.write_f64(a.ead);
        match a.client_protection {
            None => h.write_u8(0),
            Some(QccpClientProtectionV17::Protected) => h.write_u8(1),
            Some(QccpClientProtectionV17::Unprotected) => h.write_u8(2),
        }
    }
    h.write_usize(spec.qccp.default_funds.len());
    for df in &spec.qccp.default_funds {
        h.write_str(&df.member_id);
        h.write_f64(df.member_prefunded);
        h.write_f64(df.ccp_own_prefunded);
    }
    match spec.qccp.non_qccp_cap {
        None => h.write_u8(0),
        Some(c) => {
            h.write_u8(1);
            h.write_f64(c);
        }
    }

    h.write_usize(axes.routes.len());
    for &r in &axes.routes {
        h.write_u8(match r {
            QccpClearingFrtbRouteV17::Bilateral => 1,
            QccpClearingFrtbRouteV17::Qccp => 2,
        });
    }
    h.write_usize(axes.books.len());
    for &b in &axes.books {
        h.write_u8(match b {
            QccpClearingFrtbBookV17::Trading => 1,
            QccpClearingFrtbBookV17::Banking => 2,
        });
    }
    h.write_usize(axes.compression_lots.len());
    for &lot in &axes.compression_lots {
        h.write_u32(lot);
    }
    h.write_usize(axes.quote_hedges.len());
    for hedge in &axes.quote_hedges {
        h.write_f64_slice(hedge);
    }
    h.write_usize(axes.client_account_routes.len());
    for &acct in &axes.client_account_routes {
        match acct {
            None => h.write_u8(0),
            Some(i) => {
                h.write_u8(1);
                h.write_usize(i);
            }
        }
    }
    h.write_usize(axes.default_fund_routes.len());
    for &df in &axes.default_fund_routes {
        h.write_usize(df);
    }
    match spec.capital_cap {
        None => h.write_u8(0),
        Some(c) => {
            h.write_u8(1);
            h.write_f64(c);
        }
    }
    h.finish()
}

pub fn prepare_qccp_clearing_frtb_bnb_v17<const Q: usize>(
    spec: &QccpClearingFrtbBnbSpecV17<Q>,
) -> Result<PreparedQccpClearingFrtbBnbV17<Q>, QccpClearingFrtbBnbErrorV17> {
    if Q == 0 {
        return invalid("at least one quote coordinate is required");
    }
    if spec.context.quotes.len() != Q {
        return invalid(format!(
            "context has {} quotes, expected {Q}",
            spec.context.quotes.len()
        ));
    }
    if spec.context.scenario_tag.is_empty() || spec.context.parameter_version.is_empty() {
        return invalid("scenario_tag and parameter_version must be non-empty");
    }
    if spec.context.reporting_currency.len() != 3
        || !spec
            .context
            .reporting_currency
            .bytes()
            .all(|b| b.is_ascii_uppercase())
    {
        return invalid("reporting_currency must be a three-letter ISO-shaped code");
    }
    let mut quote_ids = BTreeSet::new();
    for q in &spec.context.quotes {
        if ![q.raw_value, q.unit, q.display_bump]
            .iter()
            .all(|x| x.is_finite())
        {
            return non_finite("non-finite quote coordinate");
        }
        if q.id.is_empty()
            || !quote_ids.insert(q.id.as_str())
            || q.unit <= 0.0
            || q.display_bump <= 0.0
        {
            return invalid("invalid quote coordinate");
        }
    }
    for hedge in &spec.axes.quote_hedges {
        if hedge.len() != Q {
            return invalid("quote hedge dimension mismatch");
        }
        if hedge.iter().any(|x| !x.is_finite()) {
            return non_finite("non-finite quote hedge coordinate");
        }
    }
    let mut axes = spec.axes.clone();
    axes.routes = dedup_routes(axes.routes);
    axes.books = dedup_books(axes.books);
    axes.compression_lots = dedup_lots(axes.compression_lots);
    axes.client_account_routes = dedup_accounts(axes.client_account_routes);
    axes.default_fund_routes = dedup_funds(axes.default_fund_routes);
    axes.quote_hedges = dedup_hedges(axes.quote_hedges);
    if axes.routes.is_empty()
        || axes.books.is_empty()
        || axes.compression_lots.is_empty()
        || axes.quote_hedges.is_empty()
        || axes.client_account_routes.is_empty()
        || axes.default_fund_routes.is_empty()
    {
        return invalid("all six search axes must be non-empty");
    }
    let has_qccp_route = axes.routes.contains(&QccpClearingFrtbRouteV17::Qccp);
    for &i in &axes.client_account_routes {
        if let Some(i) = i
            && i >= spec.qccp.accounts.len()
        {
            return invalid("client account route out of range");
        }
    }
    if has_qccp_route || !spec.qccp.default_funds.is_empty() {
        for &i in &axes.default_fund_routes {
            if i >= spec.qccp.default_funds.len() {
                return invalid("default-fund route out of range");
            }
        }
    }
    if let Some(cap) = spec.capital_cap {
        if !cap.is_finite() {
            return non_finite("capital_cap must be finite");
        }
        if cap < 0.0 {
            return invalid("capital_cap must be non-negative");
        }
    }
    let cardinality = checked_product([
        axes.routes.len(),
        axes.books.len(),
        axes.compression_lots.len(),
        axes.quote_hedges.len(),
        axes.client_account_routes.len(),
        axes.default_fund_routes.len(),
    ])?;
    if cardinality == 0 {
        return invalid("empty topology");
    }

    let sbm_report =
        try_compute_frtb_sbm_v17(&spec.sbm).map_err(|e| map_xva_prepare_err("invalid SBM", e))?;
    let mut qccp_groups = Vec::new();
    let mut qccp_ccp_prefunded = 0.0;
    if has_qccp_route {
        let _ =
            try_compute_qccp_v17(&spec.qccp).map_err(|e| map_xva_prepare_err("invalid QCCP", e))?;
        let mut funds = BTreeMap::new();
        for d in &spec.qccp.default_funds {
            qccp_ccp_prefunded = d.ccp_own_prefunded;
            funds.insert(d.member_id.clone(), d.member_prefunded);
        }
        let mut by_member: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (idx, a) in spec.qccp.accounts.iter().enumerate() {
            by_member.entry(a.member_id.clone()).or_default().push(idx);
        }
        for (m, idxs) in by_member {
            qccp_groups.push(PreparedMemberGroup {
                member_prefunded: funds[&m],
                account_indices: idxs,
            });
        }
    }

    let mut u_per_hedge = Vec::with_capacity(axes.quote_hedges.len());
    let mut hedge_quad_per_hedge = Vec::with_capacity(axes.quote_hedges.len());
    let mut best_hedge_idx = 0usize;
    let mut best_hedge_cost = f64::INFINITY;
    for (h_idx, hedge) in axes.quote_hedges.iter().enumerate() {
        let mut row = Vec::with_capacity(Q);
        let mut quad_iv = Iv::point(0.0);
        let mut quad_scalar = 0.0_f64;
        for (k, &hk) in hedge.iter().enumerate() {
            let quote = &spec.context.quotes[k];
            let shifted_scalar = quote.raw_value + hk;
            let u_scalar = shifted_scalar / quote.unit;
            if !u_scalar.is_finite() {
                return Err(QccpClearingFrtbBnbErrorV17::UncertifiedBound(
                    "quote pullback overflow".into(),
                ));
            }
            quad_scalar += (u_scalar * u_scalar) * 1.0e-6;
            let u_iv = Iv::point(quote.raw_value)
                .add(Iv::point(hk))
                .div(Iv::point(quote.unit));
            quad_iv = quad_iv.add(u_iv.square().mul(Iv::point(1.0e-6)));
            row.push(u_iv);
        }
        if quad_scalar < best_hedge_cost {
            best_hedge_cost = quad_scalar;
            best_hedge_idx = h_idx;
        }
        u_per_hedge.push(row);
        hedge_quad_per_hedge.push(quad_iv);
    }

    let topology_digest = digest(spec, &axes);
    Ok(PreparedQccpClearingFrtbBnbV17 {
        context: spec.context.clone(),
        sbm: spec.sbm.clone(),
        qccp: spec.qccp.clone(),
        axes,
        capital_cap: spec.capital_cap,
        cardinality,
        topology_digest,
        base_rrao_total: sbm_report.rrao.total,
        u_per_hedge,
        hedge_quad_per_hedge,
        best_hedge_idx,
        qccp_groups,
        qccp_ccp_prefunded,
    })
}

#[inline]
fn encode_indices<const Q: usize>(
    p: &PreparedQccpClearingFrtbBnbV17<Q>,
    route: usize,
    book: usize,
    lot: usize,
    hedge: usize,
    account: usize,
    fund: usize,
) -> usize {
    let nb = p.axes.books.len();
    let nl = p.axes.compression_lots.len();
    let nh = p.axes.quote_hedges.len();
    let na = p.axes.client_account_routes.len();
    let nf = p.axes.default_fund_routes.len();
    ((((route * nb + book) * nl + lot) * nh + hedge) * na + account) * nf + fund
}

fn decode<const Q: usize>(
    p: &PreparedQccpClearingFrtbBnbV17<Q>,
    rank: usize,
) -> QccpClearingFrtbDecisionV17 {
    let mut r = rank;
    let fund = r % p.axes.default_fund_routes.len();
    r /= p.axes.default_fund_routes.len();
    let account = r % p.axes.client_account_routes.len();
    r /= p.axes.client_account_routes.len();
    let hedge = r % p.axes.quote_hedges.len();
    r /= p.axes.quote_hedges.len();
    let lot = r % p.axes.compression_lots.len();
    r /= p.axes.compression_lots.len();
    let book = r % p.axes.books.len();
    r /= p.axes.books.len();
    let route = r % p.axes.routes.len();
    QccpClearingFrtbDecisionV17 {
        route: p.axes.routes[route],
        book: p.axes.books[book],
        compression_lot: p.axes.compression_lots[lot],
        quote_hedge_coordinates: p.axes.quote_hedges[hedge].clone(),
        client_account_route: p.axes.client_account_routes[account],
        default_fund_route: p.axes.default_fund_routes[fund],
        rank,
    }
}

fn outward(value: f64) -> Result<QccpClearingFrtbBoundV17, QccpClearingFrtbBnbErrorV17> {
    if !value.is_finite() {
        return Err(QccpClearingFrtbBnbErrorV17::UncertifiedBound(
            "non-finite leaf value".into(),
        ));
    }
    let lo = value.next_down();
    let hi = value.next_up();
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Err(QccpClearingFrtbBnbErrorV17::UncertifiedBound(
            "non-finite outward endpoint".into(),
        ));
    }
    Ok(QccpClearingFrtbBoundV17 { lo, hi })
}

#[inline]
pub(super) fn compression_scale(compression_lot: u32) -> f64 {
    1.0 / (1.0 + 0.08 * f64::from(compression_lot))
}

#[inline]
pub(super) fn compression_cost(compression_lot: u32) -> f64 {
    f64::from(compression_lot) * 1.0e-4
}

#[inline]
pub(super) fn book_scale_and_cost(book: QccpClearingFrtbBookV17) -> (f64, f64) {
    match book {
        QccpClearingFrtbBookV17::Trading => (1.0, 0.0),
        QccpClearingFrtbBookV17::Banking => (0.85, 5.0e-4),
    }
}

#[inline]
pub(super) fn account_route_weight(account_idx: usize, selected: Option<usize>) -> f64 {
    match selected {
        None => 1.0,
        Some(sel) => {
            if account_idx == sel {
                1.35
            } else {
                0.65
            }
        }
    }
}

#[inline]
pub(super) fn default_fund_scale(default_fund_route: usize) -> f64 {
    1.0 + 0.05 * (default_fund_route as f64)
}

#[inline]
pub(super) fn div_by_unit<T: Real>(shifted: T, unit: f64) -> T {
    let val = shifted.val() / unit;
    let inv = 1.0 / unit;
    if val.is_finite() && inv.is_finite() && inv != 0.0 {
        T::lift_jet2_fn(
            &[shifted],
            val,
            |_| ScaledJetCoeff::from_f64(inv),
            |_, _| ScaledJetCoeff::from_f64(0.0),
        )
    } else {
        shifted / unit
    }
}

struct GenericLeafEval<T: Real> {
    objective: T,
    bilateral: T,
    qccp: Option<T>,
    route_capital: T,
    sbm_report: FrtbSbmReportV17<T>,
    qccp_report: Option<QccpReportV17<T>>,
    cap_status: QccpClearingFrtbCapStatusV17,
}

#[inline(never)]
fn eval_leaf_generic<T: Real, const Q: usize>(
    p: &PreparedQccpClearingFrtbBnbV17<Q>,
    decision: &QccpClearingFrtbDecisionV17,
    seed_quote: impl Fn(f64, usize) -> T,
) -> Result<Box<GenericLeafEval<T>>, QccpClearingFrtbBnbErrorV17> {
    let mut u = Vec::with_capacity(Q);
    let mut hedge_quad = T::zero();
    for (k, (&hk, quote)) in decision
        .quote_hedge_coordinates
        .iter()
        .zip(p.context.quotes.iter())
        .enumerate()
    {
        let qk = seed_quote(quote.raw_value, k);
        let shifted = qk + T::from_f64(hk);
        let uk = div_by_unit(shifted, quote.unit);
        if !uk.all_lanes_finite() {
            return Err(QccpClearingFrtbBnbErrorV17::UncertifiedBound(
                "quote pullback overflow".into(),
            ));
        }
        hedge_quad += (uk * uk) * 1.0e-6;
        u.push(uk);
    }

    let comp_scale = compression_scale(decision.compression_lot);
    let comp_cost = compression_cost(decision.compression_lot);
    let (book_scale, book_cost) = book_scale_and_cost(decision.book);
    let pos_scale = comp_scale * book_scale;

    let buckets = p
        .sbm
        .buckets
        .iter()
        .enumerate()
        .map(|(b_idx, b)| {
            let delta_sensitivities = b
                .delta_sensitivities
                .iter()
                .enumerate()
                .map(|(i, &d0)| {
                    (T::from_f64(d0 * comp_scale) + u[(b_idx + i) % Q] * 1.0e-4) * book_scale
                })
                .collect();
            let vega_sensitivities = b
                .vega_sensitivities
                .iter()
                .map(|&v0| T::from_f64(v0 * pos_scale))
                .collect();
            let curvature_up_pnl = b
                .curvature_up_pnl
                .iter()
                .map(|&c0| T::from_f64(c0 * pos_scale))
                .collect();
            let curvature_down_pnl = b
                .curvature_down_pnl
                .iter()
                .map(|&c0| T::from_f64(c0 * pos_scale))
                .collect();
            let intra_bucket_corr = b
                .intra_bucket_corr
                .iter()
                .map(|&r| T::from_f64(r))
                .collect();
            FrtbSbmBucketV17 {
                risk_class: b.risk_class,
                bucket_id: b.bucket_id,
                delta_sensitivities,
                delta_risk_weights: b.delta_risk_weights.clone(),
                vega_sensitivities,
                vega_risk_weights: b.vega_risk_weights.clone(),
                curvature_up_pnl,
                curvature_down_pnl,
                curvature_shock_weights: b.curvature_shock_weights.clone(),
                intra_bucket_corr,
            }
        })
        .collect();

    let inter_bucket_corr = p
        .sbm
        .inter_bucket_corr
        .iter()
        .map(|c| FrtbSbmInterBucketCorrelationV17 {
            risk_class: c.risk_class,
            left_bucket: c.left_bucket,
            right_bucket: c.right_bucket,
            rho: T::from_f64(c.rho),
        })
        .collect();

    let sbm_spec = FrtbSbmSpecV17 {
        profile: p.sbm.profile,
        buckets,
        inter_bucket_corr,
        exotic_residual_notionals: p
            .sbm
            .exotic_residual_notionals
            .iter()
            .map(|&x| T::from_f64(x))
            .collect(),
        other_residual_notionals: p
            .sbm
            .other_residual_notionals
            .iter()
            .map(|&x| T::from_f64(x))
            .collect(),
    };
    let sbm_report = try_compute_frtb_sbm_v17(&sbm_spec).map_err(map_xva_leaf_err)?;
    let bilateral = sbm_report.charge + sbm_report.rrao.total;

    let (qccp, qccp_report, route_capital, cap_status) =
        if decision.route == QccpClearingFrtbRouteV17::Qccp {
            let df_scale = default_fund_scale(decision.default_fund_route);
            let accounts = p
                .qccp
                .accounts
                .iter()
                .enumerate()
                .map(|(a_idx, a)| {
                    let w = account_route_weight(a_idx, decision.client_account_route);
                    let uk = u[a_idx % Q];
                    let ead = T::from_f64(a.ead * comp_scale * w) * (T::one() + (uk * uk) * 1.0e-8);
                    QccpAccountEadV17 {
                        account_id: a.account_id.clone(),
                        member_id: a.member_id.clone(),
                        identity: a.identity,
                        ead,
                        client_protection: a.client_protection,
                    }
                })
                .collect();
            let default_funds = p
                .qccp
                .default_funds
                .iter()
                .map(|df| QccpDefaultFundV17 {
                    member_id: df.member_id.clone(),
                    member_prefunded: T::from_f64(df.member_prefunded * df_scale),
                    ccp_own_prefunded: T::from_f64(df.ccp_own_prefunded),
                })
                .collect();
            let qccp_spec = QccpSpecV17 {
                profile: p.qccp.profile,
                accounts,
                default_funds,
                non_qccp_cap: p.qccp.non_qccp_cap.map(T::from_f64),
            };
            let q_rep = try_compute_qccp_v17(&qccp_spec).map_err(map_xva_leaf_err)?;
            let q_cap = bilateral + q_rep.total_k_cm;
            let status = if q_rep.cap_applied {
                QccpClearingFrtbCapStatusV17::CapApplied
            } else {
                QccpClearingFrtbCapStatusV17::NotCapped
            };
            (Some(q_cap), Some(q_rep), q_cap, status)
        } else {
            (
                None,
                None,
                bilateral,
                QccpClearingFrtbCapStatusV17::NotApplicable,
            )
        };

    let objective = (route_capital + hedge_quad) + T::from_f64(comp_cost + book_cost);
    if !objective.all_lanes_finite()
        || !bilateral.all_lanes_finite()
        || qccp.as_ref().is_some_and(|q| !q.all_lanes_finite())
    {
        return Err(QccpClearingFrtbBnbErrorV17::Financial(
            "non-finite leaf output".into(),
        ));
    }

    Ok(Box::new(GenericLeafEval {
        objective,
        bilateral,
        qccp,
        route_capital,
        sbm_report,
        qccp_report,
        cap_status,
    }))
}

struct Leaf<const Q: usize> {
    decision: QccpClearingFrtbDecisionV17,
    objective: Dual2<Q>,
    objective_value: f64,
    bilateral: Dual2<Q>,
    qccp: Option<Dual2<Q>>,
    sbm: FrtbSbmReportV17<Dual2<Q>>,
    qccp_report: Option<QccpReportV17<Dual2<Q>>>,
    interval: QccpClearingFrtbBoundV17,
    bilateral_enclosure: QccpClearingFrtbBoundV17,
    qccp_enclosure: Option<QccpClearingFrtbBoundV17>,
    cap_status: QccpClearingFrtbCapStatusV17,
    financial_bits_equal: bool,
}

#[derive(Clone, Copy)]
struct ScalarLeafNumbers {
    objective: f64,
    bilateral: f64,
    sbm_charge: f64,
    qccp: Option<f64>,
}

enum ScalarLeafCheck {
    Infeasible {
        route_lo: f64,
    },
    Feasible {
        numbers: ScalarLeafNumbers,
        obj_bound: QccpClearingFrtbBoundV17,
        bilateral_bound: QccpClearingFrtbBoundV17,
        qccp_bound: Option<QccpClearingFrtbBoundV17>,
    },
}

fn check_leaf_scalar<const Q: usize>(
    p: &PreparedQccpClearingFrtbBnbV17<Q>,
    decision: &QccpClearingFrtbDecisionV17,
) -> Result<ScalarLeafCheck, QccpClearingFrtbBnbErrorV17> {
    let eval = eval_leaf_generic::<f64, Q>(p, decision, |raw, _| raw)?;
    if let Some(cap) = p.capital_cap {
        let route_bound = outward(eval.route_capital)?;
        if route_bound.lo() > cap {
            return Ok(ScalarLeafCheck::Infeasible {
                route_lo: route_bound.lo(),
            });
        }
    }
    let obj_bound = outward(eval.objective)?;
    let bilateral_bound = outward(eval.bilateral)?;
    let qccp_bound = eval.qccp.map(outward).transpose()?;
    Ok(ScalarLeafCheck::Feasible {
        numbers: ScalarLeafNumbers {
            objective: eval.objective,
            bilateral: eval.bilateral,
            sbm_charge: eval.sbm_report.charge,
            qccp: eval.qccp,
        },
        obj_bound,
        bilateral_bound,
        qccp_bound,
    })
}

#[inline]
pub(super) fn symmetrize_jet<const Q: usize>(jet: &mut Dual2<Q>) {
    for i in 0..Q {
        for j in (i + 1)..Q {
            let sym = 0.5 * (jet.d2[i][j] + jet.d2[j][i]);
            jet.d2[i][j] = sym;
            jet.d2[j][i] = sym;
        }
    }
}

pub(super) fn symmetrize_sbm_report<const Q: usize>(sbm: &mut FrtbSbmReportV17<Dual2<Q>>) {
    for sc in [&mut sbm.low, &mut sbm.medium, &mut sbm.high] {
        symmetrize_jet(&mut sc.delta);
        symmetrize_jet(&mut sc.vega);
        symmetrize_jet(&mut sc.curvature);
        symmetrize_jet(&mut sc.total);
    }
    symmetrize_jet(&mut sbm.charge);
    symmetrize_jet(&mut sbm.rrao.exotic_residual_charge);
    symmetrize_jet(&mut sbm.rrao.other_residual_charge);
    symmetrize_jet(&mut sbm.rrao.total);
}

pub(super) fn symmetrize_qccp_report<const Q: usize>(qccp: &mut QccpReportV17<Dual2<Q>>) {
    symmetrize_jet(&mut qccp.k_ccp);
    symmetrize_jet(&mut qccp.total_trade_exposure_capital);
    symmetrize_jet(&mut qccp.total_default_fund_capital);
    symmetrize_jet(&mut qccp.uncapped_k_cm);
    symmetrize_jet(&mut qccp.total_k_cm);
    if let Some(ref mut cap) = qccp.non_qccp_cap {
        symmetrize_jet(cap);
    }
    for m in &mut qccp.members {
        symmetrize_jet(&mut m.ead);
        symmetrize_jet(&mut m.trade_exposure_risk_weight);
        symmetrize_jet(&mut m.trade_exposure_capital);
        symmetrize_jet(&mut m.default_fund_capital);
        symmetrize_jet(&mut m.k_cm);
    }
}

#[inline(never)]
fn lift_scalar_to_dual_leaf<const Q: usize>(
    p: &PreparedQccpClearingFrtbBnbV17<Q>,
    decision: QccpClearingFrtbDecisionV17,
    scalar: ScalarLeafNumbers,
    obj_bound: QccpClearingFrtbBoundV17,
    bilateral_bound: QccpClearingFrtbBoundV17,
    qccp_bound: Option<QccpClearingFrtbBoundV17>,
) -> Result<Box<Leaf<Q>>, QccpClearingFrtbBnbErrorV17> {
    let mut dual = eval_leaf_generic::<Dual2<Q>, Q>(p, &decision, Dual2::variable)?;
    symmetrize_jet(&mut dual.objective);
    symmetrize_jet(&mut dual.bilateral);
    if let Some(ref mut q) = dual.qccp {
        symmetrize_jet(q);
    }
    symmetrize_sbm_report(&mut dual.sbm_report);
    if let Some(ref mut qr) = dual.qccp_report {
        symmetrize_qccp_report(qr);
    }
    let bits_equal = canonical_f64_bits(dual.objective.val) == canonical_f64_bits(scalar.objective)
        && canonical_f64_bits(dual.bilateral.val) == canonical_f64_bits(scalar.bilateral)
        && canonical_f64_bits(dual.sbm_report.charge.val) == canonical_f64_bits(scalar.sbm_charge)
        && match (dual.qccp.as_ref(), scalar.qccp) {
            (Some(dq), Some(sq)) => canonical_f64_bits(dq.val) == canonical_f64_bits(sq),
            (None, None) => true,
            _ => false,
        };
    let GenericLeafEval {
        objective,
        bilateral,
        qccp,
        route_capital: _,
        sbm_report,
        qccp_report,
        cap_status,
    } = *dual;
    let objective_value = objective.val;
    Ok(Box::new(Leaf {
        decision,
        objective,
        objective_value,
        bilateral,
        qccp,
        sbm: sbm_report,
        qccp_report,
        interval: obj_bound,
        bilateral_enclosure: bilateral_bound,
        qccp_enclosure: qccp_bound,
        cap_status,
        financial_bits_equal: bits_equal,
    }))
}

fn evaluate_leaf_outcome<const Q: usize>(
    p: &PreparedQccpClearingFrtbBnbV17<Q>,
    rank: usize,
) -> Result<Result<Box<Leaf<Q>>, f64>, QccpClearingFrtbBnbErrorV17> {
    if rank >= p.cardinality {
        return invalid("rank outside prepared topology");
    }
    let decision = decode(p, rank);
    match check_leaf_scalar(p, &decision)? {
        ScalarLeafCheck::Infeasible { route_lo } => Ok(Err(route_lo)),
        ScalarLeafCheck::Feasible {
            numbers,
            obj_bound,
            bilateral_bound,
            qccp_bound,
        } => Ok(Ok(lift_scalar_to_dual_leaf(
            p,
            decision,
            numbers,
            obj_bound,
            bilateral_bound,
            qccp_bound,
        )?)),
    }
}

fn evaluate_leaf<const Q: usize>(
    p: &PreparedQccpClearingFrtbBnbV17<Q>,
    rank: usize,
) -> Result<Option<Box<Leaf<Q>>>, QccpClearingFrtbBnbErrorV17> {
    Ok(evaluate_leaf_outcome(p, rank)?.ok())
}

#[inline]
fn decision_key_cmp(
    a_val: f64,
    a: &QccpClearingFrtbDecisionV17,
    b_val: f64,
    b: &QccpClearingFrtbDecisionV17,
) -> Ordering {
    canon_f64_cmp(a_val, b_val)
        .then_with(|| a.compression_lot.cmp(&b.compression_lot))
        .then_with(|| a.route.cmp(&b.route))
        .then_with(|| a.book.cmp(&b.book))
        .then_with(|| {
            a.client_account_route
                .unwrap_or(usize::MAX)
                .cmp(&b.client_account_route.unwrap_or(usize::MAX))
        })
        .then_with(|| a.default_fund_route.cmp(&b.default_fund_route))
        .then_with(|| a.rank.cmp(&b.rank))
}

fn decision_cmp<const Q: usize>(a: &Leaf<Q>, b: &Leaf<Q>) -> Ordering {
    decision_key_cmp(
        a.objective_value,
        &a.decision,
        b.objective_value,
        &b.decision,
    )
}

fn into_winner<const Q: usize>(leaf: Leaf<Q>) -> QccpClearingFrtbWinnerV17<Q> {
    QccpClearingFrtbWinnerV17 {
        decision: leaf.decision,
        objective: leaf.objective,
        bilateral_capital: leaf.bilateral,
        qccp_capital: leaf.qccp,
        sbm: leaf.sbm,
        qccp: leaf.qccp_report,
        interval_proof: leaf.interval,
        bilateral_enclosure: leaf.bilateral_enclosure,
        qccp_enclosure: leaf.qccp_enclosure,
        cap_status: leaf.cap_status,
        financial_bits_equal: leaf.financial_bits_equal,
    }
}

// ---------- Outward-rounded IEEE-754 interval regulatory evaluator ----------

fn profile_multiplier(profile: FrtbSbmRegulatoryProfileV17, class: FrtbSbmRiskClassV17) -> f64 {
    match (profile, class) {
        (FrtbSbmRegulatoryProfileV17::NfraOrder4Annex14V17, FrtbSbmRiskClassV17::Girr) => 0.75,
        (FrtbSbmRegulatoryProfileV17::NfraOrder4Annex14V17, FrtbSbmRiskClassV17::CsrNonSec) => 0.85,
        _ => 1.0,
    }
}

pub(super) fn qccp_rw(profile: QccpRegulatoryProfileV17) -> f64 {
    match profile {
        QccpRegulatoryProfileV17::BaselCre54 => 0.20,
        QccpRegulatoryProfileV17::NfraOrder4Annex10V17 => 0.15,
    }
}

fn power_two_scale(max_abs: f64) -> f64 {
    if max_abs == 0.0 {
        return 1.0;
    }
    let e = max_abs.log2().floor().clamp(-1074.0, 1023.0) as i32;
    let s = 2.0_f64.powi(e);
    if s == 0.0 || !s.is_finite() {
        max_abs
    } else {
        s
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum QuadSign {
    Positive,
    Negative,
    ZeroExact,
    Uncertified,
}

pub(super) struct IvScratch {
    pub(super) u_hull: Vec<Iv>,
    ws: Vec<Iv>,
    coeff: Vec<f64>,
    rows_id: Vec<u32>,
    rows_k: Vec<Iv>,
    rows_s: Vec<Iv>,
    clamped: Vec<Iv>,
    up: Vec<Iv>,
    down: Vec<Iv>,
    curv_diag: Vec<Iv>,
    pub(super) eads: Vec<Iv>,
    pub(super) df_alloc: Vec<Iv>,
}

impl IvScratch {
    pub(super) fn new(q: usize) -> Self {
        Self {
            u_hull: vec![Iv::Uncertified; q],
            ws: Vec::with_capacity(16),
            coeff: Vec::with_capacity(32),
            rows_id: Vec::with_capacity(8),
            rows_k: Vec::with_capacity(8),
            rows_s: Vec::with_capacity(8),
            clamped: Vec::with_capacity(8),
            up: Vec::with_capacity(16),
            down: Vec::with_capacity(16),
            curv_diag: Vec::with_capacity(16),
            eads: Vec::with_capacity(8),
            df_alloc: Vec::with_capacity(8),
        }
    }
}

fn iv_mixed_root(diag: &[Iv], pair: &[Iv], coeff: &[f64]) -> (Iv, QuadSign) {
    let n = diag.len();
    if n == 0 {
        return (Iv::point(0.0), QuadSign::ZeroExact);
    }
    let mut max_abs = 0.0_f64;
    for x in diag.iter().chain(pair.iter()) {
        let Iv::Finite { lo, hi } = *x else {
            return (Iv::Uncertified, QuadSign::Uncertified);
        };
        max_abs = max_abs.max(lo.abs()).max(hi.abs());
    }
    if !max_abs.is_finite() {
        return (Iv::Uncertified, QuadSign::Uncertified);
    }
    if max_abs == 0.0 {
        return (Iv::point(0.0), QuadSign::ZeroExact);
    }
    let scale = power_two_scale(max_abs);
    let scale_iv = Iv::point(scale);
    let mut q = Iv::point(0.0);
    for &d in diag {
        q = q.add(d.div(scale_iv).square());
    }
    let mut p_idx = 0usize;
    for i in 0..n {
        let pi = pair[i].div(scale_iv);
        for &pj_raw in pair.iter().take(n).skip(i + 1) {
            let c = Iv::point(2.0 * coeff[p_idx]);
            p_idx += 1;
            q = q.add(c.mul(pi).mul(pj_raw.div(scale_iv)));
        }
    }
    match q {
        Iv::Finite { lo, .. } if lo > 0.0 => {
            (q.sqrt_strictly_positive().mul(scale_iv), QuadSign::Positive)
        }
        Iv::Finite { hi, .. } if hi < 0.0 => (Iv::point(0.0), QuadSign::Negative),
        Iv::Finite { lo: 0.0, hi: 0.0 } => (Iv::point(0.0), QuadSign::ZeroExact),
        _ => (Iv::Uncertified, QuadSign::Uncertified),
    }
}

fn iv_inter_corr(
    spec: &FrtbSbmSpecV17<f64>,
    class: FrtbSbmRiskClassV17,
    left: u32,
    right: u32,
    scenario: FrtbSbmScenarioV17,
) -> f64 {
    spec.inter_bucket_corr
        .iter()
        .find(|c| {
            c.risk_class == class
                && ((c.left_bucket == left && c.right_bucket == right)
                    || (c.left_bucket == right && c.right_bucket == left))
        })
        .map_or(0.0, |c| scenario_correlation_v17(c.rho, scenario))
}

fn iv_class_delta_vega<const Q: usize>(
    spec: &FrtbSbmSpecV17<f64>,
    class: FrtbSbmRiskClassV17,
    scenario: FrtbSbmScenarioV17,
    risk_type: FrtbSbmRiskTypeV17,
    comp_scale: f64,
    book_scale: f64,
    scratch: &mut IvScratch,
) -> Iv {
    scratch.rows_id.clear();
    scratch.rows_k.clear();
    scratch.rows_s.clear();
    let mult = profile_multiplier(spec.profile, class);
    let pos_scale = comp_scale * book_scale;

    for (b_idx, b) in spec.buckets.iter().enumerate() {
        if b.risk_class != class {
            continue;
        }
        scratch.ws.clear();
        match risk_type {
            FrtbSbmRiskTypeV17::Delta => {
                if b.delta_sensitivities.is_empty() {
                    continue;
                }
                for (i, (&d0, &rw)) in b
                    .delta_sensitivities
                    .iter()
                    .zip(&b.delta_risk_weights)
                    .enumerate()
                {
                    let delta_iv = Iv::point(d0 * comp_scale)
                        .add(scratch.u_hull[(b_idx + i) % Q].mul(Iv::point(1.0e-4)))
                        .mul(Iv::point(book_scale));
                    scratch.ws.push(delta_iv.mul(Iv::point(rw * mult)));
                }
            }
            FrtbSbmRiskTypeV17::Vega => {
                if b.vega_sensitivities.is_empty() {
                    continue;
                }
                for (&v0, &rw) in b.vega_sensitivities.iter().zip(&b.vega_risk_weights) {
                    scratch
                        .ws
                        .push(Iv::point(v0 * pos_scale).mul(Iv::point(rw * mult)));
                }
            }
            FrtbSbmRiskTypeV17::Curvature => continue,
        }

        let n = scratch.ws.len();
        scratch.coeff.clear();
        for i in 0..n {
            for j in (i + 1)..n {
                scratch.coeff.push(scenario_correlation_v17(
                    b.intra_bucket_corr[i * n + j],
                    scenario,
                ));
            }
        }
        let (kb, sign) = iv_mixed_root(&scratch.ws, &scratch.ws, &scratch.coeff);
        if matches!(sign, QuadSign::Uncertified | QuadSign::Negative) {
            return Iv::Uncertified;
        }
        let mut s = Iv::point(0.0);
        for &w in &scratch.ws {
            s = s.add(w);
        }
        scratch.rows_id.push(b.bucket_id);
        scratch.rows_k.push(kb);
        scratch.rows_s.push(s);
    }

    if scratch.rows_id.is_empty() {
        return Iv::point(0.0);
    }
    let m = scratch.rows_id.len();
    scratch.coeff.clear();
    for i in 0..m {
        for j in (i + 1)..m {
            scratch.coeff.push(iv_inter_corr(
                spec,
                class,
                scratch.rows_id[i],
                scratch.rows_id[j],
                scenario,
            ));
        }
    }
    let (out, sign) = iv_mixed_root(&scratch.rows_k, &scratch.rows_s, &scratch.coeff);
    match sign {
        QuadSign::Positive | QuadSign::ZeroExact => out,
        QuadSign::Negative => {
            scratch.clamped.clear();
            for i in 0..m {
                let s = scratch.rows_s[i];
                let k = scratch.rows_k[i];
                let (Iv::Finite { lo: slo, hi: shi }, Iv::Finite { lo: klo, hi: khi }) = (s, k)
                else {
                    return Iv::Uncertified;
                };
                if slo > khi {
                    scratch.clamped.push(k);
                } else if shi < -khi {
                    scratch.clamped.push(k.neg());
                } else if slo >= -klo && shi <= klo {
                    scratch.clamped.push(s);
                } else {
                    return Iv::Uncertified;
                }
            }
            let (alt, alt_sign) = iv_mixed_root(&scratch.rows_k, &scratch.clamped, &scratch.coeff);
            match alt_sign {
                QuadSign::Positive | QuadSign::ZeroExact => alt,
                _ => Iv::Uncertified,
            }
        }
        QuadSign::Uncertified => Iv::Uncertified,
    }
}

#[inline]
fn iv_psi(x: Iv, y: Iv) -> Option<f64> {
    let (Iv::Finite { lo: xlo, hi: xhi }, Iv::Finite { lo: ylo, hi: yhi }) = (x, y) else {
        return None;
    };
    if xhi < 0.0 && yhi < 0.0 {
        Some(0.0)
    } else if xlo >= 0.0 || ylo >= 0.0 {
        Some(1.0)
    } else {
        None
    }
}

#[inline]
fn iv_pos_part(x: Iv) -> Iv {
    match x {
        Iv::Finite { lo, hi } if lo >= 0.0 => Iv::raw(lo, hi),
        Iv::Finite { hi, .. } if hi <= 0.0 => Iv::point(0.0),
        _ => Iv::Uncertified,
    }
}

fn iv_curv_bucket(
    xs: &[Iv],
    intra_corr: &[f64],
    scenario: FrtbSbmScenarioV17,
    diag_buf: &mut Vec<Iv>,
    coeff_buf: &mut Vec<f64>,
) -> Iv {
    let n = xs.len();
    diag_buf.clear();
    coeff_buf.clear();
    for &x in xs {
        let p = iv_pos_part(x);
        if matches!(p, Iv::Uncertified) {
            return Iv::Uncertified;
        }
        diag_buf.push(p);
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let rho = scenario_correlation_v17(intra_corr[i * n + j], scenario);
            let Some(psi) = iv_psi(xs[i], xs[j]) else {
                return Iv::Uncertified;
            };
            coeff_buf.push(rho * rho * psi);
        }
    }
    let (k, sign) = iv_mixed_root(diag_buf, xs, coeff_buf);
    match sign {
        QuadSign::Positive | QuadSign::ZeroExact => k,
        _ => Iv::Uncertified,
    }
}

fn iv_class_curvature<const Q: usize>(
    spec: &FrtbSbmSpecV17<f64>,
    class: FrtbSbmRiskClassV17,
    scenario: FrtbSbmScenarioV17,
    comp_scale: f64,
    book_scale: f64,
    scratch: &mut IvScratch,
) -> Iv {
    scratch.rows_id.clear();
    scratch.rows_k.clear();
    scratch.rows_s.clear();
    let mult = profile_multiplier(spec.profile, class);
    let pos_scale = comp_scale * book_scale;

    for (b_idx, b) in spec.buckets.iter().enumerate() {
        if b.risk_class != class || b.delta_sensitivities.is_empty() {
            continue;
        }
        let all_zero_curv = b.curvature_shock_weights.iter().all(|&w| w == 0.0)
            && b.curvature_up_pnl.iter().all(|&x| x == 0.0)
            && b.curvature_down_pnl.iter().all(|&x| x == 0.0);
        if all_zero_curv {
            scratch.rows_id.push(b.bucket_id);
            scratch.rows_k.push(Iv::point(0.0));
            scratch.rows_s.push(Iv::point(0.0));
            continue;
        }

        scratch.up.clear();
        scratch.down.clear();
        for i in 0..b.delta_sensitivities.len() {
            let shock = b.curvature_shock_weights[i] * mult;
            let delta_iv = Iv::point(b.delta_sensitivities[i] * comp_scale)
                .add(scratch.u_hull[(b_idx + i) % Q].mul(Iv::point(1.0e-4)))
                .mul(Iv::point(book_scale));
            let delta_shock = delta_iv.mul(Iv::point(shock));
            let up_pnl = Iv::point(b.curvature_up_pnl[i] * pos_scale);
            let down_pnl = Iv::point(b.curvature_down_pnl[i] * pos_scale);
            scratch.up.push(up_pnl.neg().add(delta_shock));
            scratch.down.push(down_pnl.neg().sub(delta_shock));
        }
        let kup = iv_curv_bucket(
            &scratch.up,
            &b.intra_bucket_corr,
            scenario,
            &mut scratch.curv_diag,
            &mut scratch.coeff,
        );
        let kdown = iv_curv_bucket(
            &scratch.down,
            &b.intra_bucket_corr,
            scenario,
            &mut scratch.curv_diag,
            &mut scratch.coeff,
        );
        let (Iv::Finite { lo: ulo, hi: uhi }, Iv::Finite { lo: dlo, hi: dhi }) = (kup, kdown)
        else {
            return Iv::Uncertified;
        };
        let mut sup = Iv::point(0.0);
        for &x in &scratch.up {
            sup = sup.add(x);
        }
        let mut sdown = Iv::point(0.0);
        for &x in &scratch.down {
            sdown = sdown.add(x);
        }
        let (sel_k, sel_s) = if ulo > dhi {
            (kup, sup)
        } else if dlo > uhi {
            (kdown, sdown)
        } else if ulo == 0.0 && uhi == 0.0 && dlo == 0.0 && dhi == 0.0 {
            let (Iv::Finite { lo: sulo, hi: suhi }, Iv::Finite { lo: sdlo, hi: sdhi }) =
                (sup, sdown)
            else {
                return Iv::Uncertified;
            };
            if sulo > sdhi {
                (kup, sup)
            } else if sdlo > suhi {
                (kdown, sdown)
            } else if sulo == 0.0 && suhi == 0.0 && sdlo == 0.0 && sdhi == 0.0 {
                (Iv::point(0.0), Iv::point(0.0))
            } else {
                return Iv::Uncertified;
            }
        } else {
            return Iv::Uncertified;
        };
        scratch.rows_id.push(b.bucket_id);
        scratch.rows_k.push(sel_k);
        scratch.rows_s.push(sel_s);
    }

    if scratch.rows_id.is_empty() {
        return Iv::point(0.0);
    }
    let m = scratch.rows_id.len();
    scratch.coeff.clear();
    for i in 0..m {
        for j in (i + 1)..m {
            let gamma = iv_inter_corr(
                spec,
                class,
                scratch.rows_id[i],
                scratch.rows_id[j],
                scenario,
            );
            let Some(psi) = iv_psi(scratch.rows_s[i], scratch.rows_s[j]) else {
                return Iv::Uncertified;
            };
            scratch.coeff.push(gamma * gamma * psi);
        }
    }
    let (out, sign) = iv_mixed_root(&scratch.rows_k, &scratch.rows_s, &scratch.coeff);
    match sign {
        QuadSign::Positive | QuadSign::ZeroExact => out,
        _ => Iv::Uncertified,
    }
}

pub(super) fn iv_sbm_charge<const Q: usize>(
    spec: &FrtbSbmSpecV17<f64>,
    comp_scale: f64,
    book_scale: f64,
    scratch: &mut IvScratch,
) -> Iv {
    let mut scen_totals = [Iv::point(0.0); 3];
    for (s_idx, scenario) in [
        FrtbSbmScenarioV17::Low,
        FrtbSbmScenarioV17::Medium,
        FrtbSbmScenarioV17::High,
    ]
    .into_iter()
    .enumerate()
    {
        let mut d = Iv::point(0.0);
        let mut v = Iv::point(0.0);
        let mut c = Iv::point(0.0);
        for class in [
            FrtbSbmRiskClassV17::Girr,
            FrtbSbmRiskClassV17::CsrNonSec,
            FrtbSbmRiskClassV17::Equity,
            FrtbSbmRiskClassV17::Commodity,
            FrtbSbmRiskClassV17::Fx,
        ] {
            d = d.add(iv_class_delta_vega::<Q>(
                spec,
                class,
                scenario,
                FrtbSbmRiskTypeV17::Delta,
                comp_scale,
                book_scale,
                scratch,
            ));
            v = v.add(iv_class_delta_vega::<Q>(
                spec,
                class,
                scenario,
                FrtbSbmRiskTypeV17::Vega,
                comp_scale,
                book_scale,
                scratch,
            ));
            c = c.add(iv_class_curvature::<Q>(
                spec, class, scenario, comp_scale, book_scale, scratch,
            ));
        }
        scen_totals[s_idx] = d.add(v).add(c);
    }
    scen_totals[0]
        .max_val(scen_totals[1])
        .max_val(scen_totals[2])
}

#[allow(clippy::too_many_arguments)]
pub(super) fn iv_qccp_k_cm_spec<const Q: usize>(
    qccp: &QccpSpecV17<f64>,
    qccp_groups: &[PreparedMemberGroup],
    qccp_ccp_prefunded: f64,
    client_account_routes: &[Option<usize>],
    default_fund_routes: &[usize],
    comp_scale: f64,
    a_range: Range<usize>,
    f_range: Range<usize>,
    scratch: &mut IvScratch,
) -> Iv {
    scratch.eads.clear();
    let mut total_ead = Iv::point(0.0);
    for (a_idx, a) in qccp.accounts.iter().enumerate() {
        let mut min_bs = f64::INFINITY;
        let mut max_bs = f64::NEG_INFINITY;
        for acct_pos in a_range.clone() {
            let w = account_route_weight(a_idx, client_account_routes[acct_pos]);
            let bs = a.ead * comp_scale * w;
            min_bs = min_bs.min(bs);
            max_bs = max_bs.max(bs);
        }
        let uk = scratch.u_hull[a_idx % Q];
        let factor = Iv::point(1.0).add(uk.square().mul(Iv::point(1.0e-8)));
        let ead_iv = Iv::raw(min_bs, max_bs).mul(factor);
        total_ead = total_ead.add(ead_iv);
        scratch.eads.push(ead_iv);
    }

    let k_ccp = total_ead.mul(Iv::point(qccp_rw(qccp.profile) * 0.08));

    let df_min_scale = default_fund_scale(default_fund_routes[f_range.start]);
    let df_max_scale = default_fund_scale(default_fund_routes[f_range.end - 1]);
    let mut df_cm = Iv::point(0.0);
    for g in qccp_groups {
        let lo = g.member_prefunded * df_min_scale;
        let hi = g.member_prefunded * df_max_scale;
        df_cm = df_cm.add(Iv::raw(lo.min(hi), lo.max(hi)));
    }
    let denom = Iv::point(qccp_ccp_prefunded).add(df_cm);

    scratch.df_alloc.resize(qccp.accounts.len(), Iv::point(0.0));
    for g in qccp_groups {
        let lo = g.member_prefunded * df_min_scale;
        let hi = g.member_prefunded * df_max_scale;
        let df_m = Iv::raw(lo.min(hi), lo.max(hi));
        let k_member = match denom {
            Iv::Finite { lo: 0.0, hi: 0.0 } => Iv::point(0.0),
            Iv::Finite { lo: dlo, .. } if dlo > 0.0 => {
                let ratio = k_ccp.mul(df_m).div(denom);
                let floor = df_m.mul(Iv::point(0.08)).mul(Iv::point(0.02));
                ratio.max_val(floor)
            }
            _ => return Iv::Uncertified,
        };
        let mut member_ead = Iv::point(0.0);
        for &idx in &g.account_indices {
            member_ead = member_ead.add(scratch.eads[idx]);
        }
        for &idx in &g.account_indices {
            let share = match member_ead {
                Iv::Finite { lo: 0.0, hi: 0.0 } => Iv::point(1.0 / g.account_indices.len() as f64),
                Iv::Finite { lo: mlo, .. } if mlo > 0.0 => scratch.eads[idx].div(member_ead),
                _ => return Iv::Uncertified,
            };
            scratch.df_alloc[idx] = k_member.mul(share);
        }
    }

    let mut total_trade = Iv::point(0.0);
    let mut total_df = Iv::point(0.0);
    for (i, a) in qccp.accounts.iter().enumerate() {
        let rw = match (a.identity, a.client_protection) {
            (QccpSubAccountIdentityV17::Client, Some(QccpClientProtectionV17::Unprotected)) => 0.04,
            _ => 0.02,
        };
        let trade = scratch.eads[i].mul(Iv::point(0.08 * rw));
        total_trade = total_trade.add(trade);
        total_df = total_df.add(scratch.df_alloc[i]);
    }
    let uncapped = total_trade.add(total_df);
    if let Some(cap) = qccp.non_qccp_cap {
        uncapped.min_val(Iv::point(cap))
    } else {
        uncapped
    }
}

fn iv_qccp_k_cm<const Q: usize>(
    p: &PreparedQccpClearingFrtbBnbV17<Q>,
    comp_scale: f64,
    a_range: Range<usize>,
    f_range: Range<usize>,
    scratch: &mut IvScratch,
) -> Iv {
    iv_qccp_k_cm_spec::<Q>(
        &p.qccp,
        &p.qccp_groups,
        p.qccp_ccp_prefunded,
        &p.axes.client_account_routes,
        &p.axes.default_fund_routes,
        comp_scale,
        a_range,
        f_range,
        scratch,
    )
}

#[derive(Clone, Copy)]
struct BlockCoords {
    route_idx: usize,
    book_idx: usize,
    lot_idx: usize,
}

struct SubtreeBounds {
    route_cap_lo: f64,
    obj_lo: f64,
}

fn iv_eval_subtree<const Q: usize>(
    p: &PreparedQccpClearingFrtbBnbV17<Q>,
    block: BlockCoords,
    h_range: Range<usize>,
    a_range: Range<usize>,
    f_range: Range<usize>,
    scratch: &mut IvScratch,
) -> Option<SubtreeBounds> {
    let route = p.axes.routes[block.route_idx];
    let book = p.axes.books[block.book_idx];
    let compression_lot = p.axes.compression_lots[block.lot_idx];
    let mut min_hedge_quad_lo = f64::INFINITY;
    let mut max_hedge_quad_hi = f64::NEG_INFINITY;
    for k in 0..Q {
        scratch.u_hull[k] = p.u_per_hedge[h_range.start][k];
    }
    for h_idx in h_range {
        let Iv::Finite { lo, hi } = p.hedge_quad_per_hedge[h_idx] else {
            return None;
        };
        min_hedge_quad_lo = min_hedge_quad_lo.min(lo);
        max_hedge_quad_hi = max_hedge_quad_hi.max(hi);
        for (dst, &src) in scratch.u_hull.iter_mut().zip(&p.u_per_hedge[h_idx]) {
            *dst = dst.hull(src);
        }
    }
    let hedge_quad_iv = Iv::raw(min_hedge_quad_lo, max_hedge_quad_hi);

    let comp_scale = compression_scale(compression_lot);
    let comp_cost = compression_cost(compression_lot);
    let (book_scale, book_cost) = book_scale_and_cost(book);

    let sbm_charge = iv_sbm_charge::<Q>(&p.sbm, comp_scale, book_scale, scratch);
    let bilateral = sbm_charge.add(Iv::point(p.base_rrao_total));
    let route_cap = if route == QccpClearingFrtbRouteV17::Qccp {
        let k_cm = iv_qccp_k_cm(p, comp_scale, a_range, f_range, scratch);
        bilateral.add(k_cm)
    } else {
        bilateral
    };
    let obj = route_cap
        .add(hedge_quad_iv)
        .add(Iv::point(comp_cost + book_cost));
    match (route_cap, obj) {
        (Iv::Finite { lo: r_lo, .. }, Iv::Finite { lo: o_lo, .. }) => Some(SubtreeBounds {
            route_cap_lo: r_lo,
            obj_lo: o_lo,
        }),
        _ => None,
    }
}

struct BnbState<const Q: usize> {
    priced: usize,
    pruned: usize,
    best: Option<Box<Leaf<Q>>>,
    global_lo: Option<f64>,
    seed_rank: Option<usize>,
    scratch: IvScratch,
}

impl<const Q: usize> BnbState<Q> {
    #[inline]
    fn fold_lo(&mut self, lo: f64) {
        if lo.is_finite() {
            self.global_lo = Some(self.global_lo.map_or(lo, |g| g.min(lo)));
        }
    }

    fn visit_leaf(
        &mut self,
        p: &PreparedQccpClearingFrtbBnbV17<Q>,
        rank: usize,
    ) -> Result<(), QccpClearingFrtbBnbErrorV17> {
        if Some(rank) == self.seed_rank {
            return Ok(());
        }
        let decision = decode(p, rank);
        match check_leaf_scalar(p, &decision)? {
            ScalarLeafCheck::Infeasible { route_lo } => {
                self.fold_lo(route_lo);
                self.pruned += 1;
                Ok(())
            }
            ScalarLeafCheck::Feasible {
                numbers,
                obj_bound,
                bilateral_bound,
                qccp_bound,
            } => {
                if let Some(ref inc) = self.best
                    && canon_f64_cmp(obj_bound.lo(), inc.objective_value) == Ordering::Greater
                {
                    self.fold_lo(obj_bound.lo());
                    self.pruned += 1;
                    return Ok(());
                }
                let candidate = lift_scalar_to_dual_leaf(
                    p,
                    decision,
                    numbers,
                    obj_bound,
                    bilateral_bound,
                    qccp_bound,
                )?;
                self.priced += 1;
                self.fold_lo(candidate.interval.lo());
                if self
                    .best
                    .as_ref()
                    .is_none_or(|inc| decision_cmp(&candidate, inc) == Ordering::Less)
                {
                    self.best = Some(candidate);
                }
                Ok(())
            }
        }
    }

    fn search_subtree(
        &mut self,
        p: &PreparedQccpClearingFrtbBnbV17<Q>,
        block: BlockCoords,
        h_range: Range<usize>,
        a_range: Range<usize>,
        f_range: Range<usize>,
    ) -> Result<(), QccpClearingFrtbBnbErrorV17> {
        let total_leaves = h_range.len() * a_range.len() * f_range.len();
        if total_leaves == 0 {
            return Ok(());
        }
        if total_leaves == 1 {
            let rank = encode_indices(
                p,
                block.route_idx,
                block.book_idx,
                block.lot_idx,
                h_range.start,
                a_range.start,
                f_range.start,
            );
            return self.visit_leaf(p, rank);
        }

        let min_rank = encode_indices(
            p,
            block.route_idx,
            block.book_idx,
            block.lot_idx,
            h_range.start,
            a_range.start,
            f_range.start,
        );
        let max_rank = encode_indices(
            p,
            block.route_idx,
            block.book_idx,
            block.lot_idx,
            h_range.end - 1,
            a_range.end - 1,
            f_range.end - 1,
        );
        let contains_seed = self.seed_rank.is_some_and(|sr| {
            if sr < min_rank || sr > max_rank {
                return false;
            }
            let nf = p.axes.default_fund_routes.len();
            let na = p.axes.client_account_routes.len();
            let nh = p.axes.quote_hedges.len();
            let mut r = sr;
            let f = r % nf;
            r /= nf;
            let a = r % na;
            r /= na;
            let h = r % nh;
            f_range.contains(&f) && a_range.contains(&a) && h_range.contains(&h)
        });
        let unvisited = total_leaves - usize::from(contains_seed);
        if unvisited == 0 {
            return Ok(());
        }

        if let Some(bounds) = iv_eval_subtree(
            p,
            block,
            h_range.clone(),
            a_range.clone(),
            f_range.clone(),
            &mut self.scratch,
        ) {
            let cap_lo = bounds.route_cap_lo.next_down();
            if let Some(cap) = p.capital_cap
                && cap_lo.is_finite()
                && cap_lo > cap
            {
                self.fold_lo(cap_lo);
                self.pruned += unvisited;
                return Ok(());
            }
            if let Some(ref inc) = self.best
                && canon_f64_cmp(bounds.obj_lo, inc.objective_value) == Ordering::Greater
            {
                self.fold_lo(bounds.obj_lo.next_down());
                self.pruned += unvisited;
                return Ok(());
            }
        }

        if h_range.len() >= a_range.len() && h_range.len() >= f_range.len() {
            let mid = h_range.start + h_range.len() / 2;
            let left_quad = match p.hedge_quad_per_hedge[h_range.start] {
                Iv::Finite { lo, .. } => lo,
                Iv::Uncertified => f64::INFINITY,
            };
            let right_quad = match p.hedge_quad_per_hedge[mid] {
                Iv::Finite { lo, .. } => lo,
                Iv::Uncertified => f64::INFINITY,
            };
            if left_quad <= right_quad {
                self.search_subtree(
                    p,
                    block,
                    h_range.start..mid,
                    a_range.clone(),
                    f_range.clone(),
                )?;
                self.search_subtree(p, block, mid..h_range.end, a_range, f_range)?;
            } else {
                self.search_subtree(p, block, mid..h_range.end, a_range.clone(), f_range.clone())?;
                self.search_subtree(p, block, h_range.start..mid, a_range, f_range)?;
            }
        } else if a_range.len() >= f_range.len() {
            let mid = a_range.start + a_range.len() / 2;
            self.search_subtree(
                p,
                block,
                h_range.clone(),
                a_range.start..mid,
                f_range.clone(),
            )?;
            self.search_subtree(p, block, h_range, mid..a_range.end, f_range)?;
        } else {
            let mid = f_range.start + f_range.len() / 2;
            self.search_subtree(
                p,
                block,
                h_range.clone(),
                a_range.clone(),
                f_range.start..mid,
            )?;
            self.search_subtree(p, block, h_range, a_range, mid..f_range.end)?;
        }
        Ok(())
    }
}

#[inline(never)]
fn solve_full_grid_bnb<const Q: usize>(
    p: &PreparedQccpClearingFrtbBnbV17<Q>,
) -> Result<QccpClearingFrtbBnbReportV17<Q>, QccpClearingFrtbBnbErrorV17> {
    let mut blocks: Vec<(usize, usize, usize, f64)> = Vec::with_capacity(
        p.axes.routes.len() * p.axes.books.len() * p.axes.compression_lots.len(),
    );
    let mut best_probe: Option<(usize, QccpClearingFrtbDecisionV17, f64)> = None;

    for r_idx in 0..p.axes.routes.len() {
        for b_idx in 0..p.axes.books.len() {
            for l_idx in 0..p.axes.compression_lots.len() {
                let probe_rank = encode_indices(p, r_idx, b_idx, l_idx, p.best_hedge_idx, 0, 0);
                let probe_dec = decode(p, probe_rank);
                let block_score = match check_leaf_scalar(p, &probe_dec)? {
                    ScalarLeafCheck::Infeasible { .. } => f64::INFINITY,
                    ScalarLeafCheck::Feasible { numbers, .. } => {
                        let obj = numbers.objective;
                        if best_probe.as_ref().is_none_or(|(_, best_d, best_v)| {
                            decision_key_cmp(obj, &probe_dec, *best_v, best_d) == Ordering::Less
                        }) {
                            best_probe = Some((probe_rank, probe_dec, obj));
                        }
                        obj
                    }
                };
                blocks.push((r_idx, b_idx, l_idx, block_score));
            }
        }
    }

    blocks.sort_by(|a, b| {
        canon_f64_cmp(a.3, b.3)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });

    let mut state = BnbState {
        priced: 0,
        pruned: 0,
        best: None,
        global_lo: None,
        seed_rank: None,
        scratch: IvScratch::new(Q),
    };

    if let Some((seed_rank, _, _)) = best_probe {
        match evaluate_leaf_outcome(p, seed_rank)? {
            Ok(seed_leaf) => {
                state.fold_lo(seed_leaf.interval.lo());
                state.priced += 1;
                state.best = Some(seed_leaf);
                state.seed_rank = Some(seed_rank);
            }
            Err(route_lo) => {
                state.fold_lo(route_lo);
                state.pruned += 1;
                state.seed_rank = Some(seed_rank);
            }
        }
    }

    let nh = p.axes.quote_hedges.len();
    let na = p.axes.client_account_routes.len();
    let nf = p.axes.default_fund_routes.len();
    for &(route_idx, book_idx, lot_idx, _) in &blocks {
        state.search_subtree(
            p,
            BlockCoords {
                route_idx,
                book_idx,
                lot_idx,
            },
            0..nh,
            0..na,
            0..nf,
        )?;
    }

    let status = if state.best.is_some() {
        QccpClearingFrtbSearchStatusV17::GlobalGridOptimum
    } else {
        QccpClearingFrtbSearchStatusV17::InfeasibleGrid
    };
    let winner = state.best.map(|b| into_winner(*b));
    let incumbent_enclosure = winner.as_ref().map(|w| w.interval_proof);
    Ok(QccpClearingFrtbBnbReportV17 {
        context: p.context.clone(),
        proof_scope: QCCP_CLEARING_FRTB_PROOF_SCOPE_V17,
        topology_digest: p.topology_digest,
        full_cardinality: p.cardinality,
        searched_prefix: p.cardinality,
        priced_leaves: state.priced,
        pruned_leaves: state.pruned,
        uncertified_nodes: 0,
        status,
        winner,
        search_domain_lower_bound: state.global_lo,
        incumbent_enclosure,
    })
}

#[inline(never)]
fn solve_prefix<const Q: usize>(
    p: &PreparedQccpClearingFrtbBnbV17<Q>,
    budget: usize,
    bnb: bool,
) -> Result<QccpClearingFrtbBnbReportV17<Q>, QccpClearingFrtbBnbErrorV17> {
    let limit = budget.min(p.cardinality);
    let mut priced = 0usize;
    let mut pruned = 0usize;
    let mut searched = 0usize;
    let mut best: Option<Box<Leaf<Q>>> = None;
    let mut global_lo: Option<f64> = None;

    for rank in 0..limit {
        searched += 1;
        let decision = decode(p, rank);
        match check_leaf_scalar(p, &decision)? {
            ScalarLeafCheck::Infeasible { route_lo } => {
                if route_lo.is_finite() {
                    global_lo = Some(global_lo.map_or(route_lo, |g| g.min(route_lo)));
                }
                pruned += 1;
            }
            ScalarLeafCheck::Feasible {
                numbers,
                obj_bound,
                bilateral_bound,
                qccp_bound,
            } => {
                if bnb
                    && let Some(ref inc) = best
                    && canon_f64_cmp(obj_bound.lo(), inc.objective_value) == Ordering::Greater
                {
                    global_lo = Some(global_lo.map_or(obj_bound.lo(), |g| g.min(obj_bound.lo())));
                    pruned += 1;
                    continue;
                }
                let candidate = lift_scalar_to_dual_leaf(
                    p,
                    decision,
                    numbers,
                    obj_bound,
                    bilateral_bound,
                    qccp_bound,
                )?;
                priced += 1;
                global_lo = Some(
                    global_lo.map_or(candidate.interval.lo(), |g| g.min(candidate.interval.lo())),
                );
                if best
                    .as_ref()
                    .is_none_or(|b| decision_cmp(&candidate, b) == Ordering::Less)
                {
                    best = Some(candidate);
                }
            }
        }
    }

    let uncertified = p.cardinality - limit;
    let status = if limit < p.cardinality {
        QccpClearingFrtbSearchStatusV17::BudgetLimited
    } else if best.is_some() {
        QccpClearingFrtbSearchStatusV17::GlobalGridOptimum
    } else {
        QccpClearingFrtbSearchStatusV17::InfeasibleGrid
    };
    let winner = best.map(|b| into_winner(*b));
    let incumbent_enclosure = winner.as_ref().map(|w| w.interval_proof);
    Ok(QccpClearingFrtbBnbReportV17 {
        context: p.context.clone(),
        proof_scope: QCCP_CLEARING_FRTB_PROOF_SCOPE_V17,
        topology_digest: p.topology_digest,
        full_cardinality: p.cardinality,
        searched_prefix: searched,
        priced_leaves: priced,
        pruned_leaves: pruned,
        uncertified_nodes: uncertified,
        status,
        winner,
        search_domain_lower_bound: global_lo,
        incumbent_enclosure,
    })
}

#[inline(never)]
pub fn solve_qccp_clearing_frtb_exhaustive_v17<const Q: usize>(
    prepared: &PreparedQccpClearingFrtbBnbV17<Q>,
    budget: usize,
) -> Result<QccpClearingFrtbBnbReportV17<Q>, QccpClearingFrtbBnbErrorV17> {
    solve_prefix(prepared, budget, false)
}

#[inline(never)]
pub fn solve_qccp_clearing_frtb_bnb_v17<const Q: usize>(
    prepared: &PreparedQccpClearingFrtbBnbV17<Q>,
    budget: usize,
) -> Result<QccpClearingFrtbBnbReportV17<Q>, QccpClearingFrtbBnbErrorV17> {
    if budget >= prepared.cardinality {
        solve_full_grid_bnb(prepared)
    } else {
        solve_prefix(prepared, budget, true)
    }
}

fn validate_report<const Q: usize>(
    r: &QccpClearingFrtbBnbReportV17<Q>,
) -> Result<(), QccpClearingFrtbBnbErrorV17> {
    if r.proof_scope != QCCP_CLEARING_FRTB_PROOF_SCOPE_V17
        || r.full_cardinality == 0
        || r.searched_prefix > r.full_cardinality
        || r.priced_leaves + r.pruned_leaves > r.searched_prefix
    {
        return invalid("invalid report accounting or proof scope");
    }
    match r.status {
        QccpClearingFrtbSearchStatusV17::GlobalGridOptimum
        | QccpClearingFrtbSearchStatusV17::InfeasibleGrid
            if r.searched_prefix != r.full_cardinality
                || r.priced_leaves + r.pruned_leaves != r.full_cardinality
                || r.uncertified_nodes != 0 =>
        {
            return invalid("global report has incomplete search accounting");
        }
        QccpClearingFrtbSearchStatusV17::BudgetLimited
            if r.searched_prefix == r.full_cardinality =>
        {
            return invalid("budget-limited report searched the complete grid");
        }
        _ => {}
    }
    if matches!(r.status, QccpClearingFrtbSearchStatusV17::GlobalGridOptimum) && r.winner.is_none()
    {
        return invalid("global optimum report has no winner");
    }
    if matches!(r.status, QccpClearingFrtbSearchStatusV17::InfeasibleGrid) && r.winner.is_some() {
        return invalid("infeasible report has a winner");
    }
    if let Some(lo) = r.search_domain_lower_bound
        && !lo.is_finite()
    {
        return invalid("non-finite domain lower bound");
    }
    if let Some(w) = &r.winner {
        let sbm_finite = [&w.sbm.low, &w.sbm.medium, &w.sbm.high].iter().all(|s| {
            s.delta.all_lanes_finite()
                && s.vega.all_lanes_finite()
                && s.curvature.all_lanes_finite()
                && s.total.all_lanes_finite()
        }) && w.sbm.charge.all_lanes_finite()
            && w.sbm.rrao.exotic_residual_charge.all_lanes_finite()
            && w.sbm.rrao.other_residual_charge.all_lanes_finite()
            && w.sbm.rrao.total.all_lanes_finite();
        if !w.objective.all_lanes_finite()
            || !w.bilateral_capital.all_lanes_finite()
            || !sbm_finite
            || !w.interval_proof.contains(w.objective.val())
            || !w.bilateral_enclosure.contains(w.bilateral_capital.val())
            || w.qccp.as_ref().is_some_and(|q| {
                !q.k_ccp.all_lanes_finite()
                    || !q.total_trade_exposure_capital.all_lanes_finite()
                    || !q.total_default_fund_capital.all_lanes_finite()
                    || !q.uncapped_k_cm.all_lanes_finite()
                    || !q.total_k_cm.all_lanes_finite()
                    || q.non_qccp_cap.is_some_and(|cap| !cap.all_lanes_finite())
                    || q.members.iter().any(|m| {
                        !m.ead.all_lanes_finite()
                            || !m.trade_exposure_risk_weight.all_lanes_finite()
                            || !m.trade_exposure_capital.all_lanes_finite()
                            || !m.default_fund_capital.all_lanes_finite()
                            || !m.k_cm.all_lanes_finite()
                    })
            })
        {
            return invalid("winner financial identity or enclosure failed");
        }
        if !w.financial_bits_equal {
            return invalid("winner scalar/AD financial parity failed");
        }
        if let Some(q) = w.qccp_capital
            && (!q.all_lanes_finite() || w.qccp_enclosure.is_none_or(|e| !e.contains(q.val())))
        {
            return invalid("QCCP capital enclosure failed");
        }
        if r.incumbent_enclosure
            .is_none_or(|e| !e.contains(w.objective.val()))
        {
            return invalid("incumbent enclosure failed");
        }
        if let Some(lo) = r.search_domain_lower_bound
            && lo > w.objective.val()
        {
            return invalid("domain lower bound exceeds winner objective");
        }
    }
    Ok(())
}

pub(super) fn same_jet<const Q: usize>(a: &Dual2<Q>, b: &Dual2<Q>) -> bool {
    canonical_f64_bits(a.val) == canonical_f64_bits(b.val)
        && a.d1
            .iter()
            .zip(b.d1.iter())
            .all(|(x, y)| canonical_f64_bits(*x) == canonical_f64_bits(*y))
        && a.d2.iter().zip(b.d2.iter()).all(|(ra, rb)| {
            ra.iter()
                .zip(rb.iter())
                .all(|(x, y)| canonical_f64_bits(*x) == canonical_f64_bits(*y))
        })
}

pub(super) fn compare_jet<const Q: usize>(
    a: &Dual2<Q>,
    b: &Dual2<Q>,
    max_diff: &mut f64,
    bits: &mut bool,
) {
    *bits &= same_jet(a, b);
    *max_diff = (*max_diff).max((a.val - b.val).abs());
}

pub(super) fn compare_f64(a: f64, b: f64, max_diff: &mut f64, bits: &mut bool) {
    *bits &= canonical_f64_bits(a) == canonical_f64_bits(b);
    *max_diff = (*max_diff).max((a - b).abs());
}

pub(super) fn compare_sbm<const Q: usize>(
    a: &FrtbSbmReportV17<Dual2<Q>>,
    b: &FrtbSbmReportV17<Dual2<Q>>,
    max_diff: &mut f64,
    bits: &mut bool,
) {
    for (x, y) in [(&a.low, &b.low), (&a.medium, &b.medium), (&a.high, &b.high)] {
        compare_jet(&x.delta, &y.delta, max_diff, bits);
        compare_jet(&x.vega, &y.vega, max_diff, bits);
        compare_jet(&x.curvature, &y.curvature, max_diff, bits);
        compare_jet(&x.total, &y.total, max_diff, bits);
    }
    compare_jet(&a.charge, &b.charge, max_diff, bits);
    compare_jet(
        &a.rrao.exotic_residual_charge,
        &b.rrao.exotic_residual_charge,
        max_diff,
        bits,
    );
    compare_jet(
        &a.rrao.other_residual_charge,
        &b.rrao.other_residual_charge,
        max_diff,
        bits,
    );
    compare_jet(&a.rrao.total, &b.rrao.total, max_diff, bits);
    *bits &= a.non_differentiable == b.non_differentiable && a.kinks == b.kinks;
}

pub(super) fn compare_qccp<const Q: usize>(
    a: &QccpReportV17<Dual2<Q>>,
    b: &QccpReportV17<Dual2<Q>>,
    max_diff: &mut f64,
    bits: &mut bool,
) {
    compare_jet(&a.k_ccp, &b.k_ccp, max_diff, bits);
    compare_jet(
        &a.total_trade_exposure_capital,
        &b.total_trade_exposure_capital,
        max_diff,
        bits,
    );
    compare_jet(
        &a.total_default_fund_capital,
        &b.total_default_fund_capital,
        max_diff,
        bits,
    );
    compare_jet(&a.uncapped_k_cm, &b.uncapped_k_cm, max_diff, bits);
    compare_jet(&a.total_k_cm, &b.total_k_cm, max_diff, bits);
    match (a.non_qccp_cap.as_ref(), b.non_qccp_cap.as_ref()) {
        (Some(x), Some(y)) => compare_jet(x, y, max_diff, bits),
        (None, None) => {}
        _ => *bits = false,
    }
    *bits &= a.members.len() == b.members.len()
        && a.cap_applied == b.cap_applied
        && a.non_differentiable == b.non_differentiable;
    for (x, y) in a.members.iter().zip(b.members.iter()) {
        *bits &= x.account_id == y.account_id
            && x.member_id == y.member_id
            && x.identity == y.identity
            && x.cap_applied == y.cap_applied;
        compare_jet(&x.ead, &y.ead, max_diff, bits);
        compare_jet(
            &x.trade_exposure_risk_weight,
            &y.trade_exposure_risk_weight,
            max_diff,
            bits,
        );
        compare_jet(
            &x.trade_exposure_capital,
            &y.trade_exposure_capital,
            max_diff,
            bits,
        );
        compare_jet(
            &x.default_fund_capital,
            &y.default_fund_capital,
            max_diff,
            bits,
        );
        compare_jet(&x.k_cm, &y.k_cm, max_diff, bits);
    }
}

#[inline(never)]
pub fn compare_qccp_clearing_frtb_reports_v17<const Q: usize>(
    baseline: &QccpClearingFrtbBnbReportV17<Q>,
    optimized: &QccpClearingFrtbBnbReportV17<Q>,
) -> Result<QccpClearingFrtbParityV17, QccpClearingFrtbBnbErrorV17> {
    validate_report(baseline)?;
    validate_report(optimized)?;
    if baseline.status == QccpClearingFrtbSearchStatusV17::BudgetLimited
        || optimized.status == QccpClearingFrtbSearchStatusV17::BudgetLimited
    {
        return Err(QccpClearingFrtbBnbErrorV17::UncertifiedBound(
            "global parity requires complete grid certificates".into(),
        ));
    }
    if baseline.topology_digest != optimized.topology_digest
        || baseline.context != optimized.context
        || baseline.full_cardinality != optimized.full_cardinality
    {
        return invalid("reports come from different prepared topologies");
    }
    let Some(a) = baseline.winner.as_ref() else {
        return Ok(QccpClearingFrtbParityV17 {
            parity_diff: if optimized.winner.is_none() {
                0.0
            } else {
                f64::INFINITY
            },
            financial_bits_equal: optimized.winner.is_none(),
        });
    };
    let Some(b) = optimized.winner.as_ref() else {
        return Ok(QccpClearingFrtbParityV17 {
            parity_diff: f64::INFINITY,
            financial_bits_equal: false,
        });
    };
    let mut max_diff: f64 = 0.0;
    let mut bits = true;
    compare_jet(&a.objective, &b.objective, &mut max_diff, &mut bits);
    compare_jet(
        &a.bilateral_capital,
        &b.bilateral_capital,
        &mut max_diff,
        &mut bits,
    );
    compare_sbm(&a.sbm, &b.sbm, &mut max_diff, &mut bits);
    match (a.qccp_capital.as_ref(), b.qccp_capital.as_ref()) {
        (Some(x), Some(y)) => compare_jet(x, y, &mut max_diff, &mut bits),
        (None, None) => {}
        _ => {
            bits = false;
            max_diff = f64::INFINITY;
        }
    }
    match (&a.qccp, &b.qccp) {
        (Some(x), Some(y)) => compare_qccp(x, y, &mut max_diff, &mut bits),
        (None, None) => {}
        _ => bits = false,
    }
    bits &= a.cap_status == b.cap_status && a.financial_bits_equal == b.financial_bits_equal;
    compare_f64(
        a.interval_proof.lo(),
        b.interval_proof.lo(),
        &mut max_diff,
        &mut bits,
    );
    compare_f64(
        a.interval_proof.hi(),
        b.interval_proof.hi(),
        &mut max_diff,
        &mut bits,
    );
    compare_f64(
        a.bilateral_enclosure.lo(),
        b.bilateral_enclosure.lo(),
        &mut max_diff,
        &mut bits,
    );
    compare_f64(
        a.bilateral_enclosure.hi(),
        b.bilateral_enclosure.hi(),
        &mut max_diff,
        &mut bits,
    );
    match (a.qccp_enclosure, b.qccp_enclosure) {
        (Some(x), Some(y)) => {
            compare_f64(x.lo(), y.lo(), &mut max_diff, &mut bits);
            compare_f64(x.hi(), y.hi(), &mut max_diff, &mut bits);
        }
        (None, None) => {}
        _ => bits = false,
    }
    if a.decision != b.decision {
        bits = false;
    }
    Ok(QccpClearingFrtbParityV17 {
        parity_diff: max_diff,
        financial_bits_equal: bits && max_diff == 0.0,
    })
}

pub fn evaluate_qccp_clearing_frtb_decision_v17<const Q: usize>(
    prepared: &PreparedQccpClearingFrtbBnbV17<Q>,
    rank: usize,
) -> Result<Option<QccpClearingFrtbWinnerV17<Q>>, QccpClearingFrtbBnbErrorV17> {
    Ok(evaluate_leaf(prepared, rank)?.map(|b| into_winner(*b)))
}

pub use self::{
    PreparedQccpClearingFrtbBnbV17 as PreparedQccpClearingFrtbBnb,
    QccpClearingFrtbAxesV17 as QccpClearingFrtbAxes,
    QccpClearingFrtbBnbErrorV17 as QccpClearingFrtbBnbError,
    QccpClearingFrtbBnbReportV17 as QccpClearingFrtbBnbReport,
    QccpClearingFrtbBnbSpecV17 as QccpClearingFrtbBnbSpec,
    QccpClearingFrtbBookV17 as QccpClearingFrtbBook,
    QccpClearingFrtbBoundV17 as QccpClearingFrtbBound,
    QccpClearingFrtbCapStatusV17 as QccpClearingFrtbCapStatus,
    QccpClearingFrtbContextV17 as QccpClearingFrtbContext,
    QccpClearingFrtbDecisionV17 as QccpClearingFrtbDecision,
    QccpClearingFrtbParityV17 as QccpClearingFrtbParity,
    QccpClearingFrtbRouteV17 as QccpClearingFrtbRoute,
    QccpClearingFrtbSearchStatusV17 as QccpClearingFrtbSearchStatus,
    QccpClearingFrtbWinnerV17 as QccpClearingFrtbWinner,
    QccpClearingQuoteCoordinateV17 as QccpClearingQuoteCoordinate,
    compare_qccp_clearing_frtb_reports_v17 as compare_qccp_clearing_frtb_reports,
    evaluate_qccp_clearing_frtb_decision_v17 as evaluate_qccp_clearing_frtb_decision,
    prepare_qccp_clearing_frtb_bnb_v17 as prepare_qccp_clearing_frtb_bnb,
    solve_qccp_clearing_frtb_bnb_v17 as solve_qccp_clearing_frtb_bnb,
    solve_qccp_clearing_frtb_exhaustive_v17 as solve_qccp_clearing_frtb_exhaustive,
};
