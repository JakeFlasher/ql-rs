//! Bilateral/QCCP routing and trading/banking-book certified interval branch-and-bound.
//!
//! Topologies are validated and compiled once. Exhaustive and branch-and-bound
//! solvers share the exact generic leaf evaluator over `f64` and `Dual2<Q>`, while
//! full-grid branch-and-bound prunes suboptimal or cap-infeasible subtrees via
//! outward-rounded IEEE-754 interval enclosures without instantiating `Dual2<Q>`.

use ql_ad::{Dual2, Real};
use ql_time::Date;
use ql_xva::frtb_sbm_qccp::{power_two_scale, profile_multiplier, qccp_rw};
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

    pub(super) fn weighted_square(self, weight: f64) -> Self {
        let w = Self::point(weight);
        match self.square() {
            Self::Uncertified => self.mul(w).mul(self).max_val(Self::point(0.)),
            sq => sq.mul(w),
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

macro_rules! define_outward_bound {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct $name {
            lo: f64,
            hi: f64,
        }

        impl $name {
            #[inline]
            pub fn lo(self) -> f64 {
                self.lo
            }

            #[inline]
            pub fn hi(self) -> f64 {
                self.hi
            }

            #[inline]
            pub fn endpoints(self) -> (f64, f64) {
                (self.lo, self.hi)
            }

            #[inline]
            pub fn contains(self, x: f64) -> bool {
                x.is_finite() && self.lo <= x && x <= self.hi
            }

            #[inline]
            fn from_outward_result<E>(
                value: f64,
                non_finite_val: impl FnOnce() -> E,
                non_finite_end: impl FnOnce() -> E,
            ) -> Result<Self, E> {
                if !value.is_finite() {
                    return Err(non_finite_val());
                }
                let lo = value.next_down();
                let hi = value.next_up();
                if !lo.is_finite() || !hi.is_finite() || lo > hi {
                    return Err(non_finite_end());
                }
                Ok(Self { lo, hi })
            }
        }
    };
}
pub(super) use define_outward_bound;

define_outward_bound!(
    /// Opaque outward-rounded IEEE-754 enclosure. Values can only be constructed by
    /// the interval evaluator in this module, preventing forged proof endpoints.
    QccpClearingFrtbBoundV17
);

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
    crate::dag::canonical_f64_bits(x)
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

    pub(super) fn write_context_digest<const Q: usize>(
        &mut self,
        ctx: &QccpClearingFrtbContextV17,
    ) {
        self.write_usize(Q);
        let (y, m, d) = ctx.as_of.ymd();
        self.write_i32(y);
        self.write_u8(m);
        self.write_u8(d);
        self.write_str(&ctx.scenario_tag);
        self.write_str(&ctx.reporting_currency);
        self.write_str(&ctx.parameter_version);
        self.write_usize(ctx.quotes.len());
        for q in &ctx.quotes {
            self.write_str(&q.id);
            self.write_f64(q.raw_value);
            self.write_f64(q.unit);
            self.write_f64(q.display_bump);
        }
    }

    pub(super) fn write_sbm_digest(&mut self, sbm: &FrtbSbmSpecV17<f64>) {
        self.write_u8(match sbm.profile {
            FrtbSbmRegulatoryProfileV17::BaselMar21 => 1,
            FrtbSbmRegulatoryProfileV17::NfraOrder4Annex14V17 => 2,
        });
        self.write_usize(sbm.buckets.len());
        for b in &sbm.buckets {
            self.write_u8(risk_class_tag(b.risk_class));
            self.write_u32(b.bucket_id);
            self.write_f64_slice(&b.delta_sensitivities);
            self.write_f64_slice(&b.delta_risk_weights);
            self.write_f64_slice(&b.vega_sensitivities);
            self.write_f64_slice(&b.vega_risk_weights);
            self.write_f64_slice(&b.curvature_up_pnl);
            self.write_f64_slice(&b.curvature_down_pnl);
            self.write_f64_slice(&b.curvature_shock_weights);
            self.write_f64_slice(&b.intra_bucket_corr);
        }
        self.write_usize(sbm.inter_bucket_corr.len());
        for c in &sbm.inter_bucket_corr {
            self.write_u8(risk_class_tag(c.risk_class));
            self.write_u32(c.left_bucket);
            self.write_u32(c.right_bucket);
            self.write_f64(c.rho);
        }
        self.write_f64_slice(&sbm.exotic_residual_notionals);
        self.write_f64_slice(&sbm.other_residual_notionals);
    }

    pub(super) fn write_qccp_digest(&mut self, qccp: &QccpSpecV17<f64>) {
        self.write_u8(match qccp.profile {
            QccpRegulatoryProfileV17::BaselCre54 => 1,
            QccpRegulatoryProfileV17::NfraOrder4Annex10V17 => 2,
        });
        self.write_usize(qccp.accounts.len());
        for a in &qccp.accounts {
            self.write_str(&a.account_id);
            self.write_str(&a.member_id);
            self.write_u8(match a.identity {
                QccpSubAccountIdentityV17::Client => 1,
                QccpSubAccountIdentityV17::House => 2,
            });
            self.write_f64(a.ead);
            match a.client_protection {
                None => self.write_u8(0),
                Some(QccpClientProtectionV17::Protected) => self.write_u8(1),
                Some(QccpClientProtectionV17::Unprotected) => self.write_u8(2),
            }
        }
        self.write_usize(qccp.default_funds.len());
        for df in &qccp.default_funds {
            self.write_str(&df.member_id);
            self.write_f64(df.member_prefunded);
            self.write_f64(df.ccp_own_prefunded);
        }
        match qccp.non_qccp_cap {
            None => self.write_u8(0),
            Some(c) => {
                self.write_u8(1);
                self.write_f64(c);
            }
        }
    }

    pub(super) fn write_routes_digest(&mut self, routes: &[QccpClearingFrtbRouteV17]) {
        self.write_usize(routes.len());
        for &r in routes {
            self.write_u8(match r {
                QccpClearingFrtbRouteV17::Bilateral => 1,
                QccpClearingFrtbRouteV17::Qccp => 2,
            });
        }
    }

    pub(super) fn write_books_and_lots_digest(
        &mut self,
        books: &[QccpClearingFrtbBookV17],
        compression_lots: &[u32],
    ) {
        self.write_usize(books.len());
        for &b in books {
            self.write_u8(match b {
                QccpClearingFrtbBookV17::Trading => 1,
                QccpClearingFrtbBookV17::Banking => 2,
            });
        }
        self.write_usize(compression_lots.len());
        for &lot in compression_lots {
            self.write_u32(lot);
        }
    }

    pub(super) fn write_clearing_tail_axes_digest(
        &mut self,
        quote_hedges: &[Vec<f64>],
        client_account_routes: &[Option<usize>],
        default_fund_routes: &[usize],
        capital_cap: Option<f64>,
    ) {
        self.write_usize(quote_hedges.len());
        for hedge in quote_hedges {
            self.write_f64_slice(hedge);
        }
        self.write_usize(client_account_routes.len());
        for &acct in client_account_routes {
            match acct {
                None => self.write_u8(0),
                Some(i) => {
                    self.write_u8(1);
                    self.write_usize(i);
                }
            }
        }
        self.write_usize(default_fund_routes.len());
        for &df in default_fund_routes {
            self.write_usize(df);
        }
        match capital_cap {
            None => self.write_u8(0),
            Some(c) => {
                self.write_u8(1);
                self.write_f64(c);
            }
        }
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
    h.write_context_digest::<Q>(&spec.context);
    h.write_sbm_digest(&spec.sbm);
    h.write_qccp_digest(&spec.qccp);
    h.write_routes_digest(&axes.routes);
    h.write_books_and_lots_digest(&axes.books, &axes.compression_lots);
    h.write_clearing_tail_axes_digest(
        &axes.quote_hedges,
        &axes.client_account_routes,
        &axes.default_fund_routes,
        spec.capital_cap,
    );
    h.finish()
}

pub(super) fn validate_context_and_hedges<const Q: usize>(
    context: &QccpClearingFrtbContextV17,
    quote_hedges: &[Vec<f64>],
    trim_meta: bool,
    trim_id: bool,
) -> Result<(), QccpClearingFrtbBnbErrorV17> {
    if Q == 0 {
        return invalid("at least one quote coordinate is required");
    }
    if context.quotes.len() != Q {
        return invalid(format!(
            "context has {} quotes, expected {Q}",
            context.quotes.len()
        ));
    }
    let is_blank = |s: &str, trim: bool| {
        if trim {
            s.trim().is_empty()
        } else {
            s.is_empty()
        }
    };
    if is_blank(&context.scenario_tag, trim_meta) || is_blank(&context.parameter_version, trim_meta)
    {
        return invalid("scenario_tag and parameter_version must be non-empty");
    }
    if context.reporting_currency.len() != 3
        || !context
            .reporting_currency
            .bytes()
            .all(|b| b.is_ascii_uppercase())
    {
        return invalid("reporting_currency must be a three-letter ISO-shaped code");
    }
    let mut quote_ids = BTreeSet::new();
    for q in &context.quotes {
        if ![q.raw_value, q.unit, q.display_bump]
            .iter()
            .all(|x| x.is_finite())
        {
            return non_finite("non-finite quote coordinate");
        }
        if is_blank(&q.id, trim_id)
            || !quote_ids.insert(q.id.as_str())
            || q.unit <= 0.0
            || q.display_bump <= 0.0
        {
            return invalid("invalid quote coordinate");
        }
    }
    for hedge in quote_hedges {
        if hedge.len() != Q {
            return invalid("quote hedge dimension mismatch");
        }
        if hedge.iter().any(|x| !x.is_finite()) {
            return non_finite("non-finite quote hedge coordinate");
        }
    }
    Ok(())
}

pub(super) fn validate_capital_cap(
    capital_cap: Option<f64>,
) -> Result<(), QccpClearingFrtbBnbErrorV17> {
    if let Some(cap) = capital_cap {
        if !cap.is_finite() {
            return non_finite("capital_cap must be finite");
        }
        if cap < 0.0 {
            return invalid("capital_cap must be non-negative");
        }
    }
    Ok(())
}

pub(super) fn validate_qccp_route_axes(
    qccp: &QccpSpecV17<f64>,
    has_qccp_route: bool,
    client_account_routes: &[Option<usize>],
    default_fund_routes: &[usize],
) -> Result<(), QccpClearingFrtbBnbErrorV17> {
    for &i in client_account_routes {
        if let Some(i) = i
            && i >= qccp.accounts.len()
        {
            return invalid("client account route out of range");
        }
    }
    if has_qccp_route || !qccp.default_funds.is_empty() {
        for &i in default_fund_routes {
            if i >= qccp.default_funds.len() {
                return invalid("default-fund route out of range");
            }
        }
    }
    Ok(())
}

pub(super) fn compile_qccp_member_groups(
    qccp: &QccpSpecV17<f64>,
    has_qccp_route: bool,
) -> Result<(Vec<PreparedMemberGroup>, f64), QccpClearingFrtbBnbErrorV17> {
    let mut qccp_groups = Vec::new();
    let mut qccp_ccp_prefunded = 0.0_f64;
    if has_qccp_route {
        let _ = try_compute_qccp_v17(qccp).map_err(|e| map_xva_prepare_err("invalid QCCP", e))?;
        let mut funds = BTreeMap::new();
        for d in &qccp.default_funds {
            qccp_ccp_prefunded = d.ccp_own_prefunded;
            funds.insert(d.member_id.clone(), d.member_prefunded);
        }
        let mut by_member: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (idx, a) in qccp.accounts.iter().enumerate() {
            by_member.entry(a.member_id.clone()).or_default().push(idx);
        }
        for (m, idxs) in by_member {
            qccp_groups.push(PreparedMemberGroup {
                member_prefunded: funds[&m],
                account_indices: idxs,
            });
        }
    }
    Ok((qccp_groups, qccp_ccp_prefunded))
}

// A shift may overflow before normalization. Halving both operands is
// exact on the overflow branch for any representable normalized result.
fn normalized_quote<T: Real>(raw: T, shift: f64, unit: f64) -> T {
    if (raw.val() + shift).is_finite() {
        (raw + T::from_f64(shift)) / unit
    } else {
        (raw * 0.5 + T::from_f64(shift * 0.5)) / (unit * 0.5)
    }
}

pub(super) fn quote_interval(q: &QccpClearingQuoteCoordinateV17, shift: f64) -> (f64, Iv) {
    let u = normalized_quote(q.raw_value, shift, q.unit);
    let scale = if (q.raw_value + shift).is_finite() {
        1.
    } else {
        0.5
    };
    let iv = Iv::point(q.raw_value * scale)
        .add(Iv::point(shift * scale))
        .div(Iv::point(q.unit * scale));
    (u, iv)
}

// Keep the ordinary scalar reduction even when an intermediate derivative
// of the unweighted square overflows.
pub(super) fn weighted_square<T: Real>(x: T, weight: f64) -> T {
    let square = x * x;
    if square.all_lanes_finite() {
        return square * weight;
    }
    let weighted = T::sum_products(&[(ql_ad::ScaledJetCoeff::from_f64(weight), [x, x])]);
    if square.val().is_finite() {
        weighted + (square.val() * weight - weighted.val())
    } else {
        weighted
    }
}

pub(super) type PrecompiledQuoteHedges = (Vec<Vec<Iv>>, Vec<Iv>, usize);

pub(super) fn precompile_quote_hedges<const Q: usize>(
    context: &QccpClearingFrtbContextV17,
    quote_hedges: &[Vec<f64>],
) -> Result<PrecompiledQuoteHedges, QccpClearingFrtbBnbErrorV17> {
    let mut u_per_hedge = Vec::with_capacity(quote_hedges.len());
    let mut hedge_quad_per_hedge = Vec::with_capacity(quote_hedges.len());
    let mut best_hedge_idx = 0usize;
    let mut best_hedge_cost = f64::INFINITY;
    for (h_idx, hedge) in quote_hedges.iter().enumerate() {
        let mut row = Vec::with_capacity(Q);
        let mut quad_iv = Iv::point(0.0);
        let mut quad_scalar = 0.0_f64;
        for (k, &hk) in hedge.iter().enumerate() {
            let quote = &context.quotes[k];
            let (u_scalar, u_iv) = quote_interval(quote, hk);
            if !u_scalar.is_finite() {
                return Err(QccpClearingFrtbBnbErrorV17::UncertifiedBound(
                    "quote pullback overflow".into(),
                ));
            }
            quad_scalar += weighted_square(u_scalar, 1.0e-6);
            quad_iv = quad_iv.add(u_iv.weighted_square(1.0e-6));
            row.push(u_iv);
        }
        if quad_scalar < best_hedge_cost {
            best_hedge_cost = quad_scalar;
            best_hedge_idx = h_idx;
        }
        u_per_hedge.push(row);
        hedge_quad_per_hedge.push(quad_iv);
    }
    Ok((u_per_hedge, hedge_quad_per_hedge, best_hedge_idx))
}

pub fn prepare_qccp_clearing_frtb_bnb_v17<const Q: usize>(
    spec: &QccpClearingFrtbBnbSpecV17<Q>,
) -> Result<PreparedQccpClearingFrtbBnbV17<Q>, QccpClearingFrtbBnbErrorV17> {
    validate_context_and_hedges::<Q>(&spec.context, &spec.axes.quote_hedges, false, false)?;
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
    validate_qccp_route_axes(
        &spec.qccp,
        has_qccp_route,
        &axes.client_account_routes,
        &axes.default_fund_routes,
    )?;
    validate_capital_cap(spec.capital_cap)?;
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
    let (qccp_groups, qccp_ccp_prefunded) = compile_qccp_member_groups(&spec.qccp, has_qccp_route)?;
    let (u_per_hedge, hedge_quad_per_hedge, best_hedge_idx) =
        precompile_quote_hedges::<Q>(&spec.context, &axes.quote_hedges)?;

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
    QccpClearingFrtbBoundV17::from_outward_result(
        value,
        || QccpClearingFrtbBnbErrorV17::UncertifiedBound("non-finite leaf value".into()),
        || QccpClearingFrtbBnbErrorV17::UncertifiedBound("non-finite outward endpoint".into()),
    )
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

struct GenericLeafEval<T: Real> {
    objective: T,
    bilateral: T,
    qccp: Option<T>,
    sbm_report: Box<FrtbSbmReportV17<T>>,
    qccp_report: Option<Box<QccpReportV17<T>>>,
    cap_status: QccpClearingFrtbCapStatusV17,
}

#[inline(never)]
pub(super) fn build_quote_pullback<T: Real, const Q: usize>(
    context: &QccpClearingFrtbContextV17,
    hedge_coordinates: &[f64],
    seed_quote: impl Fn(f64, usize) -> T,
) -> Result<(Vec<T>, Box<T>), QccpClearingFrtbBnbErrorV17> {
    let mut u = Vec::with_capacity(Q);
    let mut hedge_quad = Box::new(T::zero());
    for (k, (&hk, quote)) in hedge_coordinates
        .iter()
        .zip(context.quotes.iter())
        .enumerate()
    {
        let qk = seed_quote(quote.raw_value, k);
        let uk = normalized_quote(qk, hk, quote.unit);
        if !uk.all_lanes_finite() {
            return Err(QccpClearingFrtbBnbErrorV17::UncertifiedBound(
                "quote pullback overflow".into(),
            ));
        }
        *hedge_quad += weighted_square(uk, 1.0e-6);
        u.push(uk);
    }
    Ok((u, hedge_quad))
}

#[inline(never)]
pub(super) fn build_sbm_spec<T: Real, const Q: usize>(
    sbm: &FrtbSbmSpecV17<f64>,
    u: &[T],
    comp_scale: f64,
    book_scale: f64,
) -> FrtbSbmSpecV17<T> {
    let pos_scale = comp_scale * book_scale;
    let buckets = sbm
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

    let inter_bucket_corr = sbm
        .inter_bucket_corr
        .iter()
        .map(|c| FrtbSbmInterBucketCorrelationV17 {
            risk_class: c.risk_class,
            left_bucket: c.left_bucket,
            right_bucket: c.right_bucket,
            rho: T::from_f64(c.rho),
        })
        .collect();

    FrtbSbmSpecV17 {
        profile: sbm.profile,
        buckets,
        inter_bucket_corr,
        exotic_residual_notionals: sbm
            .exotic_residual_notionals
            .iter()
            .map(|&x| T::from_f64(x))
            .collect(),
        other_residual_notionals: sbm
            .other_residual_notionals
            .iter()
            .map(|&x| T::from_f64(x))
            .collect(),
    }
}

#[inline(never)]
pub(super) fn build_qccp_spec<T: Real, const Q: usize>(
    qccp: &QccpSpecV17<f64>,
    route: QccpClearingFrtbRouteV17,
    client_account_route: Option<usize>,
    default_fund_route: usize,
    u: &[T],
    comp_scale: f64,
) -> Option<QccpSpecV17<T>> {
    if route != QccpClearingFrtbRouteV17::Qccp {
        return None;
    }
    let df_scale = default_fund_scale(default_fund_route);
    let accounts = qccp
        .accounts
        .iter()
        .enumerate()
        .map(|(a_idx, a)| {
            let w = account_route_weight(a_idx, client_account_route);
            let uk = u[a_idx % Q];
            let ead =
                T::from_f64(a.ead * comp_scale * w) * (T::one() + weighted_square(uk, 1.0e-8));
            QccpAccountEadV17 {
                account_id: a.account_id.clone(),
                member_id: a.member_id.clone(),
                identity: a.identity,
                ead,
                client_protection: a.client_protection,
            }
        })
        .collect();
    let default_funds = qccp
        .default_funds
        .iter()
        .map(|df| QccpDefaultFundV17 {
            member_id: df.member_id.clone(),
            member_prefunded: T::from_f64(df.member_prefunded * df_scale),
            ccp_own_prefunded: T::from_f64(df.ccp_own_prefunded),
        })
        .collect();
    Some(QccpSpecV17 {
        profile: qccp.profile,
        accounts,
        default_funds,
        non_qccp_cap: qccp.non_qccp_cap.map(T::from_f64),
    })
}

// Keep full second-order reports out of the parent pricing frame. The same
// checked engines and error mapping feed each clearing route.
#[inline(never)]
pub(super) fn eval_sbm_boxed<T: Real>(
    sbm_spec: &FrtbSbmSpecV17<T>,
) -> Result<Box<FrtbSbmReportV17<T>>, QccpClearingFrtbBnbErrorV17> {
    try_compute_frtb_sbm_v17(sbm_spec)
        .map(Box::new)
        .map_err(map_xva_leaf_err)
}

#[inline(never)]
pub(super) fn eval_qccp_boxed<T: Real>(
    qccp_spec: &QccpSpecV17<T>,
) -> Result<Box<QccpReportV17<T>>, QccpClearingFrtbBnbErrorV17> {
    try_compute_qccp_v17(qccp_spec)
        .map(Box::new)
        .map_err(map_xva_leaf_err)
}

#[inline(never)]
fn eval_leaf_generic<T: Real, const Q: usize>(
    p: &PreparedQccpClearingFrtbBnbV17<Q>,
    decision: &QccpClearingFrtbDecisionV17,
    seed_quote: impl Fn(f64, usize) -> T,
) -> Result<GenericLeafEval<T>, QccpClearingFrtbBnbErrorV17> {
    let (u, hedge_quad) =
        build_quote_pullback::<T, Q>(&p.context, &decision.quote_hedge_coordinates, seed_quote)?;

    let comp_scale = compression_scale(decision.compression_lot);
    let comp_cost = compression_cost(decision.compression_lot);
    let (book_scale, book_cost) = book_scale_and_cost(decision.book);

    let sbm_spec = build_sbm_spec::<T, Q>(&p.sbm, &u, comp_scale, book_scale);
    let sbm_report = eval_sbm_boxed(&sbm_spec)?;
    let bilateral = sbm_report.charge + sbm_report.rrao.total;

    let (qccp, qccp_report, route_capital, cap_status) = if let Some(qccp_spec) =
        build_qccp_spec::<T, Q>(
            &p.qccp,
            decision.route,
            decision.client_account_route,
            decision.default_fund_route,
            &u,
            comp_scale,
        ) {
        let q_rep = eval_qccp_boxed(&qccp_spec)?;
        let q_cap = bilateral + q_rep.total_k_cm;
        let status = qccp_cap_status(q_rep.cap_applied);
        (Some(q_cap), Some(q_rep), q_cap, status)
    } else {
        (
            None,
            None,
            bilateral,
            QccpClearingFrtbCapStatusV17::NotApplicable,
        )
    };

    let objective = (route_capital + *hedge_quad) + T::from_f64(comp_cost + book_cost);
    if !objective.all_lanes_finite()
        || !bilateral.all_lanes_finite()
        || qccp.as_ref().is_some_and(|q| !q.all_lanes_finite())
    {
        return Err(QccpClearingFrtbBnbErrorV17::Financial(
            "non-finite leaf output".into(),
        ));
    }

    Ok(GenericLeafEval {
        objective,
        bilateral,
        qccp,
        sbm_report,
        qccp_report,
        cap_status,
    })
}

pub(super) struct Leaf<const Q: usize> {
    decision: QccpClearingFrtbDecisionV17,
    eval: GenericLeafEval<Dual2<Q>>,
    interval: QccpClearingFrtbBoundV17,
    bilateral_enclosure: QccpClearingFrtbBoundV17,
    qccp_enclosure: Option<QccpClearingFrtbBoundV17>,
    financial_bits_equal: bool,
}

#[derive(Clone, Copy)]
pub(super) struct ScalarLeafNumbers {
    objective: f64,
    bilateral: f64,
    sbm_charge: f64,
    qccp: Option<f64>,
}

pub(super) type QccpScalarPayload = (
    ScalarLeafNumbers,
    QccpClearingFrtbBoundV17,
    QccpClearingFrtbBoundV17,
    Option<QccpClearingFrtbBoundV17>,
);

fn check_leaf_scalar<const Q: usize>(
    p: &PreparedQccpClearingFrtbBnbV17<Q>,
    decision: &QccpClearingFrtbDecisionV17,
) -> Result<ClearingScalarLeaf<QccpScalarPayload>, QccpClearingFrtbBnbErrorV17> {
    let eval = eval_leaf_generic::<f64, Q>(p, decision, |raw, _| raw)?;
    if let Some(cap) = p.capital_cap {
        let route_capital = eval.qccp.unwrap_or(eval.bilateral);
        let route_bound = outward(route_capital)?;
        if route_capital > cap {
            return Ok(ClearingScalarLeaf::Infeasible {
                route_lo: route_bound.lo(),
            });
        }
    }
    let obj_bound = outward(eval.objective)?;
    let bilateral_bound = outward(eval.bilateral)?;
    let qccp_bound = eval.qccp.map(outward).transpose()?;
    let numbers = ScalarLeafNumbers {
        objective: eval.objective,
        bilateral: eval.bilateral,
        sbm_charge: eval.sbm_report.charge,
        qccp: eval.qccp,
    };
    Ok(ClearingScalarLeaf::Feasible {
        obj: numbers.objective,
        obj_lo: obj_bound.lo(),
        payload: (numbers, obj_bound, bilateral_bound, qccp_bound),
    })
}

#[inline]
pub(super) fn symmetrize_jet<const Q: usize>(jet: &mut Dual2<Q>) {
    for i in 0..Q {
        for j in (i + 1)..Q {
            let sym = jet.d2[i][j].midpoint(jet.d2[j][i]);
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
    Ok(Box::new(Leaf {
        decision,
        eval: dual,
        interval: obj_bound,
        bilateral_enclosure: bilateral_bound,
        qccp_enclosure: qccp_bound,
        financial_bits_equal: bits_equal,
    }))
}

pub(super) trait DecisionTieBreak {
    fn tie_break_key(
        &self,
    ) -> (
        u32,
        usize,
        QccpClearingFrtbRouteV17,
        QccpClearingFrtbBookV17,
        usize,
        usize,
        usize,
    );
}

impl DecisionTieBreak for QccpClearingFrtbDecisionV17 {
    #[inline]
    fn tie_break_key(
        &self,
    ) -> (
        u32,
        usize,
        QccpClearingFrtbRouteV17,
        QccpClearingFrtbBookV17,
        usize,
        usize,
        usize,
    ) {
        (
            self.compression_lot,
            0,
            self.route,
            self.book,
            self.client_account_route.unwrap_or(usize::MAX),
            self.default_fund_route,
            self.rank,
        )
    }
}

#[inline]
pub(super) fn decision_cmp<D: DecisionTieBreak>(a: (f64, &D), b: (f64, &D)) -> Ordering {
    canon_f64_cmp(a.0, b.0).then_with(|| a.1.tie_break_key().cmp(&b.1.tie_break_key()))
}

fn into_winner<const Q: usize>(leaf: Leaf<Q>) -> QccpClearingFrtbWinnerV17<Q> {
    QccpClearingFrtbWinnerV17 {
        decision: leaf.decision,
        objective: leaf.eval.objective,
        bilateral_capital: leaf.eval.bilateral,
        qccp_capital: leaf.eval.qccp,
        sbm: *leaf.eval.sbm_report,
        qccp: leaf.eval.qccp_report.map(|report| *report),
        interval_proof: leaf.interval,
        bilateral_enclosure: leaf.bilateral_enclosure,
        qccp_enclosure: leaf.qccp_enclosure,
        cap_status: leaf.eval.cap_status,
        financial_bits_equal: leaf.financial_bits_equal,
    }
}

// ---------- Outward-rounded IEEE-754 interval regulatory evaluator ----------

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
    risk_type: FrtbSbmRiskTypeV17,
) -> f64 {
    spec.inter_bucket_corr
        .iter()
        .find(|c| {
            c.risk_class == class
                && ((c.left_bucket == left && c.right_bucket == right)
                    || (c.left_bucket == right && c.right_bucket == left))
        })
        .map_or(0.0, |c| {
            scenario_correlation_v17(risk_type.baseline_correlation(c.rho), scenario)
        })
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
                risk_type,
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
            let rho = scenario_correlation_v17(
                FrtbSbmRiskTypeV17::Curvature.baseline_correlation(intra_corr[i * n + j]),
                scenario,
            );
            let Some(psi) = iv_psi(xs[i], xs[j]) else {
                return Iv::Uncertified;
            };
            coeff_buf.push(rho * psi);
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
                FrtbSbmRiskTypeV17::Curvature,
            );
            let Some(psi) = iv_psi(scratch.rows_s[i], scratch.rows_s[j]) else {
                return Iv::Uncertified;
            };
            scratch.coeff.push(gamma * psi);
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
        let factor = Iv::point(1.0).add(uk.weighted_square(1.0e-8));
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
            Iv::Finite { lo, .. } if lo > 0.0 => {
                let ratio = k_ccp.mul(df_m.div(denom));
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

#[derive(Clone, Copy)]
pub(super) struct BlockCoords {
    route_idx: usize,
    book_idx: usize,
    lot_idx: usize,
}

struct SubtreeBounds {
    route_cap_lo: f64,
    obj_lo: f64,
}

pub(super) fn iv_fill_u_hull_and_hedge_quad<const Q: usize>(
    u_per_hedge: &[Vec<Iv>],
    hedge_quad_per_hedge: &[Iv],
    h_range: Range<usize>,
    scratch: &mut IvScratch,
) -> Option<Iv> {
    let mut min_hedge_quad_lo = f64::INFINITY;
    let mut max_hedge_quad_hi = f64::NEG_INFINITY;
    for k in 0..Q {
        scratch.u_hull[k] = u_per_hedge[h_range.start][k];
    }
    for h_idx in h_range {
        let Iv::Finite { lo, hi } = hedge_quad_per_hedge[h_idx] else {
            return None;
        };
        min_hedge_quad_lo = min_hedge_quad_lo.min(lo);
        max_hedge_quad_hi = max_hedge_quad_hi.max(hi);
        for (dst, &src) in scratch.u_hull.iter_mut().zip(&u_per_hedge[h_idx]) {
            *dst = dst.hull(src);
        }
    }
    Some(Iv::raw(min_hedge_quad_lo, max_hedge_quad_hi))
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
    let hedge_quad_iv = iv_fill_u_hull_and_hedge_quad::<Q>(
        &p.u_per_hedge,
        &p.hedge_quad_per_hedge,
        h_range,
        scratch,
    )?;

    let comp_scale = compression_scale(compression_lot);
    let comp_cost = compression_cost(compression_lot);
    let (book_scale, book_cost) = book_scale_and_cost(book);

    let sbm_charge = iv_sbm_charge::<Q>(&p.sbm, comp_scale, book_scale, scratch);
    let bilateral = sbm_charge.add(Iv::point(p.base_rrao_total));
    let route_cap = if route == QccpClearingFrtbRouteV17::Qccp {
        let k_cm = iv_qccp_k_cm_spec::<Q>(
            &p.qccp,
            &p.qccp_groups,
            p.qccp_ccp_prefunded,
            &p.axes.client_account_routes,
            &p.axes.default_fund_routes,
            comp_scale,
            a_range,
            f_range,
            scratch,
        );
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

pub(super) enum ClearingScalarLeaf<P> {
    Infeasible { route_lo: f64 },
    Feasible { obj: f64, obj_lo: f64, payload: P },
}

pub(super) struct ClearingSearchSummary<L> {
    pub(super) searched: usize,
    pub(super) priced: usize,
    pub(super) pruned: usize,
    pub(super) uncertified: usize,
    pub(super) status: QccpClearingFrtbSearchStatusV17,
    pub(super) best: Option<L>,
    pub(super) global_lo: Option<f64>,
}

pub(super) type BlockTieKey = [usize; 4];

pub(super) trait ClearingSubtreeProblem<const Q: usize> {
    type Block: Copy;
    type Decision: DecisionTieBreak;
    type ScalarPayload;
    type Leaf;

    fn cardinality(&self) -> usize;
    fn capital_cap(&self) -> Option<f64>;
    fn tail_axis_lens(&self) -> (usize, usize, usize);
    fn best_hedge_idx(&self) -> usize;
    fn hedge_quad_per_hedge(&self) -> &[Iv];
    fn collect_blocks(&self) -> Vec<(Self::Block, BlockTieKey)>;
    fn encode_indices(&self, block: Self::Block, h: usize, a: usize, f: usize) -> usize;
    fn decode(&self, rank: usize) -> Self::Decision;
    fn check_leaf_scalar(
        &self,
        decision: &Self::Decision,
    ) -> Result<ClearingScalarLeaf<Self::ScalarPayload>, QccpClearingFrtbBnbErrorV17>;
    fn lift_scalar_to_dual_leaf(
        &self,
        decision: Self::Decision,
        payload: Self::ScalarPayload,
    ) -> Result<Self::Leaf, QccpClearingFrtbBnbErrorV17>;
    fn leaf_objective(&self, leaf: &Self::Leaf) -> f64;
    fn leaf_interval_lo(&self, leaf: &Self::Leaf) -> f64;
    fn leaf_decision<'a>(&self, leaf: &'a Self::Leaf) -> &'a Self::Decision;
    fn iv_eval_subtree_bounds(
        &self,
        block: Self::Block,
        h_range: Range<usize>,
        a_range: Range<usize>,
        f_range: Range<usize>,
        scratch: &mut IvScratch,
    ) -> Option<(f64, f64)>;
}

pub(super) fn evaluate_problem_leaf_outcome<const Q: usize, P: ClearingSubtreeProblem<Q>>(
    p: &P,
    rank: usize,
) -> Result<Result<P::Leaf, f64>, QccpClearingFrtbBnbErrorV17> {
    if rank >= p.cardinality() {
        return invalid("rank outside prepared topology");
    }
    let decision = p.decode(rank);
    match p.check_leaf_scalar(&decision)? {
        ClearingScalarLeaf::Infeasible { route_lo } => Ok(Err(route_lo)),
        ClearingScalarLeaf::Feasible { payload, .. } => {
            Ok(Ok(p.lift_scalar_to_dual_leaf(decision, payload)?))
        }
    }
}

struct BnbState<L> {
    priced: usize,
    pruned: usize,
    best: Option<L>,
    global_lo: Option<f64>,
    seed_rank: Option<usize>,
    scratch: IvScratch,
}

fn clearing_status(
    cardinality: usize,
    searched: usize,
    winner: bool,
) -> QccpClearingFrtbSearchStatusV17 {
    if searched < cardinality {
        QccpClearingFrtbSearchStatusV17::BudgetLimited
    } else if winner {
        QccpClearingFrtbSearchStatusV17::GlobalGridOptimum
    } else {
        QccpClearingFrtbSearchStatusV17::InfeasibleGrid
    }
}

impl<L> BnbState<L> {
    fn new(quote_count: usize) -> Self {
        Self {
            priced: 0,
            pruned: 0,
            best: None,
            global_lo: None,
            seed_rank: None,
            scratch: IvScratch::new(quote_count),
        }
    }

    fn finish(self, cardinality: usize, searched: usize) -> ClearingSearchSummary<L> {
        ClearingSearchSummary {
            searched,
            priced: self.priced,
            pruned: self.pruned,
            uncertified: cardinality - searched,
            status: clearing_status(cardinality, searched, self.best.is_some()),
            best: self.best,
            global_lo: self.global_lo,
        }
    }

    #[inline]
    fn fold_lo(&mut self, lo: f64) {
        if lo.is_finite() {
            self.global_lo = Some(self.global_lo.map_or(lo, |g| g.min(lo)));
        }
    }

    fn visit_leaf<const Q: usize, P: ClearingSubtreeProblem<Q, Leaf = L>>(
        &mut self,
        p: &P,
        rank: usize,
        bnb: bool,
    ) -> Result<(), QccpClearingFrtbBnbErrorV17> {
        if Some(rank) == self.seed_rank {
            return Ok(());
        }
        let decision = p.decode(rank);
        match p.check_leaf_scalar(&decision)? {
            ClearingScalarLeaf::Infeasible { route_lo } => {
                self.fold_lo(route_lo);
                self.pruned += 1;
                Ok(())
            }
            ClearingScalarLeaf::Feasible {
                obj_lo, payload, ..
            } => {
                if bnb
                    && let Some(ref inc) = self.best
                    && canon_f64_cmp(obj_lo, p.leaf_objective(inc)) == Ordering::Greater
                {
                    self.fold_lo(obj_lo);
                    self.pruned += 1;
                    return Ok(());
                }
                let candidate = p.lift_scalar_to_dual_leaf(decision, payload)?;
                self.priced += 1;
                self.fold_lo(p.leaf_interval_lo(&candidate));
                if self.best.as_ref().is_none_or(|inc| {
                    decision_cmp(
                        (p.leaf_objective(&candidate), p.leaf_decision(&candidate)),
                        (p.leaf_objective(inc), p.leaf_decision(inc)),
                    ) == Ordering::Less
                }) {
                    self.best = Some(candidate);
                }
                Ok(())
            }
        }
    }

    fn search_subtree<const Q: usize, P: ClearingSubtreeProblem<Q, Leaf = L>>(
        &mut self,
        p: &P,
        block: P::Block,
        h_range: Range<usize>,
        a_range: Range<usize>,
        f_range: Range<usize>,
    ) -> Result<(), QccpClearingFrtbBnbErrorV17> {
        let total_leaves = h_range.len() * a_range.len() * f_range.len();
        if total_leaves == 0 {
            return Ok(());
        }
        if total_leaves == 1 {
            let rank = p.encode_indices(block, h_range.start, a_range.start, f_range.start);
            return self.visit_leaf(p, rank, true);
        }

        let min_rank = p.encode_indices(block, h_range.start, a_range.start, f_range.start);
        let max_rank = p.encode_indices(block, h_range.end - 1, a_range.end - 1, f_range.end - 1);
        let (nh, na, nf) = p.tail_axis_lens();
        let contains_seed = self.seed_rank.is_some_and(|sr| {
            if sr < min_rank || sr > max_rank {
                return false;
            }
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

        if let Some((route_cap_lo, obj_lo)) = p.iv_eval_subtree_bounds(
            block,
            h_range.clone(),
            a_range.clone(),
            f_range.clone(),
            &mut self.scratch,
        ) {
            let cap_lo = route_cap_lo.next_down();
            if let Some(cap) = p.capital_cap()
                && cap_lo.is_finite()
                && cap_lo > cap
            {
                self.fold_lo(cap_lo);
                self.pruned += unvisited;
                return Ok(());
            }
            if let Some(ref inc) = self.best
                && canon_f64_cmp(obj_lo, p.leaf_objective(inc)) == Ordering::Greater
            {
                self.fold_lo(obj_lo.next_down());
                self.pruned += unvisited;
                return Ok(());
            }
        }

        if h_range.len() >= a_range.len() && h_range.len() >= f_range.len() {
            let mid = h_range.start + h_range.len() / 2;
            let hedge_quad = p.hedge_quad_per_hedge();
            let left_quad = match hedge_quad[h_range.start] {
                Iv::Finite { lo, .. } => lo,
                Iv::Uncertified => f64::INFINITY,
            };
            let right_quad = match hedge_quad[mid] {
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
pub(super) fn run_full_grid_bnb_search<const Q: usize, P: ClearingSubtreeProblem<Q>>(
    p: &P,
) -> Result<ClearingSearchSummary<P::Leaf>, QccpClearingFrtbBnbErrorV17> {
    let raw_blocks = p.collect_blocks();
    let mut blocks = Vec::with_capacity(raw_blocks.len());
    let mut best_probe = None;

    for (block, tie_key) in raw_blocks {
        let probe_rank = p.encode_indices(block, p.best_hedge_idx(), 0, 0);
        let probe_dec = p.decode(probe_rank);
        let block_score = match p.check_leaf_scalar(&probe_dec)? {
            ClearingScalarLeaf::Infeasible { .. } => f64::INFINITY,
            ClearingScalarLeaf::Feasible { obj, payload, .. } => {
                if best_probe.as_ref().is_none_or(|(_, best_d, best_v, _)| {
                    decision_cmp((obj, &probe_dec), (*best_v, best_d)) == Ordering::Less
                }) {
                    best_probe = Some((probe_rank, probe_dec, obj, payload));
                }
                obj
            }
        };
        blocks.push((block, tie_key, block_score));
    }

    blocks.sort_by(|a, b| canon_f64_cmp(a.2, b.2).then_with(|| a.1.cmp(&b.1)));

    let mut state = BnbState::new(Q);
    if let Some((rank, decision, _, payload)) = best_probe {
        let leaf = p.lift_scalar_to_dual_leaf(decision, payload)?;
        state.fold_lo(p.leaf_interval_lo(&leaf));
        state.priced = 1;
        state.best = Some(leaf);
        state.seed_rank = Some(rank);
    }

    let (nh, na, nf) = p.tail_axis_lens();
    for &(block, _, _) in &blocks {
        state.search_subtree(p, block, 0..nh, 0..na, 0..nf)?;
    }

    Ok(state.finish(p.cardinality(), p.cardinality()))
}

#[inline(never)]
pub(super) fn run_prefix_search<const Q: usize, P: ClearingSubtreeProblem<Q>>(
    p: &P,
    budget: usize,
    bnb: bool,
) -> Result<ClearingSearchSummary<P::Leaf>, QccpClearingFrtbBnbErrorV17> {
    let cardinality = p.cardinality();
    let limit = budget.min(cardinality);
    let mut state = BnbState::new(0);
    for rank in 0..limit {
        state.visit_leaf(p, rank, bnb)?;
    }
    Ok(state.finish(cardinality, limit))
}

impl<const Q: usize> ClearingSubtreeProblem<Q> for PreparedQccpClearingFrtbBnbV17<Q> {
    type Block = BlockCoords;
    type Decision = QccpClearingFrtbDecisionV17;
    type ScalarPayload = QccpScalarPayload;
    type Leaf = Box<Leaf<Q>>;

    fn cardinality(&self) -> usize {
        self.cardinality
    }

    fn capital_cap(&self) -> Option<f64> {
        self.capital_cap
    }

    fn tail_axis_lens(&self) -> (usize, usize, usize) {
        (
            self.axes.quote_hedges.len(),
            self.axes.client_account_routes.len(),
            self.axes.default_fund_routes.len(),
        )
    }

    fn best_hedge_idx(&self) -> usize {
        self.best_hedge_idx
    }

    fn hedge_quad_per_hedge(&self) -> &[Iv] {
        &self.hedge_quad_per_hedge
    }

    fn collect_blocks(&self) -> Vec<(BlockCoords, BlockTieKey)> {
        let mut out = Vec::with_capacity(
            self.axes.routes.len() * self.axes.books.len() * self.axes.compression_lots.len(),
        );
        for route_idx in 0..self.axes.routes.len() {
            for book_idx in 0..self.axes.books.len() {
                for lot_idx in 0..self.axes.compression_lots.len() {
                    out.push((
                        BlockCoords {
                            route_idx,
                            book_idx,
                            lot_idx,
                        },
                        [lot_idx, 0, route_idx, book_idx],
                    ));
                }
            }
        }
        out
    }

    fn encode_indices(&self, block: BlockCoords, h: usize, a: usize, f: usize) -> usize {
        encode_indices(
            self,
            block.route_idx,
            block.book_idx,
            block.lot_idx,
            h,
            a,
            f,
        )
    }

    fn decode(&self, rank: usize) -> QccpClearingFrtbDecisionV17 {
        decode(self, rank)
    }

    fn check_leaf_scalar(
        &self,
        decision: &QccpClearingFrtbDecisionV17,
    ) -> Result<ClearingScalarLeaf<Self::ScalarPayload>, QccpClearingFrtbBnbErrorV17> {
        check_leaf_scalar(self, decision)
    }

    fn lift_scalar_to_dual_leaf(
        &self,
        decision: QccpClearingFrtbDecisionV17,
        (numbers, obj_bound, bilateral_bound, qccp_bound): Self::ScalarPayload,
    ) -> Result<Box<Leaf<Q>>, QccpClearingFrtbBnbErrorV17> {
        lift_scalar_to_dual_leaf(
            self,
            decision,
            numbers,
            obj_bound,
            bilateral_bound,
            qccp_bound,
        )
    }

    fn leaf_objective(&self, leaf: &Box<Leaf<Q>>) -> f64 {
        leaf.eval.objective.val
    }

    fn leaf_interval_lo(&self, leaf: &Box<Leaf<Q>>) -> f64 {
        leaf.interval.lo()
    }

    fn leaf_decision<'a>(&self, leaf: &'a Box<Leaf<Q>>) -> &'a QccpClearingFrtbDecisionV17 {
        &leaf.decision
    }

    fn iv_eval_subtree_bounds(
        &self,
        block: BlockCoords,
        h_range: Range<usize>,
        a_range: Range<usize>,
        f_range: Range<usize>,
        scratch: &mut IvScratch,
    ) -> Option<(f64, f64)> {
        iv_eval_subtree(self, block, h_range, a_range, f_range, scratch)
            .map(|b| (b.route_cap_lo, b.obj_lo))
    }
}

#[inline(never)]
fn finalize_report<const Q: usize>(
    p: &PreparedQccpClearingFrtbBnbV17<Q>,
    summary: ClearingSearchSummary<Box<Leaf<Q>>>,
) -> QccpClearingFrtbBnbReportV17<Q> {
    let winner = summary.best.map(|b| into_winner(*b));
    let incumbent_enclosure = winner.as_ref().map(|w| w.interval_proof);
    QccpClearingFrtbBnbReportV17 {
        context: p.context.clone(),
        proof_scope: QCCP_CLEARING_FRTB_PROOF_SCOPE_V17,
        topology_digest: p.topology_digest,
        full_cardinality: p.cardinality,
        searched_prefix: summary.searched,
        priced_leaves: summary.priced,
        pruned_leaves: summary.pruned,
        uncertified_nodes: summary.uncertified,
        status: summary.status,
        winner,
        search_domain_lower_bound: summary.global_lo,
        incumbent_enclosure,
    }
}

#[inline(never)]
pub fn solve_qccp_clearing_frtb_exhaustive_v17<const Q: usize>(
    prepared: &PreparedQccpClearingFrtbBnbV17<Q>,
    budget: usize,
) -> Result<QccpClearingFrtbBnbReportV17<Q>, QccpClearingFrtbBnbErrorV17> {
    Ok(finalize_report(
        prepared,
        run_prefix_search(prepared, budget, false)?,
    ))
}

#[inline(never)]
pub fn solve_qccp_clearing_frtb_bnb_v17<const Q: usize>(
    prepared: &PreparedQccpClearingFrtbBnbV17<Q>,
    budget: usize,
) -> Result<QccpClearingFrtbBnbReportV17<Q>, QccpClearingFrtbBnbErrorV17> {
    let summary = if budget >= prepared.cardinality {
        run_full_grid_bnb_search(prepared)?
    } else {
        run_prefix_search(prepared, budget, true)?
    };
    Ok(finalize_report(prepared, summary))
}

pub(super) fn sbm_report_all_lanes_finite<T: Real>(sbm: &FrtbSbmReportV17<T>) -> bool {
    [&sbm.low, &sbm.medium, &sbm.high].iter().all(|s| {
        s.delta.all_lanes_finite()
            && s.vega.all_lanes_finite()
            && s.curvature.all_lanes_finite()
            && s.total.all_lanes_finite()
    }) && sbm.charge.all_lanes_finite()
        && sbm.rrao.exotic_residual_charge.all_lanes_finite()
        && sbm.rrao.other_residual_charge.all_lanes_finite()
        && sbm.rrao.total.all_lanes_finite()
}

pub(super) fn qccp_report_all_lanes_finite<T: Real>(q: &QccpReportV17<T>) -> bool {
    q.k_ccp.all_lanes_finite()
        && q.total_trade_exposure_capital.all_lanes_finite()
        && q.total_default_fund_capital.all_lanes_finite()
        && q.uncapped_k_cm.all_lanes_finite()
        && q.total_k_cm.all_lanes_finite()
        && q.non_qccp_cap
            .as_ref()
            .is_none_or(|cap| cap.all_lanes_finite())
        && q.members.iter().all(|m| {
            m.ead.all_lanes_finite()
                && m.trade_exposure_risk_weight.all_lanes_finite()
                && m.trade_exposure_capital.all_lanes_finite()
                && m.default_fund_capital.all_lanes_finite()
                && m.k_cm.all_lanes_finite()
        })
}

pub(super) fn qccp_cap_status(applied: bool) -> QccpClearingFrtbCapStatusV17 {
    if applied {
        QccpClearingFrtbCapStatusV17::CapApplied
    } else {
        QccpClearingFrtbCapStatusV17::NotCapped
    }
}

// QCCP/DRC store inclusive capital. CTP reports the QCCP increment alone.
pub(super) fn valid_qccp_route<T: Real>(
    route: QccpClearingFrtbRouteV17,
    status: QccpClearingFrtbCapStatusV17,
    base: f64,
    report: Option<&QccpReportV17<T>>,
    capital: Option<&T>,
    enclosure: Option<(f64, f64)>,
) -> bool {
    match (route, report, capital, enclosure) {
        (QccpClearingFrtbRouteV17::Bilateral, None, None, None) => {
            status == QccpClearingFrtbCapStatusV17::NotApplicable
        }
        (QccpClearingFrtbRouteV17::Qccp, Some(q), Some(value), Some((lo, hi))) => {
            let uncapped =
                q.total_trade_exposure_capital.val() + q.total_default_fund_capital.val();
            let cap = q.non_qccp_cap.as_ref().map_or(f64::INFINITY, |x| x.val());
            qccp_report_all_lanes_finite(q)
                && cap >= 0.
                && uncapped == q.uncapped_k_cm.val()
                && q.cap_applied == (cap < uncapped)
                && status == qccp_cap_status(q.cap_applied)
                && q.total_k_cm.val() == uncapped.min(cap)
                && value.all_lanes_finite()
                && value.val() == base + q.total_k_cm.val()
                && (lo..=hi).contains(&value.val())
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_bnb_report_accounting(
    proof_scope: &str,
    expected_scope: &str,
    full_cardinality: usize,
    searched_prefix: usize,
    priced_leaves: usize,
    pruned_leaves: usize,
    uncertified_nodes: usize,
    status: QccpClearingFrtbSearchStatusV17,
    winner_rank: Option<usize>,
    has_enclosure: bool,
    lower_bound: Option<f64>,
) -> Result<(), QccpClearingFrtbBnbErrorV17> {
    let has_winner = winner_rank.is_some();
    if proof_scope != expected_scope
        || full_cardinality == 0
        || searched_prefix > full_cardinality
        || priced_leaves.checked_add(pruned_leaves) != Some(searched_prefix)
        || uncertified_nodes != full_cardinality - searched_prefix
        || status != clearing_status(full_cardinality, searched_prefix, has_winner)
        || (priced_leaves > 0) != has_winner
        || has_winner != has_enclosure
        || winner_rank.is_some_and(|rank| rank >= searched_prefix)
        || lower_bound.is_some() != (searched_prefix > 0)
        || lower_bound.is_some_and(|x| !x.is_finite())
    {
        return invalid("invalid report accounting, rank or proof scope");
    }
    Ok(())
}

fn validate_report<const Q: usize>(
    r: &QccpClearingFrtbBnbReportV17<Q>,
) -> Result<(), QccpClearingFrtbBnbErrorV17> {
    validate_bnb_report_accounting(
        r.proof_scope,
        QCCP_CLEARING_FRTB_PROOF_SCOPE_V17,
        r.full_cardinality,
        r.searched_prefix,
        r.priced_leaves,
        r.pruned_leaves,
        r.uncertified_nodes,
        r.status,
        r.winner.as_ref().map(|w| w.decision.rank),
        r.incumbent_enclosure.is_some(),
        r.search_domain_lower_bound,
    )?;
    if let Some(w) = &r.winner {
        validate_context_and_hedges::<Q>(
            &r.context,
            std::slice::from_ref(&w.decision.quote_hedge_coordinates),
            false,
            false,
        )?;
        if !w.objective.all_lanes_finite()
            || !w.bilateral_capital.all_lanes_finite()
            || !sbm_report_all_lanes_finite(&w.sbm)
            || w.bilateral_capital.val != w.sbm.charge.val + w.sbm.rrao.total.val
            || !w.interval_proof.contains(w.objective.val())
            || !w.bilateral_enclosure.contains(w.bilateral_capital.val())
            || !valid_qccp_route(
                w.decision.route,
                w.cap_status,
                w.bilateral_capital.val,
                w.qccp.as_ref(),
                w.qccp_capital.as_ref(),
                w.qccp_enclosure.map(|e| e.endpoints()),
            )
            || !w.financial_bits_equal
            || r.incumbent_enclosure
                .is_none_or(|e| !e.contains(w.objective.val()))
            || r.search_domain_lower_bound
                .is_some_and(|lo| lo > w.objective.val)
        {
            return invalid("winner financial identity or enclosure failed");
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
    *bits &= a.profile == b.profile
        && a.non_differentiable == b.non_differentiable
        && a.kinks == b.kinks;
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
    *bits &= a.profile == b.profile
        && a.members.len() == b.members.len()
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

pub(super) fn compare_endpoints(a: (f64, f64), b: (f64, f64), max_diff: &mut f64, bits: &mut bool) {
    compare_f64(a.0, b.0, max_diff, bits);
    compare_f64(a.1, b.1, max_diff, bits);
}

pub(super) type ParityReportHeader<'a> = (
    QccpClearingFrtbSearchStatusV17,
    u64,
    &'a QccpClearingFrtbContextV17,
    usize,
);

pub(super) fn validate_parity_headers(
    a: ParityReportHeader<'_>,
    b: ParityReportHeader<'_>,
) -> Result<(), QccpClearingFrtbBnbErrorV17> {
    if a.0 == QccpClearingFrtbSearchStatusV17::BudgetLimited
        || b.0 == QccpClearingFrtbSearchStatusV17::BudgetLimited
    {
        return Err(QccpClearingFrtbBnbErrorV17::UncertifiedBound(
            "global parity requires complete grid certificates".into(),
        ));
    }
    if a.1 != b.1 || a.2 != b.2 || a.3 != b.3 {
        return invalid("reports come from different prepared topologies");
    }
    Ok(())
}

#[inline(never)]
pub fn compare_qccp_clearing_frtb_reports_v17<const Q: usize>(
    baseline: &QccpClearingFrtbBnbReportV17<Q>,
    optimized: &QccpClearingFrtbBnbReportV17<Q>,
) -> Result<QccpClearingFrtbParityV17, QccpClearingFrtbBnbErrorV17> {
    validate_report(baseline)?;
    validate_report(optimized)?;
    validate_parity_headers(
        (
            baseline.status,
            baseline.topology_digest,
            &baseline.context,
            baseline.full_cardinality,
        ),
        (
            optimized.status,
            optimized.topology_digest,
            &optimized.context,
            optimized.full_cardinality,
        ),
    )?;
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
    compare_endpoints(
        a.interval_proof.endpoints(),
        b.interval_proof.endpoints(),
        &mut max_diff,
        &mut bits,
    );
    compare_endpoints(
        a.bilateral_enclosure.endpoints(),
        b.bilateral_enclosure.endpoints(),
        &mut max_diff,
        &mut bits,
    );
    match (a.qccp_enclosure, b.qccp_enclosure) {
        (Some(x), Some(y)) => {
            compare_endpoints(x.endpoints(), y.endpoints(), &mut max_diff, &mut bits)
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
    Ok(evaluate_problem_leaf_outcome(prepared, rank)?
        .ok()
        .map(|b| into_winner(*b)))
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
