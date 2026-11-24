//! Certified outward-rounded IEEE-754 interval branch-and-bound co-optimizer for
//! Basel III `MAR21.58–61` / `MAR22.36–45` Correlation Trading Portfolio (`FRTB-CTP`),
//! `MAR30–MAR33` Internal Models vs Standardized Approach desk election (`IMA / SA`),
//! `MAR31.12` / `MAR33.16–17` Non-Modellable Risk Factor (`NMRF`) real-price vendor feed
//! subscription, and `CRE54` Qualifying Central Counterparty (`QCCP`) clearing.
//!
//! Subtree lower and upper bounds use outward-rounded IEEE-754 binary64 interval arithmetic
//! (`next_down()` / `next_up()`), combining selective interval Expected Shortfall
//! (`enclose_es_selective_interval`), monotone 60-day rolling `C_A` bounds, monotone Amber
//! P&L Attribution Test (`PLAT`) surcharge `H` bounds, joint `CTP DRC` + `CsrSecCtp SbM`
//! interval enclosures (`enclose_ctp_drc_and_sbm_interval`), and `CRE54` `QCCP` capital
//! enclosures. During `solve_frtb_ctp_ima_bnb`, `Dual2<Q>` jets and single-reverse-pass
//! `(date, trade)` DAG Euler attributions (`attribute_frtb_ima_acr_dag`) are never
//! instantiated on pruned subtrees or non-winning leaves: only the certified global winner
//! is lifted to `Box<FrtbCtpImaWinner<Q>>`.

use super::qccp_clearing_frtb_bnb::{
    Fnv1a64, Iv, IvScratch, PreparedMemberGroup, QccpClearingFrtbBnbError,
    QccpClearingFrtbCapStatus, QccpClearingFrtbContext, QccpClearingFrtbParity,
    QccpClearingFrtbRoute, QccpClearingFrtbSearchStatus, account_route_weight, canon_f64_cmp,
    canonical_f64_bits, compare_f64, compare_jet, compare_qccp, dedup_accounts, dedup_funds,
    dedup_hedges, dedup_lots, dedup_routes, default_fund_scale, div_by_unit, iv_qccp_k_cm_spec,
    symmetrize_jet, symmetrize_qccp_report,
};
use ql_ad::{Dual2, Real};
use ql_xva::{
    BaselFrtbImaError, DEFAULT_IMA_CONFIDENCE, DEFAULT_RHO_IMCC, DEFAULT_RHO_SES,
    FrtbCtpBucketReport, FrtbCtpDrcReport, FrtbCtpDrcSpec, FrtbCtpHedgeLotSpec,
    FrtbCtpInstrumentKind, FrtbCtpPosition, FrtbCtpPositionReport, FrtbSecCtpError,
    FrtbSecSbmReport, FrtbSecSbmRiskClass, FrtbSecSbmScenarioBreakdown, FrtbSecSbmSpec,
    IMA_DENOMINATOR_FLOOR, Ima90BlockScenarioSet, ImaDagAttributionReport, ImaDagScenarioBook,
    ImaDeskClassification, ImaLiquidityHorizon, ImaPeriodSet, ImaRiskClass, ImaRollingHistoryMode,
    ImaScope, MIN_IMA_SCENARIOS, NmrfStressBucket, PlatZone, QccpAccountEad, QccpClientProtection,
    QccpDefaultFund, QccpRegulatoryProfile, QccpReport, QccpSpec, QccpSubAccountIdentity,
    SecIrbaPoolSegment, SecTrancheCapitalApproach, TradeNmrfContribution,
    attribute_frtb_ima_acr_dag, basel_backtesting_multiplier, compute_empirical_es_acerbi_tasche,
    compute_imcc_90_blocks, compute_nmrf_ses_report, enclose_ctp_drc_and_sbm_interval,
    enclose_es_selective_interval, evaluate_ctp_drc_and_sbm_at_lots, try_compute_qccp,
};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::fmt;
use std::ops::Range;

/// Proof-scope tag certifying outward-rounded IEEE-754 interval branch-and-bound over
/// `FRTB-CTP + IMA/SA + NMRF + QCCP`.
pub const FRTB_CTP_IMA_PROOF_SCOPE: &str = "frtb_ctp_ima_nmrf_qccp_outward_interval_bnb";

/// Typed error boundary for `FRTB-CTP + IMA/SA + NMRF + QCCP` preparation, interval
/// certification, and report comparison.
#[derive(Clone, Debug, PartialEq)]
pub enum FrtbCtpImaBnbError {
    /// Structural, domain, or index-range validation failure.
    InvalidInput(String),
    /// `NaN` or infinite value in an input scalar, vector, or intermediate bound.
    NonFinite(String),
    /// Discrete Cartesian-grid cardinality exceeded `usize::MAX`.
    CardinalityOverflow,
    /// Underlying `FRTB-CTP` (`MAR21` / `MAR22`) validation or evaluation error.
    CtpError(FrtbSecCtpError),
    /// Underlying `FRTB-IMA` (`MAR30–MAR33`) validation or attribution error.
    ImaError(BaselFrtbImaError),
}

impl fmt::Display for FrtbCtpImaBnbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid FRTB-CTP-IMA input: {msg}"),
            Self::NonFinite(msg) => write!(f, "non-finite FRTB-CTP-IMA value: {msg}"),
            Self::CardinalityOverflow => write!(f, "FRTB-CTP-IMA grid cardinality overflow"),
            Self::CtpError(err) => write!(f, "FRTB-CTP error: {err}"),
            Self::ImaError(err) => write!(f, "FRTB-IMA error: {err}"),
        }
    }
}

impl std::error::Error for FrtbCtpImaBnbError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::CtpError(err) => Some(err),
            Self::ImaError(err) => Some(err),
            Self::InvalidInput(_) | Self::NonFinite(_) | Self::CardinalityOverflow => None,
        }
    }
}

impl From<FrtbSecCtpError> for FrtbCtpImaBnbError {
    fn from(err: FrtbSecCtpError) -> Self {
        Self::CtpError(err)
    }
}

impl From<BaselFrtbImaError> for FrtbCtpImaBnbError {
    fn from(err: BaselFrtbImaError) -> Self {
        Self::ImaError(err)
    }
}

/// Opaque outward-rounded IEEE-754 interval enclosure `[lo, hi]`. Endpoints can only be
/// constructed by certified outward-rounding routines inside this module.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrtbCtpImaBound {
    lo: f64,
    hi: f64,
}

impl FrtbCtpImaBound {
    /// Outward-rounded IEEE-754 lower endpoint.
    #[inline]
    pub fn lo(self) -> f64 {
        self.lo
    }

    /// Outward-rounded IEEE-754 upper endpoint.
    #[inline]
    pub fn hi(self) -> f64 {
        self.hi
    }

    /// Outward-rounded `(lo, hi)` endpoint pair.
    #[inline]
    pub fn endpoints(self) -> (f64, f64) {
        (self.lo, self.hi)
    }

    /// Returns `true` iff `x` is finite and `lo <= x <= hi`.
    #[inline]
    pub fn contains(self, x: f64) -> bool {
        x.is_finite() && self.lo <= x && x <= self.hi
    }
}

/// Parity comparison result alias shared across certified regulatory BnB reports.
pub type FrtbCtpImaParity = QccpClearingFrtbParity;

/// Trading desk `MAR30–MAR33` specification for discrete `IMA` (`1`) vs `SA` (`0`) election.
///
/// Desks in `PlatZone::Red` or `PlatZone::BacktestDisqualified` are regulatorily ineligible
/// for `IMA` and forced to `SA` (`0`) during `prepare_frtb_ctp_ima_bnb` regardless of the
/// candidate bitmask. Electing `SA` (`0`) on an `Amber` desk removes its standalone `SA_d`
/// from `x_amber = SA_A / (SA_G + SA_A)` and routes the desk to `sa_fallback`, capturing the
/// statutory `MAR33.43` discontinuous Amber `PLAT` surcharge `H` cliff elimination.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbImaDeskSpec {
    pub desk_id: String,
    pub plat_zone: PlatZone,
    pub standalone_sa_capital: f64,
    pub drc_ima_contribution: f64,
    pub trade_indices: Vec<usize>,
}

/// Candidate real-price vendor data-feed subscription option for a `MAR31.12` / `MAR33.16–17`
/// Non-Modellable Risk Factor (`NMRF`) bucket.
///
/// When unsubscribed (`u_b = 0`), active `IMA` trades contribute `contribution` to `NMRF`
/// Stressed Expected Shortfall (`SES`, with `rho_SES = 0.6` on `NonIdiosyncratic` buckets).
/// When subscribed (`u_b = 1`), the real-price feed satisfies `MAR31.12` `RFET`, removing the
/// bucket from `NMRF` `SES`, adding its `modellable_imcc_impact_scale`-weighted scenario risk
/// into the modellable `IMCC` tensor, and incurring `vendor_subscription_cost`.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbNmrfVendorOption {
    pub bucket_id: String,
    pub contribution: TradeNmrfContribution,
    pub modellable_imcc_impact_scale: f64,
    pub vendor_subscription_cost: f64,
}

/// Discrete search axes for joint `FRTB-CTP + IMA/SA + NMRF + QCCP` co-optimization.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbCtpImaBnbAxes {
    pub routes: Vec<QccpClearingFrtbRoute>,
    pub ctp_hedge_lots: Vec<Vec<f64>>,
    pub desk_ima_masks: Vec<u32>,
    pub nmrf_subscription_masks: Vec<u32>,
    pub quote_hedges: Vec<Vec<f64>>,
    pub client_account_routes: Vec<Option<usize>>,
    pub default_fund_routes: Vec<usize>,
}

/// Complete problem specification for certified `FRTB-CTP + IMA/SA + NMRF + QCCP`
/// branch-and-bound over `Q` market quote coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbCtpImaBnbSpec<const Q: usize> {
    pub context: QccpClearingFrtbContext,
    pub ctp_drc: FrtbCtpDrcSpec<f64>,
    pub ctp_sbm: FrtbSecSbmSpec<f64>,
    pub ctp_hedges: Vec<FrtbCtpHedgeLotSpec>,
    pub ctp_hedge_unit_costs: Vec<f64>,
    pub num_trades: usize,
    pub risk_class_blocks: [[[Vec<Vec<f64>>; 3]; 5]; 5],
    pub desks: Vec<FrtbImaDeskSpec>,
    pub nmrf_options: Vec<FrtbNmrfVendorOption>,
    pub bank_wide_var_99_exceptions: usize,
    pub prior_59_days_imcc_ses: Option<Vec<(f64, f64)>>,
    pub qccp: QccpSpec<f64>,
    pub axes: FrtbCtpImaBnbAxes,
    pub capital_cap: Option<f64>,
}

/// Concrete discrete decision point and canonical grid rank in `0..cardinality`.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbCtpImaDecision {
    pub route: QccpClearingFrtbRoute,
    pub ctp_hedge_index: usize,
    pub ctp_hedge_lots: Vec<f64>,
    pub desk_ima_mask: u32,
    pub nmrf_subscription_mask: u32,
    pub quote_hedge_coordinates: Vec<f64>,
    pub client_account_route: Option<usize>,
    pub default_fund_route: usize,
    pub rank: usize,
}

/// Per-desk aggregated Euler attribution tuple `(desk_id, plat_zone, elected_ima, euler_acr)`.
pub type FrtbImaDeskEulerAttribution = (String, PlatZone, bool, f64);

/// Certified global winner payload carrying symmetrized `Dual2<Q>` second-order quote jets,
/// `CTP` and `QCCP` sub-reports, single-reverse-pass `(date, trade)` `FRTB-IMA` DAG Euler
/// attributions, per-desk Euler allocations, and outward-rounded IEEE-754 proof enclosures.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbCtpImaWinner<const Q: usize> {
    pub decision: FrtbCtpImaDecision,
    pub objective: Dual2<Q>,
    pub total_regulatory_capital: Dual2<Q>,
    pub market_risk_capital: Dual2<Q>,
    pub ctp_drc_capital: Dual2<Q>,
    pub ctp_sbm_capital: Dual2<Q>,
    pub ima_acr_capital: Dual2<Q>,
    pub ima_c_a: Dual2<Q>,
    pub amber_plat_surcharge_h: Dual2<Q>,
    pub nmrf_ses_capital: Dual2<Q>,
    pub drc_ima_capital: Dual2<Q>,
    pub sa_fallback_capital: Dual2<Q>,
    pub execution_and_vendor_cost: Dual2<Q>,
    pub qccp_capital: Option<Dual2<Q>>,
    pub ctp_drc: FrtbCtpDrcReport<Dual2<Q>>,
    pub ctp_sbm: FrtbSecSbmReport<Dual2<Q>>,
    pub qccp: Option<QccpReport<Dual2<Q>>>,
    pub ima_dag_attribution: ImaDagAttributionReport,
    pub desk_euler_attributions: Vec<FrtbImaDeskEulerAttribution>,
    pub interval_proof: FrtbCtpImaBound,
    pub market_risk_enclosure: FrtbCtpImaBound,
    pub ctp_drc_enclosure: FrtbCtpImaBound,
    pub ctp_sbm_enclosure: FrtbCtpImaBound,
    pub ima_acr_enclosure: FrtbCtpImaBound,
    pub qccp_enclosure: Option<FrtbCtpImaBound>,
    pub cap_status: QccpClearingFrtbCapStatus,
    pub financial_bits_equal: bool,
}

/// Search report for `FRTB-CTP + IMA/SA + NMRF + QCCP` exhaustive and branch-and-bound solvers.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbCtpImaBnbReport<const Q: usize> {
    pub context: QccpClearingFrtbContext,
    pub status: QccpClearingFrtbSearchStatus,
    pub cap_status: QccpClearingFrtbCapStatus,
    pub winner: Option<FrtbCtpImaWinner<Q>>,
    pub full_cardinality: usize,
    pub visited_leaves: usize,
    pub pruned_leaves: usize,
    pub pruned_by_cap: usize,
    pub pruned_by_bound: usize,
    pub search_domain_lower_bound: Option<f64>,
    pub incumbent_enclosure: Option<FrtbCtpImaBound>,
    pub topology_digest: u64,
    pub proof_scope: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NmrfBucketKind {
    IdiosyncraticCsr,
    IdiosyncraticEquity,
    NonIdiosyncratic,
}

impl NmrfBucketKind {
    #[inline]
    const fn tag(self) -> u8 {
        match self {
            Self::IdiosyncraticCsr => 1,
            Self::IdiosyncraticEquity => 2,
            Self::NonIdiosyncratic => 3,
        }
    }

    #[inline]
    const fn target_risk_class(self) -> ImaRiskClass {
        match self {
            Self::IdiosyncraticCsr => ImaRiskClass::CreditSpread,
            Self::IdiosyncraticEquity => ImaRiskClass::Equity,
            Self::NonIdiosyncratic => ImaRiskClass::InterestRate,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PrecompiledDeskMaskStats {
    mask: u32,
    sa_green_base: f64,
    sa_amber_base: f64,
    sa_elig_base: f64,
    x_amber: f64,
    drc_ima_base: f64,
    sa_fallback_base: f64,
    drc_plus_sa_fallback_base: f64,
}

/// Validated, deduplicated, and precompiled `FRTB-CTP + IMA/SA + NMRF + QCCP` problem instance.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedFrtbCtpImaBnb<const Q: usize> {
    context: QccpClearingFrtbContext,
    ctp_drc: FrtbCtpDrcSpec<f64>,
    ctp_sbm: FrtbSecSbmSpec<f64>,
    ctp_hedges: Vec<FrtbCtpHedgeLotSpec>,
    ctp_hedge_unit_costs: Vec<f64>,
    num_trades: usize,
    risk_class_blocks: [[[Vec<Vec<f64>>; 3]; 5]; 5],
    desks: Vec<FrtbImaDeskSpec>,
    nmrf_options: Vec<FrtbNmrfVendorOption>,
    bank_wide_var_99_exceptions: usize,
    prior_59_days_imcc_ses: Option<Vec<(f64, f64)>>,
    prior_59_sums: Option<(f64, f64)>,
    m_c: f64,
    qccp: QccpSpec<f64>,
    axes: FrtbCtpImaBnbAxes,
    capital_cap: Option<f64>,
    cardinality: usize,
    topology_digest: u64,
    eligible_desk_mask: u32,
    total_all_desks_sa: f64,
    ctp_raw_drc_sbm: Vec<(f64, f64)>,
    ctp_hedge_costs: Vec<f64>,
    ctp_hedge_cost_ivs: Vec<Iv>,
    desk_mask_stats: Vec<PrecompiledDeskMaskStats>,
    nmrf_kinds: Vec<NmrfBucketKind>,
    nmrf_vendor_costs: Vec<f64>,
    nmrf_vendor_cost_ivs: Vec<Iv>,
    /// `[desk d][nmrf b]` base stressed ES contribution when `d` is in `IMA` and `b` is unsubscribed.
    desk_nmrf_sums: Vec<Vec<f64>>,
    /// `[scope 0..6][lh 0..5][period 0..3][desk d][scenario s]` base scenario losses per desk.
    desk_block_losses: [[[Vec<Vec<f64>>; 3]; 5]; 6],
    /// `[lh 0..5][period 0..3][nmrf b][scenario s]` normalized modellable scenario profile `phi`.
    nmrf_migrated_profiles: [[Vec<Vec<f64>>; 3]; 5],
    /// Quote sensitivity weights for `CTP` and `IMA` positive homogeneous pullback factors.
    ctp_quote_diag_weights: Vec<f64>,
    ctp_quote_lin_weights: Vec<f64>,
    ima_quote_diag_weights: Vec<f64>,
    ima_quote_lin_weights: Vec<f64>,
    u_per_hedge: Vec<Vec<Iv>>,
    psi_ctp_per_hedge: Vec<Iv>,
    psi_ima_per_hedge: Vec<Iv>,
    hedge_quad_per_hedge: Vec<Iv>,
    qccp_groups: Vec<PreparedMemberGroup>,
    qccp_ccp_prefunded: f64,
}

impl<const Q: usize> PreparedFrtbCtpImaBnb<Q> {
    /// Full deduplicated discrete grid cardinality.
    #[inline]
    pub fn cardinality(&self) -> usize {
        self.cardinality
    }

    /// Market quote and reporting context.
    #[inline]
    pub fn context(&self) -> &QccpClearingFrtbContext {
        &self.context
    }

    /// Canonical 64-bit FNV-1a digest over all structural parameters and deduplicated axes.
    #[inline]
    pub fn topology_digest(&self) -> u64 {
        self.topology_digest
    }

    /// Deduplicated 7-component search axes.
    #[inline]
    pub fn axes(&self) -> &FrtbCtpImaBnbAxes {
        &self.axes
    }

    /// Trading desk specifications.
    #[inline]
    pub fn desks(&self) -> &[FrtbImaDeskSpec] {
        &self.desks
    }

    /// `NMRF` real-price vendor subscription options.
    #[inline]
    pub fn nmrf_options(&self) -> &[FrtbNmrfVendorOption] {
        &self.nmrf_options
    }

    /// Candidate `CTP` hedge overlay specifications.
    #[inline]
    pub fn ctp_hedges(&self) -> &[FrtbCtpHedgeLotSpec] {
        &self.ctp_hedges
    }

    /// Optional hard cap on `total_regulatory_capital`.
    #[inline]
    pub fn capital_cap(&self) -> Option<f64> {
        self.capital_cap
    }
}

#[inline]
fn invalid_err<T>(msg: impl Into<String>) -> Result<T, FrtbCtpImaBnbError> {
    Err(FrtbCtpImaBnbError::InvalidInput(msg.into()))
}

#[inline]
fn non_finite_err<T>(msg: impl Into<String>) -> Result<T, FrtbCtpImaBnbError> {
    Err(FrtbCtpImaBnbError::NonFinite(msg.into()))
}

fn map_qccp_err(prefix: &str, err: QccpClearingFrtbBnbError) -> FrtbCtpImaBnbError {
    match err {
        QccpClearingFrtbBnbError::NonFiniteInput(s) => {
            FrtbCtpImaBnbError::NonFinite(format!("{prefix}: {s}"))
        }
        QccpClearingFrtbBnbError::CardinalityOverflow => FrtbCtpImaBnbError::CardinalityOverflow,
        other => FrtbCtpImaBnbError::InvalidInput(format!("{prefix}: {other}")),
    }
}

fn checked_grid_product<I: IntoIterator<Item = usize>>(
    dims: I,
) -> Result<usize, FrtbCtpImaBnbError> {
    dims.into_iter().try_fold(1usize, |acc, d| {
        acc.checked_mul(d)
            .ok_or(FrtbCtpImaBnbError::CardinalityOverflow)
    })
}

fn nmrf_kind_and_slice(contrib: &TradeNmrfContribution) -> (NmrfBucketKind, &[f64]) {
    match contrib {
        TradeNmrfContribution::IdiosyncraticCsr(v) => (NmrfBucketKind::IdiosyncraticCsr, v),
        TradeNmrfContribution::IdiosyncraticEquity(v) => (NmrfBucketKind::IdiosyncraticEquity, v),
        TradeNmrfContribution::NonIdiosyncratic(v) => (NmrfBucketKind::NonIdiosyncratic, v),
    }
}

fn outward_bound(value: f64) -> Result<FrtbCtpImaBound, FrtbCtpImaBnbError> {
    if !value.is_finite() {
        return non_finite_err("non-finite leaf value for outward enclosure");
    }
    let lo = value.next_down();
    let hi = value.next_up();
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return non_finite_err("non-finite outward interval endpoint");
    }
    Ok(FrtbCtpImaBound { lo, hi })
}

#[inline]
fn add_down_f64(a: f64, b: f64) -> Option<f64> {
    if a == 0.0 {
        return b.is_finite().then_some(b);
    }
    if b == 0.0 {
        return a.is_finite().then_some(a);
    }
    let s = a + b;
    let d = s.next_down();
    (s.is_finite() && d.is_finite()).then_some(d)
}

#[inline]
fn add_up_f64(a: f64, b: f64) -> Option<f64> {
    if a == 0.0 {
        return b.is_finite().then_some(b);
    }
    if b == 0.0 {
        return a.is_finite().then_some(a);
    }
    let s = a + b;
    let u = s.next_up();
    (s.is_finite() && u.is_finite()).then_some(u)
}

#[inline]
fn iv_sqrt_nonneg(q: Iv) -> Iv {
    match q {
        Iv::Finite { hi, .. } if hi <= 0.0 => Iv::point(0.0),
        Iv::Finite { lo, hi } if lo <= 0.0 => Iv::raw(0.0, hi.sqrt().next_up()),
        Iv::Finite { lo, hi } => Iv::raw(lo.sqrt().next_down().max(0.0), hi.sqrt().next_up()),
        Iv::Uncertified => Iv::Uncertified,
    }
}

#[inline]
fn iv_max_zero(x: Iv) -> Iv {
    match x {
        Iv::Finite { lo, hi } => Iv::raw(lo.max(0.0), hi.max(0.0)),
        Iv::Uncertified => Iv::Uncertified,
    }
}

fn write_approach_digest(h: &mut Fnv1a64, app: &SecTrancheCapitalApproach<f64>) {
    match *app {
        SecTrancheCapitalApproach::SecIrba {
            pool_segment,
            k_irb,
            pool_lgd,
            effective_pool_n,
            is_senior,
            is_stc,
        } => {
            h.write_u8(1);
            h.write_u8(match pool_segment {
                SecIrbaPoolSegment::Wholesale => 1,
                SecIrbaPoolSegment::Retail => 2,
            });
            h.write_f64(k_irb);
            h.write_f64(pool_lgd);
            h.write_f64(effective_pool_n);
            h.write_u8(u8::from(is_senior));
            h.write_u8(u8::from(is_stc));
        }
        SecTrancheCapitalApproach::SecErba {
            rating,
            is_senior,
            is_stc,
        } => {
            h.write_u8(2);
            h.write_str(&format!("{rating:?}"));
            h.write_u8(u8::from(is_senior));
            h.write_u8(u8::from(is_stc));
        }
        SecTrancheCapitalApproach::SecSa {
            k_sa,
            delinquent_ratio_w,
            is_senior,
            is_stc,
            is_resecuritization,
        } => {
            h.write_u8(3);
            h.write_f64(k_sa);
            h.write_f64(delinquent_ratio_w);
            h.write_u8(u8::from(is_senior));
            h.write_u8(u8::from(is_stc));
            h.write_u8(u8::from(is_resecuritization));
        }
    }
}

fn write_ctp_pos_digest(h: &mut Fnv1a64, pos: &FrtbCtpPosition<f64>) {
    h.write_str(&pos.position_id);
    h.write_u32(pos.bucket_id);
    h.write_str(&pos.pool_id);
    h.write_f64(pos.maturity_years);
    match &pos.instrument {
        FrtbCtpInstrumentKind::Tranche {
            is_long,
            attachment,
            detachment,
            pool_notional,
            market_value,
            approach,
        } => {
            h.write_u8(1);
            h.write_u8(u8::from(*is_long));
            h.write_f64(*attachment);
            h.write_f64(*detachment);
            h.write_f64(*pool_notional);
            h.write_f64(*market_value);
            write_approach_digest(h, approach);
        }
        FrtbCtpInstrumentKind::UntranchedIndex {
            is_long,
            index_notional,
            mtm_pnl,
            lgd,
            default_risk_weight,
        } => {
            h.write_u8(2);
            h.write_u8(u8::from(*is_long));
            h.write_f64(*index_notional);
            h.write_f64(*mtm_pnl);
            h.write_f64(*lgd);
            h.write_f64(*default_risk_weight);
        }
        FrtbCtpInstrumentKind::SingleNameConstituent {
            is_long,
            constituent_id,
            notional,
            mtm_pnl,
            lgd,
            default_risk_weight,
            index_decomposition_weight,
        } => {
            h.write_u8(3);
            h.write_u8(u8::from(*is_long));
            h.write_str(constituent_id);
            h.write_f64(*notional);
            h.write_f64(*mtm_pnl);
            h.write_f64(*lgd);
            h.write_f64(*default_risk_weight);
            h.write_f64(*index_decomposition_weight);
        }
    }
}

fn compute_topology_digest<const Q: usize>(
    spec: &FrtbCtpImaBnbSpec<Q>,
    axes: &FrtbCtpImaBnbAxes,
) -> u64 {
    let mut h = Fnv1a64::new();
    h.write_str(FRTB_CTP_IMA_PROOF_SCOPE);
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

    h.write_usize(spec.ctp_drc.positions.len());
    for pos in &spec.ctp_drc.positions {
        write_ctp_pos_digest(&mut h, pos);
    }

    h.write_u8(match spec.ctp_sbm.risk_class {
        FrtbSecSbmRiskClass::CsrSecCtp => 1,
        FrtbSecSbmRiskClass::CsrSecNonCtp => 2,
    });
    h.write_usize(spec.ctp_sbm.buckets.len());
    for b in &spec.ctp_sbm.buckets {
        h.write_u8(b.bucket_id);
        h.write_f64_slice(&b.delta_sensitivities);
        h.write_f64_slice(&b.delta_risk_weights);
        h.write_f64_slice(&b.vega_sensitivities);
        h.write_f64_slice(&b.vega_risk_weights);
        h.write_f64_slice(&b.curvature_up_pnl);
        h.write_f64_slice(&b.curvature_down_pnl);
        h.write_f64_slice(&b.curvature_shock_weights);
        h.write_usize(b.intra_bucket_corr.len());
        for row in &b.intra_bucket_corr {
            h.write_f64_slice(row);
        }
        match &b.vega_intra_bucket_corr {
            None => h.write_u8(0),
            Some(vc) => {
                h.write_u8(1);
                h.write_usize(vc.len());
                for row in vc {
                    h.write_f64_slice(row);
                }
            }
        }
    }
    match &spec.ctp_sbm.custom_inter_bucket_corr {
        None => h.write_u8(0),
        Some(entries) => {
            h.write_u8(1);
            h.write_usize(entries.len());
            for &(l, r, g) in entries {
                h.write_u8(l);
                h.write_u8(r);
                h.write_f64(g);
            }
        }
    }

    h.write_usize(spec.ctp_hedges.len());
    for hedge in &spec.ctp_hedges {
        h.write_str(&hedge.hedge_id);
        h.write_usize(hedge.unit_drc_positions.len());
        for pos in &hedge.unit_drc_positions {
            write_ctp_pos_digest(&mut h, pos);
        }
        h.write_usize(hedge.unit_sbm_deltas.len());
        for d in &hedge.unit_sbm_deltas {
            h.write_u8(d.bucket_id);
            h.write_f64_slice(&d.delta_per_lot);
            h.write_f64_slice(&d.vega_per_lot);
            h.write_f64_slice(&d.curvature_up_pnl_per_lot);
            h.write_f64_slice(&d.curvature_down_pnl_per_lot);
        }
    }
    h.write_f64_slice(&spec.ctp_hedge_unit_costs);

    h.write_usize(spec.num_trades);
    for by_lh in &spec.risk_class_blocks {
        for by_p in by_lh {
            for mat in by_p {
                h.write_usize(mat.len());
                for row in mat {
                    h.write_f64_slice(row);
                }
            }
        }
    }

    h.write_usize(spec.desks.len());
    for desk in &spec.desks {
        h.write_str(&desk.desk_id);
        h.write_u8(match desk.plat_zone {
            PlatZone::Green => 1,
            PlatZone::Amber => 2,
            PlatZone::Red => 3,
            PlatZone::BacktestDisqualified => 4,
        });
        h.write_f64(desk.standalone_sa_capital);
        h.write_f64(desk.drc_ima_contribution);
        h.write_usize(desk.trade_indices.len());
        for &t in &desk.trade_indices {
            h.write_usize(t);
        }
    }

    h.write_usize(spec.nmrf_options.len());
    for opt in &spec.nmrf_options {
        h.write_str(&opt.bucket_id);
        let (kind, slice) = nmrf_kind_and_slice(&opt.contribution);
        h.write_u8(kind.tag());
        h.write_f64_slice(slice);
        h.write_f64(opt.modellable_imcc_impact_scale);
        h.write_f64(opt.vendor_subscription_cost);
    }

    h.write_usize(spec.bank_wide_var_99_exceptions);
    match &spec.prior_59_days_imcc_ses {
        None => h.write_u8(0),
        Some(prior) => {
            h.write_u8(1);
            h.write_usize(prior.len());
            for &(imcc, ses) in prior {
                h.write_f64(imcc);
                h.write_f64(ses);
            }
        }
    }

    h.write_u8(match spec.qccp.profile {
        QccpRegulatoryProfile::BaselCre54 => 1,
        _ => 2,
    });
    h.write_usize(spec.qccp.accounts.len());
    for a in &spec.qccp.accounts {
        h.write_str(&a.account_id);
        h.write_str(&a.member_id);
        h.write_u8(match a.identity {
            QccpSubAccountIdentity::Client => 1,
            QccpSubAccountIdentity::House => 2,
        });
        h.write_f64(a.ead);
        match a.client_protection {
            None => h.write_u8(0),
            Some(QccpClientProtection::Protected) => h.write_u8(1),
            Some(QccpClientProtection::Unprotected) => h.write_u8(2),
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
            QccpClearingFrtbRoute::Bilateral => 1,
            QccpClearingFrtbRoute::Qccp => 2,
        });
    }
    h.write_usize(axes.ctp_hedge_lots.len());
    for lots in &axes.ctp_hedge_lots {
        h.write_f64_slice(lots);
    }
    h.write_usize(axes.desk_ima_masks.len());
    for &m in &axes.desk_ima_masks {
        h.write_u32(m);
    }
    h.write_usize(axes.nmrf_subscription_masks.len());
    for &m in &axes.nmrf_subscription_masks {
        h.write_u32(m);
    }
    h.write_usize(axes.quote_hedges.len());
    for qh in &axes.quote_hedges {
        h.write_f64_slice(qh);
    }
    h.write_usize(axes.client_account_routes.len());
    for &acct in &axes.client_account_routes {
        match acct {
            None => h.write_u8(0),
            Some(idx) => {
                h.write_u8(1);
                h.write_usize(idx);
            }
        }
    }
    h.write_usize(axes.default_fund_routes.len());
    for &df in &axes.default_fund_routes {
        h.write_usize(df);
    }
    match spec.capital_cap {
        None => h.write_u8(0),
        Some(cap) => {
            h.write_u8(1);
            h.write_f64(cap);
        }
    }

    h.finish()
}

fn build_normalized_migrated_profile(
    num_scenarios: usize,
    nmrf_idx: usize,
    period_idx: usize,
) -> Result<Vec<f64>, BaselFrtbImaError> {
    let freq = 1 + (nmrf_idx % (num_scenarios - 1));
    let phase = (period_idx * 3 + nmrf_idx) as f64 * 0.37;
    let raw: Vec<f64> = (0..num_scenarios)
        .map(|s| ((2.0 * PI * ((s + 1) * freq) as f64) / (num_scenarios as f64) + phase).cos())
        .collect();
    let raw_es = compute_empirical_es_acerbi_tasche(&raw, DEFAULT_IMA_CONFIDENCE)?
        .es
        .max(1e-6);
    let norm = raw_es * 12.0_f64.sqrt();
    Ok(raw.into_iter().map(|v| v / norm).collect())
}

/// Validates all `FRTB-CTP + IMA/SA + NMRF + QCCP` inputs, masks ineligible `Red` /
/// `BacktestDisqualified` desks out of `desk_ima_masks`, deduplicates all axes
/// deterministically, and precompiles `CTP`, `IMA`, `NMRF`, quote-pullback, and `QCCP` tables.
pub fn prepare_frtb_ctp_ima_bnb<const Q: usize>(
    spec: &FrtbCtpImaBnbSpec<Q>,
) -> Result<PreparedFrtbCtpImaBnb<Q>, FrtbCtpImaBnbError> {
    if Q == 0 {
        return invalid_err("at least one quote coordinate is required (Q >= 1)");
    }
    if spec.context.quotes.len() != Q {
        return invalid_err(format!(
            "context has {} quotes, expected {Q}",
            spec.context.quotes.len()
        ));
    }
    if spec.context.scenario_tag.trim().is_empty()
        || spec.context.parameter_version.trim().is_empty()
    {
        return invalid_err("scenario_tag and parameter_version must be non-empty");
    }
    if spec.context.reporting_currency.len() != 3
        || !spec
            .context
            .reporting_currency
            .bytes()
            .all(|b| b.is_ascii_uppercase())
    {
        return invalid_err("reporting_currency must be a 3-letter uppercase ISO currency code");
    }

    let mut seen_quote_ids = BTreeSet::new();
    for q in &spec.context.quotes {
        if ![q.raw_value, q.unit, q.display_bump]
            .iter()
            .all(|x| x.is_finite())
        {
            return non_finite_err(format!("non-finite quote coordinate '{}'", q.id));
        }
        if q.id.trim().is_empty()
            || !seen_quote_ids.insert(q.id.as_str())
            || q.unit <= 0.0
            || q.display_bump <= 0.0
        {
            return invalid_err(format!("invalid or duplicate quote coordinate '{}'", q.id));
        }
    }

    // Validate CTP hedges and costs.
    if spec.ctp_hedges.len() != spec.ctp_hedge_unit_costs.len() {
        return invalid_err(format!(
            "ctp_hedges len ({}) != ctp_hedge_unit_costs len ({})",
            spec.ctp_hedges.len(),
            spec.ctp_hedge_unit_costs.len()
        ));
    }
    let mut seen_ctp_hedge_ids = BTreeSet::new();
    for (h_idx, (hedge, &unit_cost)) in spec
        .ctp_hedges
        .iter()
        .zip(&spec.ctp_hedge_unit_costs)
        .enumerate()
    {
        if hedge.hedge_id.trim().is_empty() || !seen_ctp_hedge_ids.insert(hedge.hedge_id.as_str()) {
            return invalid_err(format!(
                "empty or duplicate CTP hedge_id at index {h_idx}: '{}'",
                hedge.hedge_id
            ));
        }
        if !unit_cost.is_finite() {
            return non_finite_err(format!(
                "non-finite ctp_hedge_unit_costs[{h_idx}] for '{}'",
                hedge.hedge_id
            ));
        }
        if unit_cost < 0.0 {
            return invalid_err(format!(
                "negative ctp_hedge_unit_costs[{h_idx}] for '{}'",
                hedge.hedge_id
            ));
        }
    }

    for lots in &spec.axes.ctp_hedge_lots {
        if lots.len() != spec.ctp_hedges.len() {
            return invalid_err(format!(
                "ctp_hedge_lots entry len ({}) != ctp_hedges len ({})",
                lots.len(),
                spec.ctp_hedges.len()
            ));
        }
        if lots.iter().any(|x| !x.is_finite()) {
            return non_finite_err("non-finite entry in axes.ctp_hedge_lots");
        }
    }

    for qh in &spec.axes.quote_hedges {
        if qh.len() != Q {
            return invalid_err(format!("quote_hedges entry len ({}) != Q ({Q})", qh.len()));
        }
        if qh.iter().any(|x| !x.is_finite()) {
            return non_finite_err("non-finite entry in axes.quote_hedges");
        }
    }

    // Validate IMA trades, scenario blocks, desks, NMRF options, and 60-day history.
    if spec.num_trades == 0 {
        return invalid_err("num_trades must be >= 1");
    }
    if spec.desks.is_empty() || spec.desks.len() > 32 {
        return invalid_err(format!(
            "desks len must lie in 1..=32, got {}",
            spec.desks.len()
        ));
    }
    if spec.nmrf_options.len() > 32 {
        return invalid_err(format!(
            "nmrf_options len must lie in 0..=32, got {}",
            spec.nmrf_options.len()
        ));
    }

    for lh in ImaLiquidityHorizon::ALL {
        let j = lh.index();
        for period in ImaPeriodSet::ALL {
            let p = period.index();
            let s_expected = spec.risk_class_blocks[0][j][p].len();
            for rc in ImaRiskClass::ALL {
                let k = rc.index();
                let mat = &spec.risk_class_blocks[k][j][p];
                let label = format!("{}:{}:{}d", rc.label(), period.label(), lh.days());
                if mat.len() < MIN_IMA_SCENARIOS {
                    return Err(FrtbCtpImaBnbError::ImaError(
                        BaselFrtbImaError::InsufficientScenarios {
                            scope: label,
                            count: mat.len(),
                            min_required: MIN_IMA_SCENARIOS,
                        },
                    ));
                }
                if mat.len() != s_expected {
                    return Err(FrtbCtpImaBnbError::ImaError(
                        BaselFrtbImaError::InvalidDimension(format!(
                            "scenario count mismatch across risk classes at {}:{}d",
                            period.label(),
                            lh.days()
                        )),
                    ));
                }
                for row in mat {
                    if row.len() != spec.num_trades {
                        return Err(FrtbCtpImaBnbError::ImaError(
                            BaselFrtbImaError::InvalidDimension(format!(
                                "{label} row len {} != num_trades {}",
                                row.len(),
                                spec.num_trades
                            )),
                        ));
                    }
                    if row.iter().any(|x| !x.is_finite()) {
                        return non_finite_err(format!("non-finite scenario loss in {label}"));
                    }
                }
            }
        }
    }

    let mut seen_desk_ids = BTreeSet::new();
    let mut assigned_trades = BTreeSet::new();
    let mut eligible_desk_mask = 0_u32;
    let mut total_all_desks_sa = 0.0_f64;

    for (d_idx, desk) in spec.desks.iter().enumerate() {
        if desk.desk_id.trim().is_empty() {
            return invalid_err(format!("empty desk_id at index {d_idx}"));
        }
        if !seen_desk_ids.insert(desk.desk_id.as_str()) {
            return Err(FrtbCtpImaBnbError::ImaError(
                BaselFrtbImaError::DuplicateDeskId(desk.desk_id.clone()),
            ));
        }
        if !desk.standalone_sa_capital.is_finite() || !desk.drc_ima_contribution.is_finite() {
            return non_finite_err(format!(
                "non-finite SA or DRC_IMA capital on desk '{}'",
                desk.desk_id
            ));
        }
        if desk.standalone_sa_capital < 0.0 || desk.drc_ima_contribution < 0.0 {
            return invalid_err(format!(
                "negative SA or DRC_IMA capital on desk '{}'",
                desk.desk_id
            ));
        }
        if desk.trade_indices.is_empty() {
            return invalid_err(format!(
                "desk '{}' must own at least one trade index",
                desk.desk_id
            ));
        }
        for &m in &desk.trade_indices {
            if m >= spec.num_trades {
                return invalid_err(format!(
                    "desk '{}' references out-of-range trade index {m} >= {}",
                    desk.desk_id, spec.num_trades
                ));
            }
            if !assigned_trades.insert(m) {
                return invalid_err(format!(
                    "duplicate or overlapping trade index {m} on desk '{}'",
                    desk.desk_id
                ));
            }
        }
        if desk.plat_zone.is_ima_eligible() {
            eligible_desk_mask |= 1_u32 << d_idx;
        }
        total_all_desks_sa += desk.standalone_sa_capital;
    }

    let mut seen_nmrf_ids = BTreeSet::new();
    let mut nmrf_kinds = Vec::with_capacity(spec.nmrf_options.len());
    for (b_idx, opt) in spec.nmrf_options.iter().enumerate() {
        if opt.bucket_id.trim().is_empty() || !seen_nmrf_ids.insert(opt.bucket_id.as_str()) {
            return invalid_err(format!(
                "empty or duplicate NMRF bucket_id at index {b_idx}: '{}'",
                opt.bucket_id
            ));
        }
        if !opt.modellable_imcc_impact_scale.is_finite()
            || !opt.vendor_subscription_cost.is_finite()
        {
            return non_finite_err(format!(
                "non-finite scale or cost on NMRF option '{}'",
                opt.bucket_id
            ));
        }
        if opt.modellable_imcc_impact_scale < 0.0 || opt.vendor_subscription_cost < 0.0 {
            return invalid_err(format!(
                "negative scale or cost on NMRF option '{}'",
                opt.bucket_id
            ));
        }
        let (kind, slice) = nmrf_kind_and_slice(&opt.contribution);
        if slice.len() != spec.num_trades {
            return Err(FrtbCtpImaBnbError::ImaError(
                BaselFrtbImaError::InvalidDimension(format!(
                    "NMRF option '{}' contribution len {} != num_trades {}",
                    opt.bucket_id,
                    slice.len(),
                    spec.num_trades
                )),
            ));
        }
        if slice.iter().any(|x| !x.is_finite()) {
            return non_finite_err(format!(
                "non-finite trade contribution on NMRF option '{}'",
                opt.bucket_id
            ));
        }
        nmrf_kinds.push(kind);
    }

    let prior_59_sums = if let Some(prior) = &spec.prior_59_days_imcc_ses {
        if prior.len() != 59 {
            return Err(FrtbCtpImaBnbError::ImaError(
                BaselFrtbImaError::InvalidDimension(format!(
                    "prior_59_days_imcc_ses must have length 59, got {}",
                    prior.len()
                )),
            ));
        }
        let mut sum_i = 0.0_f64;
        let mut sum_s = 0.0_f64;
        for &(imcc, ses) in prior {
            if !imcc.is_finite() || !ses.is_finite() {
                return non_finite_err("non-finite entry in prior_59_days_imcc_ses");
            }
            if imcc < 0.0 || ses < 0.0 {
                return invalid_err("prior_59_days_imcc_ses entries must be non-negative");
            }
            sum_i += imcc;
            sum_s += ses;
        }
        Some((sum_i, sum_s))
    } else {
        None
    };

    if let Some(cap) = spec.capital_cap {
        if !cap.is_finite() {
            return non_finite_err("capital_cap must be finite");
        }
        if cap < 0.0 {
            return invalid_err("capital_cap must be non-negative");
        }
    }

    // Validate mask bit widths before masking & deduplicating.
    if spec.desks.len() < 32 {
        let valid_desk_bits = (1_u32 << spec.desks.len()) - 1;
        for &m in &spec.axes.desk_ima_masks {
            if (m & !valid_desk_bits) != 0 {
                return invalid_err(format!(
                    "desk_ima_mask {m:#x} sets bits beyond desks.len() ({})",
                    spec.desks.len()
                ));
            }
        }
    }
    let valid_nmrf_bits = if spec.nmrf_options.len() == 32 {
        u32::MAX
    } else if spec.nmrf_options.is_empty() {
        0_u32
    } else {
        (1_u32 << spec.nmrf_options.len()) - 1
    };
    for &u in &spec.axes.nmrf_subscription_masks {
        if (u & !valid_nmrf_bits) != 0 {
            return invalid_err(format!(
                "nmrf_subscription_mask {u:#x} sets bits beyond nmrf_options.len() ({})",
                spec.nmrf_options.len()
            ));
        }
    }

    let mut axes = spec.axes.clone();
    axes.routes = dedup_routes(axes.routes);
    axes.ctp_hedge_lots = dedup_hedges(axes.ctp_hedge_lots);
    axes.desk_ima_masks = dedup_lots(
        axes.desk_ima_masks
            .into_iter()
            .map(|m| m & eligible_desk_mask)
            .collect(),
    );
    axes.nmrf_subscription_masks = dedup_lots(axes.nmrf_subscription_masks);
    axes.quote_hedges = dedup_hedges(axes.quote_hedges);
    axes.client_account_routes = dedup_accounts(axes.client_account_routes);
    axes.default_fund_routes = dedup_funds(axes.default_fund_routes);

    if axes.routes.is_empty()
        || axes.ctp_hedge_lots.is_empty()
        || axes.desk_ima_masks.is_empty()
        || axes.nmrf_subscription_masks.is_empty()
        || axes.quote_hedges.is_empty()
        || axes.client_account_routes.is_empty()
        || axes.default_fund_routes.is_empty()
    {
        return invalid_err("all discrete search axes must be non-empty");
    }

    let has_qccp_route = axes.routes.contains(&QccpClearingFrtbRoute::Qccp);
    for &acct in &axes.client_account_routes {
        if let Some(i) = acct
            && i >= spec.qccp.accounts.len()
        {
            return invalid_err("client_account_route index out of range");
        }
    }
    if has_qccp_route || !spec.qccp.default_funds.is_empty() {
        for &df in &axes.default_fund_routes {
            if df >= spec.qccp.default_funds.len() {
                return invalid_err("default_fund_route index out of range");
            }
        }
    }

    let cardinality = checked_grid_product([
        axes.routes.len(),
        axes.ctp_hedge_lots.len(),
        axes.desk_ima_masks.len(),
        axes.nmrf_subscription_masks.len(),
        axes.quote_hedges.len(),
        axes.client_account_routes.len(),
        axes.default_fund_routes.len(),
    ])?;

    // Validate CTP DRC + SbM across all candidate lot vectors and precompute scalar base charges & costs.
    let zero_lots = vec![0.0_f64; spec.ctp_hedges.len()];
    let _ = evaluate_ctp_drc_and_sbm_at_lots(
        &spec.ctp_drc,
        &spec.ctp_sbm,
        &spec.ctp_hedges,
        &zero_lots,
    )?;

    let mut ctp_raw_drc_sbm = Vec::with_capacity(axes.ctp_hedge_lots.len());
    let mut ctp_hedge_costs = Vec::with_capacity(axes.ctp_hedge_lots.len());
    let mut ctp_hedge_cost_ivs = Vec::with_capacity(axes.ctp_hedge_lots.len());
    for lots in &axes.ctp_hedge_lots {
        let (drc_rep, sbm_rep) =
            evaluate_ctp_drc_and_sbm_at_lots(&spec.ctp_drc, &spec.ctp_sbm, &spec.ctp_hedges, lots)?;
        ctp_raw_drc_sbm.push((drc_rep.total_drc, sbm_rep.charge));
        let mut cost = 0.0_f64;
        let mut cost_iv = Iv::point(0.0);
        for (&lot, &uc) in lots.iter().zip(&spec.ctp_hedge_unit_costs) {
            cost += uc * lot.abs();
            cost_iv = cost_iv.add(Iv::point(uc).mul(Iv::point(lot.abs())));
        }
        if !cost.is_finite() || matches!(cost_iv, Iv::Uncertified) {
            return non_finite_err("CTP hedge execution cost overflow");
        }
        ctp_hedge_costs.push(cost);
        ctp_hedge_cost_ivs.push(cost_iv);
    }

    // Precompile desk-level NMRF sums and validate non-negativity across all candidate desk masks.
    let d_count = spec.desks.len();
    let b_count = spec.nmrf_options.len();
    let mut desk_nmrf_sums = vec![vec![0.0_f64; b_count]; d_count];
    for (d_idx, desk) in spec.desks.iter().enumerate() {
        for (b_idx, opt) in spec.nmrf_options.iter().enumerate() {
            let (_, slice) = nmrf_kind_and_slice(&opt.contribution);
            let mut s = 0.0_f64;
            for &m in &desk.trade_indices {
                s += slice[m];
            }
            desk_nmrf_sums[d_idx][b_idx] = s;
        }
    }

    for &mask in &axes.desk_ima_masks {
        if mask == 0 {
            continue;
        }
        for (b_idx, opt) in spec.nmrf_options.iter().enumerate() {
            let mut tot = 0.0_f64;
            for (d_idx, row) in desk_nmrf_sums.iter().enumerate() {
                if ((mask >> d_idx) & 1) == 1 {
                    tot += row[b_idx];
                }
            }
            if tot < -1e-13 {
                return Err(FrtbCtpImaBnbError::ImaError(
                    BaselFrtbImaError::InvalidParameter(format!(
                        "portfolio NMRF bucket '{}' stressed ES ({tot}) is negative on desk mask {mask:#x}",
                        opt.bucket_id
                    )),
                ));
            }
        }
    }

    // Precompile desk mask SA / DRC_IMA / x_amber statistics.
    let mut desk_mask_stats = Vec::with_capacity(axes.desk_ima_masks.len());
    for &mask in &axes.desk_ima_masks {
        let mut sa_green_base = 0.0_f64;
        let mut sa_amber_base = 0.0_f64;
        let mut drc_ima_base = 0.0_f64;
        let mut sa_fallback_base = 0.0_f64;
        for (d_idx, desk) in spec.desks.iter().enumerate() {
            if ((mask >> d_idx) & 1) == 1 {
                drc_ima_base += desk.drc_ima_contribution;
                match desk.plat_zone {
                    PlatZone::Green => sa_green_base += desk.standalone_sa_capital,
                    PlatZone::Amber => sa_amber_base += desk.standalone_sa_capital,
                    PlatZone::Red | PlatZone::BacktestDisqualified => {
                        sa_fallback_base += desk.standalone_sa_capital;
                    }
                }
            } else {
                sa_fallback_base += desk.standalone_sa_capital;
            }
        }
        let sa_elig_base = sa_green_base + sa_amber_base;
        let x_amber = if sa_amber_base > 0.0 && sa_elig_base > IMA_DENOMINATOR_FLOOR {
            sa_amber_base / sa_elig_base
        } else {
            0.0
        };
        desk_mask_stats.push(PrecompiledDeskMaskStats {
            mask,
            sa_green_base,
            sa_amber_base,
            sa_elig_base,
            x_amber,
            drc_ima_base,
            sa_fallback_base,
            drc_plus_sa_fallback_base: drc_ima_base + sa_fallback_base,
        });
    }

    // Precompile NMRF subscription vendor costs.
    let mut nmrf_vendor_costs = Vec::with_capacity(axes.nmrf_subscription_masks.len());
    let mut nmrf_vendor_cost_ivs = Vec::with_capacity(axes.nmrf_subscription_masks.len());
    for &u_mask in &axes.nmrf_subscription_masks {
        let mut v_cost = 0.0_f64;
        let mut v_iv = Iv::point(0.0);
        for (b_idx, opt) in spec.nmrf_options.iter().enumerate() {
            if ((u_mask >> b_idx) & 1) == 1 {
                v_cost += opt.vendor_subscription_cost;
                v_iv = v_iv.add(Iv::point(opt.vendor_subscription_cost));
            }
        }
        if !v_cost.is_finite() || matches!(v_iv, Iv::Uncertified) {
            return non_finite_err("NMRF vendor subscription cost overflow");
        }
        nmrf_vendor_costs.push(v_cost);
        nmrf_vendor_cost_ivs.push(v_iv);
    }

    // Precompile 90-block per-desk base scenario losses and normalized NMRF migrated profiles.
    let desk_block_losses: [[[Vec<Vec<f64>>; 3]; 5]; 6] = std::array::from_fn(|c| {
        let scope = ImaScope::ALL[c];
        std::array::from_fn(|j| {
            std::array::from_fn(|p| {
                let s_len = spec.risk_class_blocks[0][j][p].len();
                let mut by_desk = vec![vec![0.0_f64; s_len]; d_count];
                for (d_idx, desk) in spec.desks.iter().enumerate() {
                    if !desk.plat_zone.is_ima_eligible() {
                        continue;
                    }
                    match scope {
                        ImaScope::All => {
                            for rc_blocks in &spec.risk_class_blocks {
                                let mat = &rc_blocks[j][p];
                                for (dst, row) in by_desk[d_idx].iter_mut().zip(mat) {
                                    let mut sum_t = 0.0_f64;
                                    for &m in &desk.trade_indices {
                                        sum_t += row[m];
                                    }
                                    *dst += sum_t;
                                }
                            }
                        }
                        ImaScope::RiskClass(rc_enum) => {
                            let mat = &spec.risk_class_blocks[rc_enum.index()][j][p];
                            for (dst, row) in by_desk[d_idx].iter_mut().zip(mat) {
                                let mut sum_t = 0.0_f64;
                                for &m in &desk.trade_indices {
                                    sum_t += row[m];
                                }
                                *dst = sum_t;
                            }
                        }
                    }
                }
                by_desk
            })
        })
    });

    let mut nmrf_migrated_profiles: [[Vec<Vec<f64>>; 3]; 5] =
        std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
    for j in 0..5 {
        for p in 0..3 {
            let s_len = spec.risk_class_blocks[0][j][p].len();
            let mut by_b = Vec::with_capacity(b_count);
            for b_idx in 0..b_count {
                by_b.push(build_normalized_migrated_profile(s_len, b_idx, p)?);
            }
            nmrf_migrated_profiles[j][p] = by_b;
        }
    }

    // Validate QCCP if QCCP route is present.
    let mut qccp_groups = Vec::new();
    let mut qccp_ccp_prefunded = 0.0_f64;
    if has_qccp_route {
        let _ = try_compute_qccp(&spec.qccp).map_err(|e| {
            map_qccp_err(
                "invalid QCCP",
                super::qccp_clearing_frtb_bnb::map_xva_prepare_err("QCCP", e),
            )
        })?;
        let mut funds = BTreeMap::new();
        for df in &spec.qccp.default_funds {
            qccp_ccp_prefunded = df.ccp_own_prefunded;
            funds.insert(df.member_id.clone(), df.member_prefunded);
        }
        let mut by_member: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (idx, acct) in spec.qccp.accounts.iter().enumerate() {
            by_member
                .entry(acct.member_id.clone())
                .or_default()
                .push(idx);
        }
        for (m_id, idxs) in by_member {
            qccp_groups.push(PreparedMemberGroup {
                member_prefunded: funds[&m_id],
                account_indices: idxs,
            });
        }
    }

    // Precompile quote sensitivity weights and per-quote-hedge interval pullbacks.
    let inv_q = 1.0 / (Q as f64);
    let ctp_quote_diag_weights: Vec<f64> = (0..Q)
        .map(|k| 1.2e-6 * (1.0 + 0.15 * ((k % 5) as f64)))
        .collect();
    let ctp_quote_lin_weights: Vec<f64> =
        (0..Q).map(|k| (1.0 + 0.10 * (k as f64)) * inv_q).collect();
    let ima_quote_diag_weights: Vec<f64> = (0..Q)
        .map(|k| 0.9e-6 * (1.0 + 0.20 * (((k + 2) % 5) as f64)))
        .collect();
    let ima_quote_lin_weights: Vec<f64> = (0..Q)
        .map(|k| (1.0 + 0.12 * ((Q - 1 - k) as f64)) * inv_q)
        .collect();

    let mut u_per_hedge = Vec::with_capacity(axes.quote_hedges.len());
    let mut psi_ctp_per_hedge = Vec::with_capacity(axes.quote_hedges.len());
    let mut psi_ima_per_hedge = Vec::with_capacity(axes.quote_hedges.len());
    let mut hedge_quad_per_hedge = Vec::with_capacity(axes.quote_hedges.len());

    for hedge in &axes.quote_hedges {
        let mut u_row = Vec::with_capacity(Q);
        let mut quad_iv = Iv::point(0.0);
        let mut ctp_diag_iv = Iv::point(0.0);
        let mut ctp_lin_iv = Iv::point(0.0);
        let mut ima_diag_iv = Iv::point(0.0);
        let mut ima_lin_iv = Iv::point(0.0);

        for (k, &hk) in hedge.iter().enumerate() {
            let quote = &spec.context.quotes[k];
            let shifted_scalar = quote.raw_value + hk;
            let u_scalar = shifted_scalar / quote.unit;
            if !u_scalar.is_finite() {
                return non_finite_err("quote pullback overflow");
            }
            let u_iv = Iv::point(quote.raw_value)
                .add(Iv::point(hk))
                .div(Iv::point(quote.unit));
            let u_sq = u_iv.square();
            quad_iv = quad_iv.add(u_sq.mul(Iv::point(1.0e-6)));
            ctp_diag_iv = ctp_diag_iv.add(u_sq.mul(Iv::point(ctp_quote_diag_weights[k])));
            ctp_lin_iv = ctp_lin_iv.add(u_iv.mul(Iv::point(ctp_quote_lin_weights[k])));
            ima_diag_iv = ima_diag_iv.add(u_sq.mul(Iv::point(ima_quote_diag_weights[k])));
            ima_lin_iv = ima_lin_iv.add(u_iv.mul(Iv::point(ima_quote_lin_weights[k])));
            u_row.push(u_iv);
        }

        let psi_ctp_iv = Iv::point(1.0)
            .add(ctp_diag_iv)
            .add(ctp_lin_iv.square().mul(Iv::point(1.5e-7)));
        let psi_ima_iv = Iv::point(1.0)
            .add(ima_diag_iv)
            .add(ima_lin_iv.square().mul(Iv::point(1.1e-7)));

        if matches!(psi_ctp_iv, Iv::Uncertified)
            || matches!(psi_ima_iv, Iv::Uncertified)
            || matches!(quad_iv, Iv::Uncertified)
        {
            return non_finite_err("quote factor interval overflow");
        }

        u_per_hedge.push(u_row);
        psi_ctp_per_hedge.push(psi_ctp_iv);
        psi_ima_per_hedge.push(psi_ima_iv);
        hedge_quad_per_hedge.push(quad_iv);
    }

    let topology_digest = compute_topology_digest(spec, &axes);
    let m_c = basel_backtesting_multiplier(spec.bank_wide_var_99_exceptions);

    Ok(PreparedFrtbCtpImaBnb {
        context: spec.context.clone(),
        ctp_drc: spec.ctp_drc.clone(),
        ctp_sbm: spec.ctp_sbm.clone(),
        ctp_hedges: spec.ctp_hedges.clone(),
        ctp_hedge_unit_costs: spec.ctp_hedge_unit_costs.clone(),
        num_trades: spec.num_trades,
        risk_class_blocks: spec.risk_class_blocks.clone(),
        desks: spec.desks.clone(),
        nmrf_options: spec.nmrf_options.clone(),
        bank_wide_var_99_exceptions: spec.bank_wide_var_99_exceptions,
        prior_59_days_imcc_ses: spec.prior_59_days_imcc_ses.clone(),
        prior_59_sums,
        m_c,
        qccp: spec.qccp.clone(),
        axes,
        capital_cap: spec.capital_cap,
        cardinality,
        topology_digest,
        eligible_desk_mask,
        total_all_desks_sa,
        ctp_raw_drc_sbm,
        ctp_hedge_costs,
        ctp_hedge_cost_ivs,
        desk_mask_stats,
        nmrf_kinds,
        nmrf_vendor_costs,
        nmrf_vendor_cost_ivs,
        desk_nmrf_sums,
        desk_block_losses,
        nmrf_migrated_profiles,
        ctp_quote_diag_weights,
        ctp_quote_lin_weights,
        ima_quote_diag_weights,
        ima_quote_lin_weights,
        u_per_hedge,
        psi_ctp_per_hedge,
        psi_ima_per_hedge,
        hedge_quad_per_hedge,
        qccp_groups,
        qccp_ccp_prefunded,
    })
}

// ============================================================================
// Canonical Grid Rank Encoding & Decoding
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct GridIndices {
    r: usize,
    c: usize,
    d: usize,
    n: usize,
    h: usize,
    a: usize,
    f: usize,
}

#[inline]
fn encode_grid_indices<const Q: usize>(p: &PreparedFrtbCtpImaBnb<Q>, idx: GridIndices) -> usize {
    let nc = p.axes.ctp_hedge_lots.len();
    let nd = p.axes.desk_ima_masks.len();
    let nn = p.axes.nmrf_subscription_masks.len();
    let nh = p.axes.quote_hedges.len();
    let na = p.axes.client_account_routes.len();
    let nf = p.axes.default_fund_routes.len();
    (((((idx.r * nc + idx.c) * nd + idx.d) * nn + idx.n) * nh + idx.h) * na + idx.a) * nf + idx.f
}

#[inline]
fn decode_grid_indices<const Q: usize>(p: &PreparedFrtbCtpImaBnb<Q>, rank: usize) -> GridIndices {
    let nf = p.axes.default_fund_routes.len();
    let na = p.axes.client_account_routes.len();
    let nh = p.axes.quote_hedges.len();
    let nn = p.axes.nmrf_subscription_masks.len();
    let nd = p.axes.desk_ima_masks.len();
    let nc = p.axes.ctp_hedge_lots.len();

    let mut rem = rank;
    let f = rem % nf;
    rem /= nf;
    let a = rem % na;
    rem /= na;
    let h = rem % nh;
    rem /= nh;
    let n = rem % nn;
    rem /= nn;
    let d = rem % nd;
    rem /= nd;
    let c = rem % nc;
    rem /= nc;
    let r = rem;
    GridIndices {
        r,
        c,
        d,
        n,
        h,
        a,
        f,
    }
}

fn build_decision<const Q: usize>(
    p: &PreparedFrtbCtpImaBnb<Q>,
    idx: GridIndices,
    rank: usize,
) -> FrtbCtpImaDecision {
    FrtbCtpImaDecision {
        route: p.axes.routes[idx.r],
        ctp_hedge_index: idx.c,
        ctp_hedge_lots: p.axes.ctp_hedge_lots[idx.c].clone(),
        desk_ima_mask: p.axes.desk_ima_masks[idx.d],
        nmrf_subscription_mask: p.axes.nmrf_subscription_masks[idx.n],
        quote_hedge_coordinates: p.axes.quote_hedges[idx.h].clone(),
        client_account_route: p.axes.client_account_routes[idx.a],
        default_fund_route: p.axes.default_fund_routes[idx.f],
        rank,
    }
}

#[inline]
fn rank_tie_cmp(a_obj: f64, a_rank: usize, b_obj: f64, b_rank: usize) -> Ordering {
    canon_f64_cmp(a_obj, b_obj).then_with(|| a_rank.cmp(&b_rank))
}

// ============================================================================
// Shared Generic `T: Real` Leaf & Winner Evaluators (Stack-Safe Boxed Frames)
// ============================================================================

struct QuoteFactors<T: Real> {
    u: Vec<T>,
    psi_ctp: T,
    psi_ima: T,
    hedge_quad: T,
}

#[inline(never)]
fn build_quote_factors_boxed<T: Real, const Q: usize>(
    p: &PreparedFrtbCtpImaBnb<Q>,
    quote_hedge: &[f64],
    seed_quote: impl Fn(f64, usize) -> T,
) -> Result<Box<QuoteFactors<T>>, FrtbCtpImaBnbError> {
    let mut u = Vec::with_capacity(Q);
    let mut hedge_quad = Box::new(T::zero());
    let mut ctp_diag = Box::new(T::zero());
    let mut ctp_lin = Box::new(T::zero());
    let mut ima_diag = Box::new(T::zero());
    let mut ima_lin = Box::new(T::zero());

    for (k, (&hk, quote)) in quote_hedge.iter().zip(p.context.quotes.iter()).enumerate() {
        let qk = seed_quote(quote.raw_value, k);
        let shifted = qk + T::from_f64(hk);
        let uk = div_by_unit(shifted, quote.unit);
        if !uk.all_lanes_finite() {
            return non_finite_err("quote pullback overflow in leaf evaluation");
        }
        let u_sq = uk * uk;
        *hedge_quad += u_sq * 1.0e-6;
        *ctp_diag += u_sq * p.ctp_quote_diag_weights[k];
        *ctp_lin += uk * p.ctp_quote_lin_weights[k];
        *ima_diag += u_sq * p.ima_quote_diag_weights[k];
        *ima_lin += uk * p.ima_quote_lin_weights[k];
        u.push(uk);
    }

    let psi_ctp = T::one() + *ctp_diag + (*ctp_lin * *ctp_lin) * 1.5e-7;
    let psi_ima = T::one() + *ima_diag + (*ima_lin * *ima_lin) * 1.1e-7;
    if !psi_ctp.all_lanes_finite() || !psi_ima.all_lanes_finite() || !hedge_quad.all_lanes_finite()
    {
        return non_finite_err("non-finite quote scaling factor");
    }

    Ok(Box::new(QuoteFactors {
        u,
        psi_ctp,
        psi_ima,
        hedge_quad: *hedge_quad,
    }))
}

/// Evaluates base `IMCC` (`psi_ima == 1.0`) for `(desk_ima_mask, nmrf_subscription_mask)`.
fn eval_imcc_base_for_masks<const Q: usize>(
    p: &PreparedFrtbCtpImaBnb<Q>,
    desk_mask: u32,
    nmrf_mask: u32,
) -> Result<f64, FrtbCtpImaBnbError> {
    if desk_mask == 0 {
        return Ok(0.0);
    }
    let scenarios = Ima90BlockScenarioSet::from_fn(|scope, horizon, period| {
        let c = scope.index();
        let j = horizon.index();
        let pr = period.index();
        let s_len = p.risk_class_blocks[0][j][pr].len();
        let mut losses = vec![0.0_f64; s_len];
        for (d_idx, desk_losses) in p.desk_block_losses[c][j][pr].iter().enumerate() {
            if ((desk_mask >> d_idx) & 1) == 1 {
                for (dst, &src) in losses.iter_mut().zip(desk_losses) {
                    *dst += src;
                }
            }
        }
        if nmrf_mask != 0 {
            for (b_idx, opt) in p.nmrf_options.iter().enumerate() {
                if ((nmrf_mask >> b_idx) & 1) == 0 || opt.modellable_imcc_impact_scale == 0.0 {
                    continue;
                }
                let rc_target = p.nmrf_kinds[b_idx].target_risk_class();
                let matches_scope = match scope {
                    ImaScope::All => true,
                    ImaScope::RiskClass(rc) => rc == rc_target,
                };
                if !matches_scope {
                    continue;
                }
                let mut active_exposure = 0.0_f64;
                for (d_idx, row) in p.desk_nmrf_sums.iter().enumerate() {
                    if ((desk_mask >> d_idx) & 1) == 1 {
                        active_exposure += row[b_idx];
                    }
                }
                if active_exposure == 0.0 {
                    continue;
                }
                let amp = opt.modellable_imcc_impact_scale * active_exposure;
                let profile = &p.nmrf_migrated_profiles[j][pr][b_idx];
                for (dst, &phi) in losses.iter_mut().zip(profile) {
                    *dst += amp * phi;
                }
            }
        }
        losses
    });
    Ok(
        compute_imcc_90_blocks(&scenarios, DEFAULT_IMA_CONFIDENCE, DEFAULT_RHO_IMCC, false)?
            .imcc_total,
    )
}

#[derive(Clone, Copy, Debug)]
struct ScalarLeafNumbers {
    objective: f64,
    total_regulatory_capital: f64,
    market_risk_capital: f64,
    ctp_drc_capital: f64,
    ctp_sbm_capital: f64,
    ima_acr_capital: f64,
    ima_c_a: f64,
    amber_plat_surcharge_h: f64,
    nmrf_ses_capital: f64,
    drc_ima_capital: f64,
    sa_fallback_capital: f64,
    execution_and_vendor_cost: f64,
    qccp_capital: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
struct ScalarLeafEnclosures {
    interval_proof: FrtbCtpImaBound,
    market_risk_enclosure: FrtbCtpImaBound,
    ctp_drc_enclosure: FrtbCtpImaBound,
    ctp_sbm_enclosure: FrtbCtpImaBound,
    ima_acr_enclosure: FrtbCtpImaBound,
    qccp_enclosure: Option<FrtbCtpImaBound>,
}

enum ScalarLeafOutcome {
    CapInfeasible { reg_cap_lo: f64 },
    Feasible(Box<(ScalarLeafNumbers, ScalarLeafEnclosures)>),
}

struct ImaGenericJets<T: Real> {
    ima_acr_capital: Box<T>,
    ima_c_a: Box<T>,
    amber_plat_surcharge_h: Box<T>,
    nmrf_ses_capital: Box<T>,
    drc_ima_capital: Box<T>,
    sa_fallback_capital: Box<T>,
}

#[inline(never)]
fn scale_real_boxed<T: Real>(a: &T, s: f64) -> Box<T> {
    Box::new(*a * s)
}

#[inline(never)]
fn add_real_boxed<T: Real>(a: &T, b: &T) -> Box<T> {
    Box::new(*a + *b)
}

#[inline(never)]
fn sub_real_boxed<T: Real>(a: &T, b: &T) -> Box<T> {
    Box::new(*a - *b)
}

#[inline(never)]
fn add_f64_div_boxed<T: Real>(a: &T, add_c: f64, div_c: f64) -> Box<T> {
    Box::new((*a + T::from_f64(add_c)) / div_c)
}

#[inline(never)]
fn eval_nmrf_ses_boxed<T: Real>(buckets: &[NmrfStressBucket<T>]) -> Box<T> {
    Box::new(compute_nmrf_ses_report(buckets, DEFAULT_RHO_SES).total_ses)
}

#[inline(never)]
fn eval_ima_jets_boxed<T: Real, const Q: usize>(
    p: &PreparedFrtbCtpImaBnb<Q>,
    d_idx: usize,
    nmrf_mask: u32,
    imcc_base: f64,
    psi_ima: &T,
) -> Result<ImaGenericJets<T>, FrtbCtpImaBnbError> {
    let stats = p.desk_mask_stats[d_idx];
    if stats.mask == 0 {
        let sa_fb = scale_real_boxed(psi_ima, stats.sa_fallback_base);
        if !sa_fb.all_lanes_finite() {
            return non_finite_err("non-finite SA fallback jet");
        }
        let sa_acr = Box::new(*sa_fb);
        return Ok(ImaGenericJets {
            ima_acr_capital: sa_acr,
            ima_c_a: Box::new(T::zero()),
            amber_plat_surcharge_h: Box::new(T::zero()),
            nmrf_ses_capital: Box::new(T::zero()),
            drc_ima_capital: Box::new(T::zero()),
            sa_fallback_capital: sa_fb,
        });
    }

    let mut nmrf_buckets: Vec<NmrfStressBucket<T>> = Vec::with_capacity(p.nmrf_options.len());
    for (b_idx, &kind) in p.nmrf_kinds.iter().enumerate() {
        if ((nmrf_mask >> b_idx) & 1) == 1 {
            continue;
        }
        let mut tot = 0.0_f64;
        for (desk_i, row) in p.desk_nmrf_sums.iter().enumerate() {
            if ((stats.mask >> desk_i) & 1) == 1 {
                tot += row[b_idx];
            }
        }
        let val = scale_real_boxed(psi_ima, tot.max(0.0));
        nmrf_buckets.push(match kind {
            NmrfBucketKind::IdiosyncraticCsr => NmrfStressBucket::IdiosyncraticCsr(*val),
            NmrfBucketKind::IdiosyncraticEquity => NmrfStressBucket::IdiosyncraticEquity(*val),
            NmrfBucketKind::NonIdiosyncratic => NmrfStressBucket::NonIdiosyncratic(*val),
        });
    }

    let nmrf_ses_capital = eval_nmrf_ses_boxed::<T>(&nmrf_buckets);
    drop(nmrf_buckets);
    let imcc_current = scale_real_boxed::<T>(psi_ima, imcc_base);
    let current_branch = add_real_boxed::<T>(imcc_current.as_ref(), nmrf_ses_capital.as_ref());

    let rolling_branch = match p.prior_59_sums {
        None => {
            let mc_i = scale_real_boxed::<T>(imcc_current.as_ref(), p.m_c);
            add_real_boxed::<T>(mc_i.as_ref(), nmrf_ses_capital.as_ref())
        }
        Some((sum_i, sum_s)) => {
            let avg_i = add_f64_div_boxed::<T>(imcc_current.as_ref(), sum_i, 60.0);
            let avg_s = add_f64_div_boxed::<T>(nmrf_ses_capital.as_ref(), sum_s, 60.0);
            let mc_i = scale_real_boxed::<T>(avg_i.as_ref(), p.m_c);
            add_real_boxed::<T>(mc_i.as_ref(), avg_s.as_ref())
        }
    };

    let ima_c_a = if rolling_branch.val() > current_branch.val() {
        rolling_branch
    } else {
        current_branch
    };

    let sa_elig = scale_real_boxed::<T>(psi_ima, stats.sa_elig_base);
    let amber_plat_surcharge_h = if stats.x_amber > 0.0 && sa_elig.val() > ima_c_a.val() {
        let gap = sub_real_boxed::<T>(sa_elig.as_ref(), ima_c_a.as_ref());
        scale_real_boxed::<T>(gap.as_ref(), 0.5 * stats.x_amber)
    } else {
        Box::new(T::zero())
    };

    let drc_ima_capital = scale_real_boxed::<T>(psi_ima, stats.drc_ima_base);
    let sa_fallback_capital = scale_real_boxed::<T>(psi_ima, stats.sa_fallback_base);
    let acc1 = add_real_boxed::<T>(ima_c_a.as_ref(), amber_plat_surcharge_h.as_ref());
    let acc2 = add_real_boxed::<T>(acc1.as_ref(), drc_ima_capital.as_ref());
    let ima_acr_capital = add_real_boxed::<T>(acc2.as_ref(), sa_fallback_capital.as_ref());

    if !ima_acr_capital.all_lanes_finite()
        || !ima_c_a.all_lanes_finite()
        || !amber_plat_surcharge_h.all_lanes_finite()
        || !nmrf_ses_capital.all_lanes_finite()
        || !drc_ima_capital.all_lanes_finite()
        || !sa_fallback_capital.all_lanes_finite()
    {
        return non_finite_err("non-finite FRTB-IMA ACR jet");
    }

    Ok(ImaGenericJets {
        ima_acr_capital,
        ima_c_a,
        amber_plat_surcharge_h,
        nmrf_ses_capital,
        drc_ima_capital,
        sa_fallback_capital,
    })
}

#[inline(never)]
fn build_qccp_spec_for_leaf<T: Real, const Q: usize>(
    p: &PreparedFrtbCtpImaBnb<Q>,
    route: QccpClearingFrtbRoute,
    client_account_route: Option<usize>,
    default_fund_route: usize,
    u: &[T],
) -> Option<QccpSpec<T>> {
    if route != QccpClearingFrtbRoute::Qccp {
        return None;
    }
    let df_scale = default_fund_scale(default_fund_route);
    let accounts = p
        .qccp
        .accounts
        .iter()
        .enumerate()
        .map(|(a_idx, a)| {
            let w = account_route_weight(a_idx, client_account_route);
            let uk = u[a_idx % Q];
            let ead = T::from_f64(a.ead * w) * (T::one() + (uk * uk) * 1.0e-8);
            QccpAccountEad {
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
        .map(|df| QccpDefaultFund {
            member_id: df.member_id.clone(),
            member_prefunded: T::from_f64(df.member_prefunded * df_scale),
            ccp_own_prefunded: T::from_f64(df.ccp_own_prefunded),
        })
        .collect();
    Some(QccpSpec {
        profile: p.qccp.profile,
        accounts,
        default_funds,
        non_qccp_cap: p.qccp.non_qccp_cap.map(T::from_f64),
    })
}

type QccpLeafEval<T> = (Option<Box<QccpReport<T>>>, QccpClearingFrtbCapStatus);

#[inline(never)]
fn eval_qccp_leaf_boxed<T: Real, const Q: usize>(
    p: &PreparedFrtbCtpImaBnb<Q>,
    route: QccpClearingFrtbRoute,
    client_account_route: Option<usize>,
    default_fund_route: usize,
    u: &[T],
) -> Result<QccpLeafEval<T>, FrtbCtpImaBnbError> {
    let Some(q_spec) =
        build_qccp_spec_for_leaf(p, route, client_account_route, default_fund_route, u)
    else {
        return Ok((None, QccpClearingFrtbCapStatus::NotApplicable));
    };
    let rep = try_compute_qccp(&q_spec).map(Box::new).map_err(|e| {
        map_qccp_err(
            "QCCP leaf",
            super::qccp_clearing_frtb_bnb::map_xva_leaf_err(e),
        )
    })?;
    let cap_status = if rep.cap_applied {
        QccpClearingFrtbCapStatus::CapApplied
    } else {
        QccpClearingFrtbCapStatus::NotCapped
    };
    Ok((Some(rep), cap_status))
}

fn check_leaf_scalar<const Q: usize>(
    p: &PreparedFrtbCtpImaBnb<Q>,
    idx: GridIndices,
    imcc_cache: &mut BTreeMap<(usize, usize), f64>,
) -> Result<ScalarLeafOutcome, FrtbCtpImaBnbError> {
    let qf = build_quote_factors_boxed::<f64, Q>(p, &p.axes.quote_hedges[idx.h], |raw, _| raw)?;
    let (raw_drc, raw_sbm) = p.ctp_raw_drc_sbm[idx.c];
    let ctp_drc_capital = qf.psi_ctp * raw_drc;
    let ctp_sbm_capital = qf.psi_ctp * raw_sbm;

    let imcc_base = if let Some(&cached) = imcc_cache.get(&(idx.d, idx.n)) {
        cached
    } else {
        let val = eval_imcc_base_for_masks(
            p,
            p.axes.desk_ima_masks[idx.d],
            p.axes.nmrf_subscription_masks[idx.n],
        )?;
        imcc_cache.insert((idx.d, idx.n), val);
        val
    };

    let ima_jets = eval_ima_jets_boxed::<f64, Q>(
        p,
        idx.d,
        p.axes.nmrf_subscription_masks[idx.n],
        imcc_base,
        &qf.psi_ima,
    )?;

    let (qccp_rep, _cap_status) = eval_qccp_leaf_boxed::<f64, Q>(
        p,
        p.axes.routes[idx.r],
        p.axes.client_account_routes[idx.a],
        p.axes.default_fund_routes[idx.f],
        &qf.u,
    )?;
    let qccp_capital = qccp_rep.as_ref().map(|r| r.total_k_cm);

    let market_risk_capital = ctp_drc_capital + ctp_sbm_capital + *ima_jets.ima_acr_capital;
    let total_regulatory_capital = market_risk_capital + qccp_capital.unwrap_or(0.0);

    if let Some(cap) = p.capital_cap {
        let reg_bound = outward_bound(total_regulatory_capital)?;
        if reg_bound.lo() > cap {
            return Ok(ScalarLeafOutcome::CapInfeasible {
                reg_cap_lo: reg_bound.lo(),
            });
        }
    }

    let fixed_cost = p.ctp_hedge_costs[idx.c] + p.nmrf_vendor_costs[idx.n];
    let execution_and_vendor_cost = qf.hedge_quad + fixed_cost;
    let objective = total_regulatory_capital + execution_and_vendor_cost;

    let enclosures = ScalarLeafEnclosures {
        interval_proof: outward_bound(objective)?,
        market_risk_enclosure: outward_bound(market_risk_capital)?,
        ctp_drc_enclosure: outward_bound(ctp_drc_capital)?,
        ctp_sbm_enclosure: outward_bound(ctp_sbm_capital)?,
        ima_acr_enclosure: outward_bound(*ima_jets.ima_acr_capital)?,
        qccp_enclosure: qccp_capital.map(outward_bound).transpose()?,
    };

    Ok(ScalarLeafOutcome::Feasible(Box::new((
        ScalarLeafNumbers {
            objective,
            total_regulatory_capital,
            market_risk_capital,
            ctp_drc_capital,
            ctp_sbm_capital,
            ima_acr_capital: *ima_jets.ima_acr_capital,
            ima_c_a: *ima_jets.ima_c_a,
            amber_plat_surcharge_h: *ima_jets.amber_plat_surcharge_h,
            nmrf_ses_capital: *ima_jets.nmrf_ses_capital,
            drc_ima_capital: *ima_jets.drc_ima_capital,
            sa_fallback_capital: *ima_jets.sa_fallback_capital,
            execution_and_vendor_cost,
            qccp_capital,
        },
        enclosures,
    ))))
}

#[inline(never)]
fn const_dual2_boxed<const Q: usize>(val: f64) -> Box<Dual2<Q>> {
    Box::new(Dual2::from_value(val))
}

#[inline(never)]
fn scale_dual2_boxed<const Q: usize>(psi: &Dual2<Q>, factor: f64) -> Box<Dual2<Q>> {
    let mut out = Box::new(*psi * factor);
    symmetrize_jet(&mut out);
    out
}

#[inline(never)]
fn lift_ctp_drc_pos_boxed<const Q: usize>(
    pos: FrtbCtpPositionReport<f64>,
    psi_ctp: &Dual2<Q>,
) -> Box<FrtbCtpPositionReport<Dual2<Q>>> {
    let fw = const_dual2_boxed::<Q>(pos.drc_fractional_weight);
    let gross = scale_dual2_boxed(psi_ctp, pos.gross_maturity_scaled_jtd);
    let net = scale_dual2_boxed(psi_ctp, pos.net_maturity_scaled_jtd);
    Box::new(FrtbCtpPositionReport {
        position_id: pos.position_id,
        bucket_id: pos.bucket_id,
        pool_id: pos.pool_id,
        is_long: pos.is_long,
        maturity_weight: pos.maturity_weight,
        drc_fractional_weight: *fw,
        gross_maturity_scaled_jtd: *gross,
        net_maturity_scaled_jtd: *net,
    })
}

#[inline(never)]
fn lift_ctp_drc_bucket_boxed<const Q: usize>(
    b: FrtbCtpBucketReport<f64>,
    psi_ctp: &Dual2<Q>,
) -> Box<FrtbCtpBucketReport<Dual2<Q>>> {
    let sl = scale_dual2_boxed(psi_ctp, b.sum_long_jtd);
    let ss = scale_dual2_boxed(psi_ctp, b.sum_abs_short_jtd);
    let wl = scale_dual2_boxed(psi_ctp, b.weighted_long_jtd);
    let ws = scale_dual2_boxed(psi_ctp, b.weighted_short_jtd);
    let rn = scale_dual2_boxed(psi_ctp, b.raw_weighted_net);
    let db = scale_dual2_boxed(psi_ctp, b.drc_b);
    Box::new(FrtbCtpBucketReport {
        bucket_id: b.bucket_id,
        sum_long_jtd: *sl,
        sum_abs_short_jtd: *ss,
        weighted_long_jtd: *wl,
        weighted_short_jtd: *ws,
        raw_weighted_net: *rn,
        drc_b: *db,
    })
}

#[inline(never)]
fn lift_ctp_drc_report_boxed<const Q: usize>(
    raw_drc: FrtbCtpDrcReport<f64>,
    psi_ctp: &Dual2<Q>,
) -> Box<FrtbCtpDrcReport<Dual2<Q>>> {
    let positions = raw_drc
        .positions
        .into_iter()
        .map(|pos| *lift_ctp_drc_pos_boxed(pos, psi_ctp))
        .collect();
    let buckets = raw_drc
        .buckets
        .into_iter()
        .map(|b| *lift_ctp_drc_bucket_boxed(b, psi_ctp))
        .collect();
    let hbr = const_dual2_boxed::<Q>(raw_drc.portfolio_hbr);
    let tl = scale_dual2_boxed(psi_ctp, raw_drc.total_long_jtd);
    let ts = scale_dual2_boxed(psi_ctp, raw_drc.total_abs_short_jtd);
    let td = scale_dual2_boxed(psi_ctp, raw_drc.total_drc);
    let tr = scale_dual2_boxed(psi_ctp, raw_drc.total_rwa);
    Box::new(FrtbCtpDrcReport {
        positions,
        buckets,
        portfolio_hbr: *hbr,
        total_long_jtd: *tl,
        total_abs_short_jtd: *ts,
        total_drc: *td,
        total_rwa: *tr,
    })
}

#[inline(never)]
fn lift_sbm_scenario_boxed<const Q: usize>(
    sc: FrtbSecSbmScenarioBreakdown<f64>,
    psi_ctp: &Dual2<Q>,
) -> Box<FrtbSecSbmScenarioBreakdown<Dual2<Q>>> {
    let d = scale_dual2_boxed(psi_ctp, sc.delta);
    let v = scale_dual2_boxed(psi_ctp, sc.vega);
    let c = scale_dual2_boxed(psi_ctp, sc.curvature);
    let t = scale_dual2_boxed(psi_ctp, sc.total);
    Box::new(FrtbSecSbmScenarioBreakdown {
        delta: *d,
        vega: *v,
        curvature: *c,
        total: *t,
    })
}

#[inline(never)]
fn lift_ctp_sbm_report_boxed<const Q: usize>(
    raw_sbm: FrtbSecSbmReport<f64>,
    psi_ctp: &Dual2<Q>,
) -> Box<FrtbSecSbmReport<Dual2<Q>>> {
    let low = lift_sbm_scenario_boxed(raw_sbm.low, psi_ctp);
    let medium = lift_sbm_scenario_boxed(raw_sbm.medium, psi_ctp);
    let high = lift_sbm_scenario_boxed(raw_sbm.high, psi_ctp);
    let charge = scale_dual2_boxed(psi_ctp, raw_sbm.charge);
    let rwa = scale_dual2_boxed(psi_ctp, raw_sbm.rwa);
    Box::new(FrtbSecSbmReport {
        risk_class: raw_sbm.risk_class,
        low: *low,
        medium: *medium,
        high: *high,
        charge: *charge,
        rwa: *rwa,
    })
}

type CtpDualReports<const Q: usize> = (
    Box<FrtbCtpDrcReport<Dual2<Q>>>,
    Box<FrtbSecSbmReport<Dual2<Q>>>,
);

#[inline(never)]
fn eval_ctp_dual_reports_boxed<const Q: usize>(
    p: &PreparedFrtbCtpImaBnb<Q>,
    c_idx: usize,
    psi_ctp: &Dual2<Q>,
) -> Result<CtpDualReports<Q>, FrtbCtpImaBnbError> {
    let (raw_drc, raw_sbm) = evaluate_ctp_drc_and_sbm_at_lots(
        &p.ctp_drc,
        &p.ctp_sbm,
        &p.ctp_hedges,
        &p.axes.ctp_hedge_lots[c_idx],
    )?;
    let scaled_drc = lift_ctp_drc_report_boxed(raw_drc, psi_ctp);
    let scaled_sbm = lift_ctp_sbm_report_boxed(raw_sbm, psi_ctp);
    Ok((scaled_drc, scaled_sbm))
}

type ImaAttributionPair = (
    Box<ImaDagAttributionReport>,
    Vec<FrtbImaDeskEulerAttribution>,
);

#[inline(never)]
fn compute_ima_dag_attribution_boxed<const Q: usize>(
    p: &PreparedFrtbCtpImaBnb<Q>,
    desk_mask: u32,
    nmrf_mask: u32,
    psi_ima_val: f64,
) -> Result<ImaAttributionPair, FrtbCtpImaBnbError> {
    let mut active_trade = vec![false; p.num_trades];
    let mut desk_classifications = Vec::with_capacity(p.desks.len());
    let mut trade_desk_sa = vec![vec![0.0_f64; p.desks.len()]; p.num_trades];
    let mut trade_drc_ima = vec![0.0_f64; p.num_trades];

    for (d_idx, desk) in p.desks.iter().enumerate() {
        let elected_ima = ((desk_mask >> d_idx) & 1) == 1;
        let effective_zone = if elected_ima {
            desk.plat_zone
        } else {
            PlatZone::Red
        };
        desk_classifications.push(ImaDeskClassification {
            desk_id: desk.desk_id.clone(),
            zone: effective_zone,
        });
        let inv_count = 1.0 / (desk.trade_indices.len() as f64);
        let sa_per_trade = desk.standalone_sa_capital * inv_count;
        let drc_per_trade = if elected_ima {
            desk.drc_ima_contribution * inv_count
        } else {
            0.0
        };
        for &m in &desk.trade_indices {
            trade_desk_sa[m][d_idx] = sa_per_trade;
            trade_drc_ima[m] = drc_per_trade;
            if elected_ima {
                active_trade[m] = true;
            }
        }
    }

    let risk_class_blocks: [[[Vec<Vec<f64>>; 3]; 5]; 5] = std::array::from_fn(|rc| {
        let rc_enum = ImaRiskClass::ALL[rc];
        std::array::from_fn(|j| {
            std::array::from_fn(|pr| {
                let src_mat = &p.risk_class_blocks[rc][j][pr];
                let s_len = src_mat.len();
                let mut mat = vec![vec![0.0_f64; p.num_trades]; s_len];
                for s in 0..s_len {
                    for m in 0..p.num_trades {
                        if active_trade[m] {
                            mat[s][m] = src_mat[s][m];
                        }
                    }
                }
                if nmrf_mask != 0 {
                    for (b_idx, opt) in p.nmrf_options.iter().enumerate() {
                        if ((nmrf_mask >> b_idx) & 1) == 0
                            || opt.modellable_imcc_impact_scale == 0.0
                            || p.nmrf_kinds[b_idx].target_risk_class() != rc_enum
                        {
                            continue;
                        }
                        let (_, slice) = nmrf_kind_and_slice(&opt.contribution);
                        let profile = &p.nmrf_migrated_profiles[j][pr][b_idx];
                        let scale = opt.modellable_imcc_impact_scale;
                        for (s, &phi) in profile.iter().enumerate() {
                            let sp = scale * phi;
                            for m in 0..p.num_trades {
                                if active_trade[m] && slice[m] != 0.0 {
                                    mat[s][m] += sp * slice[m];
                                }
                            }
                        }
                    }
                }
                mat
            })
        })
    });

    let mut nmrf_buckets = Vec::with_capacity(p.nmrf_options.len());
    for (b_idx, opt) in p.nmrf_options.iter().enumerate() {
        if ((nmrf_mask >> b_idx) & 1) == 1 {
            continue;
        }
        let (kind, slice) = nmrf_kind_and_slice(&opt.contribution);
        let filtered: Vec<f64> = (0..p.num_trades)
            .map(|m| if active_trade[m] { slice[m] } else { 0.0 })
            .collect();
        nmrf_buckets.push(match kind {
            NmrfBucketKind::IdiosyncraticCsr => TradeNmrfContribution::IdiosyncraticCsr(filtered),
            NmrfBucketKind::IdiosyncraticEquity => {
                TradeNmrfContribution::IdiosyncraticEquity(filtered)
            }
            NmrfBucketKind::NonIdiosyncratic => TradeNmrfContribution::NonIdiosyncratic(filtered),
        });
    }

    let rolling_history = match &p.prior_59_days_imcc_ses {
        None => ImaRollingHistoryMode::StationaryCurrentDay,
        Some(prior) => ImaRollingHistoryMode::FrozenPrior59Days(prior.clone()),
    };

    let book = ImaDagScenarioBook {
        num_trades: p.num_trades,
        trade_weights: Some(vec![psi_ima_val; p.num_trades]),
        risk_class_blocks,
        all_scope_blocks: None,
        nmrf_buckets,
        desks: desk_classifications,
        trade_desk_sa,
        trade_drc_ima,
        bank_wide_var_99_exceptions: p.bank_wide_var_99_exceptions,
        rolling_history,
        confidence: DEFAULT_IMA_CONFIDENCE,
        rho_imcc: DEFAULT_RHO_IMCC,
        rho_ses: DEFAULT_RHO_SES,
        enforce_75pct_gate: false,
    };

    let dag_report = Box::new(attribute_frtb_ima_acr_dag(&book)?);
    let mut desk_euler_attributions = Vec::with_capacity(p.desks.len());
    for (d_idx, desk) in p.desks.iter().enumerate() {
        let elected_ima = ((desk_mask >> d_idx) & 1) == 1;
        let mut desk_euler = 0.0_f64;
        for &m in &desk.trade_indices {
            desk_euler += dag_report.trade_acr_attributions[m];
        }
        desk_euler_attributions.push((
            desk.desk_id.clone(),
            desk.plat_zone,
            elected_ima,
            desk_euler,
        ));
    }

    Ok((dag_report, desk_euler_attributions))
}

#[inline(never)]
fn add_dual2_boxed<const Q: usize>(a: &Dual2<Q>, b: &Dual2<Q>) -> Box<Dual2<Q>> {
    let mut out = Box::new(*a + *b);
    symmetrize_jet(&mut out);
    out
}

#[inline(never)]
fn clone_dual2_boxed<const Q: usize>(a: &Dual2<Q>) -> Box<Dual2<Q>> {
    let mut out = Box::new(*a);
    symmetrize_jet(&mut out);
    out
}

struct BoxedWinner<const Q: usize> {
    decision: FrtbCtpImaDecision,
    objective: Box<Dual2<Q>>,
    total_regulatory_capital: Box<Dual2<Q>>,
    market_risk_capital: Box<Dual2<Q>>,
    ctp_drc_capital: Box<Dual2<Q>>,
    ctp_sbm_capital: Box<Dual2<Q>>,
    ima_jets: ImaGenericJets<Dual2<Q>>,
    execution_and_vendor_cost: Box<Dual2<Q>>,
    qccp_capital: Option<Box<Dual2<Q>>>,
    ctp_drc: Box<FrtbCtpDrcReport<Dual2<Q>>>,
    ctp_sbm: Box<FrtbSecSbmReport<Dual2<Q>>>,
    qccp: Option<Box<QccpReport<Dual2<Q>>>>,
    ima_dag_attribution: Box<ImaDagAttributionReport>,
    desk_euler_attributions: Vec<FrtbImaDeskEulerAttribution>,
    enclosures: ScalarLeafEnclosures,
    cap_status: QccpClearingFrtbCapStatus,
    financial_bits_equal: bool,
}

#[inline(never)]
fn unbox_winner<const Q: usize>(bw: BoxedWinner<Q>) -> FrtbCtpImaWinner<Q> {
    FrtbCtpImaWinner {
        decision: bw.decision,
        objective: *bw.objective,
        total_regulatory_capital: *bw.total_regulatory_capital,
        market_risk_capital: *bw.market_risk_capital,
        ctp_drc_capital: *bw.ctp_drc_capital,
        ctp_sbm_capital: *bw.ctp_sbm_capital,
        ima_acr_capital: *bw.ima_jets.ima_acr_capital,
        ima_c_a: *bw.ima_jets.ima_c_a,
        amber_plat_surcharge_h: *bw.ima_jets.amber_plat_surcharge_h,
        nmrf_ses_capital: *bw.ima_jets.nmrf_ses_capital,
        drc_ima_capital: *bw.ima_jets.drc_ima_capital,
        sa_fallback_capital: *bw.ima_jets.sa_fallback_capital,
        execution_and_vendor_cost: *bw.execution_and_vendor_cost,
        qccp_capital: bw.qccp_capital.map(|q| *q),
        ctp_drc: *bw.ctp_drc,
        ctp_sbm: *bw.ctp_sbm,
        qccp: bw.qccp.map(|q| *q),
        ima_dag_attribution: *bw.ima_dag_attribution,
        desk_euler_attributions: bw.desk_euler_attributions,
        interval_proof: bw.enclosures.interval_proof,
        market_risk_enclosure: bw.enclosures.market_risk_enclosure,
        ctp_drc_enclosure: bw.enclosures.ctp_drc_enclosure,
        ctp_sbm_enclosure: bw.enclosures.ctp_sbm_enclosure,
        ima_acr_enclosure: bw.enclosures.ima_acr_enclosure,
        qccp_enclosure: bw.enclosures.qccp_enclosure,
        cap_status: bw.cap_status,
        financial_bits_equal: bw.financial_bits_equal,
    }
}

#[inline(never)]
fn lift_scalar_to_dual_winner<const Q: usize>(
    p: &PreparedFrtbCtpImaBnb<Q>,
    idx: GridIndices,
    decision: FrtbCtpImaDecision,
    scalar: ScalarLeafNumbers,
    enclosures: ScalarLeafEnclosures,
    imcc_base: f64,
) -> Result<BoxedWinner<Q>, FrtbCtpImaBnbError> {
    let qf = build_quote_factors_boxed::<Dual2<Q>, Q>(
        p,
        &decision.quote_hedge_coordinates,
        Dual2::variable,
    )?;

    let (ctp_drc_box, ctp_sbm_box) = eval_ctp_dual_reports_boxed(p, idx.c, &qf.psi_ctp)?;
    let mut ima_jets = eval_ima_jets_boxed::<Dual2<Q>, Q>(
        p,
        idx.d,
        decision.nmrf_subscription_mask,
        imcc_base,
        &qf.psi_ima,
    )?;
    symmetrize_jet(&mut ima_jets.ima_acr_capital);
    symmetrize_jet(&mut ima_jets.ima_c_a);
    symmetrize_jet(&mut ima_jets.amber_plat_surcharge_h);
    symmetrize_jet(&mut ima_jets.nmrf_ses_capital);
    symmetrize_jet(&mut ima_jets.drc_ima_capital);
    symmetrize_jet(&mut ima_jets.sa_fallback_capital);

    let (mut qccp_box, cap_status) = eval_qccp_leaf_boxed::<Dual2<Q>, Q>(
        p,
        decision.route,
        decision.client_account_route,
        decision.default_fund_route,
        &qf.u,
    )?;
    if let Some(ref mut qr) = qccp_box {
        symmetrize_qccp_report(qr);
    }

    let ctp_drc_capital = clone_dual2_boxed(&ctp_drc_box.total_drc);
    let ctp_sbm_capital = clone_dual2_boxed(&ctp_sbm_box.charge);

    let ctp_sum = add_dual2_boxed(&ctp_drc_capital, &ctp_sbm_capital);
    let market_risk_capital = add_dual2_boxed(&ctp_sum, &ima_jets.ima_acr_capital);

    let qccp_capital = qccp_box
        .as_ref()
        .map(|qr| clone_dual2_boxed(&qr.total_k_cm));
    let total_regulatory_capital = match &qccp_capital {
        Some(qk) => add_dual2_boxed(&market_risk_capital, qk),
        None => clone_dual2_boxed(&market_risk_capital),
    };

    let fixed_cost = const_dual2_boxed::<Q>(p.ctp_hedge_costs[idx.c] + p.nmrf_vendor_costs[idx.n]);
    let execution_and_vendor_cost = add_dual2_boxed(&qf.hedge_quad, &fixed_cost);
    let objective = add_dual2_boxed(&total_regulatory_capital, &execution_and_vendor_cost);
    let psi_ima_val = qf.psi_ima.val;
    drop(qf);

    let (dag_box, desk_euler_attributions) = compute_ima_dag_attribution_boxed(
        p,
        decision.desk_ima_mask,
        decision.nmrf_subscription_mask,
        psi_ima_val,
    )?;

    let bits_equal = canonical_f64_bits(objective.val) == canonical_f64_bits(scalar.objective)
        && canonical_f64_bits(total_regulatory_capital.val)
            == canonical_f64_bits(scalar.total_regulatory_capital)
        && canonical_f64_bits(market_risk_capital.val)
            == canonical_f64_bits(scalar.market_risk_capital)
        && canonical_f64_bits(ctp_drc_capital.val) == canonical_f64_bits(scalar.ctp_drc_capital)
        && canonical_f64_bits(ctp_sbm_capital.val) == canonical_f64_bits(scalar.ctp_sbm_capital)
        && canonical_f64_bits(ima_jets.ima_acr_capital.val)
            == canonical_f64_bits(scalar.ima_acr_capital)
        && canonical_f64_bits(ima_jets.ima_c_a.val) == canonical_f64_bits(scalar.ima_c_a)
        && canonical_f64_bits(ima_jets.amber_plat_surcharge_h.val)
            == canonical_f64_bits(scalar.amber_plat_surcharge_h)
        && canonical_f64_bits(ima_jets.nmrf_ses_capital.val)
            == canonical_f64_bits(scalar.nmrf_ses_capital)
        && canonical_f64_bits(ima_jets.drc_ima_capital.val)
            == canonical_f64_bits(scalar.drc_ima_capital)
        && canonical_f64_bits(ima_jets.sa_fallback_capital.val)
            == canonical_f64_bits(scalar.sa_fallback_capital)
        && canonical_f64_bits(execution_and_vendor_cost.val)
            == canonical_f64_bits(scalar.execution_and_vendor_cost)
        && match (qccp_capital.as_ref(), scalar.qccp_capital) {
            (Some(dq), Some(sq)) => canonical_f64_bits(dq.val) == canonical_f64_bits(sq),
            (None, None) => true,
            _ => false,
        };

    Ok(BoxedWinner {
        decision,
        objective,
        total_regulatory_capital,
        market_risk_capital,
        ctp_drc_capital,
        ctp_sbm_capital,
        ima_jets,
        execution_and_vendor_cost,
        qccp_capital,
        ctp_drc: ctp_drc_box,
        ctp_sbm: ctp_sbm_box,
        qccp: qccp_box,
        ima_dag_attribution: dag_box,
        desk_euler_attributions,
        enclosures,
        cap_status,
        financial_bits_equal: bits_equal,
    })
}

// ============================================================================
// Certified Outward-Rounded Subtree Interval Relaxation
// ============================================================================

#[derive(Clone, Debug)]
struct BoxRange {
    r: Range<usize>,
    c: Range<usize>,
    d: Range<usize>,
    n: Range<usize>,
    h: Range<usize>,
    a: Range<usize>,
    f: Range<usize>,
}

impl BoxRange {
    #[inline]
    fn leaf_count(&self) -> usize {
        self.r.len()
            * self.c.len()
            * self.d.len()
            * self.n.len()
            * self.h.len()
            * self.a.len()
            * self.f.len()
    }

    #[inline]
    fn min_indices(&self) -> GridIndices {
        GridIndices {
            r: self.r.start,
            c: self.c.start,
            d: self.d.start,
            n: self.n.start,
            h: self.h.start,
            a: self.a.start,
            f: self.f.start,
        }
    }

    fn split_best_axis<const Q: usize>(&self, p: &PreparedFrtbCtpImaBnb<Q>) -> (Self, Self) {
        let only_bilateral =
            self.r.len() == 1 && p.axes.routes[self.r.start] == QccpClearingFrtbRoute::Bilateral;

        // Prioritize discrete structural axes with real objective dispersion; defer QCCP sub-routes
        // when only Bilateral is active.
        let candidates: [(u8, usize); 7] = [
            (
                0,
                if self.r.len() > 1 {
                    self.r.len() * 8
                } else {
                    0
                },
            ),
            (
                1,
                if self.c.len() > 1 {
                    self.c.len() * 4
                } else {
                    0
                },
            ),
            (
                2,
                if self.d.len() > 1 {
                    self.d.len() * 4
                } else {
                    0
                },
            ),
            (
                3,
                if self.n.len() > 1 {
                    self.n.len() * 4
                } else {
                    0
                },
            ),
            (
                4,
                if self.h.len() > 1 {
                    self.h.len() * 2
                } else {
                    0
                },
            ),
            (
                5,
                if self.a.len() > 1 {
                    if only_bilateral { 1 } else { self.a.len() * 2 }
                } else {
                    0
                },
            ),
            (
                6,
                if self.f.len() > 1 {
                    if only_bilateral { 1 } else { self.f.len() * 2 }
                } else {
                    0
                },
            ),
        ];

        let axis = candidates
            .into_iter()
            .max_by_key(|&(id, score)| (score, 7 - id))
            .map_or(0, |(id, _)| id);

        let mut left = self.clone();
        let mut right = self.clone();
        match axis {
            0 => {
                let mid = self.r.start + self.r.len() / 2;
                left.r = self.r.start..mid;
                right.r = mid..self.r.end;
            }
            1 => {
                let mid = self.c.start + self.c.len() / 2;
                left.c = self.c.start..mid;
                right.c = mid..self.c.end;
            }
            2 => {
                let mid = self.d.start + self.d.len() / 2;
                left.d = self.d.start..mid;
                right.d = mid..self.d.end;
            }
            3 => {
                let mid = self.n.start + self.n.len() / 2;
                left.n = self.n.start..mid;
                right.n = mid..self.n.end;
            }
            4 => {
                let mid = self.h.start + self.h.len() / 2;
                left.h = self.h.start..mid;
                right.h = mid..self.h.end;
            }
            5 => {
                let mid = self.a.start + self.a.len() / 2;
                left.a = self.a.start..mid;
                right.a = mid..self.a.end;
            }
            _ => {
                let mid = self.f.start + self.f.len() / 2;
                left.f = self.f.start..mid;
                right.f = mid..self.f.end;
            }
        }
        (left, right)
    }
}

#[derive(Clone, Debug)]
struct ImaDnBaseEnclosure {
    has_zero_mask: bool,
    has_nonzero_mask: bool,
    imcc_base: Iv,
    nmrf_bucket_bases: Vec<(NmrfBucketKind, Iv)>,
    sa_g_lo: f64,
    sa_g_hi: f64,
    sa_a_lo: f64,
    sa_a_hi: f64,
    sa_elig_lo: f64,
    sa_elig_hi: f64,
    drc_plus_fb_lo: f64,
    drc_plus_fb_hi: f64,
}

#[derive(Clone, Copy, Debug)]
struct SubtreeBounds {
    reg_cap_lo: f64,
    #[cfg(test)]
    reg_cap_hi: f64,
    obj_lo: f64,
    #[cfg(test)]
    obj_hi: f64,
}

struct BnbScratch {
    qccp: IvScratch,
    loss_intervals: Vec<(f64, f64)>,
    ctp_box_cache: BTreeMap<(usize, usize), (Iv, Iv)>,
    ima_dn_cache: BTreeMap<(usize, usize, usize, usize), ImaDnBaseEnclosure>,
    imcc_leaf_cache: BTreeMap<(usize, usize), f64>,
}

impl BnbScratch {
    fn new(q: usize) -> Self {
        Self {
            qccp: IvScratch::new(q),
            loss_intervals: Vec::with_capacity(64),
            ctp_box_cache: BTreeMap::new(),
            ima_dn_cache: BTreeMap::new(),
            imcc_leaf_cache: BTreeMap::new(),
        }
    }
}

fn ctp_enclosure_for_range<const Q: usize>(
    p: &PreparedFrtbCtpImaBnb<Q>,
    c_range: Range<usize>,
    cache: &mut BTreeMap<(usize, usize), (Iv, Iv)>,
) -> Result<(Iv, Iv), FrtbCtpImaBnbError> {
    let key = (c_range.start, c_range.end);
    if let Some(&cached) = cache.get(&key) {
        return Ok(cached);
    }
    let h_len = p.ctp_hedges.len();
    let mut lot_bounds = vec![(f64::INFINITY, f64::NEG_INFINITY); h_len];
    for lots in &p.axes.ctp_hedge_lots[c_range] {
        for (bnd, &v) in lot_bounds.iter_mut().zip(lots) {
            bnd.0 = bnd.0.min(v);
            bnd.1 = bnd.1.max(v);
        }
    }
    let ((drc_lo, drc_hi), (sbm_lo, sbm_hi)) =
        enclose_ctp_drc_and_sbm_interval(&p.ctp_drc, &p.ctp_sbm, &p.ctp_hedges, &lot_bounds)?;
    let pair = (Iv::raw(drc_lo, drc_hi), Iv::raw(sbm_lo, sbm_hi));
    cache.insert(key, pair);
    Ok(pair)
}

fn ima_dn_enclosure_for_ranges<const Q: usize>(
    p: &PreparedFrtbCtpImaBnb<Q>,
    d_range: Range<usize>,
    n_range: Range<usize>,
    scratch: &mut BnbScratch,
) -> Result<ImaDnBaseEnclosure, FrtbCtpImaBnbError> {
    let key = (d_range.start, d_range.end, n_range.start, n_range.end);
    if let Some(cached) = scratch.ima_dn_cache.get(&key) {
        return Ok(cached.clone());
    }

    let mut has_zero_mask = false;
    let mut has_nonzero_mask = false;
    let mut desk_and = u32::MAX;
    let mut desk_or = 0_u32;

    let mut sa_g_lo = f64::INFINITY;
    let mut sa_g_hi = f64::NEG_INFINITY;
    let mut sa_a_lo = f64::INFINITY;
    let mut sa_a_hi = f64::NEG_INFINITY;
    let mut sa_elig_lo = f64::INFINITY;
    let mut sa_elig_hi = f64::NEG_INFINITY;
    let mut drc_plus_fb_lo = f64::INFINITY;
    let mut drc_plus_fb_hi = f64::NEG_INFINITY;

    for d_pos in d_range {
        let st = p.desk_mask_stats[d_pos];
        if st.mask == 0 {
            has_zero_mask = true;
            continue;
        }
        has_nonzero_mask = true;
        desk_and &= st.mask;
        desk_or |= st.mask;
        sa_g_lo = sa_g_lo.min(st.sa_green_base);
        sa_g_hi = sa_g_hi.max(st.sa_green_base);
        sa_a_lo = sa_a_lo.min(st.sa_amber_base);
        sa_a_hi = sa_a_hi.max(st.sa_amber_base);
        sa_elig_lo = sa_elig_lo.min(st.sa_elig_base);
        sa_elig_hi = sa_elig_hi.max(st.sa_elig_base);
        drc_plus_fb_lo = drc_plus_fb_lo.min(st.drc_plus_sa_fallback_base);
        drc_plus_fb_hi = drc_plus_fb_hi.max(st.drc_plus_sa_fallback_base);
    }

    if !has_nonzero_mask {
        let enc = ImaDnBaseEnclosure {
            has_zero_mask: true,
            has_nonzero_mask: false,
            imcc_base: Iv::point(0.0),
            nmrf_bucket_bases: Vec::new(),
            sa_g_lo: 0.0,
            sa_g_hi: 0.0,
            sa_a_lo: 0.0,
            sa_a_hi: 0.0,
            sa_elig_lo: 0.0,
            sa_elig_hi: 0.0,
            drc_plus_fb_lo: p.total_all_desks_sa,
            drc_plus_fb_hi: p.total_all_desks_sa,
        };
        scratch.ima_dn_cache.insert(key, enc.clone());
        return Ok(enc);
    }

    let mut nmrf_and = u32::MAX;
    let mut nmrf_or = 0_u32;
    for n_pos in n_range {
        let u = p.axes.nmrf_subscription_masks[n_pos];
        nmrf_and &= u;
        nmrf_or |= u;
    }

    // 1. Outward-rounded 90-block IMCC enclosure via selective interval ES (`enclose_es_selective_interval`).
    let mut cascade_es = [[Iv::point(0.0); 3]; 6];
    let b_count = p.nmrf_options.len();

    for scope in ImaScope::ALL {
        let c = scope.index();
        for period in ImaPeriodSet::ALL {
            let pr = period.index();
            let mut sum_sq = Iv::point(0.0);
            for horizon in ImaLiquidityHorizon::ALL {
                let j = horizon.index();
                let s_len = p.risk_class_blocks[0][j][pr].len();
                scratch.loss_intervals.clear();
                scratch.loss_intervals.resize(s_len, (0.0, 0.0));

                for (d_idx, base_vec) in p.desk_block_losses[c][j][pr].iter().enumerate() {
                    let can_be_on = ((desk_or >> d_idx) & 1) == 1;
                    if !can_be_on {
                        continue;
                    }
                    let always_on = ((desk_and >> d_idx) & 1) == 1;
                    for (s, slot) in scratch.loss_intervals.iter_mut().enumerate() {
                        let v = base_vec[s];
                        if v == 0.0 {
                            continue;
                        }
                        let (lo, hi) = *slot;
                        let (new_lo, new_hi) = if always_on {
                            (
                                add_down_f64(lo, v).unwrap_or(f64::NEG_INFINITY),
                                add_up_f64(hi, v).unwrap_or(f64::INFINITY),
                            )
                        } else if v > 0.0 {
                            (lo, add_up_f64(hi, v).unwrap_or(f64::INFINITY))
                        } else {
                            (add_down_f64(lo, v).unwrap_or(f64::NEG_INFINITY), hi)
                        };
                        *slot = (new_lo, new_hi);
                    }
                }

                if nmrf_or != 0 {
                    for b_idx in 0..b_count {
                        let sub_can = ((nmrf_or >> b_idx) & 1) == 1;
                        let scale = p.nmrf_options[b_idx].modellable_imcc_impact_scale;
                        if !sub_can || scale == 0.0 {
                            continue;
                        }
                        let rc_target = p.nmrf_kinds[b_idx].target_risk_class();
                        let matches_scope = match scope {
                            ImaScope::All => true,
                            ImaScope::RiskClass(rc) => rc == rc_target,
                        };
                        if !matches_scope {
                            continue;
                        }
                        let sub_always = ((nmrf_and >> b_idx) & 1) == 1;
                        let profile = &p.nmrf_migrated_profiles[j][pr][b_idx];

                        // Bound active desk exposure `E_b(mask_d)` across nonzero desk masks.
                        let mut exp_lo = 0.0_f64;
                        let mut exp_hi = 0.0_f64;
                        for (d_idx, sums_row) in p.desk_nmrf_sums.iter().enumerate() {
                            if ((desk_or >> d_idx) & 1) == 0 {
                                continue;
                            }
                            let always_on = ((desk_and >> d_idx) & 1) == 1;
                            let dv = sums_row[b_idx];
                            if always_on {
                                exp_lo = add_down_f64(exp_lo, dv).unwrap_or(f64::NEG_INFINITY);
                                exp_hi = add_up_f64(exp_hi, dv).unwrap_or(f64::INFINITY);
                            } else if dv > 0.0 {
                                exp_hi = add_up_f64(exp_hi, dv).unwrap_or(f64::INFINITY);
                            } else if dv < 0.0 {
                                exp_lo = add_down_f64(exp_lo, dv).unwrap_or(f64::NEG_INFINITY);
                            }
                        }
                        if !sub_always {
                            exp_lo = exp_lo.min(0.0);
                            exp_hi = exp_hi.max(0.0);
                        }
                        let amp_iv = Iv::raw(exp_lo, exp_hi).mul(Iv::point(scale));
                        let Iv::Finite { lo: a_lo, hi: a_hi } = amp_iv else {
                            return non_finite_err("migrated NMRF amplitude interval overflow");
                        };
                        if a_lo == 0.0 && a_hi == 0.0 {
                            continue;
                        }
                        for (s, &phi) in profile.iter().enumerate() {
                            if phi == 0.0 {
                                continue;
                            }
                            let prod = Iv::raw(a_lo, a_hi).mul(Iv::point(phi));
                            let Iv::Finite { lo: p_lo, hi: p_hi } = prod else {
                                return non_finite_err("migrated NMRF scenario interval overflow");
                            };
                            let (cur_lo, cur_hi) = scratch.loss_intervals[s];
                            scratch.loss_intervals[s] = (
                                add_down_f64(cur_lo, p_lo).unwrap_or(f64::NEG_INFINITY),
                                add_up_f64(cur_hi, p_hi).unwrap_or(f64::INFINITY),
                            );
                        }
                    }
                }

                let es_enc =
                    enclose_es_selective_interval(&scratch.loss_intervals, DEFAULT_IMA_CONFIDENCE)?;
                let es_iv = Iv::raw(es_enc.es_lo, es_enc.es_hi);
                let w_iv = Iv::point(horizon.cascade_weight());
                sum_sq = sum_sq.add(w_iv.mul(es_iv).square());
            }
            cascade_es[c][pr] = iv_sqrt_nonneg(sum_sq);
        }
    }

    let mut scope_imcc = [Iv::point(0.0); 6];
    for c in 0..6 {
        let fc = cascade_es[c][ImaPeriodSet::FullCurrent.index()];
        let rc = cascade_es[c][ImaPeriodSet::ReducedCurrent.index()];
        let rs = cascade_es[c][ImaPeriodSet::ReducedStressed.index()];
        let (
            Iv::Finite {
                lo: fc_lo,
                hi: fc_hi,
            },
            Iv::Finite {
                lo: rc_lo,
                hi: rc_hi,
            },
        ) = (fc, rc)
        else {
            scope_imcc[c] = Iv::Uncertified;
            continue;
        };
        let ratio_iv = if rc_hi <= IMA_DENOMINATOR_FLOOR {
            Iv::point(1.0)
        } else if rc_lo > IMA_DENOMINATOR_FLOOR {
            let r_lo = (fc_lo / rc_hi).next_down().max(1.0);
            let r_hi = (fc_hi / rc_lo).next_up().max(1.0);
            Iv::raw(r_lo, r_hi)
        } else {
            let r_hi = (fc_hi / IMA_DENOMINATOR_FLOOR).next_up().max(1.0);
            Iv::raw(1.0, r_hi)
        };
        scope_imcc[c] = rs.mul(ratio_iv);
    }

    let mut constrained_sum = Iv::point(0.0);
    for s_imcc in &scope_imcc[1..6] {
        constrained_sum = constrained_sum.add(*s_imcc);
    }
    let imcc_base = Iv::point(DEFAULT_RHO_IMCC)
        .mul(scope_imcc[0])
        .add(Iv::point(1.0 - DEFAULT_RHO_IMCC).mul(constrained_sum));

    // 2. Outward-rounded NMRF unsubscribed bucket base intervals.
    let mut nmrf_bucket_bases = Vec::with_capacity(b_count);
    for (b_idx, &kind) in p.nmrf_kinds.iter().enumerate() {
        let always_sub = ((nmrf_and >> b_idx) & 1) == 1;
        if always_sub {
            continue;
        }
        let maybe_sub = ((nmrf_or >> b_idx) & 1) == 1;
        let mut b_lo = 0.0_f64;
        let mut b_hi = 0.0_f64;
        for (d_idx, sums_row) in p.desk_nmrf_sums.iter().enumerate() {
            if ((desk_or >> d_idx) & 1) == 0 {
                continue;
            }
            let always_on = ((desk_and >> d_idx) & 1) == 1;
            let dv = sums_row[b_idx];
            if always_on {
                b_lo = add_down_f64(b_lo, dv).unwrap_or(f64::NEG_INFINITY);
                b_hi = add_up_f64(b_hi, dv).unwrap_or(f64::INFINITY);
            } else if dv > 0.0 {
                b_hi = add_up_f64(b_hi, dv).unwrap_or(f64::INFINITY);
            } else if dv < 0.0 {
                b_lo = add_down_f64(b_lo, dv).unwrap_or(f64::NEG_INFINITY);
            }
        }
        b_lo = b_lo.max(0.0);
        b_hi = b_hi.max(0.0);
        if maybe_sub {
            b_lo = 0.0;
        }
        nmrf_bucket_bases.push((kind, Iv::raw(b_lo, b_hi)));
    }

    let enc = ImaDnBaseEnclosure {
        has_zero_mask,
        has_nonzero_mask: true,
        imcc_base,
        nmrf_bucket_bases,
        sa_g_lo,
        sa_g_hi,
        sa_a_lo,
        sa_a_hi,
        sa_elig_lo,
        sa_elig_hi,
        drc_plus_fb_lo,
        drc_plus_fb_hi,
    };
    scratch.ima_dn_cache.insert(key, enc.clone());
    Ok(enc)
}

#[inline]
fn eval_c_a_plus_amber_h_down(c_lo: f64, s_lo: f64, x_lo: f64) -> Option<f64> {
    if !c_lo.is_finite() || !s_lo.is_finite() || !x_lo.is_finite() {
        return None;
    }
    if x_lo <= 0.0 || s_lo <= c_lo {
        return Some(c_lo);
    }
    let gap = (s_lo - c_lo).next_down().max(0.0);
    let half_x = (0.5 * x_lo).next_down().max(0.0);
    let h = (half_x * gap).next_down().max(0.0);
    let sum = (c_lo + h).next_down().next_down();
    sum.is_finite().then_some(sum.max(c_lo))
}

#[inline]
fn eval_c_a_plus_amber_h_up(c_hi: f64, s_hi: f64, x_hi: f64) -> Option<f64> {
    if !c_hi.is_finite() || !s_hi.is_finite() || !x_hi.is_finite() {
        return None;
    }
    if x_hi <= 0.0 || s_hi <= c_hi {
        return Some(c_hi);
    }
    let gap = (s_hi - c_hi).next_up().max(0.0);
    let half_x = (0.5 * x_hi).next_up();
    let h = (half_x * gap).next_up();
    let sum = (c_hi + h).next_up().next_up();
    sum.is_finite().then_some(sum)
}

fn iv_eval_ima_acr_on_box<const Q: usize>(
    p: &PreparedFrtbCtpImaBnb<Q>,
    dn_enc: &ImaDnBaseEnclosure,
    psi_ima_iv: Iv,
) -> Iv {
    let zero_mask_acr = Iv::point(p.total_all_desks_sa).mul(psi_ima_iv);
    if !dn_enc.has_nonzero_mask {
        return zero_mask_acr;
    }

    let imcc_iv = dn_enc.imcc_base.mul(psi_ima_iv);

    let mut csr_sq = Iv::point(0.0);
    let mut eq_sq = Iv::point(0.0);
    let mut non_id_sum = Iv::point(0.0);
    let mut non_id_sq = Iv::point(0.0);
    for &(kind, base_iv) in &dn_enc.nmrf_bucket_bases {
        let v_iv = base_iv.mul(psi_ima_iv);
        match kind {
            NmrfBucketKind::IdiosyncraticCsr => {
                csr_sq = csr_sq.add(v_iv.square());
            }
            NmrfBucketKind::IdiosyncraticEquity => {
                eq_sq = eq_sq.add(v_iv.square());
            }
            NmrfBucketKind::NonIdiosyncratic => {
                non_id_sum = non_id_sum.add(v_iv);
                non_id_sq = non_id_sq.add(v_iv.square());
            }
        }
    }
    let rho_sq = DEFAULT_RHO_SES * DEFAULT_RHO_SES;
    let ses_iv = iv_sqrt_nonneg(csr_sq)
        .add(iv_sqrt_nonneg(eq_sq))
        .add(iv_sqrt_nonneg(
            non_id_sum
                .square()
                .mul(Iv::point(rho_sq))
                .add(non_id_sq.mul(Iv::point(1.0 - rho_sq))),
        ));

    let current_iv = imcc_iv.add(ses_iv);
    let rolling_iv = match p.prior_59_sums {
        None => imcc_iv.mul(Iv::point(p.m_c)).add(ses_iv),
        Some((sum_i, sum_s)) => {
            let avg_i = imcc_iv.add(Iv::point(sum_i)).div(Iv::point(60.0));
            let avg_s = ses_iv.add(Iv::point(sum_s)).div(Iv::point(60.0));
            avg_i.mul(Iv::point(p.m_c)).add(avg_s)
        }
    };
    let c_a_iv = current_iv.max_val(rolling_iv);

    // Exact monotone bounds on `x_amber = SA_A / (SA_G + SA_A)`:
    // `x_amber_lo` uses `(SA_A_lo, SA_G_hi)`, `x_amber_hi` uses `(SA_A_hi, SA_G_lo)`.
    let x_amber_lo = if dn_enc.sa_a_lo <= 0.0 {
        0.0
    } else {
        let denom_hi = (dn_enc.sa_g_hi + dn_enc.sa_a_lo).next_up();
        if denom_hi <= IMA_DENOMINATOR_FLOOR || !denom_hi.is_finite() {
            0.0
        } else {
            (dn_enc.sa_a_lo / denom_hi).next_down().clamp(0.0, 1.0)
        }
    };
    let x_amber_hi = if dn_enc.sa_a_hi <= 0.0 {
        0.0
    } else if dn_enc.sa_g_lo <= 0.0 {
        1.0
    } else {
        let denom_lo = (dn_enc.sa_g_lo + dn_enc.sa_a_hi)
            .next_down()
            .max(f64::MIN_POSITIVE);
        (dn_enc.sa_a_hi / denom_lo).next_up().clamp(0.0, 1.0)
    };

    let sa_elig_iv = Iv::raw(dn_enc.sa_elig_lo, dn_enc.sa_elig_hi).mul(psi_ima_iv);

    let c_a_plus_h_iv = match (c_a_iv, sa_elig_iv) {
        (Iv::Finite { lo: c_lo, hi: c_hi }, Iv::Finite { lo: s_lo, hi: s_hi }) => {
            let h_iv = Iv::point(0.5)
                .mul(Iv::raw(x_amber_lo, x_amber_hi))
                .mul(iv_max_zero(sa_elig_iv.sub(c_a_iv)));
            let direct = c_a_iv.add(h_iv);
            match (
                eval_c_a_plus_amber_h_down(c_lo, s_lo, x_amber_lo),
                eval_c_a_plus_amber_h_up(c_hi, s_hi, x_amber_hi),
                direct,
            ) {
                (Some(m_lo), Some(m_hi), Iv::Finite { lo: d_lo, hi: d_hi }) => {
                    Iv::raw(d_lo.max(m_lo), d_hi.min(m_hi).max(d_lo.max(m_lo)))
                }
                _ => direct,
            }
        }
        _ => Iv::Uncertified,
    };

    let drc_fb_iv = Iv::raw(dn_enc.drc_plus_fb_lo, dn_enc.drc_plus_fb_hi).mul(psi_ima_iv);
    let nz_acr = c_a_plus_h_iv.add(drc_fb_iv);

    if dn_enc.has_zero_mask {
        nz_acr.hull(zero_mask_acr)
    } else {
        nz_acr
    }
}

fn iv_eval_box<const Q: usize>(
    p: &PreparedFrtbCtpImaBnb<Q>,
    b: &BoxRange,
    scratch: &mut BnbScratch,
) -> Result<Option<SubtreeBounds>, FrtbCtpImaBnbError> {
    // 1. Quote-hedge hull (`u_hull`, `psi_ctp_iv`, `psi_ima_iv`, `hedge_quad_iv`).
    for k in 0..Q {
        scratch.qccp.u_hull[k] = p.u_per_hedge[b.h.start][k];
    }
    let mut psi_ctp_iv = p.psi_ctp_per_hedge[b.h.start];
    let mut psi_ima_iv = p.psi_ima_per_hedge[b.h.start];
    let mut hedge_quad_iv = p.hedge_quad_per_hedge[b.h.start];
    for h_idx in (b.h.start + 1)..b.h.end {
        psi_ctp_iv = psi_ctp_iv.hull(p.psi_ctp_per_hedge[h_idx]);
        psi_ima_iv = psi_ima_iv.hull(p.psi_ima_per_hedge[h_idx]);
        hedge_quad_iv = hedge_quad_iv.hull(p.hedge_quad_per_hedge[h_idx]);
        for (dst, &src) in scratch.qccp.u_hull.iter_mut().zip(&p.u_per_hedge[h_idx]) {
            *dst = dst.hull(src);
        }
    }

    // 2. CTP DRC + CsrSecCtp SbM interval scaled by `psi_ctp_iv`.
    let (ctp_drc_base, ctp_sbm_base) =
        ctp_enclosure_for_range(p, b.c.clone(), &mut scratch.ctp_box_cache)?;
    let ctp_iv = ctp_drc_base.add(ctp_sbm_base).mul(psi_ctp_iv);

    // 3. IMA ACR interval over `(b.d, b.n)` scaled by `psi_ima_iv`.
    let dn_enc = ima_dn_enclosure_for_ranges(p, b.d.clone(), b.n.clone(), scratch)?;
    let ima_acr_iv = iv_eval_ima_acr_on_box(p, &dn_enc, psi_ima_iv);

    let market_risk_iv = ctp_iv.add(ima_acr_iv);

    // 4. Route / QCCP clearing capital interval.
    let mut has_bilateral = false;
    let mut has_qccp = false;
    for r_pos in b.r.clone() {
        match p.axes.routes[r_pos] {
            QccpClearingFrtbRoute::Bilateral => has_bilateral = true,
            QccpClearingFrtbRoute::Qccp => has_qccp = true,
        }
    }
    let qccp_iv = if has_qccp {
        let k_cm = iv_qccp_k_cm_spec::<Q>(
            &p.qccp,
            &p.qccp_groups,
            p.qccp_ccp_prefunded,
            &p.axes.client_account_routes,
            &p.axes.default_fund_routes,
            1.0,
            b.a.clone(),
            b.f.clone(),
            &mut scratch.qccp,
        );
        if has_bilateral {
            Iv::point(0.0).hull(k_cm)
        } else {
            k_cm
        }
    } else {
        Iv::point(0.0)
    };
    let reg_cap_iv = market_risk_iv.add(qccp_iv);

    // 5. Execution & vendor subscription costs.
    let mut ctp_cost_iv = p.ctp_hedge_cost_ivs[b.c.start];
    for &iv in &p.ctp_hedge_cost_ivs[(b.c.start + 1)..b.c.end] {
        ctp_cost_iv = ctp_cost_iv.hull(iv);
    }
    let mut nmrf_cost_iv = p.nmrf_vendor_cost_ivs[b.n.start];
    for &iv in &p.nmrf_vendor_cost_ivs[(b.n.start + 1)..b.n.end] {
        nmrf_cost_iv = nmrf_cost_iv.hull(iv);
    }

    let obj_iv = reg_cap_iv
        .add(ctp_cost_iv)
        .add(nmrf_cost_iv)
        .add(hedge_quad_iv);

    match (reg_cap_iv, obj_iv) {
        (
            Iv::Finite {
                lo: rc_lo,
                hi: rc_hi,
            },
            Iv::Finite { lo: o_lo, hi: o_hi },
        ) => {
            #[cfg(not(test))]
            let _ = (rc_hi, o_hi);
            Ok(Some(SubtreeBounds {
                reg_cap_lo: rc_lo.next_down(),
                #[cfg(test)]
                reg_cap_hi: rc_hi.next_up(),
                obj_lo: o_lo.next_down(),
                #[cfg(test)]
                obj_hi: o_hi.next_up(),
            }))
        }
        _ => Ok(None),
    }
}

// ============================================================================
// Branch-and-Bound & Exhaustive Solvers
// ============================================================================

struct BnbSearchState {
    visited_leaves: usize,
    pruned_leaves: usize,
    pruned_by_cap: usize,
    pruned_by_bound: usize,
    global_lo: Option<f64>,
    best_scalar: Option<(usize, GridIndices, ScalarLeafNumbers, ScalarLeafEnclosures)>,
    scratch: BnbScratch,
}

impl BnbSearchState {
    #[inline]
    fn fold_lo(&mut self, lo: f64) {
        if lo.is_finite() {
            self.global_lo = Some(self.global_lo.map_or(lo, |cur| cur.min(lo)));
        }
    }

    #[inline]
    fn try_prune_box<const Q: usize>(
        &mut self,
        p: &PreparedFrtbCtpImaBnb<Q>,
        leaf_count: usize,
        bounds: Option<SubtreeBounds>,
    ) -> bool {
        let Some(b) = bounds else {
            return false;
        };
        if let Some(cap) = p.capital_cap
            && b.reg_cap_lo.is_finite()
            && b.reg_cap_lo > cap
        {
            self.fold_lo(b.reg_cap_lo);
            self.pruned_leaves += leaf_count;
            self.pruned_by_cap += leaf_count;
            return true;
        }
        if let Some((best_rank, _, best_nums, _)) = &self.best_scalar {
            let _ = best_rank;
            if canon_f64_cmp(b.obj_lo, best_nums.objective) == Ordering::Greater {
                self.fold_lo(b.obj_lo);
                self.pruned_leaves += leaf_count;
                self.pruned_by_bound += leaf_count;
                return true;
            }
        }
        false
    }

    fn visit_single_leaf<const Q: usize>(
        &mut self,
        p: &PreparedFrtbCtpImaBnb<Q>,
        idx: GridIndices,
    ) -> Result<(), FrtbCtpImaBnbError> {
        let rank = encode_grid_indices(p, idx);
        self.visited_leaves += 1;
        match check_leaf_scalar(p, idx, &mut self.scratch.imcc_leaf_cache)? {
            ScalarLeafOutcome::CapInfeasible { reg_cap_lo } => {
                self.fold_lo(reg_cap_lo);
            }
            ScalarLeafOutcome::Feasible(boxed) => {
                let (numbers, enclosures) = *boxed;
                self.fold_lo(enclosures.interval_proof.lo());
                let is_better = self
                    .best_scalar
                    .as_ref()
                    .is_none_or(|(b_rank, _, b_nums, _)| {
                        rank_tie_cmp(numbers.objective, rank, b_nums.objective, *b_rank)
                            == Ordering::Less
                    });
                if is_better {
                    self.best_scalar = Some((rank, idx, numbers, enclosures));
                }
            }
        }
        Ok(())
    }

    fn search_box<const Q: usize>(
        &mut self,
        p: &PreparedFrtbCtpImaBnb<Q>,
        b: BoxRange,
        precomputed_bounds: Option<SubtreeBounds>,
    ) -> Result<(), FrtbCtpImaBnbError> {
        let k = b.leaf_count();
        if k == 0 {
            return Ok(());
        }
        if self.try_prune_box(p, k, precomputed_bounds) {
            return Ok(());
        }
        if k == 1 {
            return self.visit_single_leaf(p, b.min_indices());
        }

        let (left_box, right_box) = b.split_best_axis(p);
        let left_bounds = iv_eval_box(p, &left_box, &mut self.scratch)?;
        let right_bounds = iv_eval_box(p, &right_box, &mut self.scratch)?;

        let left_key = left_bounds.map_or(f64::NEG_INFINITY, |x| x.obj_lo);
        let right_key = right_bounds.map_or(f64::NEG_INFINITY, |x| x.obj_lo);
        let left_min_rank = encode_grid_indices(p, left_box.min_indices());
        let right_min_rank = encode_grid_indices(p, right_box.min_indices());

        if rank_tie_cmp(left_key, left_min_rank, right_key, right_min_rank) != Ordering::Greater {
            self.search_box(p, left_box, left_bounds)?;
            self.search_box(p, right_box, right_bounds)?;
        } else {
            self.search_box(p, right_box, right_bounds)?;
            self.search_box(p, left_box, left_bounds)?;
        }
        Ok(())
    }
}

/// Solves the global discrete `FRTB-CTP + IMA/SA + NMRF + QCCP` optimization problem via
/// certified outward-rounded IEEE-754 interval branch-and-bound.
///
/// Pruned subtrees and non-winning leaves never instantiate `Dual2<Q>` or reverse-mode DAG
/// attribution; only the single certified global winner is lifted to `FrtbCtpImaWinner<Q>`.
#[inline(never)]
pub fn solve_frtb_ctp_ima_bnb<const Q: usize>(
    prepared: &PreparedFrtbCtpImaBnb<Q>,
) -> Result<FrtbCtpImaBnbReport<Q>, FrtbCtpImaBnbError> {
    let root = BoxRange {
        r: 0..prepared.axes.routes.len(),
        c: 0..prepared.axes.ctp_hedge_lots.len(),
        d: 0..prepared.axes.desk_ima_masks.len(),
        n: 0..prepared.axes.nmrf_subscription_masks.len(),
        h: 0..prepared.axes.quote_hedges.len(),
        a: 0..prepared.axes.client_account_routes.len(),
        f: 0..prepared.axes.default_fund_routes.len(),
    };

    let mut state = BnbSearchState {
        visited_leaves: 0,
        pruned_leaves: 0,
        pruned_by_cap: 0,
        pruned_by_bound: 0,
        global_lo: None,
        best_scalar: None,
        scratch: BnbScratch::new(Q),
    };

    let root_bounds = iv_eval_box(prepared, &root, &mut state.scratch)?;
    state.search_box(prepared, root, root_bounds)?;

    let boxed_winner = if let Some((rank, idx, numbers, enclosures)) = state.best_scalar {
        let decision = build_decision(prepared, idx, rank);
        let imcc_base = match state.scratch.imcc_leaf_cache.get(&(idx.d, idx.n)) {
            Some(&v) => v,
            None => eval_imcc_base_for_masks(
                prepared,
                decision.desk_ima_mask,
                decision.nmrf_subscription_mask,
            )?,
        };
        Some(lift_scalar_to_dual_winner(
            prepared, idx, decision, numbers, enclosures, imcc_base,
        )?)
    } else {
        None
    };

    let status = if boxed_winner.is_some() {
        QccpClearingFrtbSearchStatus::GlobalGridOptimum
    } else {
        QccpClearingFrtbSearchStatus::InfeasibleGrid
    };
    let cap_status = match &boxed_winner {
        None => QccpClearingFrtbCapStatus::CapInfeasible,
        Some(bw) if bw.cap_status == QccpClearingFrtbCapStatus::CapApplied => {
            QccpClearingFrtbCapStatus::CapApplied
        }
        Some(_) if prepared.capital_cap.is_some() => QccpClearingFrtbCapStatus::NotCapped,
        Some(bw) => bw.cap_status,
    };
    let incumbent_enclosure = boxed_winner.as_ref().map(|bw| bw.enclosures.interval_proof);

    Ok(FrtbCtpImaBnbReport {
        context: prepared.context.clone(),
        status,
        cap_status,
        winner: boxed_winner.map(unbox_winner),
        full_cardinality: prepared.cardinality,
        visited_leaves: state.visited_leaves,
        pruned_leaves: state.pruned_leaves,
        pruned_by_cap: state.pruned_by_cap,
        pruned_by_bound: state.pruned_by_bound,
        search_domain_lower_bound: state.global_lo,
        incumbent_enclosure,
        topology_digest: prepared.topology_digest,
        proof_scope: FRTB_CTP_IMA_PROOF_SCOPE,
    })
}

#[inline(never)]
fn eval_exhaustive_leaf_boxed<const Q: usize>(
    p: &PreparedFrtbCtpImaBnb<Q>,
    rank: usize,
    imcc_cache: &mut BTreeMap<(usize, usize), f64>,
) -> Result<Result<BoxedWinner<Q>, f64>, FrtbCtpImaBnbError> {
    let idx = decode_grid_indices(p, rank);
    match check_leaf_scalar(p, idx, imcc_cache)? {
        ScalarLeafOutcome::CapInfeasible { reg_cap_lo } => Ok(Err(reg_cap_lo)),
        ScalarLeafOutcome::Feasible(boxed) => {
            let (numbers, enclosures) = *boxed;
            let decision = build_decision(p, idx, rank);
            let imcc_base = imcc_cache[&(idx.d, idx.n)];
            Ok(Ok(lift_scalar_to_dual_winner(
                p, idx, decision, numbers, enclosures, imcc_base,
            )?))
        }
    }
}

/// Exhaustive reference solver evaluating full `FrtbCtpImaWinner<Q>` (`Dual2<Q>` second-order
/// jets plus single-reverse-pass `FRTB-IMA` DAG trade attribution) across every feasible leaf in
/// canonical rank order.
#[inline(never)]
pub fn solve_frtb_ctp_ima_exhaustive<const Q: usize>(
    prepared: &PreparedFrtbCtpImaBnb<Q>,
) -> Result<FrtbCtpImaBnbReport<Q>, FrtbCtpImaBnbError> {
    let mut best: Option<BoxedWinner<Q>> = None;
    let mut global_lo: Option<f64> = None;
    let mut imcc_cache = BTreeMap::new();

    for rank in 0..prepared.cardinality {
        match eval_exhaustive_leaf_boxed(prepared, rank, &mut imcc_cache)? {
            Err(reg_cap_lo) => {
                if reg_cap_lo.is_finite() {
                    global_lo = Some(global_lo.map_or(reg_cap_lo, |cur| cur.min(reg_cap_lo)));
                }
            }
            Ok(cand) => {
                let lo = cand.enclosures.interval_proof.lo();
                global_lo = Some(global_lo.map_or(lo, |cur| cur.min(lo)));
                let is_better = best.as_ref().is_none_or(|inc| {
                    rank_tie_cmp(
                        cand.objective.val,
                        cand.decision.rank,
                        inc.objective.val,
                        inc.decision.rank,
                    ) == Ordering::Less
                });
                if is_better {
                    best = Some(cand);
                }
            }
        }
    }

    let status = if best.is_some() {
        QccpClearingFrtbSearchStatus::GlobalGridOptimum
    } else {
        QccpClearingFrtbSearchStatus::InfeasibleGrid
    };
    let cap_status = match &best {
        None => QccpClearingFrtbCapStatus::CapInfeasible,
        Some(bw) if bw.cap_status == QccpClearingFrtbCapStatus::CapApplied => {
            QccpClearingFrtbCapStatus::CapApplied
        }
        Some(_) if prepared.capital_cap.is_some() => QccpClearingFrtbCapStatus::NotCapped,
        Some(bw) => bw.cap_status,
    };
    let incumbent_enclosure = best.as_ref().map(|bw| bw.enclosures.interval_proof);

    Ok(FrtbCtpImaBnbReport {
        context: prepared.context.clone(),
        status,
        cap_status,
        winner: best.map(unbox_winner),
        full_cardinality: prepared.cardinality,
        visited_leaves: prepared.cardinality,
        pruned_leaves: 0,
        pruned_by_cap: 0,
        pruned_by_bound: 0,
        search_domain_lower_bound: global_lo,
        incumbent_enclosure,
        topology_digest: prepared.topology_digest,
        proof_scope: FRTB_CTP_IMA_PROOF_SCOPE,
    })
}

/// Evaluates a single concrete grid rank (`0..cardinality`), returning `Ok(None)` if the
/// decision violates `capital_cap` and `Ok(Some(FrtbCtpImaWinner<Q>))` otherwise.
#[inline(never)]
pub fn evaluate_frtb_ctp_ima_decision<const Q: usize>(
    prepared: &PreparedFrtbCtpImaBnb<Q>,
    rank: usize,
) -> Result<Option<FrtbCtpImaWinner<Q>>, FrtbCtpImaBnbError> {
    if rank >= prepared.cardinality {
        return invalid_err(format!(
            "rank {rank} outside prepared cardinality {}",
            prepared.cardinality
        ));
    }
    let mut imcc_cache = BTreeMap::new();
    Ok(eval_exhaustive_leaf_boxed(prepared, rank, &mut imcc_cache)?
        .ok()
        .map(unbox_winner))
}

// ============================================================================
// Report Validation & Symmetric Bitwise Parity Verification
// ============================================================================

fn compare_ctp_drc<const Q: usize>(
    a: &FrtbCtpDrcReport<Dual2<Q>>,
    b: &FrtbCtpDrcReport<Dual2<Q>>,
    max_diff: &mut f64,
    bits: &mut bool,
) {
    *bits &= a.positions.len() == b.positions.len() && a.buckets.len() == b.buckets.len();
    compare_jet(&a.portfolio_hbr, &b.portfolio_hbr, max_diff, bits);
    compare_jet(&a.total_long_jtd, &b.total_long_jtd, max_diff, bits);
    compare_jet(
        &a.total_abs_short_jtd,
        &b.total_abs_short_jtd,
        max_diff,
        bits,
    );
    compare_jet(&a.total_drc, &b.total_drc, max_diff, bits);
    compare_jet(&a.total_rwa, &b.total_rwa, max_diff, bits);
    for (x, y) in a.positions.iter().zip(&b.positions) {
        *bits &= x.position_id == y.position_id
            && x.bucket_id == y.bucket_id
            && x.pool_id == y.pool_id
            && x.is_long == y.is_long
            && canonical_f64_bits(x.maturity_weight) == canonical_f64_bits(y.maturity_weight);
        compare_jet(
            &x.drc_fractional_weight,
            &y.drc_fractional_weight,
            max_diff,
            bits,
        );
        compare_jet(
            &x.gross_maturity_scaled_jtd,
            &y.gross_maturity_scaled_jtd,
            max_diff,
            bits,
        );
        compare_jet(
            &x.net_maturity_scaled_jtd,
            &y.net_maturity_scaled_jtd,
            max_diff,
            bits,
        );
    }
    for (x, y) in a.buckets.iter().zip(&b.buckets) {
        *bits &= x.bucket_id == y.bucket_id;
        compare_jet(&x.sum_long_jtd, &y.sum_long_jtd, max_diff, bits);
        compare_jet(&x.sum_abs_short_jtd, &y.sum_abs_short_jtd, max_diff, bits);
        compare_jet(&x.weighted_long_jtd, &y.weighted_long_jtd, max_diff, bits);
        compare_jet(&x.weighted_short_jtd, &y.weighted_short_jtd, max_diff, bits);
        compare_jet(&x.raw_weighted_net, &y.raw_weighted_net, max_diff, bits);
        compare_jet(&x.drc_b, &y.drc_b, max_diff, bits);
    }
}

fn compare_ctp_sbm<const Q: usize>(
    a: &FrtbSecSbmReport<Dual2<Q>>,
    b: &FrtbSecSbmReport<Dual2<Q>>,
    max_diff: &mut f64,
    bits: &mut bool,
) {
    *bits &= a.risk_class == b.risk_class;
    for (x, y) in [(&a.low, &b.low), (&a.medium, &b.medium), (&a.high, &b.high)] {
        compare_jet(&x.delta, &y.delta, max_diff, bits);
        compare_jet(&x.vega, &y.vega, max_diff, bits);
        compare_jet(&x.curvature, &y.curvature, max_diff, bits);
        compare_jet(&x.total, &y.total, max_diff, bits);
    }
    compare_jet(&a.charge, &b.charge, max_diff, bits);
    compare_jet(&a.rwa, &b.rwa, max_diff, bits);
}

#[inline]
fn compare_bound(a: FrtbCtpImaBound, b: FrtbCtpImaBound, max_diff: &mut f64, bits: &mut bool) {
    compare_f64(a.lo(), b.lo(), max_diff, bits);
    compare_f64(a.hi(), b.hi(), max_diff, bits);
}

#[inline(never)]
fn validate_ctp_ima_report<const Q: usize>(
    r: &FrtbCtpImaBnbReport<Q>,
) -> Result<(), FrtbCtpImaBnbError> {
    if r.proof_scope != FRTB_CTP_IMA_PROOF_SCOPE
        || r.full_cardinality == 0
        || r.visited_leaves.checked_add(r.pruned_leaves) != Some(r.full_cardinality)
        || r.pruned_by_cap.checked_add(r.pruned_by_bound) != Some(r.pruned_leaves)
    {
        return invalid_err("invalid FRTB-CTP-IMA report accounting or proof_scope");
    }
    match r.status {
        QccpClearingFrtbSearchStatus::GlobalGridOptimum if r.winner.is_none() => {
            return invalid_err("GlobalGridOptimum report missing winner");
        }
        QccpClearingFrtbSearchStatus::InfeasibleGrid if r.winner.is_some() => {
            return invalid_err("InfeasibleGrid report unexpectedly carries winner");
        }
        QccpClearingFrtbSearchStatus::BudgetLimited => {
            return invalid_err("BudgetLimited report cannot claim global grid certification");
        }
        _ => {}
    }
    if let Some(lo) = r.search_domain_lower_bound
        && !lo.is_finite()
    {
        return non_finite_err("non-finite search_domain_lower_bound");
    }
    if let Some(w) = &r.winner {
        let jets_finite = [
            &w.objective,
            &w.total_regulatory_capital,
            &w.market_risk_capital,
            &w.ctp_drc_capital,
            &w.ctp_sbm_capital,
            &w.ima_acr_capital,
            &w.ima_c_a,
            &w.amber_plat_surcharge_h,
            &w.nmrf_ses_capital,
            &w.drc_ima_capital,
            &w.sa_fallback_capital,
            &w.execution_and_vendor_cost,
        ]
        .into_iter()
        .all(|j| j.all_lanes_finite());
        if !jets_finite || !w.financial_bits_equal {
            return invalid_err("winner jet finiteness or scalar/Dual2 bit parity failed");
        }
        if !w.interval_proof.contains(w.objective.val)
            || !w.market_risk_enclosure.contains(w.market_risk_capital.val)
            || !w.ctp_drc_enclosure.contains(w.ctp_drc_capital.val)
            || !w.ctp_sbm_enclosure.contains(w.ctp_sbm_capital.val)
            || !w.ima_acr_enclosure.contains(w.ima_acr_capital.val)
        {
            return invalid_err("winner primal value outside outward-rounded enclosure");
        }
        if !w
            .ima_dag_attribution
            .euler_conservation_residual
            .is_finite()
            || w.ima_dag_attribution.euler_conservation_residual > 1e-8
        {
            return invalid_err("winner IMA DAG Euler conservation residual out of tolerance");
        }
        match w.decision.route {
            QccpClearingFrtbRoute::Bilateral => {
                if w.qccp_capital.is_some() || w.qccp.is_some() || w.qccp_enclosure.is_some() {
                    return invalid_err("bilateral winner carries unexpected QCCP payload");
                }
            }
            QccpClearingFrtbRoute::Qccp => {
                let Some(ref qk) = w.qccp_capital else {
                    return invalid_err("QCCP winner missing qccp_capital");
                };
                if !qk.all_lanes_finite()
                    || w.qccp.is_none()
                    || w.qccp_enclosure.is_none_or(|e| !e.contains(qk.val))
                {
                    return invalid_err("QCCP winner enclosure or finiteness check failed");
                }
            }
        }
        if let Some(lo) = r.search_domain_lower_bound
            && lo > w.objective.val
        {
            return invalid_err("search_domain_lower_bound exceeds winner objective");
        }
    }
    Ok(())
}

/// Validates and compares two `FrtbCtpImaBnbReport<Q>` instances for exact financial and
/// `Dual2<Q>` IEEE-754 bitwise parity (`parity_diff == 0.0`, `financial_bits_equal == true`).
#[inline(never)]
pub fn compare_frtb_ctp_ima_reports<const Q: usize>(
    baseline: &FrtbCtpImaBnbReport<Q>,
    optimized: &FrtbCtpImaBnbReport<Q>,
) -> Result<QccpClearingFrtbParity, FrtbCtpImaBnbError> {
    validate_ctp_ima_report(baseline)?;
    validate_ctp_ima_report(optimized)?;

    if baseline.topology_digest != optimized.topology_digest
        || baseline.context != optimized.context
        || baseline.full_cardinality != optimized.full_cardinality
    {
        return invalid_err("reports belong to distinct prepared topologies");
    }

    if baseline.status != optimized.status || baseline.cap_status != optimized.cap_status {
        return Ok(QccpClearingFrtbParity {
            parity_diff: f64::INFINITY,
            financial_bits_equal: false,
        });
    }

    let (Some(a), Some(b)) = (baseline.winner.as_ref(), optimized.winner.as_ref()) else {
        let both_none = baseline.winner.is_none() && optimized.winner.is_none();
        return Ok(QccpClearingFrtbParity {
            parity_diff: if both_none { 0.0 } else { f64::INFINITY },
            financial_bits_equal: both_none,
        });
    };

    let mut max_diff = 0.0_f64;
    let mut bits = a.decision == b.decision
        && a.cap_status == b.cap_status
        && a.financial_bits_equal
        && b.financial_bits_equal;

    for (ja, jb) in [
        (&a.objective, &b.objective),
        (&a.total_regulatory_capital, &b.total_regulatory_capital),
        (&a.market_risk_capital, &b.market_risk_capital),
        (&a.ctp_drc_capital, &b.ctp_drc_capital),
        (&a.ctp_sbm_capital, &b.ctp_sbm_capital),
        (&a.ima_acr_capital, &b.ima_acr_capital),
        (&a.ima_c_a, &b.ima_c_a),
        (&a.amber_plat_surcharge_h, &b.amber_plat_surcharge_h),
        (&a.nmrf_ses_capital, &b.nmrf_ses_capital),
        (&a.drc_ima_capital, &b.drc_ima_capital),
        (&a.sa_fallback_capital, &b.sa_fallback_capital),
        (&a.execution_and_vendor_cost, &b.execution_and_vendor_cost),
    ] {
        compare_jet(ja, jb, &mut max_diff, &mut bits);
    }

    match (a.qccp_capital.as_ref(), b.qccp_capital.as_ref()) {
        (Some(xa), Some(xb)) => compare_jet(xa, xb, &mut max_diff, &mut bits),
        (None, None) => {}
        _ => {
            bits = false;
            max_diff = f64::INFINITY;
        }
    }

    compare_ctp_drc(&a.ctp_drc, &b.ctp_drc, &mut max_diff, &mut bits);
    compare_ctp_sbm(&a.ctp_sbm, &b.ctp_sbm, &mut max_diff, &mut bits);

    match (&a.qccp, &b.qccp) {
        (Some(qa), Some(qb)) => compare_qccp(qa, qb, &mut max_diff, &mut bits),
        (None, None) => {}
        _ => {
            bits = false;
            max_diff = f64::INFINITY;
        }
    }

    // Compare IMA DAG attribution & per-desk Euler allocations.
    compare_f64(
        a.ima_dag_attribution.acr_total,
        b.ima_dag_attribution.acr_total,
        &mut max_diff,
        &mut bits,
    );
    compare_f64(
        a.ima_dag_attribution.euler_conservation_residual,
        b.ima_dag_attribution.euler_conservation_residual,
        &mut max_diff,
        &mut bits,
    );
    bits &= a.ima_dag_attribution.trade_acr_attributions.len()
        == b.ima_dag_attribution.trade_acr_attributions.len()
        && a.desk_euler_attributions.len() == b.desk_euler_attributions.len();
    for (&ta, &tb) in a
        .ima_dag_attribution
        .trade_acr_attributions
        .iter()
        .zip(&b.ima_dag_attribution.trade_acr_attributions)
    {
        compare_f64(ta, tb, &mut max_diff, &mut bits);
    }
    for (da, db) in a
        .desk_euler_attributions
        .iter()
        .zip(&b.desk_euler_attributions)
    {
        bits &= da.0 == db.0 && da.1 == db.1 && da.2 == db.2;
        compare_f64(da.3, db.3, &mut max_diff, &mut bits);
    }

    // Compare outward-rounded interval enclosures.
    compare_bound(a.interval_proof, b.interval_proof, &mut max_diff, &mut bits);
    compare_bound(
        a.market_risk_enclosure,
        b.market_risk_enclosure,
        &mut max_diff,
        &mut bits,
    );
    compare_bound(
        a.ctp_drc_enclosure,
        b.ctp_drc_enclosure,
        &mut max_diff,
        &mut bits,
    );
    compare_bound(
        a.ctp_sbm_enclosure,
        b.ctp_sbm_enclosure,
        &mut max_diff,
        &mut bits,
    );
    compare_bound(
        a.ima_acr_enclosure,
        b.ima_acr_enclosure,
        &mut max_diff,
        &mut bits,
    );
    match (a.qccp_enclosure, b.qccp_enclosure) {
        (Some(qa), Some(qb)) => compare_bound(qa, qb, &mut max_diff, &mut bits),
        (None, None) => {}
        _ => {
            bits = false;
            max_diff = f64::INFINITY;
        }
    }

    Ok(QccpClearingFrtbParity {
        parity_diff: max_diff,
        financial_bits_equal: bits && max_diff == 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cb_ascot_xva::qccp_clearing_frtb_bnb::QccpClearingQuoteCoordinate;
    use ql_time::Date;
    use ql_xva::{
        FrtbCtpBucketSensitivityDelta, FrtbSecSbmBucket, FrtbSecSbmFactorMeta,
        build_csr_sec_intra_corr_matrix, csr_sec_ctp_default_risk_weight,
    };

    #[test]
    fn subtree_interval_bounds_enclose_every_leaf_across_sub_boxes() {
        let num_trades = 4;
        let s_count = 24;
        let risk_class_blocks: [[[Vec<Vec<f64>>; 3]; 5]; 5] = std::array::from_fn(|rc| {
            std::array::from_fn(|lh| {
                std::array::from_fn(|pr| {
                    (0..s_count)
                        .map(|s| {
                            (0..num_trades)
                                .map(|m| {
                                    let phase =
                                        (s as f64) * 0.29 + (rc + lh + pr + m) as f64 * 0.41;
                                    (1.5 + 0.3 * (m as f64)) * phase.sin()
                                        + if s < 3 { 2.2 + 0.2 * (rc as f64) } else { -0.1 }
                                })
                                .collect()
                        })
                        .collect()
                })
            })
        });

        let factors = vec![
            FrtbSecSbmFactorMeta {
                tranche_attachment: 0.0,
                tranche_detachment: 0.03,
                name_id: "CDX.IG".into(),
                tenor_years: 5.0,
                curve_id: "CDX.IG.5Y".into(),
            },
            FrtbSecSbmFactorMeta {
                tranche_attachment: 0.0,
                tranche_detachment: 1.0,
                name_id: "CDX.IG".into(),
                tenor_years: 5.0,
                curve_id: "CDX.IG.5Y".into(),
            },
        ];
        let rw1 = csr_sec_ctp_default_risk_weight(1).unwrap();
        let corr = build_csr_sec_intra_corr_matrix(FrtbSecSbmRiskClass::CsrSecCtp, &factors);

        let spec = FrtbCtpImaBnbSpec::<2> {
            context: QccpClearingFrtbContext {
                as_of: Date::from_ymd(2026, 4, 10).unwrap(),
                scenario_tag: "Medium".into(),
                reporting_currency: "USD".into(),
                parameter_version: "mar21-mar22-mar33-cre54".into(),
                quotes: vec![
                    QccpClearingQuoteCoordinate {
                        id: "ctp-ig-spread".into(),
                        raw_value: 0.008,
                        unit: 0.0001,
                        display_bump: 1.0,
                    },
                    QccpClearingQuoteCoordinate {
                        id: "ima-eq-vol".into(),
                        raw_value: 0.015,
                        unit: 0.0001,
                        display_bump: 1.0,
                    },
                ],
            },
            ctp_drc: FrtbCtpDrcSpec {
                positions: vec![FrtbCtpPosition {
                    position_id: "tr-eq-0-3".into(),
                    bucket_id: 1,
                    pool_id: "CDX.IG".into(),
                    maturity_years: 1.0,
                    instrument: FrtbCtpInstrumentKind::Tranche {
                        is_long: true,
                        attachment: 0.0,
                        detachment: 0.03,
                        pool_notional: 100.0,
                        market_value: 18.0,
                        approach: SecTrancheCapitalApproach::SecSa {
                            k_sa: 0.04,
                            delinquent_ratio_w: 0.0,
                            is_senior: false,
                            is_stc: false,
                            is_resecuritization: false,
                        },
                    },
                }],
            },
            ctp_sbm: FrtbSecSbmSpec {
                risk_class: FrtbSecSbmRiskClass::CsrSecCtp,
                buckets: vec![FrtbSecSbmBucket {
                    bucket_id: 1,
                    delta_sensitivities: vec![60.0, 20.0],
                    delta_risk_weights: vec![rw1, rw1],
                    vega_sensitivities: vec![4.0, 2.0],
                    vega_risk_weights: vec![0.35, 0.35],
                    curvature_up_pnl: vec![-1.8, -0.6],
                    curvature_down_pnl: vec![-2.6, -0.9],
                    curvature_shock_weights: vec![rw1, rw1],
                    intra_bucket_corr: corr,
                    vega_intra_bucket_corr: None,
                }],
                custom_inter_bucket_corr: None,
            },
            ctp_hedges: vec![FrtbCtpHedgeLotSpec {
                hedge_id: "idx-short".into(),
                unit_drc_positions: vec![FrtbCtpPosition {
                    position_id: "idx-h".into(),
                    bucket_id: 1,
                    pool_id: "CDX.IG".into(),
                    maturity_years: 1.0,
                    instrument: FrtbCtpInstrumentKind::UntranchedIndex {
                        is_long: false,
                        index_notional: 50.0,
                        mtm_pnl: 0.0,
                        lgd: 0.60,
                        default_risk_weight: 0.02,
                    },
                }],
                unit_sbm_deltas: vec![FrtbCtpBucketSensitivityDelta {
                    bucket_id: 1,
                    delta_per_lot: vec![-15.0, -25.0],
                    vega_per_lot: vec![-1.0, -0.5],
                    curvature_up_pnl_per_lot: vec![0.4, 0.2],
                    curvature_down_pnl_per_lot: vec![0.6, 0.3],
                }],
            }],
            ctp_hedge_unit_costs: vec![0.35],
            num_trades,
            risk_class_blocks,
            desks: vec![
                FrtbImaDeskSpec {
                    desk_id: "rates-green".into(),
                    plat_zone: PlatZone::Green,
                    standalone_sa_capital: 42.0,
                    drc_ima_contribution: 3.5,
                    trade_indices: vec![0, 1],
                },
                FrtbImaDeskSpec {
                    desk_id: "credit-amber".into(),
                    plat_zone: PlatZone::Amber,
                    standalone_sa_capital: 35.0,
                    drc_ima_contribution: 2.5,
                    trade_indices: vec![2],
                },
                FrtbImaDeskSpec {
                    desk_id: "exotics-red".into(),
                    plat_zone: PlatZone::Red,
                    standalone_sa_capital: 12.0,
                    drc_ima_contribution: 1.5,
                    trade_indices: vec![3],
                },
            ],
            nmrf_options: vec![FrtbNmrfVendorOption {
                bucket_id: "nmrf-cms-basis".into(),
                contribution: TradeNmrfContribution::NonIdiosyncratic(vec![4.0, 2.0, 3.0, 1.0]),
                modellable_imcc_impact_scale: 0.20,
                vendor_subscription_cost: 1.25,
            }],
            bank_wide_var_99_exceptions: 5,
            prior_59_days_imcc_ses: None,
            qccp: QccpSpec {
                profile: QccpRegulatoryProfile::BaselCre54,
                accounts: vec![
                    QccpAccountEad {
                        account_id: "house".into(),
                        member_id: "cm-1".into(),
                        identity: QccpSubAccountIdentity::House,
                        ead: 90.0,
                        client_protection: None,
                    },
                    QccpAccountEad {
                        account_id: "client".into(),
                        member_id: "cm-1".into(),
                        identity: QccpSubAccountIdentity::Client,
                        ead: 70.0,
                        client_protection: Some(QccpClientProtection::Protected),
                    },
                ],
                default_funds: vec![QccpDefaultFund {
                    member_id: "cm-1".into(),
                    member_prefunded: 15.0,
                    ccp_own_prefunded: 25.0,
                }],
                non_qccp_cap: None,
            },
            axes: FrtbCtpImaBnbAxes {
                routes: vec![
                    QccpClearingFrtbRoute::Bilateral,
                    QccpClearingFrtbRoute::Qccp,
                ],
                ctp_hedge_lots: vec![vec![0.0], vec![1.0]],
                desk_ima_masks: vec![0b000, 0b001, 0b011],
                nmrf_subscription_masks: vec![0b0, 0b1],
                quote_hedges: vec![vec![0.0, 0.0], vec![0.01, -0.005]],
                client_account_routes: vec![None, Some(1)],
                default_fund_routes: vec![0],
            },
            capital_cap: None,
        };

        let p = prepare_frtb_ctp_ima_bnb(&spec).unwrap();
        let mut scratch = BnbScratch::new(2);
        let mut checked = 0usize;

        for r0 in 0..p.axes.routes.len() {
            for r1 in (r0 + 1)..=p.axes.routes.len() {
                for c0 in 0..p.axes.ctp_hedge_lots.len() {
                    for c1 in (c0 + 1)..=p.axes.ctp_hedge_lots.len() {
                        for d0 in 0..p.axes.desk_ima_masks.len() {
                            for d1 in (d0 + 1)..=p.axes.desk_ima_masks.len() {
                                for n0 in 0..p.axes.nmrf_subscription_masks.len() {
                                    for n1 in (n0 + 1)..=p.axes.nmrf_subscription_masks.len() {
                                        let bx = BoxRange {
                                            r: r0..r1,
                                            c: c0..c1,
                                            d: d0..d1,
                                            n: n0..n1,
                                            h: 0..p.axes.quote_hedges.len(),
                                            a: 0..p.axes.client_account_routes.len(),
                                            f: 0..1,
                                        };
                                        let bounds =
                                            iv_eval_box(&p, &bx, &mut scratch).unwrap().unwrap();
                                        checked += 1;
                                        for r in r0..r1 {
                                            for c in c0..c1 {
                                                for d in d0..d1 {
                                                    for n in n0..n1 {
                                                        for h in 0..p.axes.quote_hedges.len() {
                                                            for a in 0..p
                                                                .axes
                                                                .client_account_routes
                                                                .len()
                                                            {
                                                                let idx = GridIndices {
                                                                    r,
                                                                    c,
                                                                    d,
                                                                    n,
                                                                    h,
                                                                    a,
                                                                    f: 0,
                                                                };
                                                                if let ScalarLeafOutcome::Feasible(
                                                                    boxed,
                                                                ) = check_leaf_scalar(
                                                                    &p,
                                                                    idx,
                                                                    &mut scratch.imcc_leaf_cache,
                                                                )
                                                                .unwrap()
                                                                {
                                                                    let (numbers, _) = *boxed;
                                                                    assert!(
                                                                        bounds.reg_cap_lo
                                                                            <= numbers
                                                                                .total_regulatory_capital
                                                                            && numbers
                                                                                .total_regulatory_capital
                                                                                <= bounds.reg_cap_hi,
                                                                        "reg_cap={} outside [{}, {}]",
                                                                        numbers.total_regulatory_capital,
                                                                        bounds.reg_cap_lo,
                                                                        bounds.reg_cap_hi
                                                                    );
                                                                    assert!(
                                                                        bounds.obj_lo
                                                                            <= numbers.objective
                                                                            && numbers.objective
                                                                                <= bounds.obj_hi,
                                                                        "obj={} outside [{}, {}]",
                                                                        numbers.objective,
                                                                        bounds.obj_lo,
                                                                        bounds.obj_hi
                                                                    );
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 100);
    }
}
