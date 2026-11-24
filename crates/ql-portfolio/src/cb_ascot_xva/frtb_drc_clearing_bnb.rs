//! Unified 7-axis Basel `MAR21/MAR22/MAR23` `FRTB-SA` (`SbM + RRAO + DRC`) and
//! `CRE54` / NFRA `QCCP` clearing certified outward-rounded IEEE-754 interval
//! branch-and-bound co-optimizer.
//!
//! Topologies, seniority-ordered `MAR22` Default Risk Charge protection overlays,
//! and obligor credit-quality schedules are validated and compiled once. Exhaustive
//! and branch-and-bound solvers share the exact generic leaf evaluator over `f64`
//! and `Dual2<Q>`, while full-grid branch-and-bound prunes suboptimal or
//! cap-infeasible subtrees via outward-rounded IEEE-754 binary64 intervals without
//! heap allocations or `Dual2<Q>` instantiation on pruned subtrees.

use super::qccp_clearing_frtb_bnb::{
    Fnv1a64, Iv, IvScratch, PreparedMemberGroup, QccpClearingFrtbBnbError, QccpClearingFrtbBook,
    QccpClearingFrtbCapStatus, QccpClearingFrtbContext, QccpClearingFrtbParity,
    QccpClearingFrtbRoute, QccpClearingFrtbSearchStatus, account_route_weight, book_scale_and_cost,
    canon_f64_cmp, canonical_f64_bits, checked_product, compare_f64, compare_jet, compare_qccp,
    compare_sbm, compression_cost, compression_scale, dedup_accounts, dedup_books, dedup_funds,
    dedup_hedges, dedup_lots, dedup_routes, default_fund_scale, div_by_unit, invalid,
    iv_qccp_k_cm_spec, iv_sbm_charge, map_xva_leaf_err, map_xva_prepare_err, non_finite,
    risk_class_tag, symmetrize_jet, symmetrize_qccp_report, symmetrize_sbm_report,
};
use ql_ad::{Dual2, Real};
use ql_xva::{
    FrtbDrcBucket, FrtbDrcCreditQuality, FrtbDrcError, FrtbDrcInstrumentKind, FrtbDrcPosition,
    FrtbDrcRegulatoryProfile, FrtbDrcReport, FrtbDrcSeniority, FrtbDrcSpec, FrtbSaCompleteError,
    FrtbSbmBucket, FrtbSbmInterBucketCorrelation, FrtbSbmRegulatoryProfile, FrtbSbmReport,
    FrtbSbmSpec, QccpAccountEad, QccpClientProtection, QccpDefaultFund, QccpRegulatoryProfile,
    QccpReport, QccpSpec, QccpSubAccountIdentity, effective_drc_risk_weight, try_compute_frtb_drc,
    try_compute_frtb_sa_complete, try_compute_frtb_sbm, try_compute_qccp,
};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

pub const FRTB_DRC_CLEARING_PROOF_SCOPE: &str = "frtb_drc_qccp_clearing_outward_interval_bnb";

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbDrcHedgeLegSpec {
    pub leg_id: String,
    pub obligor_id: String,
    pub bucket: FrtbDrcBucket,
    pub credit_quality: FrtbDrcCreditQuality,
    pub sovereign_zero_rw_exempt: bool,
    pub seniority: FrtbDrcSeniority,
    pub maturity_years: f64,
    pub protection_notional: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbDrcHedgeOverlay {
    pub overlay_id: String,
    pub legs: Vec<FrtbDrcHedgeLegSpec>,
    pub execution_carry_cost: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbDrcClearingAxes {
    pub routes: Vec<QccpClearingFrtbRoute>,
    pub books: Vec<QccpClearingFrtbBook>,
    pub compression_lots: Vec<u32>,
    pub drc_hedge_overlays: Vec<usize>,
    pub quote_hedges: Vec<Vec<f64>>,
    pub client_account_routes: Vec<Option<usize>>,
    pub default_fund_routes: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbDrcClearingBnbSpec<const Q: usize> {
    pub context: QccpClearingFrtbContext,
    pub sbm: FrtbSbmSpec<f64>,
    pub drc: FrtbDrcSpec<f64>,
    pub drc_overlays: Vec<FrtbDrcHedgeOverlay>,
    pub qccp: QccpSpec<f64>,
    pub axes: FrtbDrcClearingAxes,
    pub capital_cap: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum PrecompiledBaseDrcKind {
    CreditOrDebt {
        face_notional: f64,
        mtm_pnl: f64,
    },
    CashEquity {
        market_value: f64,
    },
    ConvertibleBond {
        face_notional: f64,
        dirty_market_value: f64,
        embedded_conversion_option_value: f64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PrecompiledBaseDrcPos {
    quote_idx_0: usize,
    quote_idx_1: usize,
    is_long: bool,
    seniority_rank: usize,
    lgd: f64,
    w_mat: f64,
    kind: PrecompiledBaseDrcKind,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PrecompiledOverlayLeg {
    is_equity: bool,
    seniority_rank: usize,
    lgd: f64,
    w_mat: f64,
    protection_notional: f64,
}

#[derive(Clone, Debug, PartialEq)]
struct PrecompiledDrcObligor {
    default_risk_weight: f64,
    base_pos_indices: Vec<usize>,
    overlay_legs: Vec<PrecompiledOverlayLeg>,
}

#[derive(Clone, Debug, PartialEq)]
struct PrecompiledDrcBucket {
    obligors: Vec<PrecompiledDrcObligor>,
}

#[derive(Clone, Debug, PartialEq)]
struct PrecompiledOverlayTopology {
    execution_carry_cost: f64,
    buckets: Vec<PrecompiledDrcBucket>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PreparedFrtbDrcClearingBnb<const Q: usize> {
    context: QccpClearingFrtbContext,
    sbm: FrtbSbmSpec<f64>,
    drc: FrtbDrcSpec<f64>,
    drc_overlays: Vec<FrtbDrcHedgeOverlay>,
    qccp: QccpSpec<f64>,
    axes: FrtbDrcClearingAxes,
    capital_cap: Option<f64>,
    cardinality: usize,
    topology_digest: u64,
    base_rrao_total: f64,
    u_per_hedge: Vec<Vec<Iv>>,
    hedge_quad_per_hedge: Vec<Iv>,
    best_hedge_idx: usize,
    qccp_groups: Vec<PreparedMemberGroup>,
    qccp_ccp_prefunded: f64,
    base_drc_positions: Vec<PrecompiledBaseDrcPos>,
    overlay_topologies: Vec<PrecompiledOverlayTopology>,
}

impl<const Q: usize> PreparedFrtbDrcClearingBnb<Q> {
    pub fn cardinality(&self) -> usize {
        self.cardinality
    }

    pub fn context(&self) -> &QccpClearingFrtbContext {
        &self.context
    }

    pub fn topology_digest(&self) -> u64 {
        self.topology_digest
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbDrcClearingDecision {
    pub route: QccpClearingFrtbRoute,
    pub book: QccpClearingFrtbBook,
    pub compression_lot: u32,
    pub drc_hedge_overlay: usize,
    pub overlay_id: String,
    pub quote_hedge_coordinates: Vec<f64>,
    pub client_account_route: Option<usize>,
    pub default_fund_route: usize,
    pub rank: usize,
}

/// Opaque outward-rounded IEEE-754 enclosure `[lo, hi]`. Endpoints can only be
/// constructed by the certified interval routines in this module.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrtbDrcClearingBound {
    lo: f64,
    hi: f64,
}

impl FrtbDrcClearingBound {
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
pub struct FrtbDrcClearingWinner<const Q: usize> {
    pub decision: FrtbDrcClearingDecision,
    pub objective: Dual2<Q>,
    pub market_risk_capital: Dual2<Q>,
    pub drc_gross_long_jtd: Dual2<Q>,
    pub drc_gross_abs_short_jtd: Dual2<Q>,
    pub qccp_capital: Option<Dual2<Q>>,
    pub sbm: FrtbSbmReport<Dual2<Q>>,
    pub drc: FrtbDrcReport<Dual2<Q>>,
    pub qccp: Option<QccpReport<Dual2<Q>>>,
    pub interval_proof: FrtbDrcClearingBound,
    pub market_risk_enclosure: FrtbDrcClearingBound,
    pub drc_enclosure: FrtbDrcClearingBound,
    pub qccp_enclosure: Option<FrtbDrcClearingBound>,
    pub cap_status: QccpClearingFrtbCapStatus,
    pub financial_bits_equal: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrtbDrcClearingBnbReport<const Q: usize> {
    pub context: QccpClearingFrtbContext,
    pub proof_scope: &'static str,
    pub topology_digest: u64,
    pub full_cardinality: usize,
    pub searched_prefix: usize,
    pub priced_leaves: usize,
    pub pruned_leaves: usize,
    pub uncertified_nodes: usize,
    pub status: QccpClearingFrtbSearchStatus,
    pub winner: Option<FrtbDrcClearingWinner<Q>>,
    pub search_domain_lower_bound: Option<f64>,
    pub incumbent_enclosure: Option<FrtbDrcClearingBound>,
}

pub type FrtbDrcClearingParity = QccpClearingFrtbParity;
pub type FrtbDrcClearingBnbError = QccpClearingFrtbBnbError;

fn map_drc_prepare_err(prefix: &str, err: FrtbDrcError) -> FrtbDrcClearingBnbError {
    match err {
        FrtbDrcError::NonFiniteInput(_) => {
            FrtbDrcClearingBnbError::NonFiniteInput(format!("{prefix}: {err}"))
        }
        FrtbDrcError::Numerical(_) => {
            FrtbDrcClearingBnbError::Financial(format!("{prefix}: {err}"))
        }
        other => FrtbDrcClearingBnbError::InvalidInput(format!("{prefix}: {other}")),
    }
}

fn map_sa_leaf_err(err: FrtbSaCompleteError) -> FrtbDrcClearingBnbError {
    match err {
        FrtbSaCompleteError::SbmOrQccp(e) => map_xva_leaf_err(e),
        FrtbSaCompleteError::Drc(FrtbDrcError::NonFiniteInput(s)) => {
            FrtbDrcClearingBnbError::NonFiniteInput(s)
        }
        FrtbSaCompleteError::Drc(other) => FrtbDrcClearingBnbError::Financial(other.to_string()),
        FrtbSaCompleteError::Numerical(s) => FrtbDrcClearingBnbError::Financial(s),
    }
}

fn drc_bucket_tag(b: FrtbDrcBucket) -> u8 {
    match b {
        FrtbDrcBucket::Sovereigns => 1,
        FrtbDrcBucket::LocalGovernmentsMunicipalities => 2,
        FrtbDrcBucket::Corporates => 3,
    }
}

fn drc_quality_tag(q: FrtbDrcCreditQuality) -> u8 {
    match q {
        FrtbDrcCreditQuality::Aaa => 1,
        FrtbDrcCreditQuality::Aa => 2,
        FrtbDrcCreditQuality::A => 3,
        FrtbDrcCreditQuality::Bbb => 4,
        FrtbDrcCreditQuality::Bb => 5,
        FrtbDrcCreditQuality::B => 6,
        FrtbDrcCreditQuality::CccOrBelow => 7,
        FrtbDrcCreditQuality::Unrated => 8,
        FrtbDrcCreditQuality::Defaulted => 9,
    }
}

fn build_overlay_position<T: Real>(
    ov_idx: usize,
    leg_idx: usize,
    leg: &FrtbDrcHedgeLegSpec,
    book_scale: f64,
) -> FrtbDrcPosition<T> {
    let instrument = if leg.seniority == FrtbDrcSeniority::Equity {
        FrtbDrcInstrumentKind::CashEquity {
            is_long: false,
            market_value: T::from_f64(leg.protection_notional * book_scale),
            quarter_year_horizon: leg.maturity_years <= 0.25,
        }
    } else {
        FrtbDrcInstrumentKind::CreditOrDebt {
            is_long: false,
            seniority: leg.seniority,
            face_notional: T::from_f64(leg.protection_notional * book_scale),
            mtm_pnl: T::zero(),
        }
    };
    FrtbDrcPosition {
        position_id: format!("drc-overlay-{ov_idx}-{leg_idx}-{}", leg.leg_id),
        obligor_id: leg.obligor_id.clone(),
        bucket: leg.bucket,
        credit_quality: leg.credit_quality,
        sovereign_zero_rw_exempt: leg.sovereign_zero_rw_exempt,
        maturity_years: leg.maturity_years,
        instrument,
    }
}

fn digest<const Q: usize>(spec: &FrtbDrcClearingBnbSpec<Q>, axes: &FrtbDrcClearingAxes) -> u64 {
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
        FrtbSbmRegulatoryProfile::BaselMar21 => 1,
        FrtbSbmRegulatoryProfile::NfraOrder4Annex14V17 => 2,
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

    h.write_u8(match spec.drc.profile {
        FrtbDrcRegulatoryProfile::BaselMar22 => 1,
        FrtbDrcRegulatoryProfile::NfraOrder4Annex14 => 2,
    });
    h.write_usize(spec.drc.positions.len());
    for pos in &spec.drc.positions {
        h.write_str(&pos.position_id);
        h.write_str(&pos.obligor_id);
        h.write_u8(drc_bucket_tag(pos.bucket));
        h.write_u8(drc_quality_tag(pos.credit_quality));
        h.write_u8(u8::from(pos.sovereign_zero_rw_exempt));
        h.write_f64(pos.maturity_years);
        match &pos.instrument {
            FrtbDrcInstrumentKind::CreditOrDebt {
                is_long,
                seniority,
                face_notional,
                mtm_pnl,
            } => {
                h.write_u8(1);
                h.write_u8(u8::from(*is_long));
                h.write_u8(seniority.rank());
                h.write_f64(*face_notional);
                h.write_f64(*mtm_pnl);
            }
            FrtbDrcInstrumentKind::CashEquity {
                is_long,
                market_value,
                quarter_year_horizon,
            } => {
                h.write_u8(2);
                h.write_u8(u8::from(*is_long));
                h.write_f64(*market_value);
                h.write_u8(u8::from(*quarter_year_horizon));
            }
            FrtbDrcInstrumentKind::ConvertibleBond {
                is_long,
                debt_seniority,
                face_notional,
                dirty_market_value,
                embedded_conversion_option_value,
            } => {
                h.write_u8(3);
                h.write_u8(u8::from(*is_long));
                h.write_u8(debt_seniority.rank());
                h.write_f64(*face_notional);
                h.write_f64(*dirty_market_value);
                h.write_f64(*embedded_conversion_option_value);
            }
        }
    }

    h.write_usize(spec.drc_overlays.len());
    for ov in &spec.drc_overlays {
        h.write_str(&ov.overlay_id);
        h.write_f64(ov.execution_carry_cost);
        h.write_usize(ov.legs.len());
        for leg in &ov.legs {
            h.write_str(&leg.leg_id);
            h.write_str(&leg.obligor_id);
            h.write_u8(drc_bucket_tag(leg.bucket));
            h.write_u8(drc_quality_tag(leg.credit_quality));
            h.write_u8(u8::from(leg.sovereign_zero_rw_exempt));
            h.write_u8(leg.seniority.rank());
            h.write_f64(leg.maturity_years);
            h.write_f64(leg.protection_notional);
        }
    }

    h.write_u8(match spec.qccp.profile {
        QccpRegulatoryProfile::BaselCre54 => 1,
        QccpRegulatoryProfile::NfraOrder4Annex10V17 => 2,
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
    h.write_usize(axes.books.len());
    for &b in &axes.books {
        h.write_u8(match b {
            QccpClearingFrtbBook::Trading => 1,
            QccpClearingFrtbBook::Banking => 2,
        });
    }
    h.write_usize(axes.compression_lots.len());
    for &lot in &axes.compression_lots {
        h.write_u32(lot);
    }
    h.write_usize(axes.drc_hedge_overlays.len());
    for &ov_idx in &axes.drc_hedge_overlays {
        h.write_usize(ov_idx);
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

pub fn prepare_frtb_drc_clearing_bnb<const Q: usize>(
    spec: &FrtbDrcClearingBnbSpec<Q>,
) -> Result<PreparedFrtbDrcClearingBnb<Q>, FrtbDrcClearingBnbError> {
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
        if q.id.trim().is_empty()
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
    axes.drc_hedge_overlays = dedup_funds(axes.drc_hedge_overlays);
    axes.quote_hedges = dedup_hedges(axes.quote_hedges);
    axes.client_account_routes = dedup_accounts(axes.client_account_routes);
    axes.default_fund_routes = dedup_funds(axes.default_fund_routes);

    if axes.routes.is_empty()
        || axes.books.is_empty()
        || axes.compression_lots.is_empty()
        || axes.drc_hedge_overlays.is_empty()
        || axes.quote_hedges.is_empty()
        || axes.client_account_routes.is_empty()
        || axes.default_fund_routes.is_empty()
    {
        return invalid("all seven search axes must be non-empty");
    }

    for &ov_idx in &axes.drc_hedge_overlays {
        if ov_idx >= spec.drc_overlays.len() {
            return invalid("DRC hedge overlay index out of range");
        }
    }
    let has_qccp_route = axes.routes.contains(&QccpClearingFrtbRoute::Qccp);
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
        axes.drc_hedge_overlays.len(),
        axes.quote_hedges.len(),
        axes.client_account_routes.len(),
        axes.default_fund_routes.len(),
    ])?;
    if cardinality == 0 {
        return invalid("empty topology");
    }

    let sbm_report =
        try_compute_frtb_sbm(&spec.sbm).map_err(|e| map_xva_prepare_err("invalid SBM", e))?;
    let _ = try_compute_frtb_drc(&spec.drc).map_err(|e| map_drc_prepare_err("invalid DRC", e))?;

    let mut base_position_ids = BTreeSet::new();
    let mut obligor_ratings: BTreeMap<(FrtbDrcBucket, &str), (FrtbDrcCreditQuality, bool)> =
        BTreeMap::new();
    let mut base_drc_positions = Vec::with_capacity(spec.drc.positions.len());

    for (p_idx, pos) in spec.drc.positions.iter().enumerate() {
        base_position_ids.insert(pos.position_id.as_str());
        obligor_ratings.insert(
            (pos.bucket, pos.obligor_id.as_str()),
            (pos.credit_quality, pos.sovereign_zero_rw_exempt),
        );
        let precompiled = match &pos.instrument {
            FrtbDrcInstrumentKind::CreditOrDebt {
                is_long,
                seniority,
                face_notional,
                mtm_pnl,
            } => PrecompiledBaseDrcPos {
                quote_idx_0: p_idx % Q,
                quote_idx_1: (p_idx + 1) % Q,
                is_long: *is_long,
                seniority_rank: usize::from(seniority.rank()),
                lgd: seniority.lgd(),
                w_mat: pos.maturity_years.clamp(0.25, 1.0),
                kind: PrecompiledBaseDrcKind::CreditOrDebt {
                    face_notional: *face_notional,
                    mtm_pnl: *mtm_pnl,
                },
            },
            FrtbDrcInstrumentKind::CashEquity {
                is_long,
                market_value,
                quarter_year_horizon,
            } => PrecompiledBaseDrcPos {
                quote_idx_0: p_idx % Q,
                quote_idx_1: (p_idx + 1) % Q,
                is_long: *is_long,
                seniority_rank: usize::from(FrtbDrcSeniority::Equity.rank()),
                lgd: FrtbDrcSeniority::Equity.lgd(),
                w_mat: if *quarter_year_horizon { 0.25 } else { 1.0 },
                kind: PrecompiledBaseDrcKind::CashEquity {
                    market_value: *market_value,
                },
            },
            FrtbDrcInstrumentKind::ConvertibleBond {
                is_long,
                debt_seniority,
                face_notional,
                dirty_market_value,
                embedded_conversion_option_value,
            } => PrecompiledBaseDrcPos {
                quote_idx_0: p_idx % Q,
                quote_idx_1: (p_idx + 1) % Q,
                is_long: *is_long,
                seniority_rank: usize::from(debt_seniority.rank()),
                lgd: debt_seniority.lgd(),
                w_mat: pos.maturity_years.clamp(0.25, 1.0),
                kind: PrecompiledBaseDrcKind::ConvertibleBond {
                    face_notional: *face_notional,
                    dirty_market_value: *dirty_market_value,
                    embedded_conversion_option_value: *embedded_conversion_option_value,
                },
            },
        };
        base_drc_positions.push(precompiled);
    }

    let mut seen_overlay_ids = BTreeSet::new();
    let mut seen_leg_ids = BTreeSet::new();
    for (ov_idx, ov) in spec.drc_overlays.iter().enumerate() {
        if ov.overlay_id.trim().is_empty() || !seen_overlay_ids.insert(ov.overlay_id.as_str()) {
            return invalid(format!(
                "DuplicateOrEmptyIdentifier: overlay_id '{}'",
                ov.overlay_id
            ));
        }
        if !ov.execution_carry_cost.is_finite() {
            return non_finite(format!("overlay '{}' execution_carry_cost", ov.overlay_id));
        }
        if ov.execution_carry_cost < 0.0 {
            return invalid(format!(
                "overlay '{}' execution_carry_cost must be non-negative",
                ov.overlay_id
            ));
        }
        for (l_idx, leg) in ov.legs.iter().enumerate() {
            if leg.leg_id.trim().is_empty()
                || !seen_leg_ids.insert(leg.leg_id.as_str())
                || base_position_ids.contains(leg.leg_id.as_str())
            {
                return invalid(format!(
                    "DuplicateOrEmptyIdentifier: leg_id '{}'",
                    leg.leg_id
                ));
            }
            let generated_id = format!("drc-overlay-{ov_idx}-{l_idx}-{}", leg.leg_id);
            if base_position_ids.contains(generated_id.as_str()) {
                return invalid(format!(
                    "DuplicateOrEmptyIdentifier: position_id '{generated_id}'"
                ));
            }
            if leg.obligor_id.trim().is_empty() {
                return invalid("DuplicateOrEmptyIdentifier: empty obligor_id");
            }
            if !leg.maturity_years.is_finite() || !leg.protection_notional.is_finite() {
                return non_finite(format!("overlay leg '{}' non-finite input", leg.leg_id));
            }
            if leg.protection_notional < 0.0 {
                return invalid(format!(
                    "overlay leg '{}' protection_notional must be non-negative",
                    leg.leg_id
                ));
            }
            if leg.seniority == FrtbDrcSeniority::Equity {
                if leg.maturity_years < 0.0 {
                    return invalid(format!(
                        "overlay leg '{}' maturity_years cannot be negative",
                        leg.leg_id
                    ));
                }
            } else if leg.maturity_years <= 0.0 {
                return invalid(format!(
                    "overlay leg '{}' debt maturity_years must be positive",
                    leg.leg_id
                ));
            }
        }
    }

    let mut overlay_topologies = Vec::with_capacity(axes.drc_hedge_overlays.len());
    for &ov_idx in &axes.drc_hedge_overlays {
        let ov = &spec.drc_overlays[ov_idx];
        let mut combined_positions = spec.drc.positions.clone();
        for (l_idx, leg) in ov.legs.iter().enumerate() {
            let key = (leg.bucket, leg.obligor_id.as_str());
            let rating = (leg.credit_quality, leg.sovereign_zero_rw_exempt);
            if let Some(&existing) = obligor_ratings.get(&key) {
                if existing != rating {
                    return invalid(format!(
                        "InconsistentObligorRating: obligor '{}' in {:?} has conflicting credit_quality or sovereign_zero_rw_exempt",
                        leg.obligor_id, leg.bucket
                    ));
                }
            } else {
                obligor_ratings.insert(key, rating);
            }
            combined_positions.push(build_overlay_position::<f64>(ov_idx, l_idx, leg, 1.0));
        }
        let combined_spec = FrtbDrcSpec {
            profile: spec.drc.profile,
            positions: combined_positions,
        };
        let _ = try_compute_frtb_drc(&combined_spec)
            .map_err(|e| map_drc_prepare_err("invalid DRC overlay", e))?;

        let mut buckets_map: BTreeMap<FrtbDrcBucket, BTreeMap<String, PrecompiledDrcObligor>> =
            BTreeMap::new();
        for (p_idx, pos) in spec.drc.positions.iter().enumerate() {
            let rw = effective_drc_risk_weight(
                spec.drc.profile,
                pos.bucket,
                pos.credit_quality,
                pos.sovereign_zero_rw_exempt,
            )
            .map_err(|e| map_drc_prepare_err("invalid DRC", e))?;
            let ob = buckets_map
                .entry(pos.bucket)
                .or_default()
                .entry(pos.obligor_id.clone())
                .or_insert_with(|| PrecompiledDrcObligor {
                    default_risk_weight: rw,
                    base_pos_indices: Vec::new(),
                    overlay_legs: Vec::new(),
                });
            ob.base_pos_indices.push(p_idx);
        }
        for leg in &ov.legs {
            let rw = effective_drc_risk_weight(
                spec.drc.profile,
                leg.bucket,
                leg.credit_quality,
                leg.sovereign_zero_rw_exempt,
            )
            .map_err(|e| map_drc_prepare_err("invalid DRC overlay", e))?;
            let is_equity = leg.seniority == FrtbDrcSeniority::Equity;
            let w_mat = if is_equity {
                if leg.maturity_years <= 0.25 {
                    0.25
                } else {
                    1.0
                }
            } else {
                leg.maturity_years.clamp(0.25, 1.0)
            };
            let ob = buckets_map
                .entry(leg.bucket)
                .or_default()
                .entry(leg.obligor_id.clone())
                .or_insert_with(|| PrecompiledDrcObligor {
                    default_risk_weight: rw,
                    base_pos_indices: Vec::new(),
                    overlay_legs: Vec::new(),
                });
            ob.overlay_legs.push(PrecompiledOverlayLeg {
                is_equity,
                seniority_rank: usize::from(leg.seniority.rank()),
                lgd: leg.seniority.lgd(),
                w_mat,
                protection_notional: leg.protection_notional,
            });
        }

        let buckets = buckets_map
            .into_values()
            .map(|ob_map| PrecompiledDrcBucket {
                obligors: ob_map.into_values().collect(),
            })
            .collect();
        overlay_topologies.push(PrecompiledOverlayTopology {
            execution_carry_cost: ov.execution_carry_cost,
            buckets,
        });
    }

    let mut qccp_groups = Vec::new();
    let mut qccp_ccp_prefunded = 0.0;
    if has_qccp_route {
        let _ = try_compute_qccp(&spec.qccp).map_err(|e| map_xva_prepare_err("invalid QCCP", e))?;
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
                return Err(FrtbDrcClearingBnbError::UncertifiedBound(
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
    Ok(PreparedFrtbDrcClearingBnb {
        context: spec.context.clone(),
        sbm: spec.sbm.clone(),
        drc: spec.drc.clone(),
        drc_overlays: spec.drc_overlays.clone(),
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
        base_drc_positions,
        overlay_topologies,
    })
}

#[derive(Clone, Copy)]
struct BlockCoords {
    route_idx: usize,
    book_idx: usize,
    lot_idx: usize,
    overlay_idx: usize,
}

#[inline]
fn encode_indices<const Q: usize>(
    p: &PreparedFrtbDrcClearingBnb<Q>,
    block: BlockCoords,
    hedge: usize,
    account: usize,
    fund: usize,
) -> usize {
    let nb = p.axes.books.len();
    let nl = p.axes.compression_lots.len();
    let no = p.axes.drc_hedge_overlays.len();
    let nh = p.axes.quote_hedges.len();
    let na = p.axes.client_account_routes.len();
    let nf = p.axes.default_fund_routes.len();
    (((((block.route_idx * nb + block.book_idx) * nl + block.lot_idx) * no + block.overlay_idx)
        * nh
        + hedge)
        * na
        + account)
        * nf
        + fund
}

fn decode<const Q: usize>(
    p: &PreparedFrtbDrcClearingBnb<Q>,
    rank: usize,
) -> FrtbDrcClearingDecision {
    let mut r = rank;
    let fund = r % p.axes.default_fund_routes.len();
    r /= p.axes.default_fund_routes.len();
    let account = r % p.axes.client_account_routes.len();
    r /= p.axes.client_account_routes.len();
    let hedge = r % p.axes.quote_hedges.len();
    r /= p.axes.quote_hedges.len();
    let overlay = r % p.axes.drc_hedge_overlays.len();
    r /= p.axes.drc_hedge_overlays.len();
    let lot = r % p.axes.compression_lots.len();
    r /= p.axes.compression_lots.len();
    let book = r % p.axes.books.len();
    r /= p.axes.books.len();
    let route = r % p.axes.routes.len();
    let drc_hedge_overlay = p.axes.drc_hedge_overlays[overlay];
    FrtbDrcClearingDecision {
        route: p.axes.routes[route],
        book: p.axes.books[book],
        compression_lot: p.axes.compression_lots[lot],
        drc_hedge_overlay,
        overlay_id: p.drc_overlays[drc_hedge_overlay].overlay_id.clone(),
        quote_hedge_coordinates: p.axes.quote_hedges[hedge].clone(),
        client_account_route: p.axes.client_account_routes[account],
        default_fund_route: p.axes.default_fund_routes[fund],
        rank,
    }
}

fn outward(value: f64) -> Result<FrtbDrcClearingBound, FrtbDrcClearingBnbError> {
    if !value.is_finite() {
        return Err(FrtbDrcClearingBnbError::UncertifiedBound(
            "non-finite leaf value".into(),
        ));
    }
    let lo = value.next_down();
    let hi = value.next_up();
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Err(FrtbDrcClearingBnbError::UncertifiedBound(
            "non-finite outward endpoint".into(),
        ));
    }
    Ok(FrtbDrcClearingBound { lo, hi })
}

struct LeafJets<T: Real> {
    objective: T,
    market_risk_capital: T,
    drc_gross_long_jtd: T,
    drc_gross_abs_short_jtd: T,
    qccp_capital: Option<T>,
    #[cfg(test)]
    route_capital: T,
}

struct GenericLeafEval<T: Real> {
    jets: Box<LeafJets<T>>,
    sbm_report: Box<FrtbSbmReport<T>>,
    drc_report: Box<FrtbDrcReport<T>>,
    qccp_report: Option<Box<QccpReport<T>>>,
    cap_status: QccpClearingFrtbCapStatus,
}

#[inline(never)]
fn build_quote_pullback<T: Real, const Q: usize>(
    p: &PreparedFrtbDrcClearingBnb<Q>,
    decision: &FrtbDrcClearingDecision,
    seed_quote: impl Fn(f64, usize) -> T,
) -> Result<(Vec<T>, Box<T>), FrtbDrcClearingBnbError> {
    let mut u = Vec::with_capacity(Q);
    let mut hedge_quad = Box::new(T::zero());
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
            return Err(FrtbDrcClearingBnbError::UncertifiedBound(
                "quote pullback overflow".into(),
            ));
        }
        *hedge_quad += (uk * uk) * 1.0e-6;
        u.push(uk);
    }
    Ok((u, hedge_quad))
}

#[inline(never)]
fn build_sbm_spec<T: Real, const Q: usize>(
    p: &PreparedFrtbDrcClearingBnb<Q>,
    u: &[T],
    comp_scale: f64,
    book_scale: f64,
) -> FrtbSbmSpec<T> {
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
            FrtbSbmBucket {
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
        .map(|c| FrtbSbmInterBucketCorrelation {
            risk_class: c.risk_class,
            left_bucket: c.left_bucket,
            right_bucket: c.right_bucket,
            rho: T::from_f64(c.rho),
        })
        .collect();

    FrtbSbmSpec {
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
    }
}

#[inline(never)]
fn map_base_drc_position<T: Real, const Q: usize>(
    p_idx: usize,
    pos: &FrtbDrcPosition<f64>,
    u: &[T],
    pos_scale: f64,
) -> FrtbDrcPosition<T> {
    let instrument = match &pos.instrument {
        FrtbDrcInstrumentKind::CreditOrDebt {
            is_long,
            seniority,
            face_notional,
            mtm_pnl,
        } => {
            let face = T::from_f64(face_notional * pos_scale);
            let mtm = T::from_f64(mtm_pnl * pos_scale)
                + u[p_idx % Q] * (1.0e-4 * face_notional * pos_scale);
            FrtbDrcInstrumentKind::CreditOrDebt {
                is_long: *is_long,
                seniority: *seniority,
                face_notional: face,
                mtm_pnl: mtm,
            }
        }
        FrtbDrcInstrumentKind::CashEquity {
            is_long,
            market_value,
            quarter_year_horizon,
        } => {
            let uk = u[p_idx % Q];
            let mv = T::from_f64(market_value * pos_scale) * (T::one() + (uk * uk) * 1.0e-6);
            FrtbDrcInstrumentKind::CashEquity {
                is_long: *is_long,
                market_value: mv,
                quarter_year_horizon: *quarter_year_horizon,
            }
        }
        FrtbDrcInstrumentKind::ConvertibleBond {
            is_long,
            debt_seniority,
            face_notional,
            dirty_market_value,
            embedded_conversion_option_value,
        } => {
            let uk0 = u[p_idx % Q];
            let uk1 = u[(p_idx + 1) % Q];
            let face = T::from_f64(face_notional * pos_scale);
            let dirty =
                T::from_f64(dirty_market_value * pos_scale) * (T::one() + (uk0 * uk0) * 1.0e-6);
            let opt = T::from_f64(embedded_conversion_option_value * pos_scale)
                * (T::one() + (uk1 * uk1) * 1.0e-6);
            FrtbDrcInstrumentKind::ConvertibleBond {
                is_long: *is_long,
                debt_seniority: *debt_seniority,
                face_notional: face,
                dirty_market_value: dirty,
                embedded_conversion_option_value: opt,
            }
        }
    };
    FrtbDrcPosition {
        position_id: pos.position_id.clone(),
        obligor_id: pos.obligor_id.clone(),
        bucket: pos.bucket,
        credit_quality: pos.credit_quality,
        sovereign_zero_rw_exempt: pos.sovereign_zero_rw_exempt,
        maturity_years: pos.maturity_years,
        instrument,
    }
}

#[inline(never)]
fn build_drc_spec<T: Real, const Q: usize>(
    p: &PreparedFrtbDrcClearingBnb<Q>,
    decision: &FrtbDrcClearingDecision,
    u: &[T],
    comp_scale: f64,
    book_scale: f64,
) -> FrtbDrcSpec<T> {
    let pos_scale = comp_scale * book_scale;
    let ov = &p.drc_overlays[decision.drc_hedge_overlay];
    let mut drc_positions = Vec::with_capacity(p.drc.positions.len() + ov.legs.len());
    for (p_idx, pos) in p.drc.positions.iter().enumerate() {
        drc_positions.push(map_base_drc_position::<T, Q>(p_idx, pos, u, pos_scale));
    }
    for (l_idx, leg) in ov.legs.iter().enumerate() {
        drc_positions.push(build_overlay_position(
            decision.drc_hedge_overlay,
            l_idx,
            leg,
            book_scale,
        ));
    }
    FrtbDrcSpec {
        profile: p.drc.profile,
        positions: drc_positions,
    }
}

#[inline(never)]
fn build_qccp_spec<T: Real, const Q: usize>(
    p: &PreparedFrtbDrcClearingBnb<Q>,
    decision: &FrtbDrcClearingDecision,
    u: &[T],
    comp_scale: f64,
) -> Option<QccpSpec<T>> {
    if decision.route != QccpClearingFrtbRoute::Qccp {
        return None;
    }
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

#[inline(never)]
fn eval_sbm_boxed<T: Real>(
    sbm_spec: &FrtbSbmSpec<T>,
) -> Result<Box<FrtbSbmReport<T>>, FrtbDrcClearingBnbError> {
    try_compute_frtb_sbm(sbm_spec)
        .map(Box::new)
        .map_err(map_xva_leaf_err)
}

#[inline(never)]
fn eval_drc_boxed<T: Real>(
    drc_spec: &FrtbDrcSpec<T>,
) -> Result<Box<FrtbDrcReport<T>>, FrtbDrcClearingBnbError> {
    try_compute_frtb_drc(drc_spec)
        .map(Box::new)
        .map_err(|e| map_sa_leaf_err(FrtbSaCompleteError::Drc(e)))
}

#[inline(never)]
fn eval_qccp_boxed<T: Real>(
    qccp_spec: &QccpSpec<T>,
) -> Result<Box<QccpReport<T>>, FrtbDrcClearingBnbError> {
    try_compute_qccp(qccp_spec)
        .map(Box::new)
        .map_err(map_xva_leaf_err)
}

#[inline(never)]
fn add_boxed<T: Real>(a: &T, b: &T) -> Box<T> {
    Box::new(*a + *b)
}

#[inline(never)]
fn build_leaf_jets_boxed<T: Real>(
    sbm_box: &FrtbSbmReport<T>,
    drc_box: &FrtbDrcReport<T>,
    qccp_box: Option<&QccpReport<T>>,
    hedge_quad: &T,
    fixed_cost: f64,
) -> Result<(Box<LeafJets<T>>, QccpClearingFrtbCapStatus), FrtbDrcClearingBnbError> {
    let sbm_plus_rrao = add_boxed::<T>(&sbm_box.charge, &sbm_box.rrao.total);
    let market_risk_capital = add_boxed::<T>(sbm_plus_rrao.as_ref(), &drc_box.total_drc);

    let mut drc_gross_long_jtd = Box::new(T::zero());
    let mut drc_gross_abs_short_jtd = Box::new(T::zero());
    for o in &drc_box.obligors {
        *drc_gross_long_jtd += o.gross_long_jtd;
        *drc_gross_abs_short_jtd += o.gross_abs_short_jtd;
    }

    let (qccp_capital, route_capital, cap_status) = if let Some(q_rep) = qccp_box {
        let total_cap = add_boxed::<T>(market_risk_capital.as_ref(), &q_rep.total_k_cm);
        let status = if q_rep.cap_applied {
            QccpClearingFrtbCapStatus::CapApplied
        } else {
            QccpClearingFrtbCapStatus::NotCapped
        };
        let q_opt = Some(*total_cap);
        (q_opt, total_cap, status)
    } else {
        let zero = T::zero();
        let total_cap = add_boxed::<T>(market_risk_capital.as_ref(), &zero);
        if !total_cap.all_lanes_finite() {
            return Err(FrtbDrcClearingBnbError::Financial(
                "non-finite unified FRTB-SA capital".into(),
            ));
        }
        (
            None,
            Box::new(*market_risk_capital),
            QccpClearingFrtbCapStatus::NotApplicable,
        )
    };

    let cap_plus_quad = add_boxed::<T>(route_capital.as_ref(), hedge_quad);
    let fixed = T::from_f64(fixed_cost);
    let objective = add_boxed::<T>(cap_plus_quad.as_ref(), &fixed);

    if !objective.all_lanes_finite()
        || !market_risk_capital.all_lanes_finite()
        || !route_capital.all_lanes_finite()
        || !drc_gross_long_jtd.all_lanes_finite()
        || !drc_gross_abs_short_jtd.all_lanes_finite()
        || qccp_capital.as_ref().is_some_and(|q| !q.all_lanes_finite())
    {
        return Err(FrtbDrcClearingBnbError::Financial(
            "non-finite leaf output".into(),
        ));
    }

    Ok((
        Box::new(LeafJets {
            objective: *objective,
            market_risk_capital: *market_risk_capital,
            drc_gross_long_jtd: *drc_gross_long_jtd,
            drc_gross_abs_short_jtd: *drc_gross_abs_short_jtd,
            qccp_capital,
            #[cfg(test)]
            route_capital: *route_capital,
        }),
        cap_status,
    ))
}

#[inline(never)]
fn run_sa_into_eval<T: Real>(
    sbm_spec: &FrtbSbmSpec<T>,
    drc_spec: &FrtbDrcSpec<T>,
    qccp_spec: Option<&QccpSpec<T>>,
    hedge_quad: &T,
    fixed_cost: f64,
) -> Result<GenericLeafEval<T>, FrtbDrcClearingBnbError> {
    let sbm_box = eval_sbm_boxed(sbm_spec)?;
    let drc_box = eval_drc_boxed(drc_spec)?;
    let qccp_box = match qccp_spec {
        Some(qs) => Some(eval_qccp_boxed(qs)?),
        None => None,
    };
    let (jets, cap_status) = build_leaf_jets_boxed(
        &sbm_box,
        &drc_box,
        qccp_box.as_deref(),
        hedge_quad,
        fixed_cost,
    )?;
    Ok(GenericLeafEval {
        jets,
        sbm_report: sbm_box,
        drc_report: drc_box,
        qccp_report: qccp_box,
        cap_status,
    })
}

#[inline(never)]
fn eval_leaf_generic<T: Real, const Q: usize>(
    p: &PreparedFrtbDrcClearingBnb<Q>,
    decision: &FrtbDrcClearingDecision,
    seed_quote: impl Fn(f64, usize) -> T,
) -> Result<GenericLeafEval<T>, FrtbDrcClearingBnbError> {
    let (u, hedge_quad) = build_quote_pullback(p, decision, seed_quote)?;
    let comp_scale = compression_scale(decision.compression_lot);
    let comp_cost = compression_cost(decision.compression_lot);
    let (book_scale, book_cost) = book_scale_and_cost(decision.book);
    let ov = &p.drc_overlays[decision.drc_hedge_overlay];

    let sbm_spec = build_sbm_spec(p, &u, comp_scale, book_scale);
    let drc_spec = build_drc_spec(p, decision, &u, comp_scale, book_scale);
    let qccp_spec = build_qccp_spec(p, decision, &u, comp_scale);
    drop(u);

    run_sa_into_eval(
        &sbm_spec,
        &drc_spec,
        qccp_spec.as_ref(),
        &hedge_quad,
        comp_cost + book_cost + ov.execution_carry_cost,
    )
}

struct Leaf<const Q: usize> {
    decision: FrtbDrcClearingDecision,
    objective_value: f64,
    jets: Box<LeafJets<Dual2<Q>>>,
    sbm: Box<FrtbSbmReport<Dual2<Q>>>,
    drc: Box<FrtbDrcReport<Dual2<Q>>>,
    qccp_report: Option<Box<QccpReport<Dual2<Q>>>>,
    interval: FrtbDrcClearingBound,
    market_risk_enclosure: FrtbDrcClearingBound,
    drc_enclosure: FrtbDrcClearingBound,
    qccp_enclosure: Option<FrtbDrcClearingBound>,
    cap_status: QccpClearingFrtbCapStatus,
    financial_bits_equal: bool,
}

#[derive(Clone, Copy)]
struct ScalarLeafNumbers {
    objective: f64,
    market_risk_capital: f64,
    sbm_charge: f64,
    drc_total: f64,
    drc_gross_long_jtd: f64,
    drc_gross_abs_short_jtd: f64,
    qccp_capital: Option<f64>,
}

#[derive(Clone, Copy)]
struct ScalarLeafEnclosures {
    obj_bound: FrtbDrcClearingBound,
    market_risk_bound: FrtbDrcClearingBound,
    drc_bound: FrtbDrcClearingBound,
    qccp_bound: Option<FrtbDrcClearingBound>,
}

enum ScalarLeafCheck {
    Infeasible {
        route_lo: f64,
    },
    Feasible {
        numbers: ScalarLeafNumbers,
        enclosures: ScalarLeafEnclosures,
    },
}

fn check_leaf_scalar<const Q: usize>(
    p: &PreparedFrtbDrcClearingBnb<Q>,
    decision: &FrtbDrcClearingDecision,
) -> Result<ScalarLeafCheck, FrtbDrcClearingBnbError> {
    let (u, hedge_quad) = build_quote_pullback::<f64, Q>(p, decision, |raw, _| raw)?;
    let comp_scale = compression_scale(decision.compression_lot);
    let comp_cost = compression_cost(decision.compression_lot);
    let (book_scale, book_cost) = book_scale_and_cost(decision.book);
    let ov = &p.drc_overlays[decision.drc_hedge_overlay];
    let sbm_spec = build_sbm_spec(p, &u, comp_scale, book_scale);
    let drc_spec = build_drc_spec(p, decision, &u, comp_scale, book_scale);
    let qccp_spec = build_qccp_spec(p, decision, &u, comp_scale);
    let sa = try_compute_frtb_sa_complete(&sbm_spec, &drc_spec, qccp_spec.as_ref())
        .map_err(map_sa_leaf_err)?;

    let route_capital = if sa.qccp_report.is_some() {
        sa.total_capital
    } else {
        sa.market_risk_capital
    };
    if let Some(cap) = p.capital_cap {
        let route_bound = outward(route_capital)?;
        if route_bound.lo() > cap {
            return Ok(ScalarLeafCheck::Infeasible {
                route_lo: route_bound.lo(),
            });
        }
    }
    let objective =
        (route_capital + *hedge_quad) + (comp_cost + book_cost + ov.execution_carry_cost);
    let qccp_capital = sa.qccp_report.as_ref().map(|_| sa.total_capital);
    let drc_gross_long_jtd = sa
        .drc_report
        .obligors
        .iter()
        .fold(0.0_f64, |acc, o| acc + o.gross_long_jtd);
    let drc_gross_abs_short_jtd = sa
        .drc_report
        .obligors
        .iter()
        .fold(0.0_f64, |acc, o| acc + o.gross_abs_short_jtd);

    let obj_bound = outward(objective)?;
    let market_risk_bound = outward(sa.market_risk_capital)?;
    let drc_bound = outward(sa.drc_report.total_drc)?;
    let qccp_bound = qccp_capital.map(outward).transpose()?;
    Ok(ScalarLeafCheck::Feasible {
        numbers: ScalarLeafNumbers {
            objective,
            market_risk_capital: sa.market_risk_capital,
            sbm_charge: sa.sbm_report.charge,
            drc_total: sa.drc_report.total_drc,
            drc_gross_long_jtd,
            drc_gross_abs_short_jtd,
            qccp_capital,
        },
        enclosures: ScalarLeafEnclosures {
            obj_bound,
            market_risk_bound,
            drc_bound,
            qccp_bound,
        },
    })
}

#[inline(never)]
fn symmetrize_drc_report<const Q: usize>(drc: &mut FrtbDrcReport<Dual2<Q>>) {
    symmetrize_jet(&mut drc.total_drc);
    symmetrize_jet(&mut drc.total_rwa);
    for pos in &mut drc.positions {
        symmetrize_jet(&mut pos.raw_jtd);
        symmetrize_jet(&mut pos.gross_jtd);
        symmetrize_jet(&mut pos.maturity_scaled_jtd);
    }
    for ob in &mut drc.obligors {
        symmetrize_jet(&mut ob.gross_long_jtd);
        symmetrize_jet(&mut ob.gross_abs_short_jtd);
        symmetrize_jet(&mut ob.net_long_jtd);
        symmetrize_jet(&mut ob.net_abs_short_jtd);
    }
    for b in &mut drc.buckets {
        symmetrize_jet(&mut b.sum_long_jtd);
        symmetrize_jet(&mut b.sum_abs_short_jtd);
        symmetrize_jet(&mut b.hedge_benefit_ratio_wts);
        symmetrize_jet(&mut b.weighted_long_jtd);
        symmetrize_jet(&mut b.weighted_short_jtd);
        symmetrize_jet(&mut b.raw_drc);
        symmetrize_jet(&mut b.drc_charge);
    }
}

#[inline(never)]
fn lift_scalar_to_dual_leaf<const Q: usize>(
    p: &PreparedFrtbDrcClearingBnb<Q>,
    decision: FrtbDrcClearingDecision,
    scalar: ScalarLeafNumbers,
    enclosures: ScalarLeafEnclosures,
) -> Result<Box<Leaf<Q>>, FrtbDrcClearingBnbError> {
    let mut dual = eval_leaf_generic::<Dual2<Q>, Q>(p, &decision, Dual2::variable)?;
    symmetrize_jet(&mut dual.jets.objective);
    symmetrize_jet(&mut dual.jets.market_risk_capital);
    symmetrize_jet(&mut dual.jets.drc_gross_long_jtd);
    symmetrize_jet(&mut dual.jets.drc_gross_abs_short_jtd);
    if let Some(ref mut q) = dual.jets.qccp_capital {
        symmetrize_jet(q);
    }
    symmetrize_sbm_report(&mut dual.sbm_report);
    symmetrize_drc_report(&mut dual.drc_report);
    if let Some(ref mut qr) = dual.qccp_report {
        symmetrize_qccp_report(qr);
    }

    let bits_equal = canonical_f64_bits(dual.jets.objective.val)
        == canonical_f64_bits(scalar.objective)
        && canonical_f64_bits(dual.jets.market_risk_capital.val)
            == canonical_f64_bits(scalar.market_risk_capital)
        && canonical_f64_bits(dual.sbm_report.charge.val) == canonical_f64_bits(scalar.sbm_charge)
        && canonical_f64_bits(dual.drc_report.total_drc.val)
            == canonical_f64_bits(scalar.drc_total)
        && canonical_f64_bits(dual.jets.drc_gross_long_jtd.val)
            == canonical_f64_bits(scalar.drc_gross_long_jtd)
        && canonical_f64_bits(dual.jets.drc_gross_abs_short_jtd.val)
            == canonical_f64_bits(scalar.drc_gross_abs_short_jtd)
        && match (dual.jets.qccp_capital.as_ref(), scalar.qccp_capital) {
            (Some(dq), Some(sq)) => canonical_f64_bits(dq.val) == canonical_f64_bits(sq),
            (None, None) => true,
            _ => false,
        };

    let objective_value = dual.jets.objective.val;
    Ok(Box::new(Leaf {
        decision,
        objective_value,
        jets: dual.jets,
        sbm: dual.sbm_report,
        drc: dual.drc_report,
        qccp_report: dual.qccp_report,
        interval: enclosures.obj_bound,
        market_risk_enclosure: enclosures.market_risk_bound,
        drc_enclosure: enclosures.drc_bound,
        qccp_enclosure: enclosures.qccp_bound,
        cap_status: dual.cap_status,
        financial_bits_equal: bits_equal,
    }))
}

fn evaluate_leaf_outcome<const Q: usize>(
    p: &PreparedFrtbDrcClearingBnb<Q>,
    rank: usize,
) -> Result<Result<Box<Leaf<Q>>, f64>, FrtbDrcClearingBnbError> {
    if rank >= p.cardinality {
        return invalid("rank outside prepared topology");
    }
    let decision = decode(p, rank);
    match check_leaf_scalar(p, &decision)? {
        ScalarLeafCheck::Infeasible { route_lo } => Ok(Err(route_lo)),
        ScalarLeafCheck::Feasible {
            numbers,
            enclosures,
        } => Ok(Ok(lift_scalar_to_dual_leaf(
            p, decision, numbers, enclosures,
        )?)),
    }
}

fn evaluate_leaf<const Q: usize>(
    p: &PreparedFrtbDrcClearingBnb<Q>,
    rank: usize,
) -> Result<Option<Box<Leaf<Q>>>, FrtbDrcClearingBnbError> {
    Ok(evaluate_leaf_outcome(p, rank)?.ok())
}

#[inline]
fn decision_key_cmp(
    a_val: f64,
    a: &FrtbDrcClearingDecision,
    b_val: f64,
    b: &FrtbDrcClearingDecision,
) -> Ordering {
    canon_f64_cmp(a_val, b_val)
        .then_with(|| a.compression_lot.cmp(&b.compression_lot))
        .then_with(|| a.drc_hedge_overlay.cmp(&b.drc_hedge_overlay))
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

#[inline(never)]
fn into_winner<const Q: usize>(leaf: Leaf<Q>) -> FrtbDrcClearingWinner<Q> {
    let Leaf {
        decision,
        objective_value: _,
        jets,
        sbm,
        drc,
        qccp_report,
        interval,
        market_risk_enclosure,
        drc_enclosure,
        qccp_enclosure,
        cap_status,
        financial_bits_equal,
    } = leaf;
    let LeafJets {
        objective,
        market_risk_capital,
        drc_gross_long_jtd,
        drc_gross_abs_short_jtd,
        qccp_capital,
        ..
    } = *jets;
    FrtbDrcClearingWinner {
        decision,
        objective,
        market_risk_capital,
        drc_gross_long_jtd,
        drc_gross_abs_short_jtd,
        qccp_capital,
        sbm: *sbm,
        drc: *drc,
        qccp: qccp_report.map(|q| *q),
        interval_proof: interval,
        market_risk_enclosure,
        drc_enclosure,
        qccp_enclosure,
        cap_status,
        financial_bits_equal,
    }
}

// ---------- Outward-rounded IEEE-754 interval DRC + QCCP evaluator ----------

#[inline]
fn iv_certify_max_zero(x: Iv) -> Iv {
    match x {
        Iv::Finite { lo, hi } if lo > 0.0 => Iv::raw(lo, hi),
        Iv::Finite { hi, .. } if hi < 0.0 => Iv::point(0.0),
        Iv::Finite { lo: 0.0, hi: 0.0 } => Iv::point(0.0),
        _ => Iv::Uncertified,
    }
}

fn iv_drc_charge<const Q: usize>(
    p: &PreparedFrtbDrcClearingBnb<Q>,
    ov_topo: &PrecompiledOverlayTopology,
    comp_scale: f64,
    book_scale: f64,
    u_hull: &[Iv],
) -> Iv {
    let pos_scale = comp_scale * book_scale;
    let pos_scale_iv = Iv::point(pos_scale);
    let book_scale_iv = Iv::point(book_scale);
    let mut total_drc = Iv::point(0.0);

    for bucket in &ov_topo.buckets {
        let mut sum_long = Iv::point(0.0);
        let mut sum_abs_short = Iv::point(0.0);
        let mut weighted_long = Iv::point(0.0);
        let mut weighted_short = Iv::point(0.0);

        for obligor in &bucket.obligors {
            let mut rem_long = [Iv::point(0.0); 4];
            let mut rem_short = [Iv::point(0.0); 4];

            for &p_idx in &obligor.base_pos_indices {
                let bp = &p.base_drc_positions[p_idx];
                let raw_iv = match bp.kind {
                    PrecompiledBaseDrcKind::CreditOrDebt {
                        face_notional,
                        mtm_pnl,
                    } => {
                        let face_iv = Iv::point(face_notional).mul(pos_scale_iv);
                        let mtm_base = Iv::point(mtm_pnl).mul(pos_scale_iv);
                        let mtm_coef = Iv::point(1.0e-4)
                            .mul(Iv::point(face_notional))
                            .mul(pos_scale_iv);
                        let mtm_iv = mtm_base.add(u_hull[bp.quote_idx_0].mul(mtm_coef));
                        face_iv.mul(Iv::point(bp.lgd)).add(mtm_iv)
                    }
                    PrecompiledBaseDrcKind::CashEquity { market_value } => {
                        let uk = u_hull[bp.quote_idx_0];
                        let factor = Iv::point(1.0).add(uk.square().mul(Iv::point(1.0e-6)));
                        Iv::point(market_value).mul(pos_scale_iv).mul(factor)
                    }
                    PrecompiledBaseDrcKind::ConvertibleBond {
                        face_notional,
                        dirty_market_value,
                        embedded_conversion_option_value,
                    } => {
                        let uk0 = u_hull[bp.quote_idx_0];
                        let uk1 = u_hull[bp.quote_idx_1];
                        let face_iv = Iv::point(face_notional).mul(pos_scale_iv);
                        let dirty_iv = Iv::point(dirty_market_value)
                            .mul(pos_scale_iv)
                            .mul(Iv::point(1.0).add(uk0.square().mul(Iv::point(1.0e-6))));
                        let opt_iv = Iv::point(embedded_conversion_option_value)
                            .mul(pos_scale_iv)
                            .mul(Iv::point(1.0).add(uk1.square().mul(Iv::point(1.0e-6))));
                        let bond_floor_iv = dirty_iv.sub(opt_iv);
                        let bond_mtm_iv = bond_floor_iv.sub(face_iv);
                        face_iv.mul(Iv::point(bp.lgd)).add(bond_mtm_iv)
                    }
                };
                let clamped = iv_certify_max_zero(raw_iv);
                if matches!(clamped, Iv::Uncertified) {
                    return Iv::Uncertified;
                }
                let scaled = clamped.mul(Iv::point(bp.w_mat));
                if bp.is_long {
                    rem_long[bp.seniority_rank] = rem_long[bp.seniority_rank].add(scaled);
                } else {
                    rem_short[bp.seniority_rank] = rem_short[bp.seniority_rank].add(scaled);
                }
            }

            for leg in &obligor.overlay_legs {
                let raw_iv = if leg.is_equity {
                    Iv::point(leg.protection_notional).mul(book_scale_iv)
                } else {
                    Iv::point(leg.protection_notional)
                        .mul(book_scale_iv)
                        .mul(Iv::point(leg.lgd))
                };
                let clamped = iv_certify_max_zero(raw_iv);
                if matches!(clamped, Iv::Uncertified) {
                    return Iv::Uncertified;
                }
                let scaled = clamped.mul(Iv::point(leg.w_mat));
                rem_short[leg.seniority_rank] = rem_short[leg.seniority_rank].add(scaled);
            }

            for l in (0..4).rev() {
                for s in (0..=l).rev() {
                    let (Iv::Finite { lo: l_lo, hi: l_hi }, Iv::Finite { lo: s_lo, hi: s_hi }) =
                        (rem_long[l], rem_short[s])
                    else {
                        return Iv::Uncertified;
                    };
                    if l_hi == 0.0 || s_hi == 0.0 {
                        continue;
                    }
                    if l_lo > s_hi {
                        rem_long[l] = match rem_long[l].sub(rem_short[s]) {
                            Iv::Finite { lo, hi } => Iv::raw(lo.max(0.0), hi),
                            Iv::Uncertified => return Iv::Uncertified,
                        };
                        rem_short[s] = Iv::point(0.0);
                    } else if s_lo > l_hi {
                        rem_short[s] = match rem_short[s].sub(rem_long[l]) {
                            Iv::Finite { lo, hi } => Iv::raw(lo.max(0.0), hi),
                            Iv::Uncertified => return Iv::Uncertified,
                        };
                        rem_long[l] = Iv::point(0.0);
                    } else if l_lo == l_hi && s_lo == s_hi && l_lo == s_lo {
                        rem_long[l] = Iv::point(0.0);
                        rem_short[s] = Iv::point(0.0);
                    } else {
                        return Iv::Uncertified;
                    }
                }
            }

            let net_long = rem_long[0]
                .add(rem_long[1])
                .add(rem_long[2])
                .add(rem_long[3]);
            let net_abs_short = rem_short[0]
                .add(rem_short[1])
                .add(rem_short[2])
                .add(rem_short[3]);
            let rw_iv = Iv::point(obligor.default_risk_weight);
            sum_long = sum_long.add(net_long);
            sum_abs_short = sum_abs_short.add(net_abs_short);
            weighted_long = weighted_long.add(net_long.mul(rw_iv));
            weighted_short = weighted_short.add(net_abs_short.mul(rw_iv));
        }

        let denom = sum_long.add(sum_abs_short);
        let wts = match denom {
            Iv::Finite { lo: 0.0, hi: 0.0 } => Iv::point(0.0),
            Iv::Finite { lo, .. } if lo > 0.0 => match sum_long.div(denom) {
                Iv::Finite { lo: wlo, hi: whi } => Iv::raw(wlo.max(0.0), whi.min(1.0)),
                Iv::Uncertified => return Iv::Uncertified,
            },
            _ => return Iv::Uncertified,
        };
        let raw_bucket = weighted_long.sub(wts.mul(weighted_short));
        let bucket_drc = iv_certify_max_zero(raw_bucket);
        if matches!(bucket_drc, Iv::Uncertified) {
            return Iv::Uncertified;
        }
        total_drc = total_drc.add(bucket_drc);
    }

    total_drc
}

fn iv_qccp_k_cm<const Q: usize>(
    p: &PreparedFrtbDrcClearingBnb<Q>,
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
struct SubtreeBounds {
    route_cap_lo: f64,
    #[cfg(test)]
    route_cap_hi: f64,
    obj_lo: f64,
    #[cfg(test)]
    obj_hi: f64,
}

fn iv_eval_subtree<const Q: usize>(
    p: &PreparedFrtbDrcClearingBnb<Q>,
    block: BlockCoords,
    h_range: Range<usize>,
    a_range: Range<usize>,
    f_range: Range<usize>,
    scratch: &mut IvScratch,
) -> Option<SubtreeBounds> {
    let route = p.axes.routes[block.route_idx];
    let book = p.axes.books[block.book_idx];
    let compression_lot = p.axes.compression_lots[block.lot_idx];
    let ov_topo = &p.overlay_topologies[block.overlay_idx];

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
    let drc_charge = iv_drc_charge(p, ov_topo, comp_scale, book_scale, &scratch.u_hull);
    let market_risk_iv = sbm_charge.add(Iv::point(p.base_rrao_total)).add(drc_charge);
    let route_cap = if route == QccpClearingFrtbRoute::Qccp {
        let k_cm = iv_qccp_k_cm(p, comp_scale, a_range, f_range, scratch);
        market_risk_iv.add(k_cm)
    } else {
        market_risk_iv
    };
    let obj = route_cap.add(hedge_quad_iv).add(Iv::point(
        comp_cost + book_cost + ov_topo.execution_carry_cost,
    ));
    match (route_cap, obj) {
        (Iv::Finite { lo: r_lo, hi: r_hi }, Iv::Finite { lo: o_lo, hi: o_hi }) => {
            #[cfg(not(test))]
            let _ = (r_hi, o_hi);
            Some(SubtreeBounds {
                route_cap_lo: r_lo,
                #[cfg(test)]
                route_cap_hi: r_hi,
                obj_lo: o_lo,
                #[cfg(test)]
                obj_hi: o_hi,
            })
        }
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
        p: &PreparedFrtbDrcClearingBnb<Q>,
        rank: usize,
    ) -> Result<(), FrtbDrcClearingBnbError> {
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
                enclosures,
            } => {
                if let Some(ref inc) = self.best
                    && canon_f64_cmp(enclosures.obj_bound.lo(), inc.objective_value)
                        == Ordering::Greater
                {
                    self.fold_lo(enclosures.obj_bound.lo());
                    self.pruned += 1;
                    return Ok(());
                }
                let candidate = lift_scalar_to_dual_leaf(p, decision, numbers, enclosures)?;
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
        p: &PreparedFrtbDrcClearingBnb<Q>,
        block: BlockCoords,
        h_range: Range<usize>,
        a_range: Range<usize>,
        f_range: Range<usize>,
    ) -> Result<(), FrtbDrcClearingBnbError> {
        let total_leaves = h_range.len() * a_range.len() * f_range.len();
        if total_leaves == 0 {
            return Ok(());
        }
        if total_leaves == 1 {
            let rank = encode_indices(p, block, h_range.start, a_range.start, f_range.start);
            return self.visit_leaf(p, rank);
        }

        let min_rank = encode_indices(p, block, h_range.start, a_range.start, f_range.start);
        let max_rank = encode_indices(p, block, h_range.end - 1, a_range.end - 1, f_range.end - 1);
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

struct SearchSummary<const Q: usize> {
    searched: usize,
    priced: usize,
    pruned: usize,
    uncertified: usize,
    status: QccpClearingFrtbSearchStatus,
    best: Option<Box<Leaf<Q>>>,
    global_lo: Option<f64>,
}

#[inline(never)]
fn finalize_report<const Q: usize>(
    p: &PreparedFrtbDrcClearingBnb<Q>,
    summary: SearchSummary<Q>,
) -> Result<FrtbDrcClearingBnbReport<Q>, FrtbDrcClearingBnbError> {
    let winner = summary.best.map(|b| into_winner(*b));
    let incumbent_enclosure = winner.as_ref().map(|w| w.interval_proof);
    Ok(FrtbDrcClearingBnbReport {
        context: p.context.clone(),
        proof_scope: FRTB_DRC_CLEARING_PROOF_SCOPE,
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
    })
}

#[inline(never)]
fn run_full_grid_bnb_search<const Q: usize>(
    p: &PreparedFrtbDrcClearingBnb<Q>,
) -> Result<SearchSummary<Q>, FrtbDrcClearingBnbError> {
    let mut blocks: Vec<(usize, usize, usize, usize, f64)> = Vec::with_capacity(
        p.axes.routes.len()
            * p.axes.books.len()
            * p.axes.compression_lots.len()
            * p.axes.drc_hedge_overlays.len(),
    );
    let mut best_probe: Option<(usize, FrtbDrcClearingDecision, f64)> = None;

    for r_idx in 0..p.axes.routes.len() {
        for b_idx in 0..p.axes.books.len() {
            for l_idx in 0..p.axes.compression_lots.len() {
                for o_idx in 0..p.axes.drc_hedge_overlays.len() {
                    let block = BlockCoords {
                        route_idx: r_idx,
                        book_idx: b_idx,
                        lot_idx: l_idx,
                        overlay_idx: o_idx,
                    };
                    let probe_rank = encode_indices(p, block, p.best_hedge_idx, 0, 0);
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
                    blocks.push((r_idx, b_idx, l_idx, o_idx, block_score));
                }
            }
        }
    }

    blocks.sort_by(|a, b| {
        canon_f64_cmp(a.4, b.4)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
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
    for &(route_idx, book_idx, lot_idx, overlay_idx, _) in &blocks {
        state.search_subtree(
            p,
            BlockCoords {
                route_idx,
                book_idx,
                lot_idx,
                overlay_idx,
            },
            0..nh,
            0..na,
            0..nf,
        )?;
    }

    let status = if state.best.is_some() {
        QccpClearingFrtbSearchStatus::GlobalGridOptimum
    } else {
        QccpClearingFrtbSearchStatus::InfeasibleGrid
    };
    Ok(SearchSummary {
        searched: p.cardinality,
        priced: state.priced,
        pruned: state.pruned,
        uncertified: 0,
        status,
        best: state.best,
        global_lo: state.global_lo,
    })
}

#[inline(never)]
fn solve_full_grid_bnb<const Q: usize>(
    p: &PreparedFrtbDrcClearingBnb<Q>,
) -> Result<FrtbDrcClearingBnbReport<Q>, FrtbDrcClearingBnbError> {
    let summary = run_full_grid_bnb_search(p)?;
    finalize_report(p, summary)
}

#[inline(never)]
fn run_prefix_search<const Q: usize>(
    p: &PreparedFrtbDrcClearingBnb<Q>,
    budget: usize,
    bnb: bool,
) -> Result<SearchSummary<Q>, FrtbDrcClearingBnbError> {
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
                enclosures,
            } => {
                if bnb
                    && let Some(ref inc) = best
                    && canon_f64_cmp(enclosures.obj_bound.lo(), inc.objective_value)
                        == Ordering::Greater
                {
                    let lo = enclosures.obj_bound.lo();
                    global_lo = Some(global_lo.map_or(lo, |g| g.min(lo)));
                    pruned += 1;
                    continue;
                }
                let candidate = lift_scalar_to_dual_leaf(p, decision, numbers, enclosures)?;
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
        QccpClearingFrtbSearchStatus::BudgetLimited
    } else if best.is_some() {
        QccpClearingFrtbSearchStatus::GlobalGridOptimum
    } else {
        QccpClearingFrtbSearchStatus::InfeasibleGrid
    };
    Ok(SearchSummary {
        searched,
        priced,
        pruned,
        uncertified,
        status,
        best,
        global_lo,
    })
}

#[inline(never)]
fn solve_prefix<const Q: usize>(
    p: &PreparedFrtbDrcClearingBnb<Q>,
    budget: usize,
    bnb: bool,
) -> Result<FrtbDrcClearingBnbReport<Q>, FrtbDrcClearingBnbError> {
    let summary = run_prefix_search(p, budget, bnb)?;
    finalize_report(p, summary)
}

#[inline(never)]
pub fn solve_frtb_drc_clearing_exhaustive<const Q: usize>(
    prepared: &PreparedFrtbDrcClearingBnb<Q>,
    budget: usize,
) -> Result<FrtbDrcClearingBnbReport<Q>, FrtbDrcClearingBnbError> {
    solve_prefix(prepared, budget, false)
}

#[inline(never)]
pub fn solve_frtb_drc_clearing_bnb<const Q: usize>(
    prepared: &PreparedFrtbDrcClearingBnb<Q>,
    budget: usize,
) -> Result<FrtbDrcClearingBnbReport<Q>, FrtbDrcClearingBnbError> {
    if budget >= prepared.cardinality {
        solve_full_grid_bnb(prepared)
    } else {
        solve_prefix(prepared, budget, true)
    }
}

#[inline(never)]
fn validate_report<const Q: usize>(
    r: &FrtbDrcClearingBnbReport<Q>,
) -> Result<(), FrtbDrcClearingBnbError> {
    if r.proof_scope != FRTB_DRC_CLEARING_PROOF_SCOPE
        || r.full_cardinality == 0
        || r.searched_prefix > r.full_cardinality
        || r.priced_leaves + r.pruned_leaves > r.searched_prefix
    {
        return invalid("invalid report accounting or proof scope");
    }
    match r.status {
        QccpClearingFrtbSearchStatus::GlobalGridOptimum
        | QccpClearingFrtbSearchStatus::InfeasibleGrid
            if r.searched_prefix != r.full_cardinality
                || r.priced_leaves + r.pruned_leaves != r.full_cardinality
                || r.uncertified_nodes != 0 =>
        {
            return invalid("global report has incomplete search accounting");
        }
        QccpClearingFrtbSearchStatus::BudgetLimited if r.searched_prefix == r.full_cardinality => {
            return invalid("budget-limited report searched the complete grid");
        }
        _ => {}
    }
    if matches!(r.status, QccpClearingFrtbSearchStatus::GlobalGridOptimum) && r.winner.is_none() {
        return invalid("global optimum report has no winner");
    }
    if matches!(r.status, QccpClearingFrtbSearchStatus::InfeasibleGrid) && r.winner.is_some() {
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
        let drc_finite = w.drc.total_drc.all_lanes_finite()
            && w.drc.total_rwa.all_lanes_finite()
            && w.drc.positions.iter().all(|p| {
                p.raw_jtd.all_lanes_finite()
                    && p.gross_jtd.all_lanes_finite()
                    && p.maturity_scaled_jtd.all_lanes_finite()
            })
            && w.drc.obligors.iter().all(|o| {
                o.gross_long_jtd.all_lanes_finite()
                    && o.gross_abs_short_jtd.all_lanes_finite()
                    && o.net_long_jtd.all_lanes_finite()
                    && o.net_abs_short_jtd.all_lanes_finite()
            })
            && w.drc.buckets.iter().all(|b| {
                b.sum_long_jtd.all_lanes_finite()
                    && b.sum_abs_short_jtd.all_lanes_finite()
                    && b.hedge_benefit_ratio_wts.all_lanes_finite()
                    && b.weighted_long_jtd.all_lanes_finite()
                    && b.weighted_short_jtd.all_lanes_finite()
                    && b.raw_drc.all_lanes_finite()
                    && b.drc_charge.all_lanes_finite()
            });
        if !w.objective.all_lanes_finite()
            || !w.market_risk_capital.all_lanes_finite()
            || !w.drc_gross_long_jtd.all_lanes_finite()
            || !w.drc_gross_abs_short_jtd.all_lanes_finite()
            || !sbm_finite
            || !drc_finite
            || !w.interval_proof.contains(w.objective.val())
            || !w
                .market_risk_enclosure
                .contains(w.market_risk_capital.val())
            || !w.drc_enclosure.contains(w.drc.total_drc.val())
            || w.qccp.as_ref().is_some_and(|q| {
                !q.k_ccp.all_lanes_finite()
                    || !q.total_trade_exposure_capital.all_lanes_finite()
                    || !q.total_default_fund_capital.all_lanes_finite()
                    || !q.uncapped_k_cm.all_lanes_finite()
                    || !q.total_k_cm.all_lanes_finite()
                    || q.non_qccp_cap
                        .as_ref()
                        .is_some_and(|cap| !cap.all_lanes_finite())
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
        match w.decision.route {
            QccpClearingFrtbRoute::Bilateral => {
                if w.qccp.is_some()
                    || w.qccp_capital.is_some()
                    || w.qccp_enclosure.is_some()
                    || w.cap_status != QccpClearingFrtbCapStatus::NotApplicable
                {
                    return invalid("bilateral winner carries unexpected QCCP state");
                }
            }
            QccpClearingFrtbRoute::Qccp => {
                let Some(ref q) = w.qccp_capital else {
                    return invalid("QCCP winner missing qccp_capital");
                };
                if w.qccp.is_none()
                    || !q.all_lanes_finite()
                    || w.qccp_enclosure.is_none_or(|e| !e.contains(q.val()))
                {
                    return invalid("QCCP capital enclosure failed");
                }
            }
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

fn compare_drc<const Q: usize>(
    a: &FrtbDrcReport<Dual2<Q>>,
    b: &FrtbDrcReport<Dual2<Q>>,
    max_diff: &mut f64,
    bits: &mut bool,
) {
    *bits &= a.profile == b.profile
        && a.non_differentiable == b.non_differentiable
        && a.kinks == b.kinks
        && a.positions.len() == b.positions.len()
        && a.obligors.len() == b.obligors.len()
        && a.buckets.len() == b.buckets.len();
    compare_jet(&a.total_drc, &b.total_drc, max_diff, bits);
    compare_jet(&a.total_rwa, &b.total_rwa, max_diff, bits);
    for (x, y) in a.positions.iter().zip(b.positions.iter()) {
        *bits &= x.position_id == y.position_id
            && x.obligor_id == y.obligor_id
            && x.bucket == y.bucket
            && x.seniority == y.seniority
            && x.is_long == y.is_long
            && canonical_f64_bits(x.lgd) == canonical_f64_bits(y.lgd)
            && canonical_f64_bits(x.maturity_weight) == canonical_f64_bits(y.maturity_weight);
        compare_jet(&x.raw_jtd, &y.raw_jtd, max_diff, bits);
        compare_jet(&x.gross_jtd, &y.gross_jtd, max_diff, bits);
        compare_jet(
            &x.maturity_scaled_jtd,
            &y.maturity_scaled_jtd,
            max_diff,
            bits,
        );
    }
    for (x, y) in a.obligors.iter().zip(b.obligors.iter()) {
        *bits &= x.bucket == y.bucket
            && x.obligor_id == y.obligor_id
            && x.credit_quality == y.credit_quality
            && x.sovereign_zero_rw_exempt == y.sovereign_zero_rw_exempt
            && canonical_f64_bits(x.default_risk_weight)
                == canonical_f64_bits(y.default_risk_weight);
        compare_jet(&x.gross_long_jtd, &y.gross_long_jtd, max_diff, bits);
        compare_jet(
            &x.gross_abs_short_jtd,
            &y.gross_abs_short_jtd,
            max_diff,
            bits,
        );
        compare_jet(&x.net_long_jtd, &y.net_long_jtd, max_diff, bits);
        compare_jet(&x.net_abs_short_jtd, &y.net_abs_short_jtd, max_diff, bits);
    }
    for (x, y) in a.buckets.iter().zip(b.buckets.iter()) {
        *bits &= x.bucket == y.bucket;
        compare_jet(&x.sum_long_jtd, &y.sum_long_jtd, max_diff, bits);
        compare_jet(&x.sum_abs_short_jtd, &y.sum_abs_short_jtd, max_diff, bits);
        compare_jet(
            &x.hedge_benefit_ratio_wts,
            &y.hedge_benefit_ratio_wts,
            max_diff,
            bits,
        );
        compare_jet(&x.weighted_long_jtd, &y.weighted_long_jtd, max_diff, bits);
        compare_jet(&x.weighted_short_jtd, &y.weighted_short_jtd, max_diff, bits);
        compare_jet(&x.raw_drc, &y.raw_drc, max_diff, bits);
        compare_jet(&x.drc_charge, &y.drc_charge, max_diff, bits);
    }
}

#[inline(never)]
pub fn compare_frtb_drc_clearing_reports<const Q: usize>(
    baseline: &FrtbDrcClearingBnbReport<Q>,
    optimized: &FrtbDrcClearingBnbReport<Q>,
) -> Result<FrtbDrcClearingParity, FrtbDrcClearingBnbError> {
    validate_report(baseline)?;
    validate_report(optimized)?;
    if baseline.status == QccpClearingFrtbSearchStatus::BudgetLimited
        || optimized.status == QccpClearingFrtbSearchStatus::BudgetLimited
    {
        return Err(FrtbDrcClearingBnbError::UncertifiedBound(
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
        return Ok(FrtbDrcClearingParity {
            parity_diff: if optimized.winner.is_none() {
                0.0
            } else {
                f64::INFINITY
            },
            financial_bits_equal: optimized.winner.is_none(),
        });
    };
    let Some(b) = optimized.winner.as_ref() else {
        return Ok(FrtbDrcClearingParity {
            parity_diff: f64::INFINITY,
            financial_bits_equal: false,
        });
    };
    let mut max_diff: f64 = 0.0;
    let mut bits = true;
    compare_jet(&a.objective, &b.objective, &mut max_diff, &mut bits);
    compare_jet(
        &a.market_risk_capital,
        &b.market_risk_capital,
        &mut max_diff,
        &mut bits,
    );
    compare_jet(
        &a.drc_gross_long_jtd,
        &b.drc_gross_long_jtd,
        &mut max_diff,
        &mut bits,
    );
    compare_jet(
        &a.drc_gross_abs_short_jtd,
        &b.drc_gross_abs_short_jtd,
        &mut max_diff,
        &mut bits,
    );
    compare_sbm(&a.sbm, &b.sbm, &mut max_diff, &mut bits);
    compare_drc(&a.drc, &b.drc, &mut max_diff, &mut bits);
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
        a.market_risk_enclosure.lo(),
        b.market_risk_enclosure.lo(),
        &mut max_diff,
        &mut bits,
    );
    compare_f64(
        a.market_risk_enclosure.hi(),
        b.market_risk_enclosure.hi(),
        &mut max_diff,
        &mut bits,
    );
    compare_f64(
        a.drc_enclosure.lo(),
        b.drc_enclosure.lo(),
        &mut max_diff,
        &mut bits,
    );
    compare_f64(
        a.drc_enclosure.hi(),
        b.drc_enclosure.hi(),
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
    Ok(FrtbDrcClearingParity {
        parity_diff: max_diff,
        financial_bits_equal: bits && max_diff == 0.0,
    })
}

#[inline(never)]
pub fn evaluate_frtb_drc_clearing_decision<const Q: usize>(
    prepared: &PreparedFrtbDrcClearingBnb<Q>,
    rank: usize,
) -> Result<Option<FrtbDrcClearingWinner<Q>>, FrtbDrcClearingBnbError> {
    Ok(evaluate_leaf(prepared, rank)?.map(|b| into_winner(*b)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cb_ascot_xva::qccp_clearing_frtb_bnb::QccpClearingQuoteCoordinate;
    use ql_time::Date;
    use ql_xva::FrtbSbmRiskClass;

    #[test]
    fn subtree_interval_enclosures_contain_every_leaf_across_sub_boxes() {
        let spec = FrtbDrcClearingBnbSpec::<2> {
            context: QccpClearingFrtbContext {
                as_of: Date::from_ymd(2026, 3, 2).unwrap(),
                scenario_tag: "Medium".into(),
                reporting_currency: "USD".into(),
                parameter_version: "mar22".into(),
                quotes: vec![
                    QccpClearingQuoteCoordinate {
                        id: "q0".into(),
                        raw_value: 0.01,
                        unit: 0.0001,
                        display_bump: 1.0,
                    },
                    QccpClearingQuoteCoordinate {
                        id: "q1".into(),
                        raw_value: 0.015,
                        unit: 0.0001,
                        display_bump: 1.0,
                    },
                ],
            },
            sbm: FrtbSbmSpec {
                profile: FrtbSbmRegulatoryProfile::BaselMar21,
                buckets: vec![FrtbSbmBucket {
                    risk_class: FrtbSbmRiskClass::CsrNonSec,
                    bucket_id: 1,
                    delta_sensitivities: vec![8.0, -3.0],
                    delta_risk_weights: vec![0.03, 0.04],
                    vega_sensitivities: vec![1.2, 0.7],
                    vega_risk_weights: vec![0.25, 0.25],
                    curvature_up_pnl: vec![-0.05, -0.02],
                    curvature_down_pnl: vec![-0.08, -0.04],
                    curvature_shock_weights: vec![0.03, 0.04],
                    intra_bucket_corr: vec![1.0, 0.5, 0.5, 1.0],
                }],
                inter_bucket_corr: vec![],
                exotic_residual_notionals: vec![20.0],
                other_residual_notionals: vec![40.0],
            },
            drc: FrtbDrcSpec {
                profile: FrtbDrcRegulatoryProfile::BaselMar22,
                positions: vec![
                    FrtbDrcPosition {
                        position_id: "cb-long".into(),
                        obligor_id: "corp-a".into(),
                        bucket: FrtbDrcBucket::Corporates,
                        credit_quality: FrtbDrcCreditQuality::Bb,
                        sovereign_zero_rw_exempt: false,
                        maturity_years: 0.8,
                        instrument: FrtbDrcInstrumentKind::ConvertibleBond {
                            is_long: true,
                            debt_seniority: FrtbDrcSeniority::SeniorDebt,
                            face_notional: 100.0,
                            dirty_market_value: 118.0,
                            embedded_conversion_option_value: 22.0,
                        },
                    },
                    FrtbDrcPosition {
                        position_id: "eq-long".into(),
                        obligor_id: "corp-b".into(),
                        bucket: FrtbDrcBucket::Corporates,
                        credit_quality: FrtbDrcCreditQuality::Bbb,
                        sovereign_zero_rw_exempt: false,
                        maturity_years: 1.0,
                        instrument: FrtbDrcInstrumentKind::CashEquity {
                            is_long: true,
                            market_value: 50.0,
                            quarter_year_horizon: false,
                        },
                    },
                ],
            },
            drc_overlays: vec![
                FrtbDrcHedgeOverlay {
                    overlay_id: "unhedged".into(),
                    legs: vec![],
                    execution_carry_cost: 0.0,
                },
                FrtbDrcHedgeOverlay {
                    overlay_id: "partial-eq-put".into(),
                    legs: vec![FrtbDrcHedgeLegSpec {
                        leg_id: "put-a".into(),
                        obligor_id: "corp-a".into(),
                        bucket: FrtbDrcBucket::Corporates,
                        credit_quality: FrtbDrcCreditQuality::Bb,
                        sovereign_zero_rw_exempt: false,
                        seniority: FrtbDrcSeniority::Equity,
                        maturity_years: 0.8,
                        protection_notional: 30.0,
                    }],
                    execution_carry_cost: 0.25,
                },
            ],
            qccp: QccpSpec {
                profile: QccpRegulatoryProfile::BaselCre54,
                accounts: vec![
                    QccpAccountEad {
                        account_id: "house".into(),
                        member_id: "cm-1".into(),
                        identity: QccpSubAccountIdentity::House,
                        ead: 80.0,
                        client_protection: None,
                    },
                    QccpAccountEad {
                        account_id: "client".into(),
                        member_id: "cm-1".into(),
                        identity: QccpSubAccountIdentity::Client,
                        ead: 60.0,
                        client_protection: Some(QccpClientProtection::Unprotected),
                    },
                ],
                default_funds: vec![QccpDefaultFund {
                    member_id: "cm-1".into(),
                    member_prefunded: 12.0,
                    ccp_own_prefunded: 20.0,
                }],
                non_qccp_cap: None,
            },
            axes: FrtbDrcClearingAxes {
                routes: vec![
                    QccpClearingFrtbRoute::Bilateral,
                    QccpClearingFrtbRoute::Qccp,
                ],
                books: vec![QccpClearingFrtbBook::Trading, QccpClearingFrtbBook::Banking],
                compression_lots: vec![0, 1],
                drc_hedge_overlays: vec![0, 1],
                quote_hedges: vec![vec![0.0, 0.0], vec![0.01, 0.01], vec![0.03, 0.02]],
                client_account_routes: vec![None, Some(1)],
                default_fund_routes: vec![0],
            },
            capital_cap: None,
        };

        let p = prepare_frtb_drc_clearing_bnb(&spec).unwrap();
        let mut scratch = IvScratch::new(2);
        let mut certified_boxes = 0usize;

        for r_idx in 0..p.axes.routes.len() {
            for b_idx in 0..p.axes.books.len() {
                for l_idx in 0..p.axes.compression_lots.len() {
                    for o_idx in 0..p.axes.drc_hedge_overlays.len() {
                        let block = BlockCoords {
                            route_idx: r_idx,
                            book_idx: b_idx,
                            lot_idx: l_idx,
                            overlay_idx: o_idx,
                        };
                        for h0 in 0..p.axes.quote_hedges.len() {
                            for h1 in (h0 + 1)..=p.axes.quote_hedges.len() {
                                for a0 in 0..p.axes.client_account_routes.len() {
                                    for a1 in (a0 + 1)..=p.axes.client_account_routes.len() {
                                        if let Some(bounds) = iv_eval_subtree(
                                            &p,
                                            block,
                                            h0..h1,
                                            a0..a1,
                                            0..1,
                                            &mut scratch,
                                        ) {
                                            certified_boxes += 1;
                                            for h in h0..h1 {
                                                for a in a0..a1 {
                                                    let rank = encode_indices(&p, block, h, a, 0);
                                                    let dec = decode(&p, rank);
                                                    let leaf = eval_leaf_generic::<f64, 2>(
                                                        &p,
                                                        &dec,
                                                        |raw, _| raw,
                                                    )
                                                    .unwrap();
                                                    assert!(
                                                        bounds.route_cap_lo
                                                            <= leaf.jets.route_capital
                                                            && leaf.jets.route_capital
                                                                <= bounds.route_cap_hi,
                                                        "route_capital={} outside [{}, {}]",
                                                        leaf.jets.route_capital,
                                                        bounds.route_cap_lo,
                                                        bounds.route_cap_hi
                                                    );
                                                    assert!(
                                                        bounds.obj_lo <= leaf.jets.objective
                                                            && leaf.jets.objective <= bounds.obj_hi,
                                                        "objective={} outside [{}, {}]",
                                                        leaf.jets.objective,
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
        assert!(certified_boxes > 100);
    }
}
