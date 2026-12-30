//! Continuous-auction price cages, market-maker quote bands, and 4D `(stock, ETF, inventory, queue)` PIDE.
//!
//! Preparation freezes discrete grid, cage, and sparse transition topology so continuous
//! evaluations remain generic over [`ql_ad::Real`] (`f64`, [`Dual`], [`Dual2`]).

use crate::errors::CbPricingError;
use crate::market::ConvertibleMarketSnapshot;
use ql_ad::{Dual, Dual2, Real};
use ql_time::Date;

pub type W17Jet = Dual<32>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W17Venue {
    Sse,
    Szse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W17AuctionPhase {
    Closed,
    Opening,
    Continuous,
    Lunch,
    Reopening,
    Closing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W17QueueSide {
    Bid,
    Ask,
    Creation,
    Redemption,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W17SecurityClass {
    Cb,
    StockMainBoard,
    StockStarChiNext,
    Etf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W17OrderSide {
    Buy,
    Sell,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W17BenchmarkQuoteTicks {
    pub best_bid_ticks: i64,
    pub best_ask_ticks: i64,
    pub last_trade_ticks: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W17DerivativeReason {
    Smooth,
    CageTie,
    QuoteTie,
    QueueExhaustion,
    IntegerLot,
    PhaseBoundary,
    ExerciseTie,
    InterpolationKnot,
    NumericalSupport,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct W17PriceCageRule {
    pub effective_from: Date,
    pub security_class: W17SecurityClass,
    pub percent_bps: u32,
    pub minimum_ticks: i64,
    pub tick_size: f64,
    pub sse_etf_cage_exempt: bool,
}

impl Default for W17PriceCageRule {
    fn default() -> Self {
        Self {
            effective_from: Date::from_ymd(2023, 4, 10).expect("valid effective date"),
            security_class: W17SecurityClass::Cb,
            percent_bps: 200,
            minimum_ticks: 10,
            tick_size: 0.001,
            sse_etf_cage_exempt: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W17PriceCage {
    pub lower_ticks: i64,
    pub upper_ticks: i64,
}

fn validate_rule(rule: W17PriceCageRule) -> Result<(), CbPricingError> {
    if rule.minimum_ticks < 0
        || rule.percent_bps > 10_000
        || !rule.tick_size.is_finite()
        || rule.tick_size <= 0.0
    {
        return Err(CbPricingError::InvalidRequest(
            "invalid price-cage rule".into(),
        ));
    }
    Ok(())
}

pub fn w17_price_cage(
    venue: W17Venue,
    rule: W17PriceCageRule,
    reference_ticks: i64,
) -> Result<W17PriceCage, CbPricingError> {
    validate_rule(rule)?;
    if reference_ticks <= 0 {
        return Err(CbPricingError::InvalidRequest(
            "invalid price-cage reference".into(),
        ));
    }
    if venue == W17Venue::Sse
        && rule.security_class == W17SecurityClass::Etf
        && rule.sse_etf_cage_exempt
    {
        return Ok(W17PriceCage {
            lower_ticks: 1,
            upper_ticks: i64::MAX / 4,
        });
    }
    let r = i128::from(reference_ticks);
    let pct = i128::from(rule.percent_bps);
    // With an integer reference, inward rounding on both sides amounts to
    // rounding the percentage width down before applying the minimum.
    let width = (r * pct / 10_000).max(i128::from(rule.minimum_ticks));
    let (lo, hi) = (r - width, r + width);
    if lo <= 0 || hi > i128::from(i64::MAX) {
        return Err(CbPricingError::InvalidRequest(
            "empty or unrepresentable price cage".into(),
        ));
    }
    Ok(W17PriceCage {
        lower_ticks: lo as i64,
        upper_ticks: hi as i64,
    })
}

pub fn w17_side_price_cage(
    venue: W17Venue,
    rule: W17PriceCageRule,
    side: W17OrderSide,
    book: W17BenchmarkQuoteTicks,
) -> Result<W17PriceCage, CbPricingError> {
    let reference = match side {
        W17OrderSide::Buy => [
            book.best_ask_ticks,
            book.best_bid_ticks,
            book.last_trade_ticks,
        ],
        W17OrderSide::Sell => [
            book.best_bid_ticks,
            book.best_ask_ticks,
            book.last_trade_ticks,
        ],
    }
    .into_iter()
    .find(|x| *x > 0)
    .ok_or_else(|| CbPricingError::InvalidRequest("missing positive auction benchmark".into()))?;
    w17_price_cage(venue, rule, reference)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct W17MarketMakerParams {
    pub half_spread_ticks: f64,
    pub inventory_skew_ticks: f64,
    pub inventory_min: f64,
    pub inventory_max: f64,
    pub quote_size: f64,
    pub cancel_rate: f64,
    pub fill_rate: f64,
    pub inventory_skew_size: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct W17QuoteBand<T> {
    pub bid_ticks: T,
    pub ask_ticks: T,
    pub bid_size: T,
    pub ask_size: T,
    pub branch_tie: bool,
    pub tied_lanes: u64,
    pub tie_reasons: Vec<W17DerivativeReason>,
}

fn push_unique_reason(reasons: &mut Vec<W17DerivativeReason>, reason: W17DerivativeReason) {
    if !reasons.contains(&reason) {
        reasons.push(reason);
    }
}

pub fn w17_market_maker_quote_band<T: Real>(
    venue: W17Venue,
    rule: W17PriceCageRule,
    reference_ticks: i64,
    inventory: T,
    params: W17MarketMakerParams,
) -> Result<W17QuoteBand<T>, CbPricingError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let cage = w17_price_cage(venue, rule, reference_ticks)?;
        if !params.half_spread_ticks.is_finite()
            || params.half_spread_ticks < 0.0
            || !params.inventory_skew_ticks.is_finite()
            || !params.inventory_min.is_finite()
            || !params.inventory_max.is_finite()
            || params.inventory_min > params.inventory_max
            || !params.quote_size.is_finite()
            || params.quote_size < 0.0
            || !params.inventory_skew_size.is_finite()
            || params.inventory_skew_size < 0.0
            || !params.cancel_rate.is_finite()
            || params.cancel_rate < 0.0
            || !params.fill_rate.is_finite()
            || params.fill_rate < 0.0
            || !inventory.all_lanes_finite()
            || inventory.val() < params.inventory_min - 1e-12
            || inventory.val() > params.inventory_max + 1e-12
        {
            return Err(CbPricingError::InvalidRequest(
                "invalid market-maker parameters or inventory".into(),
            ));
        }
        let mid = T::from_f64(reference_ticks as f64) + inventory * params.inventory_skew_ticks;
        let raw_bid = mid - params.half_spread_ticks;
        let raw_ask = mid + params.half_spread_ticks;
        let lo = T::from_f64(cage.lower_ticks as f64);
        let hi = T::from_f64(cage.upper_ticks as f64);

        let bid_tie =
            (raw_bid.val() - lo.val()).abs() <= 1e-12 || (raw_bid.val() - hi.val()).abs() <= 1e-12;
        let ask_tie =
            (raw_ask.val() - lo.val()).abs() <= 1e-12 || (raw_ask.val() - hi.val()).abs() <= 1e-12;
        let bid_clipped = raw_bid.val() < lo.val() || raw_bid.val() > hi.val();
        let ask_clipped = raw_ask.val() < lo.val() || raw_ask.val() > hi.val();
        let cage_branch = bid_tie || ask_tie || bid_clipped || ask_clipped;

        let bid = if raw_bid.val() < lo.val() {
            lo
        } else if raw_bid.val() > hi.val() {
            hi
        } else {
            raw_bid
        };
        let ask = if raw_ask.val() < lo.val() {
            lo
        } else if raw_ask.val() > hi.val() {
            hi
        } else {
            raw_ask
        };
        if bid.val() > ask.val() {
            return Err(CbPricingError::InvalidRequest("crossed quote band".into()));
        }

        let raw_bid_size = T::from_f64(params.quote_size) - inventory * params.inventory_skew_size;
        let raw_ask_size = T::from_f64(params.quote_size) + inventory * params.inventory_skew_size;
        let bid_size = if raw_bid_size.val() < 0.0 {
            T::zero()
        } else {
            raw_bid_size
        };
        let ask_size = if raw_ask_size.val() < 0.0 {
            T::zero()
        } else {
            raw_ask_size
        };

        if [raw_bid, raw_ask, raw_bid_size, raw_ask_size]
            .iter()
            .any(|x| !x.all_lanes_finite())
        {
            return Err(CbPricingError::NonFiniteResult);
        }
        let spread_tie = (raw_bid.val() - raw_ask.val()).abs()
            <= 8.0 * f64::EPSILON * (1.0 + raw_bid.val().abs().max(raw_ask.val().abs()))
            || (bid.val() - ask.val()).abs()
                <= 8.0 * f64::EPSILON * (1.0 + bid.val().abs().max(ask.val().abs()));
        let bid_size_zero_tie = bid_size.val().abs() <= 1e-12;
        let ask_size_zero_tie = ask_size.val().abs() <= 1e-12;
        let quote_tie = spread_tie || bid_size_zero_tie || ask_size_zero_tie;

        let mut reasons = Vec::new();
        let mut tied_lanes = 0u64;
        if cage_branch {
            push_unique_reason(&mut reasons, W17DerivativeReason::CageTie);
            if bid_tie || bid_clipped {
                tied_lanes |= raw_bid.nonzero_derivative_lane_mask();
            }
            if ask_tie || ask_clipped {
                tied_lanes |= raw_ask.nonzero_derivative_lane_mask();
            }
        }
        if quote_tie {
            push_unique_reason(&mut reasons, W17DerivativeReason::QuoteTie);
            if spread_tie {
                tied_lanes |= raw_bid.nonzero_derivative_lane_mask()
                    | raw_ask.nonzero_derivative_lane_mask()
                    | inventory.nonzero_derivative_lane_mask();
            }
            if bid_size_zero_tie {
                tied_lanes |= raw_bid_size.nonzero_derivative_lane_mask()
                    | inventory.nonzero_derivative_lane_mask();
            }
            if ask_size_zero_tie {
                tied_lanes |= raw_ask_size.nonzero_derivative_lane_mask()
                    | inventory.nonzero_derivative_lane_mask();
            }
        }
        if (cage_branch || quote_tie) && tied_lanes == 0 && inventory.has_nonzero_derivative_lanes()
        {
            tied_lanes = inventory.nonzero_derivative_lane_mask();
        }

        Ok(W17QuoteBand {
            bid_ticks: bid,
            ask_ticks: ask,
            bid_size,
            ask_size,
            branch_tie: cage_branch || quote_tie,
            tied_lanes,
            tie_reasons: reasons,
        })
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct W17State<T> {
    pub at: Date,
    pub phase: W17AuctionPhase,
    pub reference_ticks: i64,
    pub stock: T,
    pub etf_nav: T,
    pub bond: T,
    pub maker_inventory: T,
    pub bid_queue_ahead: T,
    pub ask_queue_ahead: T,
    pub creation_queue: T,
    pub redemption_queue: T,
    pub cash: T,
    pub stock_units: T,
    pub etf_units: T,
    pub creation_unit_size: u32,
    pub lot_size_units: u32,
    pub cash_substitution_per_unit: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct W17Coefficients<T> {
    pub stock_drift: T,
    pub etf_drift: T,
    pub stock_variance: T,
    pub etf_variance: T,
    pub stock_etf_covariance: T,
    pub rate: T,
    pub liquidity_oas: T,
    pub live_hazard: T,
    pub creation_intensity: T,
    pub redemption_intensity: T,
    pub bid_fill_intensity: T,
    pub ask_fill_intensity: T,
    pub cancel_intensity: T,
    pub inventory_penalty: T,
    pub recovery: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct W17JumpAtom<T> {
    pub probability: T,
    pub stock_multiplier: T,
    pub etf_multiplier: T,
    pub next_phase: W17AuctionPhase,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct W17QueueAtom<T> {
    pub probability: T,
    pub side: W17QueueSide,
    pub filled_units: T,
    pub cancelled_ahead: T,
    pub next_creation_queue: T,
    pub next_redemption_queue: T,
    pub integer_lots: u32,
}

pub trait W17K2Law {
    fn coefficient_knots(&self) -> Vec<Date> {
        Vec::new()
    }
    fn validate(&self, coordinates: &[W17Coordinate]) -> Result<(), CbPricingError>;
    fn coefficients<T: Real>(
        &self,
        state: &W17State<T>,
        x: &[T],
    ) -> Result<W17Coefficients<T>, CbPricingError>;
    fn jumps<T: Real>(
        &self,
        state: &W17State<T>,
        x: &[T],
    ) -> Result<Vec<W17JumpAtom<T>>, CbPricingError>;
    fn queue_atoms<T: Real>(
        &self,
        state: &W17State<T>,
        x: &[T],
    ) -> Result<Vec<W17QueueAtom<T>>, CbPricingError>;
}

#[derive(Clone, Debug, PartialEq)]
pub struct W17Coordinate {
    pub name: String,
    pub value: f64,
    pub bounds: (f64, f64),
}

#[derive(Clone, Debug, PartialEq)]
pub struct W17Numerics {
    pub stock_nodes: Vec<f64>,
    pub etf_nodes: Vec<f64>,
    pub inventory_nodes: Vec<f64>,
    pub queue_nodes: Vec<f64>,
    pub first_hit_seconds: u32,
    pub uniformization_envelope: f64,
    pub poisson_tail_tolerance: f64,
    pub moment_tolerance: f64,
    pub max_uniformization_terms: usize,
    pub max_states: usize,
    pub max_nonzeros: usize,
    pub max_work: u64,
}

pub struct W17K2Problem<'a, L> {
    pub market: &'a ConvertibleMarketSnapshot,
    pub venue: W17Venue,
    pub rule: W17PriceCageRule,
    pub initial: &'a W17State<f64>,
    pub coordinates: &'a [W17Coordinate],
    pub numerics: &'a W17Numerics,
    pub law: &'a L,
}

#[derive(Clone, Debug)]
pub struct W17Prepared {
    state_count: usize,
    dims: [usize; 4],
    cage: W17PriceCage,
    slab_dates: Vec<Date>,
    slab_dt: f64,
    frozen_support: Vec<Vec<usize>>,
    initial: W17State<f64>,
    venue: W17Venue,
    rule: W17PriceCageRule,
    numerics: W17Numerics,
    coordinates: Vec<W17Coordinate>,
}

#[derive(Clone, Debug)]
pub struct W17SparseGenerator<T> {
    pub off_diagonal: Vec<Vec<(usize, T)>>,
    pub default_hazard: Vec<T>,
    pub discount_rate: Vec<T>,
    pub recovery: Vec<T>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct W17Work {
    slabs: u64,
    sparse_products: u64,
    peak_states: usize,
}

impl W17Work {
    pub fn slabs(&self) -> u64 {
        self.slabs
    }
    pub fn sparse_products(&self) -> u64 {
        self.sparse_products
    }
    pub fn peak_states(&self) -> usize {
        self.peak_states
    }
}

#[derive(Clone, Debug)]
pub struct W17Sensitivity {
    pub column: usize,
    pub derivative: Option<f64>,
    pub left: Option<f64>,
    pub right: Option<f64>,
    pub reasons: Vec<W17DerivativeReason>,
}

#[derive(Clone, Debug)]
pub struct W17Diagnostics {
    pub max_probability_mass_error: f64,
    pub max_stock_moment_error: f64,
    pub max_etf_moment_error: f64,
    pub max_cross_moment_error: f64,
    pub max_queue_mass_error: f64,
    pub max_cash_ordering_error: f64,
    pub poisson_tail_bound: f64,
    pub cage_effect: f64,
    pub encountered_boundaries: Vec<W17DerivativeReason>,
}

#[derive(Clone, Debug)]
pub struct W17Report {
    pub value: f64,
    pub cash_component: f64,
    pub sensitivities: Vec<W17Sensitivity>,
    pub diagnostics: W17Diagnostics,
}

fn finite_nonnegative<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() >= 0.0
}

fn finite_scalar<T: Real>(x: T) -> bool {
    x.all_lanes_finite()
}

fn validate_generator<T: Real>(
    g: &W17SparseGenerator<T>,
    live: usize,
) -> Result<(), CbPricingError> {
    validate_probability_generator(g, live)?;
    if g.discount_rate.len() != live || g.recovery.len() != live {
        return Err(CbPricingError::InvalidRequest(
            "generator shape mismatch".into(),
        ));
    }
    if g.discount_rate.iter().any(|&r| !finite_scalar(r))
        || g.recovery
            .iter()
            .any(|&r| !finite_nonnegative(r) || r.val() > 1.0)
    {
        return Err(CbPricingError::InvalidInput(
            "invalid generator coefficient".into(),
        ));
    }
    Ok(())
}

fn validate_probability_generator<T: Real>(
    g: &W17SparseGenerator<T>,
    live: usize,
) -> Result<(), CbPricingError> {
    if g.off_diagonal.len() != live || g.default_hazard.len() != live {
        return Err(CbPricingError::InvalidRequest(
            "probability generator shape mismatch".into(),
        ));
    }
    for i in 0..live {
        if !finite_nonnegative(g.default_hazard[i]) {
            return Err(CbPricingError::InvalidInput(
                "invalid default hazard".into(),
            ));
        }
        for &(j, rate) in &g.off_diagonal[i] {
            if j >= live || j == i || !finite_nonnegative(rate) {
                return Err(CbPricingError::InvalidInput(
                    "invalid probability transition".into(),
                ));
            }
        }
    }
    Ok(())
}

fn validate_envelope<T: Real>(
    g: &W17SparseGenerator<T>,
    envelope: f64,
) -> Result<(), CbPricingError> {
    if !envelope.is_finite() || envelope <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "invalid uniformization envelope".into(),
        ));
    }
    for i in 0..g.off_diagonal.len() {
        let mut exit = g.default_hazard[i].val();
        for &(_, rate) in &g.off_diagonal[i] {
            exit += rate.val();
        }
        if !exit.is_finite() || exit > envelope + 16.0 * f64::EPSILON * envelope {
            return Err(CbPricingError::ResourceLimit(
                "uniformization envelope is below generator exit".into(),
            ));
        }
    }
    Ok(())
}

fn poisson_tail(lambda: f64, terms: usize) -> Result<f64, CbPricingError> {
    ql_math::try_incomplete_gamma_pq_f64(terms as f64, lambda)
        .map(|pair| pair.0)
        .map_err(|e| CbPricingError::Solver(format!("Poisson tail: {e}")))
}

// Keep P[N >= terms−1] on the last Markov power. For a large mean start
// near the mode, so an underflowed P[N=0] cannot erase the distribution.
fn poisson_weights(dt: f64, envelope: f64, terms: usize) -> Result<Vec<f64>, CbPricingError> {
    let mean = envelope * dt;
    if !mean.is_finite() || mean < 0.0 || terms < 2 {
        return Err(CbPricingError::InvalidRequest(
            "invalid uniformization controls".into(),
        ));
    }
    if mean <= 1.0 {
        return super::bond_halt_queue::short_poisson_weights(dt, envelope, terms).map_err(|e| {
            match e {
                super::W16K2Error::ResourceLimit => {
                    CbPricingError::ResourceLimit("Poisson weight allocation".into())
                }
                _ => CbPricingError::Solver(e.to_string()),
            }
        });
    }
    let last = terms - 1;
    let mode = (mean.floor() as usize).min(last - 1);
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(terms)
        .map_err(|_| CbPricingError::ResourceLimit("Poisson weight allocation".into()))?;
    weights.resize(last, 0.0);
    weights[mode] = 1.0;
    for k in (1..=mode).rev() {
        weights[k - 1] = weights[k] * (k as f64 / mean);
    }
    for k in mode + 1..last {
        weights[k] = weights[k - 1] * (mean / k as f64);
    }
    let (tail, body) = ql_math::try_incomplete_gamma_pq_f64(last as f64, mean)
        .map_err(|e| CbPricingError::Solver(format!("Poisson weights: {e}")))?;
    let scale = body / weights.iter().sum::<f64>();
    for w in &mut weights {
        *w *= scale;
    }
    weights.push(tail);
    Ok(weights)
}

#[inline]
fn state_index(dims: [usize; 4], is: usize, ie: usize, ii: usize, iq: usize) -> usize {
    (((is * dims[1] + ie) * dims[2]) + ii) * dims[3] + iq
}

#[inline]
fn state_coords(dims: [usize; 4], idx: usize) -> (usize, usize, usize, usize) {
    let iq = idx % dims[3];
    let r1 = idx / dims[3];
    let ii = r1 % dims[2];
    let r2 = r1 / dims[2];
    let ie = r2 % dims[1];
    let is = r2 / dims[1];
    (is, ie, ii, iq)
}

fn node_state_at<T: Real>(
    problem_initial: &W17State<f64>,
    at: Date,
    s: f64,
    e: f64,
    inv: f64,
    q: f64,
) -> W17State<T> {
    let ask_offset = (problem_initial.ask_queue_ahead - problem_initial.bid_queue_ahead).max(0.0);
    W17State {
        at,
        phase: problem_initial.phase,
        reference_ticks: problem_initial.reference_ticks,
        stock: T::from_f64(s),
        etf_nav: T::from_f64(e),
        bond: T::from_f64(problem_initial.bond),
        maker_inventory: T::from_f64(inv),
        bid_queue_ahead: T::from_f64(q),
        ask_queue_ahead: T::from_f64(q + ask_offset),
        creation_queue: T::from_f64(problem_initial.creation_queue.max(q)),
        redemption_queue: T::from_f64(problem_initial.redemption_queue.max(q)),
        cash: T::from_f64(problem_initial.cash),
        stock_units: T::from_f64(problem_initial.stock_units),
        etf_units: T::from_f64(problem_initial.etf_units),
        creation_unit_size: problem_initial.creation_unit_size,
        lot_size_units: problem_initial.lot_size_units,
        cash_substitution_per_unit: problem_initial.cash_substitution_per_unit,
    }
}

fn linear_weights_f64(nodes: &[f64], target: f64) -> [(usize, f64); 2] {
    if nodes.len() == 1 {
        return [(0, 1.0), (0, 0.0)];
    }
    let clamped = target.clamp(nodes[0], nodes[nodes.len() - 1]);
    let hi = nodes
        .partition_point(|&v| v < clamped)
        .clamp(1, nodes.len() - 1);
    let lo = hi - 1;
    let span = nodes[hi] - nodes[lo];
    let w = if span > 0.0 {
        ((clamped - nodes[lo]) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    [(lo, 1.0 - w), (hi, w)]
}

fn linear_weights_real<T: Real>(nodes: &[f64], target: T) -> ([(usize, T); 2], bool) {
    if nodes.len() == 1 {
        return ([(0, T::one()), (0, T::zero())], false);
    }
    let lo_bound = nodes[0];
    let hi_bound = nodes[nodes.len() - 1];
    let tv = target.val();
    let clamped = if tv <= lo_bound {
        T::from_f64(lo_bound)
    } else if tv >= hi_bound {
        T::from_f64(hi_bound)
    } else {
        target
    };
    let mut interior_knot = false;
    for &knot in &nodes[1..nodes.len() - 1] {
        if (tv - knot).abs() <= 1e-12 && target.has_nonzero_derivative_lanes() {
            interior_knot = true;
            break;
        }
    }
    let cv = clamped.val();
    let hi = nodes.partition_point(|&v| v < cv).clamp(1, nodes.len() - 1);
    let lo = hi - 1;
    let span = nodes[hi] - nodes[lo];
    let w = if span > 0.0 {
        (clamped - nodes[lo]) / span
    } else {
        T::zero()
    };
    let w_clamped = if w.val() < 0.0 {
        T::zero()
    } else if w.val() > 1.0 {
        T::one()
    } else {
        w
    };
    ([(lo, T::one() - w_clamped), (hi, w_clamped)], interior_knot)
}

fn add_edge<T: Real>(row: &mut Vec<(usize, T)>, src: usize, dst: usize, rate: T) {
    if dst == src {
        return;
    }
    match row.binary_search_by_key(&dst, |&(j, _)| j) {
        Ok(pos) => row[pos].1 += rate,
        Err(pos) => row.insert(pos, (dst, rate)),
    }
}

struct GeneratorDiagnostics {
    tied_lanes: u64,
    lane_reasons: [Vec<W17DerivativeReason>; 32],
    encountered_boundaries: Vec<W17DerivativeReason>,
    cage_effect: f64,
    max_stock_moment_error: f64,
    max_etf_moment_error: f64,
    max_cross_moment_error: f64,
    max_queue_mass_error: f64,
}

impl GeneratorDiagnostics {
    fn new() -> Self {
        Self {
            tied_lanes: 0,
            lane_reasons: core::array::from_fn(|_| Vec::new()),
            encountered_boundaries: Vec::new(),
            cage_effect: 0.0,
            max_stock_moment_error: 0.0,
            max_etf_moment_error: 0.0,
            max_cross_moment_error: 0.0,
            max_queue_mass_error: 0.0,
        }
    }

    fn mark(&mut self, reason: W17DerivativeReason, mask: u64) {
        push_unique_reason(&mut self.encountered_boundaries, reason);
        if mask != 0 {
            self.tied_lanes |= mask;
            for (lane, lane_reasons) in self.lane_reasons.iter_mut().enumerate() {
                if (mask & (1u64 << lane)) != 0 {
                    push_unique_reason(lane_reasons, reason);
                }
            }
        }
    }
}

struct BuiltSlab<T> {
    generator: W17SparseGenerator<T>,
    running_source: Vec<T>,
    diagnostics: GeneratorDiagnostics,
}

fn check_stencil_rate<T: Real>(rate: T) -> Result<T, CbPricingError> {
    if !rate.all_lanes_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    if rate.val() < -1e-12 {
        return Err(CbPricingError::Solver(
            "infeasible nonnegative moment-matched stencil on grid".into(),
        ));
    }
    if rate.val() < 0.0 {
        Ok(T::zero())
    } else {
        Ok(rate)
    }
}

fn build_slab_generator<L: W17K2Law, T: Real>(
    problem: &W17K2Problem<'_, L>,
    cage: W17PriceCage,
    dims: [usize; 4],
    frozen_support: Option<&[Vec<usize>]>,
    x: &[T],
    at: Date,
    slab_dt: f64,
) -> Result<BuiltSlab<T>, CbPricingError> {
    let [ns, ne, ni, nq] = dims;
    let n = ns * ne * ni * nq;
    let s_nodes = &problem.numerics.stock_nodes;
    let e_nodes = &problem.numerics.etf_nodes;
    let i_nodes = &problem.numerics.inventory_nodes;
    let q_nodes = &problem.numerics.queue_nodes;

    let ref_ticks = problem.initial.reference_ticks as f64;
    let lo_ratio = cage.lower_ticks as f64 / ref_ticks;
    let hi_ratio = cage.upper_ticks as f64 / ref_ticks;
    let s_ref = if problem.initial.stock > 0.0 {
        problem.initial.stock
    } else {
        ref_ticks * problem.rule.tick_size
    };
    let e_ref = if problem.initial.etf_nav > 0.0 {
        problem.initial.etf_nav
    } else {
        ref_ticks * problem.rule.tick_size
    };
    let s_cage_lo = (s_ref * lo_ratio).max(s_nodes[0]);
    let s_cage_hi = (s_ref * hi_ratio).min(s_nodes[ns - 1]);
    let etf_exempt = problem.venue == W17Venue::Sse && problem.rule.sse_etf_cage_exempt;
    let e_cage_lo = if etf_exempt {
        e_nodes[0]
    } else {
        (e_ref * lo_ratio).max(e_nodes[0])
    };
    let e_cage_hi = if etf_exempt {
        e_nodes[ne - 1]
    } else {
        (e_ref * hi_ratio).min(e_nodes[ne - 1])
    };

    let basket_alpha = if problem.initial.stock > 0.0
        && problem.initial.etf_nav >= problem.initial.cash_substitution_per_unit
    {
        (problem.initial.etf_nav - problem.initial.cash_substitution_per_unit)
            / problem.initial.stock
    } else {
        0.0
    };
    let q_scale = (problem.initial.lot_size_units.max(1)) as f64;

    let mut rows: Vec<Vec<(usize, T)>> = (0..n)
        .map(|idx| {
            if let Some(base) = frozen_support {
                base[idx].iter().map(|&dst| (dst, T::zero())).collect()
            } else {
                Vec::new()
            }
        })
        .collect();
    let mut default_hazard = Vec::with_capacity(n);
    let mut discount_rate = Vec::with_capacity(n);
    let mut recovery = Vec::with_capacity(n);
    let mut running_source = Vec::with_capacity(n);
    let mut diag = GeneratorDiagnostics::new();

    for (idx, row) in rows.iter_mut().enumerate() {
        let (is, ie, ii, iq) = state_coords(dims, idx);
        let s = s_nodes[is];
        let e = e_nodes[ie];
        let inv = i_nodes[ii];
        let q = q_nodes[iq];
        let state = node_state_at::<T>(problem.initial, at, s, e, inv, q);

        let c = problem.law.coefficients(&state, x)?;
        if !finite_scalar(c.stock_drift)
            || !finite_scalar(c.etf_drift)
            || !finite_scalar(c.rate)
            || !finite_scalar(c.liquidity_oas)
            || !finite_scalar(c.inventory_penalty)
            || !finite_scalar(c.stock_etf_covariance)
            || !finite_nonnegative(c.live_hazard)
            || !finite_nonnegative(c.creation_intensity)
            || !finite_nonnegative(c.redemption_intensity)
            || !finite_nonnegative(c.bid_fill_intensity)
            || !finite_nonnegative(c.ask_fill_intensity)
            || !finite_nonnegative(c.cancel_intensity)
            || !finite_nonnegative(c.stock_variance)
            || !finite_nonnegative(c.etf_variance)
            || !finite_nonnegative(c.recovery)
            || c.recovery.val() > 1.0
        {
            return Err(CbPricingError::InvalidInput(
                "invalid generator coefficient".into(),
            ));
        }
        let covariance_limit = c.stock_variance.val().sqrt() * c.etf_variance.val().sqrt();
        if c.stock_etf_covariance.val().abs() > covariance_limit * (1.0 + 8.0 * f64::EPSILON) {
            return Err(CbPricingError::Solver("covariance is not PSD".into()));
        }
        if (ns < 3 || ne < 3) && c.stock_etf_covariance.val().abs() > 1e-12 {
            return Err(CbPricingError::Solver(
                "nonzero stock-ETF covariance requires at least 3 stock and ETF nodes".into(),
            ));
        }

        let jumps = problem.law.jumps(&state, x)?;
        let queues = problem.law.queue_atoms(&state, x)?;

        let mut jump_p = T::zero();
        for a in &jumps {
            if !finite_nonnegative(a.probability)
                || !finite_nonnegative(a.stock_multiplier)
                || !finite_nonnegative(a.etf_multiplier)
            {
                return Err(CbPricingError::InvalidInput("invalid jump atom".into()));
            }
            if a.next_phase != state.phase && a.probability.val() > 0.0 {
                diag.mark(
                    W17DerivativeReason::PhaseBoundary,
                    a.probability.nonzero_derivative_lane_mask(),
                );
            }
            jump_p += a.probability;
        }
        if jump_p.val() > 1.0 + 1e-8 {
            return Err(CbPricingError::InvalidInput(
                "jump atom probabilities exceed one".into(),
            ));
        }

        let mut queue_p = T::zero();
        for a in &queues {
            if !finite_nonnegative(a.probability)
                || !finite_nonnegative(a.filled_units)
                || !finite_nonnegative(a.cancelled_ahead)
                || !finite_nonnegative(a.next_creation_queue)
                || !finite_nonnegative(a.next_redemption_queue)
            {
                return Err(CbPricingError::InvalidInput("invalid queue atom".into()));
            }
            queue_p += a.probability;
            let expected = a.integer_lots as f64 * state.lot_size_units as f64;
            if (a.filled_units.val() - expected).abs() > 1e-8
                || a.filled_units.has_nonzero_derivative_lanes()
            {
                return Err(CbPricingError::InvalidInput(
                    "queue atom violates integer lot".into(),
                ));
            }
        }
        if queue_p.val() > 1.0 + 1e-8 {
            return Err(CbPricingError::InvalidInput(
                "queue atom probabilities exceed one".into(),
            ));
        }

        // 1. Spatial (stock, ETF) correlated diffusion + drift stencil.
        let s_interior = is > 0 && is + 1 < ns;
        let e_interior = ie > 0 && ie + 1 < ne;
        if s_interior && e_interior {
            let hs_m = s - s_nodes[is - 1];
            let hs_p = s_nodes[is + 1] - s;
            let he_m = e - e_nodes[ie - 1];
            let he_p = e_nodes[ie + 1] - e;

            if c.stock_etf_covariance.val().abs() <= 1e-12
                && c.stock_etf_covariance.has_nonzero_derivative_lanes()
            {
                diag.mark(
                    W17DerivativeReason::NumericalSupport,
                    c.stock_etf_covariance.nonzero_derivative_lane_mask(),
                );
            }
            let (r_pp, r_mm, r_pm, r_mp) = if c.stock_etf_covariance.val() >= 0.0 {
                (
                    check_stencil_rate(c.stock_etf_covariance / (2.0 * hs_p * he_p))?,
                    check_stencil_rate(c.stock_etf_covariance / (2.0 * hs_m * he_m))?,
                    T::zero(),
                    T::zero(),
                )
            } else {
                let neg_cov = T::zero() - c.stock_etf_covariance;
                (
                    T::zero(),
                    T::zero(),
                    check_stencil_rate(neg_cov / (2.0 * hs_p * he_m))?,
                    check_stencil_rate(neg_cov / (2.0 * hs_m * he_p))?,
                )
            };

            let mu_s_diag = (r_pp + r_pm) * hs_p - (r_mm + r_mp) * hs_m;
            let v_s_diag = (r_pp + r_pm) * (hs_p * hs_p) + (r_mm + r_mp) * (hs_m * hs_m);
            let mu_s_rem = c.stock_drift - mu_s_diag;
            let v_s_rem = c.stock_variance - v_s_diag;
            let r_sp = check_stencil_rate((v_s_rem + mu_s_rem * hs_m) / (hs_p * (hs_p + hs_m)))?;
            let r_sm = check_stencil_rate((v_s_rem - mu_s_rem * hs_p) / (hs_m * (hs_p + hs_m)))?;

            let mu_e_diag = (r_pp + r_mp) * he_p - (r_mm + r_pm) * he_m;
            let v_e_diag = (r_pp + r_mp) * (he_p * he_p) + (r_mm + r_pm) * (he_m * he_m);
            let mu_e_rem = c.etf_drift - mu_e_diag;
            let v_e_rem = c.etf_variance - v_e_diag;
            let r_ep = check_stencil_rate((v_e_rem + mu_e_rem * he_m) / (he_p * (he_p + he_m)))?;
            let r_em = check_stencil_rate((v_e_rem - mu_e_rem * he_p) / (he_m * (he_p + he_m)))?;

            add_edge(row, idx, state_index(dims, is + 1, ie, ii, iq), r_sp);
            add_edge(row, idx, state_index(dims, is - 1, ie, ii, iq), r_sm);
            add_edge(row, idx, state_index(dims, is, ie + 1, ii, iq), r_ep);
            add_edge(row, idx, state_index(dims, is, ie - 1, ii, iq), r_em);
            add_edge(row, idx, state_index(dims, is + 1, ie + 1, ii, iq), r_pp);
            add_edge(row, idx, state_index(dims, is - 1, ie - 1, ii, iq), r_mm);
            add_edge(row, idx, state_index(dims, is + 1, ie - 1, ii, iq), r_pm);
            add_edge(row, idx, state_index(dims, is - 1, ie + 1, ii, iq), r_mp);

            let m1_s = (r_sp.val() + r_pp.val() + r_pm.val()) * hs_p
                - (r_sm.val() + r_mm.val() + r_mp.val()) * hs_m;
            let m2_s = (r_sp.val() + r_pp.val() + r_pm.val()) * hs_p * hs_p
                + (r_sm.val() + r_mm.val() + r_mp.val()) * hs_m * hs_m;
            let m1_e = (r_ep.val() + r_pp.val() + r_mp.val()) * he_p
                - (r_em.val() + r_mm.val() + r_pm.val()) * he_m;
            let m2_e = (r_ep.val() + r_pp.val() + r_mp.val()) * he_p * he_p
                + (r_em.val() + r_mm.val() + r_pm.val()) * he_m * he_m;
            let m_se = r_pp.val() * hs_p * he_p + r_mm.val() * hs_m * he_m
                - r_pm.val() * hs_p * he_m
                - r_mp.val() * hs_m * he_p;

            diag.max_stock_moment_error = diag
                .max_stock_moment_error
                .max((m1_s - c.stock_drift.val()).abs() * slab_dt)
                .max((m2_s - c.stock_variance.val()).abs() * slab_dt);
            diag.max_etf_moment_error = diag
                .max_etf_moment_error
                .max((m1_e - c.etf_drift.val()).abs() * slab_dt)
                .max((m2_e - c.etf_variance.val()).abs() * slab_dt);
            diag.max_cross_moment_error = diag
                .max_cross_moment_error
                .max((m_se - c.stock_etf_covariance.val()).abs() * slab_dt);
        } else {
            if s_interior {
                let hs_m = s - s_nodes[is - 1];
                let hs_p = s_nodes[is + 1] - s;
                let r_sp = check_stencil_rate(
                    (c.stock_variance + c.stock_drift * hs_m) / (hs_p * (hs_p + hs_m)),
                )?;
                let r_sm = check_stencil_rate(
                    (c.stock_variance - c.stock_drift * hs_p) / (hs_m * (hs_p + hs_m)),
                )?;
                add_edge(row, idx, state_index(dims, is + 1, ie, ii, iq), r_sp);
                add_edge(row, idx, state_index(dims, is - 1, ie, ii, iq), r_sm);
            } else if ns >= 2 {
                if is == 0 {
                    let hs_p = s_nodes[1] - s_nodes[0];
                    let r = if c.stock_drift.val() > 0.0 {
                        c.stock_drift / hs_p
                    } else {
                        T::zero()
                    };
                    add_edge(row, idx, state_index(dims, 1, ie, ii, iq), r);
                } else {
                    let hs_m = s_nodes[ns - 1] - s_nodes[ns - 2];
                    let r = if c.stock_drift.val() < 0.0 {
                        (T::zero() - c.stock_drift) / hs_m
                    } else {
                        T::zero()
                    };
                    add_edge(row, idx, state_index(dims, ns - 2, ie, ii, iq), r);
                }
            }

            if e_interior {
                let he_m = e - e_nodes[ie - 1];
                let he_p = e_nodes[ie + 1] - e;
                let r_ep = check_stencil_rate(
                    (c.etf_variance + c.etf_drift * he_m) / (he_p * (he_p + he_m)),
                )?;
                let r_em = check_stencil_rate(
                    (c.etf_variance - c.etf_drift * he_p) / (he_m * (he_p + he_m)),
                )?;
                add_edge(row, idx, state_index(dims, is, ie + 1, ii, iq), r_ep);
                add_edge(row, idx, state_index(dims, is, ie - 1, ii, iq), r_em);
            } else if ne >= 2 {
                if ie == 0 {
                    let he_p = e_nodes[1] - e_nodes[0];
                    let r = if c.etf_drift.val() > 0.0 {
                        c.etf_drift / he_p
                    } else {
                        T::zero()
                    };
                    add_edge(row, idx, state_index(dims, is, 1, ii, iq), r);
                } else {
                    let he_m = e_nodes[ne - 1] - e_nodes[ne - 2];
                    let r = if c.etf_drift.val() < 0.0 {
                        (T::zero() - c.etf_drift) / he_m
                    } else {
                        T::zero()
                    };
                    add_edge(row, idx, state_index(dims, is, ne - 2, ii, iq), r);
                }
            }
        }

        // 2. Price-cage-projected jump transitions.
        let mut node_cage_flux = 0.0;
        for a in &jumps {
            let s_raw = a.stock_multiplier * s;
            let e_raw = a.etf_multiplier * e;
            if !s_raw.all_lanes_finite() || !e_raw.all_lanes_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }

            let s_tie = (s_raw.val() - s_cage_lo).abs() <= 1e-12
                || (s_raw.val() - s_cage_hi).abs() <= 1e-12;
            let s_out = s_raw.val() < s_cage_lo || s_raw.val() > s_cage_hi;
            if s_tie && (a.probability.val() > 0.0 || a.probability.has_nonzero_derivative_lanes())
            {
                diag.mark(
                    W17DerivativeReason::CageTie,
                    s_raw.nonzero_derivative_lane_mask()
                        | a.probability.nonzero_derivative_lane_mask(),
                );
            } else if s_out && a.probability.val() > 0.0 {
                push_unique_reason(
                    &mut diag.encountered_boundaries,
                    W17DerivativeReason::CageTie,
                );
            }
            let s_caged = if s_raw.val() < s_cage_lo {
                T::from_f64(s_cage_lo)
            } else if s_raw.val() > s_cage_hi {
                T::from_f64(s_cage_hi)
            } else {
                s_raw
            };

            let e_tie = !etf_exempt
                && ((e_raw.val() - e_cage_lo).abs() <= 1e-12
                    || (e_raw.val() - e_cage_hi).abs() <= 1e-12);
            let e_out = !etf_exempt && (e_raw.val() < e_cage_lo || e_raw.val() > e_cage_hi);
            if e_tie && (a.probability.val() > 0.0 || a.probability.has_nonzero_derivative_lanes())
            {
                diag.mark(
                    W17DerivativeReason::CageTie,
                    e_raw.nonzero_derivative_lane_mask()
                        | a.probability.nonzero_derivative_lane_mask(),
                );
            } else if e_out && a.probability.val() > 0.0 {
                push_unique_reason(
                    &mut diag.encountered_boundaries,
                    W17DerivativeReason::CageTie,
                );
            }
            let e_caged = if e_raw.val() < e_cage_lo {
                T::from_f64(e_cage_lo)
            } else if e_raw.val() > e_cage_hi {
                T::from_f64(e_cage_hi)
            } else {
                e_raw
            };

            node_cage_flux += a.probability.val()
                * ((s_raw.val() - s_caged.val()).abs() + (e_raw.val() - e_caged.val()).abs());

            let (sw, s_knot) = linear_weights_real(s_nodes, s_caged);
            let (ew, e_knot) = linear_weights_real(e_nodes, e_caged);
            if s_knot {
                diag.mark(
                    W17DerivativeReason::InterpolationKnot,
                    s_caged.nonzero_derivative_lane_mask(),
                );
            }
            if e_knot {
                diag.mark(
                    W17DerivativeReason::InterpolationKnot,
                    e_caged.nonzero_derivative_lane_mask(),
                );
            }
            for &(js, ws) in &sw {
                for &(je, we) in &ew {
                    let rate = a.probability * ws * we;
                    add_edge(row, idx, state_index(dims, js, je, ii, iq), rate);
                }
            }
        }
        diag.cage_effect = diag.cage_effect.max(node_cage_flux);

        // 3. Queue cancellation & market-maker / ETF creation-redemption transitions.
        let priority = 1.0 / (1.0 + q / q_scale);
        if iq > 0 {
            add_edge(
                row,
                idx,
                state_index(dims, is, ie, ii, iq - 1),
                c.cancel_intensity,
            );
        }

        let mut has_side = [false; 4];
        let mut arb_rate_source = T::zero();
        for a in &queues {
            let side_idx = match a.side {
                W17QueueSide::Bid => 0,
                W17QueueSide::Ask => 1,
                W17QueueSide::Creation => 2,
                W17QueueSide::Redemption => 3,
            };
            has_side[side_idx] = true;

            let raw_after_cancel = T::from_f64(q) - a.cancelled_ahead;
            if raw_after_cancel.val().abs() <= 1e-12
                && a.cancelled_ahead.has_nonzero_derivative_lanes()
            {
                diag.mark(
                    W17DerivativeReason::QueueExhaustion,
                    a.cancelled_ahead.nonzero_derivative_lane_mask(),
                );
            }
            let q_after_cancel = if raw_after_cancel.val() <= 0.0 {
                T::zero()
            } else {
                raw_after_cancel
            };
            if (q_after_cancel.val() - a.filled_units.val()).abs() <= 1e-12
                && q_after_cancel.has_nonzero_derivative_lanes()
            {
                diag.mark(
                    W17DerivativeReason::QueueExhaustion,
                    q_after_cancel.nonzero_derivative_lane_mask(),
                );
            }

            let (intensity, next_inv_target, next_q_target) = match a.side {
                W17QueueSide::Bid => {
                    let exhausted = q_after_cancel.val() <= a.filled_units.val();
                    let inv_t = if exhausted {
                        T::from_f64(inv) + a.filled_units
                    } else {
                        T::from_f64(inv)
                    };
                    let q_rem = q_after_cancel - a.filled_units;
                    let q_t = if q_rem.val() <= 0.0 { T::zero() } else { q_rem };
                    (c.bid_fill_intensity * priority, inv_t, q_t)
                }
                W17QueueSide::Ask => {
                    let exhausted = q_after_cancel.val() <= a.filled_units.val();
                    let inv_t = if exhausted {
                        T::from_f64(inv) - a.filled_units
                    } else {
                        T::from_f64(inv)
                    };
                    let q_rem = q_after_cancel - a.filled_units;
                    let q_t = if q_rem.val() <= 0.0 { T::zero() } else { q_rem };
                    (c.ask_fill_intensity * priority, inv_t, q_t)
                }
                W17QueueSide::Creation => {
                    let u = a.filled_units.val();
                    let edge = e - basket_alpha * s - state.cash_substitution_per_unit;
                    arb_rate_source += c.creation_intensity * a.probability * (priority * u * edge);
                    (
                        c.creation_intensity * priority,
                        T::from_f64(inv) + a.filled_units,
                        a.next_creation_queue,
                    )
                }
                W17QueueSide::Redemption => {
                    let u = a.filled_units.val();
                    let edge = basket_alpha * s + state.cash_substitution_per_unit - e;
                    arb_rate_source +=
                        c.redemption_intensity * a.probability * (priority * u * edge);
                    (
                        c.redemption_intensity * priority,
                        T::from_f64(inv) - a.filled_units,
                        a.next_redemption_queue,
                    )
                }
            };

            let (iw, i_knot) = linear_weights_real(i_nodes, next_inv_target);
            let (qw, q_knot) = linear_weights_real(q_nodes, next_q_target);
            if i_knot {
                diag.mark(
                    W17DerivativeReason::InterpolationKnot,
                    next_inv_target.nonzero_derivative_lane_mask(),
                );
            }
            if q_knot {
                diag.mark(
                    W17DerivativeReason::InterpolationKnot,
                    next_q_target.nonzero_derivative_lane_mask(),
                );
            }

            let mut weight_sum = 0.0;
            for &(ji, wi) in &iw {
                for &(jq, wq) in &qw {
                    weight_sum += wi.val() * wq.val();
                    let rate = intensity * a.probability * wi * wq;
                    add_edge(row, idx, state_index(dims, is, ie, ji, jq), rate);
                }
            }
            diag.max_queue_mass_error = diag.max_queue_mass_error.max((weight_sum - 1.0).abs());
        }

        // Default lattice shifts when explicit queue atoms for a side are absent.
        if !has_side[0] && ii + 1 < ni {
            add_edge(
                row,
                idx,
                state_index(dims, is, ie, ii + 1, iq),
                c.bid_fill_intensity * priority,
            );
        } else if ii + 1 < ni {
            add_edge(row, idx, state_index(dims, is, ie, ii + 1, iq), T::zero());
        }
        if !has_side[1] && ii > 0 {
            add_edge(
                row,
                idx,
                state_index(dims, is, ie, ii - 1, iq),
                c.ask_fill_intensity * priority,
            );
        } else if ii > 0 {
            add_edge(row, idx, state_index(dims, is, ie, ii - 1, iq), T::zero());
        }
        let active_basket = problem.initial.etf_units > 0.0 || problem.initial.stock_units > 0.0;
        if !has_side[2] {
            if active_basket {
                let edge = e - basket_alpha * s - state.cash_substitution_per_unit;
                let lot = state.lot_size_units as f64;
                arb_rate_source += c.creation_intensity * (priority * lot * edge.max(0.0));
            }
            if ii + 1 < ni {
                add_edge(
                    row,
                    idx,
                    state_index(dims, is, ie, ii + 1, iq),
                    c.creation_intensity * priority,
                );
            }
        }
        if !has_side[3] {
            if active_basket {
                let edge = basket_alpha * s + state.cash_substitution_per_unit - e;
                let lot = state.lot_size_units as f64;
                arb_rate_source += c.redemption_intensity * (priority * lot * edge.max(0.0));
            }
            if ii > 0 {
                add_edge(
                    row,
                    idx,
                    state_index(dims, is, ie, ii - 1, iq),
                    c.redemption_intensity * priority,
                );
            }
        }

        let inv_cost_rate = c.inventory_penalty * (inv * inv);
        let source = arb_rate_source - inv_cost_rate;
        if !source.all_lanes_finite() {
            return Err(CbPricingError::NonFiniteResult);
        }
        running_source.push(source);
        default_hazard.push(c.live_hazard);
        discount_rate.push(c.rate + c.liquidity_oas);
        recovery.push(c.recovery);
    }

    if frozen_support.is_some_and(|support| {
        rows.iter()
            .zip(support)
            .any(|(row, frozen)| row.len() != frozen.len())
    }) {
        return Err(CbPricingError::Solver(
            "transition leaves the prepared sparse support".into(),
        ));
    }
    Ok(BuiltSlab {
        generator: W17SparseGenerator {
            off_diagonal: rows,
            default_hazard,
            discount_rate,
            recovery,
        },
        running_source,
        diagnostics: diag,
    })
}

fn slab_dates<L: W17K2Law>(problem: &W17K2Problem<'_, L>) -> Vec<Date> {
    let mut dates = problem.law.coefficient_knots();
    dates.retain(|d| *d > problem.initial.at);
    dates.push(problem.initial.at);
    dates.sort_unstable();
    dates.dedup();
    dates
}

pub fn prepare_w17_k2<L: W17K2Law>(
    problem: &W17K2Problem<'_, L>,
) -> Result<W17Prepared, CbPricingError> {
    problem.market.validate_for_pricing()?;
    if problem.initial.at != problem.market.valuation_date
        || problem.initial.at < problem.rule.effective_from
    {
        return Err(CbPricingError::InvalidRequest(
            "market and cage must apply on the initial date".into(),
        ));
    }
    problem.law.validate(problem.coordinates)?;
    for coordinate in problem.coordinates {
        if !coordinate.value.is_finite()
            || !coordinate.bounds.0.is_finite()
            || !coordinate.bounds.1.is_finite()
            || coordinate.bounds.0 > coordinate.bounds.1
            || coordinate.value < coordinate.bounds.0
            || coordinate.value > coordinate.bounds.1
        {
            return Err(CbPricingError::InvalidInput(
                "coordinate is outside its finite bounds".into(),
            ));
        }
    }
    let initial = problem.initial;
    if !initial.stock.is_finite()
        || !initial.etf_nav.is_finite()
        || !initial.bond.is_finite()
        || !initial.maker_inventory.is_finite()
        || !initial.bid_queue_ahead.is_finite()
        || !initial.ask_queue_ahead.is_finite()
        || !initial.creation_queue.is_finite()
        || !initial.redemption_queue.is_finite()
        || !initial.cash.is_finite()
        || !initial.stock_units.is_finite()
        || !initial.etf_units.is_finite()
        || !initial.cash_substitution_per_unit.is_finite()
        || initial.stock < 0.0
        || initial.etf_nav < 0.0
        || initial.bid_queue_ahead < 0.0
        || initial.ask_queue_ahead < 0.0
        || initial.creation_queue < 0.0
        || initial.redemption_queue < 0.0
        || initial.stock_units < 0.0
        || initial.etf_units < 0.0
        || initial.cash < 0.0
        || initial.creation_unit_size == 0
        || initial.lot_size_units == 0
        || initial.cash_substitution_per_unit < 0.0
    {
        return Err(CbPricingError::InvalidInput(
            "initial state violates nonnegative basket constraints".into(),
        ));
    }
    if problem.numerics.max_states == 0
        || problem.numerics.max_nonzeros == 0
        || problem.numerics.max_work == 0
        || !problem.numerics.uniformization_envelope.is_finite()
        || problem.numerics.uniformization_envelope <= 0.0
        || !problem.numerics.poisson_tail_tolerance.is_finite()
        || problem.numerics.poisson_tail_tolerance <= 0.0
        || problem.numerics.poisson_tail_tolerance >= 1.0
        || !problem.numerics.moment_tolerance.is_finite()
        || problem.numerics.moment_tolerance <= 0.0
        || problem.numerics.max_uniformization_terms < 2
        || problem.numerics.first_hit_seconds == 0
    {
        return Err(CbPricingError::InvalidRequest(
            "invalid numerical controls".into(),
        ));
    }
    for grid in [
        &problem.numerics.stock_nodes,
        &problem.numerics.etf_nodes,
        &problem.numerics.inventory_nodes,
        &problem.numerics.queue_nodes,
    ] {
        if grid.is_empty()
            || grid.iter().any(|x| !x.is_finite())
            || grid.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(CbPricingError::InvalidInput(
                "node grid must be finite and strictly increasing".into(),
            ));
        }
    }
    if problem.numerics.stock_nodes[0] < 0.0
        || problem.numerics.etf_nodes[0] < 0.0
        || problem.numerics.queue_nodes[0] < 0.0
    {
        return Err(CbPricingError::InvalidInput(
            "stock, ETF, and queue grids must be nonnegative".into(),
        ));
    }

    let dims = [
        problem.numerics.stock_nodes.len(),
        problem.numerics.etf_nodes.len(),
        problem.numerics.inventory_nodes.len(),
        problem.numerics.queue_nodes.len(),
    ];
    let mut states = 1usize;
    for len in dims {
        states = states
            .checked_mul(len)
            .ok_or_else(|| CbPricingError::ResourceLimit("state product overflow".into()))?;
    }
    if states > problem.numerics.max_states {
        return Err(CbPricingError::ResourceLimit("state limit exceeded".into()));
    }

    let cage = w17_price_cage(problem.venue, problem.rule, problem.initial.reference_ticks)?;

    let slab_dates = slab_dates(problem);
    let total_t = problem.numerics.first_hit_seconds as f64 / (252.0 * 14_400.0);
    let slab_dt = total_t / slab_dates.len() as f64;

    let x0: Vec<f64> = problem.coordinates.iter().map(|c| c.value).collect();
    let mut frozen_support: Vec<Vec<usize>> = vec![Vec::new(); states];
    let mut tail_bound = 0.0;
    for &at in &slab_dates {
        let built = build_slab_generator(problem, cage, dims, None, &x0, at, slab_dt)?;
        admit_slab(&built.generator, problem.numerics, slab_dt, &mut tail_bound)?;
        for (idx, row) in built.generator.off_diagonal.iter().enumerate() {
            for &(dst, _) in row {
                if let Err(pos) = frozen_support[idx].binary_search(&dst) {
                    frozen_support[idx].insert(pos, dst);
                }
            }
        }
    }
    let nonzeros: usize = frozen_support.iter().map(Vec::len).sum();
    if nonzeros > problem.numerics.max_nonzeros {
        return Err(CbPricingError::ResourceLimit(
            "sparse nonzero limit exceeded".into(),
        ));
    }
    Ok(W17Prepared {
        state_count: states,
        dims,
        cage,
        slab_dates,
        slab_dt,
        frozen_support,
        initial: *problem.initial,
        venue: problem.venue,
        rule: problem.rule,
        numerics: problem.numerics.clone(),
        coordinates: problem.coordinates.to_vec(),
    })
}

fn poisson_apply<T: Real, F: Fn(&[T], &mut [T])>(start: &[T], weights: &[f64], apply: F) -> Vec<T> {
    let mut out = start.iter().map(|&v| v * weights[0]).collect::<Vec<_>>();
    let mut term = start.to_vec();
    let mut next = vec![T::zero(); start.len()];
    for &weight in &weights[1..] {
        next.fill(T::zero());
        apply(&term, &mut next);
        std::mem::swap(&mut term, &mut next);
        for (o, &v) in out.iter_mut().zip(&term) {
            *o += v * weight;
        }
    }
    out
}

pub fn w17_probability_step<T: Real>(
    generator: &W17SparseGenerator<T>,
    mass: &[T],
    dt: f64,
    envelope: f64,
    terms: usize,
) -> Result<Vec<T>, CbPricingError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if mass.len() < 2 {
            return Err(CbPricingError::InvalidRequest(
                "forward vector requires live states plus absorbing default state".into(),
            ));
        }
        if !envelope.is_finite() || envelope <= 0.0 {
            return Err(CbPricingError::InvalidRequest(
                "invalid uniformization envelope".into(),
            ));
        }
        let live = mass.len() - 1;
        validate_probability_generator(generator, live)?;
        validate_envelope(generator, envelope)?;
        let init_sum: T = mass.iter().copied().fold(T::zero(), |a, b| a + b);
        if mass.iter().any(|m| !finite_nonnegative(*m)) || (init_sum.val() - 1.0).abs() > 1e-8 {
            return Err(CbPricingError::InvalidInput(
                "invalid probability mass".into(),
            ));
        }
        let weights = poisson_weights(dt, envelope, terms)?;
        let inv_env = 1.0 / envelope;
        let mut scaled_rows: Vec<Vec<(usize, T)>> = Vec::with_capacity(live);
        let mut stay = Vec::with_capacity(live);
        let mut default_step = Vec::with_capacity(live);
        for i in 0..live {
            let mut q = generator.default_hazard[i];
            let mut srow = Vec::with_capacity(generator.off_diagonal[i].len());
            for &(j, rate) in &generator.off_diagonal[i] {
                q += rate;
                srow.push((j, rate * inv_env));
            }
            scaled_rows.push(srow);
            stay.push(T::one() - q * inv_env);
            default_step.push(generator.default_hazard[i] * inv_env);
        }
        let out = poisson_apply(mass, &weights, |v, y| {
            y[live] += v[live];
            for i in 0..live {
                let vi = v[i];
                for &(j, prob) in &scaled_rows[i] {
                    y[j] += vi * prob;
                }
                y[i] += vi * stay[i];
                y[live] += vi * default_step[i];
            }
        });
        let sum: T = out.iter().copied().fold(T::zero(), |a, b| a + b);
        if !sum.all_lanes_finite()
            || out.iter().any(|m| !finite_nonnegative(*m))
            || (sum.val() - 1.0).abs() > 1e-8
        {
            return Err(CbPricingError::Solver(
                "probability mass failed conservation".into(),
            ));
        }
        Ok(out)
    })
}

#[derive(Clone, Copy)]
struct ValuationClock {
    mu: f64,
    lambda_eff: f64,
    substeps: usize,
}

fn valuation_clock<T: Real>(
    generator: &W17SparseGenerator<T>,
    dt: f64,
    envelope: f64,
) -> Result<ValuationClock, CbPricingError> {
    // Solve the augmented (live + 1) inhomogeneous Feynman-Kac linear ODE
    //   d/dtau [V; 1] = [L - diag(h + r), h * R + f; 0, 0] [V; 1]
    // via shifted uniformization B = (mu - lambda_eff) I + lambda_eff P,
    // with scalar mu = max(0, max_i(-r_i)) so all diagonal entries stay
    // nonnegative and AD remains C^inf smooth across r + h == 0.
    let live = generator.off_diagonal.len();
    validate_generator(generator, live)?;
    validate_envelope(generator, envelope)?;
    let mut mu = 0.0_f64;
    for r in generator.discount_rate.iter().take(live) {
        mu = mu.max(-r.val());
    }
    let mut lambda_eff = envelope.max(mu);
    for i in 0..live {
        let mut d_i = generator.default_hazard[i].val() + generator.discount_rate[i].val() + mu;
        for &(_, rate) in &generator.off_diagonal[i] {
            d_i += rate.val();
        }
        if !d_i.is_finite() {
            return Err(CbPricingError::NonFiniteResult);
        }
        lambda_eff = lambda_eff.max(d_i);
    }
    let total_lambda = lambda_eff * dt;
    if !total_lambda.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let substeps_f = if total_lambda > 0.5 {
        (total_lambda / 0.5).ceil()
    } else {
        1.0
    };
    if !substeps_f.is_finite() || substeps_f > 1_000_000.0 {
        return Err(CbPricingError::ResourceLimit(
            "uniformization substep limit exceeded".into(),
        ));
    }
    let substeps = substeps_f as usize;
    Ok(ValuationClock {
        mu,
        lambda_eff,
        substeps,
    })
}

fn admit_slab<T: Real>(
    generator: &W17SparseGenerator<T>,
    numerics: &W17Numerics,
    dt: f64,
    tail_bound: &mut f64,
) -> Result<ValuationClock, CbPricingError> {
    let clock = valuation_clock(generator, dt, numerics.uniformization_envelope)?;
    let terms = numerics.max_uniformization_terms;
    let forward = poisson_tail(numerics.uniformization_envelope * dt, terms)?;
    let steps = clock.substeps as f64;
    let valuation = steps * poisson_tail(clock.lambda_eff * (dt / steps), terms)?;
    *tail_bound += forward.max(valuation);
    if !tail_bound.is_finite() || *tail_bound > numerics.poisson_tail_tolerance {
        return Err(CbPricingError::Solver(
            "Poisson tail exceeds poisson_tail_tolerance".into(),
        ));
    }
    Ok(clock)
}

struct ValuationStep<T> {
    clock: ValuationClock,
    weights: Vec<f64>,
    mu_stay: f64,
    exp_shift: f64,
    stay: Vec<T>,
    scaled_rows: Vec<Vec<(usize, T)>>,
    recovery_source: Vec<T>,
}

impl<T: Real> ValuationStep<T> {
    fn new(
        generator: &W17SparseGenerator<T>,
        clock: ValuationClock,
        dt: f64,
        terms: usize,
    ) -> Result<Self, CbPricingError> {
        let ValuationClock {
            mu,
            lambda_eff,
            substeps,
        } = clock;
        let live = generator.off_diagonal.len();
        let sub_dt = dt / substeps as f64;
        let weights = poisson_weights(sub_dt, lambda_eff, terms)?;
        let inv_lambda = 1.0 / lambda_eff;
        let mu_stay = 1.0 - mu * inv_lambda;
        let exp_shift = (mu * sub_dt).exp();
        if !exp_shift.is_finite() {
            return Err(CbPricingError::NonFiniteResult);
        }

        let mut scaled_rows: Vec<Vec<(usize, T)>> = Vec::with_capacity(live);
        let mut stay = Vec::with_capacity(live);
        let mut recovery_source = Vec::with_capacity(live);
        for i in 0..live {
            let mut q = generator.default_hazard[i] + generator.discount_rate[i] + T::from_f64(mu);
            let mut srow = Vec::with_capacity(generator.off_diagonal[i].len());
            for &(j, rate) in &generator.off_diagonal[i] {
                q += rate;
                srow.push((j, rate * inv_lambda));
            }
            scaled_rows.push(srow);
            stay.push(T::one() - q * inv_lambda);
            recovery_source.push(generator.default_hazard[i] * generator.recovery[i]);
        }

        Ok(Self {
            clock,
            weights,
            mu_stay,
            exp_shift,
            stay,
            scaled_rows,
            recovery_source,
        })
    }

    fn apply(
        &self,
        terminal: &[T],
        running_source: Option<&[T]>,
    ) -> Result<Vec<T>, CbPricingError> {
        let live = terminal.len();
        let inv_lambda = 1.0 / self.clock.lambda_eff;
        let mut source = self.recovery_source.clone();
        for (i, s) in source.iter_mut().enumerate() {
            if let Some(flow) = running_source {
                *s += flow[i];
            }
            *s = *s * inv_lambda;
        }
        let mut aug = Vec::with_capacity(live + 1);
        aug.extend_from_slice(terminal);
        aug.push(T::one());
        for _ in 0..self.clock.substeps {
            aug[live] = T::one();
            let mut stepped = poisson_apply(&aug, &self.weights, |v, y| {
                let alpha = v[live];
                for i in 0..live {
                    let mut acc = v[i] * self.stay[i] + alpha * source[i];
                    for &(j, prob) in &self.scaled_rows[i] {
                        acc += v[j] * prob;
                    }
                    y[i] = acc;
                }
                y[live] = alpha * self.mu_stay;
            });
            if self.clock.mu > 0.0 {
                let shift = T::from_f64(self.exp_shift);
                for v in stepped.iter_mut().take(live) {
                    *v *= shift;
                }
            }
            aug = stepped;
        }
        aug.truncate(live);
        if aug.iter().any(|v| !v.all_lanes_finite()) {
            return Err(CbPricingError::NonFiniteResult);
        }
        Ok(aug)
    }
}

pub fn w17_valuation_step<T: Real>(
    generator: &W17SparseGenerator<T>,
    terminal: &[T],
    dt: f64,
    envelope: f64,
    terms: usize,
) -> Result<Vec<T>, CbPricingError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if terminal.is_empty()
            || terminal.len() != generator.off_diagonal.len()
            || !dt.is_finite()
            || dt < 0.0
            || terms < 2
        {
            return Err(CbPricingError::InvalidRequest(
                "invalid valuation shape or controls".into(),
            ));
        }
        if terminal.iter().any(|v| !finite_scalar(*v)) {
            return Err(CbPricingError::InvalidInput(
                "nonfinite terminal valuation vector".into(),
            ));
        }
        let clock = valuation_clock(generator, dt, envelope)?;
        if dt == 0.0 {
            return Ok(terminal.to_vec());
        }
        ValuationStep::new(generator, clock, dt, terms)?.apply(terminal, None)
    })
}

fn validate_prepared_match<L: W17K2Law>(
    problem: &W17K2Problem<'_, L>,
    prepared: &W17Prepared,
) -> Result<(), CbPricingError> {
    if problem.initial != &prepared.initial
        || problem.venue != prepared.venue
        || problem.rule != prepared.rule
        || problem.numerics != &prepared.numerics
        || problem.market.valuation_date != problem.initial.at
        || problem.coordinates.len() != prepared.coordinates.len()
        || problem
            .coordinates
            .iter()
            .zip(&prepared.coordinates)
            .any(|(c, old)| {
                c.name != old.name
                    || c.bounds != old.bounds
                    || !c.value.is_finite()
                    || c.value < c.bounds.0
                    || c.value > c.bounds.1
            })
        || slab_dates(problem) != prepared.slab_dates
    {
        return Err(CbPricingError::InvalidRequest(
            "problem differs from the prepared grid, dates or coordinate domain".into(),
        ));
    }
    problem.market.validate_for_pricing()?;
    problem.law.validate(problem.coordinates)
}

fn charge_work(
    work: &mut W17Work,
    add_slabs: u64,
    add_products: u64,
    states: usize,
    max_work: u64,
) -> Result<(), CbPricingError> {
    work.peak_states = work.peak_states.max(states);
    work.slabs = work
        .slabs
        .checked_add(add_slabs)
        .ok_or_else(|| CbPricingError::ResourceLimit("work slab counter overflow".into()))?;
    work.sparse_products = work
        .sparse_products
        .checked_add(add_products)
        .ok_or_else(|| CbPricingError::ResourceLimit("sparse work counter overflow".into()))?;
    if work.slabs > max_work || work.sparse_products > max_work {
        return Err(CbPricingError::ResourceLimit("work limit exceeded".into()));
    }
    Ok(())
}

pub fn w17_k2_generator<L: W17K2Law, T: Real>(
    problem: &W17K2Problem<'_, L>,
    prepared: &W17Prepared,
    x: &[T],
    slab: usize,
    work: &mut W17Work,
) -> Result<(Vec<usize>, W17SparseGenerator<T>), CbPricingError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        validate_prepared_match(problem, prepared)?;
        if x.len() != problem.coordinates.len() {
            return Err(CbPricingError::InvalidRequest(
                "coordinate vector length mismatch".into(),
            ));
        }
        for (v, coord) in x.iter().zip(problem.coordinates.iter()) {
            if !finite_scalar(*v)
                || v.val() < coord.bounds.0 - 1e-12
                || v.val() > coord.bounds.1 + 1e-12
            {
                return Err(CbPricingError::InvalidInput(
                    "coordinate value is outside bounds".into(),
                ));
            }
        }
        charge_work(work, 1, 0, prepared.state_count, problem.numerics.max_work)?;

        let at = prepared
            .slab_dates
            .get(slab)
            .copied()
            .ok_or_else(|| CbPricingError::InvalidRequest("slab index".into()))?;
        let built = build_slab_generator(
            problem,
            prepared.cage,
            prepared.dims,
            Some(&prepared.frozen_support),
            x,
            at,
            prepared.slab_dt,
        )?;

        validate_generator(&built.generator, prepared.state_count)?;
        validate_envelope(&built.generator, problem.numerics.uniformization_envelope)?;
        let nonzeros: usize = built.generator.off_diagonal.iter().map(Vec::len).sum();
        let step_products = (nonzeros.max(1)) as u64;
        if nonzeros > problem.numerics.max_nonzeros {
            let _ = charge_work(work, 0, step_products, prepared.state_count, u64::MAX);
            return Err(CbPricingError::ResourceLimit(
                "sparse nonzero limit exceeded".into(),
            ));
        }
        charge_work(
            work,
            0,
            step_products,
            prepared.state_count,
            problem.numerics.max_work,
        )?;

        let ids = (0..prepared.state_count).collect();
        Ok((ids, built.generator))
    })
}

fn initial_interpolation_weights<L>(
    problem: &W17K2Problem<'_, L>,
    dims: [usize; 4],
) -> Vec<(usize, f64)> {
    let sw = linear_weights_f64(&problem.numerics.stock_nodes, problem.initial.stock);
    let ew = linear_weights_f64(&problem.numerics.etf_nodes, problem.initial.etf_nav);
    let iw = linear_weights_f64(
        &problem.numerics.inventory_nodes,
        problem.initial.maker_inventory,
    );
    let qw = linear_weights_f64(
        &problem.numerics.queue_nodes,
        problem.initial.bid_queue_ahead,
    );
    let mut out = Vec::with_capacity(16);
    for &(is, ws) in &sw {
        if ws == 0.0 {
            continue;
        }
        for &(ie, we) in &ew {
            if we == 0.0 {
                continue;
            }
            for &(ii, wi) in &iw {
                if wi == 0.0 {
                    continue;
                }
                for &(iq, wq) in &qw {
                    let w = ws * we * wi * wq;
                    if w > 0.0 {
                        let idx = state_index(dims, is, ie, ii, iq);
                        if let Some(entry) = out.iter_mut().find(|(j, _)| *j == idx) {
                            entry.1 += w;
                        } else {
                            out.push((idx, w));
                        }
                    }
                }
            }
        }
    }
    out
}

struct RollbackResult<T> {
    value: T,
    cash_component: T,
    diagnostics: GeneratorDiagnostics,
    max_probability_mass_error: f64,
    poisson_tail_bound: f64,
}

fn run_pide_rollback<L: W17K2Law, T: Real>(
    problem: &W17K2Problem<'_, L>,
    prepared: &W17Prepared,
    x: &[T],
    compute_forward_diag: bool,
    work: &mut W17Work,
) -> Result<RollbackResult<T>, CbPricingError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        validate_prepared_match(problem, prepared)?;
        let n = prepared.state_count;
        let dims = prepared.dims;
        let s_nodes = &problem.numerics.stock_nodes;
        let e_nodes = &problem.numerics.etf_nodes;
        let i_nodes = &problem.numerics.inventory_nodes;

        let active_mm_book = problem.initial.etf_units > 0.0
            || problem.initial.stock_units > 0.0
            || problem.initial.maker_inventory != 0.0;
        let mut values = Vec::with_capacity(n);
        let mut cash_leg = Vec::with_capacity(n);
        for idx in 0..n {
            let (is, ie, ii, _) = state_coords(dims, idx);
            let s = s_nodes[is];
            let e = e_nodes[ie];
            let inv = i_nodes[ii];
            let inv_mtm = if active_mm_book {
                (inv - problem.initial.maker_inventory) * (e - problem.initial.etf_nav)
            } else {
                0.0
            };
            let payoff = problem.initial.bond
                + problem.initial.etf_units * e
                + problem.initial.stock_units * s
                + problem.initial.cash
                + inv_mtm;
            values.push(T::from_f64(payoff));
            cash_leg.push(T::from_f64(problem.initial.cash));
        }

        let init_weights = initial_interpolation_weights(problem, dims);
        let mut mass: Vec<T> = if compute_forward_diag {
            let mut m = vec![T::zero(); n + 1];
            for &(idx, w) in &init_weights {
                m[idx] = T::from_f64(w);
            }
            m
        } else {
            Vec::new()
        };

        let mut combined_diag = GeneratorDiagnostics::new();
        let mut max_mass_err = 0.0_f64;
        let num_slabs = prepared.slab_dates.len();
        let terms = problem.numerics.max_uniformization_terms;
        let env = problem.numerics.uniformization_envelope;
        let dt = prepared.slab_dt;
        let mut tail_bound = 0.0;
        for slab in (0..num_slabs).rev() {
            charge_work(work, 1, 0, n, problem.numerics.max_work)?;
            let at = prepared.slab_dates[slab];
            let built = build_slab_generator(
                problem,
                prepared.cage,
                dims,
                Some(&prepared.frozen_support),
                x,
                at,
                dt,
            )?;
            let nonzeros: usize = built.generator.off_diagonal.iter().map(Vec::len).sum();
            if nonzeros > problem.numerics.max_nonzeros {
                return Err(CbPricingError::ResourceLimit(
                    "sparse nonzero limit exceeded".into(),
                ));
            }
            let clock = admit_slab(&built.generator, problem.numerics, dt, &mut tail_bound)?;
            let passes = if compute_forward_diag {
                2 * clock.substeps + 1
            } else {
                clock.substeps
            };
            let products = ((terms - 1) as u64)
                .checked_mul((nonzeros.max(1)) as u64)
                .and_then(|n| n.checked_mul(passes as u64))
                .ok_or_else(|| CbPricingError::ResourceLimit("sparse work overflow".into()))?;
            charge_work(work, 0, products, n, problem.numerics.max_work)?;

            let valuation = ValuationStep::new(&built.generator, clock, dt, terms)?;
            values = valuation.apply(&values, Some(&built.running_source))?;
            if compute_forward_diag {
                // Initial cash and cash recovery follow the same state-dependent
                // discount and default law as the whole claim.
                cash_leg = valuation.apply(&cash_leg, None)?;
                mass = w17_probability_step(&built.generator, &mass, dt, env, terms)?;
                let sum_mass: f64 = mass.iter().map(|m| m.val()).sum();
                max_mass_err = max_mass_err.max((sum_mass - 1.0).abs());
            }

            combined_diag.tied_lanes |= built.diagnostics.tied_lanes;
            for lane in 0..32 {
                for &r in &built.diagnostics.lane_reasons[lane] {
                    push_unique_reason(&mut combined_diag.lane_reasons[lane], r);
                }
            }
            for &r in &built.diagnostics.encountered_boundaries {
                push_unique_reason(&mut combined_diag.encountered_boundaries, r);
            }
            combined_diag.cage_effect =
                combined_diag.cage_effect.max(built.diagnostics.cage_effect);
            combined_diag.max_stock_moment_error = combined_diag
                .max_stock_moment_error
                .max(built.diagnostics.max_stock_moment_error);
            combined_diag.max_etf_moment_error = combined_diag
                .max_etf_moment_error
                .max(built.diagnostics.max_etf_moment_error);
            combined_diag.max_cross_moment_error = combined_diag
                .max_cross_moment_error
                .max(built.diagnostics.max_cross_moment_error);
            combined_diag.max_queue_mass_error = combined_diag
                .max_queue_mass_error
                .max(built.diagnostics.max_queue_mass_error);
        }

        if combined_diag.max_stock_moment_error > problem.numerics.moment_tolerance
            || combined_diag.max_etf_moment_error > problem.numerics.moment_tolerance
            || combined_diag.max_cross_moment_error > problem.numerics.moment_tolerance
        {
            return Err(CbPricingError::Solver(
                "moment residual exceeds moment_tolerance".into(),
            ));
        }

        let mut total_value = T::zero();
        let mut total_cash = T::zero();
        for &(idx, w) in &init_weights {
            total_value += values[idx] * w;
            total_cash += cash_leg[idx] * w;
        }
        if !total_value.all_lanes_finite() || !total_cash.all_lanes_finite() {
            return Err(CbPricingError::NonFiniteResult);
        }

        Ok(RollbackResult {
            value: total_value,
            cash_component: total_cash,
            diagnostics: combined_diag,
            max_probability_mass_error: max_mass_err,
            poisson_tail_bound: tail_bound,
        })
    })
}

pub fn price_w17_k2_with_tangents<L: W17K2Law>(
    problem: &W17K2Problem<'_, L>,
    prepared: &W17Prepared,
    columns: &[usize],
    work: &mut W17Work,
) -> Result<W17Report, CbPricingError> {
    if columns
        .iter()
        .any(|&column| column >= problem.coordinates.len() || column >= 32)
    {
        return Err(CbPricingError::InvalidRequest(
            "tangent column is outside coordinate or lane domain".into(),
        ));
    }
    let x: Vec<W17Jet> = problem
        .coordinates
        .iter()
        .enumerate()
        .map(|(i, coordinate)| {
            if columns.contains(&i) {
                W17Jet::variable(coordinate.value, i)
            } else {
                W17Jet::from_value(coordinate.value)
            }
        })
        .collect();

    let rollback = run_pide_rollback(problem, prepared, &x, true, work)?;
    let v0 = rollback.value.val();
    let c0 = rollback.cash_component.val();

    let mut sensitivities = Vec::with_capacity(columns.len());
    for &column in columns {
        let is_tied = (rollback.diagnostics.tied_lanes & (1u64 << column)) != 0;
        if !is_tied {
            sensitivities.push(W17Sensitivity {
                column,
                derivative: Some(rollback.value.d[column]),
                left: None,
                right: None,
                reasons: vec![W17DerivativeReason::Smooth],
            });
        } else {
            let coord = &problem.coordinates[column];
            let span = (coord.bounds.1 - coord.bounds.0) * 0.25;
            let step = (1e-6 * (1.0 + coord.value.abs())).min(span);
            let mut x_base: Vec<f64> = problem.coordinates.iter().map(|c| c.value).collect();
            let left = if step > 0.0 && coord.value - step >= coord.bounds.0 {
                x_base[column] = coord.value - step;
                let left_res = run_pide_rollback(problem, prepared, &x_base, false, work)?;
                Some((v0 - left_res.value) / step)
            } else {
                None
            };
            let right = if step > 0.0 && coord.value + step <= coord.bounds.1 {
                x_base[column] = coord.value + step;
                let right_res = run_pide_rollback(problem, prepared, &x_base, false, work)?;
                Some((right_res.value - v0) / step)
            } else {
                None
            };
            if left.is_some_and(|x| !x.is_finite()) || right.is_some_and(|x| !x.is_finite()) {
                return Err(CbPricingError::NonFiniteResult);
            }
            let reasons = if rollback.diagnostics.lane_reasons[column].is_empty() {
                vec![W17DerivativeReason::NumericalSupport]
            } else {
                rollback.diagnostics.lane_reasons[column].clone()
            };
            sensitivities.push(W17Sensitivity {
                column,
                derivative: None,
                left,
                right,
                reasons,
            });
        }
    }

    let cash_ordering_err = (-c0).max(c0 - v0).max(0.0);

    Ok(W17Report {
        value: v0,
        cash_component: c0,
        sensitivities,
        diagnostics: W17Diagnostics {
            max_probability_mass_error: rollback.max_probability_mass_error,
            max_stock_moment_error: rollback.diagnostics.max_stock_moment_error,
            max_etf_moment_error: rollback.diagnostics.max_etf_moment_error,
            max_cross_moment_error: rollback.diagnostics.max_cross_moment_error,
            max_queue_mass_error: rollback.diagnostics.max_queue_mass_error,
            max_cash_ordering_error: cash_ordering_err,
            poisson_tail_bound: rollback.poisson_tail_bound,
            cage_effect: rollback.diagnostics.cage_effect,
            encountered_boundaries: rollback.diagnostics.encountered_boundaries,
        },
    })
}

pub fn evaluate_w17_k2_second_order<L: W17K2Law, const N: usize>(
    problem: &W17K2Problem<'_, L>,
    prepared: &W17Prepared,
    x: &[Dual2<N>],
    work: &mut W17Work,
) -> Result<Dual2<N>, CbPricingError> {
    validate_prepared_match(problem, prepared)?;
    if x.len() != problem.coordinates.len() {
        return Err(CbPricingError::InvalidRequest(
            "second-order coordinate shape mismatch".into(),
        ));
    }
    if x.iter().any(|v| !v.all_lanes_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }
    for (v, coord) in x.iter().zip(problem.coordinates.iter()) {
        if v.val() < coord.bounds.0 - 1e-12 || v.val() > coord.bounds.1 + 1e-12 {
            return Err(CbPricingError::InvalidInput(
                "second-order coordinate is outside bounds".into(),
            ));
        }
    }
    let rollback = run_pide_rollback(problem, prepared, x, false, work)?;
    if rollback.diagnostics.tied_lanes != 0 {
        return Err(CbPricingError::Solver(
            "second-order evaluation encountered nonsmooth branch tie".into(),
        ));
    }
    Ok(rollback.value)
}

pub type PriceCageVenue = W17Venue;
pub type AuctionPhase = W17AuctionPhase;
pub type OrderBookQueueSide = W17QueueSide;
pub type CageSecurityClass = W17SecurityClass;
pub type CageOrderSide = W17OrderSide;
pub type BenchmarkQuoteTicks = W17BenchmarkQuoteTicks;
pub type PriceCageDerivativeReason = W17DerivativeReason;
pub type PriceCageRule = W17PriceCageRule;
pub type PriceCageBounds = W17PriceCage;
pub type MarketMakerParams = W17MarketMakerParams;
pub type MarketMakerQuoteBand<T> = W17QuoteBand<T>;
pub type PriceCageMmState<T> = W17State<T>;
pub type PriceCageMmCoefficients<T> = W17Coefficients<T>;
pub type PriceCageJumpAtom<T> = W17JumpAtom<T>;
pub type OrderQueueAtom<T> = W17QueueAtom<T>;
pub use self::W17K2Law as PriceCageMmLaw;
pub type PriceCageCoordinate = W17Coordinate;
pub type PriceCageMmNumerics = W17Numerics;
pub type PriceCageMmProblem<'a, L> = W17K2Problem<'a, L>;
pub type PreparedPriceCageMmPide = W17Prepared;
pub type SparseMarkovGenerator<T> = W17SparseGenerator<T>;
pub type PriceCageMmWork = W17Work;
pub type PriceCageMmSensitivity = W17Sensitivity;
pub type PriceCageMmDiagnostics = W17Diagnostics;
pub type PriceCageMmReport = W17Report;

pub use self::evaluate_w17_k2_second_order as evaluate_price_cage_mm_second_order;
pub use self::prepare_w17_k2 as prepare_price_cage_mm_pide;
pub use self::price_w17_k2_with_tangents as price_cage_mm_with_tangents;
pub use self::w17_k2_generator as price_cage_mm_generator;
pub use self::w17_market_maker_quote_band as market_maker_quote_band;
pub use self::w17_price_cage as price_cage_bounds;
pub use self::w17_probability_step as price_cage_probability_step;
pub use self::w17_side_price_cage as side_price_cage;
pub use self::w17_valuation_step as price_cage_valuation_step;
