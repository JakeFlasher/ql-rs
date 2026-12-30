//! Queue-Reactive Limit Order Book (LOB) Continuous-Time Markov Chain engine.
//!
//! Implements unit-lot queue-reactive dynamics with state-dependent bid and ask
//! intensities, following Huang, Lehalle & Rosenbaum (2015).
//! - Banded CTMC solves with implicit differentiation through the requested
//!   derivative order. The LU factorization stays off the reverse tape.
//! - Mid-price move probabilities and expected hitting times on `{1..=Q_max}^2`.
//! - FIFO queue-position fill times, finite-horizon uniformization fill probabilities,
//!   competing-risk fill-before-price-move probabilities in 2D `(a, q_opp)` and exact 3D
//!   `(a, b, q_opp)`, and 1D birth–death hitting analytics.
//! - Stationary distributions: HLR (2015) Proposition 1 product form for Model I, plus
//!   general 2D ergodic stationary distributions under reflecting boundaries and HLR §2.2
//!   depletion-triggered boundary regeneration.
//! - Exact CTMC Poisson MLE calibration from LOB event logs with large-queue tail pooling.
//! - Deterministic `PhiloxRng` Gillespie CTMC Monte Carlo simulator and event-log generator.
//!
//! # References
//! - Huang, W., Lehalle, C.-A. & Rosenbaum, M. (2015). *Simulating and analysing order book
//!   data: the queue-reactive model*. JASA 110(509), 107–122.
//! - Bodor, H. & Carlier, L. (2024). *A Novel Approach to Queue-Reactive Models:
//!   The Importance of Order Sizes*, §2, baseline likelihood.
//! - Nguyen, G. T. & Poloni, F. (2014). *Componentwise accurate fluid queue
//!   computations using doubling algorithms*, Algorithm 1.

use std::collections::VecDeque;

use ql_ad::{Real, TapeScope};
use ql_math::PhiloxRng;
use thiserror::Error;

/// Maximum supported queue capacity for 2D `(q_b, q_a)` CTMC solves (`N <= 4,225`).
pub const MAX_QUEUE_SIZE_2D: usize = 64;
/// Maximum supported queue capacity for 1D birth–death, stationary, and MLE routines.
pub const MAX_QUEUE_SIZE_1D: usize = 256;
/// Maximum supported queue capacity for exact 3D `(a, b, q_opp)` competing-risk solves
/// (`N = Q_max^2 * (Q_max + 1) / 2 <= 1,470`).
pub const MAX_QUEUE_SIZE_3D_COMPETING: usize = 14;

/// Errors returned by queue-reactive LOB CTMC analytics, calibration, and simulation.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum QueueReactiveLobError {
    /// Invalid queue capacity, priority position, horizon, or parameter domain.
    #[error("invalid queue-reactive LOB input: {0}")]
    InvalidInput(&'static str),
    /// Mismatched grid, side, or regeneration distribution dimensions.
    #[error("queue-reactive LOB dimension mismatch")]
    DimensionMismatch,
    /// Singular, non-absorbing, or reducible CTMC generator (infinite hitting time or
    /// non-unique stationary distribution).
    #[error("singular or reducible CTMC generator: {0}")]
    SingularGenerator(&'static str),
    /// Non-finite (`NaN` or `Inf`) primal or derivative lane encountered in inputs or outputs.
    #[error("non-finite parameter or numerical result: {0}")]
    NonFinite(&'static str),
    /// MLE calibration failed due to empty log, invalid timestamps/events, or unvisited states.
    #[error("MLE calibration failed: {0}")]
    CalibrationFailed(&'static str),
}

type Result<T> = std::result::Result<T, QueueReactiveLobError>;

fn square_entry<'a, T>(
    grid: &'a [T],
    max_queue_size: usize,
    includes_zero: bool,
    row: usize,
    col: usize,
    bounds_error: &'static str,
) -> Result<&'a T> {
    let min = usize::from(!includes_zero);
    if row < min || row > max_queue_size || col < min || col > max_queue_size {
        return Err(QueueReactiveLobError::InvalidInput(bounds_error));
    }
    let side = max_queue_size
        .checked_add(usize::from(includes_zero))
        .ok_or(QueueReactiveLobError::DimensionMismatch)?;
    if side.checked_mul(side) != Some(grid.len()) {
        return Err(QueueReactiveLobError::DimensionMismatch);
    }
    Ok(&grid[(row - min) * side + (col - min)])
}

// ============================================================================
// Model Specification Types
// ============================================================================

/// Side of the limit order book on which a resting limit order sits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderSide {
    /// Resting buy limit order at the best bid (`q_own = q_b`, `q_opp = q_a`).
    Bid,
    /// Resting sell limit order at the best ask (`q_own = q_a`, `q_opp = q_b`).
    Ask,
}

/// Per-queue-size arrival, cancellation, and market-order intensities `(lambda, c, mu)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QueueLevelIntensities<T: Real = f64> {
    /// Limit order arrival intensity `lambda(q) >= 0` (`q -> q + 1` for `q < Q_max`).
    pub limit_arrival: T,
    /// Total cancellation intensity `c(q) >= 0` (`q -> q - 1` for `q >= 1`).
    pub cancel: T,
    /// Market order arrival intensity `mu(q) >= 0` (`q -> q - 1` for `q >= 1`).
    pub market_order: T,
}

impl<T: Real> QueueLevelIntensities<T> {
    /// Constructs a queue-level intensity triple `(limit_arrival, cancel, market_order)`.
    #[inline]
    pub fn new(limit_arrival: T, cancel: T, market_order: T) -> Self {
        Self {
            limit_arrival,
            cancel,
            market_order,
        }
    }

    /// Total depletion intensity `d(q) = cancel(q) + market_order(q)`.
    #[inline]
    pub fn total_depletion(&self) -> T {
        self.cancel + self.market_order
    }

    /// Total event intensity `lambda(q) + cancel(q) + market_order(q)`.
    #[inline]
    pub fn total_intensity(&self) -> T {
        self.limit_arrival + self.cancel + self.market_order
    }

    #[inline]
    fn validate(&self, label: &'static str) -> Result<()> {
        validate_nonneg_finite(&[self.limit_arrival, self.cancel, self.market_order], label)
    }
}

fn validate_nonneg_finite<T: Real>(vals: &[T], label: &'static str) -> Result<()> {
    for &v in vals {
        if !v.all_lanes_finite() {
            return Err(QueueReactiveLobError::NonFinite(label));
        }
        if v.val() < 0.0 {
            return Err(QueueReactiveLobError::InvalidInput(label));
        }
    }
    Ok(())
}

fn validate_level_slice<T: Real>(
    levels: &[QueueLevelIntensities<T>],
    max_cap: usize,
    label: &'static str,
) -> Result<usize> {
    if levels.len() < 2 {
        return Err(QueueReactiveLobError::InvalidInput(
            "max_queue_size must be at least 1",
        ));
    }
    let q_max = levels.len() - 1;
    if q_max > max_cap {
        return Err(QueueReactiveLobError::InvalidInput(
            "max_queue_size exceeds safe solver cap",
        ));
    }
    for lvl in levels {
        lvl.validate(label)?;
    }
    Ok(q_max)
}

fn validate_prob_vector<T: Real>(probs: &[T], label: &'static str) -> Result<()> {
    if probs.is_empty() {
        return Err(QueueReactiveLobError::InvalidInput(label));
    }
    validate_nonneg_finite(probs, label)?;
    let sum: f64 = probs.iter().map(|p| p.val()).sum();
    if (sum - 1.0).abs() > 1e-10 {
        return Err(QueueReactiveLobError::InvalidInput(
            "probability distribution must sum to 1",
        ));
    }
    Ok(())
}

/// Huang–Lehalle–Rosenbaum (2015) Model I: decoupled state-dependent bid and ask queues
/// indexed by `q in 0..=Q_max`.
#[derive(Clone, Debug, PartialEq)]
pub struct QueueReactiveModelI<T: Real = f64> {
    /// Bid-side intensities indexed by `q_b in 0..=Q_max` (length `Q_max + 1`).
    pub bid: Vec<QueueLevelIntensities<T>>,
    /// Ask-side intensities indexed by `q_a in 0..=Q_max` (length `Q_max + 1`).
    pub ask: Vec<QueueLevelIntensities<T>>,
}

impl<T: Real> QueueReactiveModelI<T> {
    /// Validates and constructs a decoupled HLR Model I specification.
    pub fn new(
        bid: Vec<QueueLevelIntensities<T>>,
        ask: Vec<QueueLevelIntensities<T>>,
    ) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            let model = Self { bid, ask };
            model.validate_internal(MAX_QUEUE_SIZE_1D)?;
            Ok(model)
        })
    }

    /// Constructs a bid-ask symmetric HLR Model I from a single intensity curve.
    pub fn symmetric(levels: Vec<QueueLevelIntensities<T>>) -> Result<Self> {
        Self::new(levels.clone(), levels)
    }

    /// Constructs a constant-rate Model I with `cancel = market_order = 0` at `q = 0`
    /// and constant `(bid, ask)` rates for `q in 1..=max_queue_size`.
    pub fn constant_rates(
        max_queue_size: usize,
        bid: QueueLevelIntensities<T>,
        ask: QueueLevelIntensities<T>,
    ) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            if max_queue_size == 0 || max_queue_size > MAX_QUEUE_SIZE_1D {
                return Err(QueueReactiveLobError::InvalidInput(
                    "max_queue_size out of range",
                ));
            }
            bid.validate("bid constant intensities")?;
            ask.validate("ask constant intensities")?;
            let mut bid_vec = vec![bid; max_queue_size + 1];
            let mut ask_vec = vec![ask; max_queue_size + 1];
            bid_vec[0] = QueueLevelIntensities::new(bid.limit_arrival, T::zero(), T::zero());
            ask_vec[0] = QueueLevelIntensities::new(ask.limit_arrival, T::zero(), T::zero());
            Ok(Self {
                bid: bid_vec,
                ask: ask_vec,
            })
        })
    }

    /// Constructs a bid-ask symmetric constant-rate Model I.
    pub fn symmetric_constant_rates(
        max_queue_size: usize,
        level: QueueLevelIntensities<T>,
    ) -> Result<Self> {
        Self::constant_rates(max_queue_size, level, level)
    }

    /// Maximum queue capacity `Q_max`.
    #[inline]
    pub fn max_queue_size(&self) -> usize {
        self.bid.len().saturating_sub(1)
    }

    /// Lossless conversion into a coupled 2D model (`Q_max <= MAX_QUEUE_SIZE_2D`).
    pub fn to_2d(&self) -> Result<QueueReactiveModel2D<T>> {
        QueueReactiveModel2D::from_model_i(self)
    }

    fn validate_internal(&self, max_cap: usize) -> Result<usize> {
        if self.bid.len() != self.ask.len() {
            return Err(QueueReactiveLobError::DimensionMismatch);
        }
        let max_q = validate_level_slice(&self.bid, max_cap, "bid level intensities")?;
        validate_level_slice(&self.ask, max_cap, "ask level intensities")?;
        Ok(max_q)
    }
}

/// Bid and ask arrival/cancellation/market-order intensities at a 2D book state `(q_b, q_a)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QueueStateIntensities2D<T: Real = f64> {
    /// Bid limit order arrival rate `lambda_b(q_b, q_a) >= 0`.
    pub bid_limit: T,
    /// Bid cancellation rate `c_b(q_b, q_a) >= 0`.
    pub bid_cancel: T,
    /// Bid market order rate `mu_b(q_b, q_a) >= 0`.
    pub bid_mo: T,
    /// Ask limit order arrival rate `lambda_a(q_b, q_a) >= 0`.
    pub ask_limit: T,
    /// Ask cancellation rate `c_a(q_b, q_a) >= 0`.
    pub ask_cancel: T,
    /// Ask market order rate `mu_a(q_b, q_a) >= 0`.
    pub ask_mo: T,
}

impl<T: Real> QueueStateIntensities2D<T> {
    /// Constructs a 2D state intensity 6-tuple.
    #[inline]
    pub fn new(
        bid_limit: T,
        bid_cancel: T,
        bid_mo: T,
        ask_limit: T,
        ask_cancel: T,
        ask_mo: T,
    ) -> Self {
        Self {
            bid_limit,
            bid_cancel,
            bid_mo,
            ask_limit,
            ask_cancel,
            ask_mo,
        }
    }

    /// Constructs a 2D state intensity from decoupled bid and ask triples.
    #[inline]
    pub fn from_sides(bid: QueueLevelIntensities<T>, ask: QueueLevelIntensities<T>) -> Self {
        Self::new(
            bid.limit_arrival,
            bid.cancel,
            bid.market_order,
            ask.limit_arrival,
            ask.cancel,
            ask.market_order,
        )
    }

    /// Total bid depletion intensity `c_b + mu_b`.
    #[inline]
    pub fn bid_depletion(&self) -> T {
        self.bid_cancel + self.bid_mo
    }

    /// Total ask depletion intensity `c_a + mu_a`.
    #[inline]
    pub fn ask_depletion(&self) -> T {
        self.ask_cancel + self.ask_mo
    }

    /// Extracts bid-side triple.
    #[inline]
    pub fn bid_level(&self) -> QueueLevelIntensities<T> {
        QueueLevelIntensities::new(self.bid_limit, self.bid_cancel, self.bid_mo)
    }

    /// Extracts ask-side triple.
    #[inline]
    pub fn ask_level(&self) -> QueueLevelIntensities<T> {
        QueueLevelIntensities::new(self.ask_limit, self.ask_cancel, self.ask_mo)
    }

    #[inline]
    fn validate(&self) -> Result<()> {
        validate_nonneg_finite(
            &[
                self.bid_limit,
                self.bid_cancel,
                self.bid_mo,
                self.ask_limit,
                self.ask_cancel,
                self.ask_mo,
            ],
            "2D state intensities",
        )
    }
}

/// Order-book imbalance tilt parameters applied to a baseline Model I intensity grid using
/// `I(q_b, q_a) = (q_b - q_a) / (q_b + q_a) in [-1, 1]` (with `I(0, 0) = 0`).
///
/// Sign convention preserves exact bid-ask symmetry when the baseline Model I is symmetric:
/// - Positive `limit_tilt`: stronger bid imbalance (`I > 0`) scales `bid_limit` up and `ask_limit` down.
/// - Positive `cancel_tilt`: stronger bid imbalance (`I > 0`) scales `bid_cancel` down and `ask_cancel` up.
/// - Positive `market_order_tilt`: stronger bid imbalance (`I > 0`) scales `ask_mo` up and `bid_mo` down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImbalanceTiltSpec<T: Real = f64> {
    /// Tilt strength on limit arrivals (`+I` for bid, `-I` for ask).
    pub limit_tilt: T,
    /// Tilt strength on cancellations (`-I` for bid, `+I` for ask).
    pub cancel_tilt: T,
    /// Tilt strength on market orders (`-I` for bid, `+I` for ask).
    pub market_order_tilt: T,
}

impl<T: Real> ImbalanceTiltSpec<T> {
    /// Constructs an imbalance tilt specification.
    #[inline]
    pub fn new(limit_tilt: T, cancel_tilt: T, market_order_tilt: T) -> Self {
        Self {
            limit_tilt,
            cancel_tilt,
            market_order_tilt,
        }
    }
}

/// General coupled 2D queue-reactive LOB model (HLR 2015 Model II/III)
/// on `(q_b, q_a) in {0..=Q_max}^2`.
#[derive(Clone, Debug, PartialEq)]
pub struct QueueReactiveModel2D<T: Real = f64> {
    /// Maximum queue capacity `Q_max` (`1 <= Q_max <= MAX_QUEUE_SIZE_2D`).
    pub max_queue_size: usize,
    /// Flat row-major `(Q_max + 1) x (Q_max + 1)` grid indexed by `q_b * (Q_max + 1) + q_a`.
    pub states: Vec<QueueStateIntensities2D<T>>,
}

impl<T: Real> QueueReactiveModel2D<T> {
    /// Validates and constructs a coupled 2D queue-reactive model from a flat `(Q_max + 1)^2` grid.
    pub fn new(max_queue_size: usize, states: Vec<QueueStateIntensities2D<T>>) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            let model = Self {
                max_queue_size,
                states,
            };
            model.validate_internal(MAX_QUEUE_SIZE_2D)?;
            Ok(model)
        })
    }

    /// Exact lossless conversion from decoupled [`QueueReactiveModelI`].
    pub fn from_model_i(model: &QueueReactiveModelI<T>) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            let max_q = model.validate_internal(MAX_QUEUE_SIZE_2D)?;
            let mut states = Vec::with_capacity((max_q + 1) * (max_q + 1));
            for qb in 0..=max_q {
                for qa in 0..=max_q {
                    states.push(QueueStateIntensities2D::from_sides(
                        model.bid[qb],
                        model.ask[qa],
                    ));
                }
            }
            Ok(Self {
                max_queue_size: max_q,
                states,
            })
        })
    }

    fn from_model_i_imbalance_tilt(
        model: &QueueReactiveModelI<T>,
        tilt: ImbalanceTiltSpec<T>,
        exponential: bool,
    ) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            let max_q = model.validate_internal(MAX_QUEUE_SIZE_2D)?;
            let params = [tilt.limit_tilt, tilt.cancel_tilt, tilt.market_order_tilt];
            if params.iter().any(|p| !p.all_lanes_finite()) {
                return Err(QueueReactiveLobError::NonFinite(
                    "imbalance tilt parameters",
                ));
            }
            if !exponential && params.iter().any(|p| p.val().abs() > 1.0) {
                return Err(QueueReactiveLobError::InvalidInput(
                    "linear imbalance tilt magnitude must be <= 1",
                ));
            }
            let scale = |alpha: T, imb: f64| -> T {
                if exponential {
                    (alpha * imb).exp()
                } else {
                    T::one() + alpha * imb
                }
            };
            let mut states = Vec::with_capacity((max_q + 1) * (max_q + 1));
            for qb in 0..=max_q {
                for qa in 0..=max_q {
                    let imb = if qb == 0 && qa == 0 {
                        0.0
                    } else {
                        (qb as f64 - qa as f64) / (qb as f64 + qa as f64)
                    };
                    let st = QueueStateIntensities2D::new(
                        model.bid[qb].limit_arrival * scale(tilt.limit_tilt, imb),
                        model.bid[qb].cancel * scale(tilt.cancel_tilt, -imb),
                        model.bid[qb].market_order * scale(tilt.market_order_tilt, -imb),
                        model.ask[qa].limit_arrival * scale(tilt.limit_tilt, -imb),
                        model.ask[qa].cancel * scale(tilt.cancel_tilt, imb),
                        model.ask[qa].market_order * scale(tilt.market_order_tilt, imb),
                    );
                    st.validate()?;
                    states.push(st);
                }
            }
            Ok(Self {
                max_queue_size: max_q,
                states,
            })
        })
    }

    /// Constructs a coupled 2D model via smooth exponential imbalance tilts `exp(+- alpha * I)`.
    pub fn from_model_i_exponential_imbalance_tilt(
        model: &QueueReactiveModelI<T>,
        tilt: ImbalanceTiltSpec<T>,
    ) -> Result<Self> {
        Self::from_model_i_imbalance_tilt(model, tilt, true)
    }

    /// Constructs a coupled 2D model via linear imbalance tilts `(1 +- alpha * I)` (`|alpha| <= 1`).
    pub fn from_model_i_linear_imbalance_tilt(
        model: &QueueReactiveModelI<T>,
        tilt: ImbalanceTiltSpec<T>,
    ) -> Result<Self> {
        Self::from_model_i_imbalance_tilt(model, tilt, false)
    }

    /// Flat grid index for `(q_b, q_a)` in `{0..=Q_max}^2`.
    #[inline]
    pub fn state_index(&self, q_b: usize, q_a: usize) -> usize {
        q_b * (self.max_queue_size + 1) + q_a
    }

    /// Checked lookup of intensities at `(q_b, q_a)` in `{0..=Q_max}^2`.
    pub fn get(&self, q_b: usize, q_a: usize) -> Result<&QueueStateIntensities2D<T>> {
        square_entry(
            &self.states,
            self.max_queue_size,
            true,
            q_b,
            q_a,
            "queue size out of bounds for 2D model",
        )
    }

    fn validate_internal(&self, max_cap: usize) -> Result<usize> {
        if self.max_queue_size == 0 || self.max_queue_size > max_cap {
            return Err(QueueReactiveLobError::InvalidInput(
                "max_queue_size out of range for 2D solver",
            ));
        }
        let side = self.max_queue_size + 1;
        if self.states.len() != side * side {
            return Err(QueueReactiveLobError::DimensionMismatch);
        }
        for st in &self.states {
            st.validate()?;
        }
        Ok(self.max_queue_size)
    }
}

/// Boundary condition for 2D ergodic stationary distributions.
#[derive(Clone, Debug, PartialEq)]
pub enum RegenerationKernel<T: Real = f64> {
    /// Reflecting boundaries at `q_b = 0` and `q_a = 0` on `{0..=Q_max}^2`.
    /// For decoupled Model I intensities this matches the exact outer product
    /// `pi_b(q_b) * pi_a(q_a)` of HLR (2015) Proposition 1.
    Reflecting,
    /// HLR (2015) §2.2 depletion-triggered boundary regeneration on `{1..=Q_max}^2`.
    /// Upon ask depletion (`q_a: 1 -> 0`, up-move), `(q_b, q_a)` jumps according to
    /// `on_ask_depletion`; upon bid depletion (`q_b: 1 -> 0`, down-move), it jumps
    /// according to `on_bid_depletion`. Each vector has length `Q_max^2` indexed by
    /// `(q_b - 1) * Q_max + (q_a - 1)`.
    ResetOnDepletion {
        /// Regeneration distribution on `{1..=Q_max}^2` after an ask depletion (up-move).
        on_ask_depletion: Vec<T>,
        /// Regeneration distribution on `{1..=Q_max}^2` after a bid depletion (down-move).
        on_bid_depletion: Vec<T>,
    },
}

impl<T: Real> RegenerationKernel<T> {
    /// Symmetric depletion regeneration using the same distribution after bid or ask depletion.
    pub fn symmetric_reset(distribution: Vec<T>) -> Self {
        Self::ResetOnDepletion {
            on_ask_depletion: distribution.clone(),
            on_bid_depletion: distribution,
        }
    }

    /// Independent marginal regeneration `R(q_b, q_a) = bid_dist[q_b - 1] * ask_dist[q_a - 1]`
    /// on `{1..=Q_max}^2` (same distribution on both ask and bid depletions).
    pub fn independent_marginal_reset(bid_dist: &[T], ask_dist: &[T]) -> Result<Self> {
        TapeScope::rollback_on_err(|| {
            if bid_dist.is_empty() || bid_dist.len() != ask_dist.len() {
                return Err(QueueReactiveLobError::DimensionMismatch);
            }
            if bid_dist.len() > MAX_QUEUE_SIZE_2D {
                return Err(QueueReactiveLobError::InvalidInput(
                    "marginal regeneration exceeds 2D cap",
                ));
            }
            validate_prob_vector(bid_dist, "bid marginal regeneration")?;
            validate_prob_vector(ask_dist, "ask marginal regeneration")?;
            let q_max = bid_dist.len();
            let mut joint = Vec::with_capacity(q_max * q_max);
            for &pb in bid_dist {
                for &pa in ask_dist {
                    joint.push(pb * pa);
                }
            }
            Ok(Self::symmetric_reset(joint))
        })
    }

    /// Deterministic point-mass regeneration to `(q_b_up, q_a_up)` after ask depletion and
    /// `(q_b_down, q_a_down)` after bid depletion.
    pub fn point_reset(
        max_queue_size: usize,
        q_b_up: usize,
        q_a_up: usize,
        q_b_down: usize,
        q_a_down: usize,
    ) -> Result<Self> {
        if max_queue_size == 0 || max_queue_size > MAX_QUEUE_SIZE_2D {
            return Err(QueueReactiveLobError::InvalidInput(
                "max_queue_size out of range",
            ));
        }
        if [q_b_up, q_a_up, q_b_down, q_a_down]
            .iter()
            .any(|&q| q == 0 || q > max_queue_size)
        {
            return Err(QueueReactiveLobError::InvalidInput(
                "point reset must lie in {1..=Q_max}^2",
            ));
        }
        let n = max_queue_size * max_queue_size;
        let mut on_ask = vec![T::zero(); n];
        let mut on_bid = vec![T::zero(); n];
        on_ask[(q_b_up - 1) * max_queue_size + (q_a_up - 1)] = T::one();
        on_bid[(q_b_down - 1) * max_queue_size + (q_a_down - 1)] = T::one();
        Ok(Self::ResetOnDepletion {
            on_ask_depletion: on_ask,
            on_bid_depletion: on_bid,
        })
    }
}

// ============================================================================
// Sparse CSR Matrix & Banded LU with 2-Pass IFT AD Lift
// ============================================================================

/// Pushes an off-diagonal CTMC transition `i -> j` with rate `rate >= 0` into `row`
/// (negated when assembling `-G`) and records a directed reachability edge when `rate > 0`.
#[inline]
fn push_ctmc_edge<T: Real>(
    row: &mut Vec<(usize, T)>,
    edges: &mut Vec<usize>,
    j: usize,
    rate: T,
    negate: bool,
) {
    if rate.val() > 0.0 || rate.has_nonzero_derivative_lanes() {
        row.push((j, if negate { -rate } else { rate }));
    }
    if rate.val() > 0.0 {
        edges.push(j);
    }
}

/// Compressed-Sparse-Row matrix generic over `<T: Real>` with tracked bandwidth `(kl, ku)`.
struct SparseMatrixT<T: Real> {
    n: usize,
    kl: usize,
    ku: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    vals: Vec<T>,
    /// Direct transient solves know (-G) 1 without subtracting large rates.
    exits: Option<Vec<T>>,
}

impl<T: Real> SparseMatrixT<T> {
    fn transient(rows: Vec<Vec<(usize, T)>>, exits: Vec<T>) -> Result<Self> {
        let mut a = Self::from_rows(exits.len(), rows)?;
        a.exits = Some(exits);
        Ok(a)
    }

    fn from_rows(n: usize, rows: Vec<Vec<(usize, T)>>) -> Result<Self> {
        if n == 0 || rows.len() != n {
            return Err(QueueReactiveLobError::DimensionMismatch);
        }
        let nnz: usize = rows.iter().map(Vec::len).sum();
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::with_capacity(nnz);
        let mut vals = Vec::with_capacity(nnz);
        let (mut kl, mut ku) = (0usize, 0usize);
        row_ptr.push(0);
        for (i, row) in rows.into_iter().enumerate() {
            for (j, v) in row {
                if j >= n {
                    return Err(QueueReactiveLobError::DimensionMismatch);
                }
                if !v.all_lanes_finite() {
                    return Err(QueueReactiveLobError::NonFinite("sparse matrix entry"));
                }
                if i > j {
                    kl = kl.max(i - j);
                } else {
                    ku = ku.max(j - i);
                }
                col_idx.push(j);
                vals.push(v);
            }
            row_ptr.push(col_idx.len());
        }
        Ok(Self {
            n,
            kl,
            ku,
            row_ptr,
            col_idx,
            vals,
            exits: None,
        })
    }

    fn transpose(&self) -> Self {
        let n = self.n;
        let mut counts = vec![0usize; n];
        for &j in &self.col_idx {
            counts[j] += 1;
        }
        let mut row_ptr = Vec::with_capacity(n + 1);
        row_ptr.push(0);
        let mut acc = 0usize;
        for &c in &counts {
            acc += c;
            row_ptr.push(acc);
        }
        let mut cursor = row_ptr[..n].to_vec();
        let mut col_idx = vec![0usize; self.col_idx.len()];
        let mut vals = vec![T::zero(); self.vals.len()];
        for i in 0..n {
            for idx in self.row_ptr[i]..self.row_ptr[i + 1] {
                let j = self.col_idx[idx];
                let dst = cursor[j];
                col_idx[dst] = i;
                vals[dst] = self.vals[idx];
                cursor[j] += 1;
            }
        }
        Self {
            n,
            kl: self.ku,
            ku: self.kl,
            row_ptr,
            col_idx,
            vals,
            exits: None,
        }
    }

    fn inf_norm_f64(&self) -> f64 {
        (0..self.n)
            .map(|i| {
                (self.row_ptr[i]..self.row_ptr[i + 1])
                    .map(|idx| self.vals[idx].val().abs())
                    .sum::<f64>()
            })
            .fold(0.0_f64, f64::max)
    }

    // Keep the exit tangent separate even when adding it to a much larger
    // transition rate would round it away in the diagonal.
    fn row_term<S: Real>(&self, i: usize, k: usize, x: &[S], gaps: &[S]) -> (T, S) {
        let j = self.col_idx[k];
        match &self.exits {
            Some(rates) if j == i => (rates[i], x[i]),
            Some(_) if !gaps.is_empty() => (
                self.vals[k],
                band_difference(gaps, self.kl.max(self.ku), j, i),
            ),
            Some(_) => (self.vals[k], x[j] - x[i]),
            None => (self.vals[k], x[j]),
        }
    }

    fn matvec_f64(&self, x: &[f64]) -> Vec<f64> {
        (0..self.n)
            .map(|i| {
                (self.row_ptr[i]..self.row_ptr[i + 1])
                    .map(|idx| {
                        let (a, v) = self.row_term(i, idx, x, &[]);
                        a.val() * v
                    })
                    .sum()
            })
            .collect()
    }

    fn has_any_ad(&self) -> bool {
        self.vals
            .iter()
            .chain(self.exits.iter().flatten())
            .any(|v| v.has_nonzero_derivative_lanes())
    }
}

#[inline]
fn clamp_primal_prob<T: Real>(x: T) -> T {
    let v = x.val();
    let clamped = v.clamp(0.0, 1.0);
    if clamped == v {
        x
    } else if clamped == 0.0 {
        x - v
    } else {
        (x - v) + clamped
    }
}

/// Equilibrated banded LU in LAPACK `dgbtrf`-style column storage. Transient
/// generators use known row sums, other matrices use partial pivoting.
struct BandedLu {
    n: usize,
    kl: usize,
    ku: usize,
    ld: usize,
    ab: Vec<f64>,
    inv_diag: Vec<f64>,
    inv_row_scale: Vec<f64>,
    inv_col_scale: Vec<f64>,
    col_scale: Vec<f64>,
    use_col_scale: bool,
    ipiv: Vec<usize>,
    exits: Option<Vec<f64>>,
}

// Upper band stores x[i] - x[j] for i < j.
fn band_difference<S: Real>(gaps: &[S], width: usize, i: usize, j: usize) -> S {
    if i < j {
        gaps[i * width + (j - i) - 1]
    } else {
        -gaps[j * width + (i - j) - 1]
    }
}

impl BandedLu {
    fn factorize_sparse<T: Real>(a: &SparseMatrixT<T>) -> Result<Self> {
        let n = a.n;
        let kl = a.kl.min(n.saturating_sub(1));
        let ku = a.ku.min(n.saturating_sub(1));
        let ld = 2 * kl + ku + 1;
        let diag_row = kl + ku;

        let mut row_norms = vec![0.0_f64; n];
        let mut col_norms = vec![0.0_f64; n];
        let mut diag_vals = vec![0.0_f64; n];
        for i in 0..n {
            for idx in a.row_ptr[i]..a.row_ptr[i + 1] {
                let j = a.col_idx[idx];
                let v = a.vals[idx].val();
                if !v.is_finite() {
                    return Err(QueueReactiveLobError::NonFinite("banded matrix entry"));
                }
                let av = v.abs();
                row_norms[i] += av;
                col_norms[j] += av;
                if i == j {
                    diag_vals[i] += v;
                }
            }
        }

        let mut min_row_diag = f64::INFINITY;
        let mut min_col_diag = f64::INFINITY;
        for i in 0..n {
            if !row_norms[i].is_finite() || row_norms[i] == 0.0 {
                return Err(QueueReactiveLobError::SingularGenerator(
                    "zero or non-finite row in banded matrix",
                ));
            }
            if !col_norms[i].is_finite() || col_norms[i] == 0.0 {
                return Err(QueueReactiveLobError::SingularGenerator(
                    "zero or non-finite column in banded matrix",
                ));
            }
            let d_abs = diag_vals[i].abs();
            min_row_diag = min_row_diag.min(d_abs / row_norms[i]);
            min_col_diag = min_col_diag.min(d_abs / col_norms[i]);
        }

        // Row-dominant matrices (`-G`) equilibrate directly by row norms; column-dominant
        // matrices (`-G^T`, anchored stationary systems) equilibrate columns first then rows
        // so multi-scale states with huge exit-rate ratios preserve unit equilibrated rows.
        let use_col_scale = a.exits.is_none() && min_col_diag > min_row_diag;
        let mut col_scale = vec![1.0_f64; n];
        let mut inv_col_scale = vec![1.0_f64; n];
        let mut inv_row_scale = vec![0.0_f64; n];

        if use_col_scale {
            for j in 0..n {
                col_scale[j] = col_norms[j];
                let inv_c = 1.0 / col_norms[j];
                if !inv_c.is_finite() {
                    return Err(QueueReactiveLobError::SingularGenerator(
                        "non-finite column equilibration scale",
                    ));
                }
                inv_col_scale[j] = inv_c;
            }
            for i in 0..n {
                let mut eq_row_sum = 0.0_f64;
                for idx in a.row_ptr[i]..a.row_ptr[i + 1] {
                    let j = a.col_idx[idx];
                    eq_row_sum += (a.vals[idx].val() * inv_col_scale[j]).abs();
                }
                let inv_r = 1.0 / eq_row_sum;
                if !eq_row_sum.is_finite() || eq_row_sum == 0.0 || !inv_r.is_finite() {
                    return Err(QueueReactiveLobError::SingularGenerator(
                        "non-finite row equilibration scale",
                    ));
                }
                inv_row_scale[i] = inv_r;
            }
        } else {
            for i in 0..n {
                let inv_r = 1.0 / row_norms[i];
                if !inv_r.is_finite() {
                    return Err(QueueReactiveLobError::SingularGenerator(
                        "non-finite row equilibration scale",
                    ));
                }
                inv_row_scale[i] = inv_r;
            }
        }

        let mut ab = vec![0.0_f64; n * ld];
        for i in 0..n {
            let inv_r = inv_row_scale[i];
            for idx in a.row_ptr[i]..a.row_ptr[i + 1] {
                let j = a.col_idx[idx];
                let v = if use_col_scale {
                    (a.vals[idx].val() * inv_col_scale[j]) * inv_r
                } else {
                    a.vals[idx].val() * inv_r
                };
                if !v.is_finite() {
                    return Err(QueueReactiveLobError::NonFinite(
                        "equilibrated banded matrix entry",
                    ));
                }
                ab[j * ld + (diag_row + i) - j] += v;
            }
        }

        // A cancellation-free pivot can be tiny relative to the transition
        // rates. Keep the relative conditioning guard for ordinary LU.
        let pivot_tol = if a.exits.is_some() { 0. } else { 1e-14 };
        let mut ipiv = vec![0usize; n];
        let mut inv_diag = vec![0.0_f64; n];
        let mut exits = a.exits.as_ref().map(|rates| {
            rates
                .iter()
                .zip(&inv_row_scale)
                .map(|(r, s)| r.val() * s)
                .collect::<Vec<_>>()
        });

        for j in 0..n {
            let i_max = (j + kl).min(n - 1);
            let mut piv_row = j;
            let pivot = if let Some(w) = &exits {
                // GTH-like elimination (arXiv:1406.7301, Algorithm 1) with
                // v = 1. Each pivot adds the surviving exit and transition
                // rates, avoiding cancellation when fills are rare.
                let mut d = w[j];
                for c in (j + 1)..=(j + ku).min(n - 1) {
                    d -= ab[c * ld + diag_row + j - c];
                }
                ab[j * ld + diag_row] = d;
                d
            } else {
                let mut largest = ab[j * ld + diag_row].abs();
                for i in (j + 1)..=i_max {
                    let v_abs = ab[j * ld + diag_row + (i - j)].abs();
                    if v_abs > largest {
                        largest = v_abs;
                        piv_row = i;
                    }
                }
                largest
            };
            if !pivot.is_finite() || pivot <= pivot_tol {
                return Err(QueueReactiveLobError::SingularGenerator(
                    "zero or near-singular pivot in banded LU",
                ));
            }
            ipiv[j] = piv_row;

            let c_max = (j + kl + ku).min(n - 1);
            if piv_row != j {
                for c in j..=c_max {
                    let r1 = (diag_row + j) - c;
                    let r2 = (diag_row + piv_row) - c;
                    ab.swap(c * ld + r1, c * ld + r2);
                }
            }

            let inv_p = 1.0 / ab[j * ld + diag_row];
            if !inv_p.is_finite() {
                return Err(QueueReactiveLobError::SingularGenerator(
                    "non-finite reciprocal pivot",
                ));
            }
            inv_diag[j] = inv_p;

            let j_base = j * ld + diag_row - j;
            for i in (j + 1)..=i_max {
                ab[j_base + i] *= inv_p;
                if let Some(w) = &mut exits {
                    w[i] -= ab[j_base + i] * w[j];
                }
            }
            for c in (j + 1)..=c_max {
                let u_jc = ab[c * ld + (diag_row + j) - c];
                if u_jc != 0.0 {
                    let c_base = c * ld + diag_row - c;
                    for i in (j + 1)..=i_max {
                        let l_ij = ab[j_base + i];
                        if l_ij != 0.0 {
                            ab[c_base + i] -= l_ij * u_jc;
                        }
                    }
                }
            }
        }
        Ok(Self {
            n,
            kl,
            ku,
            ld,
            ab,
            inv_diag,
            inv_row_scale,
            inv_col_scale,
            col_scale,
            use_col_scale,
            ipiv,
            exits,
        })
    }

    /// Applies `A_0^{-1} = D_c^{-1} A_eq^{-1} D_r^{-1}` to a vector of `<S: Real>`
    /// (`f64`, `Dual`, `Dual2`, `TapeVar`) using only linear `f64` multiplier operations.
    fn solve<S: Real>(&self, rhs: &[S], recover: bool) -> (Vec<S>, Vec<S>) {
        let (n, ld, diag_row) = (self.n, self.ld, self.kl + self.ku);
        let mut x: Vec<S> = rhs
            .iter()
            .zip(&self.inv_row_scale)
            .map(|(&v, &rs)| {
                if v.val() != 0.0 || v.has_nonzero_derivative_lanes() {
                    v * rs
                } else {
                    S::zero()
                }
            })
            .collect();

        for j in 0..n {
            let p = self.ipiv[j];
            if p != j {
                x.swap(j, p);
            }
            let xj = x[j];
            if xj.val() != 0.0 || xj.has_nonzero_derivative_lanes() {
                let i_max = (j + self.kl).min(n - 1);
                let j_base = j * ld + diag_row - j;
                for i in (j + 1)..=i_max {
                    let l_ij = self.ab[j_base + i];
                    if l_ij != 0.0 {
                        x[i] -= xj * l_ij;
                    }
                }
            }
        }

        let width = self.kl.max(self.ku);
        let mut gaps = if recover {
            vec![S::zero(); n * width]
        } else {
            Vec::new()
        };
        for j in (0..n).rev() {
            // Recover adjacent differences before rounding x[j]. Subtract
            // x[i] times the reduced row sum from U x = y, then backsolve
            // for x[j] - x[i] from already computed differences x[c] - x[i].
            if recover && let Some(w) = &self.exits {
                for i in j + 1..=(j + width).min(n - 1) {
                    let mut gap = x[j] - x[i] * w[j];
                    for c in j + 1..=(j + self.ku).min(n - 1) {
                        let u = self.ab[c * ld + (diag_row + j) - c];
                        if c != i && u != 0. {
                            gap -= band_difference(&gaps, width, c, i) * u;
                        }
                    }
                    gaps[j * width + (i - j) - 1] = gap * self.inv_diag[j];
                }
            }
            let c_max = (j + self.kl + self.ku).min(n - 1);
            let mut acc = x[j];
            for c in (j + 1)..=c_max {
                let u_jc = self.ab[c * ld + (diag_row + j) - c];
                if u_jc != 0.0 {
                    let xc = x[c];
                    if xc.val() != 0.0 || xc.has_nonzero_derivative_lanes() {
                        acc -= xc * u_jc;
                    }
                }
            }
            x[j] = if acc.val() != 0.0 || acc.has_nonzero_derivative_lanes() {
                acc * self.inv_diag[j]
            } else {
                S::zero()
            };
        }

        if self.use_col_scale {
            for (xj, &cs) in x.iter_mut().zip(&self.inv_col_scale) {
                if xj.val() != 0.0 || xj.has_nonzero_derivative_lanes() {
                    *xj = *xj * cs;
                }
            }
        }
        (x, gaps)
    }
}

/// Solve `A(p) u(p) = b(p)` for all columns with one equilibrated banded LU.
/// Starting from the centered residual at the primal solution, apply
/// `δₖ₊₁ = −A₀⁻¹(A − A₀)δₖ` until the next term exceeds the derivative order.
/// For probability columns only the primal is clamped.
fn solve_sparse_banded_ift<T: Real>(
    a: &SparseMatrixT<T>,
    rhs_cols: &[(&[T], bool)],
) -> Result<Vec<Vec<T>>> {
    let n = a.n;
    if rhs_cols.is_empty() {
        return Ok(Vec::new());
    }
    for &(b, _) in rhs_cols {
        if b.len() != n {
            return Err(QueueReactiveLobError::DimensionMismatch);
        }
        if b.iter().any(|x| !x.all_lanes_finite()) {
            return Err(QueueReactiveLobError::NonFinite("linear system RHS"));
        }
    }

    let lu = BandedLu::factorize_sparse(a)?;
    let a_has_ad = a.has_any_ad();
    let passes = if a_has_ad { T::derivative_order() } else { 1 };
    let recover = a_has_ad
        && a.exits.is_some()
        && lu
            .inv_diag
            .iter()
            .any(|d| d.abs() * f64::EPSILON.sqrt() > 1.);
    let mut solutions = Vec::with_capacity(rhs_cols.len());

    for &(b, clamp_prob) in rhs_cols {
        let b0: Vec<f64> = b.iter().map(|v| v.val()).collect();
        let b_inf = b0.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let (mut u0, gaps0) = if b_inf == 0.0 {
            (vec![0.0_f64; n], Vec::new())
        } else {
            let (sol, gaps) = lu.solve(&b0, recover);
            if sol.iter().any(|v| !v.is_finite()) {
                return Err(QueueReactiveLobError::NonFinite(
                    "banded LU primal solution",
                ));
            }
            let res_eq_inf = a
                .matvec_f64(&sol)
                .iter()
                .zip(&b0)
                .enumerate()
                .map(|(i, (l, r))| (l - r).abs() * lu.inv_row_scale[i])
                .fold(0.0_f64, f64::max);
            let z_inf = sol
                .iter()
                .zip(&lu.col_scale)
                .map(|(&u, &cs)| (u * cs).abs())
                .fold(0.0_f64, f64::max);
            let y_inf = b0
                .iter()
                .zip(&lu.inv_row_scale)
                .map(|(&bi, &rs)| (bi * rs).abs())
                .fold(0.0_f64, f64::max);
            if !res_eq_inf.is_finite()
                || !z_inf.is_finite()
                || !y_inf.is_finite()
                || res_eq_inf > 1e-8 * (z_inf + y_inf)
            {
                return Err(QueueReactiveLobError::SingularGenerator(
                    "banded LU residual too large",
                ));
            }
            (sol, gaps)
        };

        if clamp_prob {
            for v in &mut u0 {
                *v = v.clamp(0.0, 1.0);
            }
        }

        if !a_has_ad && !b.iter().any(|x| x.has_nonzero_derivative_lanes()) {
            solutions.push(u0.into_iter().map(T::from_f64).collect());
            continue;
        }

        let mut rhs = vec![T::zero(); n];
        for i in 0..n {
            let mut acc = b[i];
            for idx in a.row_ptr[i]..a.row_ptr[i + 1] {
                let (a_ij, u0_j) = a.row_term(i, idx, &u0, &gaps0);
                if u0_j != 0.0 {
                    acc -= a_ij * u0_j;
                }
            }
            rhs[i] = acc - acc.val();
        }
        let mut out: Vec<_> = u0.into_iter().map(T::from_f64).collect();
        for pass in 1..=passes {
            let (delta, gaps) = lu.solve(&rhs, recover && pass < passes);
            for (u, &du) in out.iter_mut().zip(&delta) {
                *u += du;
            }
            if pass == passes {
                break;
            }
            for (i, r) in rhs.iter_mut().enumerate() {
                let mut acc = T::zero();
                for idx in a.row_ptr[i]..a.row_ptr[i + 1] {
                    let (a_ij, d_j) = a.row_term(i, idx, &delta, &gaps);
                    if a_ij.has_nonzero_derivative_lanes() && d_j.has_nonzero_derivative_lanes() {
                        acc -= (a_ij - a_ij.val()) * d_j;
                    }
                }
                *r = acc;
            }
        }
        if out.iter().any(|v| !v.all_lanes_finite()) {
            return Err(QueueReactiveLobError::NonFinite("IFT derivative lift"));
        }
        solutions.push(out);
    }
    Ok(solutions)
}

fn verify_absorbing_reachability<T: Real>(
    n: usize,
    forward_edges: &[Vec<usize>],
    exit_rates: &[T],
    label: &'static str,
) -> Result<()> {
    let mut rev = vec![Vec::new(); n];
    for (u, nbrs) in forward_edges.iter().enumerate() {
        for &v in nbrs {
            rev[v].push(u);
        }
    }
    let mut visited = vec![false; n];
    let mut q = VecDeque::new();
    for (i, &er) in exit_rates.iter().enumerate() {
        if er.val() > 0.0 {
            visited[i] = true;
            q.push_back(i);
        }
    }
    while let Some(v) = q.pop_front() {
        for &u in &rev[v] {
            if !visited[u] {
                visited[u] = true;
                q.push_back(u);
            }
        }
    }
    if visited.iter().all(|&ok| ok) {
        Ok(())
    } else {
        Err(QueueReactiveLobError::SingularGenerator(label))
    }
}

fn verify_strongly_connected(
    n: usize,
    forward_edges: &[Vec<usize>],
    label: &'static str,
) -> Result<()> {
    let bfs_all = |adj: &[Vec<usize>]| -> bool {
        let mut vis = vec![false; n];
        let mut q = VecDeque::from([0usize]);
        vis[0] = true;
        let mut count = 1usize;
        while let Some(u) = q.pop_front() {
            for &v in &adj[u] {
                if !vis[v] {
                    vis[v] = true;
                    count += 1;
                    q.push_back(v);
                }
            }
        }
        count == n
    };
    if !bfs_all(forward_edges) {
        return Err(QueueReactiveLobError::SingularGenerator(label));
    }
    let mut rev = vec![Vec::new(); n];
    for (u, nbrs) in forward_edges.iter().enumerate() {
        for &v in nbrs {
            rev[v].push(u);
        }
    }
    if !bfs_all(&rev) {
        return Err(QueueReactiveLobError::SingularGenerator(label));
    }
    Ok(())
}

// ============================================================================
// Engine 1: 2D Mid-Price Move Analytics
// ============================================================================

/// Full-grid exact up-move probabilities and expected hitting times on `{1..=Q_max}^2`.
#[derive(Clone, Debug, PartialEq)]
pub struct MidPriceMoveAnalytics<T: Real = f64> {
    /// Maximum queue capacity `Q_max`.
    pub max_queue_size: usize,
    /// Flat `Q_max x Q_max` grid of `P(ask depletes before bid | q_b, q_a)`.
    pub up_move_probabilities: Vec<T>,
    /// Flat `Q_max x Q_max` grid of `E[tau_move | q_b, q_a]`.
    pub expected_times_to_move: Vec<T>,
}

impl<T: Real> MidPriceMoveAnalytics<T> {
    fn value_at(&self, grid: &[T], q_b: usize, q_a: usize) -> Result<T> {
        square_entry(
            grid,
            self.max_queue_size,
            false,
            q_b,
            q_a,
            "query requires 1 <= q_b, q_a <= Q_max",
        )
        .copied()
    }

    /// Exact probability that the best ask depletes before the best bid from `(q_b, q_a)`.
    pub fn up_move_probability(&self, q_b: usize, q_a: usize) -> Result<T> {
        self.value_at(&self.up_move_probabilities, q_b, q_a)
    }

    /// Exact probability that the best bid depletes before the best ask (`1 - up_move_probability`).
    pub fn down_move_probability(&self, q_b: usize, q_a: usize) -> Result<T> {
        self.up_move_probability(q_b, q_a).map(|p| T::one() - p)
    }

    /// Exact expected waiting time until either best bid or best ask depletes from `(q_b, q_a)`.
    pub fn expected_time_to_move(&self, q_b: usize, q_a: usize) -> Result<T> {
        self.value_at(&self.expected_times_to_move, q_b, q_a)
    }
}

fn build_interior_2d_system<T: Real>(
    model: &QueueReactiveModel2D<T>,
) -> Result<(SparseMatrixT<T>, Vec<T>, Vec<T>)> {
    let q_max = model.validate_internal(MAX_QUEUE_SIZE_2D)?;
    let n = q_max * q_max;
    let mut rows = Vec::with_capacity(n);
    let mut b_up = vec![T::zero(); n];
    let mut b_down = vec![T::zero(); n];
    let mut edges = vec![Vec::with_capacity(4); n];
    let mut exits = vec![T::zero(); n];

    for qb in 1..=q_max {
        for qa in 1..=q_max {
            let i = (qb - 1) * q_max + (qa - 1);
            let st = &model.states[model.state_index(qb, qa)];
            let (d_b, d_a) = (st.bid_depletion(), st.ask_depletion());
            let lam_b = if qb < q_max { st.bid_limit } else { T::zero() };
            let lam_a = if qa < q_max { st.ask_limit } else { T::zero() };
            let diag = lam_b + d_b + lam_a + d_a;
            if diag.val() <= 0.0 {
                return Err(QueueReactiveLobError::SingularGenerator(
                    "zero exit intensity on interior state",
                ));
            }

            let mut row = Vec::with_capacity(5);
            row.push((i, diag));
            if qb < q_max {
                push_ctmc_edge(&mut row, &mut edges[i], qb * q_max + (qa - 1), lam_b, true);
            }
            if qb > 1 {
                push_ctmc_edge(
                    &mut row,
                    &mut edges[i],
                    (qb - 2) * q_max + (qa - 1),
                    d_b,
                    true,
                );
            } else {
                b_down[i] = d_b;
                exits[i] += d_b;
            }
            if qa < q_max {
                push_ctmc_edge(&mut row, &mut edges[i], (qb - 1) * q_max + qa, lam_a, true);
            }
            if qa > 1 {
                push_ctmc_edge(
                    &mut row,
                    &mut edges[i],
                    (qb - 1) * q_max + (qa - 2),
                    d_a,
                    true,
                );
            } else {
                b_up[i] = d_a;
                exits[i] += d_a;
            }
            rows.push(row);
        }
    }

    verify_absorbing_reachability(
        n,
        &edges,
        &exits,
        "non-absorbing or reducible 2D LOB generator (zero boundary depletion)",
    )?;
    Ok((SparseMatrixT::transient(rows, exits)?, b_up, b_down))
}

/// Computes exact full-grid mid-price up-move probabilities and expected times to move
/// on `{1..=Q_max}^2` via banded LU with implicit differentiation.
pub fn try_mid_price_move_analytics<T: Real>(
    model: &QueueReactiveModel2D<T>,
) -> Result<MidPriceMoveAnalytics<T>> {
    TapeScope::rollback_on_err(|| {
        let (neg_g, b_up, _) = build_interior_2d_system(model)?;
        let ones = vec![T::one(); neg_g.n];
        let mut sols = solve_sparse_banded_ift(&neg_g, &[(&b_up, true), (&ones, false)])?;
        let expected_times_to_move = sols.pop().expect("tau solution");
        let up_move_probabilities = sols.pop().expect("u solution");
        Ok(MidPriceMoveAnalytics {
            max_queue_size: model.max_queue_size,
            up_move_probabilities,
            expected_times_to_move,
        })
    })
}

/// Convenience wrapper for [`try_mid_price_move_analytics`] on a decoupled [`QueueReactiveModelI`].
pub fn try_mid_price_move_analytics_model_i<T: Real>(
    model: &QueueReactiveModelI<T>,
) -> Result<MidPriceMoveAnalytics<T>> {
    TapeScope::rollback_on_err(|| {
        try_mid_price_move_analytics(&QueueReactiveModel2D::from_model_i(model)?)
    })
}

// ============================================================================
// Engine 2: 1D Birth–Death Hitting & FIFO Queue-Position Fill Analytics
// ============================================================================

/// Exact 1D birth–death hitting probabilities (`0` vs `Q_max`) and expected hitting times.
#[derive(Clone, Debug, PartialEq)]
pub struct BirthDeathHittingAnalytics<T: Real = f64> {
    /// Upper boundary `Q_max >= 1`.
    pub max_queue_size: usize,
    /// `P_q(tau_0 < tau_{Q_max})` for `q in 0..=Q_max` (`[0] = 1`, `[Q_max] = 0`).
    pub hit_zero_before_max_probabilities: Vec<T>,
    /// `P_q(tau_{Q_max} < tau_0)` for `q in 0..=Q_max` (`[0] = 0`, `[Q_max] = 1`).
    pub hit_max_before_zero_probabilities: Vec<T>,
    /// `E_q[min(tau_0, tau_{Q_max})]` for `q in 0..=Q_max` (`[0] = 0`, `[Q_max] = 0`).
    pub expected_exit_times: Vec<T>,
    /// `E_q[tau_0]` under reflecting upper boundary at `Q_max` (`[0] = 0`).
    /// Absent if any state cannot reach zero or a duration or derivative overflows.
    pub expected_depletion_times_reflecting: Option<Vec<T>>,
}

/// Exact subtraction-free 1D birth–death reflecting-depletion passage-time recurrence:
/// `delta[Q_max] = 1 / d(Q_max)`, `delta[k] = (1 + lambda(k) * delta[k + 1]) / d(k)`,
/// `E_q[tau_0^refl] = sum_{k=1}^q delta[k]`.
///
/// Rolls back any inner tape ops and returns `None` if `d(k) == 0` or any lane overflows.
fn compute_birth_death_reflecting_times<T: Real>(
    levels: &[QueueLevelIntensities<T>],
    q_max: usize,
) -> Option<Vec<T>> {
    if !(1..=q_max).all(|q| levels[q].cancel.val() + levels[q].market_order.val() > 0.0) {
        return None;
    }
    let solve = |scale: bool| {
        TapeScope::rollback_on_err(|| -> std::result::Result<Vec<T>, ()> {
            let mut delta = vec![T::zero(); q_max + 1];
            // The cap is outside the absorbing generator. Its two live rates
            // can each be finite even when their sum overflows.
            let cap = levels[q_max];
            let last = if !scale && (cap.cancel.val() + cap.market_order.val()).is_finite() {
                T::one() / cap.total_depletion()
            } else {
                T::from_f64(0.5) / (cap.cancel * 0.5 + cap.market_order * 0.5)
            };
            if !last.all_lanes_finite() {
                return Err(());
            }
            delta[q_max] = last;
            for k in (1..q_max).rev() {
                let arrival = levels[k].limit_arrival;
                let wait = delta[k + 1];
                let depletion = levels[k].total_depletion();
                let step = if scale {
                    T::one() / depletion
                        + ql_math::scaled_math::scaled_mul_ratio(
                            arrival,
                            wait,
                            depletion,
                            ql_ad::ScaledJetCoeff::from_f64(1.),
                        )
                } else {
                    (T::one() + arrival * wait) / depletion
                };
                if !step.all_lanes_finite() {
                    return Err(());
                }
                delta[k] = step;
            }
            let mut acc = T::zero();
            for dk in &mut delta[1..] {
                acc += *dk;
                if !acc.all_lanes_finite() {
                    return Err(());
                }
                *dk = acc;
            }
            Ok(delta)
        })
    };
    // Preserve ordinary rounding. If a rate sum or λ * delta overflows
    // a lane before division, repeat the recurrence in scaled units.
    solve(false).or_else(|_| solve(true)).ok()
}

/// Computes normalized 1D product-form weights `w[k] = rho[k] / rho[max_idx]` where
/// `rho[0] = 1` and `rho[k] = rho[k - 1] * (step_num[k - 1] / step_den[k - 1])`, using
/// `.ln()`-free outward propagation from `max_idx = argmax log(rho)` with automatic rollback
/// and outward log-space fallback on extreme non-monotone valleys.
fn compute_product_form_weights<T: Real>(step_num: &[T], step_den: &[T]) -> Result<Option<Vec<T>>> {
    let n = step_num.len() + 1;
    let mut log_w_f64 = Vec::with_capacity(n);
    log_w_f64.push(0.0_f64);
    let mut max_idx = 0usize;
    let mut max_log = 0.0_f64;
    for k in 1..n {
        let lw = log_w_f64[k - 1] + step_num[k - 1].val().ln() - step_den[k - 1].val().ln();
        if !lw.is_finite() {
            return Err(QueueReactiveLobError::NonFinite(
                "1D product-form log weight",
            ));
        }
        if lw > max_log {
            max_log = lw;
            max_idx = k;
        }
        log_w_f64.push(lw);
    }

    // Detect deep non-monotone valley recoveries moving outward from `max_idx`, where
    // direct multiplication can underflow into subnormals before climbing back up.
    let mut has_deep_valley = false;
    let mut min_left = max_log;
    for &lw in log_w_f64[..max_idx].iter().rev() {
        if lw - min_left > 50.0 {
            has_deep_valley = true;
            break;
        }
        min_left = min_left.min(lw);
    }
    if !has_deep_valley {
        let mut min_right = max_log;
        for &lw in &log_w_f64[(max_idx + 1)..] {
            if lw - min_right > 50.0 {
                has_deep_valley = true;
                break;
            }
            min_right = min_right.min(lw);
        }
    }

    if !has_deep_valley {
        let direct = TapeScope::rollback_on_err(|| -> std::result::Result<Vec<T>, ()> {
            let mut w = vec![T::zero(); n];
            w[max_idx] = T::one();
            for k in (1..=max_idx).rev() {
                let val = w[k] * (step_den[k - 1] / step_num[k - 1]);
                if !val.all_lanes_finite() {
                    return Err(());
                }
                w[k - 1] = val;
            }
            for k in (max_idx + 1)..n {
                let val = w[k - 1] * (step_num[k - 1] / step_den[k - 1]);
                if !val.all_lanes_finite() {
                    return Err(());
                }
                w[k] = val;
            }
            for (k, wk) in w.iter().enumerate() {
                let ref_w = (log_w_f64[k] - max_log).exp();
                let ok = if ref_w <= 1e-300 {
                    wk.val().abs() <= 1e-290
                } else {
                    (wk.val() - ref_w).abs() <= 1e-12 * ref_w
                };
                if !ok {
                    return Err(());
                }
            }
            Ok(w)
        });
        if let Ok(w) = direct {
            return Ok(Some(w));
        }
    }

    let log_space = TapeScope::rollback_on_err(|| -> std::result::Result<Vec<T>, ()> {
        let mut log_rel = vec![T::zero(); n];
        for k in (1..=max_idx).rev() {
            let lr = log_rel[k] + step_den[k - 1].ln() - step_num[k - 1].ln();
            if !lr.all_lanes_finite() {
                return Err(());
            }
            log_rel[k - 1] = lr;
        }
        for k in (max_idx + 1)..n {
            let lr = log_rel[k - 1] + step_num[k - 1].ln() - step_den[k - 1].ln();
            if !lr.all_lanes_finite() {
                return Err(());
            }
            log_rel[k] = lr;
        }
        let mut w = Vec::with_capacity(n);
        for lr in log_rel {
            let val = lr.exp();
            if !val.all_lanes_finite() {
                return Err(());
            }
            w.push(val);
        }
        Ok(w)
    });
    Ok(log_space.ok())
}

/// Computes exact 1D birth–death gambler's ruin hitting probabilities (`0` vs `Q_max`) and
/// expected hitting times with implicit differentiation.
pub fn try_birth_death_hitting<T: Real>(
    levels: &[QueueLevelIntensities<T>],
) -> Result<BirthDeathHittingAnalytics<T>> {
    TapeScope::rollback_on_err(|| {
        let q_max = validate_level_slice(levels, MAX_QUEUE_SIZE_1D, "1D birth-death intensities")?;
        if q_max == 1 {
            return Ok(BirthDeathHittingAnalytics {
                max_queue_size: 1,
                hit_zero_before_max_probabilities: vec![T::one(), T::zero()],
                hit_max_before_zero_probabilities: vec![T::zero(), T::one()],
                expected_exit_times: vec![T::zero(), T::zero()],
                expected_depletion_times_reflecting: compute_birth_death_reflecting_times(
                    levels, 1,
                ),
            });
        }

        let m = q_max - 1;
        let mut all_pos = true;
        let mut rows = Vec::with_capacity(m);
        let mut b_zero = vec![T::zero(); m];
        let mut edges = vec![Vec::with_capacity(2); m];
        let mut exits = vec![T::zero(); m];

        for (i, lvl) in levels[1..q_max].iter().enumerate() {
            let q = i + 1;
            let (lam, d) = (lvl.limit_arrival, lvl.total_depletion());
            all_pos &= lam.val() > 0.0 && d.val() > 0.0;
            let diag = lam + d;
            if diag.val() <= 0.0 {
                return Err(QueueReactiveLobError::SingularGenerator(
                    "zero exit rate in 1D birth-death",
                ));
            }
            let mut row = Vec::with_capacity(3);
            row.push((i, diag));
            if q > 1 {
                push_ctmc_edge(&mut row, &mut edges[i], i - 1, d, true);
            } else {
                b_zero[i] = d;
                exits[i] += d;
            }
            if q < q_max - 1 {
                push_ctmc_edge(&mut row, &mut edges[i], i + 1, lam, true);
            } else {
                exits[i] += lam;
            }
            rows.push(row);
        }

        verify_absorbing_reachability(m, &edges, &exits, "1D birth-death cannot reach {0, Q_max}")?;
        let neg_g = SparseMatrixT::transient(rows, exits)?;
        let ones = vec![T::one(); m];

        let closed_form = if all_pos {
            TapeScope::rollback_on_err(|| -> std::result::Result<(Vec<T>, Vec<T>), ()> {
                let step_num: Vec<T> = (1..q_max).map(|q| levels[q].total_depletion()).collect();
                let step_den: Vec<T> = (1..q_max).map(|q| levels[q].limit_arrival).collect();
                let Some(w) = compute_product_form_weights(&step_num, &step_den).map_err(|_| ())?
                else {
                    return Err(());
                };
                let (mut pref, mut suff) = (vec![T::zero(); q_max + 1], vec![T::zero(); q_max + 1]);
                for k in 0..q_max {
                    pref[k + 1] = pref[k] + w[k];
                }
                for k in (0..q_max).rev() {
                    suff[k] = suff[k + 1] + w[k];
                }
                let tot = suff[0];
                if !tot.all_lanes_finite() || tot.val() <= 0.0 {
                    return Err(());
                }
                let mut h0 = Vec::with_capacity(q_max + 1);
                let mut hq = Vec::with_capacity(q_max + 1);
                h0.push(T::one());
                hq.push(T::zero());
                for k in 1..q_max {
                    let p0 = clamp_primal_prob(suff[k] / tot);
                    let pq = clamp_primal_prob(pref[k] / tot);
                    if !p0.all_lanes_finite() || !pq.all_lanes_finite() {
                        return Err(());
                    }
                    h0.push(p0);
                    hq.push(pq);
                }
                h0.push(T::zero());
                hq.push(T::one());
                Ok((h0, hq))
            })
            .ok()
        } else {
            None
        };

        let (h0, hq, tau_int) = if let Some((h0, hq)) = closed_form {
            let tau = solve_sparse_banded_ift(&neg_g, &[(&ones, false)])?
                .pop()
                .expect("exit time");
            (h0, hq, tau)
        } else {
            let mut sols = solve_sparse_banded_ift(&neg_g, &[(&b_zero, true), (&ones, false)])?;
            let tau = sols.pop().expect("exit time");
            let h0_int = sols.pop().expect("hit zero");
            let mut h0 = Vec::with_capacity(q_max + 1);
            let mut hq = Vec::with_capacity(q_max + 1);
            h0.push(T::one());
            hq.push(T::zero());
            for &v in &h0_int {
                h0.push(v);
                hq.push(T::one() - v);
            }
            h0.push(T::zero());
            hq.push(T::one());
            (h0, hq, tau)
        };

        if h0.iter().any(|x| !x.all_lanes_finite())
            || hq.iter().any(|x| !x.all_lanes_finite())
            || tau_int.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(QueueReactiveLobError::NonFinite(
                "1D birth-death hitting analytics",
            ));
        }

        let mut expected_exit_times = Vec::with_capacity(q_max + 1);
        expected_exit_times.push(T::zero());
        expected_exit_times.extend(tau_int);
        expected_exit_times.push(T::zero());

        let expected_depletion_times_reflecting =
            compute_birth_death_reflecting_times(levels, q_max);

        Ok(BirthDeathHittingAnalytics {
            max_queue_size: q_max,
            hit_zero_before_max_probabilities: h0,
            hit_max_before_zero_probabilities: hq,
            expected_exit_times,
            expected_depletion_times_reflecting,
        })
    })
}

#[inline]
fn fifo_tri_index(q_max: usize, a: usize, b: usize) -> usize {
    a * (2 * q_max + 1 - a) / 2 + b
}

#[inline]
fn fifo_tri_count(q_max: usize) -> Result<usize> {
    q_max
        .checked_add(1)
        .and_then(|next| q_max.checked_mul(next))
        .map(|size| size / 2)
        .ok_or(QueueReactiveLobError::DimensionMismatch)
}

#[inline]
fn validate_fifo_position(k: usize, q_own: usize, q_max: usize) -> Result<(usize, usize)> {
    if q_own == 0 || q_own > q_max || k == 0 || k > q_own {
        return Err(QueueReactiveLobError::InvalidInput(
            "FIFO query requires 1 <= k <= q_own <= Q_max",
        ));
    }
    Ok((k - 1, q_own - k))
}

fn fifo_entry<T: Copy>(
    grid: &[T],
    q_max: usize,
    k: usize,
    q_own: usize,
    q_opp: Option<usize>,
) -> Result<T> {
    let (a, b) = validate_fifo_position(k, q_own, q_max)?;
    let (layer, layers) = match q_opp {
        None => (0, 1),
        Some(q) if (1..=q_max).contains(&q) => (q - 1, q_max),
        Some(_) => {
            return Err(QueueReactiveLobError::InvalidInput(
                "3D query requires 1 <= q_opp <= Q_max",
            ));
        }
    };
    let count = fifo_tri_count(q_max)?;
    if layers.checked_mul(count) != Some(grid.len()) {
        return Err(QueueReactiveLobError::DimensionMismatch);
    }
    Ok(grid[layer * count + fifo_tri_index(q_max, a, b)])
}

/// Exact FIFO queue-position fill analytics on the triangular `(a, b)` CTMC
/// (`a = k - 1` lots ahead, `b = q_own - k` lots behind, total queue `q = a + 1 + b <= Q_max`).
///
/// # Queue-Position Dynamics
/// - FIFO market orders hit the front of the queue at rate `mu(q)`: `a -> a - 1` for `a > 0`;
///   at `a = 0` (`k = 1`), rate `mu(1 + b)` **fills** our resting order.
/// - Other resting orders cancel uniformly pro-rata at per-lot hazard `c(q) / q` (our own order
///   does not self-cancel): `a -> a - 1` at rate `(a / q) * c(q)` and `b -> b - 1` at rate `(b / q) * c(q)`.
/// - New limit orders join the back of the queue: `b -> b + 1` at rate `lambda(q)` for `q < Q_max`
///   (reflecting upper boundary at `q = Q_max`).
#[derive(Clone, Debug, PartialEq)]
pub struct FifoFillAnalytics<T: Real = f64> {
    /// Maximum queue capacity `Q_max`.
    pub max_queue_size: usize,
    /// Exact expected fill time `E[tau_fill | a, b]` over the triangular `(a, b)` state space.
    pub expected_fill_times: Vec<T>,
    /// Optional finite-horizon fill probability `P(tau_fill <= horizon | a, b)` via uniformization.
    pub fill_probabilities_within_horizon: Option<Vec<T>>,
    /// Finite horizon `t` used for `fill_probabilities_within_horizon`, if requested.
    pub horizon: Option<T>,
}

impl<T: Real> FifoFillAnalytics<T> {
    /// Exact expected fill time for a resting limit order at FIFO position `k in 1..=q_own`.
    pub fn expected_fill_time(
        &self,
        priority_position_k: usize,
        own_queue_size: usize,
    ) -> Result<T> {
        fifo_entry(
            &self.expected_fill_times,
            self.max_queue_size,
            priority_position_k,
            own_queue_size,
            None,
        )
    }

    /// Exact finite-horizon fill probability `P(tau_fill <= horizon | k, q_own)` if requested.
    pub fn fill_probability_within_horizon(
        &self,
        priority_position_k: usize,
        own_queue_size: usize,
    ) -> Result<T> {
        let probs = self.fill_probabilities_within_horizon.as_ref().ok_or(
            QueueReactiveLobError::InvalidInput("finite-horizon fill probability not requested"),
        )?;
        fifo_entry(
            probs,
            self.max_queue_size,
            priority_position_k,
            own_queue_size,
            None,
        )
    }
}

/// Computes exact FIFO queue-position fill times (and optional finite-horizon fill probabilities
/// via nonnegative uniformization) on the triangular `(a, b)` CTMC (`a + 1 + b <= Q_max`).
pub fn try_fifo_fill_analytics<T: Real>(
    levels: &[QueueLevelIntensities<T>],
    horizon: Option<T>,
) -> Result<FifoFillAnalytics<T>> {
    TapeScope::rollback_on_err(|| {
        let q_max =
            validate_level_slice(levels, MAX_QUEUE_SIZE_2D, "FIFO queue level intensities")?;
        if let Some(h) = horizon {
            validate_nonneg_finite(&[h], "FIFO fill horizon")?;
        }

        let m = fifo_tri_count(q_max)?;
        let mut rows = Vec::with_capacity(m);
        let mut edges = vec![Vec::with_capacity(3); m];
        let mut exits = vec![T::zero(); m];
        let mut max_diag = 0.0_f64;

        for a in 0..q_max {
            for b in 0..(q_max - a) {
                let i = fifo_tri_index(q_max, a, b);
                let q = a + 1 + b;
                let lvl = &levels[q];
                let mu = lvl.market_order;
                let c_ahead = lvl.cancel * (a as f64 / q as f64);
                let c_behind = lvl.cancel * (b as f64 / q as f64);
                let lam = if q < q_max {
                    lvl.limit_arrival
                } else {
                    T::zero()
                };
                let rate_a_dec = mu + c_ahead;
                let diag = rate_a_dec + c_behind + lam;
                if diag.val() <= 0.0 {
                    return Err(QueueReactiveLobError::SingularGenerator(
                        "zero exit intensity on FIFO state",
                    ));
                }
                max_diag = max_diag.max(diag.val());

                let mut row = Vec::with_capacity(4);
                row.push((i, diag));
                if a > 0 {
                    push_ctmc_edge(
                        &mut row,
                        &mut edges[i],
                        fifo_tri_index(q_max, a - 1, b),
                        rate_a_dec,
                        true,
                    );
                } else {
                    exits[i] = mu;
                }
                if b > 0 {
                    push_ctmc_edge(
                        &mut row,
                        &mut edges[i],
                        fifo_tri_index(q_max, a, b - 1),
                        c_behind,
                        true,
                    );
                }
                if q < q_max {
                    push_ctmc_edge(
                        &mut row,
                        &mut edges[i],
                        fifo_tri_index(q_max, a, b + 1),
                        lam,
                        true,
                    );
                }
                rows.push(row);
            }
        }

        verify_absorbing_reachability(
            m,
            &edges,
            &exits,
            "FIFO fill absorption unreachable (market_order intensity is zero on reachable front states)",
        )?;
        let neg_g = SparseMatrixT::transient(rows, exits)?;
        let ones = vec![T::one(); m];
        let expected_fill_times = solve_sparse_banded_ift(&neg_g, &[(&ones, false)])?
            .pop()
            .expect("FIFO expected fill time");
        let fill_probabilities_within_horizon = horizon
            .map(|t| compute_uniformized_absorption_prob(&neg_g, max_diag, t))
            .transpose()?;
        Ok(FifoFillAnalytics {
            max_queue_size: q_max,
            expected_fill_times,
            fill_probabilities_within_horizon,
            horizon,
        })
    })
}

/// Computes `P(tau_abs <= t) = 1 - exp(G t) 1` via cancellation-free nonnegative uniformization,
/// using `O(log(gamma * t))` nonnegative binary repeated squaring of `(S(tau_0), f(tau_0))` for
/// stiff horizons on moderate state counts (`m <= 136`, covering `Q_max <= 16`) and sparse `O(nnz)`
/// stepping for larger grids, preserving exact `<T: Real>` 1st- and 2nd-order derivatives.
fn compute_uniformized_absorption_prob<T: Real>(
    neg_g: &SparseMatrixT<T>,
    max_diag: f64,
    horizon: T,
) -> Result<Vec<T>> {
    const STEP_MU: f64 = 20.0;
    const SQUARING_STEP_MU: f64 = 3.0;
    const DENSE_SQUARING_MAX_STATES: usize = 136;
    const MAX_FULL_STEPS: usize = 4_096;
    const MAX_SPARSE_AD_STEPS: usize = 256;
    const MAX_SPARSE_AD_OPS: usize = 4_000_000;

    let m = neg_g.n;
    let b_abs = neg_g
        .exits
        .as_deref()
        .ok_or(QueueReactiveLobError::DimensionMismatch)?;
    if horizon.val() == 0.0 && !horizon.has_nonzero_derivative_lanes() {
        return Ok(vec![T::zero(); m]);
    }
    // Scale the Poisson clock with the generator even when the time unit changes.
    let gamma = (1.05 * max_diag).clamp(f64::MIN_POSITIVE, f64::MAX);
    let total_gt = gamma * horizon.val();
    if !total_gt.is_finite() {
        return Err(QueueReactiveLobError::NonFinite(
            "uniformization rate-horizon product overflow",
        ));
    }
    let inv_gamma = 1.0 / gamma;

    // For large state spaces (`m > DENSE_SQUARING_MAX_STATES`) beyond a single step, run a
    // pure-`f64` survival pre-pass before recording any `<T: Real>` ops so fast absorption
    // returns `Ok(vec![T::one(); m])` with zero leaked tape ops and unsafe budgets fail fast.
    let sparse_plan = if total_gt > STEP_MU && m > DENSE_SQUARING_MAX_STATES {
        let dt_fixed = STEP_MU * inv_gamma;
        let mut k_full_f64 = (horizon.val() / dt_fixed).floor();
        if k_full_f64 > 0.0 && k_full_f64 * dt_fixed > horizon.val() {
            k_full_f64 -= 1.0;
        }
        let steps_cap = if k_full_f64 > MAX_FULL_STEPS as f64 {
            MAX_FULL_STEPS
        } else {
            k_full_f64 as usize
        };

        let mu_fixed = dt_fixed * gamma;
        let mut ws_fixed_f64 = Vec::with_capacity((mu_fixed as usize) + 48);
        let mut w_f = (-mu_fixed).exp();
        ws_fixed_f64.push(w_f);
        let mut k_fixed = 0usize;
        while k_fixed < 120
            && (k_fixed < 8
                || (k_fixed as f64) <= mu_fixed
                || w_f * (mu_fixed / ((k_fixed as f64) + 1.0 - mu_fixed)) > 1e-18)
        {
            k_fixed += 1;
            w_f *= mu_fixed / (k_fixed as f64);
            ws_fixed_f64.push(w_f);
        }

        let mut p_vals_f64 = Vec::with_capacity(neg_g.vals.len());
        for i in 0..m {
            for idx in neg_g.row_ptr[i]..neg_g.row_ptr[i + 1] {
                let j = neg_g.col_idx[idx];
                let v = neg_g.vals[idx].val();
                p_vals_f64.push(if j == i {
                    1.0 - v * inv_gamma
                } else {
                    -v * inv_gamma
                });
            }
        }

        let mut surv_f64 = vec![1.0_f64; m];
        let mut s_cur = vec![0.0_f64; m];
        let mut s_tmp = vec![0.0_f64; m];
        let mut next_s = vec![0.0_f64; m];
        let mut absorbed_all = false;
        for _ in 0..steps_cap {
            s_cur.copy_from_slice(&surv_f64);
            next_s.fill(0.0);
            for (n, &wf) in ws_fixed_f64.iter().enumerate() {
                for i in 0..m {
                    next_s[i] += wf * s_cur[i];
                }
                if n < k_fixed {
                    for i in 0..m {
                        let mut acc = 0.0_f64;
                        for idx in neg_g.row_ptr[i]..neg_g.row_ptr[i + 1] {
                            acc += p_vals_f64[idx] * s_cur[neg_g.col_idx[idx]];
                        }
                        s_tmp[i] = acc;
                    }
                    std::mem::swap(&mut s_cur, &mut s_tmp);
                }
            }
            std::mem::swap(&mut surv_f64, &mut next_s);
            let max_surv = surv_f64.iter().copied().fold(0.0_f64, f64::max);
            if !max_surv.is_finite() {
                return Err(QueueReactiveLobError::NonFinite(
                    "uniformized survival pre-pass",
                ));
            }
            if max_surv < 1e-30 {
                absorbed_all = true;
                break;
            }
        }

        if absorbed_all {
            return Ok(vec![T::one(); m]);
        }
        if k_full_f64 > MAX_FULL_STEPS as f64 {
            return Err(QueueReactiveLobError::InvalidInput(
                "FIFO uniformization horizon exceeds safe step budget",
            ));
        }

        let k_full = k_full_f64 as usize;
        let has_ad = neg_g.has_any_ad() || horizon.has_nonzero_derivative_lanes();
        if has_ad {
            let est_ops_per_step = (k_fixed + 1).saturating_mul(2 * neg_g.vals.len() + 2 * m);
            let est_total_ad_ops = (k_full + 2).saturating_mul(est_ops_per_step);
            if k_full > MAX_SPARSE_AD_STEPS || est_total_ad_ops > MAX_SPARSE_AD_OPS {
                return Err(QueueReactiveLobError::InvalidInput(
                    "FIFO uniformization AD horizon exceeds safe tape budget",
                ));
            }
        }
        Some((dt_fixed, k_full_f64, k_full))
    } else {
        None
    };

    let exec_result = TapeScope::rollback_on_err(
        || -> std::result::Result<Vec<T>, Option<QueueReactiveLobError>> {
            let mut p_rows = Vec::with_capacity(m);
            for i in 0..m {
                let mut row = Vec::with_capacity(neg_g.row_ptr[i + 1] - neg_g.row_ptr[i]);
                for idx in neg_g.row_ptr[i]..neg_g.row_ptr[i + 1] {
                    let j = neg_g.col_idx[idx];
                    let v = neg_g.vals[idx];
                    row.push((
                        j,
                        if j == i {
                            T::one() - v * inv_gamma
                        } else {
                            -v * inv_gamma
                        },
                    ));
                }
                p_rows.push(row);
            }
            let p_mat = SparseMatrixT::from_rows(m, p_rows).map_err(Some)?;
            let d_abs: Vec<T> = b_abs.iter().map(|&v| v * inv_gamma).collect();

            let p_mul_t = |v: &[T]| -> Vec<T> {
                (0..m)
                    .map(|i| {
                        let mut acc = T::zero();
                        for idx in p_mat.row_ptr[i]..p_mat.row_ptr[i + 1] {
                            let vj = v[p_mat.col_idx[idx]];
                            if vj.val() != 0.0 || vj.has_nonzero_derivative_lanes() {
                                acc += p_mat.vals[idx] * vj;
                            }
                        }
                        acc
                    })
                    .collect()
            };

            let poisson_weights = |mu: T| -> Vec<T> {
                let mu_f = mu.val();
                let mut w_f = (-mu_f).exp();
                let mut k_max = 0usize;
                while k_max < 120
                    && (k_max < 8
                        || (k_max as f64) <= mu_f
                        || w_f * (mu_f / ((k_max as f64) + 1.0 - mu_f)) > 1e-18)
                {
                    k_max += 1;
                    w_f *= mu_f / (k_max as f64);
                }
                let mut ws = Vec::with_capacity(k_max + 1);
                let mut w = (-mu).exp();
                ws.push(w);
                for n in 1..=k_max {
                    w = w * mu / T::from_f64(n as f64);
                    ws.push(w);
                }
                ws
            };

            let apply_step_fill = |ws: &[T]| -> Vec<T> {
                let mut q_n = vec![T::zero(); m];
                let mut f_s = vec![T::zero(); m];
                for &wn in ws.iter().skip(1) {
                    let pq = p_mul_t(&q_n);
                    for i in 0..m {
                        q_n[i] = d_abs[i] + pq[i];
                        f_s[i] += wn * q_n[i];
                    }
                }
                f_s
            };

            if total_gt <= STEP_MU {
                let ws = poisson_weights(horizon * gamma);
                Ok(apply_step_fill(&ws))
            } else if let Some((dt_fixed, k_full_f64, k_full)) = sparse_plan {
                if k_full == 0 {
                    let ws = poisson_weights(horizon * gamma);
                    return Ok(apply_step_fill(&ws));
                }
                let apply_step_surv = |ws: &[T], v0: &[T]| -> Vec<T> {
                    let k_max = ws.len() - 1;
                    let mut v = v0.to_vec();
                    let mut out = vec![T::zero(); m];
                    for (n, &wn) in ws.iter().enumerate() {
                        for i in 0..m {
                            out[i] += wn * v[i];
                        }
                        if n < k_max {
                            v = p_mul_t(&v);
                        }
                    }
                    out
                };

                let ws_fixed = poisson_weights(T::from_f64(dt_fixed * gamma));
                let f_fixed = apply_step_fill(&ws_fixed);
                let mut f_full = f_fixed.clone();
                for _ in 1..k_full {
                    let mut next_f = apply_step_surv(&ws_fixed, &f_full);
                    for i in 0..m {
                        next_f[i] += f_fixed[i];
                    }
                    f_full = next_f;
                }
                let rem_t = horizon - T::from_f64(k_full_f64 * dt_fixed);
                if rem_t.val() == 0.0 && !rem_t.has_nonzero_derivative_lanes() {
                    Ok(f_full)
                } else {
                    let ws_rem = poisson_weights(rem_t * gamma);
                    let f_rem = apply_step_fill(&ws_rem);
                    let mut total = apply_step_surv(&ws_rem, &f_full);
                    for i in 0..m {
                        total[i] += f_rem[i];
                    }
                    Ok(total)
                }
            } else {
                // Nonnegative binary repeated squaring (`m <= DENSE_SQUARING_MAX_STATES`):
                // `tau_0 = horizon * 2^{-l}`, `gamma * tau_0 <= 3`.
                let l = (total_gt / SQUARING_STEP_MU).log2().ceil().max(1.0) as u32;
                let mut tau_0 = horizon;
                let mut rem_l = l;
                while rem_l > 512 {
                    tau_0 = tau_0 * 0.5_f64.powi(512);
                    rem_l -= 512;
                }
                tau_0 = tau_0 * 0.5_f64.powi(rem_l as i32);

                let ws_0 = poisson_weights(tau_0 * gamma);
                let mut f = apply_step_fill(&ws_0);

                // Build substochastic propagator S(tau_0) = sum_{n=0}^{k_max} ws_0[n] P^n via Horner's rule.
                let k_max = ws_0.len() - 1;
                let mut s_mat = vec![T::zero(); m * m];
                let w_last = ws_0[k_max];
                for i in 0..m {
                    s_mat[i * m + i] = w_last;
                }
                let mut next_s = vec![T::zero(); m * m];
                let mut touched = vec![false; m];
                let mut nz_cols: Vec<Vec<usize>> = vec![Vec::new(); m];

                for n in (0..k_max).rev() {
                    next_s.fill(T::zero());
                    for (k, cols) in nz_cols.iter_mut().enumerate() {
                        cols.clear();
                        let row_off = k * m;
                        for j in 0..m {
                            let v = s_mat[row_off + j];
                            if v.val() != 0.0 || v.has_nonzero_derivative_lanes() {
                                cols.push(j);
                            }
                        }
                    }
                    for i in 0..m {
                        touched.fill(false);
                        let out_off = i * m;
                        for idx in p_mat.row_ptr[i]..p_mat.row_ptr[i + 1] {
                            let k = p_mat.col_idx[idx];
                            let p_ik = p_mat.vals[idx];
                            if p_ik.val() == 0.0 && !p_ik.has_nonzero_derivative_lanes() {
                                continue;
                            }
                            let k_off = k * m;
                            for &j in &nz_cols[k] {
                                let prod = p_ik * s_mat[k_off + j];
                                if touched[j] {
                                    next_s[out_off + j] += prod;
                                } else {
                                    next_s[out_off + j] = prod;
                                    touched[j] = true;
                                }
                            }
                        }
                        let wn = ws_0[n];
                        if wn.val() != 0.0 || wn.has_nonzero_derivative_lanes() {
                            if touched[i] {
                                next_s[out_off + i] += wn;
                            } else {
                                next_s[out_off + i] = wn;
                            }
                        }
                    }
                    std::mem::swap(&mut s_mat, &mut next_s);
                }

                let mut next_f = vec![T::zero(); m];
                for step in 0..l {
                    // A tiny survival-row rounding error doubles on each squaring.
                    // Restore S*1 + f = 1 via the largest surviving component,
                    // retaining small fill and transition probabilities and jets.
                    for (row, &filled) in s_mat.chunks_exact_mut(m).zip(&f) {
                        if filled.val() >= 0.5 {
                            continue;
                        }
                        let peak =
                            (1..m).fold(0, |p, j| if row[j].val() > row[p].val() { j } else { p });
                        let mut rest = filled;
                        for (j, &v) in row.iter().enumerate() {
                            if j != peak && (v.val() != 0. || v.has_nonzero_derivative_lanes()) {
                                rest += v;
                            }
                        }
                        row[peak] = T::one() - rest;
                    }
                    for i in 0..m {
                        let row_off = i * m;
                        let mut acc = f[i];
                        for j in 0..m {
                            let s_ij = s_mat[row_off + j];
                            if s_ij.val() == 0.0 && !s_ij.has_nonzero_derivative_lanes() {
                                continue;
                            }
                            let fj = f[j];
                            if fj.val() != 0.0 || fj.has_nonzero_derivative_lanes() {
                                acc += s_ij * fj;
                            }
                        }
                        next_f[i] = acc;
                    }
                    std::mem::swap(&mut f, &mut next_f);

                    if step + 1 == l {
                        break;
                    }

                    let max_surv_row: f64 = (0..m)
                        .map(|i| {
                            s_mat[i * m..(i + 1) * m]
                                .iter()
                                .map(|v| v.val().abs())
                                .sum::<f64>()
                        })
                        .fold(0.0_f64, f64::max);
                    if !max_surv_row.is_finite() {
                        return Err(Some(QueueReactiveLobError::NonFinite(
                            "uniformized propagator matrix",
                        )));
                    }
                    if max_surv_row < 1e-150 {
                        return Err(None);
                    }

                    next_s.fill(T::zero());
                    for (k, cols) in nz_cols.iter_mut().enumerate() {
                        cols.clear();
                        let row_off = k * m;
                        for j in 0..m {
                            let v = s_mat[row_off + j];
                            if v.val() != 0.0 || v.has_nonzero_derivative_lanes() {
                                cols.push(j);
                            }
                        }
                    }
                    for i in 0..m {
                        touched.fill(false);
                        let out_off = i * m;
                        for &k in &nz_cols[i] {
                            let s_ik = s_mat[out_off + k];
                            let k_off = k * m;
                            for &j in &nz_cols[k] {
                                let prod = s_ik * s_mat[k_off + j];
                                if touched[j] {
                                    next_s[out_off + j] += prod;
                                } else {
                                    next_s[out_off + j] = prod;
                                    touched[j] = true;
                                }
                            }
                        }
                    }
                    std::mem::swap(&mut s_mat, &mut next_s);
                }

                Ok(f)
            }
        },
    );

    let f_acc = match exec_result {
        Ok(v) => v,
        Err(None) => return Ok(vec![T::one(); m]),
        Err(Some(e)) => return Err(e),
    };

    if f_acc.iter().any(|x| !x.all_lanes_finite()) {
        return Err(QueueReactiveLobError::NonFinite(
            "uniformized fill probability",
        ));
    }
    Ok(f_acc.into_iter().map(clamp_primal_prob).collect())
}

/// Exact 2D `(a, q_opp)` competing-risk fill-before-price-move analytics for front-dependent
/// or constant-rate Model I queues (`Q_max <= MAX_QUEUE_SIZE_2D`).
#[derive(Clone, Debug, PartialEq)]
pub struct FifoCompetingRisk2DAnalytics<T: Real = f64> {
    /// Maximum queue capacity `Q_max`.
    pub max_queue_size: usize,
    /// Flat `Q_max x Q_max` grid of `P(fill before q_opp depletes | a, q_opp)`.
    pub fill_probabilities: Vec<T>,
    /// Flat `Q_max x Q_max` grid of expected stopping time `E[min(tau_fill, tau_opp)]`.
    pub expected_stopping_times: Vec<T>,
}

impl<T: Real> FifoCompetingRisk2DAnalytics<T> {
    fn value_at(&self, grid: &[T], k: usize, q_opp: usize) -> Result<T> {
        square_entry(
            grid,
            self.max_queue_size,
            false,
            k,
            q_opp,
            "2D competing-risk query requires 1 <= k, q_opp <= Q_max",
        )
        .copied()
    }

    /// Exact probability of filling at priority position `k = a + 1` before `q_opp` depletes.
    pub fn fill_probability(&self, priority_position_k: usize, opp_queue_size: usize) -> Result<T> {
        self.value_at(
            &self.fill_probabilities,
            priority_position_k,
            opp_queue_size,
        )
    }

    /// Exact expected time until either fill or opposing-queue depletion.
    pub fn expected_stopping_time(
        &self,
        priority_position_k: usize,
        opp_queue_size: usize,
    ) -> Result<T> {
        self.value_at(
            &self.expected_stopping_times,
            priority_position_k,
            opp_queue_size,
        )
    }
}

/// Computes exact 2D `(a, q_opp)` competing-risk fill-before-price-move probabilities when
/// own-side front advancement depends only on `a = k - 1` lots ahead (`front_mo[a]` and
/// `front_cancel_ahead[a]`), while the opposing queue evolves with `opp_levels[1..=Q_max]`.
///
/// When own-side market orders are constant (`mu`) and cancellation is constant per-lot
/// (`c(q) = q * c_lot`, so `front_cancel_ahead[a] = a * c_lot`), this 2D model is an exact
/// lumping of the full 3D `(a, b, q_opp)` CTMC for any own-side limit-arrival curve.
pub fn try_fifo_fill_before_move_front_2d<T: Real>(
    front_mo: &[T],
    front_cancel_ahead: &[T],
    opp_levels: &[QueueLevelIntensities<T>],
) -> Result<FifoCompetingRisk2DAnalytics<T>> {
    TapeScope::rollback_on_err(|| {
        let q_max =
            validate_level_slice(opp_levels, MAX_QUEUE_SIZE_2D, "opposing queue intensities")?;
        if front_mo.len() != q_max || front_cancel_ahead.len() != q_max {
            return Err(QueueReactiveLobError::DimensionMismatch);
        }
        validate_nonneg_finite(front_mo, "front_mo")?;
        validate_nonneg_finite(front_cancel_ahead, "front_cancel_ahead")?;

        let n = q_max * q_max;
        let mut rows = Vec::with_capacity(n);
        let mut b_fill = vec![T::zero(); n];
        let mut edges = vec![Vec::with_capacity(3); n];
        let mut exits = vec![T::zero(); n];

        for a in 0..q_max {
            for (opp_idx, opp_lvl) in opp_levels[1..=q_max].iter().enumerate() {
                let q_opp = opp_idx + 1;
                let i = a * q_max + opp_idx;
                let mu = front_mo[a];
                let rate_a_dec = mu
                    + if a > 0 {
                        front_cancel_ahead[a]
                    } else {
                        T::zero()
                    };
                let opp_lam = if q_opp < q_max {
                    opp_lvl.limit_arrival
                } else {
                    T::zero()
                };
                let opp_dep = opp_lvl.total_depletion();
                let diag = rate_a_dec + opp_lam + opp_dep;
                if diag.val() <= 0.0 {
                    return Err(QueueReactiveLobError::SingularGenerator(
                        "zero exit intensity in 2D competing risk",
                    ));
                }

                let mut row = Vec::with_capacity(4);
                row.push((i, diag));
                if a > 0 {
                    push_ctmc_edge(
                        &mut row,
                        &mut edges[i],
                        (a - 1) * q_max + (q_opp - 1),
                        rate_a_dec,
                        true,
                    );
                } else {
                    b_fill[i] = mu;
                    exits[i] += mu;
                }
                if q_opp < q_max {
                    push_ctmc_edge(&mut row, &mut edges[i], a * q_max + q_opp, opp_lam, true);
                }
                if q_opp > 1 {
                    push_ctmc_edge(
                        &mut row,
                        &mut edges[i],
                        a * q_max + (q_opp - 2),
                        opp_dep,
                        true,
                    );
                } else {
                    exits[i] += opp_dep;
                }
                rows.push(row);
            }
        }

        verify_absorbing_reachability(
            n,
            &edges,
            &exits,
            "2D competing-risk CTMC cannot reach fill or opposing-queue depletion",
        )?;
        let neg_g = SparseMatrixT::transient(rows, exits)?;
        let ones = vec![T::one(); n];
        let mut sols = solve_sparse_banded_ift(&neg_g, &[(&b_fill, true), (&ones, false)])?;
        let expected_stopping_times = sols.pop().expect("2D stopping time");
        let fill_probabilities = sols.pop().expect("2D fill probability");
        Ok(FifoCompetingRisk2DAnalytics {
            max_queue_size: q_max,
            fill_probabilities,
            expected_stopping_times,
        })
    })
}

/// Convenience wrapper for [`try_fifo_fill_before_move_front_2d`] with constant own-side
/// market-order rate `own_market_order` and constant per-lot cancellation hazard
/// `own_per_lot_cancel` (`front_cancel_ahead[a] = a * own_per_lot_cancel`).
pub fn try_fifo_fill_before_move_constant_rate_2d<T: Real>(
    own_market_order: T,
    own_per_lot_cancel: T,
    opp_levels: &[QueueLevelIntensities<T>],
) -> Result<FifoCompetingRisk2DAnalytics<T>> {
    TapeScope::rollback_on_err(|| {
        let q_max =
            validate_level_slice(opp_levels, MAX_QUEUE_SIZE_2D, "opposing queue intensities")?;
        validate_nonneg_finite(
            &[own_market_order, own_per_lot_cancel],
            "constant own-side rates",
        )?;
        let front_mo = vec![own_market_order; q_max];
        let front_cancel_ahead: Vec<T> = (0..q_max)
            .map(|a| own_per_lot_cancel * (a as f64))
            .collect();
        try_fifo_fill_before_move_front_2d(&front_mo, &front_cancel_ahead, opp_levels)
    })
}

/// Exact 3D `(a, b, q_opp)` competing-risk fill-before-price-move analytics for general
/// queue-reactive Model I and coupled 2D models (`Q_max <= MAX_QUEUE_SIZE_3D_COMPETING`).
#[derive(Clone, Debug, PartialEq)]
pub struct FifoCompetingRisk3DAnalytics<T: Real = f64> {
    /// Maximum queue capacity `Q_max` (`<= MAX_QUEUE_SIZE_3D_COMPETING`).
    pub max_queue_size: usize,
    /// Side on which our resting order sits.
    pub side: OrderSide,
    /// Flat grid of `P(fill before opposing queue depletes | a, b, q_opp)`.
    pub fill_probabilities: Vec<T>,
    /// Flat grid of expected stopping time `E[min(tau_fill, tau_opp) | a, b, q_opp]`.
    pub expected_stopping_times: Vec<T>,
}

impl<T: Real> FifoCompetingRisk3DAnalytics<T> {
    /// Exact probability of filling at FIFO position `k in 1..=q_own` before `q_opp` depletes.
    pub fn fill_probability(
        &self,
        priority_position_k: usize,
        own_queue_size: usize,
        opp_queue_size: usize,
    ) -> Result<T> {
        fifo_entry(
            &self.fill_probabilities,
            self.max_queue_size,
            priority_position_k,
            own_queue_size,
            Some(opp_queue_size),
        )
    }

    /// Exact expected time until either fill or opposing-queue depletion.
    pub fn expected_stopping_time(
        &self,
        priority_position_k: usize,
        own_queue_size: usize,
        opp_queue_size: usize,
    ) -> Result<T> {
        fifo_entry(
            &self.expected_stopping_times,
            self.max_queue_size,
            priority_position_k,
            own_queue_size,
            Some(opp_queue_size),
        )
    }
}

/// Computes exact 3D `(a, b, q_opp)` competing-risk fill-before-price-move probabilities and
/// expected stopping times for a general coupled [`QueueReactiveModel2D`] (`Q_max <= 14`) via
/// banded LU (`kl = ku = Q_max*(Q_max+1)/2`) with implicit differentiation.
pub fn try_fifo_fill_before_move_3d<T: Real>(
    model: &QueueReactiveModel2D<T>,
    side: OrderSide,
) -> Result<FifoCompetingRisk3DAnalytics<T>> {
    TapeScope::rollback_on_err(|| {
        let q_max = model.validate_internal(MAX_QUEUE_SIZE_3D_COMPETING)?;
        let tri = fifo_tri_count(q_max)?;
        let n = q_max * tri;
        let mut rows = Vec::with_capacity(n);
        let mut b_fill = vec![T::zero(); n];
        let mut edges = vec![Vec::with_capacity(5); n];
        let mut exits = vec![T::zero(); n];

        for q_opp in 1..=q_max {
            let opp_off = (q_opp - 1) * tri;
            for a in 0..q_max {
                for b in 0..(q_max - a) {
                    let ab_idx = fifo_tri_index(q_max, a, b);
                    let i = opp_off + ab_idx;
                    let q_own = a + 1 + b;
                    let (qb, qa) = match side {
                        OrderSide::Bid => (q_own, q_opp),
                        OrderSide::Ask => (q_opp, q_own),
                    };
                    let st = &model.states[model.state_index(qb, qa)];
                    let (own, opp) = match side {
                        OrderSide::Bid => (st.bid_level(), st.ask_level()),
                        OrderSide::Ask => (st.ask_level(), st.bid_level()),
                    };
                    let mu_own = own.market_order;
                    let c_ahead = own.cancel * (a as f64 / q_own as f64);
                    let c_behind = own.cancel * (b as f64 / q_own as f64);
                    let lam_own = if q_own < q_max {
                        own.limit_arrival
                    } else {
                        T::zero()
                    };
                    let lam_opp = if q_opp < q_max {
                        opp.limit_arrival
                    } else {
                        T::zero()
                    };
                    let dep_opp = opp.total_depletion();
                    let rate_a_dec = mu_own + c_ahead;
                    let diag = rate_a_dec + c_behind + lam_own + lam_opp + dep_opp;
                    if diag.val() <= 0.0 {
                        return Err(QueueReactiveLobError::SingularGenerator(
                            "zero exit intensity in 3D competing risk",
                        ));
                    }

                    let mut row = Vec::with_capacity(6);
                    row.push((i, diag));
                    if a > 0 {
                        push_ctmc_edge(
                            &mut row,
                            &mut edges[i],
                            opp_off + fifo_tri_index(q_max, a - 1, b),
                            rate_a_dec,
                            true,
                        );
                    } else {
                        b_fill[i] = mu_own;
                        exits[i] += mu_own;
                    }
                    if b > 0 {
                        push_ctmc_edge(
                            &mut row,
                            &mut edges[i],
                            opp_off + fifo_tri_index(q_max, a, b - 1),
                            c_behind,
                            true,
                        );
                    }
                    if q_own < q_max {
                        push_ctmc_edge(
                            &mut row,
                            &mut edges[i],
                            opp_off + fifo_tri_index(q_max, a, b + 1),
                            lam_own,
                            true,
                        );
                    }
                    if q_opp < q_max {
                        push_ctmc_edge(
                            &mut row,
                            &mut edges[i],
                            q_opp * tri + ab_idx,
                            lam_opp,
                            true,
                        );
                    }
                    if q_opp > 1 {
                        push_ctmc_edge(
                            &mut row,
                            &mut edges[i],
                            (q_opp - 2) * tri + ab_idx,
                            dep_opp,
                            true,
                        );
                    } else {
                        exits[i] += dep_opp;
                    }
                    rows.push(row);
                }
            }
        }

        verify_absorbing_reachability(
            n,
            &edges,
            &exits,
            "3D competing-risk CTMC cannot reach fill or opposing-queue depletion",
        )?;
        let neg_g = SparseMatrixT::transient(rows, exits)?;
        let ones = vec![T::one(); n];
        let mut sols = solve_sparse_banded_ift(&neg_g, &[(&b_fill, true), (&ones, false)])?;
        let expected_stopping_times = sols.pop().expect("3D stopping time");
        let fill_probabilities = sols.pop().expect("3D fill probability");
        Ok(FifoCompetingRisk3DAnalytics {
            max_queue_size: q_max,
            side,
            fill_probabilities,
            expected_stopping_times,
        })
    })
}

/// Convenience wrapper for [`try_fifo_fill_before_move_3d`] on a decoupled [`QueueReactiveModelI`].
pub fn try_fifo_fill_before_move_3d_model_i<T: Real>(
    model: &QueueReactiveModelI<T>,
    side: OrderSide,
) -> Result<FifoCompetingRisk3DAnalytics<T>> {
    TapeScope::rollback_on_err(|| {
        try_fifo_fill_before_move_3d(&QueueReactiveModel2D::from_model_i(model)?, side)
    })
}

// ============================================================================
// Engine 3: Stationary Distributions (Model I Product Form & General 2D)
// ============================================================================

/// Exact HLR (2015) Proposition 1 product-form stationary distribution for a single queue side.
#[derive(Clone, Debug, PartialEq)]
pub struct StationaryDistribution1D<T: Real = f64> {
    /// Maximum queue capacity `Q_max`.
    pub max_queue_size: usize,
    /// Stationary probabilities `pi(q)` for `q in 0..=Q_max` (`sum = 1`).
    pub probabilities: Vec<T>,
}

impl<T: Real> StationaryDistribution1D<T> {
    /// Stationary expected queue depth `sum_{q=0}^{Q_max} q * pi(q)`.
    pub fn expected_queue_size(&self) -> T {
        self.probabilities
            .iter()
            .enumerate()
            .skip(1)
            .fold(T::zero(), |acc, (q, &p)| acc + p * (q as f64))
    }
}

/// Computes the exact log-space HLR (2015) Proposition 1 product-form stationary distribution
/// `pi(q) proportional to prod_{j=1}^q lambda(j - 1) / d(j)` on `{0..=Q_max}` with reflecting
/// boundaries at `0` and `Q_max`.
pub fn try_stationary_distribution_1d<T: Real>(
    levels: &[QueueLevelIntensities<T>],
) -> Result<StationaryDistribution1D<T>> {
    TapeScope::rollback_on_err(|| {
        let q_max = validate_level_slice(levels, MAX_QUEUE_SIZE_1D, "1D stationary intensities")?;
        let mut step_num = Vec::with_capacity(q_max);
        let mut step_den = Vec::with_capacity(q_max);
        for q in 1..=q_max {
            let (lam_prev, dep_q) = (levels[q - 1].limit_arrival, levels[q].total_depletion());
            if lam_prev.val() <= 0.0 || dep_q.val() <= 0.0 {
                return Err(QueueReactiveLobError::SingularGenerator(
                    "reducible 1D queue: requires lambda(q-1) > 0 and d(q) > 0 for all q in 1..=Q_max",
                ));
            }
            if !lam_prev.all_lanes_finite() || !dep_q.all_lanes_finite() {
                return Err(QueueReactiveLobError::NonFinite("1D stationary intensity"));
            }
            step_num.push(lam_prev);
            step_den.push(dep_q);
        }
        let unnorm = compute_product_form_weights(&step_num, &step_den)?
            .ok_or(QueueReactiveLobError::NonFinite("1D stationary weight"))?;
        let z = unnorm.iter().copied().fold(T::zero(), |a, b| a + b);
        if !z.all_lanes_finite() || z.val() <= 0.0 {
            return Err(QueueReactiveLobError::NonFinite(
                "1D stationary normalization",
            ));
        }
        let probabilities: Vec<T> = unnorm.into_iter().map(|w| w / z).collect();
        if probabilities.iter().any(|p| !p.all_lanes_finite()) {
            return Err(QueueReactiveLobError::NonFinite(
                "1D stationary distribution",
            ));
        }
        Ok(StationaryDistribution1D {
            max_queue_size: q_max,
            probabilities,
        })
    })
}

/// Exact product-form stationary distribution for HLR (2015) Model I (`pi(q_b, q_a) = pi_b(q_b) * pi_a(q_a)`).
#[derive(Clone, Debug, PartialEq)]
pub struct StationaryDistributionModelI<T: Real = f64> {
    /// Maximum queue capacity `Q_max`.
    pub max_queue_size: usize,
    /// Marginal bid stationary distribution `pi_b(q)` for `q in 0..=Q_max`.
    pub bid: Vec<T>,
    /// Marginal ask stationary distribution `pi_a(q)` for `q in 0..=Q_max`.
    pub ask: Vec<T>,
}

impl<T: Real> StationaryDistributionModelI<T> {
    /// Exact product-form joint stationary probability `pi_b(q_b) * pi_a(q_a)`.
    pub fn joint_probability(&self, q_b: usize, q_a: usize) -> Result<T> {
        if q_b > self.max_queue_size || q_a > self.max_queue_size {
            return Err(QueueReactiveLobError::InvalidInput(
                "queue size out of bounds",
            ));
        }
        if self.max_queue_size.checked_add(1) != Some(self.bid.len())
            || self.ask.len() != self.bid.len()
        {
            return Err(QueueReactiveLobError::DimensionMismatch);
        }
        Ok(self.bid[q_b] * self.ask[q_a])
    }

    /// Stationary expected bid queue depth.
    pub fn expected_bid_queue(&self) -> T {
        self.bid
            .iter()
            .enumerate()
            .skip(1)
            .fold(T::zero(), |a, (q, &p)| a + p * (q as f64))
    }

    /// Stationary expected ask queue depth.
    pub fn expected_ask_queue(&self) -> T {
        self.ask
            .iter()
            .enumerate()
            .skip(1)
            .fold(T::zero(), |a, (q, &p)| a + p * (q as f64))
    }
}

/// Computes the exact HLR (2015) Proposition 1 product-form stationary distribution for
/// [`QueueReactiveModelI`].
pub fn try_stationary_distribution_model_i<T: Real>(
    model: &QueueReactiveModelI<T>,
) -> Result<StationaryDistributionModelI<T>> {
    TapeScope::rollback_on_err(|| {
        let q_max = model.validate_internal(MAX_QUEUE_SIZE_1D)?;
        let bid = try_stationary_distribution_1d(&model.bid)?.probabilities;
        let ask = try_stationary_distribution_1d(&model.ask)?.probabilities;
        Ok(StationaryDistributionModelI {
            max_queue_size: q_max,
            bid,
            ask,
        })
    })
}

/// Stationary distribution of a coupled 2D queue-reactive LOB CTMC.
#[derive(Clone, Debug, PartialEq)]
pub struct StationaryDistribution2D<T: Real = f64> {
    /// Maximum queue capacity `Q_max`.
    pub max_queue_size: usize,
    /// `true` for [`RegenerationKernel::Reflecting`] on `{0..=Q_max}^2`;
    /// `false` for [`RegenerationKernel::ResetOnDepletion`] on `{1..=Q_max}^2`.
    pub includes_zero_state: bool,
    /// Flat row-major stationary probabilities summing to 1.
    pub probabilities: Vec<T>,
    /// Stationary up-move (ask depletion) arrival intensity under `ResetOnDepletion`.
    pub up_move_intensity: Option<T>,
    /// Stationary down-move (bid depletion) arrival intensity under `ResetOnDepletion`.
    pub down_move_intensity: Option<T>,
}

impl<T: Real> StationaryDistribution2D<T> {
    /// Checked lookup of stationary probability `pi(q_b, q_a)`.
    pub fn probability(&self, q_b: usize, q_a: usize) -> Result<T> {
        square_entry(
            &self.probabilities,
            self.max_queue_size,
            self.includes_zero_state,
            q_b,
            q_a,
            "queue size out of bounds for 2D stationary",
        )
        .copied()
    }

    /// Marginal bid distribution over `{0..=Q_max}` (or `{1..=Q_max}` when `includes_zero_state` is false).
    pub fn bid_marginal(&self) -> Vec<T> {
        let side = self.max_queue_size + usize::from(self.includes_zero_state);
        (0..side)
            .map(|r| (0..side).fold(T::zero(), |a, c| a + self.probabilities[r * side + c]))
            .collect()
    }

    /// Marginal ask distribution over `{0..=Q_max}` (or `{1..=Q_max}` when `includes_zero_state` is false).
    pub fn ask_marginal(&self) -> Vec<T> {
        let side = self.max_queue_size + usize::from(self.includes_zero_state);
        (0..side)
            .map(|c| (0..side).fold(T::zero(), |a, r| a + self.probabilities[r * side + c]))
            .collect()
    }
}

fn build_reflecting_2d_generator<T: Real>(
    model: &QueueReactiveModel2D<T>,
) -> Result<SparseMatrixT<T>> {
    let q_max = model.validate_internal(MAX_QUEUE_SIZE_2D)?;
    let side = q_max + 1;
    let n = side * side;
    let mut rows = Vec::with_capacity(n);
    let mut edges = vec![Vec::with_capacity(4); n];

    for qb in 0..=q_max {
        for qa in 0..=q_max {
            let i = qb * side + qa;
            let st = &model.states[i];
            let lam_b = if qb < q_max { st.bid_limit } else { T::zero() };
            let dep_b = if qb > 0 {
                st.bid_depletion()
            } else {
                T::zero()
            };
            let lam_a = if qa < q_max { st.ask_limit } else { T::zero() };
            let dep_a = if qa > 0 {
                st.ask_depletion()
            } else {
                T::zero()
            };

            let mut row = Vec::with_capacity(5);
            row.push((i, -(lam_b + dep_b + lam_a + dep_a)));
            if qb < q_max {
                push_ctmc_edge(&mut row, &mut edges[i], (qb + 1) * side + qa, lam_b, false);
            }
            if qb > 0 {
                push_ctmc_edge(&mut row, &mut edges[i], (qb - 1) * side + qa, dep_b, false);
            }
            if qa < q_max {
                push_ctmc_edge(&mut row, &mut edges[i], qb * side + (qa + 1), lam_a, false);
            }
            if qa > 0 {
                push_ctmc_edge(&mut row, &mut edges[i], qb * side + (qa - 1), dep_a, false);
            }
            rows.push(row);
        }
    }

    verify_strongly_connected(n, &edges, "2D reflecting CTMC generator is reducible")?;
    SparseMatrixT::from_rows(n, rows)
}

fn build_anchor_pinned_system<T: Real>(
    g_t: &SparseMatrixT<T>,
    anchor: usize,
) -> Result<(SparseMatrixT<T>, Vec<T>)> {
    let (n, m) = (g_t.n, g_t.n - 1);
    let map = |idx: usize| if idx < anchor { idx } else { idx - 1 };
    let mut rows = vec![Vec::new(); m];
    let mut rhs = vec![T::zero(); m];
    for i in 0..n {
        if i == anchor {
            continue;
        }
        let r_i = map(i);
        for k in g_t.row_ptr[i]..g_t.row_ptr[i + 1] {
            let (j, v) = (g_t.col_idx[k], g_t.vals[k]);
            if j == anchor {
                rhs[r_i] += v;
            } else {
                rows[r_i].push((map(j), -v));
            }
        }
    }
    Ok((SparseMatrixT::from_rows(m, rows)?, rhs))
}

fn marginal_drift_anchor_seeds<T: Real>(model: &QueueReactiveModel2D<T>) -> Vec<usize> {
    let q_max = model.max_queue_size;
    let side = q_max + 1;
    let n = side * side;
    let mut lam_b = vec![0.0_f64; side];
    let mut dep_b = vec![0.0_f64; side];
    let mut lam_a = vec![0.0_f64; side];
    let mut dep_a = vec![0.0_f64; side];

    for qb in 0..=q_max {
        for qa in 0..=q_max {
            let st = &model.states[qb * side + qa];
            lam_b[qb] += st.bid_limit.val();
            dep_b[qb] += st.bid_cancel.val() + st.bid_mo.val();
            lam_a[qa] += st.ask_limit.val();
            dep_a[qa] += st.ask_cancel.val() + st.ask_mo.val();
        }
    }

    let mode_1d = |lam: &dyn Fn(usize) -> f64, dep: &dyn Fn(usize) -> f64| -> usize {
        let mut log_w = 0.0_f64;
        let mut best_log = 0.0_f64;
        let mut mode = 0usize;
        for q in 1..=q_max {
            let (num, den) = (lam(q - 1), dep(q));
            if num > 0.0 && den > 0.0 {
                log_w += (num / den).ln();
            } else if num > 0.0 {
                log_w += 50.0;
            } else if den > 0.0 {
                log_w -= 50.0;
            }
            if log_w > best_log {
                best_log = log_w;
                mode = q;
            }
        }
        mode
    };

    let crossing_1d = |lam: &[f64], dep: &[f64]| -> usize {
        for q in 1..=q_max {
            if lam[q - 1] < dep[q] {
                return q - 1;
            }
        }
        q_max
    };

    let qb_mode = mode_1d(&|q| lam_b[q], &|q| dep_b[q]);
    let qa_mode = mode_1d(&|q| lam_a[q], &|q| dep_a[q]);
    let qb_cross = crossing_1d(&lam_b, &dep_b);
    let qa_cross = crossing_1d(&lam_a, &dep_a);

    let mode_b_at_qa = |qa: usize| -> usize {
        mode_1d(&|qb| model.states[qb * side + qa].bid_limit.val(), &|qb| {
            let st = &model.states[qb * side + qa];
            st.bid_cancel.val() + st.bid_mo.val()
        })
    };
    let mode_a_at_qb = |qb: usize| -> usize {
        mode_1d(&|qa| model.states[qb * side + qa].ask_limit.val(), &|qa| {
            let st = &model.states[qb * side + qa];
            st.ask_cancel.val() + st.ask_mo.val()
        })
    };
    let coord_mode_refine = |mut qb: usize, mut qa: usize, bid_first: bool| -> usize {
        for _ in 0..3 {
            if bid_first {
                qb = mode_b_at_qa(qa);
                qa = mode_a_at_qb(qb);
            } else {
                qa = mode_a_at_qb(qb);
                qb = mode_b_at_qa(qa);
            }
        }
        qb * side + qa
    };

    let mut seeds = Vec::with_capacity(12);
    for cand in [
        coord_mode_refine(qb_mode, qa_mode, true),
        coord_mode_refine(qb_mode, qa_mode, false),
        coord_mode_refine(q_max / 2, q_max / 2, true),
        coord_mode_refine(0, 0, true),
        coord_mode_refine(q_max, q_max, true),
        qb_mode * side + qa_mode,
        qb_cross * side + qa_cross,
        (q_max / 2) * side + (q_max / 2),
        0,
        n - 1,
        q_max * side,
        q_max,
    ] {
        if !seeds.contains(&cand) {
            seeds.push(cand);
        }
    }
    seeds
}

fn build_anchor_pinned_system_f64<T: Real>(
    g_t: &SparseMatrixT<T>,
    anchor: usize,
) -> Result<(SparseMatrixT<f64>, Vec<f64>)> {
    let (n, m) = (g_t.n, g_t.n - 1);
    let map = |idx: usize| if idx < anchor { idx } else { idx - 1 };
    let mut rows = vec![Vec::new(); m];
    let mut rhs = vec![0.0_f64; m];
    for i in 0..n {
        if i == anchor {
            continue;
        }
        let r_i = map(i);
        for k in g_t.row_ptr[i]..g_t.row_ptr[i + 1] {
            let (j, v) = (g_t.col_idx[k], g_t.vals[k].val());
            if j == anchor {
                rhs[r_i] += v;
            } else {
                rows[r_i].push((map(j), -v));
            }
        }
    }
    Ok((SparseMatrixT::from_rows(m, rows)?, rhs))
}

fn pick_reflecting_anchor<T: Real>(
    g_t: &SparseMatrixT<T>,
    model: &QueueReactiveModel2D<T>,
) -> Result<usize> {
    const MAX_HOPS: usize = 6;

    let eval_anchor = |anchor: usize| -> Result<Option<(usize, f64, f64)>> {
        let (mat, rhs_f) = build_anchor_pinned_system_f64(g_t, anchor)?;
        let Ok(lu) = BandedLu::factorize_sparse(&mat) else {
            return Ok(None);
        };
        let sol = lu.solve(&rhs_f, false).0;
        if !sol.iter().all(|v| v.is_finite()) {
            return Ok(None);
        }
        let mut best_idx = anchor;
        let mut max_v = 1.0_f64;
        let mut min_v = 1.0_f64;
        for (k, &v) in sol.iter().enumerate() {
            let full_idx = if k < anchor { k } else { k + 1 };
            if v > max_v {
                max_v = v;
                best_idx = full_idx;
            }
            min_v = min_v.min(v);
        }
        Ok(Some((best_idx, max_v, min_v)))
    };

    let mut tried = Vec::new();
    for init_cand in marginal_drift_anchor_seeds(model) {
        let mut cand = init_cand;
        for hop in 0..=MAX_HOPS {
            if tried.contains(&cand) {
                break;
            }
            tried.push(cand);
            let Some((best_idx, max_v, min_v)) = eval_anchor(cand)? else {
                break;
            };
            if best_idx != cand && max_v > 10.0 {
                if hop < MAX_HOPS {
                    cand = best_idx;
                    continue;
                }
                if !tried.contains(&best_idx) {
                    tried.push(best_idx);
                    if let Some((_, v_max, v_min)) = eval_anchor(best_idx)?
                        && v_max > 0.0
                        && v_max < 1e150
                        && v_min >= -1e-9 * v_max
                    {
                        return Ok(best_idx);
                    }
                }
                break;
            }
            if max_v > 0.0 && max_v < 1e150 && min_v >= -1e-9 * max_v {
                return Ok(cand);
            }
            break;
        }
    }
    Err(QueueReactiveLobError::SingularGenerator(
        "failed to anchor 2D reflecting stationary system",
    ))
}

/// Computes the exact stationary distribution of a general 2D queue-reactive LOB CTMC
/// (`G^T pi = 0`, `sum pi = 1`) under either reflecting boundaries (`{0..=Q_max}^2`) or
/// HLR (2015) §2.2 depletion regeneration (`{1..=Q_max}^2`), with a banded
/// linear solve and implicit differentiation.
pub fn try_stationary_distribution_2d<T: Real>(
    model: &QueueReactiveModel2D<T>,
    regeneration: &RegenerationKernel<T>,
) -> Result<StationaryDistribution2D<T>> {
    TapeScope::rollback_on_err(|| match regeneration {
        RegenerationKernel::Reflecting => {
            let g_t = build_reflecting_2d_generator(model)?.transpose();
            let n = g_t.n;
            let anchor = pick_reflecting_anchor(&g_t, model)?;
            let (pinned_mat, pinned_rhs) = build_anchor_pinned_system(&g_t, anchor)?;
            let sol_t = solve_sparse_banded_ift(&pinned_mat, &[(&pinned_rhs, false)])?
                .pop()
                .expect("anchored stationary");

            let mut unnorm = Vec::with_capacity(n);
            let mut sum = T::zero();
            for i in 0..n {
                let v = if i == anchor {
                    T::one()
                } else {
                    sol_t[if i < anchor { i } else { i - 1 }]
                };
                sum += v;
                unnorm.push(v);
            }
            if !sum.all_lanes_finite() || sum.val() <= 0.0 {
                return Err(QueueReactiveLobError::SingularGenerator(
                    "non-positive stationary sum",
                ));
            }
            let probabilities: Vec<T> = unnorm.into_iter().map(|v| v / sum).collect();
            let pi_f64: Vec<f64> = probabilities.iter().map(|p| p.val()).collect();
            let res_inf = g_t
                .matvec_f64(&pi_f64)
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max);
            if !res_inf.is_finite()
                || res_inf > 1e-10 * g_t.inf_norm_f64()
                || pi_f64.iter().any(|&p| p < -1e-12)
            {
                return Err(QueueReactiveLobError::SingularGenerator(
                    "2D reflecting balance check failed",
                ));
            }
            Ok(StationaryDistribution2D {
                max_queue_size: model.max_queue_size,
                includes_zero_state: true,
                probabilities,
                up_move_intensity: None,
                down_move_intensity: None,
            })
        }
        RegenerationKernel::ResetOnDepletion {
            on_ask_depletion,
            on_bid_depletion,
        } => {
            let (neg_g_int, b_up, b_down) = build_interior_2d_system(model)?;
            let n = neg_g_int.n;
            if on_ask_depletion.len() != n || on_bid_depletion.len() != n {
                return Err(QueueReactiveLobError::DimensionMismatch);
            }
            validate_prob_vector(on_ask_depletion, "on_ask_depletion regeneration")?;
            validate_prob_vector(on_bid_depletion, "on_bid_depletion regeneration")?;

            let sum_up = on_ask_depletion
                .iter()
                .copied()
                .fold(T::zero(), |a, b| a + b);
            let sum_down = on_bid_depletion
                .iter()
                .copied()
                .fold(T::zero(), |a, b| a + b);
            let r_up: Vec<T> = on_ask_depletion.iter().map(|&x| x / sum_up).collect();
            let r_down: Vec<T> = on_bid_depletion.iter().map(|&x| x / sum_down).collect();

            // Renewal-reward identity: (-G_int^T) v_k = r_k, then balance 2-state boundary chain.
            let mut neg_g_int_t = neg_g_int.transpose();
            // Choose time units before solving for the occupation measures.
            // Even a rare reset must survive division by the holding rate.
            let peak = neg_g_int_t
                .vals
                .iter()
                .map(|x| x.val().abs())
                .fold(0., f64::max);
            let unit = if (1e-60..=1e60).contains(&peak) {
                1.
            } else {
                peak
            };
            if unit != 1. {
                for x in &mut neg_g_int_t.vals {
                    *x = *x / unit;
                }
            }
            let mut sols =
                solve_sparse_banded_ift(&neg_g_int_t, &[(&r_up, false), (&r_down, false)])?;
            let v_down = sols.pop().expect("v_down");
            let v_up = sols.pop().expect("v_up");

            let (mut p_ud, mut p_du, mut t_up, mut t_down) =
                (T::zero(), T::zero(), T::zero(), T::zero());
            for i in 0..n {
                p_ud += (b_down[i] / unit) * v_up[i];
                p_du += (b_up[i] / unit) * v_down[i];
                t_up += v_up[i];
                t_down += v_down[i];
            }
            let cross = p_ud.val().max(p_du.val());
            if cross <= 0. {
                return Err(QueueReactiveLobError::SingularGenerator(
                    "reducible depletion-regeneration chain",
                ));
            }
            // The invariant law of the two-state boundary chain depends
            // only on the ratio of the two cross-transition probabilities.
            if cross < 1e-8 {
                p_ud = p_ud / cross;
                p_du = p_du / cross;
            }
            let denom = p_ud * t_down + p_du * t_up;
            if !denom.all_lanes_finite() || denom.val() <= 0.0 {
                return Err(QueueReactiveLobError::SingularGenerator(
                    "degenerate renewal cycle duration",
                ));
            }
            let (alpha_down, alpha_up) = (p_ud / denom, p_du / denom);
            let mut probabilities = Vec::with_capacity(n);
            for i in 0..n {
                let pi_i = alpha_down * v_down[i] + alpha_up * v_up[i];
                if !pi_i.all_lanes_finite() {
                    return Err(QueueReactiveLobError::NonFinite(
                        "2D regeneration stationary probability",
                    ));
                }
                probabilities.push(pi_i);
            }

            let pi_f64: Vec<f64> = probabilities.iter().map(|p| p.val()).collect();
            let res_inf = neg_g_int_t
                .matvec_f64(&pi_f64)
                .iter()
                .enumerate()
                .map(|(i, &l)| {
                    (l - (alpha_up.val() * r_up[i].val() + alpha_down.val() * r_down[i].val()))
                        .abs()
                })
                .fold(0.0_f64, f64::max);
            if !res_inf.is_finite()
                || res_inf > 1e-10 * neg_g_int_t.inf_norm_f64()
                || pi_f64.iter().any(|&p| p < -1e-12)
            {
                return Err(QueueReactiveLobError::SingularGenerator(
                    "2D regeneration balance check failed",
                ));
            }
            let (up, down) = (alpha_up * unit, alpha_down * unit);
            if !up.all_lanes_finite() || !down.all_lanes_finite() {
                return Err(QueueReactiveLobError::NonFinite(
                    "stationary move intensity",
                ));
            }
            Ok(StationaryDistribution2D {
                max_queue_size: model.max_queue_size,
                includes_zero_state: false,
                probabilities,
                up_move_intensity: Some(up),
                down_move_intensity: Some(down),
            })
        }
    })
}

// ============================================================================
// Engine 4: Exact CTMC Poisson MLE Calibration from LOB Event Logs
// ============================================================================

/// Classification of an observed limit-order-book event at the top of book.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LobEventKind {
    /// Limit order arrival (`q -> q + 1`).
    LimitArrival,
    /// Order cancellation (`q -> q - 1`, invalid at `q == 0`).
    Cancel,
    /// Market order execution (`q -> q - 1`, invalid at `q == 0`).
    MarketOrder,
    /// Right-censored sojourn interval without a terminating transition (e.g. window end).
    SojournOnly,
}

/// Single observed sojourn and event record in a 1D queue-reactive LOB event log.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LobQueueEvent {
    /// Elapsed sojourn duration `Delta t >= 0` spent at `queue_size` before `kind`.
    pub sojourn_time: f64,
    /// Queue depth `q` during the sojourn immediately preceding the event.
    pub queue_size: usize,
    /// Terminating event type (or [`LobEventKind::SojournOnly`] for censored intervals).
    pub kind: LobEventKind,
}

/// Empirical event counts aggregated for a queue-size level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueueLevelCounts {
    /// Observed limit order arrivals `N_q^{lim}`.
    pub limit_arrivals: usize,
    /// Observed cancellations `N_q^{can}`.
    pub cancels: usize,
    /// Observed market orders `N_q^{mo}`.
    pub market_orders: usize,
}

/// Asymptotic MLE standard errors `sqrt(r_hat_q / T_q)` for a queue-size level.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct QueueLevelStdErrors {
    /// Asymptotic SE of `lambda_hat(q)`.
    pub limit_arrival: f64,
    /// Asymptotic SE of `c_hat(q)`.
    pub cancel: f64,
    /// Asymptotic SE of `mu_hat(q)`.
    pub market_order: f64,
}

/// Single-side CTMC Poisson MLE calibration diagnostics and fitted intensities.
#[derive(Clone, Debug, PartialEq)]
pub struct SideMleCalibrationReport {
    /// Maximum queue capacity `Q_max`.
    pub max_queue_size: usize,
    /// Queue size from which all states `q >= tail_pool_from` share pooled tail intensities.
    pub tail_pool_from: usize,
    /// Fitted queue-level intensities for `q in 0..=Q_max`.
    pub levels: Vec<QueueLevelIntensities<f64>>,
    /// Per-state raw observed sojourn times `T_q` for `q in 0..=Q_max`.
    pub sojourn_times: Vec<f64>,
    /// Effective pooled exposure times used for each state's MLE (`q in 0..=Q_max`).
    pub effective_exposure_times: Vec<f64>,
    /// Per-state raw observed event counts for `q in 0..=Q_max`.
    pub event_counts: Vec<QueueLevelCounts>,
    /// Asymptotic MLE standard errors `sqrt(r_hat / T_eff)` for `q in 0..=Q_max`.
    pub std_errors: Vec<QueueLevelStdErrors>,
    /// Exact maximized CTMC Poisson log-likelihood `sum (N ln r_hat - r_hat T_eff)`.
    pub log_likelihood: f64,
}

/// Full two-sided HLR (2015) Model I CTMC Poisson MLE calibration report.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelIMleCalibrationReport {
    /// Fitted decoupled HLR Model I intensity curves.
    pub model: QueueReactiveModelI<f64>,
    /// Bid-side calibration report.
    pub bid: SideMleCalibrationReport,
    /// Ask-side calibration report.
    pub ask: SideMleCalibrationReport,
    /// Combined bid + ask maximized log-likelihood.
    pub total_log_likelihood: f64,
}

#[inline]
fn poisson_ll(count: usize, rate: f64, exposure: f64) -> f64 {
    if count == 0 {
        -rate * exposure
    } else {
        (count as f64) * rate.ln() - rate * exposure
    }
}

/// Fits a single queue side's size-dependent intensities `(lambda(q), c(q), mu(q))` by exact
/// CTMC Poisson MLE with large-queue tail pooling for `q >= tail_pool_from`.
///
/// When `tail_pool_from < max_queue_size`, every observed event satisfies `q <= max_queue_size`,
/// and no limit arrivals occur at `q == max_queue_size` (reflecting upper cap at `Q_max`), the
/// pooled tail limit-arrival MLE excludes the capped `q == Q_max` sojourn time from its
/// denominator so reflecting-boundary logs remain unbiased.
pub fn try_calibrate_side_mle(
    events: &[LobQueueEvent],
    max_queue_size: usize,
    tail_pool_from: usize,
) -> Result<SideMleCalibrationReport> {
    if max_queue_size == 0 || max_queue_size > MAX_QUEUE_SIZE_1D {
        return Err(QueueReactiveLobError::InvalidInput(
            "max_queue_size out of range for MLE",
        ));
    }
    if tail_pool_from == 0 || tail_pool_from > max_queue_size {
        return Err(QueueReactiveLobError::InvalidInput(
            "tail_pool_from must satisfy 1 <= tail_pool_from <= max_queue_size",
        ));
    }
    if events.is_empty() {
        return Err(QueueReactiveLobError::CalibrationFailed(
            "event log is empty",
        ));
    }

    let n_levels = max_queue_size + 1;
    let mut raw_sojourn = vec![0.0_f64; n_levels];
    let mut raw_counts = vec![QueueLevelCounts::default(); n_levels];
    let mut n_lim_at_or_above_qmax = 0usize;
    let mut saw_above_qmax = false;

    for ev in events {
        if !ev.sojourn_time.is_finite() {
            return Err(QueueReactiveLobError::NonFinite("event sojourn_time"));
        }
        if ev.sojourn_time < 0.0 {
            return Err(QueueReactiveLobError::CalibrationFailed(
                "negative sojourn time",
            ));
        }
        if ev.queue_size == 0 && matches!(ev.kind, LobEventKind::Cancel | LobEventKind::MarketOrder)
        {
            return Err(QueueReactiveLobError::CalibrationFailed(
                "cancel or market order observed at empty queue size 0",
            ));
        }
        if ev.queue_size > max_queue_size {
            saw_above_qmax = true;
        }
        let slot = ev.queue_size.min(max_queue_size);
        raw_sojourn[slot] += ev.sojourn_time;
        match ev.kind {
            LobEventKind::LimitArrival => {
                raw_counts[slot].limit_arrivals += 1;
                if ev.queue_size >= max_queue_size {
                    n_lim_at_or_above_qmax += 1;
                }
            }
            LobEventKind::Cancel => raw_counts[slot].cancels += 1,
            LobEventKind::MarketOrder => raw_counts[slot].market_orders += 1,
            LobEventKind::SojournOnly => {}
        }
    }

    if raw_sojourn.iter().any(|t| !t.is_finite()) {
        return Err(QueueReactiveLobError::NonFinite(
            "aggregated event sojourn_time",
        ));
    }
    if raw_sojourn[..tail_pool_from].iter().any(|&t| t <= 0.0) {
        return Err(QueueReactiveLobError::CalibrationFailed(
            "zero sojourn time in unpooled state",
        ));
    }

    let (mut t_tail_all, mut t_tail_below) = (0.0_f64, 0.0_f64);
    let (mut c_lim_all, mut c_lim_below, mut c_can, mut c_mo) = (0usize, 0usize, 0usize, 0usize);
    for q in tail_pool_from..=max_queue_size {
        t_tail_all += raw_sojourn[q];
        c_lim_all += raw_counts[q].limit_arrivals;
        c_can += raw_counts[q].cancels;
        c_mo += raw_counts[q].market_orders;
        if q < max_queue_size {
            t_tail_below += raw_sojourn[q];
            c_lim_below += raw_counts[q].limit_arrivals;
        }
    }
    if !t_tail_all.is_finite() || !t_tail_below.is_finite() {
        return Err(QueueReactiveLobError::NonFinite("pooled tail sojourn_time"));
    }
    if t_tail_all <= 0.0 {
        return Err(QueueReactiveLobError::CalibrationFailed(
            "zero sojourn time in pooled tail bucket",
        ));
    }

    let reflecting_cap = !saw_above_qmax
        && n_lim_at_or_above_qmax == 0
        && tail_pool_from < max_queue_size
        && t_tail_below > 0.0;
    let (tail_lim_cnt, tail_lim_exp) = if reflecting_cap {
        (c_lim_below, t_tail_below)
    } else {
        (c_lim_all, t_tail_all)
    };
    let (tail_lam, tail_can, tail_mo) = (
        tail_lim_cnt as f64 / tail_lim_exp,
        c_can as f64 / t_tail_all,
        c_mo as f64 / t_tail_all,
    );
    let tail_se = QueueLevelStdErrors {
        limit_arrival: (tail_lim_cnt as f64).sqrt() / tail_lim_exp,
        cancel: (c_can as f64).sqrt() / t_tail_all,
        market_order: (c_mo as f64).sqrt() / t_tail_all,
    };
    if ![
        tail_lam,
        tail_can,
        tail_mo,
        tail_se.limit_arrival,
        tail_se.cancel,
        tail_se.market_order,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(QueueReactiveLobError::NonFinite(
            "fitted tail MLE intensity or standard error",
        ));
    }

    let mut levels = Vec::with_capacity(n_levels);
    let mut effective_exposure_times = Vec::with_capacity(n_levels);
    let mut std_errors = Vec::with_capacity(n_levels);
    let mut log_likelihood = 0.0_f64;

    for q in 0..tail_pool_from {
        let (t_q, cnt) = (raw_sojourn[q], raw_counts[q]);
        let lam = cnt.limit_arrivals as f64 / t_q;
        let can = if q == 0 {
            0.0
        } else {
            cnt.cancels as f64 / t_q
        };
        let mo = if q == 0 {
            0.0
        } else {
            cnt.market_orders as f64 / t_q
        };
        let se = QueueLevelStdErrors {
            limit_arrival: (cnt.limit_arrivals as f64).sqrt() / t_q,
            cancel: if q == 0 {
                0.0
            } else {
                (cnt.cancels as f64).sqrt() / t_q
            },
            market_order: if q == 0 {
                0.0
            } else {
                (cnt.market_orders as f64).sqrt() / t_q
            },
        };
        if ![lam, can, mo, se.limit_arrival, se.cancel, se.market_order]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(QueueReactiveLobError::NonFinite(
                "fitted MLE intensity or standard error",
            ));
        }
        levels.push(QueueLevelIntensities::new(lam, can, mo));
        effective_exposure_times.push(t_q);
        std_errors.push(se);
        log_likelihood += poisson_ll(cnt.limit_arrivals, lam, t_q);
        if q > 0 {
            log_likelihood +=
                poisson_ll(cnt.cancels, can, t_q) + poisson_ll(cnt.market_orders, mo, t_q);
        }
    }

    for _ in tail_pool_from..=max_queue_size {
        levels.push(QueueLevelIntensities::new(tail_lam, tail_can, tail_mo));
        effective_exposure_times.push(t_tail_all);
        std_errors.push(tail_se);
    }
    log_likelihood += poisson_ll(tail_lim_cnt, tail_lam, tail_lim_exp)
        + poisson_ll(c_can, tail_can, t_tail_all)
        + poisson_ll(c_mo, tail_mo, t_tail_all);
    if !log_likelihood.is_finite() {
        return Err(QueueReactiveLobError::NonFinite("MLE log_likelihood"));
    }

    Ok(SideMleCalibrationReport {
        max_queue_size,
        tail_pool_from,
        levels,
        sojourn_times: raw_sojourn,
        effective_exposure_times,
        event_counts: raw_counts,
        std_errors,
        log_likelihood,
    })
}

/// Calibrates a full two-sided HLR (2015) [`QueueReactiveModelI<f64>`] by exact CTMC Poisson
/// MLE from bid and ask LOB event logs with tail pooling for `q >= tail_pool_from`.
pub fn try_calibrate_model_i_mle(
    bid_events: &[LobQueueEvent],
    ask_events: &[LobQueueEvent],
    max_queue_size: usize,
    tail_pool_from: usize,
) -> Result<ModelIMleCalibrationReport> {
    let bid = try_calibrate_side_mle(bid_events, max_queue_size, tail_pool_from)?;
    let ask = try_calibrate_side_mle(ask_events, max_queue_size, tail_pool_from)?;
    let total_log_likelihood = bid.log_likelihood + ask.log_likelihood;
    if !total_log_likelihood.is_finite() {
        return Err(QueueReactiveLobError::NonFinite("total MLE log_likelihood"));
    }
    let model = QueueReactiveModelI::new(bid.levels.clone(), ask.levels.clone())?;
    Ok(ModelIMleCalibrationReport {
        model,
        bid,
        ask,
        total_log_likelihood,
    })
}

/// Calibrates a symmetric HLR (2015) [`QueueReactiveModelI<f64>`] from a single pooled
/// LOB event log with tail pooling for `q >= tail_pool_from`.
pub fn try_calibrate_symmetric_model_i_mle(
    events: &[LobQueueEvent],
    max_queue_size: usize,
    tail_pool_from: usize,
) -> Result<ModelIMleCalibrationReport> {
    let side = try_calibrate_side_mle(events, max_queue_size, tail_pool_from)?;
    let model = QueueReactiveModelI::symmetric(side.levels.clone())?;
    let total_log_likelihood = side.log_likelihood;
    Ok(ModelIMleCalibrationReport {
        model,
        bid: side.clone(),
        ask: side,
        total_log_likelihood,
    })
}

// ============================================================================
// Engine 5: Deterministic Philox Gillespie CTMC Monte Carlo Verifier
// ============================================================================

/// Configuration for deterministic [`PhiloxRng`] Gillespie CTMC simulations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueReactiveMcConfig {
    /// Number of independent simulated CTMC trajectories (`>= 1`).
    pub num_paths: usize,
    /// Deterministic Philox4x32-10 RNG seed.
    pub seed: u64,
    /// Per-path event guard against slow trajectories (`>= 1`). A truncated
    /// path contributes its observed elapsed time and no up-move or fill.
    /// Check `truncated_paths` before using a report as an uncensored estimate.
    pub max_events_per_path: usize,
}

impl QueueReactiveMcConfig {
    /// Creates a Monte Carlo configuration with default event guard `50_000`.
    pub const fn new(num_paths: usize, seed: u64) -> Self {
        Self {
            num_paths,
            seed,
            max_events_per_path: 50_000,
        }
    }

    fn validate(&self) -> Result<()> {
        if self.num_paths == 0 || self.max_events_per_path == 0 {
            return Err(QueueReactiveLobError::InvalidInput(
                "MC num_paths and max_events_per_path must be >= 1",
            ));
        }
        Ok(())
    }
}

/// Monte Carlo summary for 2D mid-price move probability and hitting time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MidPriceMoveMcReport {
    /// Empirical up-move probability estimate.
    pub up_move_probability: f64,
    /// Standard error of `up_move_probability`.
    pub up_move_probability_se: f64,
    /// Empirical expected time until first bid or ask depletion.
    pub expected_time_to_move: f64,
    /// Standard error of `expected_time_to_move`.
    pub expected_time_to_move_se: f64,
    /// Number of paths that hit `max_events_per_path` before absorption.
    pub truncated_paths: usize,
}

/// Monte Carlo summary for single-side FIFO fill time and optional finite-horizon fill probability.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FifoFillMcReport {
    /// Empirical expected time to FIFO fill.
    pub expected_fill_time: f64,
    /// Standard error of `expected_fill_time`.
    pub expected_fill_time_se: f64,
    /// Empirical `P(tau_fill <= horizon)` when a horizon was provided.
    pub fill_probability_within_horizon: Option<f64>,
    /// Standard error of `fill_probability_within_horizon`.
    pub fill_probability_within_horizon_se: Option<f64>,
    /// Number of paths that hit `max_events_per_path` before fill.
    pub truncated_paths: usize,
}

/// Monte Carlo summary for competing-risk FIFO fill before opposing-queue depletion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FifoCompetingRiskMcReport {
    /// Empirical `P(fill before opposing queue depletes)`.
    pub fill_probability: f64,
    /// Standard error of `fill_probability`.
    pub fill_probability_se: f64,
    /// Empirical `E[min(tau_fill, tau_opp)]`.
    pub expected_stopping_time: f64,
    /// Standard error of `expected_stopping_time`.
    pub expected_stopping_time_se: f64,
    /// Number of paths that hit `max_events_per_path` before absorption.
    pub truncated_paths: usize,
}

// Exact power-of-two units preserve the path-order Welford reduction.
fn clock_unit(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE)
}

#[derive(Default)]
struct WelfordStats {
    unit: f64,
    n: usize,
    mean: f64,
    m2: f64,
}

impl WelfordStats {
    #[inline]
    fn push(&mut self, x: f64) {
        let unit = clock_unit(x);
        if unit > self.unit {
            let ratio = self.unit / unit;
            self.mean *= ratio;
            self.m2 = (self.m2 * ratio) * ratio;
            self.unit = unit;
        }
        let x = x / self.unit;
        self.n += 1;
        let d1 = x - self.mean;
        self.mean += d1 / (self.n as f64);
        self.m2 += d1 * (x - self.mean);
    }

    fn mean(&self) -> f64 {
        self.mean * self.unit
    }

    #[inline]
    fn se(&self) -> f64 {
        if self.n <= 1 {
            0.0
        } else {
            self.unit * (self.m2 / ((self.n - 1) as f64 * self.n as f64)).sqrt()
        }
    }
}

struct PathUniformStream {
    rng: PhiloxRng,
    path: u64,
    step: u32,
    buf: [f64; 4],
    pos: usize,
}

impl PathUniformStream {
    #[inline]
    fn new(rng: PhiloxRng, path: u64) -> Self {
        Self {
            rng,
            path,
            step: 0,
            buf: [0.0; 4],
            pos: 4,
        }
    }

    #[inline]
    fn next_pair(&mut self) -> (f64, f64) {
        if self.pos >= 4 {
            self.buf = self.rng.uniform4(self.path, self.step);
            self.step = self.step.wrapping_add(1);
            self.pos = 0;
        }
        let pair = (self.buf[self.pos], self.buf[self.pos + 1]);
        self.pos += 2;
        pair
    }

    fn advance<const N: usize>(
        &mut self,
        elapsed: &mut f64,
        unit: f64,
        rates: [f64; N],
    ) -> Result<usize> {
        let total: f64 = rates.iter().sum();
        if total <= 0. {
            return Err(QueueReactiveLobError::SingularGenerator(
                "zero intensity during Gillespie simulation",
            ));
        }
        let (u_t, u_e) = self.next_pair();
        *elapsed += -u_t.ln() / total / unit;
        if !elapsed.is_finite() {
            return Err(QueueReactiveLobError::NonFinite("Gillespie elapsed time"));
        }
        race_event(rates, u_e * total)
    }
}

// Use the same half-open intervals in full paths and censored logs.
fn race_event<const N: usize>(rates: [f64; N], draw: f64) -> Result<usize> {
    let mut cumulative = 0.;
    for (i, rate) in rates.into_iter().enumerate() {
        cumulative += rate;
        if draw < cumulative {
            return Ok(i);
        }
    }
    Err(QueueReactiveLobError::NonFinite(
        "Gillespie event selection",
    ))
}

// Normalize before summing rates or splitting cancellations by priority.
// Subnormal total rates can round a uniform draw up to the total.
fn race_rates<const N: usize>(rates: [f64; N]) -> ([f64; N], f64) {
    let peak = rates.into_iter().fold(0., f64::max);
    let small = f64::MIN_POSITIVE * MAX_QUEUE_SIZE_1D as f64;
    if peak > 0. && !(small..=f64::MAX / 8.).contains(&peak) {
        let unit = clock_unit(peak);
        (rates.map(|r| r / unit), unit)
    } else {
        (rates, 1.)
    }
}

// Return true for a fill, false for depletion of the opposing queue,
// or None when the path exhausts its event budget.
fn fifo_path(
    mut stream: PathUniformStream,
    (mut a, mut b, mut other): (usize, usize, usize),
    capacity: usize,
    max_events: usize,
    levels: impl Fn(usize, usize) -> (QueueLevelIntensities, QueueLevelIntensities),
) -> Result<(f64, Option<bool>)> {
    let mut elapsed = 0.;
    for _ in 0..max_events {
        let q = a + 1 + b;
        let (own, opp) = levels(q, other);
        let (events, unit) = race_rates([
            own.market_order,
            if q > 1 { own.cancel } else { 0. },
            if q < capacity { own.limit_arrival } else { 0. },
            if other < capacity {
                opp.limit_arrival
            } else {
                0.
            },
            opp.cancel,
            opp.market_order,
        ]);
        let [
            market,
            cancel,
            arrival,
            other_arrival,
            other_cancel,
            other_market,
        ] = events;
        let rates = [
            market,
            cancel * (a as f64 / q as f64),
            cancel * (b as f64 / q as f64),
            arrival,
            other_arrival,
            other_cancel + other_market,
        ];
        match stream.advance(&mut elapsed, unit, rates)? {
            0 if a == 0 => return Ok((elapsed, Some(true))),
            0 | 1 => a -= 1,
            2 => b -= 1,
            3 => b += 1,
            4 => other += 1,
            _ if other == 1 => return Ok((elapsed, Some(false))),
            _ => other -= 1,
        }
    }
    Ok((elapsed, None))
}

/// Deterministic `PhiloxRng` Gillespie CTMC simulator for 2D `(q_b, q_a)` mid-price moves.
pub fn simulate_queue_reactive_mc(
    model: &QueueReactiveModel2D<f64>,
    q_b: usize,
    q_a: usize,
    cfg: QueueReactiveMcConfig,
) -> Result<MidPriceMoveMcReport> {
    let q_max = model.validate_internal(MAX_QUEUE_SIZE_2D)?;
    cfg.validate()?;
    if q_b == 0 || q_b > q_max || q_a == 0 || q_a > q_max {
        return Err(QueueReactiveLobError::InvalidInput(
            "initial (q_b, q_a) must lie in {1..=Q_max}^2",
        ));
    }

    let n = q_max * q_max;
    let mut edges = vec![Vec::new(); n];
    let mut exits = vec![0.0_f64; n];
    for qb in 1..=q_max {
        for qa in 1..=q_max {
            let i = (qb - 1) * q_max + (qa - 1);
            let st = &model.states[model.state_index(qb, qa)];
            let (d_b, d_a) = (st.bid_depletion(), st.ask_depletion());
            if qb < q_max && st.bid_limit > 0.0 {
                edges[i].push(qb * q_max + (qa - 1));
            }
            if qb > 1 && d_b > 0.0 {
                edges[i].push((qb - 2) * q_max + (qa - 1));
            } else if qb == 1 {
                exits[i] += d_b;
            }
            if qa < q_max && st.ask_limit > 0.0 {
                edges[i].push((qb - 1) * q_max + qa);
            }
            if qa > 1 && d_a > 0.0 {
                edges[i].push((qb - 1) * q_max + (qa - 2));
            } else if qa == 1 {
                exits[i] += d_a;
            }
        }
    }
    verify_absorbing_reachability(
        n,
        &edges,
        &exits,
        "non-absorbing or reducible 2D LOB generator in Gillespie MC",
    )?;

    let rng = PhiloxRng::new(cfg.seed);
    let (mut up_stats, mut time_stats, mut truncated_paths) =
        (WelfordStats::default(), WelfordStats::default(), 0usize);

    for path_idx in 0..cfg.num_paths {
        let mut stream = PathUniformStream::new(rng, path_idx as u64);
        let (mut qb, mut qa, mut elapsed, mut absorbed, mut up) =
            (q_b, q_a, 0.0_f64, false, 0.0_f64);
        for _ in 0..cfg.max_events_per_path {
            let st = &model.states[model.state_index(qb, qa)];
            let ([bl, bc, bm, al, ac, am], unit) = race_rates([
                if qb < q_max { st.bid_limit } else { 0. },
                st.bid_cancel,
                st.bid_mo,
                if qa < q_max { st.ask_limit } else { 0. },
                st.ask_cancel,
                st.ask_mo,
            ]);
            match stream.advance(&mut elapsed, unit, [bl, bc + bm, al, ac + am])? {
                0 => qb += 1,
                1 if qb == 1 => {
                    absorbed = true;
                    break;
                }
                1 => qb -= 1,
                2 => qa += 1,
                _ if qa == 1 => {
                    up = 1.;
                    absorbed = true;
                    break;
                }
                _ => qa -= 1,
            }
        }
        if !absorbed {
            truncated_paths += 1;
        }
        up_stats.push(up);
        time_stats.push(elapsed);
    }

    Ok(MidPriceMoveMcReport {
        up_move_probability: up_stats.mean(),
        up_move_probability_se: up_stats.se(),
        expected_time_to_move: time_stats.mean(),
        expected_time_to_move_se: time_stats.se(),
        truncated_paths,
    })
}

/// Deterministic `PhiloxRng` Gillespie CTMC simulator for single-side FIFO queue-position fill
/// time (and optional finite-horizon fill probability) matching [`try_fifo_fill_analytics`].
pub fn simulate_fifo_fill_time_mc(
    levels: &[QueueLevelIntensities<f64>],
    priority_position_k: usize,
    own_queue_size: usize,
    horizon: Option<f64>,
    cfg: QueueReactiveMcConfig,
) -> Result<FifoFillMcReport> {
    let q_max = validate_level_slice(levels, MAX_QUEUE_SIZE_1D, "FIFO MC intensities")?;
    cfg.validate()?;
    let (a0, b0) = validate_fifo_position(priority_position_k, own_queue_size, q_max)?;
    if let Some(h) = horizon {
        validate_nonneg_finite(&[h], "FIFO MC horizon")?;
    }

    let m = fifo_tri_count(q_max)?;
    let mut edges = vec![Vec::new(); m];
    let mut exits = vec![0.0_f64; m];
    for a in 0..q_max {
        for b in 0..(q_max - a) {
            let i = fifo_tri_index(q_max, a, b);
            let q = a + 1 + b;
            let lvl = &levels[q];
            let r_mo = lvl.market_order;
            if a > 0 {
                if r_mo > 0. || lvl.cancel > 0. {
                    edges[i].push(fifo_tri_index(q_max, a - 1, b));
                }
            } else {
                exits[i] = r_mo;
            }
            if b > 0 && lvl.cancel > 0. {
                edges[i].push(fifo_tri_index(q_max, a, b - 1));
            }
            if q < q_max && lvl.limit_arrival > 0.0 {
                edges[i].push(fifo_tri_index(q_max, a, b + 1));
            }
        }
    }
    verify_absorbing_reachability(
        m,
        &edges,
        &exits,
        "FIFO fill absorption unreachable in Gillespie MC",
    )?;

    let rng = PhiloxRng::new(cfg.seed);
    let (mut time_stats, mut hit_stats, mut truncated_paths) =
        (WelfordStats::default(), WelfordStats::default(), 0usize);

    for path_idx in 0..cfg.num_paths {
        let (elapsed, outcome) = fifo_path(
            PathUniformStream::new(rng, path_idx as u64),
            (a0, b0, 0),
            q_max,
            cfg.max_events_per_path,
            |q, _| (levels[q], QueueLevelIntensities::new(0., 0., 0.)),
        )?;
        let filled = outcome == Some(true);
        if !filled {
            truncated_paths += 1;
        }
        time_stats.push(elapsed);
        if let Some(h) = horizon {
            hit_stats.push(if filled && elapsed <= h { 1.0 } else { 0.0 });
        }
    }

    Ok(FifoFillMcReport {
        expected_fill_time: time_stats.mean(),
        expected_fill_time_se: time_stats.se(),
        fill_probability_within_horizon: horizon.map(|_| hit_stats.mean()),
        fill_probability_within_horizon_se: horizon.map(|_| hit_stats.se()),
        truncated_paths,
    })
}

/// Deterministic `PhiloxRng` Gillespie CTMC simulator for competing-risk FIFO fill before
/// opposing-queue depletion in a general coupled [`QueueReactiveModel2D<f64>`].
pub fn simulate_fifo_competing_risk_mc(
    model: &QueueReactiveModel2D<f64>,
    side: OrderSide,
    priority_position_k: usize,
    own_queue_size: usize,
    opp_queue_size: usize,
    cfg: QueueReactiveMcConfig,
) -> Result<FifoCompetingRiskMcReport> {
    let q_max = model.validate_internal(MAX_QUEUE_SIZE_2D)?;
    cfg.validate()?;
    let (a0, b0) = validate_fifo_position(priority_position_k, own_queue_size, q_max)?;
    if opp_queue_size == 0 || opp_queue_size > q_max {
        return Err(QueueReactiveLobError::InvalidInput(
            "competing-risk MC requires 1 <= q_opp <= Q_max",
        ));
    }

    let levels = |own, opp| match side {
        OrderSide::Bid => {
            let st = &model.states[model.state_index(own, opp)];
            (st.bid_level(), st.ask_level())
        }
        OrderSide::Ask => {
            let st = &model.states[model.state_index(opp, own)];
            (st.ask_level(), st.bid_level())
        }
    };
    let tri = fifo_tri_count(q_max)?;
    let n = q_max * tri;
    let mut edges = vec![Vec::new(); n];
    let mut exits = vec![0.0_f64; n];
    for q_opp in 1..=q_max {
        let opp_off = (q_opp - 1) * tri;
        for a in 0..q_max {
            for b in 0..(q_max - a) {
                let ab_idx = fifo_tri_index(q_max, a, b);
                let i = opp_off + ab_idx;
                let q_own = a + 1 + b;
                let (own, opp) = levels(q_own, q_opp);
                let r_mo = own.market_order;
                let r_pd = opp.total_depletion();
                if a > 0 {
                    if r_mo > 0. || own.cancel > 0. {
                        edges[i].push(opp_off + fifo_tri_index(q_max, a - 1, b));
                    }
                } else {
                    exits[i] += r_mo;
                }
                if b > 0 && own.cancel > 0. {
                    edges[i].push(opp_off + fifo_tri_index(q_max, a, b - 1));
                }
                if q_own < q_max && own.limit_arrival > 0.0 {
                    edges[i].push(opp_off + fifo_tri_index(q_max, a, b + 1));
                }
                if q_opp < q_max && opp.limit_arrival > 0.0 {
                    edges[i].push(q_opp * tri + ab_idx);
                }
                if q_opp > 1 {
                    if r_pd > 0.0 {
                        edges[i].push((q_opp - 2) * tri + ab_idx);
                    }
                } else {
                    exits[i] += r_pd;
                }
            }
        }
    }
    verify_absorbing_reachability(
        n,
        &edges,
        &exits,
        "competing-risk CTMC cannot reach fill or opposing-queue depletion in Gillespie MC",
    )?;

    let rng = PhiloxRng::new(cfg.seed);
    let (mut fill_stats, mut time_stats, mut truncated_paths) =
        (WelfordStats::default(), WelfordStats::default(), 0usize);

    for path_idx in 0..cfg.num_paths {
        let (elapsed, outcome) = fifo_path(
            PathUniformStream::new(rng, path_idx as u64),
            (a0, b0, opp_queue_size),
            q_max,
            cfg.max_events_per_path,
            levels,
        )?;
        if outcome.is_none() {
            truncated_paths += 1;
        }
        fill_stats.push(if outcome == Some(true) { 1. } else { 0. });
        time_stats.push(elapsed);
    }

    Ok(FifoCompetingRiskMcReport {
        fill_probability: fill_stats.mean(),
        fill_probability_se: fill_stats.se(),
        expected_stopping_time: time_stats.mean(),
        expected_stopping_time_se: time_stats.se(),
        truncated_paths,
    })
}

/// Simulates a 1D reflecting queue-reactive LOB event log over `[0, total_horizon]` using
/// `PhiloxRng`. The final censored [`LobEventKind::SojournOnly`] interval does not
/// count against `max_events`. Returns an error if another transition before the
/// horizon would exceed that budget, so a successful log spans the whole window.
pub fn simulate_lob_event_log_1d(
    levels: &[QueueLevelIntensities<f64>],
    initial_queue_size: usize,
    total_horizon: f64,
    seed: u64,
    max_events: usize,
) -> Result<Vec<LobQueueEvent>> {
    let q_max = validate_level_slice(levels, MAX_QUEUE_SIZE_1D, "event-log intensities")?;
    if initial_queue_size > q_max {
        return Err(QueueReactiveLobError::InvalidInput(
            "initial_queue_size exceeds max_queue_size",
        ));
    }
    if !total_horizon.is_finite() {
        return Err(QueueReactiveLobError::NonFinite("total_horizon"));
    }
    if total_horizon <= 0.0 || max_events == 0 {
        return Err(QueueReactiveLobError::InvalidInput(
            "total_horizon must be > 0 and max_events >= 1",
        ));
    }

    let mut stream = PathUniformStream::new(PhiloxRng::new(seed), 0);
    let (mut q, mut t) = (initial_queue_size, 0.0_f64);
    let mut log = Vec::new();

    loop {
        let lvl = &levels[q];
        let r_lam = if q < q_max { lvl.limit_arrival } else { 0.0 };
        let r_can = if q > 0 { lvl.cancel } else { 0.0 };
        let r_mo = if q > 0 { lvl.market_order } else { 0.0 };
        // Check the physical exit rate after reflecting at the boundaries.
        let total = r_lam + r_can + r_mo;
        if !total.is_finite() {
            return Err(QueueReactiveLobError::NonFinite(
                "event-log total intensity",
            ));
        }
        if total == 0.0 {
            break;
        }
        let (rates, unit) = race_rates([r_lam, r_can, r_mo]);
        let r_tot = total / unit;
        let (u_t, u_e) = stream.next_pair();
        let dt = (-u_t.ln() / r_tot) / unit;
        if t + dt >= total_horizon {
            break;
        }
        if !dt.is_finite() || dt == 0.0 || t + dt == t {
            return Err(QueueReactiveLobError::NonFinite("event-log clock stall"));
        }
        if log.len() == max_events {
            return Err(QueueReactiveLobError::InvalidInput(
                "event-log transition budget exceeded",
            ));
        }
        t += dt;
        let (kind, next_q) = match race_event(rates, u_e * r_tot)? {
            0 => (LobEventKind::LimitArrival, q + 1),
            1 => (LobEventKind::Cancel, q - 1),
            _ => (LobEventKind::MarketOrder, q - 1),
        };
        log.push(LobQueueEvent {
            sojourn_time: dt,
            queue_size: q,
            kind,
        });
        q = next_q;
    }
    log.push(LobQueueEvent {
        sojourn_time: total_horizon - t,
        queue_size: q,
        kind: LobEventKind::SojournOnly,
    });
    Ok(log)
}
