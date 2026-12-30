//! Multi-asset correlated GBM & smooth local-volatility MLQMC stepper with
//! Giles–Szpruch (2014) antithetic fine-pair Milstein coupling, conditional
//! Gaussian pre-integration (Koksma–Hlawka smoothing), and intra-step
//! Brownian-bridge survival for 1D and 2-asset continuous knock-out barriers.

use super::allocator::{BlockEvaluator, adaptive_blocks};
use super::bridge::{SobolLevelParams, SobolTreeCache, for_each_replicate_tree};
use super::{
    MlqmcConfig, MlqmcError, MlqmcFixedAllocation, MlqmcReport, MlqmcScalar, RealScalar,
    any_active_lane_le,
};
use crate::MonteCarloMoments;
use ql_ad::{Real, TapeScope};

const CHOLESKY_PIVOT_TOL: f64 = 1e-12;
const CORR_SYMMETRY_TOL: f64 = 1e-12;
const MILSTEIN_FACTOR_FLOOR: f64 = 1e-12;
const NARROW_WIDTH: f64 = 1e-4;
const NORMAL_TAIL_LIMIT: f64 = 96.;

/// Time-stepping scheme for multi-asset correlated GBM / local-volatility paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlqmcGbmScheme {
    /// Giles–Szpruch (2014) antithetic fine-pair spot-space Milstein coupling
    /// $\frac{1}{2}(P_\ell^{(+)} + P_\ell^{(-)}) - P_{\ell-1}$ cancelling
    /// off-diagonal Lévy areas to first order ($\beta \approx 2$).
    AntitheticMilstein,
    /// Giles–Szpruch (2014) antithetic fine-pair log-space Milstein coupling
    /// (exact for constant-volatility GBM and strictly positive everywhere for
    /// local volatility and continuous barriers).
    AntitheticLogMilstein,
}

/// Volatility surface parameterization for multi-asset MLQMC paths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MlqmcLocalVol {
    /// Constant Black–Scholes volatility per asset: $\sigma_i(t, S) = \sigma_{0,i}$.
    Constant,
    /// Smooth CEV-like local volatility per asset:
    /// $\sigma_i(t, S_i) = \sigma_{0,i}\left((S_i/S_{0,i})^2 + f^2\right)^{(\beta - 1)/2}$
    /// with strictly positive smoothing floor $f > 0$ and $\beta \in (0, 2]$.
    Cev { beta: f64, floor_ratio: f64 },
    /// Smooth parametric local volatility with skew, convexity, and optional
    /// cross-asset basket coupling (introducing genuine off-diagonal Lévy areas
    /// when `basket_coupling != 0` on $d \ge 2$):
    /// $\sigma_i(t, S) = \sigma_{0,i}\left(1 + s\tanh(\ln(S_i/S_{0,i})) + c\tanh^2(\ln(S_i/S_{0,i})) + \gamma\tanh(\ln(B(S)/B(S_0)))\right)$.
    ParametricSmile {
        skew: f64,
        convexity: f64,
        basket_coupling: f64,
    },
}

/// Terminal payoff paired with a 2-asset continuous dual-name knock-out barrier.
#[derive(Clone, Debug, PartialEq)]
pub enum TwoAssetBarrierPayoff<T = f64> {
    /// Pays `payout` at maturity if neither asset breaches its continuous barrier.
    NoTouchDigital { payout: T },
    /// Pays `(S_0(T) - strike)^+` if neither asset breaches its continuous barrier.
    Asset0Call { strike: T },
    /// Pays `(w_0 S_0(T) + w_1 S_1(T) - strike)^+` if neither asset breaches.
    BasketCall { strike: T },
    /// Pays `(min(S_0(T), S_1(T)) - strike)^+` if neither asset breaches.
    WorstOfCall { strike: T },
}

/// Payoffs supported by the multi-asset correlated GBM / local-vol MLQMC engine.
#[derive(Clone, Debug, PartialEq)]
pub enum MlqmcPayoff<T = f64> {
    EuropeanCall {
        strike: T,
    },
    EuropeanPut {
        strike: T,
    },
    BasketCall {
        strike: T,
    },
    BasketPut {
        strike: T,
    },
    /// 2-asset exchange option paying `(w_0 S_0(T) - w_1 S_1(T))^+`.
    MargrabeExchange,
    /// Multi-asset (`dim >= 1`) trapezoidal arithmetic Asian call on `sum_i w_i S_i(t)`.
    ArithmeticAsianCall {
        strike: T,
    },
    /// Multi-asset (`dim >= 1`) trapezoidal arithmetic Asian put on `sum_i w_i S_i(t)`.
    ArithmeticAsianPut {
        strike: T,
    },
    /// Multi-asset (`dim >= 1`) basket digital call paying `payout` if `sum_i w_i S_i(T) >= strike`.
    BasketDigitalCall {
        strike: T,
        payout: T,
    },
    /// Multi-asset (`dim >= 1`) basket digital put paying `payout` if `sum_i w_i S_i(T) <= strike`.
    BasketDigitalPut {
        strike: T,
        payout: T,
    },
    /// Multi-asset (`dim >= 1`) worst-of digital call paying `payout` if `S_i(T) >= strikes[i]` for all `i`.
    WorstOfDigitalCall {
        strikes: Vec<T>,
        payout: T,
    },
    /// Multi-asset (`dim >= 1`) worst-of digital put paying `payout` if `min_i (S_i(T)/strikes[i]) <= 1`.
    WorstOfDigitalPut {
        strikes: Vec<T>,
        payout: T,
    },
    /// 1D continuous down-and-out call (Brownian-bridge survival).
    DownAndOutCall {
        strike: T,
        barrier: T,
    },
    /// 1D continuous up-and-out call (Brownian-bridge survival).
    UpAndOutCall {
        strike: T,
        barrier: T,
    },
    /// 1D continuous down-and-out put (Brownian-bridge survival).
    DownAndOutPut {
        strike: T,
        barrier: T,
    },
    /// 1D continuous up-and-out put (Brownian-bridge survival).
    UpAndOutPut {
        strike: T,
        barrier: T,
    },
    /// 2-asset continuous outside barrier call: Asset 0 pays `(S_0(T) - strike)^+`
    /// subject to Asset 1 staying strictly above (`is_down = true`) or below
    /// (`is_down = false`) `barrier` continuously over `[0, T]`.
    OutsideBarrierCall {
        strike: T,
        barrier: T,
        is_down: bool,
    },
    /// 2-asset continuous dual-name knock-out barrier: knocked out if either
    /// Asset 0 breaches `barriers[0]` or Asset 1 breaches `barriers[1]`.
    /// Endpoints are correlated. Multiplying the marginal bridge survivals
    /// within each step introduces discretization bias for correlated extrema
    /// ([Shevchenko, Section 4](https://arxiv.org/abs/0904.1157)).
    TwoAssetContinuousBarrier {
        barriers: [T; 2],
        is_down: [bool; 2],
        payoff: TwoAssetBarrierPayoff<T>,
    },
}

/// Multi-asset correlated GBM / local-volatility specification for MLQMC.
#[derive(Clone, Debug, PartialEq)]
pub struct GbmLocalVolMlqmcSpec<T = f64> {
    pub spots: Vec<T>,
    pub vols: Vec<T>,
    pub dividends: Vec<T>,
    pub weights: Vec<T>,
    /// Row-major `d x d` symmetric unit-diagonal SPD correlation matrix $\Sigma$.
    pub corr: Vec<T>,
    pub rate: T,
    pub maturity: T,
    /// Number of level-0 base steps $M_0 \ge 1$.
    pub base_steps: usize,
    pub scheme: MlqmcGbmScheme,
    pub local_vol: MlqmcLocalVol,
    /// Enable analytical terminal conditional Gaussian pre-integration
    /// (Koksma–Hlawka smoothing for baskets, Margrabe, Asians, digitals).
    pub pre_integrate: bool,
}

impl<T: Real> GbmLocalVolMlqmcSpec<T> {
    /// Construct a single-asset GBM specification with pre-integration enabled.
    #[allow(clippy::too_many_arguments)]
    pub fn single_asset(
        spot: T,
        vol: T,
        dividend: T,
        rate: T,
        maturity: T,
        base_steps: usize,
        scheme: MlqmcGbmScheme,
    ) -> Self {
        Self {
            spots: vec![spot],
            vols: vec![vol],
            dividends: vec![dividend],
            weights: vec![T::one()],
            corr: vec![T::one()],
            rate,
            maturity,
            base_steps,
            scheme,
            local_vol: MlqmcLocalVol::Constant,
            pre_integrate: true,
        }
    }

    /// Build a symmetric unit-diagonal `d x d` row-major correlation matrix from
    /// its `d*(d-1)/2` lower-triangular off-diagonal entries `(i > j, row-major)`.
    pub fn correlation_matrix_from_lower(
        dim: usize,
        lower_tri: &[T],
    ) -> Result<Vec<T>, MlqmcError> {
        if dim == 0 {
            return Err(MlqmcError::InvalidInput(
                "correlation dimension must be >= 1",
            ));
        }
        let expected = dim
            .checked_mul(dim - 1)
            .map(|n| n / 2)
            .ok_or(MlqmcError::InvalidInput("correlation dimension overflow"))?;
        if lower_tri.len() != expected {
            return Err(MlqmcError::DimensionMismatch {
                expected,
                actual: lower_tri.len(),
                context: "lower-triangular correlation entries",
            });
        }
        let mut corr = vec![T::zero(); dim * dim];
        let mut idx = 0;
        for i in 0..dim {
            corr[i * dim + i] = T::one();
            for j in 0..i {
                let rho = lower_tri[idx];
                corr[i * dim + j] = rho;
                corr[j * dim + i] = rho;
                idx += 1;
            }
        }
        Ok(corr)
    }
}

/// Per-level empirical statistics from an MLQMC convergence-rate diagnostic run.
#[derive(Clone, Debug, PartialEq)]
pub struct MlqmcLevelRateStats {
    pub level: usize,
    pub log2_points: u32,
    pub points_per_replicate: usize,
    pub mean: f64,
    pub rqmc_variance: f64,
    pub standard_error: f64,
    /// Path dispersion in squared cash units. The fitted slope uses the
    /// standard deviation directly when this field rounds to zero.
    pub sample_variance: f64,
    pub cost_per_sample: f64,
}

/// OLS-estimated MLQMC convergence rates ($\alpha$ weak, $\beta$ strong variance,
/// $\gamma$ cost) across levels. Each log slope requires at least two
/// positive observations among correction levels. Insufficient data
/// leave that slope unavailable (`NaN`) and preserve the level statistics.
#[derive(Clone, Debug, PartialEq)]
pub struct MlqmcRateReport {
    pub levels: Vec<MlqmcLevelRateStats>,
    pub alpha: f64,
    pub beta: f64,
    pub gamma: f64,
}

// ---------------------------------------------------------------------------
// Validated internal market & payoff representations over `<S: MlqmcScalar>`
// ---------------------------------------------------------------------------

pub(crate) struct PreparedGbmMarket<S: MlqmcScalar> {
    pub(crate) dim: usize,
    pub(crate) base_steps: usize,
    pub(crate) spots: Vec<S>,
    pub(crate) log_spots: Vec<S>,
    pub(crate) vols: Vec<S>,
    pub(crate) divs: Vec<S>,
    pub(crate) weights: Vec<S>,
    pub(crate) log_weights: Vec<S>,
    pub(crate) initial_basket: S,
    pub(crate) log_initial_basket: S,
    pub(crate) corr: Vec<S>,
    pub(crate) chol_l: Vec<S>,
    /// Principal positive unit vector `u` satisfying `(L * u)[i] = alpha_pos > 0` for all `i`.
    pub(crate) u_pos: Vec<S>,
    pub(crate) alpha_pos: S,
    /// Difference unit vector `u_margrabe` for 2-asset Margrabe exchange (if `dim == 2`).
    pub(crate) u_margrabe: [S; 2],
    pub(crate) rate: S,
    pub(crate) maturity: S,
    pub(crate) sqrt_maturity: S,
    pub(crate) df: S,
    pub(crate) scheme: MlqmcGbmScheme,
    pub(crate) local_vol: MlqmcLocalVol,
    pub(crate) pre_integrate: bool,
    center_basket: bool,
    center_any: bool,
}

pub(crate) enum PreparedPayoff<S: MlqmcScalar> {
    European {
        strike: S,
        is_call: bool,
    },
    Basket {
        strike: S,
        is_call: bool,
    },
    MargrabeExchange,
    ArithmeticAsian {
        strike: S,
        is_call: bool,
    },
    BasketDigital {
        strike: S,
        log_strike: S,
        payout: S,
        is_call: bool,
    },
    WorstOfDigital {
        first_strike: S,
        log_strikes: Vec<S>,
        payout: S,
        is_call: bool,
    },
    SingleBarrier {
        strike: S,
        log_barrier: S,
        is_call: bool,
        is_down: bool,
        initially_alive: bool,
    },
    OutsideBarrierCall {
        strike: S,
        log_barrier: S,
        is_down: bool,
        initially_alive: bool,
    },
    TwoAssetContinuousBarrier {
        log_barriers: [S; 2],
        is_down: [bool; 2],
        initially_alive: bool,
        payoff: TwoAssetBarrierPayoff<S>,
    },
}

pub(crate) fn validate_local_vol(lv: MlqmcLocalVol) -> Result<(), MlqmcError> {
    match lv {
        MlqmcLocalVol::Constant => Ok(()),
        MlqmcLocalVol::Cev { beta, floor_ratio } => {
            if !beta.is_finite()
                || beta <= 0.0
                || beta > 2.0
                || !floor_ratio.is_finite()
                || floor_ratio <= 0.0
            {
                return Err(MlqmcError::InvalidInput(
                    "CEV local vol requires beta in (0, 2] and floor_ratio > 0",
                ));
            }
            Ok(())
        }
        MlqmcLocalVol::ParametricSmile {
            skew,
            convexity,
            basket_coupling,
        } => {
            if !skew.is_finite() || !convexity.is_finite() || !basket_coupling.is_finite() {
                return Err(MlqmcError::InvalidInput(
                    "parametric smile local vol parameters must be finite",
                ));
            }
            let min_mult = 1.0 - skew.abs() - basket_coupling.abs() + convexity.min(0.0);
            if min_mult <= 0.05 {
                return Err(MlqmcError::InvalidInput(
                    "parametric smile local vol multiplier must stay strictly above 0.05",
                ));
            }
            Ok(())
        }
    }
}

// Scaling by the sum of the volatilities keeps the difference direction
// defined when the unscaled squared norm would underflow.
fn margrabe_direction<S: MlqmcScalar>(vols: &[S], chol_l: &[S]) -> [S; 2] {
    let vol_sum = vols[0] + vols[1];
    let v0 = vols[0] / vol_sum;
    let v1 = vols[1] / vol_sum;
    let g0 = v0 * chol_l[0] - v1 * chol_l[2];
    let g1 = -v1 * chol_l[3];
    let gn = (g0 * g0 + g1 * g1).sqrt();
    [g0 / gn, g1 / gn]
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_gbm_market_generic<S: MlqmcScalar>(
    spots: Vec<S>,
    vols: Vec<S>,
    divs: Vec<S>,
    weights: Vec<S>,
    corr: Vec<S>,
    rate: S,
    maturity: S,
    base_steps: usize,
    scheme: MlqmcGbmScheme,
    local_vol: MlqmcLocalVol,
    pre_integrate: bool,
    valid_lanes: usize,
) -> Result<PreparedGbmMarket<S>, MlqmcError> {
    let d = spots.len();
    if d == 0 {
        return Err(MlqmcError::InvalidInput("spots must be non-empty"));
    }
    if base_steps == 0 {
        return Err(MlqmcError::InvalidInput("base_steps must be >= 1"));
    }
    let _ = MlqmcConfig::check_dimension(d, base_steps, 0)?;
    if vols.len() != d {
        return Err(MlqmcError::DimensionMismatch {
            expected: d,
            actual: vols.len(),
            context: "vols",
        });
    }
    if divs.len() != d {
        return Err(MlqmcError::DimensionMismatch {
            expected: d,
            actual: divs.len(),
            context: "dividends",
        });
    }
    if weights.len() != d {
        return Err(MlqmcError::DimensionMismatch {
            expected: d,
            actual: weights.len(),
            context: "weights",
        });
    }
    if corr.len() != d * d {
        return Err(MlqmcError::DimensionMismatch {
            expected: d * d,
            actual: corr.len(),
            context: "correlation matrix",
        });
    }
    validate_local_vol(local_vol)?;

    if !rate.all_lanes_finite(valid_lanes) || any_active_lane_le(maturity, 0.0, valid_lanes) {
        return Err(MlqmcError::InvalidInput(
            "rate must be finite and maturity must be finite and strictly positive",
        ));
    }
    for i in 0..d {
        if any_active_lane_le(spots[i], 0.0, valid_lanes) {
            return Err(MlqmcError::InvalidInput(
                "every spot must be finite and strictly positive",
            ));
        }
        if any_active_lane_le(vols[i], 0.0, valid_lanes) {
            return Err(MlqmcError::InvalidInput(
                "every volatility must be finite and strictly positive",
            ));
        }
        if !divs[i].all_lanes_finite(valid_lanes) {
            return Err(MlqmcError::InvalidInput("every dividend must be finite"));
        }
        if any_active_lane_le(weights[i], 0.0, valid_lanes) {
            return Err(MlqmcError::InvalidInput(
                "every basket weight must be finite and strictly positive",
            ));
        }
    }

    // Validate symmetry, unit diagonal (with zero AD derivative lane), finiteness, and differentiable SPD Cholesky.
    let active_lanes = valid_lanes.min(S::LANES);
    let mut sym_corr = vec![S::one(); d * d];
    for i in 0..d {
        let diag_v = corr[i * d + i];
        if !diag_v.all_lanes_finite(valid_lanes)
            || diag_v.has_nonzero_derivative_lanes()
            || diag_v.primal_lanes()[..active_lanes]
                .iter()
                .any(|&v| (v - 1.0).abs() > CORR_SYMMETRY_TOL)
        {
            return Err(MlqmcError::InvalidCorrelation(
                "correlation diagonal must equal 1 with zero derivative",
            ));
        }
        for j in 0..i {
            let a = corr[i * d + j];
            let b = corr[j * d + i];
            let pa = a.primal_lanes();
            let pb = b.primal_lanes();
            if !a.all_lanes_finite(valid_lanes)
                || !b.all_lanes_finite(valid_lanes)
                || (0..active_lanes).any(|l| (pa[l] - pb[l]).abs() > CORR_SYMMETRY_TOL)
            {
                return Err(MlqmcError::InvalidCorrelation(
                    "correlation matrix must be finite and symmetric",
                ));
            }
            let avg = (a + b).mul_f64(0.5);
            sym_corr[i * d + j] = avg;
            sym_corr[j * d + i] = avg;
        }
    }

    let mut chol_l = vec![S::zero(); d * d];
    for i in 0..d {
        for j in 0..i {
            let mut sum = sym_corr[i * d + j];
            for k in 0..j {
                sum -= chol_l[i * d + k] * chol_l[j * d + k];
            }
            chol_l[i * d + j] = sum / chol_l[j * d + j];
        }
        let mut diag = S::one();
        for k in 0..i {
            diag -= chol_l[i * d + k] * chol_l[i * d + k];
        }
        if any_active_lane_le(diag, CHOLESKY_PIVOT_TOL, valid_lanes) {
            return Err(MlqmcError::InvalidCorrelation(
                "correlation matrix is not strictly positive definite",
            ));
        }
        chol_l[i * d + i] = diag.sqrt();
    }

    // Solve L * v = 1 for the principal positive direction u_pos = v / ||v||.
    let mut v = vec![S::zero(); d];
    for i in 0..d {
        let mut rhs = S::one();
        for j in 0..i {
            rhs -= chol_l[i * d + j] * v[j];
        }
        v[i] = rhs / chol_l[i * d + i];
    }
    let mut norm2 = S::zero();
    for &vi in &v {
        norm2 += vi * vi;
    }
    let alpha_pos = S::one() / norm2.sqrt();
    let u_pos: Vec<S> = v.into_iter().map(|vi| vi * alpha_pos).collect();

    let u_margrabe = if d == 2 {
        margrabe_direction(&vols, &chol_l)
    } else {
        [S::zero(); 2]
    };

    let log_spots: Vec<S> = spots.iter().map(|&s| s.ln()).collect();
    let log_weights: Vec<S> = weights.iter().map(|&w| w.ln()).collect();
    let mut initial_basket = S::zero();
    for i in 0..d {
        initial_basket += weights[i] * spots[i];
    }
    let log_initial_basket = initial_basket.ln();
    let sqrt_maturity = maturity.sqrt();
    let df = (-rate * maturity).exp();
    // At small widths even the projected residual can be below one ulp
    // of log spot. Retain the path return separately from the spot scale.
    let narrow = |v: &S| v.primal_lanes()[0] * sqrt_maturity.primal_lanes()[0] <= NARROW_WIDTH;
    // When drift moves a leg a long way from its initial spot, subtracting
    // that spot would instead mask small terminal values.
    let small_carry = divs.iter().all(|q| {
        (rate.primal_lanes()[0] - q.primal_lanes()[0]).abs() * maturity.primal_lanes()[0] <= 0.5
    });
    let center_basket = small_carry && vols.iter().all(narrow);
    let center_any = small_carry && vols.iter().any(narrow);

    Ok(PreparedGbmMarket {
        dim: d,
        base_steps,
        spots,
        log_spots,
        vols,
        divs,
        weights,
        log_weights,
        initial_basket,
        log_initial_basket,
        corr: sym_corr,
        chol_l,
        u_pos,
        alpha_pos,
        u_margrabe,
        rate,
        maturity,
        sqrt_maturity,
        df,
        scheme,
        local_vol,
        pre_integrate,
        center_basket,
        center_any,
    })
}

pub(crate) fn prepare_payoff_generic<S: MlqmcScalar>(
    market: &mut PreparedGbmMarket<S>,
    payoff: &MlqmcPayoff<S>,
    valid_lanes: usize,
) -> Result<PreparedPayoff<S>, MlqmcError> {
    let d = market.dim;
    let log_level = |k: S, i: usize| {
        super::log_level(k, market.spots[i], market.log_spots[i], market.center_any)
    };
    let check_pos = |x: S, msg: &'static str| -> Result<(), MlqmcError> {
        if any_active_lane_le(x, 0.0, valid_lanes) {
            Err(MlqmcError::InvalidInput(msg))
        } else {
            Ok(())
        }
    };
    let check_nonneg = |x: S, msg: &'static str| -> Result<(), MlqmcError> {
        if any_active_lane_le(x, -1e-15, valid_lanes) || x.primal_lanes()[0] < 0.0 {
            Err(MlqmcError::InvalidInput(msg))
        } else {
            Ok(())
        }
    };
    match payoff {
        MlqmcPayoff::EuropeanCall { strike } | MlqmcPayoff::EuropeanPut { strike } => {
            let is_call = matches!(payoff, MlqmcPayoff::EuropeanCall { .. });
            if d != 1 {
                return Err(MlqmcError::DimensionMismatch {
                    expected: 1,
                    actual: d,
                    context: if is_call {
                        "EuropeanCall asset count"
                    } else {
                        "EuropeanPut asset count"
                    },
                });
            }
            check_pos(*strike, "strike must be finite and strictly positive")?;
            let mut k = *strike;
            if market.local_vol == MlqmcLocalVol::Constant
                && market.scheme == MlqmcGbmScheme::AntitheticLogMilstein
                && let Some((spot, disc_strike)) = super::discounted_european(
                    market.spots[0],
                    k,
                    market.rate,
                    market.divs[0],
                    market.maturity,
                )
            {
                market.spots[0] = spot;
                market.log_spots[0] -= market.divs[0] * market.maturity;
                market.rate = S::zero();
                market.divs[0] = S::zero();
                market.df = S::one();
                market.center_basket = market.vols[0].primal_lanes()[0]
                    * market.sqrt_maturity.primal_lanes()[0]
                    <= NARROW_WIDTH;
                k = disc_strike;
            }
            Ok(PreparedPayoff::European { strike: k, is_call })
        }
        MlqmcPayoff::BasketCall { strike } => {
            check_pos(*strike, "strike must be finite and strictly positive")?;
            Ok(PreparedPayoff::Basket {
                strike: *strike,
                is_call: true,
            })
        }
        MlqmcPayoff::BasketPut { strike } => {
            check_pos(*strike, "strike must be finite and strictly positive")?;
            Ok(PreparedPayoff::Basket {
                strike: *strike,
                is_call: false,
            })
        }
        MlqmcPayoff::MargrabeExchange => {
            if d != 2 {
                return Err(MlqmcError::DimensionMismatch {
                    expected: 2,
                    actual: d,
                    context: "MargrabeExchange asset count",
                });
            }
            Ok(PreparedPayoff::MargrabeExchange)
        }
        MlqmcPayoff::ArithmeticAsianCall { strike } => {
            check_pos(*strike, "strike must be finite and strictly positive")?;
            Ok(PreparedPayoff::ArithmeticAsian {
                strike: *strike,
                is_call: true,
            })
        }
        MlqmcPayoff::ArithmeticAsianPut { strike } => {
            check_pos(*strike, "strike must be finite and strictly positive")?;
            Ok(PreparedPayoff::ArithmeticAsian {
                strike: *strike,
                is_call: false,
            })
        }
        MlqmcPayoff::BasketDigitalCall { strike, payout } => {
            check_pos(*strike, "strike must be finite and strictly positive")?;
            check_nonneg(*payout, "payout must be finite and non-negative")?;
            Ok(PreparedPayoff::BasketDigital {
                strike: *strike,
                log_strike: strike.ln(),
                payout: *payout,
                is_call: true,
            })
        }
        MlqmcPayoff::BasketDigitalPut { strike, payout } => {
            check_pos(*strike, "strike must be finite and strictly positive")?;
            check_nonneg(*payout, "payout must be finite and non-negative")?;
            Ok(PreparedPayoff::BasketDigital {
                strike: *strike,
                log_strike: strike.ln(),
                payout: *payout,
                is_call: false,
            })
        }
        MlqmcPayoff::WorstOfDigitalCall { strikes, payout }
        | MlqmcPayoff::WorstOfDigitalPut { strikes, payout } => {
            let is_call = matches!(payoff, MlqmcPayoff::WorstOfDigitalCall { .. });
            if strikes.len() != d {
                return Err(MlqmcError::DimensionMismatch {
                    expected: d,
                    actual: strikes.len(),
                    context: if is_call {
                        "WorstOfDigitalCall strikes"
                    } else {
                        "WorstOfDigitalPut strikes"
                    },
                });
            }
            check_nonneg(*payout, "payout must be finite and non-negative")?;
            let mut log_strikes = Vec::with_capacity(d);
            for (i, &k) in strikes.iter().enumerate() {
                check_pos(k, "each worst-of strike must be finite and positive")?;
                log_strikes.push(log_level(k, i));
            }
            Ok(PreparedPayoff::WorstOfDigital {
                first_strike: strikes[0],
                log_strikes,
                payout: *payout,
                is_call,
            })
        }
        MlqmcPayoff::DownAndOutCall { strike, barrier }
        | MlqmcPayoff::UpAndOutCall { strike, barrier }
        | MlqmcPayoff::DownAndOutPut { strike, barrier }
        | MlqmcPayoff::UpAndOutPut { strike, barrier } => {
            if d != 1 {
                return Err(MlqmcError::DimensionMismatch {
                    expected: 1,
                    actual: d,
                    context: "1D continuous barrier asset count",
                });
            }
            check_pos(*strike, "strike must be finite and strictly positive")?;
            check_pos(*barrier, "barrier must be finite and strictly positive")?;
            let is_call = matches!(
                payoff,
                MlqmcPayoff::DownAndOutCall { .. } | MlqmcPayoff::UpAndOutCall { .. }
            );
            let is_down = matches!(
                payoff,
                MlqmcPayoff::DownAndOutCall { .. } | MlqmcPayoff::DownAndOutPut { .. }
            );
            let s0 = market.spots[0].primal_lanes()[0];
            let b0 = barrier.primal_lanes()[0];
            let initially_alive = if is_down { s0 > b0 } else { s0 < b0 };
            Ok(PreparedPayoff::SingleBarrier {
                strike: *strike,
                log_barrier: log_level(*barrier, 0),
                is_call,
                is_down,
                initially_alive,
            })
        }
        MlqmcPayoff::OutsideBarrierCall {
            strike,
            barrier,
            is_down,
        } => {
            if d != 2 {
                return Err(MlqmcError::DimensionMismatch {
                    expected: 2,
                    actual: d,
                    context: "OutsideBarrierCall asset count",
                });
            }
            check_pos(*strike, "strike must be finite and strictly positive")?;
            check_pos(*barrier, "barrier must be finite and strictly positive")?;
            let s1 = market.spots[1].primal_lanes()[0];
            let b1 = barrier.primal_lanes()[0];
            let initially_alive = if *is_down { s1 > b1 } else { s1 < b1 };
            Ok(PreparedPayoff::OutsideBarrierCall {
                strike: *strike,
                log_barrier: log_level(*barrier, 1),
                is_down: *is_down,
                initially_alive,
            })
        }
        MlqmcPayoff::TwoAssetContinuousBarrier {
            barriers,
            is_down,
            payoff: sub,
        } => {
            if d != 2 {
                return Err(MlqmcError::DimensionMismatch {
                    expected: 2,
                    actual: d,
                    context: "TwoAssetContinuousBarrier asset count",
                });
            }
            check_pos(
                barriers[0],
                "barrier[0] must be finite and strictly positive",
            )?;
            check_pos(
                barriers[1],
                "barrier[1] must be finite and strictly positive",
            )?;
            match sub {
                TwoAssetBarrierPayoff::NoTouchDigital { payout } => {
                    check_nonneg(*payout, "payout must be finite and non-negative")?;
                }
                TwoAssetBarrierPayoff::Asset0Call { strike }
                | TwoAssetBarrierPayoff::BasketCall { strike }
                | TwoAssetBarrierPayoff::WorstOfCall { strike } => {
                    check_pos(*strike, "strike must be finite and strictly positive")?;
                }
            }
            let alive0 = if is_down[0] {
                market.spots[0].primal_lanes()[0] > barriers[0].primal_lanes()[0]
            } else {
                market.spots[0].primal_lanes()[0] < barriers[0].primal_lanes()[0]
            };
            let alive1 = if is_down[1] {
                market.spots[1].primal_lanes()[0] > barriers[1].primal_lanes()[0]
            } else {
                market.spots[1].primal_lanes()[0] < barriers[1].primal_lanes()[0]
            };
            Ok(PreparedPayoff::TwoAssetContinuousBarrier {
                log_barriers: [log_level(barriers[0], 0), log_level(barriers[1], 1)],
                is_down: *is_down,
                initially_alive: alive0 && alive1,
                payoff: sub.clone(),
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Local-volatility evaluation and Milstein / Log-Milstein steppers
// ---------------------------------------------------------------------------

/// Compute `sigma_i` and full Jacobian `d sigma_i / d(ln S_j)` (stored in `dsigmas_dlog`
/// for `j == i`, and `basket_deriv_shares[j]` for the shared basket-coupling derivative
/// `d sigma_i / d(ln S_j) = vols[i] * basket_deriv_shares[j]`).
fn eval_local_vols<S: MlqmcScalar>(market: &PreparedGbmMarket<S>, ws: &mut GbmWorkspace<S>) {
    let GbmWorkspace {
        spots,
        log_spots,
        sigmas,
        dsigmas: dsigmas_dlog,
        basket_deriv_shares,
        centered,
        ..
    } = ws;
    let d = market.dim;
    match market.local_vol {
        MlqmcLocalVol::Constant => {
            sigmas.copy_from_slice(&market.vols);
            dsigmas_dlog.fill(S::zero());
            basket_deriv_shares.fill(S::zero());
        }
        MlqmcLocalVol::Cev { beta, floor_ratio } => {
            let f2 = floor_ratio * floor_ratio;
            let p = 0.5 * (beta - 1.0);
            for i in 0..d {
                let r = spots[i] / market.spots[i];
                let r2 = r * r;
                let q = r2.add_f64(f2);
                let sig = market.vols[i] * q.powf(p);
                sigmas[i] = sig;
                dsigmas_dlog[i] = (sig * (r2 / q)).mul_f64(beta - 1.0);
            }
            basket_deriv_shares.fill(S::zero());
        }
        MlqmcLocalVol::ParametricSmile {
            skew,
            convexity,
            basket_coupling,
        } => {
            let tanh_b = if basket_coupling != 0.0 {
                let mut b = S::zero();
                for i in 0..d {
                    b += market.weights[i] * spots[i];
                }
                let tb = (b.ln() - market.log_initial_basket).tanh();
                let sb2 = S::one() - tb * tb;
                for j in 0..d {
                    basket_deriv_shares[j] =
                        (sb2 * (market.weights[j] * spots[j] / b)).mul_f64(basket_coupling);
                }
                tb
            } else {
                basket_deriv_shares.fill(S::zero());
                S::zero()
            };
            for i in 0..d {
                let relative = if *centered {
                    log_spots[i]
                } else {
                    log_spots[i] - market.log_spots[i]
                };
                let y = relative.tanh();
                let sech2 = S::one() - y * y;
                let mult = S::one()
                    + y.mul_f64(skew)
                    + (y * y).mul_f64(convexity)
                    + tanh_b.mul_f64(basket_coupling);
                let dm_dx_diag = (S::from_f64(skew) + y.mul_f64(2.0 * convexity)) * sech2
                    + basket_deriv_shares[i];
                sigmas[i] = market.vols[i] * mult;
                dsigmas_dlog[i] = market.vols[i] * dm_dx_diag;
            }
        }
    }
}

// The reflected final pair depends on the active correlation matrix.
#[derive(Clone, Copy)]
enum GbmDraw<'a, Z> {
    Path(&'a [Z]),
    Reflected,
}

fn step_gbm_state<S: MlqmcScalar>(
    market: &PreparedGbmMarket<S>,
    ws: &mut GbmWorkspace<S>,
    h: S,
    draw: GbmDraw<'_, S::Shock>,
) {
    eval_local_vols(market, ws);
    let d = market.dim;
    for i in 0..d {
        let mut cw = S::zero();
        for j in 0..=i {
            let weight = market.chol_l[i * d + j] * market.sqrt_maturity;
            cw += match draw {
                GbmDraw::Path(z) => weight.mul_shock(z[j]),
                GbmDraw::Reflected => weight * ws.antithetic_step_dw[j],
            };
        }
        ws.corr_dw[i] = cw;
    }

    let has_cross = matches!(
        market.local_vol,
        MlqmcLocalVol::ParametricSmile { basket_coupling, .. }
        if basket_coupling != 0. && d > 1
    );
    let log_scheme = market.scheme == MlqmcGbmScheme::AntitheticLogMilstein;
    for i in 0..d {
        let sig = ws.sigmas[i];
        let dw = ws.corr_dw[i];
        let mu = market.rate - market.divs[i];
        // Apply the spot-space drift after the correction as before.
        // Moving this product changes the reverse-mode reduction order.
        let (slope, drift) = if log_scheme {
            (ws.dsigmas[i], (mu - (sig * sig).mul_f64(0.5)) * h)
        } else {
            (sig + ws.dsigmas[i], mu)
        };
        let mut milstein = (sig * slope * (dw * dw - h)).mul_f64(0.5);
        if has_cross {
            // Giles–Szpruch symmetric off-diagonal Milstein correction.
            let mut cross = S::zero();
            for j in 0..d {
                if j != i {
                    let dsig_i_dx_j = market.vols[i] * ws.basket_deriv_shares[j];
                    let sym_iter = dw * ws.corr_dw[j] - market.corr[i * d + j] * h;
                    cross += ws.sigmas[j] * dsig_i_dx_j * sym_iter;
                }
            }
            milstein += cross.mul_f64(0.5);
        }
        if ws.centered {
            // Retain the unscaled Brownian increments for the digital
            // projection when the volatility is constant.
            if log_scheme && market.pre_integrate && market.local_vol == MlqmcLocalVol::Constant {
                ws.prior_dw[i] += dw;
            }
            ws.log_spots[i] += if log_scheme {
                drift + sig * dw + milstein
            } else {
                (drift * h + sig * dw + milstein)
                    .max_val(S::from_f64(MILSTEIN_FACTOR_FLOOR - 1.))
                    .ln_1p()
            };
            ws.spots[i] = market.spots[i] * ws.log_spots[i].exp();
        } else if log_scheme {
            let x = ws.log_spots[i] + drift + sig * dw + milstein;
            ws.log_spots[i] = x;
            ws.spots[i] = x.exp();
        } else {
            let factor = S::one() + drift * h + sig * dw + milstein;
            ws.spots[i] *= factor.max_val(S::from_f64(MILSTEIN_FACTOR_FLOOR));
            ws.log_spots[i] = ws.spots[i].ln();
        }
    }
}

// The relative log return loads on u. Both assets have the same
// loading on its orthogonal complement, so condition on that common
// multiplier and price the exchange as a single Black call.
fn conditional_exchange<S: MlqmcScalar>(
    market: &PreparedGbmMarket<S>,
    ws: &GbmWorkspace<S>,
    draw: GbmDraw<'_, S::Shock>,
    h: S,
    h_unit: f64,
    prior_ratio: S,
    prior_common: S,
) -> S {
    let [u0, u1] = if market.local_vol == MlqmcLocalVol::Constant {
        market.u_margrabe
    } else {
        margrabe_direction(&ws.sigmas, &market.chol_l)
    };
    let orthogonal = match draw {
        GbmDraw::Path(z) => u0.mul_shock(z[1]) - u1.mul_shock(z[0]),
        GbmDraw::Reflected => u0 * ws.antithetic_pre_dw[1] - u1 * ws.antithetic_pre_dw[0],
    }
    .div_f64(h_unit.sqrt());
    let root_h = h.sqrt();
    let common = -ws.sigmas[0] * u1 * root_h;
    let carry = prior_common + (market.rate - market.divs[1]) * h;
    let cash = market.df * (carry + common * (orthogonal - common.mul_f64(0.5))).exp();
    let relative = prior_ratio + (market.divs[1] - market.divs[0]) * h;
    let width = ((ws.sigmas[0] - ws.sigmas[1] * market.chol_l[2]) * u0
        - ws.sigmas[1] * market.chol_l[3] * u1)
        * root_h;
    let s0 = market.weights[0] * ws.spots[0];
    let s1 = market.weights[1] * ws.spots[1];
    S::conditional_black([s0, s1, relative, width, cash], true, false)
}

/// Decompose terminal log spots into A_i + c_i Z with Z along u.
fn conditional_gaussian_decomp<S: MlqmcScalar>(
    market: &PreparedGbmMarket<S>,
    ws: &mut GbmWorkspace<S>,
    draw: GbmDraw<'_, S::Shock>,
    h: S,
    h_unit: f64,
) {
    let u = &market.u_pos;
    let d = market.dim;
    let inv_sqrt_h_unit = h_unit.sqrt().recip();
    let sqrt_h = if ws.centered {
        market.sqrt_maturity.mul_f64(h_unit.sqrt())
    } else {
        h.sqrt()
    };
    let mut zeta_proj = S::zero();
    for i in 0..d {
        let part = match draw {
            GbmDraw::Path(z) => u[i].mul_shock(z[i]),
            GbmDraw::Reflected => u[i] * ws.antithetic_pre_dw[i],
        };
        zeta_proj += part.mul_f64(inv_sqrt_h_unit);
    }
    for i in 0..d {
        let mut l_z_perp = S::zero();
        for j in 0..=i {
            let dw = match draw {
                GbmDraw::Path(z) => S::from_shock(z[j]),
                GbmDraw::Reflected => ws.antithetic_pre_dw[j],
            };
            let z_perp_j = dw.mul_f64(inv_sqrt_h_unit) - zeta_proj * u[j];
            if ws.centered && i == j {
                ws.antithetic_step_dw[j] = z_perp_j;
            }
            l_z_perp += market.chol_l[i * d + j] * z_perp_j;
        }
        let sig = ws.sigmas[i];
        if ws.centered {
            // Keep log carry separate from the sampled normal. With exact
            // GBM steps, aggregate every earlier shock before applying vol.
            let exact = market.scheme == MlqmcGbmScheme::AntitheticLogMilstein
                && market.local_vol == MlqmcLocalVol::Constant;
            let (start, time) = if exact {
                ws.prior_dw[i] /= sqrt_h;
                l_z_perp += ws.prior_dw[i];
                (S::zero(), market.maturity)
            } else {
                (ws.log_spots[i], h)
            };
            ws.c_cond[i] = sig * sqrt_h;
            let width = if exact {
                sig * market.sqrt_maturity
            } else {
                ws.c_cond[i]
            };
            ws.a_cond[i] =
                start + (market.rate - market.divs[i]) * time - (width * width).mul_f64(0.5);
            ws.corr_dw[i] = l_z_perp;
            continue;
        }
        let drift = (market.rate - market.divs[i] - (sig * sig).mul_f64(0.5)) * h;
        ws.a_cond[i] = ws.log_spots[i] + drift + sig * sqrt_h * l_z_perp;
        ws.c_cond[i] = sig * sqrt_h * market.alpha_pos;
    }
}

/// Solve `ln(sum_i exp(log_w_i + a_i + c_i * zeta)) = log_k` via log-sum-exp
/// Newton in `f64` per SIMD lane followed by exact IFT Newton lift in `S`
/// (`1` step for first-order scalars, `2` steps when `S::needs_second_order()`).
fn solve_basket_zeta_star<S: MlqmcScalar>(log_w: &[S], a: &[S], c: &[S], log_k: S) -> S {
    let d = a.len();
    debug_assert!(d > 1);

    let mut zeta_arr = [0.0_f64; 8];
    let mut shift_arr = [0.0_f64; 8];

    for lane in 0..S::LANES {
        let lk = log_k.primal_lanes()[lane];
        // Initial log-moment guess at zeta = 0.
        let mut m0 = f64::NEG_INFINITY;
        for i in 0..d {
            let v = log_w[i].primal_lanes()[lane] + a[i].primal_lanes()[lane];
            if v > m0 {
                m0 = v;
            }
        }
        let mut sum0 = 0.0;
        let mut sum_c0 = 0.0;
        for i in 0..d {
            let wi = (log_w[i].primal_lanes()[lane] + a[i].primal_lanes()[lane] - m0).exp();
            sum0 += wi;
            sum_c0 += wi * c[i].primal_lanes()[lane];
        }
        let mut zeta = -(m0 + sum0.ln() - lk) / (sum_c0 / sum0);

        for _ in 0..16 {
            let mut m = f64::NEG_INFINITY;
            for i in 0..d {
                let v = log_w[i].primal_lanes()[lane]
                    + a[i].primal_lanes()[lane]
                    + c[i].primal_lanes()[lane] * zeta;
                if v > m {
                    m = v;
                }
            }
            let mut sum_e = 0.0;
            let mut sum_ce = 0.0;
            for i in 0..d {
                let e = (log_w[i].primal_lanes()[lane]
                    + a[i].primal_lanes()[lane]
                    + c[i].primal_lanes()[lane] * zeta
                    - m)
                    .exp();
                sum_e += e;
                sum_ce += e * c[i].primal_lanes()[lane];
            }
            let g = m + sum_e.ln() - lk;
            let gp = sum_ce / sum_e;
            let step = g / gp;
            zeta -= step;
            if step.abs() <= 1e-14 * (1.0 + zeta.abs()) && g.abs() <= 1e-14 {
                break;
            }
        }
        // Final shift at converged root.
        let mut m = f64::NEG_INFINITY;
        for i in 0..d {
            let v = log_w[i].primal_lanes()[lane]
                + a[i].primal_lanes()[lane]
                + c[i].primal_lanes()[lane] * zeta;
            if v > m {
                m = v;
            }
        }
        zeta_arr[lane] = zeta;
        shift_arr[lane] = m;
    }

    let mut zeta = S::from_lane_array(zeta_arr);
    let shift = S::from_lane_array(shift_arr);
    let n_ift = if S::needs_second_order() { 2 } else { 1 };
    for _ in 0..n_ift {
        let mut sum_e = S::zero();
        let mut sum_ce = S::zero();
        for i in 0..d {
            let e = (log_w[i] + a[i] + c[i] * zeta - shift).exp();
            sum_e += e;
            sum_ce += e * c[i];
        }
        let g = shift + sum_e.ln() - log_k;
        let gp = sum_ce / sum_e;
        zeta -= g / gp;
    }
    zeta
}

/// Exact pre-integrated weighted basket call/put conditional on `Z_perp`.
#[allow(clippy::too_many_arguments)]
fn eval_preintegrated_basket<S: MlqmcScalar>(
    weights: &[S],
    log_weights: &[S],
    a: &[S],
    c: &[S],
    strike: S,
    log_strike: S,
    is_call: bool,
) -> S {
    let zeta = solve_basket_zeta_star(log_weights, a, c, log_strike);
    let mut weighted_spot_term = S::zero();
    for i in 0..weights.len() {
        let mean_i = weights[i] * (a[i] + (c[i] * c[i]).mul_f64(0.5)).exp();
        let prob_i = if is_call {
            (c[i] - zeta).norm_cdf()
        } else {
            (zeta - c[i]).norm_cdf()
        };
        weighted_spot_term += mean_i * prob_i;
    }
    if is_call {
        weighted_spot_term - strike * (-zeta).norm_cdf()
    } else {
        strike * zeta.norm_cdf() - weighted_spot_term
    }
}

// Dot the projected shock with the normalized asset weights. Given
// C=LLᵀ and u parallel to L⁻¹1, (Lᵀw)·z_perp = L⁻¹(Cw−a1)·z_perp.
// Subtract the first row before solving so a common loading cancels
// exactly, even when a digital gamma will divide the result by σ².
fn projected_linear_term<S: MlqmcScalar>(
    market: &PreparedGbmMarket<S>,
    weights: &[S],
    z_perp: &[S],
    loadings: &mut [S],
) -> S {
    let d = market.dim;
    let mut sum = S::zero();
    for i in 1..d {
        let row = &market.corr[i * d..(i + 1) * d];
        let mut v = (S::one() - row[0]) * (weights[i] - weights[0]);
        for j in 1..d {
            if i != j {
                v += (row[j] - market.corr[j]) * weights[j];
            }
        }
        for j in 1..i {
            v -= market.chol_l[i * d + j] * loadings[j];
        }
        loadings[i] = v / market.chol_l[i * d + i];
        sum += loadings[i] * z_perp[i];
    }
    sum
}

fn conditional_digital<S: MlqmcScalar>(
    ws: &GbmWorkspace<S>,
    alpha: S,
    z: S,
    cash: S,
    call: bool,
) -> S {
    let signed = if call { -z } else { z };
    if ws.centered && signed.primal_lanes().iter().any(|&v| v < -32.) {
        // The probability alone may underflow. The narrow Black kernel
        // scales by cash before rounding. Choose its strike so d2 = −z.
        let c = ws.c_cond.iter().copied().fold(ws.c_cond[0], S::min_val) * alpha;
        let bound = S::from_f64(NORMAL_TAIL_LIMIT);
        let ratio = c * (c.mul_f64(0.5) - z.max_val(-bound).min_val(bound));
        return S::conditional_black([S::one(), S::one(), ratio, c, cash], call, true);
    }
    cash * signed.norm_cdf()
}

// Choi (2018), equations 8–9. Solve for the common normal z at exercise
// using changes from the initial basket. At that boundary split the strike
// across assets so the option is a sum of scalar Black prices. This avoids
// subtracting almost equal asset and strike terms at narrow widths.
fn centered_basket<S: MlqmcScalar>(
    market: &PreparedGbmMarket<S>,
    ws: &mut GbmWorkspace<S>,
    gap: S,
    terminal_weight: f64,
    call: bool,
    digital: Option<S>,
) -> S {
    // Solve in basket units, then supply the cash scale to Black. This
    // keeps tiny adjoints out of divisions by large notionals.
    let unit = market.initial_basket.primal_lanes()[0].max(f64::MIN_POSITIVE);
    let mut offset = gap.div_f64(unit);
    let mut linear = S::zero();
    let alpha = market.alpha_pos;
    let width = ws.c_cond.iter().copied().fold(S::zero(), S::max_val);
    let scaled_weights = &mut ws.term_log_weights;
    for i in 0..market.dim {
        let w = (market.weights[i] * market.spots[i])
            .div_f64(unit)
            .mul_f64(terminal_weight);
        offset += w * ws.a_cond[i].exp_m1();
        ws.term_weights[i] = w * ws.a_cond[i].exp();
        if digital.is_some() {
            scaled_weights[i] = ws.term_weights[i] * (ws.c_cond[i] / width);
            linear += scaled_weights[i] * ws.prior_dw[i];
        }
    }
    if digital.is_some() {
        linear += projected_linear_term(
            market,
            scaled_weights,
            &ws.antithetic_step_dw,
            &mut ws.a_cond,
        );
    }
    let boundary = |z: S| {
        let mut f = if digital.is_some() {
            linear + offset / width
        } else {
            offset
        };
        let mut slope = S::zero();
        for i in 0..market.dim {
            let b = ws.term_weights[i];
            let t = ws.corr_dw[i] + alpha * z;
            let c = ws.c_cond[i];
            let x = c * t;
            if digital.is_some() {
                // Keep the linear innovation separate from drift and
                // curvature, including when two names offset exactly.
                let scaled = scaled_weights[i];
                let mut ratio = S::one();
                // expm1(x)/x = 1 + x/2 (1 + x/3 (1 + ...)).
                for n in (3..=12).rev() {
                    ratio = S::one() + (ratio * x).div_f64(f64::from(n));
                }
                f += scaled * (alpha * z + (t * x * ratio).mul_f64(0.5));
                slope += scaled * x.exp();
            } else {
                f += b * x.exp_m1();
                slope += b * c * x.exp();
            }
        }
        (f, slope * alpha)
    };
    // Include tails recoverable by a large cash multiplier. Throughout
    // the bracket |c z| < 0.01, so the Newton updates converge rapidly.
    let bound = S::from_f64(NORMAL_TAIL_LIMIT);
    let mut z = S::zero();
    for _ in 0..4 {
        let (f, slope) = boundary(z);
        z = (z - f / slope).max_val(-bound).min_val(bound);
    }
    if let Some(cash) = digital {
        return conditional_digital(ws, alpha, z, cash, call);
    }
    // A clipped root leaves a linear residual in the exercise region.
    let prob = if call { (-z).norm_cdf() } else { z.norm_cdf() };
    let mut value = (boundary(z).0 * if call { prob } else { -prob }).mul_f64(unit);
    for i in 0..market.dim {
        let x = ws.c_cond[i] * (ws.corr_dw[i] + alpha * z);
        let c = ws.c_cond[i] * alpha;
        let k = ws.term_weights[i] * x.exp();
        let log_ratio = c * (c.mul_f64(0.5) - z);
        value += k * S::conditional_black(
            [S::one(), S::one(), log_ratio, c, S::from_f64(unit)],
            call,
            false,
        );
    }
    value
}

/// Exact intra-step 1D Brownian-bridge survival probability on `[t_k, t_{k+1}]`.
#[inline]
pub(crate) fn bridge_survival_1d<S: MlqmcScalar>(
    x_prev: S,
    x_next: S,
    log_barrier: S,
    step_var: S,
    is_down: bool,
) -> S {
    let d_prev = if is_down {
        x_prev - log_barrier
    } else {
        log_barrier - x_prev
    };
    let d_next = if is_down {
        x_next - log_barrier
    } else {
        log_barrier - x_next
    };
    let zero = S::zero();
    let one = S::one();
    let alive = (-d_prev).select_ge_zero(zero, (-d_next).select_ge_zero(zero, one));
    let dp = d_prev.max_val(zero);
    let dn = d_next.max_val(zero);
    let variance = (-step_var).select_ge_zero(one, step_var);
    let expo = -(dp * dn).mul_f64(2.0) / variance;
    alive * (-step_var).select_ge_zero(one, -expo.exp_m1())
}

// ---------------------------------------------------------------------------
// Single-path evaluation (supporting fine (+), fine (-), and coarse grids)
// ---------------------------------------------------------------------------

pub(crate) struct GbmWorkspace<S: MlqmcScalar> {
    // When centered, log_spots holds log(S/S0) throughout this path.
    centered: bool,
    spots: Vec<S>,
    log_spots: Vec<S>,
    prior_dw: Vec<S>,
    sigmas: Vec<S>,
    dsigmas: Vec<S>,
    basket_deriv_shares: Vec<S>,
    corr_dw: Vec<S>,
    a_cond: Vec<S>,
    c_cond: Vec<S>,
    term_weights: Vec<S>,
    term_log_weights: Vec<S>,
    antithetic_step_dw: Vec<S>,
    antithetic_pre_dw: Vec<S>,
}

impl<S: MlqmcScalar> GbmWorkspace<S> {
    fn observation(&self, market: &PreparedGbmMarket<S>, i: usize) -> S {
        if self.centered {
            market.spots[i] * self.log_spots[i].exp_m1()
        } else {
            self.spots[i]
        }
    }

    fn residual(&self, initial: S, strike: S) -> S {
        if self.centered {
            strike - initial
        } else {
            strike
        }
    }

    fn gap(&self, market: &PreparedGbmMarket<S>, i: usize, strike: S, call: bool) -> S {
        let v = self.observation(market, i);
        let k = self.residual(market.spots[i], strike);
        if call { v - k } else { k - v }
    }

    fn basket(&self, market: &PreparedGbmMarket<S>) -> S {
        (0..market.dim).fold(S::zero(), |v, i| {
            v + market.weights[i] * self.observation(market, i)
        })
    }

    fn basket_gap(&self, market: &PreparedGbmMarket<S>, strike: S, call: bool) -> S {
        let b = self.basket(market);
        let k = self.residual(market.initial_basket, strike);
        if call { b - k } else { k - b }
    }

    // A small input volatility can become large on a local-vol path.
    // Restore absolute levels before using the general log-sum-exp solver.
    fn check_local_width(&mut self, market: &PreparedGbmMarket<S>) -> bool {
        if !self.centered || market.local_vol == MlqmcLocalVol::Constant {
            return false;
        }
        let limit = NARROW_WIDTH / market.sqrt_maturity.primal_lanes()[0];
        if self
            .sigmas
            .iter()
            .all(|v| v.primal_lanes().iter().all(|&x| x <= limit))
        {
            return false;
        }
        self.centered = false;
        for (x, &s0) in self.log_spots.iter_mut().zip(&market.log_spots) {
            *x += s0;
        }
        true
    }
    pub(crate) fn new(d: usize) -> Self {
        Self {
            centered: false,
            spots: vec![S::zero(); d],
            log_spots: vec![S::zero(); d],
            prior_dw: vec![S::zero(); d],
            sigmas: vec![S::zero(); d],
            dsigmas: vec![S::zero(); d],
            basket_deriv_shares: vec![S::zero(); d],
            corr_dw: vec![S::zero(); d],
            a_cond: vec![S::zero(); d],
            c_cond: vec![S::zero(); d],
            term_weights: vec![S::zero(); d],
            term_log_weights: vec![S::zero(); d],
            antithetic_step_dw: vec![S::zero(); d],
            antithetic_pre_dw: vec![S::zero(); d],
        }
    }
}

/// Evaluate one trajectory on `n_steps` uniform steps with optional swap of
/// consecutive pairs (`swap_pairs = true` yields the Giles–Szpruch antithetic
/// fine partner $P_\ell^{(-)}$).
#[allow(clippy::too_many_arguments)]
fn eval_gbm_single_path<S: MlqmcScalar>(
    market: &PreparedGbmMarket<S>,
    payoff: &PreparedPayoff<S>,
    unit_dw: &[S::Shock],
    level0_unit_dw: &[S::Shock],
    n_steps: usize,
    swap_pairs: bool,
    ws: &mut GbmWorkspace<S>,
) -> S {
    let d = market.dim;
    let m0 = market.base_steps;
    let h = market.maturity.div_f64(n_steps as f64);
    let h_unit = 1.0 / (n_steps as f64);

    ws.spots.copy_from_slice(&market.spots);
    ws.centered = match payoff {
        PreparedPayoff::WorstOfDigital { .. }
        | PreparedPayoff::SingleBarrier { .. }
        | PreparedPayoff::OutsideBarrierCall { .. }
        | PreparedPayoff::TwoAssetContinuousBarrier { .. } => market.center_any,
        PreparedPayoff::MargrabeExchange if market.pre_integrate => false,
        _ => market.center_basket,
    };
    if ws.centered {
        ws.log_spots.fill(S::zero());
        ws.prior_dw.fill(S::zero());
    } else {
        ws.log_spots.copy_from_slice(&market.log_spots);
    }

    let step_idx = |k: usize| -> usize { if swap_pairs { k ^ 1 } else { k } };

    // 1. Terminal payoffs with optional conditional Gaussian pre-integration.
    let is_terminal = matches!(
        payoff,
        PreparedPayoff::European { .. }
            | PreparedPayoff::Basket { .. }
            | PreparedPayoff::MargrabeExchange
            | PreparedPayoff::BasketDigital { .. }
            | PreparedPayoff::WorstOfDigital { .. }
    );
    if is_terminal {
        if market.pre_integrate {
            // For constant-vol GBM, integrate out the final level-0 macro step [T - h0, T]
            // (identical horizon on fine & coarse => O(h^2) variance even for digitals).
            // For local vol, integrate out the final single step [T - h, T] so local-vol
            // weak bias vanishes as h -> 0, and on the antithetic fine partner (`swap_pairs`)
            // apply the exact orthogonal reflection `(w_perp^(b) - w_par^(a) u, w_perp^(a) + w_par^(b) u)`
            // across the final coarse pair so all O(sqrt(h_c)) martingale terms cancel to zero
            // while preserving exact marginal law and exact telescoping.
            let use_macro = market.local_vol == MlqmcLocalVol::Constant;
            let exchange = matches!(payoff, PreparedPayoff::MargrabeExchange);
            let mut log_growth = S::zero();
            let mut common_growth = S::zero();
            let (h_pre, h_pre_unit, pre_draw) = if use_macro {
                let steps_per_macro = n_steps / m0;
                let ev = (m0 - 1) * steps_per_macro;
                for k in 0..ev {
                    let idx = step_idx(k);
                    if d == 1 && market.scheme == MlqmcGbmScheme::AntitheticLogMilstein {
                        // Avoid adding sub-ulp moves to a large log spot.
                        let vol = market.vols[0];
                        let drift = market.rate - market.divs[0] - (vol * vol).mul_f64(0.5);
                        log_growth +=
                            drift * h + (vol * market.sqrt_maturity).mul_shock(unit_dw[idx]);
                        continue;
                    }
                    if exchange && market.scheme == MlqmcGbmScheme::AntitheticLogMilstein {
                        // Accumulate log(S0/S1) and log(S1) separately so common
                        // carry does not hide a small spread between the shocks.
                        let (v0, v1) = (market.vols[0], market.vols[1]);
                        let [a, b] = [unit_dw[idx * d], unit_dw[idx * d + 1]];
                        let shock1 = market.chol_l[2].mul_shock(a) + market.chol_l[3].mul_shock(b);
                        let drift1 = market.rate - market.divs[1] - (v1 * v1).mul_f64(0.5);
                        common_growth += drift1 * h + v1 * market.sqrt_maturity * shock1;
                        let spread =
                            market.divs[1] - market.divs[0] - ((v0 - v1) * (v0 + v1)).mul_f64(0.5);
                        log_growth +=
                            spread * h + market.sqrt_maturity * (v0.mul_shock(a) - v1 * shock1);
                        continue;
                    }
                    step_gbm_state(
                        market,
                        ws,
                        h,
                        GbmDraw::Path(&unit_dw[idx * d..(idx + 1) * d]),
                    );
                }
                (
                    market.maturity.div_f64(m0 as f64),
                    1.0 / (m0 as f64),
                    GbmDraw::Path(&level0_unit_dw[(m0 - 1) * d..m0 * d]),
                )
            } else if swap_pairs && n_steps >= 2 {
                // Evolve all complete coarse pairs prior to the final coarse pair [T - 2h, T].
                for k in 0..(n_steps - 2) {
                    let idx = k ^ 1;
                    step_gbm_state(
                        market,
                        ws,
                        h,
                        GbmDraw::Path(&unit_dw[idx * d..(idx + 1) * d]),
                    );
                }
                let u_dir: &[S] = if matches!(payoff, PreparedPayoff::MargrabeExchange) {
                    &market.u_margrabe
                } else {
                    &market.u_pos
                };
                let a_off = (n_steps - 2) * d;
                let b_off = (n_steps - 1) * d;
                let mut proj_a = S::zero();
                let mut proj_b = S::zero();
                for f in 0..d {
                    proj_a += u_dir[f].mul_shock(unit_dw[a_off + f]);
                    proj_b += u_dir[f].mul_shock(unit_dw[b_off + f]);
                }
                for f in 0..d {
                    let da = S::from_shock(unit_dw[a_off + f]);
                    let db = S::from_shock(unit_dw[b_off + f]);
                    ws.antithetic_step_dw[f] = (db - proj_b * u_dir[f]) - proj_a * u_dir[f];
                    ws.antithetic_pre_dw[f] = (da - proj_a * u_dir[f]) + proj_b * u_dir[f];
                }
                step_gbm_state(market, ws, h, GbmDraw::Reflected);
                (h, h_unit, GbmDraw::Reflected)
            } else {
                for k in 0..(n_steps - 1) {
                    step_gbm_state(market, ws, h, GbmDraw::Path(&unit_dw[k * d..(k + 1) * d]));
                }
                (
                    h,
                    h_unit,
                    GbmDraw::Path(&unit_dw[(n_steps - 1) * d..n_steps * d]),
                )
            };

            eval_local_vols(market, ws);

            if d == 1 {
                let (strike, weight, is_call, payout) = match *payoff {
                    PreparedPayoff::European { strike, is_call } => {
                        (strike, S::one(), is_call, None)
                    }
                    PreparedPayoff::Basket { strike, is_call } => {
                        (strike, market.weights[0], is_call, None)
                    }
                    PreparedPayoff::BasketDigital {
                        strike,
                        payout,
                        is_call,
                        ..
                    } => (strike, market.weights[0], is_call, Some(payout)),
                    PreparedPayoff::WorstOfDigital {
                        first_strike,
                        payout,
                        is_call,
                        ..
                    } => (first_strike, S::one(), is_call, Some(payout)),
                    _ => unreachable!(),
                };
                let initial = if ws.centered {
                    log_growth += ws.log_spots[0];
                    market.spots[0]
                } else {
                    ws.spots[0]
                };
                let carry = log_growth + (market.rate - market.divs[0]) * h_pre;
                let width = ws.sigmas[0] * h_pre.sqrt();
                let cash = payout.map_or(market.df, |p| market.df * p);
                return S::conditional_black(
                    [initial * weight, strike, carry, width, cash],
                    is_call,
                    payout.is_some(),
                );
            }

            if exchange {
                return conditional_exchange(
                    market,
                    ws,
                    pre_draw,
                    h_pre,
                    h_pre_unit,
                    log_growth,
                    common_growth,
                );
            }
            if !matches!(payoff, PreparedPayoff::WorstOfDigital { .. }) {
                ws.check_local_width(market);
            }
            conditional_gaussian_decomp(market, ws, pre_draw, h_pre, h_pre_unit);
            let undiscounted = match payoff {
                PreparedPayoff::Basket { strike, is_call } if ws.centered => centered_basket(
                    market,
                    ws,
                    market.initial_basket - *strike,
                    1.,
                    *is_call,
                    None,
                ),
                PreparedPayoff::BasketDigital {
                    strike,
                    payout,
                    is_call,
                    ..
                } if ws.centered => centered_basket(
                    market,
                    ws,
                    market.initial_basket - *strike,
                    1.,
                    *is_call,
                    Some(*payout),
                ),
                PreparedPayoff::Basket { strike, is_call } => eval_preintegrated_basket(
                    &market.weights,
                    &market.log_weights,
                    &ws.a_cond,
                    &ws.c_cond,
                    *strike,
                    strike.ln(),
                    *is_call,
                ),
                PreparedPayoff::BasketDigital {
                    log_strike,
                    payout,
                    is_call,
                    ..
                } => {
                    let zeta = solve_basket_zeta_star(
                        &market.log_weights,
                        &ws.a_cond,
                        &ws.c_cond,
                        *log_strike,
                    );
                    let prob = if *is_call {
                        (-zeta).norm_cdf()
                    } else {
                        zeta.norm_cdf()
                    };
                    *payout * prob
                }
                PreparedPayoff::WorstOfDigital {
                    log_strikes,
                    payout,
                    is_call,
                    ..
                } => {
                    let threshold = |i: usize| {
                        let level = (log_strikes[i] - ws.a_cond[i]) / ws.c_cond[i];
                        if ws.centered {
                            (level - ws.corr_dw[i]) / market.alpha_pos
                        } else {
                            level
                        }
                    };
                    let mut zeta_max = threshold(0);
                    for i in 1..d {
                        zeta_max = zeta_max.max_val(threshold(i));
                    }
                    conditional_digital(ws, market.alpha_pos, zeta_max, *payout, *is_call)
                }
                _ => unreachable!(),
            };
            return market.df * undiscounted;
        }

        // Unsmoothed terminal path evaluation (when pre_integrate = false).
        for k in 0..n_steps {
            let idx = step_idx(k);
            step_gbm_state(
                market,
                ws,
                h,
                GbmDraw::Path(&unit_dw[idx * d..(idx + 1) * d]),
            );
        }
        let zero = S::zero();
        let undiscounted = match payoff {
            PreparedPayoff::European { strike, is_call } => {
                ws.gap(market, 0, *strike, *is_call).max_val(zero)
            }
            PreparedPayoff::Basket { strike, is_call } => {
                ws.basket_gap(market, *strike, *is_call).max_val(zero)
            }
            PreparedPayoff::MargrabeExchange => {
                let mut gap = market.weights[0] * ws.observation(market, 0)
                    - market.weights[1] * ws.observation(market, 1);
                if ws.centered {
                    gap +=
                        market.weights[0] * market.spots[0] - market.weights[1] * market.spots[1];
                }
                gap.max_val(zero)
            }
            PreparedPayoff::BasketDigital {
                strike,
                payout,
                is_call,
                ..
            } => ws
                .basket_gap(market, *strike, *is_call)
                .select_ge_zero(*payout, zero),
            PreparedPayoff::WorstOfDigital {
                log_strikes,
                payout,
                is_call,
                ..
            } => {
                let mut min_excess = ws.log_spots[0] - log_strikes[0];
                for i in 1..d {
                    min_excess = min_excess.min_val(ws.log_spots[i] - log_strikes[i]);
                }
                let diff = if *is_call { min_excess } else { -min_excess };
                diff.select_ge_zero(*payout, zero)
            }
            _ => unreachable!(),
        };
        return market.df * undiscounted;
    }

    // 2. Multi-asset trapezoidal Arithmetic Asian with optional terminal pre-integration.
    if let PreparedPayoff::ArithmeticAsian { strike, is_call } = payoff {
        let inv_n = 1.0 / (n_steps as f64);
        let mut b_past = if ws.centered {
            S::zero()
        } else {
            market.initial_basket.mul_f64(0.5 * inv_n)
        };
        let evolve_steps = if market.pre_integrate {
            n_steps - 1
        } else {
            n_steps
        };
        for k in 0..evolve_steps {
            let idx = step_idx(k);
            step_gbm_state(
                market,
                ws,
                h,
                GbmDraw::Path(&unit_dw[idx * d..(idx + 1) * d]),
            );
            let b_k = ws.basket(market);
            let trap_w = if !market.pre_integrate && k + 1 == n_steps {
                0.5 * inv_n
            } else {
                inv_n
            };
            b_past += b_k.mul_f64(trap_w);
        }
        if !market.pre_integrate {
            let k = ws.residual(market.initial_basket, *strike);
            let raw = if *is_call { b_past - k } else { k - b_past };
            return market.df * raw.max_val(S::zero());
        }
        // Analytically pre-integrate the final step [T - h, T] of the arithmetic average.
        eval_local_vols(market, ws);
        let alpha_term = 0.5 * inv_n;
        if ws.check_local_width(market) {
            b_past += market.initial_basket.mul_f64(1. - alpha_term);
        }
        let k_eff = *strike - b_past;
        if d == 1 && !ws.centered {
            let spot = (market.weights[0] * ws.spots[0]).mul_f64(alpha_term);
            let carry = (market.rate - market.divs[0]) * h;
            let width = ws.sigmas[0] * h.sqrt();
            return S::conditional_black([spot, k_eff, carry, width, market.df], *is_call, false);
        }
        let last_idx = step_idx(n_steps - 1);
        conditional_gaussian_decomp(
            market,
            ws,
            GbmDraw::Path(&unit_dw[last_idx * d..(last_idx + 1) * d]),
            h,
            h_unit,
        );
        if ws.centered {
            // The full trapezoid weights sum to one. b_past now contains
            // only the previous observations' deviations from B(0).
            let gap = (market.initial_basket - *strike) + b_past;
            return market.df * centered_basket(market, ws, gap, alpha_term, *is_call, None);
        }
        let ln_alpha_term = alpha_term.ln();
        let mut expected_term = S::zero();
        for i in 0..d {
            ws.term_weights[i] = market.weights[i].mul_f64(alpha_term);
            ws.term_log_weights[i] = market.log_weights[i].add_f64(ln_alpha_term);
            expected_term += ws.term_weights[i]
                * (ws.a_cond[i] + (ws.c_cond[i] * ws.c_cond[i]).mul_f64(0.5)).exp();
        }
        // A nonpositive residual strike leaves only a linear call payoff.
        // Inactive lanes still need a valid strike for the conditional solve.
        let k_eff_pos = (-k_eff).select_ge_zero(expected_term, k_eff);
        let basket_val = eval_preintegrated_basket(
            &ws.term_weights,
            &ws.term_log_weights,
            &ws.a_cond,
            &ws.c_cond,
            k_eff_pos,
            k_eff_pos.ln(),
            *is_call,
        );
        let itm_val = if *is_call {
            expected_term - k_eff
        } else {
            S::zero()
        };
        let undiscounted = (-k_eff).select_ge_zero(itm_val, basket_val);
        return market.df * undiscounted;
    }

    // 3. Continuous knock-out barriers with intra-step Brownian-bridge survival probabilities.
    match payoff {
        PreparedPayoff::SingleBarrier {
            strike,
            log_barrier,
            is_call,
            is_down,
            initially_alive,
        } => {
            if !*initially_alive {
                return S::zero();
            }
            let mut survival = S::one();
            for k in 0..n_steps {
                let idx = step_idx(k);
                let start0 = ws.log_spots[0];
                step_gbm_state(
                    market,
                    ws,
                    h,
                    GbmDraw::Path(&unit_dw[idx * d..(idx + 1) * d]),
                );
                let step_var = ws.sigmas[0] * ws.sigmas[0] * h;
                survival *=
                    bridge_survival_1d(start0, ws.log_spots[0], *log_barrier, step_var, *is_down);
            }
            let raw = ws.gap(market, 0, *strike, *is_call);
            market.df * survival * raw.max_val(S::zero())
        }
        PreparedPayoff::OutsideBarrierCall {
            strike,
            log_barrier,
            is_down,
            initially_alive,
        } => {
            if !*initially_alive {
                return S::zero();
            }
            let mut survival = S::one();
            for k in 0..n_steps {
                let idx = step_idx(k);
                let start1 = ws.log_spots[1];
                step_gbm_state(
                    market,
                    ws,
                    h,
                    GbmDraw::Path(&unit_dw[idx * d..(idx + 1) * d]),
                );
                let step_var = ws.sigmas[1] * ws.sigmas[1] * h;
                survival *=
                    bridge_survival_1d(start1, ws.log_spots[1], *log_barrier, step_var, *is_down);
            }
            market.df * survival * ws.gap(market, 0, *strike, true).max_val(S::zero())
        }
        PreparedPayoff::TwoAssetContinuousBarrier {
            log_barriers,
            is_down,
            initially_alive,
            payoff: sub,
        } => {
            if !*initially_alive {
                return S::zero();
            }
            let mut survival = S::one();
            for k in 0..n_steps {
                let idx = step_idx(k);
                let start0 = ws.log_spots[0];
                let start1 = ws.log_spots[1];
                step_gbm_state(
                    market,
                    ws,
                    h,
                    GbmDraw::Path(&unit_dw[idx * d..(idx + 1) * d]),
                );
                let sv0 = ws.sigmas[0] * ws.sigmas[0] * h;
                let sv1 = ws.sigmas[1] * ws.sigmas[1] * h;
                let p0 =
                    bridge_survival_1d(start0, ws.log_spots[0], log_barriers[0], sv0, is_down[0]);
                let p1 =
                    bridge_survival_1d(start1, ws.log_spots[1], log_barriers[1], sv1, is_down[1]);
                survival *= p0 * p1;
            }
            let term = match sub {
                TwoAssetBarrierPayoff::NoTouchDigital { payout } => *payout,
                TwoAssetBarrierPayoff::Asset0Call { strike } => {
                    ws.gap(market, 0, *strike, true).max_val(S::zero())
                }
                TwoAssetBarrierPayoff::BasketCall { strike } => (market.weights[0]
                    * ws.observation(market, 0)
                    + market.weights[1] * ws.observation(market, 1)
                    - ws.residual(market.initial_basket, *strike))
                .max_val(S::zero()),
                TwoAssetBarrierPayoff::WorstOfCall { strike } => {
                    if ws.centered {
                        ws.gap(market, 0, *strike, true)
                            .min_val(ws.gap(market, 1, *strike, true))
                            .max_val(S::zero())
                    } else {
                        (ws.spots[0].min_val(ws.spots[1]) - *strike).max_val(S::zero())
                    }
                }
            };
            market.df * survival * term
        }
        _ => unreachable!(),
    }
}

/// Evaluate one coupled level-$\ell$ sample (or 8-lane SIMD chunk) using
/// Giles–Szpruch antithetic fine-pair coupling $\frac{1}{2}(P_\ell^{(+)} + P_\ell^{(-)}) - P_{\ell-1}$.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_gbm_coupled_sample<S: MlqmcScalar>(
    market: &PreparedGbmMarket<S>,
    payoff: &PreparedPayoff<S>,
    level: usize,
    fine_unit_dw: &[S::Shock],
    coarse_unit_dw: Option<&[S::Shock]>,
    level0_unit_dw: &[S::Shock],
    ws: &mut GbmWorkspace<S>,
) -> S {
    let fine_steps = market.base_steps << level;
    if level == 0 {
        return eval_gbm_single_path(
            market,
            payoff,
            fine_unit_dw,
            level0_unit_dw,
            fine_steps,
            false,
            ws,
        );
    }
    let coarse_steps = market.base_steps << (level - 1);
    let p_fine_pos = eval_gbm_single_path(
        market,
        payoff,
        fine_unit_dw,
        level0_unit_dw,
        fine_steps,
        false,
        ws,
    );
    let p_fine_neg = eval_gbm_single_path(
        market,
        payoff,
        fine_unit_dw,
        level0_unit_dw,
        fine_steps,
        true,
        ws,
    );
    let p_coarse = eval_gbm_single_path(
        market,
        payoff,
        coarse_unit_dw.expect("coarse increments present at level >= 1"),
        level0_unit_dw,
        coarse_steps,
        false,
        ws,
    );
    p_fine_pos.midpoint(p_fine_neg) - p_coarse
}

/// Work cost in sample-steps per coupled draw at `level`.
#[inline]
pub(crate) fn gbm_level_sample_steps(base_steps: usize, level: usize) -> f64 {
    if level == 0 {
        base_steps as f64
    } else {
        // Two fine antithetic paths (2 * M_l) + one coarse path (M_{l-1}) = 5 * M_{l-1}.
        (5 * (base_steps << (level - 1))) as f64
    }
}

// ---------------------------------------------------------------------------
// Adaptive MLQMC, Generic <T: Real> AD, and Rate Diagnostics
// ---------------------------------------------------------------------------

type GbmInputs<T> = (
    PreparedGbmMarket<RealScalar<T>>,
    PreparedPayoff<RealScalar<T>>,
);

fn prepare_gbm<T: Real>(
    spec: &GbmLocalVolMlqmcSpec<T>,
    payoff: &MlqmcPayoff<T>,
) -> Result<GbmInputs<T>, MlqmcError> {
    let mut market = prepare_gbm_market_generic(
        spec.spots.iter().map(|&v| RealScalar(v)).collect(),
        spec.vols.iter().map(|&v| RealScalar(v)).collect(),
        spec.dividends.iter().map(|&v| RealScalar(v)).collect(),
        spec.weights.iter().map(|&v| RealScalar(v)).collect(),
        spec.corr.iter().map(|&v| RealScalar(v)).collect(),
        RealScalar(spec.rate),
        RealScalar(spec.maturity),
        spec.base_steps,
        spec.scheme,
        spec.local_vol,
        spec.pre_integrate,
        1,
    )?;
    let payoff_s = map_gbm_payoff(payoff, RealScalar);
    let prepared_payoff = prepare_payoff_generic(&mut market, &payoff_s, 1)?;
    Ok((market, prepared_payoff))
}

struct GbmMlqmcEvaluator {
    market: PreparedGbmMarket<RealScalar<f64>>,
    payoff: PreparedPayoff<RealScalar<f64>>,
    ws: GbmWorkspace<RealScalar<f64>>,
    tree_cache: SobolTreeCache,
}

impl GbmMlqmcEvaluator {
    fn new(
        spec: &GbmLocalVolMlqmcSpec<f64>,
        payoff: &MlqmcPayoff<f64>,
        cfg: &MlqmcConfig,
    ) -> Result<Self, MlqmcError> {
        let (market, prepared_payoff) = prepare_gbm(spec, payoff)?;
        let d = market.dim;
        let tree_cache = SobolTreeCache::new(market.base_steps, d, cfg);
        Ok(Self {
            market,
            payoff: prepared_payoff,
            ws: GbmWorkspace::new(d),
            tree_cache,
        })
    }
}

impl BlockEvaluator for GbmMlqmcEvaluator {
    fn eval_block(
        &mut self,
        level: usize,
        _replicate: usize,
        scramble_seed: u32,
        start_ordinal: u32,
        count: u32,
    ) -> Result<(MonteCarloMoments, f64), MlqmcError> {
        let cost_per = gbm_level_sample_steps(self.market.base_steps, level);
        let tree = self.tree_cache.get_or_build(level, scramble_seed)?;
        let mut block = MonteCarloMoments::in_path_order();
        for i in 0..count {
            let inc = tree.sample_increments_at(start_ordinal + i)?;
            let y = eval_gbm_coupled_sample(
                &self.market,
                &self.payoff,
                level,
                inc.fine_dw,
                inc.coarse_dw,
                inc.level0_dw,
                &mut self.ws,
            )
            .0;
            if !y.is_finite() {
                return Err(MlqmcError::Numerical("non-finite GBM MLQMC payoff"));
            }
            block.push(y)?;
        }
        Ok((block, cost_per * (count as f64)))
    }
}

pub(crate) fn map_gbm_payoff<A: Copy, B>(
    p: &MlqmcPayoff<A>,
    mut f: impl FnMut(A) -> B,
) -> MlqmcPayoff<B> {
    match p {
        MlqmcPayoff::EuropeanCall { strike } => MlqmcPayoff::EuropeanCall { strike: f(*strike) },
        MlqmcPayoff::EuropeanPut { strike } => MlqmcPayoff::EuropeanPut { strike: f(*strike) },
        MlqmcPayoff::BasketCall { strike } => MlqmcPayoff::BasketCall { strike: f(*strike) },
        MlqmcPayoff::BasketPut { strike } => MlqmcPayoff::BasketPut { strike: f(*strike) },
        MlqmcPayoff::MargrabeExchange => MlqmcPayoff::MargrabeExchange,
        MlqmcPayoff::ArithmeticAsianCall { strike } => {
            MlqmcPayoff::ArithmeticAsianCall { strike: f(*strike) }
        }
        MlqmcPayoff::ArithmeticAsianPut { strike } => {
            MlqmcPayoff::ArithmeticAsianPut { strike: f(*strike) }
        }
        MlqmcPayoff::BasketDigitalCall { strike, payout } => MlqmcPayoff::BasketDigitalCall {
            strike: f(*strike),
            payout: f(*payout),
        },
        MlqmcPayoff::BasketDigitalPut { strike, payout } => MlqmcPayoff::BasketDigitalPut {
            strike: f(*strike),
            payout: f(*payout),
        },
        MlqmcPayoff::WorstOfDigitalCall { strikes, payout } => MlqmcPayoff::WorstOfDigitalCall {
            strikes: strikes.iter().map(|&k| f(k)).collect(),
            payout: f(*payout),
        },
        MlqmcPayoff::WorstOfDigitalPut { strikes, payout } => MlqmcPayoff::WorstOfDigitalPut {
            strikes: strikes.iter().map(|&k| f(k)).collect(),
            payout: f(*payout),
        },
        MlqmcPayoff::DownAndOutCall { strike, barrier } => MlqmcPayoff::DownAndOutCall {
            strike: f(*strike),
            barrier: f(*barrier),
        },
        MlqmcPayoff::UpAndOutCall { strike, barrier } => MlqmcPayoff::UpAndOutCall {
            strike: f(*strike),
            barrier: f(*barrier),
        },
        MlqmcPayoff::DownAndOutPut { strike, barrier } => MlqmcPayoff::DownAndOutPut {
            strike: f(*strike),
            barrier: f(*barrier),
        },
        MlqmcPayoff::UpAndOutPut { strike, barrier } => MlqmcPayoff::UpAndOutPut {
            strike: f(*strike),
            barrier: f(*barrier),
        },
        MlqmcPayoff::OutsideBarrierCall {
            strike,
            barrier,
            is_down,
        } => MlqmcPayoff::OutsideBarrierCall {
            strike: f(*strike),
            barrier: f(*barrier),
            is_down: *is_down,
        },
        MlqmcPayoff::TwoAssetContinuousBarrier {
            barriers,
            is_down,
            payoff,
        } => MlqmcPayoff::TwoAssetContinuousBarrier {
            barriers: [f(barriers[0]), f(barriers[1])],
            is_down: *is_down,
            payoff: match payoff {
                TwoAssetBarrierPayoff::NoTouchDigital { payout } => {
                    TwoAssetBarrierPayoff::NoTouchDigital { payout: f(*payout) }
                }
                TwoAssetBarrierPayoff::Asset0Call { strike } => {
                    TwoAssetBarrierPayoff::Asset0Call { strike: f(*strike) }
                }
                TwoAssetBarrierPayoff::BasketCall { strike } => {
                    TwoAssetBarrierPayoff::BasketCall { strike: f(*strike) }
                }
                TwoAssetBarrierPayoff::WorstOfCall { strike } => {
                    TwoAssetBarrierPayoff::WorstOfCall { strike: f(*strike) }
                }
            },
        },
    }
}

/// Adaptive Giles–Waterhouse MLQMC pricing for multi-asset correlated GBM /
/// local-volatility baskets, Asians, digitals, and 1D/2D continuous barriers.
pub fn try_price_gbm_mlqmc(
    spec: &GbmLocalVolMlqmcSpec<f64>,
    payoff: &MlqmcPayoff<f64>,
    cfg: &MlqmcConfig,
) -> Result<MlqmcReport, MlqmcError> {
    cfg.validate()?;
    let mut eval = GbmMlqmcEvaluator::new(spec, payoff, cfg)?;
    MlqmcConfig::check_hierarchy(
        eval.market.dim,
        spec.base_steps,
        cfg.initial_max_level.clamp(1, cfg.max_level),
    )?;
    adaptive_blocks(cfg, &mut eval)
}

/// Generic `<T: Real>` fixed-allocation MLQMC pricer for multi-asset correlated
/// GBM / local-volatility products, supporting `f64`, `Dual`, `Dual2`, and
/// `TapeVar` (including differentiable Cholesky correlations and Cross-Gammas)
/// with automatic [`TapeScope::rollback_on_err`].
pub fn try_price_gbm_mlqmc_real<T: Real>(
    spec: &GbmLocalVolMlqmcSpec<T>,
    payoff: &MlqmcPayoff<T>,
    alloc: &MlqmcFixedAllocation,
) -> Result<T, MlqmcError> {
    TapeScope::rollback_on_err(|| {
        alloc.validate()?;
        let (market, prepared_payoff) = prepare_gbm(spec, payoff)?;
        let d = market.dim;
        let mut ws = GbmWorkspace::<RealScalar<T>>::new(d);
        let params = SobolLevelParams::from_alloc(market.base_steps, d, alloc);
        super::fixed_price(alloc, params, |level, inc| {
            Ok(eval_gbm_coupled_sample(
                &market,
                &prepared_payoff,
                level,
                inc.fine_dw,
                inc.coarse_dw,
                inc.level0_dw,
                &mut ws,
            )
            .0)
        })
    })
}

/// Estimate multilevel convergence rates (`alpha`, `beta`, `gamma`) across
/// `0..=max_level` with fixed `log2_points` per replicate.
pub fn try_estimate_gbm_mlqmc_rates(
    spec: &GbmLocalVolMlqmcSpec<f64>,
    payoff: &MlqmcPayoff<f64>,
    max_level: usize,
    log2_points: u32,
    cfg: &MlqmcConfig,
) -> Result<MlqmcRateReport, MlqmcError> {
    cfg.validate()?;
    if max_level == 0 || max_level > super::MLQMC_MAX_LEVEL_CAP {
        return Err(MlqmcError::InvalidInput("max_level must be in 1..=14"));
    }
    if log2_points == 0 || log2_points > super::MLQMC_MAX_LOG2_POINTS {
        return Err(MlqmcError::InvalidInput("log2_points must be in 1..=24"));
    }
    let (market, prepared_payoff) = prepare_gbm(spec, payoff)?;
    let d = market.dim;
    MlqmcConfig::check_hierarchy(d, spec.base_steps, max_level)?;
    let n_points = 1_u32 << log2_points;
    let mut ws = GbmWorkspace::<RealScalar<f64>>::new(d);
    let mut stats = Vec::with_capacity(max_level + 1);
    let mut beta_pts = Vec::with_capacity(max_level);

    let level_params = SobolLevelParams::from_cfg(market.base_steps, d, cfg);
    for level in 0..=max_level {
        let mut replicates = Vec::with_capacity(cfg.replicates);
        let mut paths = MonteCarloMoments::default();
        for_each_replicate_tree(level, level_params, |tree| {
            let mut net = MonteCarloMoments::in_path_order();
            for ordinal in 0..n_points {
                let inc = tree.sample_increments_at(ordinal)?;
                let y = eval_gbm_coupled_sample(
                    &market,
                    &prepared_payoff,
                    level,
                    inc.fine_dw,
                    inc.coarse_dw,
                    inc.level0_dw,
                    &mut ws,
                )
                .0;
                paths.push(y).map_err(|_| {
                    MlqmcError::Numerical("non-finite GBM MLQMC payoff in rate estimation")
                })?;
                net.push(y)?;
            }
            replicates.push(super::Net::new(net)?);
            Ok(())
        })?;
        let (mean, sampling) = super::rqmc_mean_and_variance(replicates.iter())?;
        // Path dispersion determines beta. Sampling error still comes
        // from the independent randomized replicates above.
        let (_, path_se) = paths
            .estimate()
            .map_err(|_| MlqmcError::Numerical("non-finite GBM MLQMC path dispersion"))?;
        let sample_sd = path_se * (paths.count() as f64).sqrt();
        let sample_variance = sample_sd * sample_sd;
        if level > 0 && sample_sd > 0. {
            beta_pts.push((level as f64, 2. * sample_sd.log2()));
        }
        let cost_per_sample = gbm_level_sample_steps(market.base_steps, level);
        if !mean.is_finite()
            || !sampling.variance.is_finite()
            || !sample_variance.is_finite()
            || !cost_per_sample.is_finite()
        {
            return Err(MlqmcError::Numerical(
                "non-finite level statistics in GBM MLQMC rate estimation",
            ));
        }
        stats.push(MlqmcLevelRateStats {
            level,
            log2_points,
            points_per_replicate: n_points as usize,
            mean,
            rqmc_variance: sampling.variance,
            standard_error: sampling.standard_error,
            sample_variance,
            cost_per_sample,
        });
    }

    let alpha_pts: Vec<(f64, f64)> = stats[1..]
        .iter()
        .filter(|s| s.mean.abs() > 0.0)
        .map(|s| (s.level as f64, s.mean.abs().log2()))
        .collect();
    let gamma_pts: Vec<(f64, f64)> = stats[1..]
        .iter()
        .map(|s| (s.level as f64, s.cost_per_sample.log2()))
        .collect();

    let slope = |pairs: &[(f64, f64)]| {
        if pairs.len() < 2 {
            Ok(f64::NAN)
        } else {
            super::ols_slope(pairs).ok_or(MlqmcError::Numerical(
                "non-finite convergence rate in GBM MLQMC rate estimation",
            ))
        }
    };
    Ok(MlqmcRateReport {
        levels: stats,
        alpha: -slope(&alpha_pts)?,
        beta: -slope(&beta_pts)?,
        gamma: slope(&gamma_pts)?,
    })
}

/// Measure the empirical RQMC variance decay rate
/// $-\Delta \log_2 \hat V_\ell^{\mathrm{RQMC}} / \Delta m$ of a multi-asset
/// GBM / local-volatility MLQMC level across `min_log2_points..=max_log2_points`.
#[allow(clippy::too_many_arguments)]
pub fn try_estimate_gbm_rqmc_variance_rate(
    spec: &GbmLocalVolMlqmcSpec<f64>,
    payoff: &MlqmcPayoff<f64>,
    level: usize,
    min_log2_points: u32,
    max_log2_points: u32,
    cfg: &MlqmcConfig,
) -> Result<super::MlqmcVarianceRateReport, MlqmcError> {
    cfg.validate()?;
    let mut eval = GbmMlqmcEvaluator::new(spec, payoff, cfg)?;
    super::allocator::estimate_block_variance_rate(
        level,
        min_log2_points,
        max_log2_points,
        cfg.clone(),
        &mut eval,
    )
}
