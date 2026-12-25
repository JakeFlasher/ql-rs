//! Multi-asset correlated GBM & smooth local-volatility MLQMC stepper with
//! Giles–Szpruch (2014) antithetic fine-pair Milstein coupling, conditional
//! Gaussian pre-integration (Koksma–Hlawka smoothing), and intra-step
//! Brownian-bridge survival for 1D and 2-asset continuous knock-out barriers.

use super::allocator::{MlqmcLevelEvaluator, adaptive_mlqmc};
use super::bridge::{
    HierarchicalSobolStream, HierarchicalSobolTree, derive_mlqmc_scramble_seed,
    shared_sobol_directions,
};
use super::{
    MlqmcConfig, MlqmcError, MlqmcFixedAllocation, MlqmcReport, MlqmcScalar, RealScalar,
    any_active_lane_le,
};
use ql_ad::{Real, TapeScope};
use std::sync::Arc;

const CHOLESKY_PIVOT_TOL: f64 = 1e-12;
const CORR_SYMMETRY_TOL: f64 = 1e-12;
const SPOT_FLOOR: f64 = 1e-12;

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
    pub sample_variance: f64,
    pub cost_per_sample: f64,
}

/// OLS-estimated MLQMC convergence rates ($\alpha$ weak, $\beta$ strong variance,
/// $\gamma$ cost) across levels.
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
    pub(crate) u_margrabe: Vec<S>,
    pub(crate) rate: S,
    pub(crate) maturity: S,
    pub(crate) sqrt_maturity: S,
    pub(crate) df: S,
    pub(crate) scheme: MlqmcGbmScheme,
    pub(crate) local_vol: MlqmcLocalVol,
    pub(crate) pre_integrate: bool,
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

    // Validate symmetry, unit diagonal, finiteness, and differentiable SPD Cholesky.
    for i in 0..d {
        let diag_v = corr[i * d + i];
        if !diag_v.all_lanes_finite(valid_lanes)
            || (diag_v.primal_lanes()[0] - 1.0).abs() > CORR_SYMMETRY_TOL
        {
            return Err(MlqmcError::InvalidCorrelation(
                "correlation diagonal must equal 1",
            ));
        }
        for j in 0..i {
            let a = corr[i * d + j];
            let b = corr[j * d + i];
            if !a.all_lanes_finite(valid_lanes)
                || !b.all_lanes_finite(valid_lanes)
                || (a.primal_lanes()[0] - b.primal_lanes()[0]).abs() > CORR_SYMMETRY_TOL
            {
                return Err(MlqmcError::InvalidCorrelation(
                    "correlation matrix must be finite and symmetric",
                ));
            }
        }
    }

    let mut chol_l = vec![S::zero(); d * d];
    for i in 0..d {
        for j in 0..i {
            let mut sum = (corr[i * d + j] + corr[j * d + i]).mul_f64(0.5);
            for k in 0..j {
                sum -= chol_l[i * d + k] * chol_l[j * d + k];
            }
            chol_l[i * d + j] = sum / chol_l[j * d + j];
        }
        let mut diag = corr[i * d + i];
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

    // For d == 2, precompute unit direction along sigma_0 * L_0 - sigma_1 * L_1 for Margrabe.
    // Normalize by `vols[0] + vols[1]` first so `gn >= 0.5 * chol_l[3] > 0` for all positive vols.
    let u_margrabe = if d == 2 {
        let vol_sum = vols[0] + vols[1];
        let v0 = vols[0] / vol_sum;
        let v1 = vols[1] / vol_sum;
        let g0 = v0 * chol_l[0] - v1 * chol_l[2];
        let g1 = -v1 * chol_l[3];
        let gn = (g0 * g0 + g1 * g1).sqrt();
        vec![g0 / gn, g1 / gn]
    } else {
        Vec::new()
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
        corr,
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
    })
}

pub(crate) fn prepare_payoff_generic<S: MlqmcScalar>(
    market: &PreparedGbmMarket<S>,
    payoff: &MlqmcPayoff<S>,
    valid_lanes: usize,
) -> Result<PreparedPayoff<S>, MlqmcError> {
    let d = market.dim;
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
        MlqmcPayoff::EuropeanCall { strike } => {
            if d != 1 {
                return Err(MlqmcError::DimensionMismatch {
                    expected: 1,
                    actual: d,
                    context: "EuropeanCall asset count",
                });
            }
            check_pos(*strike, "strike must be finite and strictly positive")?;
            Ok(PreparedPayoff::European {
                strike: *strike,
                is_call: true,
            })
        }
        MlqmcPayoff::EuropeanPut { strike } => {
            if d != 1 {
                return Err(MlqmcError::DimensionMismatch {
                    expected: 1,
                    actual: d,
                    context: "EuropeanPut asset count",
                });
            }
            check_pos(*strike, "strike must be finite and strictly positive")?;
            Ok(PreparedPayoff::European {
                strike: *strike,
                is_call: false,
            })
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
        MlqmcPayoff::WorstOfDigitalCall { strikes, payout } => {
            if strikes.len() != d {
                return Err(MlqmcError::DimensionMismatch {
                    expected: d,
                    actual: strikes.len(),
                    context: "WorstOfDigitalCall strikes",
                });
            }
            check_nonneg(*payout, "payout must be finite and non-negative")?;
            let mut log_strikes = Vec::with_capacity(d);
            for &k in strikes {
                check_pos(k, "each worst-of strike must be finite and positive")?;
                log_strikes.push(k.ln());
            }
            Ok(PreparedPayoff::WorstOfDigital {
                log_strikes,
                payout: *payout,
                is_call: true,
            })
        }
        MlqmcPayoff::WorstOfDigitalPut { strikes, payout } => {
            if strikes.len() != d {
                return Err(MlqmcError::DimensionMismatch {
                    expected: d,
                    actual: strikes.len(),
                    context: "WorstOfDigitalPut strikes",
                });
            }
            check_nonneg(*payout, "payout must be finite and non-negative")?;
            let mut log_strikes = Vec::with_capacity(d);
            for &k in strikes {
                check_pos(k, "each worst-of strike must be finite and positive")?;
                log_strikes.push(k.ln());
            }
            Ok(PreparedPayoff::WorstOfDigital {
                log_strikes,
                payout: *payout,
                is_call: false,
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
                log_barrier: barrier.ln(),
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
                log_barrier: barrier.ln(),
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
                log_barriers: [barriers[0].ln(), barriers[1].ln()],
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
fn eval_local_vols<S: MlqmcScalar>(
    market: &PreparedGbmMarket<S>,
    spots: &[S],
    log_spots: &[S],
    sigmas: &mut [S],
    dsigmas_dlog: &mut [S],
    basket_deriv_shares: &mut [S],
) {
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
                let y = (log_spots[i] - market.log_spots[i]).tanh();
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

#[allow(clippy::too_many_arguments)]
fn apply_milstein_update<S: MlqmcScalar>(
    market: &PreparedGbmMarket<S>,
    spots: &mut [S],
    log_spots: &mut [S],
    sigmas: &[S],
    dsigmas: &[S],
    basket_deriv_shares: &[S],
    corr_dw: &[S],
    h: S,
) {
    let d = market.dim;
    let has_cross = matches!(
        market.local_vol,
        MlqmcLocalVol::ParametricSmile {
            basket_coupling,
            ..
        } if basket_coupling != 0.0 && d > 1
    );
    match market.scheme {
        MlqmcGbmScheme::AntitheticLogMilstein => {
            for i in 0..d {
                let sig = sigmas[i];
                let dw = corr_dw[i];
                let drift = (market.rate - market.divs[i] - (sig * sig).mul_f64(0.5)) * h;
                let mut milstein = (sig * dsigmas[i] * (dw * dw - h)).mul_f64(0.5);
                if has_cross {
                    // Giles–Szpruch (2014) symmetric off-diagonal Milstein correction.
                    let mut cross = S::zero();
                    for j in 0..d {
                        if j != i {
                            let dsig_i_dx_j = market.vols[i] * basket_deriv_shares[j];
                            let sym_iter = dw * corr_dw[j] - market.corr[i * d + j] * h;
                            cross += sigmas[j] * dsig_i_dx_j * sym_iter;
                        }
                    }
                    milstein += cross.mul_f64(0.5);
                }
                let x_next = log_spots[i] + drift + sig * dw + milstein;
                log_spots[i] = x_next;
                spots[i] = x_next.exp();
            }
        }
        MlqmcGbmScheme::AntitheticMilstein => {
            let floor = S::from_f64(SPOT_FLOOR);
            for i in 0..d {
                let sig = sigmas[i];
                let dw = corr_dw[i];
                let mu = market.rate - market.divs[i];
                let mut milstein = (sig * (sig + dsigmas[i]) * (dw * dw - h)).mul_f64(0.5);
                if has_cross {
                    let mut cross = S::zero();
                    for j in 0..d {
                        if j != i {
                            let dsig_i_dx_j = market.vols[i] * basket_deriv_shares[j];
                            let sym_iter = dw * corr_dw[j] - market.corr[i * d + j] * h;
                            cross += sigmas[j] * dsig_i_dx_j * sym_iter;
                        }
                    }
                    milstein += cross.mul_f64(0.5);
                }
                let factor = S::one() + mu * h + sig * dw + milstein;
                let s_next = (spots[i] * factor).max_val(floor);
                spots[i] = s_next;
                log_spots[i] = s_next.ln();
            }
        }
    }
}

/// Advance `(spots, log_spots)` by one step of size `h` driven by uncorrelated
/// unit-maturity increments `unit_dw_step` (scaled internally by `sqrt_maturity`),
/// returning the step local volatilities used in `step_sigmas`.
#[allow(clippy::too_many_arguments)]
fn step_gbm_state<S: MlqmcScalar>(
    market: &PreparedGbmMarket<S>,
    spots: &mut [S],
    log_spots: &mut [S],
    unit_dw_step: &[S::Shock],
    h: S,
    sigmas: &mut [S],
    dsigmas: &mut [S],
    basket_deriv_shares: &mut [S],
    corr_dw: &mut [S],
) {
    let d = market.dim;
    eval_local_vols(
        market,
        spots,
        log_spots,
        sigmas,
        dsigmas,
        basket_deriv_shares,
    );

    for i in 0..d {
        let mut cw = S::zero();
        for j in 0..=i {
            cw += (market.chol_l[i * d + j] * market.sqrt_maturity).mul_shock(unit_dw_step[j]);
        }
        corr_dw[i] = cw;
    }

    apply_milstein_update(
        market,
        spots,
        log_spots,
        sigmas,
        dsigmas,
        basket_deriv_shares,
        corr_dw,
        h,
    );
}

// ---------------------------------------------------------------------------
// Multi-asset conditional Gaussian pre-integration (Koksma–Hlawka smoothing)
// ---------------------------------------------------------------------------

/// Advance `(spots, log_spots)` by one step of size `h` driven by uncorrelated
/// unit-maturity increments `unit_dw_step` already lifted into `S`.
#[allow(clippy::too_many_arguments)]
fn step_gbm_state_scalar<S: MlqmcScalar>(
    market: &PreparedGbmMarket<S>,
    spots: &mut [S],
    log_spots: &mut [S],
    unit_dw_step: &[S],
    h: S,
    sigmas: &mut [S],
    dsigmas: &mut [S],
    basket_deriv_shares: &mut [S],
    corr_dw: &mut [S],
) {
    let d = market.dim;
    eval_local_vols(
        market,
        spots,
        log_spots,
        sigmas,
        dsigmas,
        basket_deriv_shares,
    );

    for i in 0..d {
        let mut cw = S::zero();
        for j in 0..=i {
            cw += market.chol_l[i * d + j] * market.sqrt_maturity * unit_dw_step[j];
        }
        corr_dw[i] = cw;
    }

    apply_milstein_update(
        market,
        spots,
        log_spots,
        sigmas,
        dsigmas,
        basket_deriv_shares,
        corr_dw,
        h,
    );
}

/// Compute `A_i` and `c_i` for the exact conditional decomposition along unit
/// vector `u` over an interval of length `h` driven by uncorrelated unit-maturity
/// increments `unit_dw_interval` (variance `h_unit`), already lifted into `S`.
#[allow(clippy::too_many_arguments)]
fn conditional_gaussian_decomp_scalar<S: MlqmcScalar>(
    market: &PreparedGbmMarket<S>,
    log_spots_pre: &[S],
    sigmas_pre: &[S],
    unit_dw_interval: &[S],
    h: S,
    h_unit: f64,
    u: &[S],
    lu_override: Option<S>,
    a_out: &mut [S],
    c_out: &mut [S],
) {
    let d = market.dim;
    let inv_sqrt_h_unit = h_unit.sqrt().recip();
    let sqrt_h = h.sqrt();

    let mut zeta_proj = S::zero();
    for f in 0..d {
        zeta_proj += (u[f] * unit_dw_interval[f]).mul_f64(inv_sqrt_h_unit);
    }

    for i in 0..d {
        let mut l_z_perp = S::zero();
        let mut lu_i = S::zero();
        for j in 0..=i {
            let zj = unit_dw_interval[j].mul_f64(inv_sqrt_h_unit);
            let z_perp_j = zj - zeta_proj * u[j];
            l_z_perp += market.chol_l[i * d + j] * z_perp_j;
            if lu_override.is_none() {
                lu_i += market.chol_l[i * d + j] * u[j];
            }
        }
        let lu = lu_override.unwrap_or(lu_i);
        let sig = sigmas_pre[i];
        let drift = (market.rate - market.divs[i] - (sig * sig).mul_f64(0.5)) * h;
        a_out[i] = log_spots_pre[i] + drift + sig * sqrt_h * l_z_perp;
        c_out[i] = sig * sqrt_h * lu;
    }
}

/// Compute `A_i` and `c_i` for the exact conditional decomposition along unit
/// vector `u` over an interval of length `h` driven by uncorrelated unit-maturity
/// increments `unit_dw_interval` (variance `h_unit`).
#[allow(clippy::too_many_arguments)]
fn conditional_gaussian_decomp<S: MlqmcScalar>(
    market: &PreparedGbmMarket<S>,
    log_spots_pre: &[S],
    sigmas_pre: &[S],
    unit_dw_interval: &[S::Shock],
    h: S,
    h_unit: f64,
    u: &[S],
    lu_override: Option<S>,
    a_out: &mut [S],
    c_out: &mut [S],
) {
    let d = market.dim;
    let inv_sqrt_h_unit = h_unit.sqrt().recip();
    let sqrt_h = h.sqrt();

    // Standard normal vector Z = unit_dw_interval / sqrt(h_unit).
    let mut zeta_proj = S::zero();
    for f in 0..d {
        zeta_proj += u[f].mul_shock(unit_dw_interval[f]).mul_f64(inv_sqrt_h_unit);
    }

    for i in 0..d {
        let mut l_z_perp = S::zero();
        let mut lu_i = S::zero();
        for j in 0..=i {
            let zj = S::from_shock(unit_dw_interval[j]).mul_f64(inv_sqrt_h_unit);
            let z_perp_j = zj - zeta_proj * u[j];
            l_z_perp += market.chol_l[i * d + j] * z_perp_j;
            if lu_override.is_none() {
                lu_i += market.chol_l[i * d + j] * u[j];
            }
        }
        let lu = lu_override.unwrap_or(lu_i);
        let sig = sigmas_pre[i];
        let drift = (market.rate - market.divs[i] - (sig * sig).mul_f64(0.5)) * h;
        a_out[i] = log_spots_pre[i] + drift + sig * sqrt_h * l_z_perp;
        c_out[i] = sig * sqrt_h * lu;
    }
}

/// Solve `ln(sum_i exp(log_w_i + a_i + c_i * zeta)) = log_k` via log-sum-exp
/// Newton in `f64` per SIMD lane followed by exact IFT Newton lift in `S`
/// (`1` step for first-order scalars, `2` steps when `S::needs_second_order()`).
fn solve_basket_zeta_star<S: MlqmcScalar>(log_w: &[S], a: &[S], c: &[S], log_k: S) -> S {
    let d = a.len();
    if d == 1 {
        return (log_k - log_w[0] - a[0]) / c[0];
    }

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

/// Exact intra-step 1D Brownian-bridge survival probability on `[t_k, t_{k+1}]`.
#[inline]
fn bridge_survival_1d<S: MlqmcScalar>(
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
    let alive = d_prev.select_ge_zero(d_next.select_ge_zero(one, zero), zero);
    let dp = d_prev.max_val(zero);
    let dn = d_next.max_val(zero);
    let expo = -(dp * dn).mul_f64(2.0) / step_var;
    alive * (-expo.exp_m1())
}

// ---------------------------------------------------------------------------
// Single-path evaluation (supporting fine (+), fine (-), and coarse grids)
// ---------------------------------------------------------------------------

pub(crate) struct GbmWorkspace<S: MlqmcScalar> {
    spots: Vec<S>,
    log_spots: Vec<S>,
    prev_log_spots: Vec<S>,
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
    pub(crate) fn new(d: usize) -> Self {
        Self {
            spots: vec![S::zero(); d],
            log_spots: vec![S::zero(); d],
            prev_log_spots: vec![S::zero(); d],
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
    ws.log_spots.copy_from_slice(&market.log_spots);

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
            let (h_pre, h_pre_unit, use_reflected_pre) = if use_macro {
                let steps_per_macro = n_steps / m0;
                let ev = (m0 - 1) * steps_per_macro;
                for k in 0..ev {
                    let idx = step_idx(k);
                    step_gbm_state(
                        market,
                        &mut ws.spots,
                        &mut ws.log_spots,
                        &unit_dw[idx * d..(idx + 1) * d],
                        h,
                        &mut ws.sigmas,
                        &mut ws.dsigmas,
                        &mut ws.basket_deriv_shares,
                        &mut ws.corr_dw,
                    );
                }
                (market.maturity.div_f64(m0 as f64), 1.0 / (m0 as f64), false)
            } else if swap_pairs && n_steps >= 2 {
                // Evolve all complete coarse pairs prior to the final coarse pair [T - 2h, T].
                for k in 0..(n_steps - 2) {
                    let idx = k ^ 1;
                    step_gbm_state(
                        market,
                        &mut ws.spots,
                        &mut ws.log_spots,
                        &unit_dw[idx * d..(idx + 1) * d],
                        h,
                        &mut ws.sigmas,
                        &mut ws.dsigmas,
                        &mut ws.basket_deriv_shares,
                        &mut ws.corr_dw,
                    );
                }
                let u_dir = if matches!(payoff, PreparedPayoff::MargrabeExchange) {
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
                step_gbm_state_scalar(
                    market,
                    &mut ws.spots,
                    &mut ws.log_spots,
                    &ws.antithetic_step_dw,
                    h,
                    &mut ws.sigmas,
                    &mut ws.dsigmas,
                    &mut ws.basket_deriv_shares,
                    &mut ws.corr_dw,
                );
                (h, h_unit, true)
            } else {
                for k in 0..(n_steps - 1) {
                    step_gbm_state(
                        market,
                        &mut ws.spots,
                        &mut ws.log_spots,
                        &unit_dw[k * d..(k + 1) * d],
                        h,
                        &mut ws.sigmas,
                        &mut ws.dsigmas,
                        &mut ws.basket_deriv_shares,
                        &mut ws.corr_dw,
                    );
                }
                (h, h_unit, false)
            };

            let pre_dw_slice = if use_macro {
                &level0_unit_dw[(m0 - 1) * d..m0 * d]
            } else {
                &unit_dw[(n_steps - 1) * d..n_steps * d]
            };

            eval_local_vols(
                market,
                &ws.spots,
                &ws.log_spots,
                &mut ws.sigmas,
                &mut ws.dsigmas,
                &mut ws.basket_deriv_shares,
            );

            let (u_dir, lu_override, margrabe_u_local);
            if matches!(payoff, PreparedPayoff::MargrabeExchange)
                && market.local_vol != MlqmcLocalVol::Constant
            {
                let sig_sum = ws.sigmas[0] + ws.sigmas[1];
                let s0 = ws.sigmas[0] / sig_sum;
                let s1 = ws.sigmas[1] / sig_sum;
                let g0 = s0 * market.chol_l[0] - s1 * market.chol_l[2];
                let g1 = -s1 * market.chol_l[3];
                let gn = (g0 * g0 + g1 * g1).sqrt();
                margrabe_u_local = [g0 / gn, g1 / gn];
                u_dir = &margrabe_u_local[..];
                lu_override = None;
            } else if matches!(payoff, PreparedPayoff::MargrabeExchange) {
                margrabe_u_local = [S::zero(); 2];
                u_dir = &market.u_margrabe[..];
                lu_override = None;
            } else {
                margrabe_u_local = [S::zero(); 2];
                u_dir = &market.u_pos[..];
                lu_override = Some(market.alpha_pos);
            }
            let _ = margrabe_u_local;
            if use_reflected_pre {
                conditional_gaussian_decomp_scalar(
                    market,
                    &ws.log_spots,
                    &ws.sigmas,
                    &ws.antithetic_pre_dw,
                    h_pre,
                    h_pre_unit,
                    u_dir,
                    lu_override,
                    &mut ws.a_cond,
                    &mut ws.c_cond,
                );
            } else {
                conditional_gaussian_decomp(
                    market,
                    &ws.log_spots,
                    &ws.sigmas,
                    pre_dw_slice,
                    h_pre,
                    h_pre_unit,
                    u_dir,
                    lu_override,
                    &mut ws.a_cond,
                    &mut ws.c_cond,
                );
            }

            let undiscounted = match payoff {
                PreparedPayoff::European { strike, is_call } => eval_preintegrated_basket(
                    &[S::one()],
                    &[S::zero()],
                    &ws.a_cond,
                    &ws.c_cond,
                    *strike,
                    strike.ln(),
                    *is_call,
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
                PreparedPayoff::MargrabeExchange => {
                    let dc = ws.c_cond[0] - ws.c_cond[1];
                    let f0 = market.weights[0]
                        * (ws.a_cond[0] + (ws.c_cond[0] * ws.c_cond[0]).mul_f64(0.5)).exp();
                    let f1 = market.weights[1]
                        * (ws.a_cond[1] + (ws.c_cond[1] * ws.c_cond[1]).mul_f64(0.5)).exp();
                    let dc_safe = dc.max_val(S::from_f64(1e-24));
                    let zeta = (market.log_weights[1] + ws.a_cond[1]
                        - market.log_weights[0]
                        - ws.a_cond[0])
                        / dc_safe;
                    let bs = f0 * (ws.c_cond[0] - zeta).norm_cdf()
                        - f1 * (ws.c_cond[1] - zeta).norm_cdf();
                    let det = (f0 - f1).max_val(S::zero());
                    (dc - S::from_f64(1e-20)).select_ge_zero(bs, det)
                }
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
                } => {
                    let mut zeta_max = (log_strikes[0] - ws.a_cond[0]) / ws.c_cond[0];
                    for i in 1..d {
                        let zi = (log_strikes[i] - ws.a_cond[i]) / ws.c_cond[i];
                        zeta_max = zeta_max.max_val(zi);
                    }
                    let prob = if *is_call {
                        (-zeta_max).norm_cdf()
                    } else {
                        zeta_max.norm_cdf()
                    };
                    *payout * prob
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
                &mut ws.spots,
                &mut ws.log_spots,
                &unit_dw[idx * d..(idx + 1) * d],
                h,
                &mut ws.sigmas,
                &mut ws.dsigmas,
                &mut ws.basket_deriv_shares,
                &mut ws.corr_dw,
            );
        }
        let zero = S::zero();
        let undiscounted = match payoff {
            PreparedPayoff::European { strike, is_call } => {
                if *is_call {
                    (ws.spots[0] - *strike).max_val(zero)
                } else {
                    (*strike - ws.spots[0]).max_val(zero)
                }
            }
            PreparedPayoff::Basket { strike, is_call } => {
                let mut b = zero;
                for i in 0..d {
                    b += market.weights[i] * ws.spots[i];
                }
                if *is_call {
                    (b - *strike).max_val(zero)
                } else {
                    (*strike - b).max_val(zero)
                }
            }
            PreparedPayoff::MargrabeExchange => {
                (market.weights[0] * ws.spots[0] - market.weights[1] * ws.spots[1]).max_val(zero)
            }
            PreparedPayoff::BasketDigital {
                strike,
                payout,
                is_call,
                ..
            } => {
                let mut b = zero;
                for i in 0..d {
                    b += market.weights[i] * ws.spots[i];
                }
                let diff = if *is_call { b - *strike } else { *strike - b };
                diff.select_ge_zero(*payout, zero)
            }
            PreparedPayoff::WorstOfDigital {
                log_strikes,
                payout,
                is_call,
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
        let mut b_past = market.initial_basket.mul_f64(0.5 * inv_n);
        let evolve_steps = if market.pre_integrate {
            n_steps - 1
        } else {
            n_steps
        };
        for k in 0..evolve_steps {
            let idx = step_idx(k);
            step_gbm_state(
                market,
                &mut ws.spots,
                &mut ws.log_spots,
                &unit_dw[idx * d..(idx + 1) * d],
                h,
                &mut ws.sigmas,
                &mut ws.dsigmas,
                &mut ws.basket_deriv_shares,
                &mut ws.corr_dw,
            );
            let mut b_k = S::zero();
            for i in 0..d {
                b_k += market.weights[i] * ws.spots[i];
            }
            let trap_w = if !market.pre_integrate && k + 1 == n_steps {
                0.5 * inv_n
            } else {
                inv_n
            };
            b_past += b_k.mul_f64(trap_w);
        }
        if !market.pre_integrate {
            let raw = if *is_call {
                b_past - *strike
            } else {
                *strike - b_past
            };
            return market.df * raw.max_val(S::zero());
        }
        // Analytically pre-integrate the final step [T - h, T] of the arithmetic average.
        eval_local_vols(
            market,
            &ws.spots,
            &ws.log_spots,
            &mut ws.sigmas,
            &mut ws.dsigmas,
            &mut ws.basket_deriv_shares,
        );
        let last_idx = step_idx(n_steps - 1);
        conditional_gaussian_decomp(
            market,
            &ws.log_spots,
            &ws.sigmas,
            &unit_dw[last_idx * d..(last_idx + 1) * d],
            h,
            h_unit,
            &market.u_pos,
            Some(market.alpha_pos),
            &mut ws.a_cond,
            &mut ws.c_cond,
        );
        let alpha_term = 0.5 * inv_n;
        let ln_alpha_term = alpha_term.ln();
        let mut expected_term = S::zero();
        for i in 0..d {
            ws.term_weights[i] = market.weights[i].mul_f64(alpha_term);
            ws.term_log_weights[i] = market.log_weights[i].add_f64(ln_alpha_term);
            expected_term += ws.term_weights[i]
                * (ws.a_cond[i] + (ws.c_cond[i] * ws.c_cond[i]).mul_f64(0.5)).exp();
        }
        let k_eff = *strike - b_past;
        let eps_k = S::from_f64(1e-12);
        let k_eff_pos = k_eff.max_val(eps_k);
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
        let undiscounted = (k_eff - eps_k).select_ge_zero(basket_val, itm_val);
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
                ws.prev_log_spots[0] = ws.log_spots[0];
                step_gbm_state(
                    market,
                    &mut ws.spots,
                    &mut ws.log_spots,
                    &unit_dw[idx * d..(idx + 1) * d],
                    h,
                    &mut ws.sigmas,
                    &mut ws.dsigmas,
                    &mut ws.basket_deriv_shares,
                    &mut ws.corr_dw,
                );
                let step_var = ws.sigmas[0] * ws.sigmas[0] * h;
                survival *= bridge_survival_1d(
                    ws.prev_log_spots[0],
                    ws.log_spots[0],
                    *log_barrier,
                    step_var,
                    *is_down,
                );
            }
            let raw = if *is_call {
                ws.spots[0] - *strike
            } else {
                *strike - ws.spots[0]
            };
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
                ws.prev_log_spots[1] = ws.log_spots[1];
                step_gbm_state(
                    market,
                    &mut ws.spots,
                    &mut ws.log_spots,
                    &unit_dw[idx * d..(idx + 1) * d],
                    h,
                    &mut ws.sigmas,
                    &mut ws.dsigmas,
                    &mut ws.basket_deriv_shares,
                    &mut ws.corr_dw,
                );
                let step_var = ws.sigmas[1] * ws.sigmas[1] * h;
                survival *= bridge_survival_1d(
                    ws.prev_log_spots[1],
                    ws.log_spots[1],
                    *log_barrier,
                    step_var,
                    *is_down,
                );
            }
            market.df * survival * (ws.spots[0] - *strike).max_val(S::zero())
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
                ws.prev_log_spots[0] = ws.log_spots[0];
                ws.prev_log_spots[1] = ws.log_spots[1];
                step_gbm_state(
                    market,
                    &mut ws.spots,
                    &mut ws.log_spots,
                    &unit_dw[idx * d..(idx + 1) * d],
                    h,
                    &mut ws.sigmas,
                    &mut ws.dsigmas,
                    &mut ws.basket_deriv_shares,
                    &mut ws.corr_dw,
                );
                let sv0 = ws.sigmas[0] * ws.sigmas[0] * h;
                let sv1 = ws.sigmas[1] * ws.sigmas[1] * h;
                let p0 = bridge_survival_1d(
                    ws.prev_log_spots[0],
                    ws.log_spots[0],
                    log_barriers[0],
                    sv0,
                    is_down[0],
                );
                let p1 = bridge_survival_1d(
                    ws.prev_log_spots[1],
                    ws.log_spots[1],
                    log_barriers[1],
                    sv1,
                    is_down[1],
                );
                survival *= p0 * p1;
            }
            let term = match sub {
                TwoAssetBarrierPayoff::NoTouchDigital { payout } => *payout,
                TwoAssetBarrierPayoff::Asset0Call { strike } => {
                    (ws.spots[0] - *strike).max_val(S::zero())
                }
                TwoAssetBarrierPayoff::BasketCall { strike } => {
                    (market.weights[0] * ws.spots[0] + market.weights[1] * ws.spots[1] - *strike)
                        .max_val(S::zero())
                }
                TwoAssetBarrierPayoff::WorstOfCall { strike } => {
                    (ws.spots[0].min_val(ws.spots[1]) - *strike).max_val(S::zero())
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
    (p_fine_pos + p_fine_neg).mul_f64(0.5) - p_coarse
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

struct GbmMlqmcEvaluator {
    market: PreparedGbmMarket<RealScalar<f64>>,
    payoff: PreparedPayoff<RealScalar<f64>>,
    cfg: MlqmcConfig,
    ws: GbmWorkspace<RealScalar<f64>>,
    directions: Vec<Option<Arc<Vec<[u32; 32]>>>>,
    trees: Vec<Vec<Option<HierarchicalSobolTree>>>,
}

impl GbmMlqmcEvaluator {
    fn new(
        spec: &GbmLocalVolMlqmcSpec<f64>,
        payoff: &MlqmcPayoff<f64>,
        cfg: &MlqmcConfig,
    ) -> Result<Self, MlqmcError> {
        let market = prepare_gbm_market_generic(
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
        let prepared_payoff = prepare_payoff_generic(&market, &payoff_s, 1)?;
        let d = market.dim;
        Ok(Self {
            market,
            payoff: prepared_payoff,
            cfg: cfg.clone(),
            ws: GbmWorkspace::new(d),
            directions: Vec::new(),
            trees: Vec::new(),
        })
    }

    fn ensure_tree(
        &mut self,
        level: usize,
        replicate: usize,
        scramble_seed: u32,
    ) -> Result<&mut HierarchicalSobolTree, MlqmcError> {
        let d = self.market.dim;
        let dim = MlqmcConfig::check_dimension(d, self.market.base_steps, level)?;
        if self.directions.len() <= level {
            self.directions.resize_with(level + 1, || None);
            self.trees.resize_with(level + 1, Vec::new);
        }
        let dirs = if let Some(existing) = &self.directions[level] {
            Some(Arc::clone(existing))
        } else {
            let built = shared_sobol_directions(
                dim,
                self.cfg.sobol_family,
                self.cfg.direction_seed,
                self.cfg.scramble_mode,
            )?;
            if let Some(arc) = &built {
                self.directions[level] = Some(Arc::clone(arc));
            }
            built
        };
        if self.trees[level].len() <= replicate {
            self.trees[level].resize_with(replicate + 1, || None);
        }
        if self.trees[level][replicate].is_none() {
            let stream = HierarchicalSobolStream::from_shared_directions(
                dim,
                dirs,
                self.cfg.sobol_family,
                self.cfg.direction_seed,
                scramble_seed,
                self.cfg.scramble_mode,
            )?;
            // Unit-maturity tree: market.sqrt_maturity scales increments inside the kernel.
            let tree =
                HierarchicalSobolTree::from_stream(self.market.base_steps, level, d, 1.0, stream)?;
            self.trees[level][replicate] = Some(tree);
        }
        Ok(self.trees[level][replicate].as_mut().unwrap())
    }
}

impl MlqmcLevelEvaluator for GbmMlqmcEvaluator {
    fn eval_range(
        &mut self,
        level: usize,
        replicate: usize,
        scramble_seed: u32,
        start_ordinal: u32,
        count: u32,
    ) -> Result<(f64, f64), MlqmcError> {
        let cost_per = gbm_level_sample_steps(self.market.base_steps, level);
        let _ = self.ensure_tree(level, replicate, scramble_seed)?;
        let tree = self.trees[level][replicate].as_mut().unwrap();
        let mut sum = 0.0;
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
            sum += y;
        }
        Ok((sum, cost_per * (count as f64)))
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
    adaptive_mlqmc(cfg, &mut eval)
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
        let market = prepare_gbm_market_generic(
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
        let prepared_payoff = prepare_payoff_generic(&market, &payoff_s, 1)?;
        let d = market.dim;
        let mut ws = GbmWorkspace::<RealScalar<T>>::new(d);
        let mut total = RealScalar(T::zero());

        for (level, &m_l) in alloc.log2_points_per_level.iter().enumerate() {
            let dim = MlqmcConfig::check_dimension(d, market.base_steps, level)?;
            let dirs = shared_sobol_directions(
                dim,
                alloc.sobol_family,
                alloc.direction_seed,
                alloc.scramble_mode,
            )?;
            let n_points = 1_u32 << m_l;
            let mut level_sum = RealScalar(T::zero());
            for r in 0..alloc.replicates {
                let scramble_seed = derive_mlqmc_scramble_seed(alloc.seed, level, r);
                let stream = HierarchicalSobolStream::from_shared_directions(
                    dim,
                    dirs.clone(),
                    alloc.sobol_family,
                    alloc.direction_seed,
                    scramble_seed,
                    alloc.scramble_mode,
                )?;
                let mut tree =
                    HierarchicalSobolTree::from_stream(market.base_steps, level, d, 1.0, stream)?;
                let mut rep_sum = RealScalar(T::zero());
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
                    );
                    if !y.all_lanes_finite(1) {
                        return Err(MlqmcError::Numerical(
                            "non-finite AD lane in GBM MLQMC evaluation",
                        ));
                    }
                    rep_sum += y;
                }
                level_sum += rep_sum.div_f64(n_points as f64);
            }
            total += level_sum.div_f64(alloc.replicates as f64);
        }

        if !total.all_lanes_finite(1) {
            return Err(MlqmcError::Numerical(
                "non-finite AD output in GBM MLQMC pricer",
            ));
        }
        Ok(total.0)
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
    let market = prepare_gbm_market_generic(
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
    let prepared_payoff = prepare_payoff_generic(&market, &payoff_s, 1)?;
    let d = market.dim;
    let n_points = 1_u32 << log2_points;
    let mut ws = GbmWorkspace::<RealScalar<f64>>::new(d);
    let mut stats = Vec::with_capacity(max_level + 1);

    for level in 0..=max_level {
        let dim = MlqmcConfig::check_dimension(d, market.base_steps, level)?;
        let dirs =
            shared_sobol_directions(dim, cfg.sobol_family, cfg.direction_seed, cfg.scramble_mode)?;
        let mut rep_means = Vec::with_capacity(cfg.replicates);
        let mut all_m2 = 0.0;
        let mut all_mean = 0.0;
        let mut all_n = 0_usize;
        for r in 0..cfg.replicates {
            let scramble_seed = derive_mlqmc_scramble_seed(cfg.seed, level, r);
            let stream = HierarchicalSobolStream::from_shared_directions(
                dim,
                dirs.clone(),
                cfg.sobol_family,
                cfg.direction_seed,
                scramble_seed,
                cfg.scramble_mode,
            )?;
            let mut tree =
                HierarchicalSobolTree::from_stream(market.base_steps, level, d, 1.0, stream)?;
            let mut sum = 0.0;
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
                if !y.is_finite() {
                    return Err(MlqmcError::Numerical(
                        "non-finite GBM MLQMC payoff in rate estimation",
                    ));
                }
                sum += y;
                all_n += 1;
                let delta = y - all_mean;
                all_mean += delta / (all_n as f64);
                all_m2 += delta * (y - all_mean);
            }
            rep_means.push(sum / (n_points as f64));
        }
        let (mean, rqmc_variance) = super::rqmc_mean_and_variance(&rep_means);
        let sample_variance = if all_n > 1 {
            all_m2 / ((all_n - 1) as f64)
        } else {
            0.0
        };
        let cost_per_sample = gbm_level_sample_steps(market.base_steps, level);
        if !mean.is_finite()
            || !rqmc_variance.is_finite()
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
            rqmc_variance,
            standard_error: rqmc_variance.sqrt(),
            sample_variance,
            cost_per_sample,
        });
    }

    let ols_slope = |pairs: &[(f64, f64)]| -> f64 {
        if pairs.len() < 2 {
            return 0.0;
        }
        let n = pairs.len() as f64;
        let mx = pairs.iter().map(|&(x, _)| x).sum::<f64>() / n;
        let my = pairs.iter().map(|&(_, y)| y).sum::<f64>() / n;
        let mut num = 0.0;
        let mut den = 0.0;
        for &(x, y) in pairs {
            let dx = x - mx;
            num += dx * (y - my);
            den += dx * dx;
        }
        if den > 0.0 { num / den } else { 0.0 }
    };

    let alpha_pts: Vec<(f64, f64)> = stats[1..]
        .iter()
        .filter(|s| s.mean.abs() > 0.0)
        .map(|s| (s.level as f64, s.mean.abs().log2()))
        .collect();
    let beta_pts: Vec<(f64, f64)> = stats[1..]
        .iter()
        .filter(|s| s.sample_variance > 0.0)
        .map(|s| (s.level as f64, s.sample_variance.log2()))
        .collect();
    let gamma_pts: Vec<(f64, f64)> = stats[1..]
        .iter()
        .map(|s| (s.level as f64, s.cost_per_sample.log2()))
        .collect();

    let alpha = -ols_slope(&alpha_pts);
    let beta = -ols_slope(&beta_pts);
    let gamma = ols_slope(&gamma_pts);
    if !alpha.is_finite() || !beta.is_finite() || !gamma.is_finite() {
        return Err(MlqmcError::Numerical(
            "non-finite convergence rate in GBM MLQMC rate estimation",
        ));
    }

    Ok(MlqmcRateReport {
        levels: stats,
        alpha,
        beta,
        gamma,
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
    super::allocator::estimate_rqmc_variance_rate(
        level,
        min_log2_points,
        max_log2_points,
        cfg.replicates,
        cfg.seed,
        &mut eval,
    )
}
