//! 2D Backward Hundsdorfer–Verwer ADI PDE pricer (with Rannacher damping &
//! exact cell/step caps) for 3-currency FX triangle exotics, plus closed-form
//! flat-smile analytical benchmarks (Margrabe, Stulz rainbow, quanto cross,
//! and bivariate corridor digital).

use super::calibration::{CalibratedFxTriangleLocalCorr, validate_calibrated_surface};
use super::{
    AdiOps2D, AdiWorkspace2D, FX_TRIANGLE_HV_THETA, FxTriangleError, FxTriangleMarket,
    MAX_TRIANGLE_GRID_CELLS, MAX_TRIANGLE_TIME_STEPS, TridiagOp1D, asymmetric_sinh_grid,
    build_time_knots, central_first_deriv_weights, checked_grid_cells, exp_fitted_backward_stencil,
    martingale_backward_stencil, symmetric_sinh_grid,
};
use ql_ad::{Real, TapeScope};
use ql_math::bivariate_normal_cdf;

/// Rainbow extremum selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RainbowKind {
    /// Best-of ($\max(s_X X_T, s_Y Y_T)$).
    BestOf,
    /// Worst-of ($\min(s_X X_T, s_Y Y_T)$).
    WorstOf,
}

/// Single-barrier knock-out direction on pivot rate $Y_t$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxTriangleKnockOutDirection {
    /// Knocks out if $Y_t \ge H_Y$.
    UpAndOut,
    /// Knocks out if $Y_t \le H_Y$.
    DownAndOut,
}

/// Barrier monitoring convention for cross-pair knock-out options.
#[derive(Clone, Debug, PartialEq)]
pub enum TriangleBarrierMonitoring {
    /// Continuously monitored on $[0, T]$.
    Continuous,
    /// Discretely monitored at strictly increasing observation times in $(0, T]$.
    Discrete { times: Vec<f64> },
}

/// Dual-currency / 3-currency FX triangle exotic contract specification.
///
/// Unless `settle_in_pivot_c2 = true` is explicitly selected on cross-pair
/// contracts, all payoffs settle in the common domestic numeraire currency $C_0$.
#[derive(Clone, Debug, PartialEq)]
pub enum FxTrianglePayoff<T: Real = f64> {
    /// Vanilla European option on leg $X_T = S_{1,0}(T)$ settled in $C_0$.
    LegXVanilla { strike: T, is_call: bool },
    /// Vanilla European option on leg $Y_T = S_{2,0}(T)$ settled in $C_0$.
    LegYVanilla { strike: T, is_call: bool },
    /// Cross-pair vanilla option on $Z_T = X_T / Y_T$ priced under $\mathbb{Q}_0$
    /// via the exact Margrabe identity $(X_T - K_Z Y_T)_+$ (settled in $C_2$ if
    /// `settle_in_pivot_c2`, else in $C_0$).
    CrossPairVanilla {
        strike_z: T,
        is_call: bool,
        settle_in_pivot_c2: bool,
    },
    /// Margrabe exchange option paying $(w_X X_T - w_Y Y_T)_+$ in $C_0$.
    MargrabeExchange { weight_x: T, weight_y: T },
    /// Dual-currency best-of / worst-of rainbow paying
    /// `notional * (ext(scale_x * X_T, scale_y * Y_T) - strike)_+` (call) or
    /// `notional * (strike - ext(scale_x * X_T, scale_y * Y_T))_+` (put) in $C_0$.
    DualCurrencyRainbow {
        kind: RainbowKind,
        is_call: bool,
        scale_x: T,
        scale_y: T,
        strike: T,
        notional: T,
    },
    /// Composite FX basket settled in $C_0$:
    /// `notional * (w_X X_T + w_Y Y_T - K)_+` (call) or `(K - w_X X_T - w_Y Y_T)_+` (put).
    CompositeFxBasket {
        weight_x: T,
        weight_y: T,
        strike: T,
        is_call: bool,
        notional: T,
    },
    /// Quanto FX basket settled in $C_0$ at fixed contractual conversion rate `quanto_fx_rate`:
    /// `notional * quanto_fx_rate * (w_Z Z_T + w_Y (Y_T / Y_0) - K)_+` (call) or put.
    /// Setting `weight_z = 1, weight_y = 0` yields a pure quanto cross-pair option on $Z_T$ paid in $C_0$.
    QuantoCrossBasket {
        weight_z: T,
        weight_y: T,
        strike: T,
        is_call: bool,
        quanto_fx_rate: T,
        notional: T,
    },
    /// Cross-pair knock-out option: option on $Z_T = X_T / Y_T$ (e.g. `EURUSD` call)
    /// knocked out if $Y_t$ (`USDJPY`) breaches `barrier_y`.
    CrossPairKnockOut {
        strike_z: T,
        is_call: bool,
        barrier_y: T,
        barrier_dir: FxTriangleKnockOutDirection,
        monitoring: TriangleBarrierMonitoring,
        settle_in_pivot_c2: bool,
        notional: T,
    },
    /// Dual-currency corridor digital paying `notional` in $C_0$ at $T$ iff
    /// $X_T \in [\text{lower\_x}, \text{upper\_x}]$ and $Y_T \in [\text{lower\_y}, \text{upper\_y}]$.
    DualCurrencyCorridorDigital {
        lower_x: T,
        upper_x: T,
        lower_y: T,
        upper_y: T,
        notional: T,
    },
}

impl<T: Real> FxTrianglePayoff<T> {
    pub fn validate(&self, expiry: f64) -> Result<(), FxTriangleError> {
        let pos = |x: T| x.all_lanes_finite() && x.val() > 0.0;
        let nonneg = |x: T| x.all_lanes_finite() && x.val() >= 0.0;
        match self {
            Self::LegXVanilla { strike, .. } | Self::LegYVanilla { strike, .. } => {
                if !pos(*strike) {
                    return Err(FxTriangleError::InvalidInput(
                        "vanilla strike must be finite and positive",
                    ));
                }
            }
            Self::CrossPairVanilla { strike_z, .. } => {
                if !pos(*strike_z) {
                    return Err(FxTriangleError::InvalidInput(
                        "cross-pair strike must be finite and positive",
                    ));
                }
            }
            Self::MargrabeExchange { weight_x, weight_y } => {
                if !pos(*weight_x) || !pos(*weight_y) {
                    return Err(FxTriangleError::InvalidInput(
                        "Margrabe weights must be finite and positive",
                    ));
                }
            }
            Self::DualCurrencyRainbow {
                scale_x,
                scale_y,
                strike,
                notional,
                ..
            } => {
                if !pos(*scale_x) || !pos(*scale_y) || !nonneg(*strike) || !nonneg(*notional) {
                    return Err(FxTriangleError::InvalidInput(
                        "rainbow requires positive scales and non-negative strike/notional",
                    ));
                }
            }
            Self::CompositeFxBasket {
                weight_x,
                weight_y,
                strike,
                notional,
                ..
            } => {
                if !nonneg(*weight_x)
                    || !nonneg(*weight_y)
                    || (weight_x.val() + weight_y.val() <= 0.0)
                    || !nonneg(*strike)
                    || !nonneg(*notional)
                {
                    return Err(FxTriangleError::InvalidInput(
                        "composite basket requires non-negative weights (not both zero), strike, and notional",
                    ));
                }
            }
            Self::QuantoCrossBasket {
                weight_z,
                weight_y,
                strike,
                quanto_fx_rate,
                notional,
                ..
            } => {
                if !nonneg(*weight_z)
                    || !nonneg(*weight_y)
                    || (weight_z.val() + weight_y.val() <= 0.0)
                    || !nonneg(*strike)
                    || !pos(*quanto_fx_rate)
                    || !nonneg(*notional)
                {
                    return Err(FxTriangleError::InvalidInput(
                        "quanto basket requires valid positive quanto_fx_rate and non-negative weights/strike/notional",
                    ));
                }
            }
            Self::CrossPairKnockOut {
                strike_z,
                barrier_y,
                monitoring,
                notional,
                ..
            } => {
                if !pos(*strike_z) || !pos(*barrier_y) || !nonneg(*notional) {
                    return Err(FxTriangleError::InvalidInput(
                        "cross-pair knock-out requires positive strike_z/barrier_y and non-negative notional",
                    ));
                }
                if let TriangleBarrierMonitoring::Discrete { times } = monitoring
                    && (times.is_empty()
                        || times
                            .iter()
                            .any(|&t| !t.is_finite() || t <= 0.0 || t > expiry + 1e-12)
                        || !times.windows(2).all(|w| w[1] > w[0]))
                {
                    return Err(FxTriangleError::InvalidInput(
                        "discrete barrier times must be non-empty, strictly increasing, and within (0, expiry]",
                    ));
                }
            }
            Self::DualCurrencyCorridorDigital {
                lower_x,
                upper_x,
                lower_y,
                upper_y,
                notional,
            } => {
                if !pos(*lower_x)
                    || !pos(*upper_x)
                    || !pos(*lower_y)
                    || !pos(*upper_y)
                    || lower_x.val() >= upper_x.val()
                    || lower_y.val() >= upper_y.val()
                    || !nonneg(*notional)
                {
                    return Err(FxTriangleError::InvalidInput(
                        "corridor digital requires 0 < lower < upper on both legs and non-negative notional",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Evaluate pointwise terminal cashflow in domestic currency $C_0$ at $(X_T, Y_T, Z_T)$
    /// (excluding barrier status for knock-outs, handled separately).
    #[inline]
    pub(crate) fn terminal_cashflow_c0(&self, x_spot: T, y_spot: T, z_spot: T, y0: T) -> T {
        let zero = T::zero();
        match self {
            Self::LegXVanilla { strike, is_call } => {
                if *is_call {
                    (x_spot - *strike).max_val(zero)
                } else {
                    (*strike - x_spot).max_val(zero)
                }
            }
            Self::LegYVanilla { strike, is_call } => {
                if *is_call {
                    (y_spot - *strike).max_val(zero)
                } else {
                    (*strike - y_spot).max_val(zero)
                }
            }
            Self::CrossPairVanilla {
                strike_z, is_call, ..
            } => {
                if *is_call {
                    (x_spot - *strike_z * y_spot).max_val(zero)
                } else {
                    (*strike_z * y_spot - x_spot).max_val(zero)
                }
            }
            Self::MargrabeExchange { weight_x, weight_y } => {
                (*weight_x * x_spot - *weight_y * y_spot).max_val(zero)
            }
            Self::DualCurrencyRainbow {
                kind,
                is_call,
                scale_x,
                scale_y,
                strike,
                notional,
            } => {
                let a = *scale_x * x_spot;
                let b = *scale_y * y_spot;
                let ext = match kind {
                    RainbowKind::BestOf => a.max_val(b),
                    RainbowKind::WorstOf => a.min_val(b),
                };
                let intr = if *is_call {
                    (ext - *strike).max_val(zero)
                } else {
                    (*strike - ext).max_val(zero)
                };
                *notional * intr
            }
            Self::CompositeFxBasket {
                weight_x,
                weight_y,
                strike,
                is_call,
                notional,
            } => {
                let b = *weight_x * x_spot + *weight_y * y_spot;
                let intr = if *is_call {
                    (b - *strike).max_val(zero)
                } else {
                    (*strike - b).max_val(zero)
                };
                *notional * intr
            }
            Self::QuantoCrossBasket {
                weight_z,
                weight_y,
                strike,
                is_call,
                quanto_fx_rate,
                notional,
            } => {
                let b = *weight_z * z_spot + *weight_y * (y_spot / y0);
                let intr = if *is_call {
                    (b - *strike).max_val(zero)
                } else {
                    (*strike - b).max_val(zero)
                };
                *notional * *quanto_fx_rate * intr
            }
            Self::CrossPairKnockOut {
                strike_z,
                is_call,
                notional,
                ..
            } => {
                let intr = if *is_call {
                    (x_spot - *strike_z * y_spot).max_val(zero)
                } else {
                    (*strike_z * y_spot - x_spot).max_val(zero)
                };
                *notional * intr
            }
            Self::DualCurrencyCorridorDigital {
                lower_x,
                upper_x,
                lower_y,
                upper_y,
                notional,
            } => {
                if x_spot.val() >= lower_x.val()
                    && x_spot.val() <= upper_x.val()
                    && y_spot.val() >= lower_y.val()
                    && y_spot.val() <= upper_y.val()
                {
                    *notional
                } else {
                    zero
                }
            }
        }
    }

    #[inline]
    pub(crate) fn settles_in_pivot_c2(&self) -> bool {
        matches!(
            self,
            Self::CrossPairVanilla {
                settle_in_pivot_c2: true,
                ..
            } | Self::CrossPairKnockOut {
                settle_in_pivot_c2: true,
                ..
            }
        )
    }

    /// Map every scalar parameter of this payoff from `<T: Real>` to `<U: Real>`.
    pub fn map_real<U: Real>(&self, mut f: impl FnMut(T) -> U) -> FxTrianglePayoff<U> {
        match self {
            Self::LegXVanilla { strike, is_call } => FxTrianglePayoff::LegXVanilla {
                strike: f(*strike),
                is_call: *is_call,
            },
            Self::LegYVanilla { strike, is_call } => FxTrianglePayoff::LegYVanilla {
                strike: f(*strike),
                is_call: *is_call,
            },
            Self::CrossPairVanilla {
                strike_z,
                is_call,
                settle_in_pivot_c2,
            } => FxTrianglePayoff::CrossPairVanilla {
                strike_z: f(*strike_z),
                is_call: *is_call,
                settle_in_pivot_c2: *settle_in_pivot_c2,
            },
            Self::MargrabeExchange { weight_x, weight_y } => FxTrianglePayoff::MargrabeExchange {
                weight_x: f(*weight_x),
                weight_y: f(*weight_y),
            },
            Self::DualCurrencyRainbow {
                kind,
                is_call,
                scale_x,
                scale_y,
                strike,
                notional,
            } => FxTrianglePayoff::DualCurrencyRainbow {
                kind: *kind,
                is_call: *is_call,
                scale_x: f(*scale_x),
                scale_y: f(*scale_y),
                strike: f(*strike),
                notional: f(*notional),
            },
            Self::CompositeFxBasket {
                weight_x,
                weight_y,
                strike,
                is_call,
                notional,
            } => FxTrianglePayoff::CompositeFxBasket {
                weight_x: f(*weight_x),
                weight_y: f(*weight_y),
                strike: f(*strike),
                is_call: *is_call,
                notional: f(*notional),
            },
            Self::QuantoCrossBasket {
                weight_z,
                weight_y,
                strike,
                is_call,
                quanto_fx_rate,
                notional,
            } => FxTrianglePayoff::QuantoCrossBasket {
                weight_z: f(*weight_z),
                weight_y: f(*weight_y),
                strike: f(*strike),
                is_call: *is_call,
                quanto_fx_rate: f(*quanto_fx_rate),
                notional: f(*notional),
            },
            Self::CrossPairKnockOut {
                strike_z,
                is_call,
                barrier_y,
                barrier_dir,
                monitoring,
                settle_in_pivot_c2,
                notional,
            } => FxTrianglePayoff::CrossPairKnockOut {
                strike_z: f(*strike_z),
                is_call: *is_call,
                barrier_y: f(*barrier_y),
                barrier_dir: *barrier_dir,
                monitoring: monitoring.clone(),
                settle_in_pivot_c2: *settle_in_pivot_c2,
                notional: f(*notional),
            },
            Self::DualCurrencyCorridorDigital {
                lower_x,
                upper_x,
                lower_y,
                upper_y,
                notional,
            } => FxTrianglePayoff::DualCurrencyCorridorDigital {
                lower_x: f(*lower_x),
                upper_x: f(*upper_x),
                lower_y: f(*lower_y),
                upper_y: f(*upper_y),
                notional: f(*notional),
            },
        }
    }

    /// Convert to primal `f64` payoff (for SIMD Monte Carlo).
    pub fn to_primal(&self) -> FxTrianglePayoff<f64> {
        self.map_real(|x| x.val())
    }
}

/// Configuration for the backward 2D Hundsdorfer–Verwer ADI exotic pricer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxTriangleAdiConfig {
    /// Grid nodes in $x$ (default `61`, capped by [`MAX_TRIANGLE_GRID_CELLS`]).
    pub nx: usize,
    /// Grid nodes in $y$ (default `61`, capped by [`MAX_TRIANGLE_GRID_CELLS`]).
    pub ny: usize,
    /// Backward time steps (default `50`, capped by [`MAX_TRIANGLE_TIME_STEPS`]).
    pub nt: usize,
    /// Number of Rannacher implicit Douglas half-step pairs right after terminal payoff and discrete resets (default `2`, i.e. 4 half-steps).
    pub rannacher_steps: usize,
    /// Explicit cell cap (must be `<= MAX_TRIANGLE_GRID_CELLS`).
    pub max_cells: usize,
    /// Explicit time-step cap (must be `<= MAX_TRIANGLE_TIME_STEPS`).
    pub max_time_steps: usize,
}

impl Default for FxTriangleAdiConfig {
    fn default() -> Self {
        Self {
            nx: 61,
            ny: 61,
            nt: 50,
            rannacher_steps: 2,
            max_cells: MAX_TRIANGLE_GRID_CELLS,
            max_time_steps: MAX_TRIANGLE_TIME_STEPS,
        }
    }
}

/// Valuation and PDE spatial Greeks returned by [`try_price_fx_triangle_exotic_adi`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxTriangleAdiReport<T: Real = f64> {
    pub price: T,
    pub delta_x: T,
    pub delta_y: T,
    pub gamma_xx: T,
    pub gamma_yy: T,
    pub cross_gamma_xy: T,
    pub grid_cells: usize,
    pub time_steps_executed: usize,
}

// =============================================================================
// 2D Quadratic Lagrange Interpolation & Spatial Derivatives
// =============================================================================

#[inline]
fn nearest_interior_index(nodes: &[f64], x: f64) -> usize {
    let n = nodes.len();
    let p = nodes.partition_point(|&nd| nd < x);
    let idx = if p == 0 {
        1
    } else if p >= n {
        n - 2
    } else if (x - nodes[p - 1]) <= (nodes[p] - x) {
        p - 1
    } else {
        p
    };
    idx.clamp(1, n - 2)
}

#[inline]
fn lagrange_quad_weights<T: Real>(nodes: &[f64], ix: usize, x: T) -> ([T; 3], [T; 3], [f64; 3]) {
    let (xm, x0, xp) = (nodes[ix - 1], nodes[ix], nodes[ix + 1]);
    let (dm, d0, dp) = (
        (xm - x0) * (xm - xp),
        (x0 - xm) * (x0 - xp),
        (xp - xm) * (xp - x0),
    );
    let (dxm, dx0, dxp) = (x - xm, x - x0, x - xp);
    (
        [(dx0 * dxp) / dm, (dxm * dxp) / d0, (dxm * dx0) / dp],
        [(dx0 + dxp) / dm, (dxm + dxp) / d0, (dxm + dx0) / dp],
        [2.0 / dm, 2.0 / d0, 2.0 / dp],
    )
}

/// Evaluate $(u, u_x, u_y, u_{xx}, u_{yy}, u_{xy})$ via 2D biquadratic Lagrange interpolation.
fn interp_2d_with_hessian<T: Real>(
    x_nodes: &[f64],
    y_nodes: &[f64],
    u: &[T],
    x: T,
    y: T,
) -> (T, T, T, T, T, T) {
    let ny = y_nodes.len();
    let ix = nearest_interior_index(x_nodes, x.val());
    let jy = nearest_interior_index(y_nodes, y.val());
    let (lx, dlx, d2lx) = lagrange_quad_weights(x_nodes, ix, x);
    let (ly, dly, d2ly) = lagrange_quad_weights(y_nodes, jy, y);

    let (mut val, mut ux, mut uy, mut uxx, mut uyy, mut uxy) = (
        T::zero(),
        T::zero(),
        T::zero(),
        T::zero(),
        T::zero(),
        T::zero(),
    );
    for a in 0..3 {
        let row = (ix + a - 1) * ny;
        for b in 0..3 {
            let v = u[row + jy + b - 1];
            val += v * lx[a] * ly[b];
            ux += v * dlx[a] * ly[b];
            uy += v * lx[a] * dly[b];
            uxx += v * d2lx[a] * ly[b];
            uyy += v * lx[a] * d2ly[b];
            uxy += v * dlx[a] * dly[b];
        }
    }
    (val, ux, uy, uxx, uyy, uxy)
}

/// Exact 1D dual-cell overlap fraction with interval `[lo, hi]` for kink-free digital / barrier initialization.
fn cell_overlap_fraction<T: Real>(nodes: &[f64], i: usize, lo: T, hi: T) -> T {
    let n = nodes.len();
    let left = if i == 0 {
        nodes[0] - 0.5 * (nodes[1] - nodes[0])
    } else {
        0.5 * (nodes[i - 1] + nodes[i])
    };
    let right = if i + 1 == n {
        nodes[n - 1] + 0.5 * (nodes[n - 1] - nodes[n - 2])
    } else {
        0.5 * (nodes[i] + nodes[i + 1])
    };
    let width = (right - left).max(f64::MIN_POSITIVE);
    let a = lo.max_val(T::from_f64(left));
    let b = hi.min_val(T::from_f64(right));
    ((b - a).max_val(T::zero()) / width).min_val(T::one())
}

// =============================================================================
// 2D Backward HV-ADI Operators (Centered Log-Forward & Barrier-Shifted)
// =============================================================================

struct BwdTriangleStepOps<'a, T: Real> {
    x_grid: &'a [f64],
    y_grid: &'a [f64],
    dx_w: &'a [[f64; 3]],
    dy_w: &'a [[f64; 3]],
    /// `sig_x` at stage 0 (`t_from`) and corrector (`t_to`), length `nx`.
    sig_x_0: &'a [T],
    sig_x_1: &'a [T],
    /// `sig_y` at stage 0 (`t_from`) and corrector (`t_to`), length `ny`.
    sig_y_0: &'a [T],
    sig_y_1: &'a [T],
    /// Constant step drift $\mu_Y$ for $y$-coordinate (`0.0` in centered log-forward mode,
    /// $\frac{\ln F_Y(t_{\mathrm{from}}) - \ln F_Y(t_{\mathrm{to}})}{h}$ in barrier-shifted $u_y$ mode).
    mu_y: T,
    is_martingale_y: bool,
    /// Precomputed $\rho_{\mathrm{loc}}(t, z_{i,j})$ at stage 0 and corrector (`nx * ny`).
    rho_0: &'a [T],
    rho_1: &'a [T],
    op_x: &'a mut TridiagOp1D<T>,
    op_y: &'a mut TridiagOp1D<T>,
    col_in: &'a mut [T],
    col_out: &'a mut [T],
    c_sc: &'a mut [T],
}

fn build_bwd_op_x<T: Real>(nodes: &[f64], sig: &[T], op: &mut TridiagOp1D<T>) {
    let n = nodes.len();
    op.clear();
    for i in 1..n - 1 {
        let hm = nodes[i] - nodes[i - 1];
        let hp = nodes[i + 1] - nodes[i];
        let (cm, cp) = martingale_backward_stencil(hm, hp, sig[i] * sig[i]);
        op.lower[i] = cm;
        op.diag[i] = -(cm + cp);
        op.upper[i] = cp;
    }
}

fn build_bwd_op_y<T: Real>(
    nodes: &[f64],
    sig: &[T],
    mu_y: T,
    is_martingale_y: bool,
    op: &mut TridiagOp1D<T>,
) {
    let n = nodes.len();
    op.clear();
    for j in 1..n - 1 {
        let km = nodes[j] - nodes[j - 1];
        let kp = nodes[j + 1] - nodes[j];
        let diff = sig[j] * sig[j];
        let (cm, cp) = if is_martingale_y {
            martingale_backward_stencil(km, kp, diff)
        } else {
            let drift = mu_y - diff * 0.5;
            exp_fitted_backward_stencil(km, kp, drift, diff)
        };
        op.lower[j] = cm;
        op.diag[j] = -(cm + cp);
        op.upper[j] = cp;
    }
}

impl<T: Real> AdiOps2D<T> for BwdTriangleStepOps<'_, T> {
    fn apply(&mut self, is_corr: bool, u: &[T], a0: &mut [T], a1: &mut [T], a2: &mut [T]) {
        let (nx, ny) = (self.x_grid.len(), self.y_grid.len());
        let (sig_x, sig_y, rho) = if is_corr {
            (self.sig_x_1, self.sig_y_1, self.rho_1)
        } else {
            (self.sig_x_0, self.sig_y_0, self.rho_0)
        };
        a0.fill(T::zero());
        a1.fill(T::zero());
        a2.fill(T::zero());

        build_bwd_op_x(self.x_grid, sig_x, self.op_x);
        for j in 1..ny - 1 {
            for i in 0..nx {
                self.col_in[i] = u[i * ny + j];
            }
            self.op_x
                .apply_into(&self.col_in[..nx], &mut self.col_out[..nx]);
            for i in 0..nx {
                a1[i * ny + j] = self.col_out[i];
            }
        }

        build_bwd_op_y(
            self.y_grid,
            sig_y,
            self.mu_y,
            self.is_martingale_y,
            self.op_y,
        );
        for i in 0..nx {
            let row = i * ny;
            self.op_y
                .apply_into(&u[row..row + ny], &mut a2[row..row + ny]);
        }

        // Mixed derivative L_{xy} u on interior nodes (1..nx-1, 1..ny-1).
        for i in 1..nx - 1 {
            let ax = self.dx_w[i];
            let sx = sig_x[i];
            for j in 1..ny - 1 {
                let ay = self.dy_w[j];
                let mut dxy = T::zero();
                for (pi, &axi) in ax.iter().enumerate() {
                    if axi == 0.0 {
                        continue;
                    }
                    let row = (i + pi - 1) * ny;
                    let mut dy_val = u[row + j - 1] * ay[0] + u[row + j + 1] * ay[2];
                    if ay[1] != 0.0 {
                        dy_val += u[row + j] * ay[1];
                    }
                    dxy += dy_val * axi;
                }
                let idx = i * ny + j;
                a0[idx] = rho[idx] * sx * sig_y[j] * dxy;
            }
        }
    }

    fn sweep_1(&mut self, rhs: &[T], out: &mut [T], s: f64) {
        let (nx, ny) = (self.x_grid.len(), self.y_grid.len());
        build_bwd_op_x(self.x_grid, self.sig_x_1, self.op_x);
        for i in 0..nx {
            out[i * ny] = rhs[i * ny];
            out[i * ny + ny - 1] = rhs[i * ny + ny - 1];
        }
        for j in 1..ny - 1 {
            for i in 0..nx {
                self.col_in[i] = rhs[i * ny + j];
            }
            self.op_x.solve_implicit(
                &self.col_in[..nx],
                s,
                &mut self.col_out[..nx],
                &mut self.c_sc[..nx],
            );
            for i in 0..nx {
                out[i * ny + j] = self.col_out[i];
            }
        }
    }

    fn sweep_2(&mut self, rhs: &[T], out: &mut [T], s: f64) {
        let (nx, ny) = (self.x_grid.len(), self.y_grid.len());
        build_bwd_op_y(
            self.y_grid,
            self.sig_y_1,
            self.mu_y,
            self.is_martingale_y,
            self.op_y,
        );
        for i in 0..nx {
            let row = i * ny;
            self.op_y.solve_implicit(
                &rhs[row..row + ny],
                s,
                &mut out[row..row + ny],
                &mut self.c_sc[..ny],
            );
        }
    }
}

/// Backward stepping schedule returned by [`build_backward_schedule`].
struct BackwardSchedule {
    /// `(t_from, t_to, is_rannacher, hit_discrete_obs_at_t_to)` for interior discrete observations.
    steps: Vec<(f64, f64, bool, bool)>,
    /// True iff a discrete observation falls on (or merged into) `t = 0.0`.
    obs_at_zero: bool,
    /// True iff a discrete observation falls on (or merged into) `t = expiry`.
    obs_at_expiry: bool,
}

/// Build the backward time schedule (sorted increasing in physical time `[0, ..., expiry]`)
/// incorporating any discrete barrier observation times and Rannacher damping half-steps.
fn build_backward_schedule(
    expiry: f64,
    nt: usize,
    rannacher_steps: usize,
    discrete_times: &[f64],
    max_time_steps: usize,
) -> Result<BackwardSchedule, FxTriangleError> {
    let knots = build_time_knots(expiry, nt, discrete_times);
    let obs_at_zero = knots.first().is_some_and(|k| k.1);
    let obs_at_expiry = knots.last().is_some_and(|k| k.1);

    let mut steps = Vec::new();
    let mut rann_remaining = rannacher_steps;
    for seg in (1..knots.len()).rev() {
        let t_hi = knots[seg].0;
        let t_lo = knots[seg - 1].0;
        let hit_obs_at_lo = seg > 1 && knots[seg - 1].1;
        if rann_remaining > 0 {
            let t_mid = 0.5 * (t_hi + t_lo);
            steps.push((t_hi, t_mid, true, false));
            steps.push((t_mid, t_lo, true, hit_obs_at_lo));
            rann_remaining -= 1;
        } else {
            steps.push((t_hi, t_lo, false, hit_obs_at_lo));
        }
        if hit_obs_at_lo {
            rann_remaining = rann_remaining.max(rannacher_steps.min(1));
        }
    }
    if steps.len() > max_time_steps {
        return Err(FxTriangleError::InvalidInput(
            "backward ADI step count exceeds max_time_steps cap",
        ));
    }
    Ok(BackwardSchedule {
        steps,
        obs_at_zero,
        obs_at_expiry,
    })
}

/// Price a dual-currency / 3-currency FX triangle exotic via 2D backward Hundsdorfer–Verwer ADI PDE
/// with Rannacher damping, exact cell/step caps, and full `<T: Real>` AD support.
pub fn try_price_fx_triangle_exotic_adi<T: Real>(
    cal: &CalibratedFxTriangleLocalCorr<T>,
    payoff: &FxTrianglePayoff<T>,
    cfg: &FxTriangleAdiConfig,
) -> Result<FxTriangleAdiReport<T>, FxTriangleError> {
    TapeScope::rollback_on_err(|| {
        validate_calibrated_surface(cal)?;
        payoff.validate(cal.expiry)?;
        if cfg.nx < 11
            || cfg.ny < 11
            || cfg.nt < 4
            || cfg.max_cells == 0
            || cfg.max_cells > MAX_TRIANGLE_GRID_CELLS
            || cfg.max_time_steps == 0
            || cfg.max_time_steps > MAX_TRIANGLE_TIME_STEPS
            || cfg.nt > cfg.max_time_steps
            || cfg.rannacher_steps > 16
        {
            return Err(FxTriangleError::InvalidInput(
                "invalid backward 2D HV-ADI configuration or cap exceeded",
            ));
        }
        let (nx, ny) = (cfg.nx, cfg.ny);
        let n2 = checked_grid_cells::<T>(nx, ny, cfg.max_cells)?;

        let expiry = cal.expiry;
        let discrete_times: &[f64] = match payoff {
            FxTrianglePayoff::CrossPairKnockOut {
                monitoring: TriangleBarrierMonitoring::Discrete { times },
                ..
            } => times.as_slice(),
            _ => &[],
        };
        let schedule = build_backward_schedule(
            expiry,
            cfg.nt,
            cfg.rannacher_steps,
            discrete_times,
            cfg.max_time_steps,
        )?;

        // Check immediate t = 0 barrier breach for continuous knock-out or discrete observation merged into t = 0.
        if let FxTrianglePayoff::CrossPairKnockOut {
            barrier_y,
            barrier_dir,
            monitoring,
            ..
        } = payoff
            && (matches!(monitoring, TriangleBarrierMonitoring::Continuous) || schedule.obs_at_zero)
        {
            let breached = match barrier_dir {
                FxTriangleKnockOutDirection::UpAndOut => cal.market.spot_y.val() >= barrier_y.val(),
                FxTriangleKnockOutDirection::DownAndOut => {
                    cal.market.spot_y.val() <= barrier_y.val()
                }
            };
            if breached {
                return Ok(FxTriangleAdiReport {
                    price: T::zero(),
                    delta_x: T::zero(),
                    delta_y: T::zero(),
                    gamma_xx: T::zero(),
                    gamma_yy: T::zero(),
                    cross_gamma_xy: T::zero(),
                    grid_cells: n2,
                    time_steps_executed: 0,
                });
            }
        }

        let df_c0 = cal.market.df_c0(expiry);
        let fwd_x_t = cal.market.forward_x(expiry);
        let fwd_y_t = cal.market.forward_y(expiry);
        let fwd_z_t = cal.market.forward_z(expiry);
        let y0 = cal.market.spot_y;

        let half_x = (-cal.x_grid[0]).max(*cal.x_grid.last().unwrap());
        let half_y = (-cal.y_grid[0]).max(*cal.y_grid.last().unwrap());
        let x_grid = if nx == cal.nx() {
            cal.x_grid.clone()
        } else {
            symmetric_sinh_grid(nx, half_x, 0.12 * half_x)
        };

        // Determine coordinate mode: continuous barrier uses barrier-shifted u_y = ln(Y_t / H_Y).
        let cont_barrier = match payoff {
            FxTrianglePayoff::CrossPairKnockOut {
                barrier_y,
                barrier_dir,
                monitoring: TriangleBarrierMonitoring::Continuous,
                ..
            } => Some((*barrier_y, *barrier_dir)),
            _ => None,
        };

        let (y_grid, is_martingale_y, eval_y) = if let Some((barrier_y, dir)) = cont_barrier {
            let u_y0 = (y0 / barrier_y).ln();
            let u_y0_v = u_y0.val();
            let span_y = half_y.max(1e-3);
            let grid = match dir {
                FxTriangleKnockOutDirection::UpAndOut => {
                    let u_min = (u_y0_v - span_y).min(-span_y).min(-1e-3);
                    let focus = (0.5 * u_y0_v).clamp(u_min + 1e-4, -1e-4);
                    asymmetric_sinh_grid(ny, u_min, 0.0, focus, (0.25 * (-u_min)).max(0.08))
                }
                FxTriangleKnockOutDirection::DownAndOut => {
                    let u_max = (u_y0_v + span_y).max(span_y).max(1e-3);
                    let focus = (0.5 * u_y0_v).clamp(1e-4, u_max - 1e-4);
                    asymmetric_sinh_grid(ny, 0.0, u_max, focus, (0.25 * u_max).max(0.08))
                }
            };
            (grid, false, u_y0)
        } else {
            let grid = if ny == cal.ny() {
                cal.y_grid.clone()
            } else {
                symmetric_sinh_grid(ny, half_y, 0.12 * half_y)
            };
            (grid, true, T::zero())
        };

        let dx_w = central_first_deriv_weights(&x_grid);
        let dy_w = central_first_deriv_weights(&y_grid);

        // Initialize undiscounted terminal value plane U(0, x_i, y_j) in C_0 units.
        let mut u = vec![T::zero(); n2];
        match payoff {
            FxTrianglePayoff::DualCurrencyCorridorDigital {
                lower_x,
                upper_x,
                lower_y,
                upper_y,
                notional,
            } => {
                let lx = (*lower_x / fwd_x_t).ln();
                let ux = (*upper_x / fwd_x_t).ln();
                let ly = (*lower_y / fwd_y_t).ln();
                let uy = (*upper_y / fwd_y_t).ln();
                let fx: Vec<T> = (0..nx)
                    .map(|i| cell_overlap_fraction(&x_grid, i, lx, ux))
                    .collect();
                let fy: Vec<T> = (0..ny)
                    .map(|j| cell_overlap_fraction(&y_grid, j, ly, uy))
                    .collect();
                for (i, &fxi) in fx.iter().enumerate().take(nx) {
                    let row = i * ny;
                    for (j, &fyj) in fy.iter().enumerate().take(ny) {
                        u[row + j] = *notional * fxi * fyj;
                    }
                }
            }
            _ => {
                let is_quanto = matches!(payoff, FxTrianglePayoff::QuantoCrossBasket { .. });
                for (i, &xi) in x_grid.iter().enumerate() {
                    let x_spot = fwd_x_t * xi.exp();
                    let row = i * ny;
                    for (j, &yj) in y_grid.iter().enumerate() {
                        let (y_spot, z_spot) = if let Some((barrier_y, _)) = cont_barrier {
                            (
                                barrier_y * yj.exp(),
                                if is_quanto {
                                    (fwd_x_t / barrier_y) * (xi - yj).exp()
                                } else {
                                    T::zero()
                                },
                            )
                        } else {
                            (
                                fwd_y_t * yj.exp(),
                                if is_quanto {
                                    fwd_z_t * (xi - yj).exp()
                                } else {
                                    T::zero()
                                },
                            )
                        };
                        if !x_spot.all_lanes_finite()
                            || !y_spot.all_lanes_finite()
                            || (is_quanto && !z_spot.all_lanes_finite())
                        {
                            return Err(FxTriangleError::NonFiniteOutput);
                        }
                        let val = payoff.terminal_cashflow_c0(x_spot, y_spot, z_spot, y0);
                        if !val.all_lanes_finite() {
                            return Err(FxTriangleError::NonFiniteOutput);
                        }
                        u[row + j] = val;
                    }
                }
            }
        }

        // Enforce continuous barrier boundary condition (Dirichlet = 0) at terminal time.
        if let Some((_, dir)) = cont_barrier {
            let j_bar = match dir {
                FxTriangleKnockOutDirection::UpAndOut => ny - 1,
                FxTriangleKnockOutDirection::DownAndOut => 0,
            };
            for i in 0..nx {
                u[i * ny + j_bar] = T::zero();
            }
        }

        // Helper to apply a discrete barrier reset at physical time `t_obs`.
        let apply_discrete_barrier = |u_plane: &mut [T], t_obs: f64| {
            if let FxTrianglePayoff::CrossPairKnockOut {
                barrier_y,
                barrier_dir,
                ..
            } = payoff
            {
                let y_bar = (*barrier_y / cal.market.forward_y(t_obs)).ln();
                let far_lo = T::from_f64(y_grid[0] - 10.0);
                let far_hi = T::from_f64(y_grid[ny - 1] + 10.0);
                let surv_y: Vec<T> = (0..ny)
                    .map(|j| match barrier_dir {
                        FxTriangleKnockOutDirection::UpAndOut => {
                            cell_overlap_fraction(&y_grid, j, far_lo, y_bar)
                        }
                        FxTriangleKnockOutDirection::DownAndOut => {
                            cell_overlap_fraction(&y_grid, j, y_bar, far_hi)
                        }
                    })
                    .collect();
                for i in 0..nx {
                    let row = i * ny;
                    for j in 0..ny {
                        u_plane[row + j] *= surv_y[j];
                    }
                }
            }
        };

        // Apply terminal discrete barrier check iff the expiry knot carries an observation tag.
        if schedule.obs_at_expiry {
            apply_discrete_barrier(&mut u, expiry);
        }
        let steps = schedule.steps;

        let mut adi = AdiWorkspace2D::new(n2);
        let n_max = nx.max(ny);
        let (mut op_x, mut op_y) = (TridiagOp1D::new(nx), TridiagOp1D::new(ny));
        let (mut col_in, mut col_out, mut c_sc) = (
            vec![T::zero(); nx],
            vec![T::zero(); nx],
            vec![T::zero(); n_max],
        );
        let (mut sig_x_0, mut sig_x_1) = (vec![T::zero(); nx], vec![T::zero(); nx]);
        let (mut sig_y_0, mut sig_y_1) = (vec![T::zero(); ny], vec![T::zero(); ny]);
        let (mut rho_0, mut rho_1) = (vec![T::zero(); n2], vec![T::zero(); n2]);

        let fill_coeffs = |t_val: f64, sx_out: &mut [T], sy_out: &mut [T], rho_out: &mut [T]| {
            for (i, &xi) in x_grid.iter().enumerate() {
                sx_out[i] = cal.local_vol_x(t_val, xi);
            }
            if let Some((barrier_y, _)) = cont_barrier {
                let shift_y = (barrier_y / cal.market.forward_y(t_val)).ln();
                for (j, &uj) in y_grid.iter().enumerate() {
                    let y_log_fwd = shift_y + uj;
                    sy_out[j] = cal.local_vol_y_real(t_val, y_log_fwd);
                }
                for (i, &xi) in x_grid.iter().enumerate() {
                    let row = i * ny;
                    for (j, &uj) in y_grid.iter().enumerate() {
                        let z_log_fwd = T::from_f64(xi - uj) - shift_y;
                        rho_out[row + j] = cal.local_corr_real(t_val, z_log_fwd);
                    }
                }
            } else {
                for (j, &yj) in y_grid.iter().enumerate() {
                    sy_out[j] = cal.local_vol_y(t_val, yj);
                }
                for (i, &xi) in x_grid.iter().enumerate() {
                    let row = i * ny;
                    for (j, &yj) in y_grid.iter().enumerate() {
                        rho_out[row + j] = cal.local_corr(t_val, xi - yj);
                    }
                }
            }
        };

        for &(t_from, t_to, is_rann, hit_discrete_obs) in &steps {
            let h = t_from - t_to;
            fill_coeffs(t_from, &mut sig_x_0, &mut sig_y_0, &mut rho_0);
            fill_coeffs(t_to, &mut sig_x_1, &mut sig_y_1, &mut rho_1);
            let mu_y = if is_martingale_y {
                T::zero()
            } else {
                (cal.market.forward_y(t_from) / cal.market.forward_y(t_to)).ln() / h
            };

            let mut ops = BwdTriangleStepOps {
                x_grid: &x_grid,
                y_grid: &y_grid,
                dx_w: &dx_w,
                dy_w: &dy_w,
                sig_x_0: &sig_x_0,
                sig_x_1: &sig_x_1,
                sig_y_0: &sig_y_0,
                sig_y_1: &sig_y_1,
                mu_y,
                is_martingale_y,
                rho_0: &rho_0,
                rho_1: &rho_1,
                op_x: &mut op_x,
                op_y: &mut op_y,
                col_in: &mut col_in,
                col_out: &mut col_out,
                c_sc: &mut c_sc,
            };
            adi.step_in_place_with_theta(&mut u, h, FX_TRIANGLE_HV_THETA, is_rann, &mut ops);

            // Re-enforce exact continuous barrier boundary & far-field forward carry on j_bar and j_far.
            if let Some((barrier_y, dir)) = cont_barrier {
                let fwd_ratio_y = fwd_y_t / cal.market.forward_y(t_to);
                let (j_bar, j_far) = match dir {
                    FxTriangleKnockOutDirection::UpAndOut => (ny - 1, 0),
                    FxTriangleKnockOutDirection::DownAndOut => (0, ny - 1),
                };
                for (i, &xi) in x_grid.iter().enumerate() {
                    let x_spot = fwd_x_t * xi.exp();
                    let y_far = barrier_y * fwd_ratio_y * y_grid[j_far].exp();
                    if !x_spot.all_lanes_finite() || !y_far.all_lanes_finite() {
                        return Err(FxTriangleError::NonFiniteOutput);
                    }
                    let far_val = payoff.terminal_cashflow_c0(x_spot, y_far, T::zero(), y0);
                    if !far_val.all_lanes_finite() {
                        return Err(FxTriangleError::NonFiniteOutput);
                    }
                    u[i * ny + j_bar] = T::zero();
                    u[i * ny + j_far] = far_val;
                }
            }

            if hit_discrete_obs {
                apply_discrete_barrier(&mut u, t_to);
            }
        }

        let (u0, ux, uy, uxx, uyy, uxy) =
            interp_2d_with_hessian(&x_grid, &y_grid, &u, T::zero(), eval_y);
        let x0 = cal.market.spot_x;
        let price_c0 = df_c0 * u0;
        let dx_c0 = (df_c0 * ux) / x0;
        let dy_c0 = (df_c0 * uy) / y0;
        let gxx_c0 = (df_c0 * (uxx - ux)) / (x0 * x0);
        let gyy_c0 = (df_c0 * (uyy - uy)) / (y0 * y0);
        let gxy_c0 = (df_c0 * uxy) / (x0 * y0);

        let (price, delta_x, delta_y, gamma_xx, gamma_yy, cross_gamma_xy) =
            if payoff.settles_in_pivot_c2() {
                let inv_y0 = T::one() / y0;
                let p_c2 = price_c0 * inv_y0;
                let dy_c2 = (dy_c0 - p_c2) * inv_y0;
                let gyy_c2 = (gyy_c0 - dy_c2 * 2.0) * inv_y0;
                let gxy_c2 = (gxy_c0 - dx_c0 * inv_y0) * inv_y0;
                (p_c2, dx_c0 * inv_y0, dy_c2, gxx_c0 * inv_y0, gyy_c2, gxy_c2)
            } else {
                (price_c0, dx_c0, dy_c0, gxx_c0, gyy_c0, gxy_c0)
            };

        if ![price, delta_x, delta_y, gamma_xx, gamma_yy, cross_gamma_xy]
            .iter()
            .all(|v| v.all_lanes_finite())
        {
            return Err(FxTriangleError::NonFiniteOutput);
        }

        Ok(FxTriangleAdiReport {
            price,
            delta_x,
            delta_y,
            gamma_xx,
            gamma_yy,
            cross_gamma_xy,
            grid_cells: n2,
            time_steps_executed: steps.len(),
        })
    })
}

// =============================================================================
// Closed-Form Analytical Flat-Smile Benchmarks (Margrabe, Stulz, Quanto, Corridor)
// =============================================================================

/// Exact Margrabe (1978) exchange option price $P_0(T)\,\mathbb{E}^{\mathbb{Q}_0}[(w_X X_T - w_Y Y_T)_+]$
/// under flat volatilities $(\sigma_X, \sigma_Y)$ and constant correlation $\rho \in (-1, 1)$.
pub fn try_price_margrabe_closed_form<T: Real>(
    market: &FxTriangleMarket<T>,
    expiry: f64,
    sigma_x: T,
    sigma_y: T,
    rho: T,
    weight_x: T,
    weight_y: T,
) -> Result<T, FxTriangleError> {
    TapeScope::rollback_on_err(|| {
        market.validate()?;
        if !expiry.is_finite()
            || expiry <= 0.0
            || ![sigma_x, sigma_y, rho, weight_x, weight_y]
                .iter()
                .all(|v| v.all_lanes_finite())
            || sigma_x.val() <= 0.0
            || sigma_y.val() <= 0.0
            || rho.val().abs() >= 1.0
            || weight_x.val() <= 0.0
            || weight_y.val() <= 0.0
        {
            return Err(FxTriangleError::InvalidInput(
                "invalid inputs for Margrabe closed-form pricer",
            ));
        }
        let df_c0 = market.df_c0(expiry);
        let fa = weight_x * market.forward_x(expiry);
        let fb = weight_y * market.forward_y(expiry);
        let sig_z = (sigma_x * sigma_x + sigma_y * sigma_y - rho * sigma_x * sigma_y * 2.0)
            .max_val(T::from_f64(1e-18))
            .sqrt();
        let st = sig_z * expiry.sqrt();
        let d1 = (fa / fb).ln() / st + st * 0.5;
        let d2 = d1 - st;
        let px = df_c0 * (fa * d1.norm_cdf() - fb * d2.norm_cdf());
        if !px.all_lanes_finite() {
            return Err(FxTriangleError::NonFiniteOutput);
        }
        Ok(px)
    })
}

/// Exact Stulz (1982) closed-form bivariate-normal price for a dual-currency best-of or worst-of
/// rainbow call/put: $P_0(T)\,\mathbb{E}^{\mathbb{Q}_0}[\text{notional}\cdot(\pm(\mathrm{ext}(s_X X_T, s_Y Y_T) - K))_+]$.
#[allow(clippy::too_many_arguments)]
pub fn try_price_stulz_rainbow_closed_form<T: Real>(
    market: &FxTriangleMarket<T>,
    expiry: f64,
    sigma_x: T,
    sigma_y: T,
    rho: T,
    kind: RainbowKind,
    is_call: bool,
    scale_x: T,
    scale_y: T,
    strike: T,
    notional: T,
) -> Result<T, FxTriangleError> {
    TapeScope::rollback_on_err(|| {
        market.validate()?;
        if !expiry.is_finite()
            || expiry <= 0.0
            || ![sigma_x, sigma_y, rho, scale_x, scale_y, strike, notional]
                .iter()
                .all(|v| v.all_lanes_finite())
            || sigma_x.val() <= 0.0
            || sigma_y.val() <= 0.0
            || rho.val().abs() >= 1.0
            || scale_x.val() <= 0.0
            || scale_y.val() <= 0.0
            || strike.val() < 0.0
            || notional.val() < 0.0
        {
            return Err(FxTriangleError::InvalidInput(
                "invalid inputs for Stulz rainbow closed-form pricer",
            ));
        }
        let sqrt_t = expiry.sqrt();
        let df0 = market.df_c0(expiry);
        let fa = scale_x * market.forward_x(expiry);
        let fb = scale_y * market.forward_y(expiry);
        let sig_z = (sigma_x * sigma_x + sigma_y * sigma_y - rho * sigma_x * sigma_y * 2.0)
            .max_val(T::from_f64(1e-18))
            .sqrt();
        let sa_st = sigma_x * sqrt_t;
        let sb_st = sigma_y * sqrt_t;
        let sz_st = sig_z * sqrt_t;

        let delta1 = (fa / fb).ln() / sz_st + sz_st * 0.5;
        let delta2 = sz_st - delta1;
        let e_min = df0 * (fa * (-delta1).norm_cdf() + fb * (-delta2).norm_cdf());
        let e_max = df0 * (fa + fb) - e_min;

        let px = if strike.val() == 0.0 {
            match (kind, is_call) {
                (RainbowKind::WorstOf, true) => e_min - df0 * strike,
                (RainbowKind::BestOf, true) => e_max - df0 * strike,
                (_, false) => T::zero(),
            }
        } else {
            let gamma1 = (fa / strike).ln() / sa_st + sa_st * 0.5;
            let gamma2 = (fb / strike).ln() / sb_st + sb_st * 0.5;
            let rho1 = (rho * sigma_y - sigma_x) / sig_z;
            let rho2 = (rho * sigma_x - sigma_y) / sig_z;

            let c_min = df0
                * (fa * bivariate_normal_cdf(gamma1, -delta1, rho1)
                    + fb * bivariate_normal_cdf(gamma2, -delta2, rho2)
                    - strike * bivariate_normal_cdf(gamma1 - sa_st, gamma2 - sb_st, rho));

            let c_a = ql_vol::black76_price(fa, strike, sigma_x, T::from_f64(expiry), df0, true);
            let c_b = ql_vol::black76_price(fb, strike, sigma_y, T::from_f64(expiry), df0, true);
            let c_max = c_a + c_b - c_min;

            match (kind, is_call) {
                (RainbowKind::WorstOf, true) => c_min,
                (RainbowKind::BestOf, true) => c_max,
                (RainbowKind::WorstOf, false) => c_min + df0 * strike - e_min,
                (RainbowKind::BestOf, false) => c_max + df0 * strike - e_max,
            }
        };
        let res = notional * px;
        if !res.all_lanes_finite() {
            return Err(FxTriangleError::NonFiniteOutput);
        }
        Ok(res)
    })
}

/// Exact flat-smile closed-form price for a pure quanto cross-pair option on $Z_T = X_T / Y_T$
/// settled in $C_0$ at fixed contractual conversion rate `quanto_fx_rate`.
#[allow(clippy::too_many_arguments)]
pub fn try_price_quanto_cross_vanilla_closed_form<T: Real>(
    market: &FxTriangleMarket<T>,
    expiry: f64,
    sigma_x: T,
    sigma_y: T,
    rho: T,
    strike_z: T,
    is_call: bool,
    quanto_fx_rate: T,
    notional: T,
) -> Result<T, FxTriangleError> {
    TapeScope::rollback_on_err(|| {
        market.validate()?;
        if !expiry.is_finite()
            || expiry <= 0.0
            || ![sigma_x, sigma_y, rho, strike_z, quanto_fx_rate, notional]
                .iter()
                .all(|v| v.all_lanes_finite())
            || sigma_x.val() <= 0.0
            || sigma_y.val() <= 0.0
            || rho.val().abs() >= 1.0
            || strike_z.val() <= 0.0
            || quanto_fx_rate.val() <= 0.0
            || notional.val() < 0.0
        {
            return Err(FxTriangleError::InvalidInput(
                "invalid inputs for quanto cross closed-form pricer",
            ));
        }
        let df0 = market.df_c0(expiry);
        let sig_z = (sigma_x * sigma_x + sigma_y * sigma_y - rho * sigma_x * sigma_y * 2.0)
            .max_val(T::from_f64(1e-18))
            .sqrt();
        // Quanto drift adjustment under Q_0: -Cov(d ln Z, d ln Y)/dt = sigma_Y^2 - rho * sigma_X * sigma_Y.
        let quanto_adj = (sigma_y * sigma_y - rho * sigma_x * sigma_y) * expiry;
        let f_z_quanto = market.forward_z(expiry) * quanto_adj.exp();
        let px = notional
            * quanto_fx_rate
            * ql_vol::black76_price(
                f_z_quanto,
                strike_z,
                sig_z,
                T::from_f64(expiry),
                df0,
                is_call,
            );
        if !px.all_lanes_finite() {
            return Err(FxTriangleError::NonFiniteOutput);
        }
        Ok(px)
    })
}

/// Exact flat-smile bivariate-normal price for a dual-currency corridor digital paying
/// `notional` in $C_0$ iff $X_T \in [L_X, U_X]$ and $Y_T \in [L_Y, U_Y]$.
#[allow(clippy::too_many_arguments)]
pub fn try_price_corridor_digital_closed_form<T: Real>(
    market: &FxTriangleMarket<T>,
    expiry: f64,
    sigma_x: T,
    sigma_y: T,
    rho: T,
    lower_x: T,
    upper_x: T,
    lower_y: T,
    upper_y: T,
    notional: T,
) -> Result<T, FxTriangleError> {
    TapeScope::rollback_on_err(|| {
        market.validate()?;
        if !expiry.is_finite()
            || expiry <= 0.0
            || ![
                sigma_x, sigma_y, rho, lower_x, upper_x, lower_y, upper_y, notional,
            ]
            .iter()
            .all(|v| v.all_lanes_finite())
            || sigma_x.val() <= 0.0
            || sigma_y.val() <= 0.0
            || rho.val().abs() >= 1.0
            || lower_x.val() <= 0.0
            || upper_x.val() <= lower_x.val()
            || lower_y.val() <= 0.0
            || upper_y.val() <= lower_y.val()
            || notional.val() < 0.0
        {
            return Err(FxTriangleError::InvalidInput(
                "invalid inputs for corridor digital closed-form pricer",
            ));
        }
        let sqrt_t = expiry.sqrt();
        let fx = market.forward_x(expiry);
        let fy = market.forward_y(expiry);
        let sx_st = sigma_x * sqrt_t;
        let sy_st = sigma_y * sqrt_t;
        let ax_lo = ((lower_x / fx).ln() + sx_st * sx_st * 0.5) / sx_st;
        let ax_hi = ((upper_x / fx).ln() + sx_st * sx_st * 0.5) / sx_st;
        let ay_lo = ((lower_y / fy).ln() + sy_st * sy_st * 0.5) / sy_st;
        let ay_hi = ((upper_y / fy).ln() + sy_st * sy_st * 0.5) / sy_st;
        let prob = bivariate_normal_cdf(ax_hi, ay_hi, rho)
            - bivariate_normal_cdf(ax_lo, ay_hi, rho)
            - bivariate_normal_cdf(ax_hi, ay_lo, rho)
            + bivariate_normal_cdf(ax_lo, ay_lo, rho);
        let px = market.df_c0(expiry) * notional * prob;
        if !px.all_lanes_finite() {
            return Err(FxTriangleError::NonFiniteOutput);
        }
        Ok(px)
    })
}
