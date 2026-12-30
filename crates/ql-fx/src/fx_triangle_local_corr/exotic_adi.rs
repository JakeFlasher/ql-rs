//! 2D Backward Hundsdorfer–Verwer ADI PDE pricer (with Rannacher damping &
//! exact cell/step caps) for 3-currency FX triangle exotics, plus closed-form
//! flat-smile analytical benchmarks (Margrabe, Stulz rainbow, quanto cross,
//! and bivariate corridor digital).

use super::calibration::{CalibratedFxTriangleLocalCorr, validate_calibrated_surface};
use super::{
    AdiOps2D, AdiWorkspace2D, FX_TRIANGLE_HV_THETA, FxTriangleError, FxTriangleMarket,
    MAX_TRIANGLE_GRID_CELLS, MAX_TRIANGLE_TIME_STEPS, TerminalLeg, TridiagOp1D,
    asymmetric_sinh_grid, build_time_knots, cash_product, central_first_deriv_weights,
    checked_grid_cells, exp_fitted_backward_stencil, intrinsic, martingale_backward_stencil,
    symmetric_sinh_grid,
};
use crate::fx_slv_tarf_adi::quadratic_stencil;
use ql_ad::{Real, TapeScope};
use ql_math::scaled_math::log_ratio;
use ql_math::{bivariate_lognormal_rectangle_cdf, correlated_difference_std_dev};
use ql_vol::two_asset::rainbow::{RainbowKind as StulzKind, StulzRainbowEngine};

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
                            .any(|&t| !t.is_finite() || t <= 0.0 || t > expiry + 1e-12 * expiry)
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

    // A very narrow volatility mesh is useful at a kink. On a smooth,
    // nonzero payoff, shrinking past the strike distance magnifies roundoff
    // in the spatial Greeks. Leave caller-fixed mesh widths intact.
    fn pricing_span(&self, fx: f64, fy: f64, fz: f64, y0: f64) -> f64 {
        let gap = |f: f64, k: f64| {
            if k > 0. && f > 0. {
                log_ratio(f, k).abs().min(super::MIN_FIXED_HALF_WIDTH)
            } else {
                super::MIN_FIXED_HALF_WIDTH
            }
        };
        match *self {
            Self::LegXVanilla { strike, .. } => gap(fx, strike.val()),
            Self::LegYVanilla { strike, .. } => gap(fy, strike.val()),
            Self::CrossPairVanilla { strike_z, .. } | Self::CrossPairKnockOut { strike_z, .. } => {
                gap(fz, strike_z.val())
            }
            Self::MargrabeExchange { weight_x, weight_y } => {
                gap(weight_x.val() * fx, weight_y.val() * fy)
            }
            Self::CompositeFxBasket {
                weight_x,
                weight_y,
                strike,
                ..
            } => gap(weight_x.val() * fx + weight_y.val() * fy, strike.val()),
            Self::QuantoCrossBasket {
                weight_z,
                weight_y,
                strike,
                ..
            } => gap(
                weight_z.val() * fz + weight_y.val() * (fy / y0),
                strike.val(),
            ),
            Self::DualCurrencyRainbow {
                scale_x,
                scale_y,
                strike,
                ..
            } => {
                let (a, b) = (scale_x.val() * fx, scale_y.val() * fy);
                gap(a, strike.val())
                    .min(gap(b, strike.val()))
                    .min(gap(a, b))
            }
            Self::DualCurrencyCorridorDigital {
                lower_x,
                upper_x,
                lower_y,
                upper_y,
                ..
            } => gap(fx, lower_x.val())
                .min(gap(fx, upper_x.val()))
                .min(gap(fy, lower_y.val()))
                .min(gap(fy, upper_y.val())),
        }
    }

    /// Evaluate pointwise terminal cashflow in domestic currency $C_0$ at $(X_T, Y_T, Z_T)$
    /// (excluding barrier status for knock-outs, handled separately).
    #[inline]
    pub(super) fn terminal_cashflow_c0(
        &self,
        x: TerminalLeg<T>,
        y: TerminalLeg<T>,
        fwd_z: T,
        y0: T,
    ) -> T {
        let (zero, one) = (T::zero(), T::one());
        let cross = |k: T, call| intrinsic(x.weighted(one, y, -k, zero), call);
        match *self {
            Self::LegXVanilla { strike, is_call } => intrinsic(x.gap(strike), is_call),
            Self::LegYVanilla { strike, is_call } => intrinsic(y.gap(strike), is_call),
            Self::CrossPairVanilla {
                strike_z, is_call, ..
            } => cross(strike_z, is_call),
            Self::CrossPairKnockOut {
                strike_z,
                is_call,
                notional,
                ..
            } => notional * cross(strike_z, is_call),
            Self::MargrabeExchange { weight_x, weight_y } => {
                x.weighted(weight_x, y, -weight_y, zero).max_val(zero)
            }
            Self::DualCurrencyRainbow {
                kind,
                is_call,
                scale_x,
                scale_y,
                strike,
                notional,
            } => {
                let xa = scale_x * x.value;
                let yb = scale_y * y.value;
                let a = x.scaled_gap(scale_x, strike);
                let b = y.scaled_gap(scale_y, strike);
                let gap = if xa.val() == yb.val() {
                    match kind {
                        RainbowKind::BestOf => a.max_val(b),
                        RainbowKind::WorstOf => a.min_val(b),
                    }
                } else if (xa.val() > yb.val()) == matches!(kind, RainbowKind::BestOf) {
                    a
                } else {
                    b
                };
                notional * intrinsic(gap, is_call)
            }
            Self::CompositeFxBasket {
                weight_x,
                weight_y,
                strike,
                is_call,
                notional,
            } => notional * intrinsic(x.weighted(weight_x, y, weight_y, strike), is_call),
            Self::QuantoCrossBasket {
                weight_z,
                weight_y,
                strike,
                is_call,
                quanto_fx_rate,
                notional,
            } => {
                let z = TerminalLeg::new(fwd_z, x.log_move - y.log_move);
                if !z.value.all_lanes_finite() {
                    return z.value;
                }
                let ratio = TerminalLeg {
                    base: y.base / y0,
                    value: y.value / y0,
                    log_move: y.log_move,
                };
                let gap = z.weighted(weight_z, ratio, weight_y, strike);
                cash_product(notional, quanto_fx_rate, intrinsic(gap, is_call))
            }
            Self::DualCurrencyCorridorDigital {
                lower_x,
                upper_x,
                lower_y,
                upper_y,
                notional,
            } => {
                if x.gap(lower_x).val() >= 0.
                    && x.gap(upper_x).val() <= 0.
                    && y.gap(lower_y).val() >= 0.
                    && y.gap(upper_y).val() <= 0.
                {
                    notional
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

/// Evaluate $(u, u_x, u_y, u_{xx}, u_{yy}, u_{xy})$ via 2D biquadratic Lagrange interpolation.
fn interp_2d_with_hessian<T: Real>(
    x_nodes: &[f64],
    y_nodes: &[f64],
    u: &[T],
    x: T,
    y: T,
) -> (T, T, T, T, T, T) {
    let ny = y_nodes.len();
    let stencil = |nodes: &[f64], x: T, unit: f64| {
        if unit == 1. {
            return quadratic_stencil(nodes, x);
        }
        let relative: Vec<_> = nodes.iter().map(|n| n / unit).collect();
        quadratic_stencil(&relative, x / unit)
    };
    let (hx, hy) = (super::axis_unit(x_nodes), super::axis_unit(y_nodes));
    let (ix, lx, dlx, d2lx) = stencil(x_nodes, x, hx);
    let (jy, ly, dly, d2ly) = stencil(y_nodes, y, hy);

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
            let vx = v - u[ix * ny + jy + b - 1];
            let vy = v - u[row + jy];
            ux += vx * dlx[a] * ly[b];
            uy += vy * lx[a] * dly[b];
            uxx += vx * d2lx[a] * ly[b];
            uyy += vy * lx[a] * d2ly[b];
            uxy += (vx - (u[row + jy] - u[ix * ny + jy])) * dlx[a] * dly[b];
        }
    }
    (
        val,
        ux / hx,
        uy / hy,
        uxx / hx / hx,
        uyy / hy / hy,
        uxy / hx / hy,
    )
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

// A zero Dirichlet value inside a cell determines the ghost node by
// linear interpolation. Use the same extension in both Y derivatives.
#[derive(Clone, Copy)]
struct AbsorbingEdge<T> {
    inner: usize,
    outer: usize,
    weight: T,
}

struct BwdTriangleStepOps<'a, T: Real> {
    live: std::ops::Range<usize>,
    edge: Option<AbsorbingEdge<T>>,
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
        let (cm, cp) = martingale_backward_stencil(hm, hp, sig[i]);
        op.lower[i] = cm;
        op.diag[i] = -(cm + cp);
        op.upper[i] = cp;
    }
}

fn build_bwd_op_y<T: Real>(
    live: &std::ops::Range<usize>,
    edge: Option<AbsorbingEdge<T>>,
    nodes: &[f64],
    sig: &[T],
    mu_y: T,
    is_martingale_y: bool,
    op: &mut TridiagOp1D<T>,
) {
    let n = nodes.len();
    op.clear();
    for j in live.start.max(1)..live.end.min(n - 1) {
        let km = nodes[j] - nodes[j - 1];
        let kp = nodes[j + 1] - nodes[j];
        let (cm, cp) = if is_martingale_y {
            martingale_backward_stencil(km, kp, sig[j])
        } else {
            let diff = sig[j] * sig[j];
            let drift = mu_y - diff * 0.5;
            exp_fitted_backward_stencil(km, kp, drift, diff)
        };
        op.lower[j] = cm;
        op.diag[j] = -(cm + cp);
        op.upper[j] = cp;
    }
    if let Some(e) = edge {
        let j = e.inner;
        let rate = if e.outer < j {
            op.lower[j]
        } else {
            op.upper[j]
        };
        op.diag[j] -= rate * e.weight;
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
        // Only a continuous barrier prescribes both Y boundaries. The
        // unconstrained X direction continues to evolve at the Y edges.
        let pad = usize::from(!self.is_martingale_y);
        for j in pad..ny - pad {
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
            &self.live,
            self.edge,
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
        let hx = super::axis_unit(self.x_grid);
        let hy = super::axis_unit(self.y_grid);
        for i in 1..nx - 1 {
            let ax = self.dx_w[i];
            let sx = sig_x[i] / hx;
            for j in self.live.start.max(1)..self.live.end.min(ny - 1) {
                let ay = self.dy_w[j];
                let mut center = T::from_f64(ay[1]);
                if let Some(e) = self.edge
                    && e.inner == j
                {
                    center -= e.weight * ay[e.outer + 1 - j];
                }
                let mut dxy = T::zero();
                for (pi, &axi) in ax.iter().enumerate() {
                    if axi == 0.0 {
                        continue;
                    }
                    let row = (i + pi - 1) * ny;
                    let mut dy_val = u[row + j - 1] * ay[0] + u[row + j + 1] * ay[2];
                    if ay[1] != 0.0 || self.edge.is_some() {
                        dy_val += u[row + j] * center;
                    }
                    dxy += dy_val * axi;
                }
                let idx = i * ny + j;
                a0[idx] = rho[idx] * sx * (sig_y[j] / hy) * dxy;
            }
        }
    }

    fn sweep_1(&mut self, rhs: &[T], out: &mut [T], s: f64) {
        let (nx, ny) = (self.x_grid.len(), self.y_grid.len());
        build_bwd_op_x(self.x_grid, self.sig_x_1, self.op_x);
        let pad = usize::from(!self.is_martingale_y);
        if pad != 0 {
            for i in 0..nx {
                out[i * ny] = rhs[i * ny];
                out[i * ny + ny - 1] = rhs[i * ny + ny - 1];
            }
        }
        for j in pad..ny - pad {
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
        build_bwd_op_y(
            &self.live,
            self.edge,
            self.y_grid,
            self.sig_y_1,
            self.mu_y,
            self.is_martingale_y,
            self.op_y,
        );
        self.op_y.solve_implicit(rhs, s, out, self.c_sc);
    }
}

/// Backward stepping schedule returned by [`build_backward_schedule`].
struct BackwardSchedule {
    /// `(t_from, t_to, is_rannacher, reset_barrier_at_t_to)` in backward order.
    steps: Vec<(f64, f64, bool, bool)>,
    /// True iff a discrete observation falls on (or merged into) `t = 0.0`.
    obs_at_zero: bool,
    /// True iff a discrete observation falls on (or merged into) `t = expiry`.
    obs_at_expiry: bool,
}

/// Build the backward time schedule (sorted increasing in physical time `[0, ..., expiry]`)
/// incorporating any discrete barrier observation times and Rannacher damping half-steps.
fn build_backward_schedule(
    knots: &[(f64, bool)],
    rannacher_steps: usize,
    max_time_steps: usize,
) -> Result<BackwardSchedule, FxTriangleError> {
    let obs_at_zero = knots.first().is_some_and(|k| k.1);
    let obs_at_expiry = knots.last().is_some_and(|k| k.1);

    let mut steps = Vec::new();
    let mut rann_remaining = rannacher_steps;
    for seg in (1..knots.len()).rev() {
        let t_hi = knots[seg].0;
        let t_lo = knots[seg - 1].0;
        let hit_obs_at_lo = seg > 1 && knots[seg - 1].1;
        let t_mid = t_hi.midpoint(t_lo);
        if rann_remaining > 0 && t_mid > t_lo && t_mid < t_hi {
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

impl BackwardSchedule {
    // Allocate one diffusion step per crossed grid line on each linear
    // segment of log(H/F). Project at each original knot, including extrema.
    fn track_wall(
        &mut self,
        grid: &[f64],
        mark: impl Fn(f64) -> f64,
        cap: usize,
    ) -> Result<(), FxTriangleError> {
        let index = |t| {
            let b = mark(t);
            grid.partition_point(|&y| y < b)
        };
        let mut split = Vec::with_capacity(self.steps.len());
        for &(from, to, rann, _) in &self.steps {
            let n = index(from).abs_diff(index(to)).max(1);
            if n > cap - split.len() {
                return Err(FxTriangleError::InvalidInput(
                    "moving barrier exceeds max_time_steps",
                ));
            }
            let mut start = from;
            for i in 1..=n {
                let end = if i == n {
                    to
                } else {
                    from - (from - to) * (i as f64 / n as f64)
                };
                if start <= end {
                    return Err(FxTriangleError::InvalidInput(
                        "time grid cannot resolve moving barrier",
                    ));
                }
                split.push((start, end, rann, i == n && to > 0.));
                start = end;
            }
        }
        self.steps = split;
        self.obs_at_expiry = true;
        Ok(())
    }
}

// Under the pivot measure the ratio is a martingale in forward units.
// Convexity bounds the time value by Black with an upper bound w on the
// total width. At u ≤ w the Black vega per unit width is
// sqrt(A B) φ(log(A/B)/u) exp(−u²/8). Omitting the last factor and
// integrating bounds time value by sqrt(A B) w [φ(z) − z Φ(−z)],
// z = |log(A/B)|/w. Use the fourth Mills convergent for a conservative
// guard that avoids cancellation in the tails.
fn exchange_time_value_cap<T: Real>(
    cal: &CalibratedFxTriangleLocalCorr<T>,
    fx: f64,
    fy: f64,
    wx: f64,
    wy: f64,
) -> f64 {
    use ql_ad::ScaledJetCoeff;
    use ql_math::scaled_math::{scaled_ln, scaled_sqrt};
    let range = |s: &[Vec<T>]| {
        s.iter()
            .flatten()
            .fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], x| {
                [lo.min(x.val()), hi.max(x.val())]
            })
    };
    // The squared difference volatility is convex in the two leg vols
    // and decreases in rho, so the four corners bound every interpolation.
    let rho = range(&cal.rho_loc_slices)[0];
    let (xs, ys) = (range(&cal.sig_x_slices), range(&cal.sig_y_slices));
    let mut width = 0.0_f64;
    let root_t = cal.expiry.sqrt();
    for x in xs {
        for y in ys {
            width = width.max(correlated_difference_std_dev(x * root_t, y * root_t, rho));
        }
    }
    let a = ScaledJetCoeff::from_f64(wx) * fx;
    let b = ScaledJetCoeff::from_f64(wy) * fy;
    let cap = a.to_f64().min(b.to_f64());
    if !width.is_finite() || width <= 0. {
        return cap;
    }
    let z = scaled_ln(a / b).to_f64() / width;
    let q = z * z;
    // E[(N-z)₊⁴] ≥ 0 implies φ(z) − z Φ(−z) ≤ φ(z)(q+3)/(q²+6q+3).
    let factor = ql_math::norm_pdf(0.) / (1. + q * (1. + 2. / (q + 3.)));
    let upper = ScaledJetCoeff::from_log_product(factor, -0.5 * q);
    cap.min((scaled_sqrt(a * b) * width * upper).to_f64())
}

/// Price a dual-currency / 3-currency FX triangle exotic via 2D backward Hundsdorfer–Verwer ADI PDE
/// with Rannacher damping, exact cell/step caps, and full `<T: Real>` AD support.
/// Continuous barriers include carry knots and may require additional steps
/// to resolve fast moves. A negative price, a material violation of a convex
/// payoff's forward floor or excess exchange time value returns a calibration error.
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
        let knots = build_time_knots(&cal.market, expiry, cfg.nt, payoff, cfg.max_time_steps)?;
        let mut schedule =
            build_backward_schedule(&knots, cfg.rannacher_steps, cfg.max_time_steps)?;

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
        if ![df_c0, fwd_x_t, fwd_y_t]
            .iter()
            .all(|v| v.all_lanes_finite() && v.val() > 0.)
        {
            return Err(FxTriangleError::NonFiniteOutput);
        }
        let y0 = cal.market.spot_y;

        let half_x = (-cal.x_grid[0]).max(*cal.x_grid.last().unwrap());
        let calibrated_half_y = (-cal.y_grid[0]).max(*cal.y_grid.last().unwrap());
        let span = payoff.pricing_span(fwd_x_t.val(), fwd_y_t.val(), fwd_z_t.val(), y0.val());
        let x_grid = if nx == cal.nx() && half_x >= span {
            cal.x_grid.clone()
        } else {
            symmetric_sinh_grid(nx, half_x.max(span), 0.12 * half_x.max(span))
        };

        let half_y = calibrated_half_y.max(span);
        let mut fixed_wall = None;
        let mut moving_wall = None;
        let mut eval_y = T::zero();
        let y_grid = if let FxTrianglePayoff::CrossPairKnockOut {
            barrier_y,
            barrier_dir,
            monitoring: TriangleBarrierMonitoring::Continuous,
            ..
        } = payoff
        {
            let wall = (*barrier_y, *barrier_dir);
            let max_vol = cal
                .sig_y_slices
                .iter()
                .flatten()
                .map(|s| s.val())
                .fold(0., f64::max);
            let width = max_vol * expiry.sqrt();
            let span = half_y.min(8. * width);
            let market = cal.market.to_primal();
            let mark = |t| log_ratio(barrier_y.val(), market.forward_y(t));
            let mut closest = f64::INFINITY;
            let mut moving = false;
            for &(from, to, _, _) in &schedule.steps {
                let (a, b) = (mark(from), mark(to));
                if !a.is_finite() || !b.is_finite() {
                    return Err(FxTriangleError::NonFiniteOutput);
                }
                let distance = match barrier_dir {
                    FxTriangleKnockOutDirection::UpAndOut => a.min(b),
                    FxTriangleKnockOutDirection::DownAndOut => -a.max(b),
                };
                closest = closest.min(distance);
                moving |= (a - b).abs() > max_vol * (from - to).sqrt();
            }
            if moving {
                // In convection-dominated intervals use y = ln(Y/F), with
                // the absorbing wall at ln(H/F). Keep the closest approach
                // and the surviving side of a crossed barrier on the mesh.
                moving_wall = Some(wall);
                let half = span.max(width - closest).max(half_y.min(closest.abs()));
                let scale = if half > 8. * width {
                    0.12 * half
                } else {
                    0.2 * width
                };
                let grid = symmetric_sinh_grid(ny, half, scale);
                schedule.track_wall(&grid, mark, cfg.max_time_steps)?;
                grid
            } else {
                // In ln(Y/H) the wall stays at zero. Size the near-wall
                // transition layer from the diffusion, even for tiny widths.
                fixed_wall = Some(wall);
                eval_y = log_ratio(y0, *barrier_y);
                let radius = eval_y.val().abs() + half_y.min(span.max(eval_y.val().abs()));
                let (lo, hi) = match barrier_dir {
                    FxTriangleKnockOutDirection::UpAndOut => (-radius, 0.),
                    FxTriangleKnockOutDirection::DownAndOut => (0., radius),
                };
                asymmetric_sinh_grid(ny, lo, hi, 0.5 * eval_y.val(), 0.25 * radius)
            }
        } else if ny == cal.ny() && calibrated_half_y >= span {
            cal.y_grid.clone()
        } else {
            symmetric_sinh_grid(ny, half_y, 0.12 * half_y)
        };
        let is_martingale_y = fixed_wall.is_none();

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
                let lx = log_ratio(*lower_x, fwd_x_t);
                let ux = log_ratio(*upper_x, fwd_x_t);
                let ly = log_ratio(*lower_y, fwd_y_t);
                let uy = log_ratio(*upper_y, fwd_y_t);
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
                let base_y = fixed_wall.map_or(fwd_y_t, |(barrier, _)| barrier);
                for (i, &xi) in x_grid.iter().enumerate() {
                    let x = TerminalLeg::new(fwd_x_t, xi);
                    let row = i * ny;
                    for (j, &yj) in y_grid.iter().enumerate() {
                        let y = TerminalLeg::new(base_y, yj);
                        if !x.value.all_lanes_finite() || !y.value.all_lanes_finite() {
                            return Err(FxTriangleError::NonFiniteOutput);
                        }
                        let val = payoff.terminal_cashflow_c0(x, y, fwd_z_t, y0);
                        if !val.all_lanes_finite() {
                            return Err(FxTriangleError::NonFiniteOutput);
                        }
                        u[row + j] = val;
                    }
                }
            }
        }

        // Enforce continuous barrier boundary condition (Dirichlet = 0) at terminal time.
        if let Some((_, dir)) = fixed_wall {
            let j_bar = match dir {
                FxTriangleKnockOutDirection::UpAndOut => ny - 1,
                FxTriangleKnockOutDirection::DownAndOut => 0,
            };
            for i in 0..nx {
                u[i * ny + j_bar] = T::zero();
            }
        }

        // Project a barrier at an observation or a moving-wall knot.
        let apply_barrier = |u_plane: &mut [T], t_obs: f64| {
            if let FxTrianglePayoff::CrossPairKnockOut {
                barrier_y,
                barrier_dir,
                ..
            } = payoff
            {
                let y_bar = log_ratio(*barrier_y, cal.market.forward_y(t_obs));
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

        if schedule.obs_at_expiry {
            apply_barrier(&mut u, expiry);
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

        // Match the forward solver’s normalized time and widths.
        let sqrt_t = expiry.sqrt();
        let fill_coeffs = |t_val: f64, sx_out: &mut [T], sy_out: &mut [T], rho_out: &mut [T]| {
            // The orthogonal generator vanishes on a single-leg payoff.
            if !matches!(payoff, FxTrianglePayoff::LegYVanilla { .. }) {
                for (i, &xi) in x_grid.iter().enumerate() {
                    sx_out[i] = cal.local_vol_x(t_val, xi) * sqrt_t;
                }
            }
            if matches!(payoff, FxTrianglePayoff::LegXVanilla { .. }) {
                return;
            }
            if let Some((barrier_y, _)) = fixed_wall {
                let shift_y = log_ratio(barrier_y, cal.market.forward_y(t_val));
                for (j, &uj) in y_grid.iter().enumerate() {
                    let y_log_fwd = shift_y + uj;
                    sy_out[j] = cal.local_vol_y_real(t_val, y_log_fwd) * sqrt_t;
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
                    sy_out[j] = cal.local_vol_y(t_val, yj) * sqrt_t;
                }
                if matches!(payoff, FxTrianglePayoff::LegYVanilla { .. }) {
                    return;
                }
                for (i, &xi) in x_grid.iter().enumerate() {
                    let row = i * ny;
                    for (j, &yj) in y_grid.iter().enumerate() {
                        rho_out[row + j] = cal.local_corr(t_val, xi - yj);
                    }
                }
            }
        };

        for &(t_from, t_to, is_rann, reset_barrier) in &steps {
            let h = (t_from - t_to) / expiry;
            if h <= 0. {
                return Err(FxTriangleError::InvalidInput(
                    "time grid cannot resolve step",
                ));
            }
            fill_coeffs(t_from, &mut sig_x_0, &mut sig_y_0, &mut rho_0);
            fill_coeffs(t_to, &mut sig_x_1, &mut sig_y_1, &mut rho_1);
            let mu_y = if is_martingale_y {
                T::zero()
            } else {
                log_ratio(cal.market.forward_y(t_from), cal.market.forward_y(t_to)) / h
            };

            let mut live = 0..ny;
            let mut edge = None;
            if let Some((barrier_y, dir)) = moving_wall {
                let mark = log_ratio(barrier_y, cal.market.forward_y(t_to.midpoint(t_from)));
                let b = mark.val();
                match dir {
                    FxTriangleKnockOutDirection::UpAndOut => {
                        live.end = y_grid.partition_point(|&y| y < b)
                    }
                    FxTriangleKnockOutDirection::DownAndOut => {
                        live.start = y_grid.partition_point(|&y| y <= b)
                    }
                }
                if !mark.all_lanes_finite() {
                    return Err(FxTriangleError::NonFiniteOutput);
                }
                let make_edge = |inner: usize, outer: usize| AbsorbingEdge {
                    inner,
                    outer,
                    weight: (T::from_f64(y_grid[outer]) - mark) / (mark - y_grid[inner]),
                };
                if live.start > 0 && live.start < ny - 1 {
                    edge = Some(make_edge(live.start, live.start - 1));
                } else if live.end > 1 && live.end < ny {
                    edge = Some(make_edge(live.end - 1, live.end));
                }
                for row in u.chunks_exact_mut(ny) {
                    row[..live.start].fill(T::zero());
                    row[live.end..].fill(T::zero());
                }
            }

            let mut ops = BwdTriangleStepOps {
                live,
                edge,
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
            if let Some((barrier_y, dir)) = fixed_wall {
                let fwd_ratio_y = fwd_y_t / cal.market.forward_y(t_to);
                let (j_bar, j_far) = match dir {
                    FxTriangleKnockOutDirection::UpAndOut => (ny - 1, 0),
                    FxTriangleKnockOutDirection::DownAndOut => (0, ny - 1),
                };
                let y = TerminalLeg::new(barrier_y * fwd_ratio_y, y_grid[j_far]);
                for (i, &xi) in x_grid.iter().enumerate() {
                    let x = TerminalLeg::new(fwd_x_t, xi);
                    if !x.value.all_lanes_finite() || !y.value.all_lanes_finite() {
                        return Err(FxTriangleError::NonFiniteOutput);
                    }
                    let far_val = payoff.terminal_cashflow_c0(x, y, fwd_z_t, y0);
                    if !far_val.all_lanes_finite() {
                        return Err(FxTriangleError::NonFiniteOutput);
                    }
                    u[i * ny + j_bar] = T::zero();
                    u[i * ny + j_far] = far_val;
                }
            }

            if reset_barrier {
                apply_barrier(&mut u, t_to);
            }
        }

        let (u0, ux, uy, uxx, uyy, uxy) =
            interp_2d_with_hessian(&x_grid, &y_grid, &u, T::zero(), eval_y);
        let x0 = cal.market.spot_x;
        let price_c0 = df_c0 * u0;
        let dx_c0 = (df_c0 * ux) / x0;
        let dy_c0 = (df_c0 * uy) / y0;
        let gxx_c0 = df_c0 * (uxx - ux) / x0 / x0;
        let gyy_c0 = df_c0 * (uyy - uy) / y0 / y0;
        let gxy_c0 = df_c0 * uxy / x0 / y0;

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

        // Jensen catches negative calls and corresponding puts below
        // intrinsic. Allow 32 eps per step relative to each primal bound.
        // Leave prices and derivative lanes untouched.
        let lower = match payoff {
            FxTrianglePayoff::LegXVanilla { .. }
            | FxTrianglePayoff::LegYVanilla { .. }
            | FxTrianglePayoff::CrossPairVanilla { .. }
            | FxTrianglePayoff::MargrabeExchange { .. }
            | FxTrianglePayoff::CompositeFxBasket { .. }
            | FxTrianglePayoff::DualCurrencyRainbow {
                kind: RainbowKind::BestOf,
                is_call: true,
                ..
            }
            | FxTrianglePayoff::DualCurrencyRainbow {
                kind: RainbowKind::WorstOf,
                is_call: false,
                ..
            } => {
                let x = TerminalLeg::new(fwd_x_t.val(), 0.);
                let y = TerminalLeg::new(fwd_y_t.val(), 0.);
                payoff
                    .to_primal()
                    .terminal_cashflow_c0(x, y, fwd_z_t.val(), y0.val())
            }
            _ => 0.,
        };
        let cap = |wx, wy| exchange_time_value_cap(cal, fwd_x_t.val(), fwd_y_t.val(), wx, wy);
        let max_time_value = match payoff {
            FxTrianglePayoff::CrossPairVanilla { strike_z, .. } => cap(1., strike_z.val()),
            FxTrianglePayoff::MargrabeExchange { weight_x, weight_y } => {
                cap(weight_x.val(), weight_y.val())
            }
            _ => f64::INFINITY,
        };
        let eps = 32. * f64::EPSILON * (steps.len() + 1) as f64;
        let time_value = u0.val() - lower;
        if !lower.is_finite()
            || u0.val() < 0.
            || time_value < -eps * lower
            || time_value - max_time_value > eps * lower.max(max_time_value)
        {
            return Err(FxTriangleError::CalibrationFailed(
                "ADI price violates payoff bounds on this grid",
            ));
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
        // Price the exchange of prepaid legs. The domestic discount factor
        // cancels exactly, and separate weights retain sub-tick intrinsic value.
        let prepaid = |spot: T, weight: T, curve: &super::FxTriangleDiscountCurve<T>| {
            if let super::FxTriangleDiscountCurve::FlatRate(r) = curve
                && r.val().abs() * expiry > 700.
            {
                // Both prepaid factors stay in range even when DF alone
                // would underflow or overflow before multiplication.
                let root = ((spot.ln() + weight.ln() - *r * expiry) * 0.5).exp();
                return (root, root);
            }
            let df = curve.discount_factor(expiry);
            if (weight.val() * df.val()).is_normal() {
                (spot, weight * df)
            } else if (spot.val() * df.val()).is_normal() {
                (spot * df, weight)
            } else {
                (spot * weight, df)
            }
        };
        let (x, wx) = prepaid(market.spot_x, weight_x, &market.curve_c1_base);
        let (y, wy) = prepaid(market.spot_y, weight_y, &market.curve_c2_pivot);
        let px = ql_vol::TwoAssetLaw {
            means: [x, y],
            weights: [wx, -wy],
            annual_vols: [sigma_x, sigma_y],
            spread: T::zero(),
            expiry,
            correlation: rho,
            model: ql_vol::TwoAssetModel::ShiftedLognormal {
                shifts: [T::zero(); 2],
            },
        }
        .price(T::zero(), true, false, Default::default())
        .map_err(|_| FxTriangleError::NonFiniteOutput)?
        .option_rate;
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
        let side = match (kind, is_call) {
            (RainbowKind::WorstOf, true) => StulzKind::CallOnMin,
            (RainbowKind::BestOf, true) => StulzKind::CallOnMax,
            (RainbowKind::WorstOf, false) => StulzKind::PutOnMin,
            (RainbowKind::BestOf, false) => StulzKind::PutOnMax,
        };
        // In forward units both carries and the pricing rate are zero.
        let px = StulzRainbowEngine::price(
            scale_x * market.forward_x(expiry),
            scale_y * market.forward_y(expiry),
            strike,
            T::zero(),
            T::zero(),
            T::zero(),
            sigma_x,
            sigma_y,
            rho,
            T::from_f64(expiry),
            side,
        );
        let res = cash_product(market.df_c0(expiry), px, notional);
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
        let sig_z = correlated_difference_std_dev(sigma_x, sigma_y, rho);
        // Under Q₀ the quanto drift is −Cov(d ln Z, d ln Y)/dt.
        let sqrt_t = expiry.sqrt();
        let quanto_adj = ((-rho).mul_add(sigma_x, sigma_y) * sqrt_t) * (sigma_y * sqrt_t);
        let f_z_quanto = market.forward_z(expiry) * quanto_adj.exp();
        let px = cash_product(
            notional,
            quanto_fx_rate,
            ql_vol::black76_price(
                f_z_quanto,
                strike_z,
                sig_z,
                T::from_f64(expiry),
                df0,
                is_call,
            ),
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
        let prob = bivariate_lognormal_rectangle_cdf(
            [lower_x, lower_y],
            [upper_x, upper_y],
            [market.forward_x(expiry), market.forward_y(expiry)],
            [sigma_x * sqrt_t, sigma_y * sqrt_t],
            rho,
        )
        .map_err(|_| FxTriangleError::NonFiniteOutput)?;
        let px = cash_product(market.df_c0(expiry), notional, prob);
        if !px.all_lanes_finite() {
            return Err(FxTriangleError::NonFiniteOutput);
        }
        Ok(px)
    })
}
