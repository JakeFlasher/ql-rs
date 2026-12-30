//! Andersen--Lake high-precision American option engines (`QdPlusAmericanEngine`
//! and `QdFpAmericanEngine`).
//!
//! Implements the Li (2009) QD+ exercise-boundary initializer and the Andersen,
//! Lake & Offengenden (2015) / Andersen & Lake (2021) Chebyshev collocation
//! fixed-point integral equation engines (`FP_A` and `FP_B`) across positive,
//! zero, single-boundary negative, and coupled double-boundary negative rates
//! and dividend yields.

mod double_boundary;

use ql_ad::{Real, try_ift_lift_1d};
use ql_instruments::{OptionType, deterministic_american_price};
use ql_math::quadrature::gauss_legendre;
use ql_math::scaled_math::{frexp, mul_ratio, scalbn};
use ql_vol::black_scholes_price;
use thiserror::Error;

const FRAC_1_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum QdAmericanError {
    #[error("invalid American option input: {0}")]
    InvalidInput(&'static str),
    /// Legacy compatibility variant; coupled double-boundary American regimes
    /// (`q < r < 0` for puts, `r < q < 0` for calls) are solved via Andersen--Lake
    /// coupled `QD-FP` / `QD+`.
    #[error(
        "legacy compatibility variant: double-boundary American regimes (q < r < 0 for put, r < q < 0 for call) are solved via coupled QD-FP / QD+"
    )]
    UnsupportedDoubleBoundary,
    #[error("QD American numerical failure: {0}")]
    NumericalFailure(&'static str),
}

/// 1-D root solver used by `QdPlusAmericanEngine` at each Chebyshev node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QdSolverType {
    Brent,
    Newton,
    Ridder,
    #[default]
    Halley,
    SuperHalley,
}

/// Configuration for the QD+ American option engine (`QdPlusAmericanEngine`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QdPlusConfig {
    pub interpolation_points: usize,
    pub solver_type: QdSolverType,
    pub eps: f64,
    pub max_iter: Option<usize>,
}

impl Default for QdPlusConfig {
    fn default() -> Self {
        Self {
            interpolation_points: 8,
            solver_type: QdSolverType::Halley,
            eps: 1e-6,
            max_iter: None,
        }
    }
}

impl QdPlusConfig {
    fn effective_max_iter(self) -> usize {
        self.max_iter.unwrap_or(match self.solver_type {
            QdSolverType::Brent | QdSolverType::Newton | QdSolverType::Ridder => 100,
            QdSolverType::Halley | QdSolverType::SuperHalley => 10,
        })
    }

    fn validate(self) -> Result<(), QdAmericanError> {
        if self.interpolation_points < 2 {
            return Err(QdAmericanError::InvalidInput(
                "at least two Chebyshev interpolation points are required",
            ));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(QdAmericanError::InvalidInput(
                "solver/quadrature tolerance eps must be positive and finite",
            ));
        }
        if self.effective_max_iter() == 0 {
            return Err(QdAmericanError::InvalidInput("max_iter must be at least 1"));
        }
        Ok(())
    }
}

/// Integral equation formulation for `QdFpAmericanEngine`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QdFpEquation {
    FpA,
    FpB,
    #[default]
    Auto,
}

/// Quadrature and collocation iteration scheme `(l, m, n)` for `QdFpAmericanEngine`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum QdFpScheme {
    /// QuantLib `fastScheme()`: Gauss--Legendre `(l=7, m=2, n=7, p=27)`.
    Fast,
    /// QuantLib `accurateScheme()`: Gauss--Legendre FP + tanh-sinh price `(l=25, m=5, n=13, eps=1e-8)`.
    #[default]
    Accurate,
    /// QuantLib `highPrecisionScheme()`: tanh-sinh FP + tanh-sinh price `(m=10, n=30, eps=1e-10)`.
    HighPrecision,
    /// Explicit Gauss--Legendre `(l, m, n)-p` scheme.
    Legendre {
        l: usize,
        m: usize,
        n: usize,
        p: usize,
    },
    /// Explicit Gauss--Legendre `(l, m, n)` fixed-point + tanh-sinh (`eps`) pricing scheme.
    LegendreTanhSinh {
        l: usize,
        m: usize,
        n: usize,
        eps: f64,
    },
    /// Explicit tanh-sinh `(m, n)-eps` scheme for both fixed-point and pricing integrals.
    TanhSinh { m: usize, n: usize, eps: f64 },
}

#[derive(Clone, Copy, Debug)]
enum QdQuadratureKind {
    Legendre(usize),
    TanhSinh(f64),
}

#[derive(Clone, Copy, Debug)]
struct ResolvedFpScheme {
    m: usize,
    n: usize,
    fp_quad: QdQuadratureKind,
    price_quad: QdQuadratureKind,
}

impl QdFpScheme {
    fn resolve(self) -> Result<ResolvedFpScheme, QdAmericanError> {
        let resolved = match self {
            Self::Fast => ResolvedFpScheme {
                m: 2,
                n: 7,
                fp_quad: QdQuadratureKind::Legendre(7),
                price_quad: QdQuadratureKind::Legendre(27),
            },
            Self::Accurate => ResolvedFpScheme {
                m: 5,
                n: 13,
                fp_quad: QdQuadratureKind::Legendre(25),
                price_quad: QdQuadratureKind::TanhSinh(1e-8),
            },
            Self::HighPrecision => ResolvedFpScheme {
                m: 10,
                n: 30,
                fp_quad: QdQuadratureKind::TanhSinh(1e-10),
                price_quad: QdQuadratureKind::TanhSinh(1e-10),
            },
            Self::Legendre { l, m, n, p } => {
                if l == 0 || m == 0 || n == 0 || p == 0 {
                    return Err(QdAmericanError::InvalidInput(
                        "Legendre scheme orders (l, m, n, p) must all be positive",
                    ));
                }
                ResolvedFpScheme {
                    m,
                    n,
                    fp_quad: QdQuadratureKind::Legendre(l),
                    price_quad: QdQuadratureKind::Legendre(p),
                }
            }
            Self::LegendreTanhSinh { l, m, n, eps } => {
                if l == 0 || m == 0 || n == 0 || !eps.is_finite() || eps <= 0.0 {
                    return Err(QdAmericanError::InvalidInput(
                        "LegendreTanhSinh scheme requires positive (l, m, n) and finite eps > 0",
                    ));
                }
                ResolvedFpScheme {
                    m,
                    n,
                    fp_quad: QdQuadratureKind::Legendre(l),
                    price_quad: QdQuadratureKind::TanhSinh(eps),
                }
            }
            Self::TanhSinh { m, n, eps } => {
                if m == 0 || n == 0 || !eps.is_finite() || eps <= 0.0 {
                    return Err(QdAmericanError::InvalidInput(
                        "TanhSinh scheme requires positive (m, n) and finite eps > 0",
                    ));
                }
                ResolvedFpScheme {
                    m,
                    n,
                    fp_quad: QdQuadratureKind::TanhSinh(eps),
                    price_quad: QdQuadratureKind::TanhSinh(eps),
                }
            }
        };
        // Each sweep visits all collocation points, including the terminal node.
        if resolved
            .n
            .saturating_add(1)
            .checked_mul(resolved.m)
            .is_none()
        {
            return Err(QdAmericanError::InvalidInput(
                "collocation scheme too large",
            ));
        }
        for rule in [resolved.fp_quad, resolved.price_quad] {
            if let QdQuadratureKind::Legendre(order) = rule
                && std::alloc::Layout::array::<f64>(order).is_err()
            {
                return Err(QdAmericanError::InvalidInput("quadrature order too large"));
            }
        }
        Ok(resolved)
    }
}

/// Vanilla American option specification for `price_qd_plus_american` and `price_qd_fp_american`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QdAmericanSpec<T: Real = f64> {
    pub option_type: OptionType,
    pub spot: T,
    pub strike: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
    pub expiry: T,
}

#[derive(Clone, Debug, PartialEq)]
enum BoundaryRepresentation<T: Real> {
    /// Early exercise is never optimal (put -> 0, call -> +infinity).
    NeverOptimal,
    /// Constant boundary (e.g. zero expiry, zero strike, or deterministic boundary).
    Constant(T),
    /// Put Chebyshev 2nd-kind log-squared interpolation `B(tau) = xmax * exp(-sqrt(q(z)))`.
    PutChebyshev {
        xmax: T,
        expiry: T,
        nodes: Vec<f64>,
        weights: Vec<f64>,
        q_values: Vec<T>,
    },
    /// Call boundary obtained via McDonald--Schroeder symmetry `B_C(tau) = K K_dual / B_P_dual(tau)`.
    CallSymmetry {
        scale: (T, T),
        dual_xmax: T,
        expiry: T,
        nodes: Vec<f64>,
        weights: Vec<f64>,
        q_values: Vec<T>,
    },
    /// Coupled double-boundary put `[B_l(tau), B_u(tau)]` for `q < r < 0`.
    PutDoubleBoundary(double_boundary::DoubleBoundaryPutRepr<T>),
    /// Coupled double-boundary call `[K K_dual / B_u_dual(tau), K K_dual / B_l_dual(tau)]` for `r < q < 0`.
    CallDoubleBoundarySymmetry {
        scale: (T, T),
        dual: double_boundary::DoubleBoundaryPutRepr<T>,
    },
}

/// Interpolated American early-exercise boundary curve $B(\tau)$ parameterized by
/// time-to-expiry $\tau \in [0, T]$.
#[derive(Clone, Debug, PartialEq)]
pub struct QdExerciseBoundary<T: Real = f64> {
    pub option_type: OptionType,
    pub expiry: T,
    pub terminal_boundary: T,
    pub chebyshev_nodes: Vec<f64>,
    pub tau_nodes: Vec<T>,
    pub boundary_nodes: Vec<T>,
    repr: BoundaryRepresentation<T>,
}

impl<T: Real> QdExerciseBoundary<T> {
    /// Evaluates the critical spot price $B(\tau)$ at time-to-expiry $\tau \in [0, T]$.
    ///
    /// A put is optimally exercised when $S \le B(\tau)$; a call when $S \ge B(\tau)$.
    pub fn boundary_at_tau(&self, tau: T) -> T {
        match &self.repr {
            BoundaryRepresentation::NeverOptimal => {
                if self.option_type.is_call() {
                    T::from_f64(f64::INFINITY)
                } else {
                    T::zero()
                }
            }
            BoundaryRepresentation::Constant(c) => *c,
            BoundaryRepresentation::PutChebyshev {
                xmax,
                expiry,
                nodes,
                weights,
                q_values,
            } => eval_put_chebyshev_boundary(*xmax, *expiry, nodes, weights, q_values, tau),
            BoundaryRepresentation::CallSymmetry {
                scale,
                dual_xmax,
                expiry,
                nodes,
                weights,
                q_values,
            } => {
                let bp =
                    eval_put_chebyshev_boundary(*dual_xmax, *expiry, nodes, weights, q_values, tau);
                if bp.val() <= 0.0 {
                    T::from_f64(f64::INFINITY)
                } else {
                    mul_ratio(scale.0, scale.1, bp)
                }
            }
            BoundaryRepresentation::PutDoubleBoundary(repr) => match repr.boundary_pair_at_tau(tau)
            {
                Some((_, bu)) => bu,
                None => T::zero(),
            },
            BoundaryRepresentation::CallDoubleBoundarySymmetry { scale, dual } => {
                match dual.boundary_pair_at_tau(tau) {
                    Some((_, bu_dual)) if bu_dual.val() > 0.0 => {
                        mul_ratio(scale.0, scale.1, bu_dual)
                    }
                    _ => T::from_f64(f64::INFINITY),
                }
            }
        }
    }

    /// Returns `true` when this option lies in the negative-rate double-boundary regime
    /// (`q < r < 0` for puts, `r < q < 0` for calls).
    pub fn is_double_boundary(&self) -> bool {
        matches!(
            &self.repr,
            BoundaryRepresentation::PutDoubleBoundary(_)
                | BoundaryRepresentation::CallDoubleBoundarySymmetry { .. }
        )
    }

    /// Returns the critical intersection horizon `tau*` at which the upper and lower
    /// double boundaries meet (`B_l(tau*) = B_u(tau*)`), when `tau* <= expiry`.
    pub fn critical_horizon(&self) -> Option<T> {
        match &self.repr {
            BoundaryRepresentation::PutDoubleBoundary(repr) => repr.critical_horizon,
            BoundaryRepresentation::CallDoubleBoundarySymmetry { dual, .. } => {
                dual.critical_horizon
            }
            _ => None,
        }
    }

    /// Evaluates the coupled exercise interval `(B_l(tau), B_u(tau))` at time-to-expiry `tau`
    /// in the double-boundary regime (`B_l(tau) <= S <= B_u(tau)` is optimal for exercise).
    /// Returns `None` outside the double-boundary regime or when `tau > tau*`.
    pub fn boundary_pair_at_tau(&self, tau: T) -> Option<(T, T)> {
        match &self.repr {
            BoundaryRepresentation::PutDoubleBoundary(repr) => repr.boundary_pair_at_tau(tau),
            BoundaryRepresentation::CallDoubleBoundarySymmetry { scale, dual } => {
                let (bl_dual, bu_dual) = dual.boundary_pair_at_tau(tau)?;
                if bl_dual.val() <= 0.0 || bu_dual.val() <= 0.0 {
                    None
                } else {
                    Some((
                        mul_ratio(scale.0, scale.1, bu_dual),
                        mul_ratio(scale.0, scale.1, bl_dual),
                    ))
                }
            }
            _ => None,
        }
    }

    /// Evaluates the lower exercise boundary `B_l(tau)` in the double-boundary regime.
    pub fn lower_boundary_at_tau(&self, tau: T) -> Option<T> {
        self.boundary_pair_at_tau(tau).map(|(bl, _)| bl)
    }

    /// Evaluates the upper exercise boundary `B_u(tau)` in the double-boundary regime.
    pub fn upper_boundary_at_tau(&self, tau: T) -> Option<T> {
        self.boundary_pair_at_tau(tau).map(|(_, bu)| bu)
    }

    /// Returns `(lower_nodes, upper_nodes)` at the collocation `tau_nodes` in the
    /// double-boundary regime, or `None` outside the double-boundary regime.
    pub fn double_boundary_node_pairs(&self) -> Option<(Vec<T>, Vec<T>)> {
        match &self.repr {
            BoundaryRepresentation::PutDoubleBoundary(repr) => {
                let lower = repr
                    .log_bl_nodes
                    .iter()
                    .map(|&l| repr.strike * l.exp())
                    .collect();
                let upper = repr
                    .log_bu_nodes
                    .iter()
                    .map(|&l| repr.strike * l.exp())
                    .collect();
                Some((lower, upper))
            }
            BoundaryRepresentation::CallDoubleBoundarySymmetry { scale, dual } => {
                if dual.strike.val() <= 0.0 {
                    return None;
                }
                let ratio = mul_ratio(scale.0, scale.1, dual.strike);
                let lower = dual
                    .log_bu_nodes
                    .iter()
                    .map(|&l| ratio * (-l).exp())
                    .collect();
                let upper = dual
                    .log_bl_nodes
                    .iter()
                    .map(|&l| ratio * (-l).exp())
                    .collect();
                Some((lower, upper))
            }
            _ => None,
        }
    }
}

/// Output of `price_qd_plus_american` and `price_qd_fp_american`.
#[derive(Clone, Debug, PartialEq)]
pub struct QdAmericanResult<T: Real = f64> {
    pub price: T,
    pub european_price: T,
    pub early_exercise_premium: T,
    pub boundary: QdExerciseBoundary<T>,
}

#[inline]
fn close_enough_ql(x: f64, y: f64) -> bool {
    let diff = (x - y).abs();
    if x == 0.0 || y == 0.0 {
        diff < 42.0 * f64::EPSILON * f64::EPSILON
    } else {
        diff <= 42.0 * f64::EPSILON * x.abs().max(y.abs())
    }
}

/// Terminal put exercise boundary $B_P(0^+) = x_{\max}(K, r, q)$ from Andersen & Lake (2021), Table 2.
pub fn qd_put_x_max<T: Real>(strike: T, rate: T, div_yield: T) -> Result<T, QdAmericanError> {
    if ![strike, rate, div_yield].iter().all(Real::all_lanes_finite) || strike.val() < 0.0 {
        return Err(QdAmericanError::InvalidInput(
            "invalid inputs for terminal put exercise boundary",
        ));
    }
    let r = rate.val();
    let q = div_yield.val();
    if r > 0.0 && q > 0.0 {
        if r < q {
            Ok(strike * (rate / div_yield))
        } else {
            Ok(strike)
        }
    } else if (r > 0.0 && q <= 0.0) || (r == 0.0 && q < 0.0) {
        Ok(strike)
    } else if r <= 0.0 && r <= q {
        Ok(T::zero())
    } else if r < 0.0 && q < r {
        Ok(strike)
    } else {
        Err(QdAmericanError::InvalidInput(
            "non-ordered rate or dividend yield",
        ))
    }
}

/// Terminal lower and upper put exercise limits `(B_l(0^+), B_u(0^+)) = ((r/q) K, K)`
/// in the negative-rate double-boundary regime `q < r < 0`.
pub fn qd_put_double_boundary_limits<T: Real>(
    strike: T,
    rate: T,
    div_yield: T,
) -> Result<(T, T), QdAmericanError> {
    if ![strike, rate, div_yield].iter().all(Real::all_lanes_finite) || strike.val() < 0.0 {
        return Err(QdAmericanError::InvalidInput(
            "invalid inputs for double-boundary limits",
        ));
    }
    if rate.val() < 0.0 && div_yield.val() < rate.val() {
        Ok((strike * (rate / div_yield), strike))
    } else {
        Err(QdAmericanError::InvalidInput(
            "double-boundary put limits require q < r < 0",
        ))
    }
}

fn chebyshev_second_kind_nodes_and_weights(num_points: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = Vec::with_capacity(num_points);
    let mut weights = Vec::with_capacity(num_points);
    let denom = (num_points - 1) as f64;
    for i in 0..num_points {
        nodes.push(-(std::f64::consts::PI * (i as f64) / denom).cos());
        let w = if i == 0 || i + 1 == num_points {
            0.5
        } else {
            1.0
        };
        weights.push(if i % 2 == 0 { w } else { -w });
    }
    (nodes, weights)
}

#[inline]
fn barycentric_eval<T: Real>(nodes: &[f64], weights: &[f64], values: &[T], z: T) -> T {
    let zv = z.val();
    let tol = 10.0 * f64::EPSILON * (1.0 + zv.abs());
    for (i, &xi) in nodes.iter().enumerate() {
        if (zv - xi).abs() <= tol && !z.has_nonzero_derivative_lanes() {
            return values[i];
        }
    }
    // If z has derivative lanes and lands extremely close to a node xi, evaluate via local
    // barycentric derivative formula so 0/0 never occurs in AD lanes.
    for (i, &xi) in nodes.iter().enumerate() {
        if (zv - xi).abs() <= 1e-13 {
            let dz = z - xi;
            let mut d1 = T::zero();
            let mut s_w = 0.0;
            for j in 0..nodes.len() {
                if j != i {
                    let c = (weights[j] / weights[i]) / (xi - nodes[j]);
                    d1 += (values[j] - values[i]) * c;
                    s_w += c;
                }
            }
            let d1_ii = -s_w;
            let mut d2 = T::zero();
            for j in 0..nodes.len() {
                if j != i {
                    let c = (weights[j] / weights[i]) / (xi - nodes[j]);
                    let d2_ij = 2.0 * c * (d1_ii - 1.0 / (xi - nodes[j]));
                    d2 += (values[j] - values[i]) * d2_ij;
                }
            }
            return values[i] + dz * d1 + dz * dz * (d2 * 0.5);
        }
    }
    let mut num = T::zero();
    let mut den = T::zero();
    for i in 0..nodes.len() {
        let alpha = T::from_f64(weights[i]) / (z - nodes[i]);
        num += alpha * values[i];
        den += alpha;
    }
    num / den
}

#[inline]
fn smooth_nonneg_sqrt<T: Real>(q: T) -> T {
    if q.val() <= 0.0 { T::zero() } else { q.sqrt() }
}

#[inline]
fn eval_put_chebyshev_boundary<T: Real>(
    xmax: T,
    expiry: T,
    nodes: &[f64],
    weights: &[f64],
    q_values: &[T],
    tau: T,
) -> T {
    if xmax.val() <= 0.0 || expiry.val() <= 0.0 {
        return xmax.max_val(T::zero());
    }
    if tau.val() <= 0.0 {
        return xmax;
    }
    let ratio = (tau / expiry).min_val(T::one());
    let z = ratio.sqrt() * 2.0 - 1.0;
    let q = barycentric_eval(nodes, weights, q_values, z);
    xmax * (-smooth_nonneg_sqrt(q)).exp()
}

// The same QD+ equation determines the scalar root, its implicit
// derivatives and each branch in a negative-rate double boundary.
struct QdPlusEquation<T> {
    strike: T,
    rate: T,
    div: T,
    tau: T,
    width: T,
    rate_move: T,
    div_move: T,
    dr: T,
    dq: T,
    alpha: T,
    beta: T,
}

impl<T: Real> QdPlusEquation<T> {
    fn new(strike: T, rate: T, div: T, vol: T, tau: T, sign: f64) -> Self {
        let sigma2 = vol * vol;
        let width = vol * tau.sqrt();
        let (dr, dq) = ((-rate * tau).exp(), (-div * tau).exp());
        let rate_move = (-rate * tau).exp_m1();
        let div_move = (-div * tau).exp_m1();
        let ddr = T::one() / (tau * ql_math::ou_moments::decay_ratio(rate * tau));
        let g = (rate - div) * 2. / sigma2 - 1.;
        let disc = (g * g + ddr * 8. / sigma2).sqrt() * sign;
        let lambda = if g.val() * sign > 0. {
            ddr * 4. / (sigma2 * (disc + g))
        } else {
            (disc - g) * 0.5
        };
        // 2 lambda + g = signed discriminant. Store alpha without its
        // discount, since it cancels in the coefficient of theta.
        let alpha = T::from_f64(2.) / (sigma2 * disc);
        let beta = alpha * dr * (ddr - ddr * ddr * alpha / disc) - lambda;
        Self {
            strike,
            rate,
            div,
            tau,
            width,
            rate_move,
            div_move,
            dr,
            dq,
            alpha,
            beta,
        }
    }

    fn evaluate(&self, spot: T) -> (T, T, f64) {
        let (r, q, t, k, v) = (self.rate, self.div, self.tau, self.strike, self.width);
        let (dr, dq) = (self.dr, self.dq);
        let dp = (ql_math::scaled_math::log_ratio(spot, k) + (r - q) * t) / v + v * 0.5;
        let dm = dp - v;
        let tails = |x: T| {
            if x.val() > 0. {
                let p = (-x).norm_cdf();
                (T::one() - p, p)
            } else {
                let p = x.norm_cdf();
                (p, T::one() - p)
            }
        };
        let (cp, p) = tails(dp);
        let (cm, qm) = tails(dm);
        let phi = dp.norm_pdf();
        // K-S-P_E vanishes near expiry. Compute the discounted tail
        // increments before subtracting cash, including when a CDF is one.
        let a = cp - self.div_move * p;
        let interval = if v.val() < 0.01 {
            ql_math::normal_cdf_increment(dm, v)
        } else if dm.val() > 0. {
            qm - p
        } else {
            cp - cm
        };
        let diff =
            (k - spot) * cm - spot * interval - k * self.rate_move * qm + spot * self.div_move * p;
        let theta = r * k * dr * qm - q * spot * dq * p - (v / t) * 0.5 * spot * dq * phi;
        let residual = a * spot - self.beta * diff + self.alpha * theta;
        let charm = -dq * (phi * ((r - q) / v - dm / (t * 2.)) + q * p);
        let slope = (self.beta + 1.) * a + dq / v * phi + self.alpha * charm;

        let (s, r, q, t, v) = (spot.val(), r.val(), q.val(), t.val(), v.val());
        let gamma = phi.val() * dq.val() / (v * s);
        let colour = gamma * (q + (r - q) * dp.val() / v + (1. - dp.val() * dm.val()) / (2. * t));
        let curvature = gamma * (1. - dp.val() / v + self.beta.val()) + self.alpha.val() * colour;
        (residual, slope, curvature)
    }

    fn lift(&self, root: f64) -> Result<T, QdAmericanError> {
        let (value, slope, curvature) = self.evaluate(T::from_f64(root));
        // Preserve the scalar solver's exact root in the active result.
        let error = QdAmericanError::NumericalFailure("invalid QD+ boundary sensitivity");
        let mut x =
            try_ift_lift_1d(root, |_| value - value.val(), slope, curvature).map_err(|_| error)?;
        // The analytic lift supplies two orders. Each additional tangent
        // needs one correction with the full boundary equation.
        for _ in 2..T::derivative_order() {
            let r = self.evaluate(x).0;
            x -= (r - r.val()) / slope.val();
            if !x.all_lanes_finite() {
                return Err(error);
            }
        }
        Ok(x)
    }
}

// Reuse the initial bracket evaluations. This also keeps evaluation
// counts independent of repeated endpoint requests from the solver.
fn solve_bracketed_qd(
    mut eval: impl FnMut(f64) -> (f64, f64, f64),
    (a, upper): (f64, f64),
    spot: f64,
    eps: f64,
    iterations: usize,
    method: QdSolverType,
) -> Result<f64, QdAmericanError> {
    let left = eval(a);
    let mut b = upper.midpoint(spot).max(upper);
    let mut right = eval(b);
    for _ in 2..iterations {
        if !left.0.is_finite()
            || !right.0.is_finite()
            || left.0 == 0.
            || right.0 == 0.
            || left.0.is_sign_positive() != right.0.is_sign_positive()
        {
            break;
        }
        b *= 2.;
        right = eval(b);
    }
    let mut f = |x| {
        if x == a {
            left
        } else if x == b {
            right
        } else {
            eval(x)
        }
    };
    let tol = eps.max(f64::EPSILON);
    let root = match method {
        QdSolverType::Newton => ql_math::newton_safe_solve_with_guess(
            |x| {
                let (fx, df, _) = f(x);
                (fx, df)
            },
            a,
            b,
            b.midpoint(spot).min(b.next_down()).max(a),
            tol,
            iterations,
        ),
        QdSolverType::Ridder => ql_math::ridder_solve(|x| f(x).0, a, b, tol, iterations),
        _ => ql_math::brent_solve(|x| f(x).0, a, b, tol, iterations),
    };
    root.map_err(|_| QdAmericanError::NumericalFailure("QD+ exercise boundary did not converge"))
}

// A power of two preserves nearby strikes exactly. Keep absolute root
// tolerances in the units of the usual K ≈ 100 examples, even for penny
// quotes, and keep both the unit and its reciprocal representable.
fn qd_cash_unit(strike: f64) -> f64 {
    if strike == 0. {
        return 1.;
    }
    scalbn(1., (frexp(strike).1 - 7).max(-1022))
}

// The residual contains both tau and 1/tau squared. Work in maturity
// units if either is small enough to be compared with machine epsilon.
fn qd_time_unit(expiry: f64) -> f64 {
    let edge = f64::EPSILON.sqrt();
    if expiry > 0. && !(edge..=1. / edge).contains(&expiry) {
        expiry.max(f64::MIN_POSITIVE)
    } else {
        1.
    }
}

/// Evaluates the QD+ put early-exercise boundary $B_P(\tau)$ at a single time-to-expiry $\tau$,
/// returning `(evaluations, boundary)`. Mirrors `QdPlusAmericanEngine::putExerciseBoundaryAtTau`.
#[allow(clippy::too_many_arguments)]
pub fn qd_plus_put_exercise_boundary_at_tau(
    spot: f64,
    strike: f64,
    rate: f64,
    div_yield: f64,
    vol: f64,
    expiry: f64,
    tau: f64,
    config: QdPlusConfig,
) -> Result<(usize, f64), QdAmericanError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        config.validate()?;
        if ![spot, strike, rate, div_yield, vol, expiry, tau]
            .iter()
            .all(|x| x.is_finite())
            || spot < 0.0
            || strike < 0.0
            || vol < 0.0
            || expiry < 0.0
            || tau < 0.0
        {
            return Err(QdAmericanError::InvalidInput(
                "non-finite or negative parameters in qd_plus_put_exercise_boundary_at_tau",
            ));
        }
        let clock = qd_time_unit(tau);
        let (rate, div_yield, vol, tau) = (
            rate * clock,
            div_yield * clock,
            vol * clock.sqrt(),
            tau / clock,
        );
        if rate < 0.0 && div_yield < rate {
            return double_boundary::qd_plus_double_boundary_upper_at_tau(
                strike, rate, div_yield, vol, tau, config.eps,
            );
        }
        let unit = qd_cash_unit(strike);
        // The boundary lies below strike. A distant spot is only a solver seed.
        let spot = spot.min(strike) / unit;
        let strike = strike / unit;
        let x_max = qd_put_x_max(strike, rate, div_yield)?;
        if tau == 0.0 || x_max == 0.0 || vol == 0.0 {
            return Ok((0, x_max * unit));
        }
        let equation = QdPlusEquation::new(strike, rate, div_yield, vol, tau, -1.);
        let mut evaluations = 0;
        let mut eval = |s| {
            evaluations += 1;
            equation.evaluate(s)
        };
        let x_min = f64::EPSILON * 1e4 * strike.midpoint(spot).min(x_max);
        let max_iter = config.effective_max_iter();
        let solve = |eval, method, iterations| {
            solve_bracketed_qd(eval, (x_min, x_max), spot, config.eps, iterations, method)
        };
        let root = match config.solver_type {
            QdSolverType::Halley | QdSolverType::SuperHalley => {
                let mut x = x_max;
                let mut result = None;
                for _ in 0..max_iter {
                    let (fx, df, d2) = eval(x);
                    if fx == 0. {
                        result = Some(x);
                        break;
                    }
                    let lf = fx * d2 / (df * df);
                    let step = if config.solver_type == QdSolverType::Halley {
                        1. / (1. - 0.5 * lf) * fx / df
                    } else {
                        (1. + 0.5 * lf / (1. - lf)) * fx / df
                    };
                    let next = x - step;
                    if !next.is_finite() || next < x_min {
                        break;
                    }
                    if (next - x).abs() <= 0.5 * config.eps {
                        result = Some(next);
                        break;
                    }
                    x = next;
                }
                match result {
                    Some(x) => x,
                    None => solve(eval, QdSolverType::Brent, max_iter.saturating_mul(10))?,
                }
            }
            method => solve(eval, method, max_iter)?,
        };
        let boundary = root * unit;
        if !boundary.is_finite() || boundary < 0. {
            return Err(QdAmericanError::NumericalFailure("invalid QD+ boundary"));
        }
        Ok((evaluations, boundary))
    })
}

/// Double-exponential (tanh-sinh) quadrature over $u \in [0, 1]$ with endpoint-offset
/// argument `(u, 1 - u)` so integrands with singularities at $u = 0$ or $u = 1$ suffer
/// zero subtraction cancellation.
fn tanh_sinh_unit_interval<T: Real>(eps: f64, f_ad: impl Fn(f64, f64) -> T) -> T {
    let tol = eps.clamp(1e-15, 1e-3);
    let half_pi = std::f64::consts::FRAC_PI_2;
    let quarter_pi = 0.25 * std::f64::consts::PI;
    let f_mid = f_ad(0.5, 0.5);
    let mut sum = f_mid * quarter_pi;
    let mut l1 = f_mid.val().abs() * quarter_pi;

    let eval_pair = |t: f64| -> Option<(T, f64)> {
        let sh = t.sinh();
        let s = half_pi * sh;
        if s > 350.0 {
            return None;
        }
        let exp_neg_2s = (-2.0 * s).exp();
        let denom = 1.0 + exp_neg_2s;
        let delta = exp_neg_2s / denom; // = 1 / (exp(2s) + 1) in (0, 0.5)
        let weight = std::f64::consts::PI * t.cosh() * exp_neg_2s / (denom * denom);
        if weight <= f64::MIN_POSITIVE * 16.0 {
            return None;
        }
        let one_minus_delta = 1.0 / denom;
        let v_left = f_ad(delta, one_minus_delta);
        let v_right = f_ad(one_minus_delta, delta);
        let pair_sum = (v_left + v_right) * weight;
        let pair_l1 = (v_left.val().abs() + v_right.val().abs()) * weight;
        Some((pair_sum, pair_l1))
    };

    // Level 0: h = 1.0
    let mut j = 1usize;
    while let Some((ps, pl1)) = eval_pair(j as f64) {
        sum += ps;
        l1 += pl1;
        if pl1 <= l1 * 1e-16 && j >= 3 {
            break;
        }
        j += 1;
        if j > 16 {
            break;
        }
    }

    let mut prev_est = sum;
    let mut h = 1.0;
    for level in 1..=11 {
        h *= 0.5;
        let mut level_sum = T::zero();
        let mut level_l1 = 0.0;
        let mut k = 1usize;
        loop {
            let t = ((2 * k - 1) as f64) * h;
            if t > 6.4 {
                break;
            }
            if let Some((ps, pl1)) = eval_pair(t) {
                level_sum += ps;
                level_l1 += pl1;
                if pl1 <= (l1 + level_l1) * 1e-16 && t > 2.0 {
                    break;
                }
            } else {
                break;
            }
            k += 1;
        }
        sum = sum * 0.5 + level_sum * h;
        l1 = 0.5 * l1 + level_l1 * h;
        let err = (sum.val() - prev_est.val()).abs();
        prev_est = sum;
        if level >= 2 && err <= tol * l1.max(1e-15) {
            break;
        }
    }
    sum
}

struct PutChebyshevInit<T: Real> {
    xmax: T,
    nodes: Vec<f64>,
    weights: Vec<f64>,
    tau_nodes: Vec<T>,
    boundary_nodes: Vec<T>,
    q_values: Vec<T>,
}

fn build_qd_plus_chebyshev<T: Real>(
    spot: T,
    strike: T,
    rate: T,
    div_yield: T,
    vol: T,
    expiry: T,
    config: QdPlusConfig,
) -> Result<PutChebyshevInit<T>, QdAmericanError> {
    let xmax = qd_put_x_max(strike, rate, div_yield)?;
    let n_pts = config.interpolation_points;
    let (nodes, weights) = chebyshev_second_kind_nodes_and_weights(n_pts);
    let mut tau_nodes = Vec::with_capacity(n_pts);
    let mut boundary_nodes = Vec::with_capacity(n_pts);
    let mut q_values = Vec::with_capacity(n_pts);

    for (idx, &z) in nodes.iter().enumerate() {
        let factor = 0.25 * (1.0 + z) * (1.0 + z);
        let tau = expiry * factor;
        tau_nodes.push(tau);
        if idx == 0 || factor < f64::EPSILON {
            boundary_nodes.push(xmax);
            q_values.push(T::zero());
        } else {
            let (_, root_f64) = qd_plus_put_exercise_boundary_at_tau(
                spot.val(),
                strike.val(),
                rate.val(),
                div_yield.val(),
                vol.val(),
                expiry.val(),
                tau.val(),
                config,
            )?;
            let b_tau = if [strike, rate, div_yield, vol, tau]
                .iter()
                .any(Real::has_nonzero_derivative_lanes)
            {
                QdPlusEquation::new(strike, rate, div_yield, vol, tau, -1.).lift(root_f64)?
            } else {
                T::from_f64(root_f64)
            };
            let ln_ratio = (b_tau / xmax).ln();
            boundary_nodes.push(b_tau);
            q_values.push(ln_ratio * ln_ratio);
        }
    }
    Ok(PutChebyshevInit {
        xmax,
        nodes,
        weights,
        tau_nodes,
        boundary_nodes,
        q_values,
    })
}

#[allow(clippy::too_many_arguments)]
fn add_on_integrand<T: Real>(
    expiry: T,
    spot: T,
    strike: T,
    rate: T,
    div_yield: T,
    vol: T,
    xmax: T,
    nodes: &[f64],
    weights: &[f64],
    q_values: &[T],
    u: f64,
    one_minus_u: f64,
) -> T {
    // z = u * sqrt(T), t = u^2 * T, T - t = (1 - u^2) * T = (1 - u)*(1 + u)*T.
    let sqrt_t_exp = expiry.sqrt();
    let z = sqrt_t_exp * u;
    let t = expiry * (u * u);
    let z_cheb = T::from_f64(2.0 * (one_minus_u * (1.0 + u)).max(0.0).sqrt() - 1.0);
    let q_interp = barycentric_eval(nodes, weights, q_values, z_cheb);
    let b_t = xmax * (-smooth_nonneg_sqrt(q_interp)).exp();

    let dr = (-rate * t).exp();
    let dq = (-div_yield * t).exp();
    let v = vol * sqrt_t_exp * u;

    if v.val() >= f64::EPSILON {
        if b_t.val() > f64::EPSILON {
            let dp = (spot * dq / (b_t * dr)).ln() / v + v * 0.5;
            z * 2.0
                * (rate * strike * dr * (-dp + v).norm_cdf()
                    - div_yield * spot * dq * (-dp).norm_cdf())
        } else {
            T::zero()
        }
    } else if close_enough_ql((spot * dq).val(), (b_t * dr).val()) {
        z * (rate * strike * dr - div_yield * spot * dq)
    } else if (b_t * dr).val() > (spot * dq).val() {
        z * 2.0 * (rate * strike * dr - div_yield * spot * dq)
    } else {
        T::zero()
    }
}

#[allow(clippy::too_many_arguments)]
fn integrate_add_on<T: Real>(
    expiry: T,
    spot: T,
    strike: T,
    rate: T,
    div_yield: T,
    vol: T,
    xmax: T,
    nodes: &[f64],
    weights: &[f64],
    q_values: &[T],
    quad: QdQuadratureKind,
) -> T {
    let sqrt_t = expiry.sqrt();
    let integral_u = match quad {
        QdQuadratureKind::Legendre(order) => {
            let rule = gauss_legendre(order);
            let mut acc = T::zero();
            for (&xi, &wi) in rule.nodes().iter().zip(rule.weights().iter()) {
                let u = 0.5 * (1.0 + xi);
                let one_minus_u = 0.5 * (1.0 - xi);
                acc += add_on_integrand(
                    expiry,
                    spot,
                    strike,
                    rate,
                    div_yield,
                    vol,
                    xmax,
                    nodes,
                    weights,
                    q_values,
                    u,
                    one_minus_u,
                ) * (0.5 * wi);
            }
            acc
        }
        QdQuadratureKind::TanhSinh(eps) => tanh_sinh_unit_interval(eps, |u, one_minus_u| {
            add_on_integrand(
                expiry,
                spot,
                strike,
                rate,
                div_yield,
                vol,
                xmax,
                nodes,
                weights,
                q_values,
                u,
                one_minus_u,
            )
        }),
    };
    sqrt_t * integral_u
}

#[inline]
fn d_pair<T: Real>(vol: T, rate: T, div_yield: T, t: T, ratio: T) -> (T, T) {
    let v = vol * t.sqrt();
    let dp = (ratio.ln() + (rate - div_yield) * t) / v + v * 0.5;
    (dp, dp - v)
}

#[allow(clippy::too_many_arguments)]
fn fp_eq_a<T: Real>(
    strike: T,
    rate: T,
    div_yield: T,
    vol: T,
    xmax: T,
    expiry: T,
    nodes: &[f64],
    weights: &[f64],
    q_values: &[T],
    quad: QdQuadratureKind,
    tau: T,
    b: T,
    compute_deriv: bool,
) -> (T, T, T, T, T, T, T) {
    let b_at =
        |u_tau: T| eval_put_chebyshev_boundary(xmax, expiry, nodes, weights, q_values, u_tau);
    let sqrt_tau = tau.sqrt();
    let v = vol * sqrt_tau;
    let stv = sqrt_tau / vol;
    let b_vol2 = b * vol * vol;

    let (k12, k3, dk12_db, dk3_db) = match quad {
        QdQuadratureKind::Legendre(order) => {
            let rule = gauss_legendre(order);
            let mut acc12 = T::zero();
            let mut acc3 = T::zero();
            let mut acc12_d = T::zero();
            let mut acc3_d = T::zero();
            for (&yi, &wi) in rule.nodes().iter().zip(rule.weights().iter()).rev() {
                let half_1py = 0.5 * (1.0 + yi);
                let m = tau * (half_1py * half_1py);
                let b_rem = b_at(tau - m);
                let (dp, dm) = d_pair(vol, rate, div_yield, m, b / b_rem);
                let df_q = (div_yield * (tau - m)).exp();
                let df_r = (rate * (tau - m)).exp();
                let pdf_dp = dp.norm_pdf();
                let pdf_dm = dm.norm_pdf();
                acc12 += df_q * (tau * half_1py * dp.norm_cdf() + stv * pdf_dp) * wi;
                acc3 += stv * df_r * pdf_dm * wi;
                if compute_deriv {
                    let scale = wi / half_1py;
                    acc12_d -= df_q * dm * pdf_dp / b_vol2 * scale;
                    acc3_d -= df_r * dm * pdf_dm / b_vol2 * scale;
                }
            }
            (acc12, acc3, acc12_d, acc3_d)
        }
        QdQuadratureKind::TanhSinh(eps) => {
            // Change variable y = 2*u - 1 in [-1, 1], dy = 2*du, 0.5*(1+y) = u.
            let k12_val = tanh_sinh_unit_interval(eps, |u, _| {
                let m = tau * (u * u);
                let df = (div_yield * (tau - m)).exp();
                if u <= 2.5 * f64::EPSILON {
                    let b_rem = b_at(tau - m);
                    if close_enough_ql(b.val(), b_rem.val()) {
                        df * stv * (2.0 * FRAC_1_SQRT_2PI)
                    } else {
                        T::zero()
                    }
                } else {
                    let b_rem = b_at(tau - m);
                    let (dp, _) = d_pair(vol, rate, div_yield, m, b / b_rem);
                    df * (tau * u * dp.norm_cdf() + stv * dp.norm_pdf()) * 2.0
                }
            });
            let k3_val = tanh_sinh_unit_interval(eps, |u, _| {
                let m = tau * (u * u);
                let df = (rate * (tau - m)).exp();
                if u <= 2.5 * f64::EPSILON {
                    let b_rem = b_at(tau - m);
                    if close_enough_ql(b.val(), b_rem.val()) {
                        df * stv * (2.0 * FRAC_1_SQRT_2PI)
                    } else {
                        T::zero()
                    }
                } else {
                    let b_rem = b_at(tau - m);
                    let (_, dm) = d_pair(vol, rate, div_yield, m, b / b_rem);
                    df * stv * dm.norm_pdf() * 2.0
                }
            });
            let (dk12_val, dk3_val) = if compute_deriv {
                let dk12 = tanh_sinh_unit_interval(eps, |u, _| {
                    if u <= 2.5 * f64::EPSILON {
                        T::zero()
                    } else {
                        let m = tau * (u * u);
                        let df = (div_yield * (tau - m)).exp();
                        let b_rem = b_at(tau - m);
                        let (dp, dm) = d_pair(vol, rate, div_yield, m, b / b_rem);
                        -df * dm * dp.norm_pdf() / b_vol2 * (2.0 / u)
                    }
                });
                let dk3 = tanh_sinh_unit_interval(eps, |u, _| {
                    if u <= 2.5 * f64::EPSILON {
                        T::zero()
                    } else {
                        let m = tau * (u * u);
                        let df = (rate * (tau - m)).exp();
                        let b_rem = b_at(tau - m);
                        let (_, dm) = d_pair(vol, rate, div_yield, m, b / b_rem);
                        -df * dm * dm.norm_pdf() / b_vol2 * (2.0 / u)
                    }
                });
                (dk12, dk3)
            } else {
                (T::zero(), T::zero())
            };
            (k12_val, k3_val, dk12_val, dk3_val)
        }
    };

    let (dp_k, dm_k) = d_pair(vol, rate, div_yield, tau, b / strike);
    let n_num = dm_k.norm_pdf() / v + rate * k3;
    let d_den = dp_k.norm_pdf() / v + dp_k.norm_cdf() + div_yield * k12;
    let alpha = strike * (-(rate - div_yield) * tau).exp();
    let fv = alpha * n_num / d_den;

    let (n_deriv_alo, d_deriv_alo, n_deriv_full, d_deriv_full) = if compute_deriv {
        let b_v2_tau = b_vol2 * tau;
        let dd_alo = -dp_k.norm_pdf() * dp_k / b_v2_tau + dp_k.norm_pdf() / (b * v);
        let nd_alo = -dm_k.norm_pdf() * dm_k / b_v2_tau;
        (
            nd_alo,
            dd_alo,
            nd_alo + rate * dk3_db,
            dd_alo + div_yield * dk12_db,
        )
    } else {
        (T::zero(), T::zero(), T::zero(), T::zero())
    };
    (
        n_num,
        d_den,
        fv,
        n_deriv_alo,
        d_deriv_alo,
        n_deriv_full,
        d_deriv_full,
    )
}

#[allow(clippy::too_many_arguments)]
fn fp_eq_b<T: Real>(
    strike: T,
    rate: T,
    div_yield: T,
    vol: T,
    xmax: T,
    expiry: T,
    nodes: &[f64],
    weights: &[f64],
    q_values: &[T],
    quad: QdQuadratureKind,
    tau: T,
    b: T,
) -> (T, T, T, T, T) {
    let b_at =
        |u_tau: T| eval_put_chebyshev_boundary(xmax, expiry, nodes, weights, q_values, u_tau);
    let (ni, di) = match quad {
        QdQuadratureKind::Legendre(order) => {
            let rule = gauss_legendre(order);
            let c = tau * 0.5;
            let mut acc_n = T::zero();
            let mut acc_d = T::zero();
            for (&xi, &wi) in rule.nodes().iter().zip(rule.weights().iter()).rev() {
                let u = tau * (0.5 * (1.0 + xi));
                let rem = tau * (0.5 * (1.0 - xi));
                let b_u = b_at(u);
                let (dp, dm) = d_pair(vol, rate, div_yield, rem, b / b_u);
                acc_n += (rate * u).exp() * dm.norm_cdf() * wi;
                acc_d += (div_yield * u).exp() * dp.norm_cdf() * wi;
            }
            (acc_n * c, acc_d * c)
        }
        QdQuadratureKind::TanhSinh(eps) => {
            // u = s * tau, tau - u = (1 - s) * tau.
            let ni_unit = tanh_sinh_unit_interval(eps, |s, one_minus_s| {
                let u = tau * s;
                let df = (rate * u).exp();
                if one_minus_s <= 5.0 * f64::EPSILON {
                    let b_u = b_at(u);
                    if close_enough_ql(b.val(), b_u.val()) {
                        df * 0.5
                    } else if b.val() < b_u.val() {
                        T::zero()
                    } else {
                        df
                    }
                } else {
                    let rem = tau * one_minus_s;
                    let b_u = b_at(u);
                    let (_, dm) = d_pair(vol, rate, div_yield, rem, b / b_u);
                    df * dm.norm_cdf()
                }
            });
            let di_unit = tanh_sinh_unit_interval(eps, |s, one_minus_s| {
                let u = tau * s;
                let df = (div_yield * u).exp();
                if one_minus_s <= 5.0 * f64::EPSILON {
                    let b_u = b_at(u);
                    if close_enough_ql(b.val(), b_u.val()) {
                        df * 0.5
                    } else if b.val() < b_u.val() {
                        T::zero()
                    } else {
                        df
                    }
                } else {
                    let rem = tau * one_minus_s;
                    let b_u = b_at(u);
                    let (dp, _) = d_pair(vol, rate, div_yield, rem, b / b_u);
                    df * dp.norm_cdf()
                }
            });
            (ni_unit * tau, di_unit * tau)
        }
    };

    let (dp_k, dm_k) = d_pair(vol, rate, div_yield, tau, b / strike);
    let n_num = dm_k.norm_cdf() + rate * ni;
    let d_den = dp_k.norm_cdf() + div_yield * di;
    let alpha = strike * (-(rate - div_yield) * tau).exp();
    let fv = alpha * n_num / d_den;

    let denom_nd = b * vol * tau.sqrt();
    let n_deriv = dm_k.norm_pdf() / denom_nd;
    let d_deriv = dp_k.norm_pdf() / denom_nd;
    (n_num, d_den, fv, n_deriv, d_deriv)
}

fn validate_spec<T: Real>(spec: &QdAmericanSpec<T>) -> Result<(), QdAmericanError> {
    let inputs = [
        spec.spot,
        spec.strike,
        spec.rate,
        spec.div_yield,
        spec.vol,
        spec.expiry,
    ];
    if inputs.iter().any(|x| !x.all_lanes_finite()) {
        return Err(QdAmericanError::InvalidInput("all inputs must be finite"));
    }
    if spec.spot.val() < 0.0 {
        return Err(QdAmericanError::InvalidInput("spot must be non-negative"));
    }
    if spec.strike.val() < 0.0 {
        return Err(QdAmericanError::InvalidInput("strike must be non-negative"));
    }
    if spec.vol.val() < 0.0 {
        return Err(QdAmericanError::InvalidInput(
            "volatility must be non-negative",
        ));
    }
    if spec.expiry.val() < 0.0 {
        return Err(QdAmericanError::InvalidInput("expiry must be non-negative"));
    }
    Ok(())
}

enum EngineCore {
    QdPlus(QdPlusConfig),
    QdFp(ResolvedFpScheme, QdFpEquation),
}

struct PutCoreOutput<T: Real> {
    price: T,
    euro: T,
    repr: BoundaryRepresentation<T>,
    nodes: Vec<f64>,
    tau_nodes: Vec<T>,
    boundary_nodes: Vec<T>,
    xmax: T,
}

fn price_put_core<T: Real>(
    spot: T,
    strike: T,
    rate: T,
    div_yield: T,
    vol: T,
    expiry: T,
    core: &EngineCore,
) -> Result<PutCoreOutput<T>, QdAmericanError> {
    let cash = qd_cash_unit(strike.val());
    let clock = qd_time_unit(expiry.val());
    if cash == 1. && clock == 1. {
        return solve_put(spot, strike, rate, div_yield, vol, expiry, core);
    }
    let mut out = solve_put(
        spot / cash,
        strike / cash,
        rate * clock,
        div_yield * clock,
        vol * clock.sqrt(),
        expiry / clock,
        core,
    )?;
    let (cash, clock) = (T::from_f64(cash), T::from_f64(clock));
    out.price *= cash;
    out.euro *= cash;
    out.xmax *= cash;
    for b in &mut out.boundary_nodes {
        *b *= cash;
    }
    for tau in &mut out.tau_nodes {
        *tau *= clock;
    }
    // q and both log boundary curves are dimensionless.
    match &mut out.repr {
        BoundaryRepresentation::NeverOptimal => (),
        BoundaryRepresentation::Constant(c) => *c *= cash,
        BoundaryRepresentation::PutChebyshev {
            xmax, expiry: t, ..
        } => {
            *xmax *= cash;
            *t = expiry;
        }
        BoundaryRepresentation::PutDoubleBoundary(r) => {
            r.strike = strike;
            r.lower_terminal *= cash;
            r.effective_horizon *= clock;
            r.critical_horizon = r.critical_horizon.map(|t| t * clock);
        }
        _ => unreachable!("put solver produced a call boundary"),
    }
    Ok(out)
}

fn solve_put<T: Real>(
    spot: T,
    strike: T,
    rate: T,
    div_yield: T,
    vol: T,
    expiry: T,
    core: &EngineCore,
) -> Result<PutCoreOutput<T>, QdAmericanError> {
    let intrinsic = (strike - spot).max_val(T::zero());
    if expiry.val() == 0.0 {
        let xmax = qd_put_x_max(strike, rate, div_yield)?;
        return Ok(PutCoreOutput {
            price: intrinsic,
            euro: intrinsic,
            repr: BoundaryRepresentation::Constant(xmax),
            nodes: vec![-1.0, 1.0],
            tau_nodes: vec![T::zero(), T::zero()],
            boundary_nodes: vec![xmax, xmax],
            xmax,
        });
    }

    let zero_spot = spot.val() == 0.0;
    let euro = if strike.val() == 0.0 {
        T::zero()
    } else if zero_spot {
        // Keep the limiting right delta and its dividend sensitivity.
        strike * (-rate * expiry).exp() - spot * (-div_yield * expiry).exp()
    } else {
        black_scholes_price(spot, strike, vol, expiry, rate, div_yield, false).max_val(T::zero())
    };

    if strike.val() == 0.0 {
        return Ok(PutCoreOutput {
            price: T::zero(),
            euro: T::zero(),
            repr: BoundaryRepresentation::Constant(T::zero()),
            nodes: vec![-1.0, 1.0],
            tau_nodes: vec![T::zero(), expiry],
            boundary_nodes: vec![T::zero(), T::zero()],
            xmax: T::zero(),
        });
    }

    if rate.val() <= 0.0 && rate.val() <= div_yield.val() {
        let price = euro.max_val(intrinsic);
        return Ok(PutCoreOutput {
            price,
            euro,
            repr: BoundaryRepresentation::NeverOptimal,
            nodes: vec![-1.0, 1.0],
            tau_nodes: vec![T::zero(), expiry],
            boundary_nodes: vec![T::zero(), T::zero()],
            xmax: T::zero(),
        });
    }

    if vol.val() == 0.0 {
        let xmax = qd_put_x_max(strike, rate, div_yield)?;
        let price = intrinsic.max_val(deterministic_american_price(
            spot, strike, rate, div_yield, expiry, false,
        ));
        return Ok(PutCoreOutput {
            price,
            euro,
            repr: BoundaryRepresentation::Constant(xmax),
            nodes: vec![-1.0, 1.0],
            tau_nodes: vec![T::zero(), expiry],
            boundary_nodes: vec![xmax, xmax],
            xmax,
        });
    }

    if rate.val() < 0.0 && div_yield.val() < rate.val() {
        return double_boundary::price_double_boundary_put_core(
            spot, strike, rate, div_yield, vol, expiry, euro, intrinsic, core,
        );
    }

    // Exercise boundaries depend on the strike and model, even at zero spot.
    // Use the at-the-money solver seed there and skip the singular pricing integral.
    let seed = if zero_spot { strike } else { spot };
    let (boundary, price_quad) = match *core {
        EngineCore::QdPlus(cfg) => (
            build_qd_plus_chebyshev(seed, strike, rate, div_yield, vol, expiry, cfg)?,
            QdQuadratureKind::TanhSinh(cfg.eps),
        ),
        EngineCore::QdFp(scheme, fp_eq) => {
            let init_cfg = QdPlusConfig {
                interpolation_points: scheme.n + 1,
                solver_type: QdSolverType::Halley,
                eps: 1e-8,
                max_iter: None,
            };
            let PutChebyshevInit {
                xmax,
                nodes,
                weights,
                tau_nodes,
                mut q_values,
                ..
            } = build_qd_plus_chebyshev(seed, strike, rate, div_yield, vol, expiry, init_cfg)?;
            let use_eq_a = match fp_eq {
                QdFpEquation::FpA => true,
                QdFpEquation::FpB => false,
                QdFpEquation::Auto => (rate.val() - div_yield.val()).abs() < 0.001,
            };

            // 1 Jacobi-Newton iteration
            let mut stiff_fpa = false;
            {
                let mut next_q = q_values.clone();
                next_q[0] = T::zero();
                for i in 1..nodes.len() {
                    let tau = tau_nodes[i];
                    if tau.val() < f64::EPSILON {
                        continue;
                    }
                    let b =
                        eval_put_chebyshev_boundary(xmax, expiry, &nodes, &weights, &q_values, tau);
                    let (n_num, d_den, fv, n_deriv, d_deriv, n_deriv_full, d_deriv_full) =
                        if use_eq_a {
                            fp_eq_a(
                                strike,
                                rate,
                                div_yield,
                                vol,
                                xmax,
                                expiry,
                                &nodes,
                                &weights,
                                &q_values,
                                scheme.fp_quad,
                                tau,
                                b,
                                true,
                            )
                        } else {
                            let (n_num, d_den, fv, nd, dd) = fp_eq_b(
                                strike,
                                rate,
                                div_yield,
                                vol,
                                xmax,
                                expiry,
                                &nodes,
                                &weights,
                                &q_values,
                                scheme.fp_quad,
                                tau,
                                b,
                            );
                            (n_num, d_den, fv, nd, dd, nd, dd)
                        };
                    if !fv.all_lanes_finite() || fv.val() <= 0.0 {
                        return Err(QdAmericanError::NumericalFailure(
                            "non-positive or non-finite QD-FP fixed-point iterate",
                        ));
                    }
                    let fv_clamped = fv.min_val(xmax);
                    let alpha = strike * (-(rate - div_yield) * tau).exp();
                    let fd_alo = alpha * (n_deriv / d_den - d_deriv * n_num / (d_den * d_den));
                    let fd_full =
                        alpha * (n_deriv_full / d_den - d_deriv_full * n_num / (d_den * d_den));
                    let use_full = use_eq_a
                        && (!fd_alo.all_lanes_finite()
                            || fd_alo.val() >= 0.5
                            || (fd_full.all_lanes_finite() && fd_full.val() < -1.0));
                    if use_full {
                        stiff_fpa = true;
                    }
                    let fd = if use_full { fd_full } else { fd_alo };
                    let b_updated = if fd.all_lanes_finite() && fd.val() < 0.5 {
                        b - (fv - b) / (fd - 1.0)
                    } else {
                        fv_clamped
                    };
                    let b_next = if b_updated.all_lanes_finite()
                        && b_updated.val() > 0.0
                        && b_updated.val() <= xmax.val()
                    {
                        b_updated
                    } else {
                        fv_clamped
                    };
                    let ln_ratio = (b_next / xmax).ln();
                    next_q[i] = ln_ratio * ln_ratio;
                }
                q_values = next_q;
            }

            // m - 1 fixed-point iterations (naive Richardson when contractive, damped Jacobi-Newton
            // when FpA has |F'(b)| > 1 so low-vol nonzero-carry iterates cannot enter a limit cycle).
            for _ in 0..scheme.m.saturating_sub(1) {
                let mut next_q = q_values.clone();
                next_q[0] = T::zero();
                for i in 1..nodes.len() {
                    let tau = tau_nodes[i];
                    if tau.val() < f64::EPSILON {
                        continue;
                    }
                    let b =
                        eval_put_chebyshev_boundary(xmax, expiry, &nodes, &weights, &q_values, tau);
                    let b_next = if use_eq_a && stiff_fpa {
                        let (n_num, d_den, fv, _, _, n_deriv_full, d_deriv_full) = fp_eq_a(
                            strike,
                            rate,
                            div_yield,
                            vol,
                            xmax,
                            expiry,
                            &nodes,
                            &weights,
                            &q_values,
                            scheme.fp_quad,
                            tau,
                            b,
                            true,
                        );
                        if !fv.all_lanes_finite() || fv.val() <= 0.0 {
                            return Err(QdAmericanError::NumericalFailure(
                                "non-positive or non-finite QD-FP fixed-point iterate",
                            ));
                        }
                        let fv_clamped = fv.min_val(xmax);
                        let alpha = strike * (-(rate - div_yield) * tau).exp();
                        let fd =
                            alpha * (n_deriv_full / d_den - d_deriv_full * n_num / (d_den * d_den));
                        let cand = if fd.all_lanes_finite() && fd.val() < 0.5 {
                            b - (fv - b) / (fd - 1.0)
                        } else {
                            (b + fv_clamped) * 0.5
                        };
                        if cand.all_lanes_finite() && cand.val() > 0.0 && cand.val() <= xmax.val() {
                            cand
                        } else {
                            fv_clamped
                        }
                    } else {
                        let fv = if use_eq_a {
                            fp_eq_a(
                                strike,
                                rate,
                                div_yield,
                                vol,
                                xmax,
                                expiry,
                                &nodes,
                                &weights,
                                &q_values,
                                scheme.fp_quad,
                                tau,
                                b,
                                false,
                            )
                            .2
                        } else {
                            fp_eq_b(
                                strike,
                                rate,
                                div_yield,
                                vol,
                                xmax,
                                expiry,
                                &nodes,
                                &weights,
                                &q_values,
                                scheme.fp_quad,
                                tau,
                                b,
                            )
                            .2
                        };
                        if !fv.all_lanes_finite() || fv.val() <= 0.0 {
                            return Err(QdAmericanError::NumericalFailure(
                                "non-positive or non-finite QD-FP fixed-point iterate",
                            ));
                        }
                        fv.min_val(xmax)
                    };
                    let ln_ratio = (b_next / xmax).ln();
                    next_q[i] = ln_ratio * ln_ratio;
                }
                q_values = next_q;
            }

            let mut boundary_nodes = Vec::with_capacity(nodes.len());
            boundary_nodes.push(xmax);
            for &q in q_values.iter().skip(1) {
                boundary_nodes.push(xmax * (-smooth_nonneg_sqrt(q)).exp());
            }

            (
                PutChebyshevInit {
                    xmax,
                    nodes,
                    weights,
                    tau_nodes,
                    boundary_nodes,
                    q_values,
                },
                scheme.price_quad,
            )
        }
    };
    let PutChebyshevInit {
        xmax,
        nodes,
        weights,
        tau_nodes,
        boundary_nodes,
        q_values,
    } = boundary;
    if !q_values.iter().all(Real::all_lanes_finite)
        || !boundary_nodes.iter().all(Real::all_lanes_finite)
    {
        return Err(QdAmericanError::NumericalFailure(
            "non-finite QD exercise boundary",
        ));
    }
    let price = if zero_spot {
        intrinsic
    } else {
        let add_on = integrate_add_on(
            expiry, spot, strike, rate, div_yield, vol, xmax, &nodes, &weights, &q_values,
            price_quad,
        );
        let tolerance = match price_quad {
            QdQuadratureKind::TanhSinh(eps) => 10.0 * eps,
            QdQuadratureKind::Legendre(_) => 1e-5,
        };
        if !add_on.all_lanes_finite()
            || add_on.val() < -tolerance
            || (matches!(core, EngineCore::QdPlus(_)) && add_on.val() == -tolerance)
        {
            return Err(QdAmericanError::NumericalFailure(
                "invalid QD early-exercise add-on",
            ));
        }
        let eep = if add_on.val() > 0.0 {
            add_on
        } else {
            T::zero()
        };
        (euro + eep).max_val(intrinsic)
    };
    if !price.all_lanes_finite() || !euro.all_lanes_finite() {
        return Err(QdAmericanError::NumericalFailure(
            "non-finite QD American put price",
        ));
    }
    let repr = BoundaryRepresentation::PutChebyshev {
        xmax,
        expiry,
        nodes: nodes.clone(),
        weights,
        q_values,
    };
    Ok(PutCoreOutput {
        price,
        euro,
        repr,
        nodes,
        tau_nodes,
        boundary_nodes,
        xmax,
    })
}

fn dispatch_qd_american<T: Real>(
    spec: &QdAmericanSpec<T>,
    core: &EngineCore,
) -> Result<QdAmericanResult<T>, QdAmericanError> {
    validate_spec(spec)?;
    if !spec.option_type.is_call() {
        let out = price_put_core(
            spec.spot,
            spec.strike,
            spec.rate,
            spec.div_yield,
            spec.vol,
            spec.expiry,
            core,
        )?;
        let eep = (out.price - out.euro).max_val(T::zero());
        if !out.price.all_lanes_finite() || !out.euro.all_lanes_finite() || !eep.all_lanes_finite()
        {
            return Err(QdAmericanError::NumericalFailure(
                "non-finite QD American put price",
            ));
        }
        return Ok(QdAmericanResult {
            price: out.price,
            european_price: out.euro,
            early_exercise_premium: eep,
            boundary: QdExerciseBoundary {
                option_type: OptionType::Put,
                expiry: spec.expiry,
                terminal_boundary: out.xmax,
                chebyshev_nodes: out.nodes,
                tau_nodes: out.tau_nodes,
                boundary_nodes: out.boundary_nodes,
                repr: out.repr,
            },
        });
    }

    // Call via McDonald--Schroeder put-call symmetry: C(S, K, r, q) = P(K, S, q, r).
    // At S=0 the call is worthless, but a zero dual strike cannot describe its
    // exercise boundary. Solve at strike K and rescale by K² via homogeneity.
    let zero_spot = spec.spot.val() == 0.0;
    let (dual_spot, dual_strike) = if zero_spot {
        (T::zero(), spec.strike)
    } else {
        (spec.strike, spec.spot)
    };
    let PutCoreOutput {
        price: dual_price,
        repr: dual_repr,
        nodes,
        tau_nodes,
        boundary_nodes: dual_bnodes,
        ..
    } = price_put_core(
        dual_spot,
        dual_strike,
        spec.div_yield,
        spec.rate,
        spec.vol,
        spec.expiry,
        core,
    )?;
    let call_intrinsic = (spec.spot - spec.strike).max_val(T::zero());
    let euro_call = if spec.expiry.val() == 0.0 {
        call_intrinsic
    } else if zero_spot {
        T::zero()
    } else if spec.strike.val() == 0.0 {
        spec.spot * (-spec.div_yield * spec.expiry).exp()
            - spec.strike * (-spec.rate * spec.expiry).exp()
    } else {
        black_scholes_price(
            spec.spot,
            spec.strike,
            spec.vol,
            spec.expiry,
            spec.rate,
            spec.div_yield,
            true,
        )
        .max_val(T::zero())
    };
    let price = if zero_spot {
        T::zero()
    } else {
        dual_price.max_val(call_intrinsic)
    };
    let eep = (price - euro_call).max_val(T::zero());
    if !price.all_lanes_finite() || !euro_call.all_lanes_finite() || !eep.all_lanes_finite() {
        return Err(QdAmericanError::NumericalFailure(
            "non-finite QD American call option price",
        ));
    }

    let scale = (spec.strike, dual_strike);
    let invert = |boundary: T| {
        if boundary.val() <= 0.0 {
            T::from_f64(f64::INFINITY)
        } else {
            mul_ratio(scale.0, scale.1, boundary)
        }
    };
    let (call_term, call_bnodes, call_repr) = match dual_repr {
        BoundaryRepresentation::NeverOptimal => (
            T::from_f64(f64::INFINITY),
            vec![T::from_f64(f64::INFINITY); nodes.len()],
            BoundaryRepresentation::NeverOptimal,
        ),
        BoundaryRepresentation::Constant(c) => {
            let bc = if spec.strike.val() == 0.0 {
                T::zero()
            } else {
                invert(c)
            };
            (
                bc,
                vec![bc; nodes.len()],
                BoundaryRepresentation::Constant(bc),
            )
        }
        BoundaryRepresentation::PutChebyshev {
            xmax: dxmax,
            expiry,
            nodes: ref cnodes,
            weights,
            q_values,
        } => {
            let term = invert(dxmax);
            let bnodes = dual_bnodes.into_iter().map(invert).collect();
            let repr = BoundaryRepresentation::CallSymmetry {
                scale,
                dual_xmax: dxmax,
                expiry,
                nodes: cnodes.clone(),
                weights,
                q_values,
            };
            (term, bnodes, repr)
        }
        BoundaryRepresentation::CallSymmetry { .. }
        | BoundaryRepresentation::CallDoubleBoundarySymmetry { .. } => {
            unreachable!("dual put never produces call symmetry")
        }
        BoundaryRepresentation::PutDoubleBoundary(dual) => {
            let term = invert(dual.strike);
            let bnodes = dual_bnodes.into_iter().map(invert).collect();
            let repr = BoundaryRepresentation::CallDoubleBoundarySymmetry { scale, dual };
            (term, bnodes, repr)
        }
    };

    Ok(QdAmericanResult {
        price,
        european_price: euro_call,
        early_exercise_premium: eep,
        boundary: QdExerciseBoundary {
            option_type: OptionType::Call,
            expiry: spec.expiry,
            terminal_boundary: call_term,
            chebyshev_nodes: nodes,
            tau_nodes,
            boundary_nodes: call_bnodes,
            repr: call_repr,
        },
    })
}

fn validate_mesh<T: Real>(nodes: usize) -> Result<(), QdAmericanError> {
    std::alloc::Layout::array::<(f64, T)>(nodes)
        .map(|_| ())
        .map_err(|_| QdAmericanError::InvalidInput("Chebyshev grid too large"))
}

/// Prices a vanilla American call or put using Li (2009) / QuantLib `QdPlusAmericanEngine`,
/// returning both the option value and the Chebyshev-interpolated early-exercise boundary.
pub fn price_qd_plus_american<T: Real>(
    spec: &QdAmericanSpec<T>,
    config: QdPlusConfig,
) -> Result<QdAmericanResult<T>, QdAmericanError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        config.validate()?;
        validate_mesh::<T>(config.interpolation_points)?;
        dispatch_qd_american(spec, &EngineCore::QdPlus(config))
    })
}

/// Prices a vanilla American call or put using Andersen--Lake (`QdFpAmericanEngine`)
/// Chebyshev collocation + integral-equation fixed-point iteration, returning both
/// the option value and the converged early-exercise boundary curve.
pub fn price_qd_fp_american<T: Real>(
    spec: &QdAmericanSpec<T>,
    scheme: QdFpScheme,
    fp_equation: QdFpEquation,
) -> Result<QdAmericanResult<T>, QdAmericanError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let resolved = scheme.resolve()?;
        validate_mesh::<T>(resolved.n.saturating_add(1))?;
        dispatch_qd_american(spec, &EngineCore::QdFp(resolved, fp_equation))
    })
}
