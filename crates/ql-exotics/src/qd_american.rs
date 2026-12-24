//! Andersen--Lake high-precision American option engines (`QdPlusAmericanEngine`
//! and `QdFpAmericanEngine`).
//!
//! Implements the Li (2009) QD+ exercise-boundary initializer and the Andersen,
//! Lake & Offengenden (2015) / Andersen & Lake (2021) Chebyshev collocation
//! fixed-point integral equation engines (`FP_A` and `FP_B`) across positive,
//! zero, single-boundary negative, and coupled double-boundary negative rates
//! and dividend yields.

mod double_boundary;

use ql_ad::{Real, ift_lift_1d};
use ql_instruments::OptionType;
use ql_math::quadrature::gauss_legendre;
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
    /// Call boundary obtained via McDonald--Schroeder symmetry `B_C(tau) = scale / B_P_dual(tau)`.
    CallSymmetry {
        scale: T,
        dual_xmax: T,
        expiry: T,
        nodes: Vec<f64>,
        weights: Vec<f64>,
        q_values: Vec<T>,
    },
    /// Coupled double-boundary put `[B_l(tau), B_u(tau)]` for `q < r < 0`.
    PutDoubleBoundary(double_boundary::DoubleBoundaryPutRepr<T>),
    /// Coupled double-boundary call `[scale / B_u_dual(tau), scale / B_l_dual(tau)]` for `r < q < 0`.
    CallDoubleBoundarySymmetry {
        scale: T,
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
                    *scale / bp
                }
            }
            BoundaryRepresentation::PutDoubleBoundary(repr) => match repr.boundary_pair_at_tau(tau)
            {
                Some((_, bu)) => bu,
                None => T::zero(),
            },
            BoundaryRepresentation::CallDoubleBoundarySymmetry { scale, dual } => {
                match dual.boundary_pair_at_tau(tau) {
                    Some((_, bu_dual)) if bu_dual.val() > 0.0 => *scale / bu_dual,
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
                    Some((*scale / bu_dual, *scale / bl_dual))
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
                let ratio = *scale / dual.strike;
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
fn close_ql(x: f64, y: f64) -> bool {
    let diff = (x - y).abs();
    if x == 0.0 || y == 0.0 {
        diff < 42.0 * f64::EPSILON * f64::EPSILON
    } else {
        diff <= 42.0 * f64::EPSILON * x.abs().min(y.abs())
    }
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

/// Smooth `r / (1 - exp(-r * tau))` without cancellation near `r * tau = 0`.
#[inline]
fn smooth_ddr<T: Real>(rate: T, tau: T) -> T {
    let x = rate * tau;
    let e = if x.val().abs() <= 1e-3 {
        let mut acc = T::one();
        for k in (2..=18).rev() {
            acc = T::one() - x * acc / (k as f64);
        }
        acc
    } else {
        -(-x).exp_m1() / x
    };
    T::one() / (tau * e)
}

struct QdPlusEvalF64 {
    tau: f64,
    k: f64,
    sigma2: f64,
    v: f64,
    r: f64,
    q: f64,
    dr: f64,
    dq: f64,
    alpha: f64,
    beta: f64,
    lambda: f64,
    x_min: f64,
    x_max: f64,
    evaluations: core::cell::Cell<usize>,
}

impl QdPlusEvalF64 {
    fn new(s: f64, k: f64, r: f64, q: f64, sigma: f64, tau: f64, x_max: f64) -> Self {
        let sigma2 = sigma * sigma;
        let v = sigma * tau.sqrt();
        let dr = (-r * tau).exp();
        let dq = (-q * tau).exp();
        let rt = r * tau;
        let ddr = if rt.abs() > 1e-5 {
            r / (-(-rt).exp_m1())
        } else {
            1.0 / (tau * (1.0 - 0.5 * rt * (1.0 - rt / 3.0 * (1.0 - 0.25 * rt))))
        };
        let omega = 2.0 * (r - q) / sigma2;
        let om1 = omega - 1.0;
        let disc = (om1 * om1 + 8.0 * ddr / sigma2).sqrt();
        let lambda = 0.5 * (-om1 - disc);
        let lambda_prime = 2.0 * ddr * ddr / (sigma2 * disc);
        let denom = 2.0 * lambda + om1;
        let alpha = 2.0 * dr / (sigma2 * denom);
        let beta = alpha * (ddr + lambda_prime / denom) - lambda;
        let x_min = f64::EPSILON * 1e4 * (0.5 * (k + s)).min(x_max);
        Self {
            tau,
            k,
            sigma2,
            v,
            r,
            q,
            dr,
            dq,
            alpha,
            beta,
            lambda,
            x_min,
            x_max,
            evaluations: core::cell::Cell::new(0),
        }
    }

    #[inline]
    fn terms(&self, raw_s: f64) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64) {
        let s = raw_s.max(f64::EPSILON);
        let dp = (s * self.dq / (self.k * self.dr)).ln() / self.v + 0.5 * self.v;
        let dm = dp - self.v;
        let phi_neg_dp = (-dp).norm_cdf();
        let phi_neg_dm = (-dm).norm_cdf();
        let pdf_dp = dp.norm_pdf();
        let npv = self.dr * self.k * phi_neg_dm - s * self.dq * phi_neg_dp;
        let theta = self.r * self.k * self.dr * phi_neg_dm
            - self.q * s * self.dq * phi_neg_dp
            - self.sigma2 * s / (2.0 * self.v) * self.dq * pdf_dp;
        let charm = -self.dq
            * (pdf_dp * ((self.r - self.q) / self.v - dm / (2.0 * self.tau)) + self.q * phi_neg_dp);
        (s, dp, dm, phi_neg_dp, phi_neg_dm, pdf_dp, npv, theta, charm)
    }

    fn value(&self, raw_s: f64) -> f64 {
        self.evaluations.set(self.evaluations.get() + 1);
        let (s, _, _, phi_neg_dp, _, _, npv, theta, _) = self.terms(raw_s);
        let diff = self.k - s - npv;
        let _ = self.lambda;
        // Algebraically identical to QuantLib's (1 - dq*Phi(-dp))*S + (lambda + c0)*(K - S - npv),
        // without the removable 0/0 division when K - S == npv.
        (1.0 - self.dq * phi_neg_dp) * s - self.beta * diff + self.alpha * theta / self.dr
    }

    fn derivative(&self, raw_s: f64) -> f64 {
        let (_, _, _, phi_neg_dp, _, pdf_dp, _, _, charm) = self.terms(raw_s);
        let one_minus_delta = 1.0 - self.dq * phi_neg_dp;
        one_minus_delta
            + self.dq / self.v * pdf_dp
            + self.beta * one_minus_delta
            + self.alpha / self.dr * charm
    }

    fn second_derivative(&self, raw_s: f64) -> f64 {
        let (s, dp, dm, _, _, pdf_dp, _, _, _) = self.terms(raw_s);
        let gamma = pdf_dp * self.dq / (self.v * s);
        let colour =
            gamma * (self.q + (self.r - self.q) * dp / self.v + (1.0 - dp * dm) / (2.0 * self.tau));
        self.dq * (pdf_dp / (s * self.v) - pdf_dp * dp / (s * self.v * self.v))
            + self.beta * gamma
            + self.alpha / self.dr * colour
    }
}

fn bracket_qd_plus(
    eval: &QdPlusEvalF64,
    s: f64,
    max_iter: usize,
    guess_opt: Option<f64>,
) -> (f64, f64, f64, f64, f64) {
    let x_min = eval.x_min;
    let fx_min = eval.value(x_min);
    let mut x_max = (0.5 * (eval.x_max + s)).max(eval.x_max);
    let mut fx_max = eval.value(x_max);
    while fx_max * fx_min > 0.0 && eval.evaluations.get() < max_iter {
        x_max *= 2.0;
        fx_max = eval.value(x_max);
    }
    let mut guess = guess_opt.unwrap_or(0.5 * (x_max + s));
    if guess >= x_max {
        guess = f64::from_bits(x_max.to_bits() - 1);
    } else if guess <= x_min {
        guess = f64::from_bits(x_min.to_bits() + 1);
    }
    (x_min, fx_min, x_max, fx_max, guess)
}

fn solve_brent_qd(
    eval: &QdPlusEvalF64,
    eps: f64,
    s: f64,
    max_iter: usize,
    guess_opt: Option<f64>,
) -> Result<f64, QdAmericanError> {
    let acc = eps.max(f64::EPSILON);
    let (mut a, mut fa, mut b, mut fb, _) = bracket_qd_plus(eval, s, max_iter, guess_opt);
    if close_ql(fa, 0.0) {
        return Ok(a);
    }
    if close_ql(fb, 0.0) {
        return Ok(b);
    }
    if fa * fb > 0.0 {
        return Err(QdAmericanError::NumericalFailure(
            "unable to bracket QD+ exercise boundary root",
        ));
    }
    let mut c = b;
    let mut fc = fb;
    let mut d = b - a;
    let mut e = d;
    while eval.evaluations.get() <= max_iter + 4 {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * acc;
        let xm = 0.5 * (c - b);
        if xm.abs() <= tol1 || close_ql(fb, 0.0) {
            return Ok(b);
        }
        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s_rat = fb / fa;
            let (mut p, mut q) = if (a - c).abs() <= f64::EPSILON {
                (2.0 * xm * s_rat, 1.0 - s_rat)
            } else {
                let q0 = fa / fc;
                let r0 = fb / fc;
                (
                    s_rat * (2.0 * xm * q0 * (q0 - r0) - (b - a) * (r0 - 1.0)),
                    (q0 - 1.0) * (r0 - 1.0) * (s_rat - 1.0),
                )
            };
            if p > 0.0 {
                q = -q;
            }
            p = p.abs();
            let min1 = 3.0 * xm * q - (tol1 * q).abs();
            let min2 = (e * q).abs();
            if 2.0 * p < min1.min(min2) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a = b;
        fa = fb;
        if d.abs() > tol1 {
            b += d;
        } else {
            b += tol1.copysign(xm);
        }
        fb = eval.value(b);
    }
    Ok(b)
}

fn solve_newton_safe_qd(
    eval: &QdPlusEvalF64,
    acc: f64,
    mut root: f64,
    x_min: f64,
    fx_min: f64,
    x_max: f64,
    max_iter: usize,
) -> Result<f64, QdAmericanError> {
    let (mut xl, mut xh) = if fx_min < 0.0 {
        (x_min, x_max)
    } else {
        (x_max, x_min)
    };
    let mut dxold = (x_max - x_min).abs();
    let mut dx = dxold;
    let mut f = eval.value(root);
    let mut df = eval.derivative(root);
    while eval.evaluations.get() <= max_iter + 4 {
        if (((root - xh) * df - f) * ((root - xl) * df - f) > 0.0)
            || (2.0 * f).abs() > (dxold * df).abs()
        {
            dxold = dx;
            dx = 0.5 * (xh - xl);
            root = xl + dx;
            if close_ql(xl, root) {
                return Ok(root);
            }
        } else {
            dxold = dx;
            dx = f / df;
            let temp = root;
            root -= dx;
            if close_ql(temp, root) {
                return Ok(root);
            }
        }
        if dx.abs() < acc {
            return Ok(root);
        }
        f = eval.value(root);
        if close_ql(f, 0.0) {
            return Ok(root);
        }
        df = eval.derivative(root);
        if f < 0.0 {
            xl = root;
        } else {
            xh = root;
        }
    }
    Ok(root)
}

fn solve_newton_qd(
    eval: &QdPlusEvalF64,
    eps: f64,
    s: f64,
    max_iter: usize,
    guess_opt: Option<f64>,
) -> Result<f64, QdAmericanError> {
    let acc = eps.max(f64::EPSILON);
    let (x_min, fx_min, x_max, fx_max, mut root) = bracket_qd_plus(eval, s, max_iter, guess_opt);
    if close_ql(fx_min, 0.0) {
        return Ok(x_min);
    }
    if close_ql(fx_max, 0.0) {
        return Ok(x_max);
    }
    if fx_min * fx_max > 0.0 {
        return Err(QdAmericanError::NumericalFailure(
            "unable to bracket QD+ root for Newton solver",
        ));
    }
    let mut froot = eval.value(root);
    let mut dfroot = eval.derivative(root);
    while eval.evaluations.get() <= max_iter + 4 {
        let dx = froot / dfroot;
        let root_old = root;
        root -= dx;
        if !root.is_finite() || root < x_min || root > x_max {
            return solve_newton_safe_qd(eval, acc, root_old, x_min, fx_min, x_max, max_iter);
        }
        if dx.abs() < acc {
            let _ = eval.value(root);
            return Ok(root);
        }
        froot = eval.value(root);
        dfroot = eval.derivative(root);
    }
    Ok(root)
}

fn solve_ridder_qd(
    eval: &QdPlusEvalF64,
    eps: f64,
    s: f64,
    max_iter: usize,
    guess_opt: Option<f64>,
) -> Result<f64, QdAmericanError> {
    let acc = (eps / 100.0).max(f64::EPSILON);
    let (mut x_min, mut fx_min, mut x_max, mut fx_max, _) =
        bracket_qd_plus(eval, s, max_iter, guess_opt);
    if close_ql(fx_min, 0.0) {
        return Ok(x_min);
    }
    if close_ql(fx_max, 0.0) {
        return Ok(x_max);
    }
    if fx_min * fx_max > 0.0 {
        return Err(QdAmericanError::NumericalFailure(
            "unable to bracket QD+ root for Ridder solver",
        ));
    }
    let mut root = f64::MIN_POSITIVE;
    while eval.evaluations.get() <= max_iter + 4 {
        let x_mid = 0.5 * (x_min + x_max);
        let fx_mid = eval.value(x_mid);
        let disc = (fx_mid * fx_mid - fx_min * fx_max).max(0.0).sqrt();
        if close_ql(disc, 0.0) {
            return Ok(x_mid);
        }
        let sign = if fx_min >= fx_max { 1.0 } else { -1.0 };
        let next_root = x_mid + (x_mid - x_min) * (sign * fx_mid / disc);
        if (next_root - root).abs() <= acc {
            return Ok(next_root);
        }
        root = next_root;
        let froot = eval.value(root);
        if close_ql(froot, 0.0) {
            return Ok(root);
        }
        if fx_mid.copysign(froot) != fx_mid {
            x_min = x_mid;
            fx_min = fx_mid;
            x_max = root;
            fx_max = froot;
        } else if fx_min.copysign(froot) != fx_min {
            x_max = root;
            fx_max = froot;
        } else {
            x_min = root;
            fx_min = froot;
        }
        if (x_max - x_min).abs() <= acc {
            return Ok(root);
        }
    }
    Ok(root)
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
        let x_max = qd_put_x_max(strike, rate, div_yield)?;
        if rate < 0.0 && div_yield < rate {
            return double_boundary::qd_plus_double_boundary_upper_at_tau(
                strike, rate, div_yield, vol, tau, config.eps,
            );
        }
        if tau < f64::EPSILON || x_max == 0.0 || strike == 0.0 || vol == 0.0 {
            return Ok((0, x_max));
        }
        let eval = QdPlusEvalF64::new(spot, strike, rate, div_yield, vol, tau, x_max);
        let max_iter = config.effective_max_iter();
        let root = match config.solver_type {
            QdSolverType::Brent => solve_brent_qd(&eval, config.eps, spot, max_iter, None)?,
            QdSolverType::Newton => solve_newton_qd(&eval, config.eps, spot, max_iter, None)?,
            QdSolverType::Ridder => solve_ridder_qd(&eval, config.eps, spot, max_iter, None)?,
            QdSolverType::Halley | QdSolverType::SuperHalley => {
                let mut x = eval.x_max;
                let mut fx;
                let mut converged;
                loop {
                    let x_old = x;
                    fx = eval.value(x);
                    let f_prime = eval.derivative(x);
                    let lf = fx * eval.second_derivative(x) / (f_prime * f_prime);
                    let step = if config.solver_type == QdSolverType::Halley {
                        1.0 / (1.0 - 0.5 * lf) * fx / f_prime
                    } else {
                        (1.0 + 0.5 * lf / (1.0 - lf)) * fx / f_prime
                    };
                    if step.is_finite() {
                        x = eval.x_min.max(x - step);
                    } else {
                        converged = false;
                        break;
                    }
                    converged = (x - x_old).abs() < 0.5 * config.eps;
                    if converged || eval.evaluations.get() >= max_iter {
                        break;
                    }
                }
                if !converged && !close_ql(fx.abs(), 0.0) {
                    x = solve_brent_qd(&eval, config.eps, spot, 10 * max_iter, Some(x))?;
                }
                x
            }
        };
        Ok((eval.evaluations.get(), root))
    })
}

/// Lifts a converged `f64` QD+ boundary root `root` at time-to-expiry `tau` into `T: Real`
/// via the implicit function theorem (`ift_lift_1d`), preserving 1st and 2nd AD derivatives.
fn lift_qd_plus_root<T: Real>(root: f64, strike: T, rate: T, div_yield: T, vol: T, tau: T) -> T {
    if ![strike, rate, div_yield, vol, tau]
        .iter()
        .any(|x| x.has_nonzero_derivative_lanes())
    {
        return T::from_f64(root);
    }
    let sigma2 = vol * vol;
    let v = vol * tau.sqrt();
    let dr = (-rate * tau).exp();
    let dq = (-div_yield * tau).exp();
    let ddr = smooth_ddr(rate, tau);
    let omega = (rate - div_yield) * 2.0 / sigma2;
    let om1 = omega - 1.0;
    let disc = (om1 * om1 + ddr * 8.0 / sigma2).sqrt();
    let lambda = (-om1 - disc) * 0.5;
    let lambda_prime = ddr * ddr * 2.0 / (sigma2 * disc);
    let denom = lambda * 2.0 + om1;
    let alpha = dr * 2.0 / (sigma2 * denom);
    let beta = alpha * (ddr + lambda_prime / denom) - lambda;

    let residual = |s: T| {
        let dp = (s * dq / (strike * dr)).ln() / v + v * 0.5;
        let dm = dp - v;
        let phi_neg_dp = (-dp).norm_cdf();
        let phi_neg_dm = (-dm).norm_cdf();
        let pdf_dp = dp.norm_pdf();
        let npv = dr * strike * phi_neg_dm - s * dq * phi_neg_dp;
        let theta = rate * strike * dr * phi_neg_dm
            - div_yield * s * dq * phi_neg_dp
            - sigma2 * s / (v * 2.0) * dq * pdf_dp;
        (T::one() - dq * phi_neg_dp) * s - beta * (strike - s - npv) + alpha * theta / dr
    };

    let s0 = T::from_f64(root);
    let dp0 = (s0 * dq / (strike * dr)).ln() / v + v * 0.5;
    let dm0 = dp0 - v;
    let phi_neg_dp0 = (-dp0).norm_cdf();
    let pdf_dp0 = dp0.norm_pdf();
    let charm0 =
        -dq * (pdf_dp0 * ((rate - div_yield) / v - dm0 / (tau * 2.0)) + div_yield * phi_neg_dp0);
    let one_minus_delta = T::one() - dq * phi_neg_dp0;
    let fx = one_minus_delta + dq / v * pdf_dp0 + beta * one_minus_delta + alpha / dr * charm0;

    let eval_f64 = QdPlusEvalF64::new(
        root,
        strike.val(),
        rate.val(),
        div_yield.val(),
        vol.val(),
        tau.val(),
        root.max(strike.val()),
    );
    let fxx = eval_f64.second_derivative(root);
    if fx.val().abs() > 1e-14 && fxx.is_finite() {
        ift_lift_1d(root, residual, fx, fxx)
    } else {
        T::from_f64(root)
    }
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
            let b_tau = lift_qd_plus_root(root_f64, strike, rate, div_yield, vol, tau);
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

fn deterministic_put_value_and_boundary<T: Real>(
    spot: T,
    strike: T,
    rate: T,
    div_yield: T,
    expiry: T,
) -> (T, T) {
    let intrinsic =
        |t: T| (strike * (-rate * t).exp() - spot * (-div_yield * t).exp()).max_val(T::zero());
    let npv0 = intrinsic(T::zero());
    let npv_t = intrinsic(expiry);
    let mut best = npv0.max_val(npv_t);
    let r = rate.val();
    let q = div_yield.val();
    if !close_enough_ql(r, q) && r * q > 0.0 && strike.val() > 0.0 && spot.val() > 0.0 {
        let ratio = (rate * strike) / (div_yield * spot);
        if ratio.val() > 0.0 {
            let extrem_t = ratio.ln() / (rate - div_yield);
            if extrem_t.val() > 0.0 && extrem_t.val() < expiry.val() {
                best = best.max_val(intrinsic(extrem_t));
            }
        }
    }
    let xmax = qd_put_x_max(strike, rate, div_yield).unwrap_or(strike);
    (best, xmax)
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
    let intrinsic = (strike - spot).max_val(T::zero());
    if close_ql(expiry.val(), 0.0) {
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

    let euro = if close_ql(strike.val(), 0.0) {
        T::zero()
    } else if close_ql(spot.val(), 0.0) {
        strike * (-rate * expiry).exp()
    } else {
        black_scholes_price(spot, strike, vol, expiry, rate, div_yield, false).max_val(T::zero())
    };

    if close_ql(strike.val(), 0.0) {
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

    if close_ql(spot.val(), 0.0) {
        let price = strike.max_val(strike * (-rate * expiry).exp());
        let xmax = qd_put_x_max(strike, rate, div_yield)?;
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

    if close_ql(vol.val(), 0.0) {
        let (det_val, xmax) =
            deterministic_put_value_and_boundary(spot, strike, rate, div_yield, expiry);
        let price = det_val.max_val(intrinsic);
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

    match *core {
        EngineCore::QdPlus(cfg) => {
            let PutChebyshevInit {
                xmax,
                nodes,
                weights,
                tau_nodes,
                boundary_nodes,
                q_values,
            } = build_qd_plus_chebyshev(spot, strike, rate, div_yield, vol, expiry, cfg)?;
            let add_on = integrate_add_on(
                expiry,
                spot,
                strike,
                rate,
                div_yield,
                vol,
                xmax,
                &nodes,
                &weights,
                &q_values,
                QdQuadratureKind::TanhSinh(cfg.eps),
            );
            if !q_values.iter().all(Real::all_lanes_finite)
                || !boundary_nodes.iter().all(Real::all_lanes_finite)
                || !add_on.all_lanes_finite()
            {
                return Err(QdAmericanError::NumericalFailure(
                    "non-finite QD+ exercise boundary or early-exercise add-on",
                ));
            }
            if add_on.val() <= -10.0 * cfg.eps {
                return Err(QdAmericanError::NumericalFailure(
                    "negative QD+ early-exercise add-on value",
                ));
            }
            let eep = if add_on.val() > 0.0 {
                add_on
            } else {
                T::zero()
            };
            let price = (euro + eep).max_val(intrinsic);
            if !price.all_lanes_finite() {
                return Err(QdAmericanError::NumericalFailure(
                    "non-finite QD+ American option price",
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
            } = build_qd_plus_chebyshev(spot, strike, rate, div_yield, vol, expiry, init_cfg)?;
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

            let add_on = integrate_add_on(
                expiry,
                spot,
                strike,
                rate,
                div_yield,
                vol,
                xmax,
                &nodes,
                &weights,
                &q_values,
                scheme.price_quad,
            );
            let price_eps = match scheme.price_quad {
                QdQuadratureKind::TanhSinh(eps) => eps,
                QdQuadratureKind::Legendre(_) => 1e-6,
            };
            if !q_values.iter().all(Real::all_lanes_finite)
                || !boundary_nodes.iter().all(Real::all_lanes_finite)
                || !add_on.all_lanes_finite()
            {
                return Err(QdAmericanError::NumericalFailure(
                    "non-finite QD-FP exercise boundary or early-exercise add-on",
                ));
            }
            if add_on.val() < -10.0 * price_eps {
                return Err(QdAmericanError::NumericalFailure(
                    "negative QD-FP early-exercise add-on value",
                ));
            }
            let eep = if add_on.val() > 0.0 {
                add_on
            } else {
                T::zero()
            };
            let price = (euro + eep).max_val(intrinsic);
            if !price.all_lanes_finite() {
                return Err(QdAmericanError::NumericalFailure(
                    "non-finite QD-FP American option price",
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
    }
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
    let PutCoreOutput {
        price: dual_price,
        repr: dual_repr,
        nodes,
        tau_nodes,
        boundary_nodes: dual_bnodes,
        xmax: dual_xmax,
        ..
    } = price_put_core(
        spec.strike,
        spec.spot,
        spec.div_yield,
        spec.rate,
        spec.vol,
        spec.expiry,
        core,
    )?;
    let call_intrinsic = (spec.spot - spec.strike).max_val(T::zero());
    let euro_call = if close_ql(spec.expiry.val(), 0.0) {
        call_intrinsic
    } else if close_ql(spec.spot.val(), 0.0) {
        T::zero()
    } else if close_ql(spec.strike.val(), 0.0) {
        spec.spot * (-spec.div_yield * spec.expiry).exp()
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
    let price = dual_price.max_val(call_intrinsic);
    let eep = (price - euro_call).max_val(T::zero());
    if !price.all_lanes_finite() || !euro_call.all_lanes_finite() || !eep.all_lanes_finite() {
        return Err(QdAmericanError::NumericalFailure(
            "non-finite QD American call option price",
        ));
    }

    let scale = spec.strike * spec.spot;
    let (call_term, call_bnodes, call_repr) = match dual_repr {
        BoundaryRepresentation::NeverOptimal => (
            T::from_f64(f64::INFINITY),
            vec![T::from_f64(f64::INFINITY); nodes.len()],
            BoundaryRepresentation::NeverOptimal,
        ),
        BoundaryRepresentation::Constant(c) => {
            let bc = if close_ql(spec.strike.val(), 0.0) {
                T::zero()
            } else if c.val() <= 0.0 {
                T::from_f64(f64::INFINITY)
            } else if close_ql(spec.spot.val(), 0.0) {
                let dual_k = qd_put_x_max(spec.strike, spec.div_yield, spec.rate)?;
                if dual_k.val() <= 0.0 {
                    T::from_f64(f64::INFINITY)
                } else {
                    spec.strike * spec.strike / dual_k
                }
            } else {
                scale / c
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
            let term = if dxmax.val() <= 0.0 {
                T::from_f64(f64::INFINITY)
            } else {
                scale / dxmax
            };
            let bnodes = dual_bnodes
                .into_iter()
                .map(|bp| {
                    if bp.val() <= 0.0 {
                        T::from_f64(f64::INFINITY)
                    } else {
                        scale / bp
                    }
                })
                .collect();
            let repr = BoundaryRepresentation::CallSymmetry {
                scale,
                dual_xmax: dxmax,
                expiry,
                nodes: cnodes.clone(),
                weights,
                q_values,
            };
            let _ = dual_xmax;
            (term, bnodes, repr)
        }
        BoundaryRepresentation::CallSymmetry { .. }
        | BoundaryRepresentation::CallDoubleBoundarySymmetry { .. } => {
            unreachable!("dual put never produces call symmetry")
        }
        BoundaryRepresentation::PutDoubleBoundary(dual) => {
            let term = if dual.strike.val() <= 0.0 {
                T::from_f64(f64::INFINITY)
            } else {
                scale / dual.strike
            };
            let bnodes = dual_bnodes
                .into_iter()
                .map(|bp| {
                    if bp.val() <= 0.0 {
                        T::from_f64(f64::INFINITY)
                    } else {
                        scale / bp
                    }
                })
                .collect();
            let repr = BoundaryRepresentation::CallDoubleBoundarySymmetry { scale, dual };
            let _ = dual_xmax;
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

/// Prices a vanilla American call or put using Li (2009) / QuantLib `QdPlusAmericanEngine`,
/// returning both the option value and the Chebyshev-interpolated early-exercise boundary.
pub fn price_qd_plus_american<T: Real>(
    spec: &QdAmericanSpec<T>,
    config: QdPlusConfig,
) -> Result<QdAmericanResult<T>, QdAmericanError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        config.validate()?;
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
        dispatch_qd_american(spec, &EngineCore::QdFp(resolved, fp_equation))
    })
}
