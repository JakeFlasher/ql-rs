//! Nonlinear parametric discount curves fitted to settled fixed-coupon bond prices
//! (`QuantLib::FittedBondDiscountCurve` and `nonlinearfittingmethods.cpp`).
//!
//! Supports Nelson–Siegel, Svensson, exponential splines, cubic B-splines, simple
//! discount/zero-yield polynomials, and additive zero-spread fitting (`SpreadedBondFit`)
//! over an arbitrary base [`YieldTermStructure`], with implicit quote sensitivities
//! for forward, nested and reverse AD.

use nalgebra::{DMatrix, DVector};
use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use ql_curves::{Compounding, InterestRate, YieldTermStructure, curve_time};
use ql_instruments::{DatedBondPrice, DatedFixedBond, DatedFixedBondError};
use ql_math::{LbfgsbConfig, levenberg_marquardt, minimize_lbfgsb};
use ql_time::{Date, DayCounter, Frequency};
use thiserror::Error;

/// Errors returned while validating inputs or fitting a [`FittedBondDiscountCurve`].
#[derive(Debug, PartialEq, Error)]
pub enum FittedBondCurveError {
    #[error("fitted bond curve requires at least one bond helper")]
    EmptyHelpers,
    #[error("bond helper {index} has a non-finite or non-positive market price")]
    InvalidQuote { index: usize },
    #[error("bond helper {index} settlement {settlement} precedes curve reference {reference}")]
    SettlementBeforeReference {
        index: usize,
        settlement: Date,
        reference: Date,
    },
    #[error("bond helper {index} has no entitled cashflows after settlement")]
    NotTradable { index: usize },
    #[error("bond helper {index} weight must be finite and strictly positive")]
    InvalidWeight { index: usize },
    #[error("explicit weights length {actual} does not match helper count {expected}")]
    WeightLengthMismatch { expected: usize, actual: usize },
    #[error("parameter vector or guess length {actual} does not match method size {expected}")]
    GuessLengthMismatch { expected: usize, actual: usize },
    #[error("L2 regularization penalty requires an explicit initial parameter guess")]
    L2PenaltyRequiresGuess,
    #[error("L2 penalty length {actual} does not match method size {expected}")]
    L2PenaltyLengthMismatch { expected: usize, actual: usize },
    #[error("L2 penalty at index {index} must be finite and non-negative")]
    InvalidL2Penalty { index: usize },
    #[error("parameter bounds at index {index} are invalid or inconsistent")]
    InvalidBounds { index: usize },
    #[error("cutoff times must satisfy 0 <= min_cutoff_time <= max_cutoff_time")]
    InvalidCutoffs,
    #[error("invalid fitting method configuration: {0}")]
    InvalidMethod(&'static str),
    #[error("base curve reference date {base} follows fitted curve reference date {curve}")]
    BaseReferenceAfterCurve { base: Date, curve: Date },
    #[error("base curve discount factor must be finite and strictly positive")]
    InvalidBaseDiscount,
    #[error("evaluation time {time} exceeds curve max time {max_time}")]
    PastMaxDate { time: f64, max_time: f64 },
    #[error("singular or non-finite IFT Jacobian at fitted parameters")]
    SingularJacobian,
    #[error("nonlinear bond curve optimization failed: {0}")]
    OptimizationFailed(&'static str),
    #[error(transparent)]
    Bond(#[from] DatedFixedBondError),
}

/// Nonlinear optimization backend for [`FittedBondDiscountCurve`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FittedBondOptimizer {
    /// Damped Gauss–Newton / Levenberg–Marquardt with L-BFGS-B stationarity polish.
    #[default]
    LevenbergMarquardt,
    /// Box-constrained L-BFGS-B (`ql_math::minimize_lbfgsb`).
    LbfgsB,
}

/// Optimization, regularization, constraint, and extrapolation settings.
/// Custom bounds are intersected with the model's parameter domain.
#[derive(Debug, Clone, PartialEq)]
pub struct BondFitOptions {
    pub accuracy: f64,
    pub max_iterations: usize,
    pub initial_guess: Option<Vec<f64>>,
    pub weights: Option<Vec<f64>>,
    pub l2_penalty: Option<Vec<f64>>,
    pub lower_bounds: Option<Vec<f64>>,
    pub upper_bounds: Option<Vec<f64>>,
    pub min_cutoff_time: f64,
    pub max_cutoff_time: f64,
    pub optimizer: FittedBondOptimizer,
}

impl Default for BondFitOptions {
    fn default() -> Self {
        Self {
            accuracy: 1e-10,
            max_iterations: 2_000,
            initial_guess: None,
            weights: None,
            l2_penalty: None,
            lower_bounds: None,
            upper_bounds: None,
            min_cutoff_time: 0.0,
            max_cutoff_time: f64::INFINITY,
            optimizer: FittedBondOptimizer::LevenbergMarquardt,
        }
    }
}

/// Decay coordinate convention for Nelson–Siegel and Svensson curve fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DecayParameterization {
    /// Standard decay time constant $\tau > 0$ ($x = t / \tau$).
    #[default]
    Tau,
    /// `QuantLib::NelsonSiegelFitting` / `SvenssonFitting` decay rate $\kappa = 1 / \tau$ ($x = \kappa t$).
    Kappa,
}

/// Target space for [`SimplePolynomialBondFit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SimplePolynomialTarget {
    /// Discount polynomial $d(t) = \sum_k c_k t^k$ matching `QuantLib::SimplePolynomialFitting`.
    #[default]
    DiscountFactor,
    /// Continuous zero-yield polynomial $z(t) = \sum_k c_k t^k$, $d(t) = e^{-z(t) t}$.
    ZeroYield,
}

/// 4-parameter Nelson–Siegel fitting method: $(\beta_0, \beta_1, \beta_2, \tau)$ (or $\kappa$ in [`DecayParameterization::Kappa`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NelsonSiegelBondFit {
    pub decay_mode: DecayParameterization,
}

impl NelsonSiegelBondFit {
    pub const fn new() -> Self {
        Self {
            decay_mode: DecayParameterization::Tau,
        }
    }

    /// Use QuantLib's `(c0, c1, c2, kappa)` parameterization ($x = \kappa t$).
    pub const fn quantlib_kappa() -> Self {
        Self {
            decay_mode: DecayParameterization::Kappa,
        }
    }

    pub const fn size(&self) -> usize {
        4
    }
}

/// 6-parameter Svensson fitting method: $(\beta_0, \beta_1, \beta_2, \beta_3, \tau_1, \tau_2)$
/// (or $(\beta_0, \beta_1, \beta_2, \beta_3, \kappa_1, \kappa_2)$ in [`DecayParameterization::Kappa`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SvenssonBondFit {
    pub decay_mode: DecayParameterization,
}

impl SvenssonBondFit {
    pub const fn new() -> Self {
        Self {
            decay_mode: DecayParameterization::Tau,
        }
    }

    /// Use QuantLib's `(c0, c1, c2, c3, kappa, kappa_1)` parameterization.
    pub const fn quantlib_kappa() -> Self {
        Self {
            decay_mode: DecayParameterization::Kappa,
        }
    }

    pub const fn size(&self) -> usize {
        6
    }
}

/// Merrill Lynch exponential-spline discount basis $\sum_{k=1}^n c_k e^{-k \kappa t}$
/// matching `QuantLib::ExponentialSplinesFitting`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExponentialSplinesBondFit {
    pub constrain_at_zero: bool,
    pub num_coeffs: usize,
    pub fixed_kappa: Option<f64>,
}

impl Default for ExponentialSplinesBondFit {
    fn default() -> Self {
        Self {
            constrain_at_zero: true,
            num_coeffs: 9,
            fixed_kappa: None,
        }
    }
}

impl ExponentialSplinesBondFit {
    pub fn try_new(
        constrain_at_zero: bool,
        num_coeffs: usize,
        fixed_kappa: Option<f64>,
    ) -> Result<Self, FittedBondCurveError> {
        let method = Self {
            constrain_at_zero,
            num_coeffs,
            fixed_kappa,
        };
        method.validate()?;
        Ok(method)
    }

    pub fn new(constrain_at_zero: bool, num_coeffs: usize, fixed_kappa: Option<f64>) -> Self {
        Self::try_new(constrain_at_zero, num_coeffs, fixed_kappa)
            .expect("valid ExponentialSplinesBondFit configuration")
    }

    fn validate(&self) -> Result<(), FittedBondCurveError> {
        if self.num_coeffs == 0
            || !fits_hessian(self.num_coeffs)
            || (self.constrain_at_zero && self.fixed_kappa.is_some() && self.num_coeffs < 2)
        {
            return Err(FittedBondCurveError::InvalidMethod(
                "invalid ExponentialSplinesBondFit parameter count",
            ));
        }
        if let Some(k) = self.fixed_kappa
            && (!k.is_finite() || k <= 0.0)
        {
            return Err(FittedBondCurveError::InvalidMethod(
                "ExponentialSplinesBondFit fixed_kappa must be finite and strictly positive",
            ));
        }
        Ok(())
    }

    pub fn size(&self) -> usize {
        let n = if self.constrain_at_zero {
            self.num_coeffs
        } else {
            self.num_coeffs.saturating_add(1)
        };
        if self.fixed_kappa.is_some() {
            n.saturating_sub(1)
        } else {
            n
        }
    }
}

/// McCulloch cubic B-spline discount basis $d(t) = \sum_k c_k N_{k,3}(t)$
/// matching `QuantLib::CubicBSplinesFitting`.
#[derive(Debug, Clone, PartialEq)]
pub struct CubicBSplinesBondFit {
    knots: Vec<f64>,
    constrain_at_zero: bool,
    pivot_basis_at_zero: f64,
}

impl CubicBSplinesBondFit {
    pub fn try_new(knots: Vec<f64>, constrain_at_zero: bool) -> Result<Self, FittedBondCurveError> {
        if knots.len() < 8 {
            return Err(FittedBondCurveError::InvalidMethod(
                "CubicBSplinesBondFit requires at least 8 knots",
            ));
        }
        if knots.iter().any(|k| !k.is_finite()) || knots.windows(2).any(|w| w[0] > w[1]) {
            return Err(FittedBondCurveError::InvalidMethod(
                "CubicBSplinesBondFit knots must be finite and non-decreasing",
            ));
        }
        let pivot_basis_at_zero = bspline_eval(&knots, 1, 3, 0.0);
        if constrain_at_zero && pivot_basis_at_zero.abs() <= f64::EPSILON {
            return Err(FittedBondCurveError::InvalidMethod(
                "second cubic B-spline N_{1,3}(0) must be nonzero when constrain_at_zero is true",
            ));
        }
        Ok(Self {
            knots,
            constrain_at_zero,
            pivot_basis_at_zero,
        })
    }

    pub fn new(knots: Vec<f64>, constrain_at_zero: bool) -> Self {
        Self::try_new(knots, constrain_at_zero).expect("valid CubicBSplinesBondFit knots")
    }

    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    pub fn constrain_at_zero(&self) -> bool {
        self.constrain_at_zero
    }

    pub fn size(&self) -> usize {
        let basis_functions = self.knots.len() - 4;
        if self.constrain_at_zero {
            basis_functions - 1
        } else {
            basis_functions
        }
    }

    /// Evaluate cubic B-spline basis function $N_{i,3}(t)$.
    pub fn basis_function(&self, i: usize, t: f64) -> f64 {
        bspline_eval(&self.knots, i, 3, t)
    }

    /// First time derivative $N'_{i,3}(t)$ of the $i$-th cubic B-spline.
    pub fn basis_derivative(&self, i: usize, t: f64) -> f64 {
        bspline_deriv(&self.knots, i, 3, t)
    }
}

fn bspline_eval(knots: &[f64], i: usize, p: usize, x: f64) -> f64 {
    if p == 0 {
        return if knots[i] <= x && x < knots[i + 1] {
            1.0
        } else {
            0.0
        };
    }
    let d1 = knots[i + p] - knots[i];
    let left = if d1 == 0.0 {
        0.0
    } else {
        ((x - knots[i]) / d1) * bspline_eval(knots, i, p - 1, x)
    };
    let d2 = knots[i + p + 1] - knots[i + 1];
    let right = if d2 == 0.0 {
        0.0
    } else {
        ((knots[i + p + 1] - x) / d2) * bspline_eval(knots, i + 1, p - 1, x)
    };
    left + right
}

fn bspline_deriv(knots: &[f64], i: usize, p: usize, x: f64) -> f64 {
    let d1 = knots[i + p] - knots[i];
    let left = if d1 == 0.0 {
        0.0
    } else {
        (p as f64 / d1) * bspline_eval(knots, i, p - 1, x)
    };
    let d2 = knots[i + p + 1] - knots[i + 1];
    let right = if d2 == 0.0 {
        0.0
    } else {
        (p as f64 / d2) * bspline_eval(knots, i + 1, p - 1, x)
    };
    left - right
}

/// Degree-$p$ polynomial fitting method matching `QuantLib::SimplePolynomialFitting`
/// (with optional zero-yield polynomial target).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimplePolynomialBondFit {
    pub degree: usize,
    pub constrain_at_zero: bool,
    pub target: SimplePolynomialTarget,
}

// Every fitted coefficient carries a dense Hessian during the stationarity solve.
fn fits_hessian(p: usize) -> bool {
    p.checked_mul(p)
        .is_some_and(|n| std::alloc::Layout::array::<f64>(n).is_ok())
}

impl SimplePolynomialBondFit {
    pub fn try_new(degree: usize, constrain_at_zero: bool) -> Result<Self, FittedBondCurveError> {
        let method = Self {
            degree,
            constrain_at_zero,
            target: SimplePolynomialTarget::DiscountFactor,
        };
        method.validate()?;
        Ok(method)
    }

    pub fn new(degree: usize, constrain_at_zero: bool) -> Self {
        Self::try_new(degree, constrain_at_zero).expect("valid SimplePolynomialBondFit degree")
    }

    /// Fit a polynomial $z(t) = \sum_{k=0}^{\text{degree}} c_k t^k$ directly in continuous zero-yield space.
    pub const fn zero_yield(degree: usize) -> Self {
        Self {
            degree,
            constrain_at_zero: true,
            target: SimplePolynomialTarget::ZeroYield,
        }
    }

    fn validate(&self) -> Result<(), FittedBondCurveError> {
        if self.size() == 0 || !fits_hessian(self.size()) {
            return Err(FittedBondCurveError::InvalidMethod(
                "invalid SimplePolynomialBondFit parameter count",
            ));
        }
        Ok(())
    }

    pub const fn size(&self) -> usize {
        match self.target {
            SimplePolynomialTarget::DiscountFactor => {
                if self.constrain_at_zero {
                    self.degree
                } else {
                    self.degree.saturating_add(1)
                }
            }
            SimplePolynomialTarget::ZeroYield => self.degree.saturating_add(1),
        }
    }
}

/// Parametric family selector shared by standalone fits and [`SpreadedBondFit`].
#[derive(Debug, Clone, PartialEq)]
pub enum BondFitFamily {
    NelsonSiegel(NelsonSiegelBondFit),
    Svensson(SvenssonBondFit),
    ExponentialSplines(ExponentialSplinesBondFit),
    CubicBSplines(CubicBSplinesBondFit),
    SimplePolynomial(SimplePolynomialBondFit),
}

impl BondFitFamily {
    pub fn size(&self) -> usize {
        match self {
            Self::NelsonSiegel(m) => m.size(),
            Self::Svensson(m) => m.size(),
            Self::ExponentialSplines(m) => m.size(),
            Self::CubicBSplines(m) => m.size(),
            Self::SimplePolynomial(m) => m.size(),
        }
    }

    pub fn constrain_at_zero(&self) -> bool {
        match self {
            Self::NelsonSiegel(_) | Self::Svensson(_) => true,
            Self::ExponentialSplines(m) => m.constrain_at_zero,
            Self::CubicBSplines(m) => m.constrain_at_zero(),
            Self::SimplePolynomial(m) => match m.target {
                SimplePolynomialTarget::DiscountFactor => m.constrain_at_zero,
                SimplePolynomialTarget::ZeroYield => true,
            },
        }
    }

    fn validate(&self) -> Result<(), FittedBondCurveError> {
        match self {
            Self::NelsonSiegel(_) | Self::Svensson(_) => Ok(()),
            Self::ExponentialSplines(m) => m.validate(),
            Self::CubicBSplines(_) => Ok(()),
            Self::SimplePolynomial(m) => m.validate(),
        }
    }

    fn positive_decays(&self) -> Option<(std::ops::Range<usize>, &'static str)> {
        let n = self.size();
        match self {
            Self::NelsonSiegel(m) if m.decay_mode == DecayParameterization::Tau => {
                Some((3..n, "NelsonSiegel tau parameter must be strictly positive"))
            }
            Self::Svensson(m) if m.decay_mode == DecayParameterization::Tau => {
                Some((4..n, "Svensson tau parameters must be strictly positive"))
            }
            Self::ExponentialSplines(m) if m.fixed_kappa.is_none() => Some((
                n - 1..n,
                "ExponentialSplines kappa parameter must be strictly positive",
            )),
            _ => None,
        }
    }

    fn default_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        let p = self.size();
        let mut lo = vec![f64::NEG_INFINITY; p];
        let mut hi = vec![f64::INFINITY; p];
        match self {
            Self::NelsonSiegel(m) if m.decay_mode == DecayParameterization::Tau => {
                lo[3] = 1e-4;
                hi[3] = 250.0;
            }
            Self::NelsonSiegel(_) => {
                lo[3] = 0.0;
                hi[3] = 100.0;
            }
            Self::Svensson(m) if m.decay_mode == DecayParameterization::Tau => {
                lo[4] = 1e-4;
                hi[4] = 250.0;
                lo[5] = 1e-4;
                hi[5] = 250.0;
            }
            Self::Svensson(_) => {
                lo[4] = 0.0;
                hi[4] = 100.0;
                lo[5] = 0.0;
                hi[5] = 100.0;
            }
            Self::ExponentialSplines(m) if m.fixed_kappa.is_none() => {
                lo[p - 1] = 1e-4;
                hi[p - 1] = 50.0;
            }
            _ => {}
        }
        (lo, hi)
    }
}

impl From<NelsonSiegelBondFit> for BondFitFamily {
    fn from(v: NelsonSiegelBondFit) -> Self {
        Self::NelsonSiegel(v)
    }
}
impl From<SvenssonBondFit> for BondFitFamily {
    fn from(v: SvenssonBondFit) -> Self {
        Self::Svensson(v)
    }
}
impl From<ExponentialSplinesBondFit> for BondFitFamily {
    fn from(v: ExponentialSplinesBondFit) -> Self {
        Self::ExponentialSplines(v)
    }
}
impl From<CubicBSplinesBondFit> for BondFitFamily {
    fn from(v: CubicBSplinesBondFit) -> Self {
        Self::CubicBSplines(v)
    }
}
impl From<SimplePolynomialBondFit> for BondFitFamily {
    fn from(v: SimplePolynomialBondFit) -> Self {
        Self::SimplePolynomial(v)
    }
}

/// `QuantLib::SpreadFittingMethod`: fits any [`BondFitFamily`] as an additive continuous
/// zero-rate spread over `base` ($d_{\text{total}}(t) = d_{\text{spread}}(t) \cdot d_{\text{base}}(t)$).
#[derive(Debug, Clone, PartialEq)]
pub struct SpreadedBondFit<Base> {
    pub family: BondFitFamily,
    pub base: Base,
}

impl<Base> SpreadedBondFit<Base> {
    pub fn new(family: impl Into<BondFitFamily>, base: Base) -> Self {
        Self {
            family: family.into(),
            base,
        }
    }

    pub fn size(&self) -> usize {
        self.family.size()
    }
}

/// Marker type for unspreaded [`FittedBondDiscountCurve`] instances.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NoBaseCurve;

impl<T: Real> YieldTermStructure<T> for NoBaseCurve {
    fn reference_date(&self) -> Date {
        Date(i32::MIN)
    }
    fn discount_factor(&self, _t: f64) -> T {
        T::one()
    }
    fn zero_rate(&self, _t: f64) -> T {
        T::zero()
    }
    fn instantaneous_forward(&self, _t: f64) -> T {
        T::zero()
    }
}

fn validate_base_for<T: Real, C: YieldTermStructure<T> + ?Sized>(
    base: &C,
    reference_date: Date,
    dc: &DayCounter,
) -> Result<f64, FittedBondCurveError> {
    let base_ref = base.reference_date();
    if base_ref == Date(i32::MIN) {
        return Ok(0.0);
    }
    if base_ref > reference_date {
        return Err(FittedBondCurveError::BaseReferenceAfterCurve {
            base: base_ref,
            curve: reference_date,
        });
    }
    let offset = curve_time(dc, base_ref, reference_date);
    if !offset.is_finite()
        || offset < 0.
        || !TapeScope::probe(|| {
            let d0 = base.discount_factor(offset);
            d0.all_lanes_finite() && d0.val() > 0.
        })
    {
        return Err(FittedBondCurveError::InvalidBaseDiscount);
    }
    Ok(offset)
}

#[inline]
fn eval_base_discount<T: Real, C: YieldTermStructure<T> + ?Sized>(
    base: &C,
    time_offset: f64,
    t: f64,
) -> T {
    if base.reference_date() == Date(i32::MIN) {
        return T::one();
    }
    let t_clamped = t.max(0.0);
    if time_offset == 0.0 {
        base.discount_factor(t_clamped)
    } else {
        base.discount_factor(time_offset + t_clamped) / base.discount_factor(time_offset)
    }
}

#[inline]
fn eval_base_zero_rate<T: Real, C: YieldTermStructure<T> + ?Sized>(
    base: &C,
    time_offset: f64,
    t: f64,
) -> T {
    if base.reference_date() == Date(i32::MIN) {
        return T::zero();
    }
    if t <= 1e-12 {
        return base.instantaneous_forward(time_offset);
    }
    if time_offset == 0.0 {
        base.zero_rate(t)
    } else {
        -eval_base_discount(base, time_offset, t).ln() / t
    }
}

#[inline]
fn eval_base_instantaneous_forward<T: Real, C: YieldTermStructure<T> + ?Sized>(
    base: &C,
    time_offset: f64,
    t: f64,
) -> T {
    if base.reference_date() == Date(i32::MIN) {
        return T::zero();
    }
    base.instantaneous_forward(time_offset + t.max(0.0))
}

/// Settled fixed-coupon bond quote helper for [`FittedBondDiscountCurve`].
#[derive(Debug, Clone, PartialEq)]
pub struct BondFitHelper<T: Real = f64> {
    bond: DatedFixedBond,
    settlement: Date,
    latest_payment: Date,
    payments_per_100: Vec<(Date, f64)>,
    accrued_deduction: f64,
    quote: DatedBondPrice<T>,
    weight: Option<f64>,
}

impl<T: Real> BondFitHelper<T> {
    pub fn try_new(
        bond: &DatedFixedBond,
        settlement: Date,
        quote: DatedBondPrice<T>,
    ) -> Result<Self, FittedBondCurveError> {
        TapeScope::rollback_on_err(|| {
            let face = bond.outstanding_face(settlement)?;
            let (q_raw, accrued_deduction) = match quote {
                DatedBondPrice::Clean(q) => (q, bond.accrued_per_100(settlement)?),
                DatedBondPrice::Dirty(q) => (q, 0.),
            };
            let dirty = q_raw.val() + accrued_deduction;
            if !q_raw.all_lanes_finite() || !dirty.is_finite() || dirty <= 0. {
                return Err(FittedBondCurveError::InvalidQuote { index: 0 });
            }
            let flows = bond.cashflows();
            let start = flows.partition_point(|cf| cf.payment_date <= settlement);
            let mut payments_per_100 = Vec::with_capacity(flows.len() - start);
            for flow in &flows[start..] {
                if flow.is_ex_coupon(settlement) {
                    continue;
                }
                let amount = ql_math::scaled_math::mul_ratio(flow.amount, 100., face);
                if !amount.is_finite() {
                    return Err(DatedFixedBondError::NonFinite.into());
                }
                payments_per_100.push((flow.payment_date, amount));
            }
            let latest_payment = payments_per_100
                .last()
                .ok_or(FittedBondCurveError::NotTradable { index: 0 })?
                .0;
            Ok(Self {
                bond: bond.clone(),
                settlement,
                latest_payment,
                payments_per_100,
                accrued_deduction,
                quote,
                weight: None,
            })
        })
    }

    pub fn new(bond: &DatedFixedBond, settlement: Date, quote: DatedBondPrice<T>) -> Self {
        Self::try_new(bond, settlement, quote).expect("valid BondFitHelper inputs")
    }

    pub fn with_weight(mut self, weight: f64) -> Result<Self, FittedBondCurveError> {
        if !weight.is_finite() || weight <= 0.0 {
            return Err(FittedBondCurveError::InvalidWeight { index: 0 });
        }
        self.weight = Some(weight);
        Ok(self)
    }

    pub fn bond(&self) -> &DatedFixedBond {
        &self.bond
    }

    pub fn settlement_date(&self) -> Date {
        self.settlement
    }

    pub fn latest_payment_date(&self) -> Date {
        self.latest_payment
    }

    pub fn quote(&self) -> DatedBondPrice<T> {
        self.quote
    }

    pub fn quote_value(&self) -> T {
        match self.quote {
            DatedBondPrice::Clean(q) | DatedBondPrice::Dirty(q) => q,
        }
    }

    pub fn weight(&self) -> Option<f64> {
        self.weight
    }

    fn primal_quote(&self) -> DatedBondPrice<f64> {
        match self.quote {
            DatedBondPrice::Clean(q) => DatedBondPrice::Clean(q.val()),
            DatedBondPrice::Dirty(q) => DatedBondPrice::Dirty(q.val()),
        }
    }

    fn inverse_modified_duration_f64(
        &self,
        yield_dc: &DayCounter,
    ) -> Result<(f64, f64, f64), FittedBondCurveError> {
        let comp = Compounding::Compounded(Frequency::Annual);
        let ytm = self.bond.yield_from_price(
            self.settlement,
            self.primal_quote(),
            yield_dc.clone(),
            comp,
        )?;
        let rate = InterestRate::try_new(ytm, yield_dc.clone(), comp)
            .map_err(DatedFixedBondError::from)?;
        let val = self.bond.price_at_yield(self.settlement, &rate)?;
        if !val.modified_duration.is_finite() || val.modified_duration <= 0.0 {
            return Err(FittedBondCurveError::InvalidWeight { index: 0 });
        }
        // w = -P/P′ and dq/dy = P′, with P in dirty points.
        let w = 1. / val.modified_duration;
        let d_log_w = (1. - val.convexity * w * w) / val.dirty_per_100;
        Ok((ytm, w, d_log_w))
    }

    fn inverse_modified_duration_ad(
        &self,
        yield_dc: &DayCounter,
    ) -> Result<T, FittedBondCurveError> {
        let comp = Compounding::Compounded(Frequency::Annual);
        let ytm =
            self.bond
                .yield_from_price(self.settlement, self.quote, yield_dc.clone(), comp)?;
        let u = T::one() + ytm;
        if !u.all_lanes_finite() || u.val() <= 0.0 {
            return Err(FittedBondCurveError::InvalidWeight { index: 0 });
        }
        let ln_u = ytm.ln_1p();
        let face = self.bond.outstanding_face(self.settlement)?;
        let flows = self.bond.cashflows();
        let start = flows.partition_point(|cf| cf.payment_date <= self.settlement);
        let mut last = self.settlement;
        let mut tau = 0.0;
        let mut pv = T::zero();
        let mut weighted_pv = T::zero();
        for flow in &flows[start..] {
            tau += flow.step_time(yield_dc, last, self.settlement);
            if !flow.is_ex_coupon(self.settlement) {
                let df = (-ln_u * tau).exp();
                let term = df * (flow.amount / face);
                pv += term;
                weighted_pv += term * tau;
            }
            last = flow.payment_date;
        }
        if !pv.all_lanes_finite()
            || pv.val() <= 0.0
            || !weighted_pv.all_lanes_finite()
            || weighted_pv.val() <= 0.0
        {
            return Err(FittedBondCurveError::InvalidWeight { index: 0 });
        }
        Ok(u * (pv / weighted_pv))
    }
}

#[derive(Clone, Debug)]
struct ResolvedBondHelper {
    settlement_time: f64,
    payments_per_100: Vec<(f64, f64)>,
    accrued_deduction: f64,
    primal_quote: f64,
    d_log_weight: f64,
}

// ============================================================================
// Internal scalar & parameter-jet algebra for exact Jacobians and IFT Hessians
// ============================================================================

trait FitScalar: Clone {
    fn from_const(v: f64) -> Self;
    fn primal(&self) -> f64;
    fn f_add(&self, rhs: &Self) -> Self;
    fn f_sub(&self, rhs: &Self) -> Self;
    fn f_mul(&self, rhs: &Self) -> Self;
    fn f_div(&self, rhs: &Self) -> Self;
    fn f_neg(&self) -> Self;
    fn f_exp(&self) -> Self;
    fn f_ln(&self) -> Self;
    fn tail_terms(
        t: &Self,
        decay: &Self,
        mode: DecayParameterization,
        x: f64,
        inv: &Self,
    ) -> (Self, Self) {
        if x > 10_000. {
            return (Self::from_const(0.), Self::from_const(0.));
        }
        let e = mode.argument(t, decay).f_neg().f_exp();
        (e.clone(), inv.f_mul(&e))
    }
}

impl<T: Real> FitScalar for T {
    #[inline]
    fn from_const(v: f64) -> Self {
        T::from_f64(v)
    }
    #[inline]
    fn primal(&self) -> f64 {
        self.val()
    }
    #[inline]
    fn f_add(&self, rhs: &Self) -> Self {
        *self + *rhs
    }
    #[inline]
    fn f_sub(&self, rhs: &Self) -> Self {
        *self - *rhs
    }
    #[inline]
    fn f_mul(&self, rhs: &Self) -> Self {
        *self * *rhs
    }
    #[inline]
    fn f_div(&self, rhs: &Self) -> Self {
        *self / *rhs
    }
    #[inline]
    fn f_neg(&self) -> Self {
        -*self
    }
    #[inline]
    fn f_exp(&self) -> Self {
        self.exp()
    }
    #[inline]
    fn f_ln(&self) -> Self {
        self.ln()
    }
    fn tail_terms(
        t: &Self,
        decay: &Self,
        mode: DecayParameterization,
        x: f64,
        inv: &Self,
    ) -> (Self, Self) {
        exponential_terms(*t, *decay, mode, x, Some(*inv))
    }
}

#[derive(Clone)]
struct HessJet<T: Real> {
    val: T,
    dim: usize,
    has_hess: bool,
    grad: Vec<T>,
    hess: Vec<T>,
}

impl<T: Real> HessJet<T> {
    fn constant(val: T, dim: usize, has_hess: bool) -> Self {
        Self {
            val,
            dim,
            has_hess,
            grad: vec![T::zero(); dim],
            hess: if has_hess {
                vec![T::zero(); dim * dim]
            } else {
                Vec::new()
            },
        }
    }

    fn variable(val: T, idx: usize, dim: usize, has_hess: bool) -> Self {
        let mut grad = vec![T::zero(); dim];
        grad[idx] = T::one();
        Self {
            val,
            dim,
            has_hess,
            grad,
            hess: if has_hess {
                vec![T::zero(); dim * dim]
            } else {
                Vec::new()
            },
        }
    }

    fn unary_chain(&self, f: T, fp: T, fpp: T) -> Self {
        let d = self.dim;
        if d == 0 {
            return Self {
                val: f,
                dim: 0,
                has_hess: self.has_hess,
                grad: Vec::new(),
                hess: Vec::new(),
            };
        }
        let grad: Vec<T> = self.grad.iter().map(|g| fp * *g).collect();
        let hess = if self.has_hess {
            let mut h = vec![T::zero(); d * d];
            for i in 0..d {
                let gi = self.grad[i];
                for j in i..d {
                    let hij = fpp * gi * self.grad[j] + fp * self.hess[i * d + j];
                    h[i * d + j] = hij;
                    h[j * d + i] = hij;
                }
            }
            h
        } else {
            Vec::new()
        };
        Self {
            val: f,
            dim: d,
            has_hess: self.has_hess,
            grad,
            hess,
        }
    }

    fn combine_linear(&self, rhs: &Self, sub: bool) -> Self {
        let op = |a: T, b: T| if sub { a - b } else { a + b };
        let d = self.dim.max(rhs.dim);
        let has_hess = self.has_hess || rhs.has_hess;
        let grad = (0..d)
            .map(|i| {
                op(
                    self.grad.get(i).copied().unwrap_or_else(T::zero),
                    rhs.grad.get(i).copied().unwrap_or_else(T::zero),
                )
            })
            .collect();
        let hess = if has_hess {
            (0..d * d)
                .map(|k| {
                    op(
                        self.hess.get(k).copied().unwrap_or_else(T::zero),
                        rhs.hess.get(k).copied().unwrap_or_else(T::zero),
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        Self {
            val: op(self.val, rhs.val),
            dim: d,
            has_hess,
            grad,
            hess,
        }
    }
}

impl<T: Real> FitScalar for HessJet<T> {
    fn from_const(v: f64) -> Self {
        Self {
            val: T::from_f64(v),
            dim: 0,
            has_hess: false,
            grad: Vec::new(),
            hess: Vec::new(),
        }
    }
    fn primal(&self) -> f64 {
        self.val.val()
    }
    fn f_add(&self, rhs: &Self) -> Self {
        self.combine_linear(rhs, false)
    }
    fn f_sub(&self, rhs: &Self) -> Self {
        self.combine_linear(rhs, true)
    }
    fn f_mul(&self, rhs: &Self) -> Self {
        let d = self.dim.max(rhs.dim);
        let has_hess = self.has_hess || rhs.has_hess;
        let grad = (0..d)
            .map(|i| {
                let ga = self.grad.get(i).copied().unwrap_or_else(T::zero);
                let gb = rhs.grad.get(i).copied().unwrap_or_else(T::zero);
                ga * rhs.val + self.val * gb
            })
            .collect();
        let hess = if has_hess && d > 0 {
            let mut h = vec![T::zero(); d * d];
            for i in 0..d {
                let gai = self.grad.get(i).copied().unwrap_or_else(T::zero);
                let gbi = rhs.grad.get(i).copied().unwrap_or_else(T::zero);
                for j in i..d {
                    let gaj = self.grad.get(j).copied().unwrap_or_else(T::zero);
                    let gbj = rhs.grad.get(j).copied().unwrap_or_else(T::zero);
                    let ha = self.hess.get(i * d + j).copied().unwrap_or_else(T::zero);
                    let hb = rhs.hess.get(i * d + j).copied().unwrap_or_else(T::zero);
                    let hij = ha * rhs.val + gai * gbj + gaj * gbi + self.val * hb;
                    h[i * d + j] = hij;
                    h[j * d + i] = hij;
                }
            }
            h
        } else {
            Vec::new()
        };
        Self {
            val: self.val * rhs.val,
            dim: d,
            has_hess,
            grad,
            hess,
        }
    }
    fn f_div(&self, rhs: &Self) -> Self {
        if !self.has_hess && !rhs.has_hess {
            let inv = T::one() / rhs.val;
            let inv2 = inv * inv;
            let d = self.dim.max(rhs.dim);
            let mut grad = vec![T::zero(); d];
            for (i, g) in grad.iter_mut().enumerate() {
                let da = self.grad.get(i).copied().unwrap_or_else(T::zero);
                let db = rhs.grad.get(i).copied().unwrap_or_else(T::zero);
                *g = da * inv - self.val * db * inv2;
            }
            return Self {
                val: self.val * inv,
                dim: d,
                has_hess: false,
                grad,
                hess: Vec::new(),
            };
        }
        let inv1 = T::one() / rhs.val;
        let inv2 = inv1 * inv1;
        let inv3 = inv2 * inv1 * 2.0;
        let rhs_inv = rhs.unary_chain(inv1, -inv2, inv3);
        self.f_mul(&rhs_inv)
    }
    fn f_neg(&self) -> Self {
        Self {
            val: -self.val,
            dim: self.dim,
            has_hess: self.has_hess,
            grad: self.grad.iter().map(|g| -*g).collect(),
            hess: if self.has_hess {
                self.hess.iter().map(|h| -*h).collect()
            } else {
                Vec::new()
            },
        }
    }
    fn f_exp(&self) -> Self {
        let e = self.val.exp();
        self.unary_chain(e, e, e)
    }
    fn f_ln(&self) -> Self {
        let inv = T::one() / self.val;
        let fpp = if self.has_hess { -inv * inv } else { T::zero() };
        self.unary_chain(self.val.ln(), inv, fpp)
    }
}

// Smooth evaluation of (1 - exp(-x)) / x and (1 - exp(-x)) / x - exp(-x), plus x-derivatives.
fn ns_loadings<S: FitScalar>(x: &S) -> (S, S) {
    if x.primal().abs() < 1. {
        let mut term = S::from_const(1.0);
        let mut h1 = term.clone();
        let mut h2 = S::from_const(0.0);
        let neg_x = x.f_neg();
        for n in 1..=24 {
            term = term.f_mul(&neg_x).f_div(&S::from_const((n + 1) as f64));
            h1 = h1.f_add(&term);
            h2 = h2.f_sub(&term.f_mul(&S::from_const(n as f64)));
        }
        (h1, h2)
    } else {
        let e = x.f_neg().f_exp();
        let h1 = S::from_const(1.0).f_sub(&e).f_div(x);
        let h2 = h1.f_sub(&e);
        (h1, h2)
    }
}

impl DecayParameterization {
    fn argument<S: FitScalar>(self, t: &S, decay: &S) -> S {
        match self {
            Self::Tau => t.f_div(decay),
            Self::Kappa => decay.f_mul(t),
        }
    }
}

// In the tail exp(-x) can vanish while x exp(-x) or its derivatives
// still fit. For tau, the exact change in x is h / (a + v) where
// h = dt - x d(tau), a = tau and v = d(tau). Contract before rounding.
fn exponential_terms<T: Real>(
    t: T,
    decay: T,
    mode: DecayParameterization,
    x: f64,
    reciprocal: Option<T>,
) -> (T, T) {
    let min_scale = if T::has_nested_derivatives() {
        f64::MIN_POSITIVE.cbrt()
    } else {
        f64::MIN_POSITIVE.sqrt()
    };
    if x <= -f64::MIN_POSITIVE.ln()
        && (mode == DecayParameterization::Kappa || decay.val() >= x * min_scale)
    {
        let x = mode.argument(&t, &decay);
        let e = (-x).exp();
        return (e, reciprocal.unwrap_or(x) * e);
    }
    if x > 10_000. {
        return (T::zero(), T::zero());
    }
    let (h, v, a) = match mode {
        DecayParameterization::Tau => {
            let v = decay - decay.val();
            (t - t.val() - v * x, v, decay.val())
        }
        DecayParameterization::Kappa => (decay * t - x, T::zero(), 1.),
    };
    let one = T::one();
    let e = ql_math::scaled_math::scaled_exp(ScaledJetCoeff::from_f64(-x));
    // Cubic terms cover a tangent over a second-order scalar.
    let load = |value: f64, slope: f64, quadratic: f64, cubic: f64| {
        let d1 = e * (slope - value) / a;
        let d2 = e * (quadratic - slope + 0.5 * value) / a / a;
        let d3 = e * (cubic - quadratic + 0.5 * slope - value / 6.) / a / a / a;
        T::sum_products(&[
            (e * value, [one; 3]),
            (d1, [h, one, one]),
            (d2, [h, h, one]),
            (-d1 / a, [h, v, one]),
            (d3, [h, h, h]),
            (-d2 * 2. / a, [h, h, v]),
            (d1 / a / a, [h, v, v]),
        ])
    };
    let weighted = if let Some(r) = reciprocal {
        let r = r.val();
        load(r, -r * r, r.powi(3), -r.powi(4))
    } else {
        load(x, 1., 0., 0.)
    };
    (load(1., 0., 0., 0.), weighted)
}

fn curve_loadings<S: FitScalar>(t: &S, decay: &S, mode: DecayParameterization) -> (S, S) {
    let x = mode.argument(&t.primal(), &decay.primal());
    // When the exponential is small, compute 1/x directly to keep
    // the linear tau term out of the exponential's curvature.
    if x < -0.5 * f64::EPSILON.ln() {
        return ns_loadings(&mode.argument(t, decay));
    }
    let inv = match mode {
        DecayParameterization::Tau => decay.f_div(t),
        DecayParameterization::Kappa => S::from_const(1.).f_div(t).f_div(decay),
    };
    let (e, weighted) = S::tail_terms(t, decay, mode, x, &inv);
    let avg = inv.f_sub(&weighted);
    (avg.clone(), avg.f_sub(&e))
}

pub(crate) fn svensson_loadings<T: Real>(t: T, tau: T) -> (T, T) {
    curve_loadings(&t, &tau, DecayParameterization::Tau)
}

pub(crate) fn forward_loadings<T: Real>(t: T, decay: T, mode: DecayParameterization) -> (T, T) {
    let x = mode.argument(&t.val(), &decay.val());
    exponential_terms(t, decay, mode, x, None)
}

fn eval_raw_discount<S: FitScalar>(family: &BondFitFamily, theta: &[S], t: f64) -> S {
    let t_s = S::from_const(t);
    match family {
        BondFitFamily::NelsonSiegel(m) => {
            if t == 0.0 {
                return S::from_const(1.0);
            }
            let (h1, h2) = curve_loadings(&t_s, &theta[3], m.decay_mode);
            let z = theta[0]
                .f_add(&theta[1].f_mul(&h1))
                .f_add(&theta[2].f_mul(&h2));
            z.f_mul(&t_s).f_neg().f_exp()
        }
        BondFitFamily::Svensson(m) => {
            if t == 0.0 {
                return S::from_const(1.0);
            }
            let (h1, h2) = curve_loadings(&t_s, &theta[4], m.decay_mode);
            let (_, h2_2) = curve_loadings(&t_s, &theta[5], m.decay_mode);
            let z = theta[0]
                .f_add(&theta[1].f_mul(&h1))
                .f_add(&theta[2].f_mul(&h2))
                .f_add(&theta[3].f_mul(&h2_2));
            z.f_mul(&t_s).f_neg().f_exp()
        }
        BondFitFamily::ExponentialSplines(m) => {
            let n_size = m.size();
            let (kappa, n_free) = match m.fixed_kappa {
                Some(k) => (S::from_const(k), n_size),
                None => (theta[n_size - 1].clone(), n_size - 1),
            };
            let mut d = S::from_const(0.0);
            if !m.constrain_at_zero {
                for (i, coeff) in theta[..n_free].iter().enumerate() {
                    let arg = kappa.f_mul(&S::from_const(-((i + 1) as f64) * t));
                    d = d.f_add(&coeff.f_mul(&arg.f_exp()));
                }
            } else {
                let mut sum = S::from_const(0.0);
                for (i, coeff) in theta[..n_free].iter().enumerate() {
                    let arg = kappa.f_mul(&S::from_const(-((i + 2) as f64) * t));
                    d = d.f_add(&coeff.f_mul(&arg.f_exp()));
                    sum = sum.f_add(coeff);
                }
                let c1 = S::from_const(1.0).f_sub(&sum);
                let arg1 = kappa.f_mul(&S::from_const(-t));
                d = d.f_add(&c1.f_mul(&arg1.f_exp()));
            }
            d
        }
        BondFitFamily::CubicBSplines(m) => {
            let n_size = m.size();
            let mut d = S::from_const(0.0);
            if !m.constrain_at_zero {
                for (i, coeff) in theta[..n_size].iter().enumerate() {
                    let b = m.basis_function(i, t);
                    if b != 0.0 {
                        d = d.f_add(&coeff.f_mul(&S::from_const(b)));
                    }
                }
            } else {
                let mut sum_at_zero = S::from_const(0.0);
                for (i, coeff) in theta[..n_size].iter().enumerate() {
                    let idx = if i < 1 { i } else { i + 1 };
                    let bt = m.basis_function(idx, t);
                    if bt != 0.0 {
                        d = d.f_add(&coeff.f_mul(&S::from_const(bt)));
                    }
                    let b0 = m.basis_function(idx, 0.0);
                    if b0 != 0.0 {
                        sum_at_zero = sum_at_zero.f_add(&coeff.f_mul(&S::from_const(b0)));
                    }
                }
                let b1_t = m.basis_function(1, t);
                if b1_t != 0.0 {
                    let c1 = S::from_const(1.0)
                        .f_sub(&sum_at_zero)
                        .f_div(&S::from_const(m.pivot_basis_at_zero));
                    d = d.f_add(&c1.f_mul(&S::from_const(b1_t)));
                }
            }
            d
        }
        BondFitFamily::SimplePolynomial(m) => match m.target {
            SimplePolynomialTarget::DiscountFactor => {
                if !m.constrain_at_zero {
                    let mut d = S::from_const(0.0);
                    let mut tk = 1.0;
                    for coeff in theta {
                        d = d.f_add(&coeff.f_mul(&S::from_const(tk)));
                        tk *= t;
                    }
                    d
                } else {
                    let mut d = S::from_const(1.0);
                    let mut tk = t;
                    for coeff in theta {
                        d = d.f_add(&coeff.f_mul(&S::from_const(tk)));
                        tk *= t;
                    }
                    d
                }
            }
            SimplePolynomialTarget::ZeroYield => {
                if t == 0.0 {
                    return S::from_const(1.0);
                }
                let mut z = S::from_const(0.0);
                let mut tk = 1.0;
                for coeff in theta {
                    z = z.f_add(&coeff.f_mul(&S::from_const(tk)));
                    tk *= t;
                }
                z.f_mul(&t_s).f_neg().f_exp()
            }
        },
    }
}

fn eval_cutoff_discount<S: FitScalar>(
    family: &BondFitFamily,
    theta: &[S],
    t: f64,
    min_cutoff: f64,
    max_cutoff: f64,
) -> S {
    let t_eval = t.max(0.0);
    if min_cutoff > 0.0 && t_eval < min_cutoff {
        let d_min = eval_raw_discount(family, theta, min_cutoff);
        d_min
            .f_ln()
            .f_mul(&S::from_const(t_eval / min_cutoff))
            .f_exp()
    } else if max_cutoff.is_finite() && t_eval > max_cutoff {
        let d_max = eval_raw_discount(family, theta, max_cutoff);
        let d_eps = eval_raw_discount(family, theta, max_cutoff + 1e-4);
        let slope = d_eps.f_ln().f_sub(&d_max.f_ln()).f_mul(&S::from_const(1e4));
        d_max.f_mul(&slope.f_mul(&S::from_const(t_eval - max_cutoff)).f_exp())
    } else {
        eval_raw_discount(family, theta, t_eval)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_helper_implied_price_jet<S: FitScalar>(
    family: &BondFitFamily,
    theta: &[S],
    rh: &ResolvedBondHelper,
    base_settle: S,
    mut base_payment: impl FnMut(usize) -> S,
    cutoffs: (f64, f64),
    linear_dirty_target: Option<f64>,
    mut check_discount: impl FnMut(&S) -> bool,
) -> Option<S> {
    let ds = eval_cutoff_discount(family, theta, rh.settlement_time, cutoffs.0, cutoffs.1)
        .f_mul(&base_settle);
    if !check_discount(&ds) {
        return None;
    }
    let mut pv = S::from_const(0.0);
    for (c_idx, &(t_pay, amt)) in rh.payments_per_100.iter().enumerate() {
        let dp = eval_cutoff_discount(family, theta, t_pay, cutoffs.0, cutoffs.1)
            .f_mul(&base_payment(c_idx));
        if !check_discount(&dp) {
            return None;
        }
        pv = pv.f_add(&dp.f_mul(&S::from_const(amt)));
    }
    Some(match linear_dirty_target {
        Some(dirty) => pv.f_sub(&ds.f_mul(&S::from_const(dirty))),
        None => pv.f_div(&ds).f_sub(&S::from_const(rh.accrued_deduction)),
    })
}

fn eval_raw_instantaneous_forward<T: Real>(family: &BondFitFamily, theta: &[T], t: f64) -> T {
    let t_eval = t.max(0.0);
    match family {
        BondFitFamily::NelsonSiegel(m) => {
            let (e, h) = forward_loadings(T::from_f64(t_eval), theta[3], m.decay_mode);
            theta[0] + theta[1] * e + theta[2] * h
        }
        BondFitFamily::Svensson(m) => {
            let (e, h1) = forward_loadings(T::from_f64(t_eval), theta[4], m.decay_mode);
            let (_, h2) = forward_loadings(T::from_f64(t_eval), theta[5], m.decay_mode);
            theta[0] + theta[1] * e + theta[2] * h1 + theta[3] * h2
        }
        BondFitFamily::ExponentialSplines(m) => {
            let n_size = m.size();
            let (kappa, n_free) = match m.fixed_kappa {
                Some(k) => (T::from_f64(k), n_size),
                None => (theta[n_size - 1], n_size - 1),
            };
            let mut d = T::zero();
            let mut neg_dd = T::zero();
            if !m.constrain_at_zero {
                for (i, &coeff) in theta[..n_free].iter().enumerate() {
                    let k = (i + 1) as f64;
                    let term = coeff * (-kappa * (k * t_eval)).exp();
                    d += term;
                    neg_dd += kappa * k * term;
                }
            } else {
                let mut sum = T::zero();
                for (i, &coeff) in theta[..n_free].iter().enumerate() {
                    let k = (i + 2) as f64;
                    let term = coeff * (-kappa * (k * t_eval)).exp();
                    d += term;
                    neg_dd += kappa * k * term;
                    sum += coeff;
                }
                let c1 = T::one() - sum;
                let term1 = c1 * (-kappa * t_eval).exp();
                d += term1;
                neg_dd += kappa * term1;
            }
            neg_dd / d
        }
        BondFitFamily::CubicBSplines(m) => {
            let n_size = m.size();
            let d = eval_raw_discount(family, theta, t_eval);
            let mut dd = T::zero();
            if !m.constrain_at_zero {
                for (i, &coeff) in theta[..n_size].iter().enumerate() {
                    let db = m.basis_derivative(i, t_eval);
                    if db != 0.0 {
                        dd += coeff * db;
                    }
                }
            } else {
                let mut sum_at_zero = T::zero();
                for (i, &coeff) in theta[..n_size].iter().enumerate() {
                    let idx = if i < 1 { i } else { i + 1 };
                    let db = m.basis_derivative(idx, t_eval);
                    if db != 0.0 {
                        dd += coeff * db;
                    }
                    let b0 = m.basis_function(idx, 0.0);
                    if b0 != 0.0 {
                        sum_at_zero += coeff * b0;
                    }
                }
                let db1 = m.basis_derivative(1, t_eval);
                if db1 != 0.0 {
                    let c1 = (T::one() - sum_at_zero) / m.pivot_basis_at_zero;
                    dd += c1 * db1;
                }
            }
            -dd / d
        }
        BondFitFamily::SimplePolynomial(m) => match m.target {
            SimplePolynomialTarget::DiscountFactor => {
                let d = eval_raw_discount(family, theta, t_eval);
                let mut dd = T::zero();
                if !m.constrain_at_zero {
                    let mut tk = 1.0;
                    for (i, &coeff) in theta.iter().enumerate().skip(1) {
                        dd += coeff * ((i as f64) * tk);
                        tk *= t_eval;
                    }
                } else {
                    let mut tk = 1.0;
                    for (i, &coeff) in theta.iter().enumerate() {
                        dd += coeff * (((i + 1) as f64) * tk);
                        tk *= t_eval;
                    }
                }
                -dd / d
            }
            SimplePolynomialTarget::ZeroYield => {
                // d/dt (z(t) * t) = sum_{k=0}^p (k + 1) c_k t^k
                let mut fwd = T::zero();
                let mut tk = 1.0;
                for (k, &coeff) in theta.iter().enumerate() {
                    fwd += coeff * (((k + 1) as f64) * tk);
                    tk *= t_eval;
                }
                fwd
            }
        },
    }
}

fn eval_cutoff_instantaneous_forward<T: Real>(
    family: &BondFitFamily,
    theta: &[T],
    t: f64,
    min_cutoff: f64,
    max_cutoff: f64,
) -> T {
    let t_eval = t.max(0.0);
    if min_cutoff > 0.0 && t_eval < min_cutoff {
        -eval_raw_discount(family, theta, min_cutoff).ln() / min_cutoff
    } else if max_cutoff.is_finite() && t_eval > max_cutoff {
        let d_max = eval_raw_discount(family, theta, max_cutoff);
        let d_eps = eval_raw_discount(family, theta, max_cutoff + 1e-4);
        -(d_eps.ln() - d_max.ln()) * 1e4
    } else {
        eval_raw_instantaneous_forward(family, theta, t_eval)
    }
}

fn eval_cutoff_zero_rate<T: Real>(
    family: &BondFitFamily,
    theta: &[T],
    t: f64,
    min_cutoff: f64,
    max_cutoff: f64,
) -> T {
    let t_eval = t.max(0.0);
    if min_cutoff > 0.0 && t_eval <= min_cutoff {
        return -eval_raw_discount(family, theta, min_cutoff).ln() / min_cutoff;
    }
    if !max_cutoff.is_finite() || t_eval <= max_cutoff {
        match family {
            BondFitFamily::NelsonSiegel(m) => {
                let (h1, h2) = curve_loadings(&T::from_f64(t_eval), &theta[3], m.decay_mode);
                return theta[0] + theta[1] * h1 + theta[2] * h2;
            }
            BondFitFamily::Svensson(m) => {
                let t = T::from_f64(t_eval);
                let (h1, h2) = curve_loadings(&t, &theta[4], m.decay_mode);
                let (_, h2_2) = curve_loadings(&t, &theta[5], m.decay_mode);
                return theta[0] + theta[1] * h1 + theta[2] * h2 + theta[3] * h2_2;
            }
            BondFitFamily::SimplePolynomial(m) if m.target == SimplePolynomialTarget::ZeroYield => {
                let mut z = T::zero();
                let mut tk = 1.0;
                for &coeff in theta {
                    z += coeff * tk;
                    tk *= t_eval;
                }
                return z;
            }
            _ => {}
        }
    }
    if t_eval <= 1e-10 && family.constrain_at_zero() {
        return eval_cutoff_instantaneous_forward(family, theta, 0.0, min_cutoff, max_cutoff);
    }
    let t_safe = t_eval.max(1e-12);
    -eval_cutoff_discount(family, theta, t_safe, min_cutoff, max_cutoff).ln() / t_safe
}

// Use the same scaled pivoting for the full quote Jacobian and individual AD solves.
// The right hand sides are stored row-major, one column per direction.
fn solve_stationarity<T: Real>(a_in: &[T], b_in: &[T], n: usize) -> Option<Vec<T>> {
    let width = b_in.len() / n;
    let mut row_scale = vec![1.0_f64; n];
    let mut col_scale = vec![1.0_f64; n];
    for r in 0..n {
        let r_max = (0..n)
            .map(|c| a_in[r * n + c].val().abs())
            .fold(0.0_f64, f64::max);
        if !r_max.is_finite() || r_max == 0.0 {
            return None;
        }
        row_scale[r] = 1.0 / r_max.sqrt();
    }
    for c in 0..n {
        let c_max = (0..n)
            .map(|r| a_in[r * n + c].val().abs() * row_scale[r])
            .fold(0.0_f64, f64::max);
        if !c_max.is_finite() || c_max == 0.0 {
            return None;
        }
        col_scale[c] = 1.0 / c_max;
    }

    let mut a = vec![T::zero(); n * n];
    let mut b = b_in.to_vec();
    for r in 0..n {
        for y in &mut b[r * width..(r + 1) * width] {
            *y = *y * row_scale[r];
        }
        for c in 0..n {
            a[r * n + c] = a_in[r * n + c] * (row_scale[r] * col_scale[c]);
        }
    }
    let mut col_perm: Vec<usize> = (0..n).collect();

    let max_entry = a.iter().map(|x| x.val().abs()).fold(0.0_f64, f64::max);
    if !max_entry.is_finite() || max_entry == 0.0 {
        return None;
    }

    for k in 0..n {
        let mut best_val = -1.0_f64;
        let mut piv_r = k;
        let mut piv_c = k;
        for r in k..n {
            for c in k..n {
                let v = a[r * n + c].val().abs();
                if v > best_val {
                    best_val = v;
                    piv_r = r;
                    piv_c = c;
                }
            }
        }
        if !best_val.is_finite() || best_val <= 1e-13 * max_entry {
            return None;
        }
        if piv_r != k {
            for c in 0..n {
                a.swap(k * n + c, piv_r * n + c);
            }
            for j in 0..width {
                b.swap(k * width + j, piv_r * width + j);
            }
        }
        if piv_c != k {
            for r in 0..n {
                a.swap(r * n + k, r * n + piv_c);
            }
            col_perm.swap(k, piv_c);
        }
        let piv = a[k * n + k];
        if !piv.all_lanes_finite() || piv.val() == 0.0 {
            return None;
        }
        for c in k..n {
            a[k * n + c] /= piv;
        }
        for y in &mut b[k * width..(k + 1) * width] {
            *y /= piv;
        }
        for r in 0..n {
            if r != k {
                let factor = a[r * n + k];
                if factor.val() != 0.0 || factor.has_nonzero_derivative_lanes() {
                    for c in k..n {
                        let piv_kc = a[k * n + c];
                        a[r * n + c] -= factor * piv_kc;
                    }
                    for j in 0..width {
                        let bk = b[k * width + j];
                        b[r * width + j] -= factor * bk;
                    }
                }
            }
        }
    }

    let mut x = vec![T::zero(); b.len()];
    for k in 0..n {
        let col = col_perm[k];
        for j in 0..width {
            let value = b[k * width + j] * col_scale[col];
            if !value.all_lanes_finite() {
                return None;
            }
            x[col * width + j] = value;
        }
    }
    Some(x)
}

/// Discount curve fitted to fixed-coupon bond clean/dirty quotes (`QuantLib::FittedBondDiscountCurve`).
#[derive(Debug, Clone, PartialEq)]
pub struct FittedBondDiscountCurve<T: Real = f64, Base = NoBaseCurve> {
    reference_date: Date,
    day_counter: DayCounter,
    max_date: Date,
    max_time: f64,
    family: BondFitFamily,
    base: Base,
    base_time_offset: f64,
    min_cutoff_time: f64,
    max_cutoff_time: f64,
    parameters: Vec<T>,
    primal_parameters: Vec<f64>,
    weights: Vec<f64>,
    minimum_cost_value: f64,
    rmse: f64,
    iterations: usize,
    converged: bool,
    number_of_bonds: usize,
    ift_jacobian: Option<DMatrix<f64>>,
}

impl<T: Real> FittedBondDiscountCurve<T, NoBaseCurve> {
    /// Fit a standalone parametric discount curve directly to bond helpers.
    pub fn fit(
        reference_date: Date,
        day_counter: DayCounter,
        helpers: &[BondFitHelper<T>],
        method: impl Into<BondFitFamily>,
    ) -> Result<Self, FittedBondCurveError> {
        TapeScope::rollback_on_err(|| {
            Self::fit_with_options(
                reference_date,
                day_counter,
                helpers,
                method,
                &BondFitOptions::default(),
            )
        })
    }

    /// Fit a standalone parametric discount curve with custom optimization/regularization options.
    pub fn fit_with_options(
        reference_date: Date,
        day_counter: DayCounter,
        helpers: &[BondFitHelper<T>],
        method: impl Into<BondFitFamily>,
        options: &BondFitOptions,
    ) -> Result<Self, FittedBondCurveError> {
        TapeScope::rollback_on_err(|| {
            Self::fit_internal(
                reference_date,
                day_counter,
                helpers,
                method.into(),
                NoBaseCurve,
                options,
            )
        })
    }

    /// Construct a curve directly from precalculated parameters without running optimization.
    pub fn from_parameters(
        reference_date: Date,
        day_counter: DayCounter,
        max_date: Date,
        method: impl Into<BondFitFamily>,
        parameters: Vec<T>,
    ) -> Result<Self, FittedBondCurveError> {
        Self::from_parameters_with_cutoffs(
            reference_date,
            day_counter,
            max_date,
            method.into(),
            NoBaseCurve,
            parameters,
            0.0,
            f64::INFINITY,
        )
    }
}

impl<T: Real, Base: YieldTermStructure<T>> FittedBondDiscountCurve<T, Base> {
    /// Fit an additive zero-spread parametric curve (`SpreadFittingMethod`) over `spread_method.base`.
    pub fn fit_spreaded(
        reference_date: Date,
        day_counter: DayCounter,
        helpers: &[BondFitHelper<T>],
        spread_method: SpreadedBondFit<Base>,
    ) -> Result<Self, FittedBondCurveError> {
        TapeScope::rollback_on_err(|| {
            Self::fit_spreaded_with_options(
                reference_date,
                day_counter,
                helpers,
                spread_method,
                &BondFitOptions::default(),
            )
        })
    }

    /// Fit an additive zero-spread parametric curve with custom optimization/regularization options.
    pub fn fit_spreaded_with_options(
        reference_date: Date,
        day_counter: DayCounter,
        helpers: &[BondFitHelper<T>],
        spread_method: SpreadedBondFit<Base>,
        options: &BondFitOptions,
    ) -> Result<Self, FittedBondCurveError> {
        TapeScope::rollback_on_err(|| {
            Self::fit_internal(
                reference_date,
                day_counter,
                helpers,
                spread_method.family,
                spread_method.base,
                options,
            )
        })
    }

    /// Construct a spreaded curve directly from precalculated spread parameters without fitting.
    pub fn from_spread_parameters(
        reference_date: Date,
        day_counter: DayCounter,
        max_date: Date,
        spread_method: SpreadedBondFit<Base>,
        parameters: Vec<T>,
    ) -> Result<Self, FittedBondCurveError> {
        Self::from_parameters_with_cutoffs(
            reference_date,
            day_counter,
            max_date,
            spread_method.family,
            spread_method.base,
            parameters,
            0.0,
            f64::INFINITY,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_parameters_with_cutoffs(
        reference_date: Date,
        day_counter: DayCounter,
        max_date: Date,
        family: BondFitFamily,
        base: Base,
        parameters: Vec<T>,
        min_cutoff_time: f64,
        max_cutoff_time: f64,
    ) -> Result<Self, FittedBondCurveError> {
        family.validate()?;
        if max_date < reference_date {
            return Err(FittedBondCurveError::InvalidMethod(
                "max_date cannot precede reference_date",
            ));
        }
        if !min_cutoff_time.is_finite()
            || min_cutoff_time < 0.0
            || max_cutoff_time.is_nan()
            || min_cutoff_time > max_cutoff_time
        {
            return Err(FittedBondCurveError::InvalidCutoffs);
        }
        if parameters.len() != family.size() {
            return Err(FittedBondCurveError::GuessLengthMismatch {
                expected: family.size(),
                actual: parameters.len(),
            });
        }
        if parameters.iter().any(|p| !p.all_lanes_finite()) {
            return Err(FittedBondCurveError::InvalidMethod(
                "parameters must be finite",
            ));
        }
        if let Some((indices, message)) = family.positive_decays()
            && parameters[indices].iter().any(|x| x.val() <= 0.)
        {
            return Err(FittedBondCurveError::InvalidMethod(message));
        }
        let base_time_offset = validate_base_for(&base, reference_date, &day_counter)?;
        let max_time = curve_time(&day_counter, reference_date, max_date);
        let primal_parameters = parameters.iter().map(|p| p.val()).collect();
        Ok(Self {
            reference_date,
            day_counter,
            max_date,
            max_time,
            family,
            base,
            base_time_offset,
            min_cutoff_time,
            max_cutoff_time,
            parameters,
            primal_parameters,
            weights: Vec::new(),
            minimum_cost_value: 0.0,
            rmse: 0.0,
            iterations: 0,
            converged: true,
            number_of_bonds: 0,
            ift_jacobian: None,
        })
    }

    fn fit_internal(
        reference_date: Date,
        day_counter: DayCounter,
        helpers: &[BondFitHelper<T>],
        family: BondFitFamily,
        base: Base,
        options: &BondFitOptions,
    ) -> Result<Self, FittedBondCurveError> {
        family.validate()?;
        if helpers.is_empty() {
            return Err(FittedBondCurveError::EmptyHelpers);
        }
        if !options.accuracy.is_finite() || options.accuracy <= 0.0 || options.max_iterations == 0 {
            return Err(FittedBondCurveError::InvalidMethod(
                "accuracy and max_iterations must be positive",
            ));
        }
        if !options.min_cutoff_time.is_finite()
            || options.min_cutoff_time < 0.0
            || options.max_cutoff_time.is_nan()
            || options.min_cutoff_time > options.max_cutoff_time
        {
            return Err(FittedBondCurveError::InvalidCutoffs);
        }

        let p = family.size();
        if let Some(g) = &options.initial_guess {
            if g.len() != p {
                return Err(FittedBondCurveError::GuessLengthMismatch {
                    expected: p,
                    actual: g.len(),
                });
            }
            if g.iter().any(|v| !v.is_finite()) {
                return Err(FittedBondCurveError::InvalidMethod(
                    "initial_guess entries must be finite",
                ));
            }
        }
        if let Some(l2) = &options.l2_penalty {
            if l2.len() != p {
                return Err(FittedBondCurveError::L2PenaltyLengthMismatch {
                    expected: p,
                    actual: l2.len(),
                });
            }
            for (idx, &lam) in l2.iter().enumerate() {
                if !lam.is_finite() || lam < 0.0 {
                    return Err(FittedBondCurveError::InvalidL2Penalty { index: idx });
                }
            }
            if options.initial_guess.is_none() {
                return Err(FittedBondCurveError::L2PenaltyRequiresGuess);
            }
        }

        let (mut lower, mut upper) = family.default_bounds();
        if let Some(lo) = &options.lower_bounds {
            if lo.len() != p {
                return Err(FittedBondCurveError::GuessLengthMismatch {
                    expected: p,
                    actual: lo.len(),
                });
            }
            lower.clone_from(lo);
        }
        if let Some(hi) = &options.upper_bounds {
            if hi.len() != p {
                return Err(FittedBondCurveError::GuessLengthMismatch {
                    expected: p,
                    actual: hi.len(),
                });
            }
            upper.clone_from(hi);
        }
        if let Some((indices, _)) = family.positive_decays() {
            for lo in &mut lower[indices] {
                if *lo <= 0. {
                    *lo = f64::from_bits(1);
                }
            }
        }
        for idx in 0..p {
            if lower[idx].is_nan()
                || upper[idx].is_nan()
                || lower[idx] > upper[idx]
                || lower[idx] == f64::INFINITY
                || upper[idx] == f64::NEG_INFINITY
            {
                return Err(FittedBondCurveError::InvalidBounds { index: idx });
            }
        }

        let base_time_offset = validate_base_for(&base, reference_date, &day_counter)?;

        let m = helpers.len();
        if let Some(ws) = &options.weights {
            if ws.len() != m {
                return Err(FittedBondCurveError::WeightLengthMismatch {
                    expected: m,
                    actual: ws.len(),
                });
            }
            for (idx, &w) in ws.iter().enumerate() {
                if !w.is_finite() || w <= 0.0 {
                    return Err(FittedBondCurveError::InvalidWeight { index: idx });
                }
            }
        }

        let mut resolved = Vec::with_capacity(m);
        let mut max_date = reference_date;
        let mut pillar_yields = Vec::with_capacity(m);
        let mut weights = vec![0.0; m];
        let use_explicit_options_weights = options.weights.is_some();
        let all_default_weights =
            !use_explicit_options_weights && helpers.iter().all(|h| h.weight.is_none());

        for (idx, h) in helpers.iter().enumerate() {
            if h.settlement < reference_date {
                return Err(FittedBondCurveError::SettlementBeforeReference {
                    index: idx,
                    settlement: h.settlement,
                    reference: reference_date,
                });
            }
            if h.payments_per_100.is_empty() {
                return Err(FittedBondCurveError::NotTradable { index: idx });
            }
            let q_val = h.quote_value();
            if !q_val.all_lanes_finite() {
                return Err(FittedBondCurveError::InvalidQuote { index: idx });
            }
            let settlement_time = curve_time(&day_counter, reference_date, h.settlement);
            let mut payments = Vec::with_capacity(h.payments_per_100.len());
            for &(pay_date, amt) in &h.payments_per_100 {
                let t_pay = curve_time(&day_counter, reference_date, pay_date);
                if !t_pay.is_finite() || t_pay < settlement_time {
                    return Err(FittedBondCurveError::InvalidQuote { index: idx });
                }
                payments.push((t_pay, amt));
                max_date = max_date.max(pay_date);
            }
            let t_mat = payments.last().unwrap().0;
            let duration = h.inverse_modified_duration_f64(&day_counter);
            let d_log_weight =
                if let Some(w) = options.weights.as_ref().map(|ws| ws[idx]).or(h.weight) {
                    if !w.is_finite() || w <= 0. {
                        return Err(FittedBondCurveError::InvalidWeight { index: idx });
                    }
                    weights[idx] = w;
                    if let Ok((ytm, _, _)) = duration {
                        pillar_yields.push((t_mat, ytm));
                    }
                    0.
                } else {
                    let (ytm, inv_dur, slope) = duration?;
                    weights[idx] = inv_dur;
                    pillar_yields.push((t_mat, ytm));
                    slope
                };

            resolved.push(ResolvedBondHelper {
                settlement_time,
                payments_per_100: payments,
                accrued_deduction: h.accrued_deduction,
                primal_quote: q_val.val(),
                d_log_weight,
            });
        }

        if all_default_weights {
            let norm = weights.iter().fold(0.0_f64, |acc, &w| acc.hypot(w));
            if !norm.is_finite() || norm <= 0.0 {
                return Err(FittedBondCurveError::InvalidWeight { index: 0 });
            }
            for w in &mut weights {
                *w /= norm;
            }
        }

        // A common multiplier of the least-squares residuals cannot
        // change the minimizer. Keep the optimizer and the IFT in the
        // same units, including any independently supplied L2 penalty.
        let original_weights = weights;
        let penalties = options.l2_penalty.as_deref().unwrap_or(&[]);
        let scale = if all_default_weights {
            1.
        } else {
            original_weights
                .iter()
                .copied()
                .chain(penalties.iter().map(|x| x.sqrt()))
                .fold(0., f64::max)
        };
        let weights: Vec<_> = original_weights.iter().map(|&w| w / scale).collect();
        let l2: Vec<_> = penalties.iter().map(|&x| x / scale / scale).collect();

        // Reuse the same base discounts for optimization and for the final AD lift.
        let base_settle: Vec<T> = resolved
            .iter()
            .map(|r| eval_base_discount(&base, base_time_offset, r.settlement_time))
            .collect();
        let base_payments: Vec<Vec<T>> = resolved
            .iter()
            .map(|r| {
                r.payments_per_100
                    .iter()
                    .map(|&(t, _)| eval_base_discount(&base, base_time_offset, t))
                    .collect()
            })
            .collect();
        if base_settle
            .iter()
            .chain(base_payments.iter().flatten())
            .any(|d| !d.all_lanes_finite() || d.val() <= 0.)
        {
            return Err(FittedBondCurveError::InvalidBaseDiscount);
        }
        let base_settle_primal: Vec<_> = base_settle.iter().map(|v| v.val()).collect();
        let base_payments_primal: Vec<Vec<_>> = base_payments
            .iter()
            .map(|row| row.iter().map(|v| v.val()).collect())
            .collect();

        let spread_pillars: Vec<(f64, f64)> = TapeScope::probe(|| {
            pillar_yields
                .into_iter()
                .map(|(t, y)| {
                    let z_base = eval_base_zero_rate(&base, base_time_offset, t).val();
                    (t, y.ln_1p() - z_base)
                })
                .collect()
        });

        let seeds = match &options.initial_guess {
            Some(g) => vec![clamp_box(g, &lower, &upper)],
            None => build_initial_seeds(
                &family,
                &resolved,
                &weights,
                &base_settle_primal,
                &base_payments_primal,
                &spread_pillars,
                &lower,
                &upper,
            ),
        };

        let prior = options.initial_guess.as_deref().unwrap_or(&[]);
        let min_cut = options.min_cutoff_time;
        let max_cut = options.max_cutoff_time;

        let fit_ctx = FitContext {
            family: &family,
            resolved: &resolved,
            normalize_weights: all_default_weights,
            weight_scale: scale,
            lower: &lower,
            upper: &upper,
            l2: &l2,
            prior,
            min_cut,
            max_cut,
        };

        let eval_residuals_and_jac = |theta: &[f64]| -> Option<(DVector<f64>, DMatrix<f64>)> {
            if theta.iter().any(|v| !v.is_finite()) {
                return None;
            }
            for i in 0..p {
                if theta[i] < lower[i] - 1e-15 || theta[i] > upper[i] + 1e-15 {
                    return None;
                }
            }
            let theta_jet: Vec<HessJet<f64>> = theta
                .iter()
                .enumerate()
                .map(|(idx, &v)| HessJet::variable(v, idx, p, false))
                .collect();
            let n_rows = m + l2.len();
            let mut res = DVector::zeros(n_rows);
            let mut jac = DMatrix::zeros(n_rows, p);

            for i in 0..m {
                let rh = &resolved[i];
                let implied = eval_helper_implied_price_jet(
                    &family,
                    &theta_jet,
                    rh,
                    HessJet::constant(base_settle_primal[i], p, false),
                    |c_idx| HessJet::constant(base_payments_primal[i][c_idx], p, false),
                    (min_cut, max_cut),
                    None,
                    |d| d.val.is_finite() && d.val > 0.0 && d.grad.iter().all(|g| g.is_finite()),
                )?;
                if !implied.val.is_finite() || implied.grad.iter().any(|g| !g.is_finite()) {
                    return None;
                }
                let wi = weights[i];
                res[i] = wi * (implied.val - rh.primal_quote);
                for col in 0..p {
                    jac[(i, col)] = wi * implied.grad[col];
                }
            }

            for (k, &lam) in l2.iter().enumerate() {
                let s = lam.sqrt();
                res[m + k] = s * (theta[k] - prior[k]);
                jac[(m + k, k)] = s;
            }
            Some((res, jac))
        };

        let mut best_theta: Option<Vec<f64>> = None;
        let mut best_cost = f64::INFINITY;
        let mut total_iters = 0usize;

        for seed in seeds {
            let (cand_theta, cand_cost, cand_iters) =
                optimize_from_seed(&seed, &lower, &upper, options, &eval_residuals_and_jac)?;
            total_iters += cand_iters;
            if cand_cost < best_cost {
                best_cost = cand_cost;
                best_theta = Some(cand_theta);
            }
            if best_cost <= options.accuracy * options.accuracy {
                break;
            }
        }

        let theta_star = best_theta.ok_or(FittedBondCurveError::OptimizationFailed(
            "no feasible parameter vector found",
        ))?;
        if !best_cost.is_finite() {
            return Err(FittedBondCurveError::OptimizationFailed(
                "non-finite minimum cost",
            ));
        }

        // Exact full-Newton polish using analytical second derivatives `HessJet<f64>`
        // so nonzero-residual (overdetermined) fits attain machine-precision stationarity.
        let (theta_star, best_cost, projected_gradient) = polish_full_newton_stationarity(
            theta_star,
            best_cost,
            &fit_ctx,
            &weights,
            &base_settle_primal,
            &base_payments_primal,
        );
        let converged = best_cost <= options.accuracy * options.accuracy
            || projected_gradient <= options.accuracy.max(1e-8);

        let minimum_cost_value = best_cost * scale * scale;
        if !minimum_cost_value.is_finite() {
            return Err(FittedBondCurveError::OptimizationFailed(
                "unrepresentable cost",
            ));
        }
        // Compute unweighted price RMSE in quote points.
        let mut quote_error = 0.0_f64;
        for (i, rh) in resolved.iter().enumerate() {
            let ds =
                eval_cutoff_discount(&family, &theta_star, rh.settlement_time, min_cut, max_cut)
                    * base_settle_primal[i];
            let mut dirty = 0.0;
            for (c_idx, &(t_pay, amt)) in rh.payments_per_100.iter().enumerate() {
                let dp = eval_cutoff_discount(&family, &theta_star, t_pay, min_cut, max_cut)
                    * base_payments_primal[i][c_idx];
                dirty += (dp / ds) * amt;
            }
            let diff = (dirty - rh.accrued_deduction) - rh.primal_quote;
            quote_error = quote_error.hypot(diff);
        }
        let rmse = quote_error / (m as f64).sqrt();

        // Compute primal IFT sensitivity matrix d(theta)/d(q) and lift `theta_star` into `T`.
        let (parameters, ift_jacobian) = lift_parameters_ift(
            &fit_ctx,
            &base_settle,
            &base_payments,
            &day_counter,
            helpers,
            &weights,
            &base_settle_primal,
            &base_payments_primal,
            use_explicit_options_weights,
            &theta_star,
            converged,
        )?;

        let max_time = curve_time(&day_counter, reference_date, max_date);
        Ok(Self {
            reference_date,
            day_counter,
            max_date,
            max_time,
            family,
            base,
            base_time_offset,
            min_cutoff_time: min_cut,
            max_cutoff_time: max_cut,
            parameters,
            primal_parameters: theta_star,
            weights: original_weights,
            minimum_cost_value,
            rmse,
            iterations: total_iters,
            converged,
            number_of_bonds: m,
            ift_jacobian,
        })
    }

    pub fn parameters(&self) -> &[T] {
        &self.parameters
    }

    pub fn primal_parameters(&self) -> &[f64] {
        &self.primal_parameters
    }

    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    pub fn minimum_cost_value(&self) -> f64 {
        self.minimum_cost_value
    }

    pub fn rmse(&self) -> f64 {
        self.rmse
    }

    pub fn iterations(&self) -> usize {
        self.iterations
    }

    pub fn converged(&self) -> bool {
        self.converged
    }

    pub fn number_of_bonds(&self) -> usize {
        self.number_of_bonds
    }

    pub fn max_date(&self) -> Date {
        self.max_date
    }

    pub fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    pub fn family(&self) -> &BondFitFamily {
        &self.family
    }

    pub fn base_curve(&self) -> &Base {
        &self.base
    }

    /// Sensitivity matrix $\partial \theta^* / \partial q \in \mathbb{R}^{p \times m}$ at the primal optimum.
    /// Unavailable for unconverged or singular fits and for direct parameter input.
    pub fn ift_parameter_jacobian(&self) -> Option<&DMatrix<f64>> {
        self.ift_jacobian.as_ref()
    }

    /// Checked discount factor rejecting times past `max_date` (matching QuantLib when extrapolation is off).
    pub fn try_discount_checked(&self, t: f64) -> Result<T, FittedBondCurveError> {
        if !t.is_finite() || t < 0.0 {
            return Err(FittedBondCurveError::InvalidMethod(
                "discount time must be finite and non-negative",
            ));
        }
        if t > self.max_time + 1e-12 {
            return Err(FittedBondCurveError::PastMaxDate {
                time: t,
                max_time: self.max_time,
            });
        }
        TapeScope::rollback_on_err(|| self.positive_discount(t))
    }

    fn positive_discount(&self, t: f64) -> Result<T, FittedBondCurveError> {
        let df = self.discount_factor(t);
        if df.all_lanes_finite() && df.val() > 0. {
            Ok(df)
        } else {
            Err(FittedBondCurveError::InvalidBaseDiscount)
        }
    }

    /// Parametric spread discount factor $d_{\text{spread}}(t)$ (equals `discount_factor(t)` when unspreaded).
    pub fn spread_discount_factor(&self, t: f64) -> T {
        eval_cutoff_discount(
            &self.family,
            &self.parameters,
            t,
            self.min_cutoff_time,
            self.max_cutoff_time,
        )
    }

    /// Parametric continuous zero-rate spread $s(t)$ (equals `zero_rate(t)` when unspreaded).
    pub fn spread_zero_rate(&self, t: f64) -> T {
        eval_cutoff_zero_rate(
            &self.family,
            &self.parameters,
            t,
            self.min_cutoff_time,
            self.max_cutoff_time,
        )
    }

    /// Model-implied clean or dirty quote (matching `helper.quote()` convention) on this curve.
    pub fn implied_quote<Q: Real>(
        &self,
        helper: &BondFitHelper<Q>,
    ) -> Result<T, FittedBondCurveError> {
        TapeScope::rollback_on_err(|| {
            if helper.settlement < self.reference_date {
                return Err(FittedBondCurveError::SettlementBeforeReference {
                    index: 0,
                    settlement: helper.settlement,
                    reference: self.reference_date,
                });
            }
            let t_settle = curve_time(&self.day_counter, self.reference_date, helper.settlement);
            let ds = self.positive_discount(t_settle)?;
            let mut dirty = T::zero();
            for &(pay_date, amt) in &helper.payments_per_100 {
                let t_pay = curve_time(&self.day_counter, self.reference_date, pay_date);
                let dp = self.positive_discount(t_pay)?;
                dirty += (dp / ds) * amt;
            }
            let implied = dirty - helper.accrued_deduction;
            if !implied.all_lanes_finite() {
                return Err(DatedFixedBondError::NonFinite.into());
            }
            Ok(implied)
        })
    }
}

impl<T: Real, Base: YieldTermStructure<T>> YieldTermStructure<T>
    for FittedBondDiscountCurve<T, Base>
{
    fn reference_date(&self) -> Date {
        self.reference_date
    }

    fn discount_factor(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t <= 0.0 && self.family.constrain_at_zero() && self.min_cutoff_time == 0.0 {
            return T::one();
        }
        self.spread_discount_factor(t) * eval_base_discount(&self.base, self.base_time_offset, t)
    }

    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        self.spread_zero_rate(t) + eval_base_zero_rate(&self.base, self.base_time_offset, t)
    }

    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        eval_cutoff_instantaneous_forward(
            &self.family,
            &self.parameters,
            t,
            self.min_cutoff_time,
            self.max_cutoff_time,
        ) + eval_base_instantaneous_forward(&self.base, self.base_time_offset, t)
    }

    fn integration_knots(&self) -> &[f64] {
        self.base.integration_knots()
    }
}

// ============================================================================
// Optimization & Deterministic Initialization Helpers
// ============================================================================

fn clamp_box(x: &[f64], lo: &[f64], hi: &[f64]) -> Vec<f64> {
    x.iter()
        .enumerate()
        .map(|(i, &v)| v.clamp(lo[i], hi[i]))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn build_initial_seeds(
    family: &BondFitFamily,
    resolved: &[ResolvedBondHelper],
    weights: &[f64],
    base_settle: &[f64],
    base_payments: &[Vec<f64>],
    spread_pillars: &[(f64, f64)],
    lower: &[f64],
    upper: &[f64],
) -> Vec<Vec<f64>> {
    let avg_rate = if spread_pillars.is_empty() {
        0.03
    } else {
        spread_pillars.iter().map(|(_, r)| *r).sum::<f64>() / spread_pillars.len() as f64
    };
    let short_rate = spread_pillars.first().map_or(avg_rate, |(_, r)| *r);
    let long_rate = spread_pillars.last().map_or(avg_rate, |(_, r)| *r);

    let mut seeds = Vec::new();
    match family {
        BondFitFamily::NelsonSiegel(m) => {
            for tau in [1.5_f64, 3.0, 0.7] {
                let d_param = match m.decay_mode {
                    DecayParameterization::Tau => tau,
                    DecayParameterization::Kappa => 1.0 / tau,
                };
                if let Some(ols) = fit_ols_nss_seed(spread_pillars, tau, None) {
                    seeds.push(clamp_box(&[ols[0], ols[1], ols[2], d_param], lower, upper));
                }
                seeds.push(clamp_box(
                    &[long_rate, short_rate - long_rate, 0.01, d_param],
                    lower,
                    upper,
                ));
                seeds.push(clamp_box(
                    &[long_rate, short_rate - long_rate, -0.01, d_param],
                    lower,
                    upper,
                ));
            }
        }
        BondFitFamily::Svensson(m) => {
            for (tau1, tau2) in [(1.2_f64, 5.0_f64), (0.6, 3.0), (2.0, 8.0)] {
                let (d1, d2) = match m.decay_mode {
                    DecayParameterization::Tau => (tau1, tau2),
                    DecayParameterization::Kappa => (1.0 / tau1, 1.0 / tau2),
                };
                if let Some(ols) = fit_ols_nss_seed(spread_pillars, tau1, Some(tau2)) {
                    seeds.push(clamp_box(
                        &[ols[0], ols[1], ols[2], ols[3], d1, d2],
                        lower,
                        upper,
                    ));
                }
                seeds.push(clamp_box(
                    &[long_rate, short_rate - long_rate, 0.01, -0.01, d1, d2],
                    lower,
                    upper,
                ));
            }
        }
        BondFitFamily::ExponentialSplines(m) => {
            if let Some(k) = m.fixed_kappa {
                if let Some(c) = solve_affine_discount_seed(
                    family,
                    resolved,
                    weights,
                    base_settle,
                    base_payments,
                    None,
                ) {
                    seeds.push(clamp_box(&c, lower, upper));
                }
                let _ = k;
                seeds.push(clamp_box(&vec![0.0; m.size()], lower, upper));
            } else {
                for kappa in [0.08_f64, 0.15, 0.04, 0.3] {
                    if let Some(mut c) = solve_affine_discount_seed(
                        family,
                        resolved,
                        weights,
                        base_settle,
                        base_payments,
                        Some(kappa),
                    ) {
                        c.push(kappa);
                        seeds.push(clamp_box(&c, lower, upper));
                    }
                }
                let mut fallback = vec![0.0; m.size()];
                fallback[m.size() - 1] = 0.1;
                seeds.push(clamp_box(&fallback, lower, upper));
            }
        }
        BondFitFamily::CubicBSplines(_) => {
            if let Some(c) = solve_affine_discount_seed(
                family,
                resolved,
                weights,
                base_settle,
                base_payments,
                None,
            ) {
                seeds.push(clamp_box(&c, lower, upper));
            }
            seeds.push(clamp_box(&vec![1.0; family.size()], lower, upper));
        }
        BondFitFamily::SimplePolynomial(m) => match m.target {
            SimplePolynomialTarget::DiscountFactor => {
                if let Some(c) = solve_affine_discount_seed(
                    family,
                    resolved,
                    weights,
                    base_settle,
                    base_payments,
                    None,
                ) {
                    seeds.push(clamp_box(&c, lower, upper));
                }
                let mut fallback = vec![0.0; m.size()];
                if !m.constrain_at_zero {
                    fallback[0] = 1.0;
                }
                if m.size() > usize::from(!m.constrain_at_zero) {
                    fallback[usize::from(!m.constrain_at_zero)] = -avg_rate;
                }
                seeds.push(clamp_box(&fallback, lower, upper));
            }
            SimplePolynomialTarget::ZeroYield => {
                let mut guess = vec![0.0; m.size()];
                guess[0] = avg_rate;
                seeds.push(clamp_box(&guess, lower, upper));
            }
        },
    }
    seeds
}

fn fit_ols_nss_seed(pillars: &[(f64, f64)], tau1: f64, tau2: Option<f64>) -> Option<[f64; 4]> {
    let cols = if tau2.is_some() { 4 } else { 3 };
    if pillars.len() < cols {
        return None;
    }
    let mut a = DMatrix::zeros(pillars.len(), cols);
    let mut b = DVector::zeros(pillars.len());
    for (i, &(t, r)) in pillars.iter().enumerate() {
        if t <= 0.0 || !r.is_finite() {
            return None;
        }
        let (h1, h2) = svensson_loadings(t, tau1);
        a[(i, 0)] = 1.0;
        a[(i, 1)] = h1;
        a[(i, 2)] = h2;
        if let Some(t2) = tau2 {
            let (_, h2_long) = svensson_loadings(t, t2);
            a[(i, 3)] = h2_long;
        }
        b[i] = r;
    }
    let sol = a.svd(true, true).solve(&b, 1e-8).ok()?;
    if sol.iter().any(|v| !v.is_finite() || v.abs() > 5.0) {
        return None;
    }
    Some([sol[0], sol[1], sol[2], if cols == 4 { sol[3] } else { 0.0 }])
}

// Linearized cashflow least-squares initializer for basis-linear discount families:
// sum_c A_{i,c} d(theta, t_{i,c}) - (q_i + accrued_i) d(theta, t_{i,settle}) ≈ 0.
fn solve_affine_discount_seed(
    family: &BondFitFamily,
    resolved: &[ResolvedBondHelper],
    weights: &[f64],
    base_settle: &[f64],
    base_payments: &[Vec<f64>],
    override_kappa: Option<f64>,
) -> Option<Vec<f64>> {
    let temp_family = match (family, override_kappa) {
        (BondFitFamily::ExponentialSplines(m), Some(k)) => {
            BondFitFamily::ExponentialSplines(ExponentialSplinesBondFit {
                constrain_at_zero: m.constrain_at_zero,
                num_coeffs: m.num_coeffs,
                fixed_kappa: Some(k),
            })
        }
        _ => family.clone(),
    };
    let p = temp_family.size();
    let m = resolved.len();
    let zero_jets: Vec<HessJet<f64>> = (0..p)
        .map(|idx| HessJet::variable(0.0, idx, p, false))
        .collect();

    let mut mat = DMatrix::zeros(m, p);
    let mut rhs = DVector::zeros(m);
    for i in 0..m {
        let rh = &resolved[i];
        let dirty_target = rh.primal_quote + rh.accrued_deduction;
        let expr = eval_helper_implied_price_jet(
            &temp_family,
            &zero_jets,
            rh,
            HessJet::constant(base_settle[i], p, false),
            |c_idx| HessJet::constant(base_payments[i][c_idx], p, false),
            (0.0, f64::INFINITY),
            Some(dirty_target),
            |_| true,
        )
        .unwrap();
        let w = weights[i];
        rhs[i] = -w * expr.val;
        for col in 0..p {
            mat[(i, col)] = w * expr.grad[col];
        }
    }
    let sol = mat.svd(true, true).solve(&rhs, 1e-10).ok()?;
    let vec: Vec<f64> = sol.iter().copied().collect();
    // Verify positive discount factors at all helper payment times before accepting the seed.
    for (i, rh) in resolved.iter().enumerate() {
        let ds = eval_raw_discount(&temp_family, &vec, rh.settlement_time) * base_settle[i];
        if !ds.is_finite() || ds <= 1e-6 {
            return None;
        }
        for (c_idx, &(t_pay, _)) in rh.payments_per_100.iter().enumerate() {
            let dp = eval_raw_discount(&temp_family, &vec, t_pay) * base_payments[i][c_idx];
            if !dp.is_finite() || dp <= 1e-6 {
                return None;
            }
        }
    }
    Some(vec)
}

fn optimize_from_seed<F>(
    seed: &[f64],
    lower: &[f64],
    upper: &[f64],
    options: &BondFitOptions,
    eval_res_jac: &F,
) -> Result<(Vec<f64>, f64, usize), FittedBondCurveError>
where
    F: Fn(&[f64]) -> Option<(DVector<f64>, DMatrix<f64>)>,
{
    let p = seed.len();
    let mut current = clamp_box(seed, lower, upper);
    let mut iters = 0usize;

    // Ensure initial point is domain-feasible; shrink towards neutral if needed.
    if eval_res_jac(&current).is_none() {
        let mut found = false;
        for shrink in [0.5_f64, 0.1, 0.0] {
            let trial: Vec<f64> = current
                .iter()
                .enumerate()
                .map(|(i, &v)| (v * shrink).clamp(lower[i], upper[i]))
                .collect();
            if eval_res_jac(&trial).is_some() {
                current = trial;
                found = true;
                break;
            }
        }
        if !found {
            return Err(FittedBondCurveError::OptimizationFailed(
                "initial parameter guess produces non-positive or non-finite discount factors",
            ));
        }
    }

    if options.optimizer == FittedBondOptimizer::LevenbergMarquardt {
        let n_rows = eval_res_jac(&current).unwrap().0.len();
        let lm_tol = options.accuracy.min(1e-12);
        let penalty_vec = DVector::from_element(n_rows, 1e8);
        let zero_jac = DMatrix::zeros(n_rows, p);
        let lm_calls = std::cell::Cell::new(0usize);

        let lm_res = levenberg_marquardt(
            DVector::from_column_slice(&current),
            |x_vec| {
                lm_calls.set(lm_calls.get() + 1);
                match eval_res_jac(x_vec.as_slice()) {
                    Some((r, j)) => (r, j),
                    // Finite barrier causes `levenberg_marquardt` to increase damping `lambda`
                    // and shrink infeasible trial steps rather than aborting on NaN.
                    None => (penalty_vec.clone(), zero_jac.clone()),
                }
            },
            lm_tol,
            options.max_iterations,
        );
        iters += lm_calls.get();
        if let Ok(sol) = lm_res {
            let clamped = clamp_box(sol.as_slice(), lower, upper);
            if eval_res_jac(&clamped).is_some() {
                current = clamped;
            }
        }

        // Damped Gauss-Newton / LM refinement with box projection for tight stationarity
        // on both exact and nonzero-residual (overdetermined) fits.
        let (mut r, mut j) = eval_res_jac(&current).unwrap();
        let mut cost = r.norm_squared();
        let mut lambda = 1e-8_f64;
        let max_polish = options.max_iterations.min(200);
        for _ in 0..max_polish {
            let grad = j.tr_mul(&r);
            let pg_norm = projected_grad_inf_norm(&current, grad.as_slice(), lower, upper);
            if pg_norm <= 1e-12 || cost <= 1e-28 {
                break;
            }
            let jtj = j.tr_mul(&j);
            let rhs = -&grad;
            let mut step_accepted = false;
            for _ in 0..24 {
                let mut a = jtj.clone();
                for d_idx in 0..p {
                    let diag_scale = a[(d_idx, d_idx)].abs().max(1.0);
                    a[(d_idx, d_idx)] += lambda * diag_scale;
                }
                let Some(step) = a
                    .clone()
                    .qr()
                    .solve(&rhs)
                    .or_else(|| a.svd(true, true).solve(&rhs, 1e-13).ok())
                else {
                    lambda *= 10.0;
                    continue;
                };
                let trial: Vec<f64> = current
                    .iter()
                    .zip(step.iter())
                    .enumerate()
                    .map(|(i, (&xi, &di))| (xi + di).clamp(lower[i], upper[i]))
                    .collect();
                iters += 1;
                if let Some((rt, jt)) = eval_res_jac(&trial) {
                    let trial_cost = rt.norm_squared();
                    if trial_cost < cost {
                        current = trial;
                        r = rt;
                        j = jt;
                        cost = trial_cost;
                        lambda = (lambda * 0.25).max(1e-14);
                        step_accepted = true;
                        break;
                    }
                }
                lambda *= 10.0;
                if lambda > 1e14 {
                    break;
                }
            }
            if !step_accepted {
                break;
            }
        }
    }

    // Certify KKT / stationarity on the box via `ql_math::minimize_lbfgsb` when needed.
    let (r_now, j_now) = eval_res_jac(&current).ok_or(FittedBondCurveError::OptimizationFailed(
        "infeasible iterate after LM",
    ))?;
    let mut cost_now = r_now.norm_squared();
    let grad_now = j_now.tr_mul(&r_now);
    let pg_now = projected_grad_inf_norm(&current, grad_now.as_slice(), lower, upper);

    if options.optimizer == FittedBondOptimizer::LbfgsB
        || (pg_now > options.accuracy.min(1e-10) && cost_now > 1e-26)
    {
        let cfg = LbfgsbConfig {
            lower: lower.to_vec(),
            upper: upper.to_vec(),
            memory: 12,
            projected_gradient_tol: options.accuracy.min(1e-11),
            relative_f_tol: 1e-15,
            max_iterations: options.max_iterations,
            max_line_search: 40,
            armijo_c1: 1e-4,
            wolfe_c2: 0.9,
        };
        let lbfgs_res = minimize_lbfgsb(&current, &cfg, |x| match eval_res_jac(x) {
            Some((r, j)) => {
                let f = 0.5 * r.norm_squared();
                let g: Vec<f64> = j.tr_mul(&r).iter().copied().collect();
                Ok((f, g))
            }
            // Smooth finite barrier keeps line search inside positive-discount domain.
            None => Ok((1e16, vec![0.0; p])),
        });
        if let Ok(res) = lbfgs_res {
            iters += res.iterations;
            if let Some((r_cand, _)) = eval_res_jac(&res.solution)
                && r_cand.norm_squared() <= cost_now
            {
                current = res.solution;
                cost_now = r_cand.norm_squared();
            }
        }
    }

    Ok((current, cost_now, iters))
}

fn projected_grad_inf_norm(x: &[f64], g: &[f64], lo: &[f64], hi: &[f64]) -> f64 {
    let mut norm = 0.0_f64;
    for i in 0..x.len() {
        let step = (-g[i]).clamp(lo[i] - x[i], hi[i] - x[i]);
        norm = norm.max(step.abs());
    }
    norm
}

struct FitContext<'a> {
    family: &'a BondFitFamily,
    resolved: &'a [ResolvedBondHelper],
    normalize_weights: bool,
    weight_scale: f64,
    lower: &'a [f64],
    upper: &'a [f64],
    l2: &'a [f64],
    prior: &'a [f64],
    min_cut: f64,
    max_cut: f64,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum StationarityMode {
    Polish,
    IftPrimal,
    IftAd,
}

struct StationaritySystem<T: Real> {
    cost: T,
    grad: Vec<T>,
    hess: Vec<T>,
    jtw: Option<Vec<T>>,
}

impl FitContext<'_> {
    #[allow(clippy::too_many_arguments)]
    fn pin_box<T: Real>(
        &self,
        theta: &[T],
        rhs: &mut [T],
        rhs_sign: f64,
        hess: &mut [T],
        mut jtw: Option<(&mut [T], usize)>,
        mu: f64,
    ) {
        let p = theta.len();
        for k in 0..p {
            let (xk, gk) = (theta[k].val(), rhs[k].val() * rhs_sign);
            // The projected optimum stays pinned while its gradient
            // points strictly out of the box, regardless of weight units.
            let at_lo = xk == self.lower[k] && gk > 0.;
            let at_hi = xk == self.upper[k] && gk < 0.;
            if self.lower[k] == self.upper[k] || at_lo || at_hi {
                for c in 0..p {
                    hess[k * p + c] = T::zero();
                    hess[c * p + k] = T::zero();
                }
                hess[k * p + k] = T::one();
                rhs[k] = T::zero();
                if let Some((jtw_mat, m)) = jtw.as_mut() {
                    jtw_mat[k * *m..(k + 1) * *m].fill(T::zero());
                }
            } else if mu > 0.0 {
                let diag_scale = hess[k * p + k].val().abs().max(1.0);
                hess[k * p + k] += T::from_f64(mu * diag_scale);
            }
        }
    }
}

fn assemble_stationarity_system<T: Real>(
    ctx: &FitContext<'_>,
    theta: &[T],
    weights: &[T],
    base_settle: &[T],
    base_payments: &[Vec<T>],
    quote_at: impl Fn(usize) -> T,
    mode: StationarityMode,
) -> Option<StationaritySystem<T>> {
    let p = theta.len();
    let m = ctx.resolved.len();
    let require_positive = mode == StationarityMode::Polish;
    let jets: Vec<HessJet<T>> = theta
        .iter()
        .enumerate()
        .map(|(idx, &v)| HessJet::variable(v, idx, p, true))
        .collect();
    let mut cost = T::zero();
    let mut grad = vec![T::zero(); p];
    let mut hess = vec![T::zero(); p * p];
    let mut jtw = (mode == StationarityMode::IftPrimal).then(|| vec![T::zero(); p * m]);

    for i in 0..m {
        let implied = eval_helper_implied_price_jet(
            ctx.family,
            &jets,
            &ctx.resolved[i],
            HessJet::constant(base_settle[i], p, true),
            |c_idx| HessJet::constant(base_payments[i][c_idx], p, true),
            (ctx.min_cut, ctx.max_cut),
            None,
            |d| !require_positive || (d.val.val().is_finite() && d.val.val() > 0.0),
        )?;
        if require_positive && !implied.val.val().is_finite() {
            return None;
        }
        let w2 = weights[i] * weights[i];
        let res_i = implied.val - quote_at(i);
        if require_positive {
            cost += w2 * res_i * res_i;
        }
        for a in 0..p {
            if let Some(jtw_mat) = jtw.as_mut() {
                // Differentiate the quote-dependent duration weight as well as the residual.
                let shift = res_i * (2. * ctx.resolved[i].d_log_weight);
                jtw_mat[a * m + i] = w2 * implied.grad[a] * (T::one() - shift);
            }
            grad[a] += w2 * res_i * implied.grad[a];
            for b in 0..p {
                hess[a * p + b] +=
                    w2 * (implied.grad[a] * implied.grad[b] + res_i * implied.hess[a * p + b]);
            }
        }
    }
    // Normalizing all default weights couples their derivatives. The common
    // factor multiplies only the data gradient, before adding regularization.
    if ctx.normalize_weights
        && let Some(jtw) = &mut jtw
    {
        for i in 0..m {
            let shift = weights[i] * weights[i] * (2. * ctx.resolved[i].d_log_weight);
            for a in 0..p {
                jtw[a * m + i] += shift * grad[a];
            }
        }
    }
    for (k, &lam) in ctx.l2.iter().enumerate() {
        let diff = theta[k] - ctx.prior[k];
        if require_positive {
            cost += diff * diff * lam;
        }
        grad[k] += diff * lam;
        hess[k * p + k] += T::from_f64(lam);
    }
    if require_positive
        && (!cost.val().is_finite()
            || grad.iter().any(|v| !v.val().is_finite())
            || hess.iter().any(|v| !v.val().is_finite()))
    {
        return None;
    }
    if mode != StationarityMode::Polish {
        ctx.pin_box(
            theta,
            &mut grad,
            1.0,
            &mut hess,
            jtw.as_deref_mut().map(|j| (j, m)),
            0.0,
        );
    }
    Some(StationaritySystem {
        cost,
        grad,
        hess,
        jtw,
    })
}

fn polish_full_newton_stationarity(
    mut current: Vec<f64>,
    mut current_cost: f64,
    ctx: &FitContext<'_>,
    weights: &[f64],
    base_settle: &[f64],
    base_payments: &[Vec<f64>],
) -> (Vec<f64>, f64, f64) {
    let p = current.len();
    let eval_cost_grad_hess = |theta: &[f64]| -> Option<StationaritySystem<f64>> {
        if (0..p).any(|i| {
            !theta[i].is_finite()
                || theta[i] < ctx.lower[i] - 1e-15
                || theta[i] > ctx.upper[i] + 1e-15
        }) {
            return None;
        }
        assemble_stationarity_system(
            ctx,
            theta,
            weights,
            base_settle,
            base_payments,
            |i| ctx.resolved[i].primal_quote,
            StationarityMode::Polish,
        )
    };

    let Some(sys0) = eval_cost_grad_hess(&current) else {
        return (current, current_cost, f64::INFINITY);
    };
    current_cost = sys0.cost;
    let (mut grad, mut hess) = (sys0.grad, sys0.hess);

    let mut mu = 0.0_f64;
    for _ in 0..24 {
        let pg = projected_grad_inf_norm(&current, &grad, ctx.lower, ctx.upper);
        if pg <= 1e-14 {
            break;
        }
        let mut accepted = false;
        for _ in 0..16 {
            let mut h_damped = hess.clone();
            let mut rhs: Vec<f64> = grad.iter().map(|g| -*g).collect();
            ctx.pin_box(&current, &mut rhs, -1.0, &mut h_damped, None, mu);
            // Symmetric Jacobi equilibration avoids losing poorly scaled polynomial modes.
            let mut scale = vec![1.0_f64; p];
            for k in 0..p {
                let d_abs = h_damped[k * p + k].abs().max(
                    (0..p)
                        .map(|c| h_damped[k * p + c].abs())
                        .fold(0.0, f64::max),
                );
                if d_abs > 1e-30 {
                    scale[k] = 1.0 / d_abs.sqrt();
                }
            }
            let mut h_eq = DMatrix::<f64>::zeros(p, p);
            let mut rhs_eq = DVector::<f64>::zeros(p);
            for r in 0..p {
                rhs_eq[r] = rhs[r] * scale[r];
                for c in 0..p {
                    h_eq[(r, c)] = h_damped[r * p + c] * (scale[r] * scale[c]);
                }
            }
            let step_eq = h_eq
                .clone()
                .lu()
                .solve(&rhs_eq)
                .or_else(|| h_eq.svd(true, true).solve(&rhs_eq, 1e-14).ok());
            let Some(y) = step_eq else {
                mu = if mu == 0.0 { 1e-12 } else { mu * 10.0 };
                continue;
            };
            let step: Vec<f64> = (0..p).map(|k| y[k] * scale[k]).collect();
            if step.iter().any(|v| !v.is_finite()) {
                mu = if mu == 0.0 { 1e-12 } else { mu * 10.0 };
                continue;
            }
            let trial: Vec<f64> = current
                .iter()
                .zip(step.iter())
                .enumerate()
                .map(|(i, (&xi, &di))| (xi + di).clamp(ctx.lower[i], ctx.upper[i]))
                .collect();
            if let Some(trial_sys) = eval_cost_grad_hess(&trial) {
                let trial_pg =
                    projected_grad_inf_norm(&trial, &trial_sys.grad, ctx.lower, ctx.upper);
                let ulp_tol = 1e-11 * (1.0 + current_cost);
                if trial_sys.cost < current_cost
                    || (trial_sys.cost <= current_cost + ulp_tol && trial_pg < 0.5 * pg)
                {
                    current = trial;
                    current_cost = trial_sys.cost;
                    grad = trial_sys.grad;
                    hess = trial_sys.hess;
                    mu = if mu <= 1e-12 { 0.0 } else { mu * 0.1 };
                    accepted = true;
                    break;
                }
            }
            mu = if mu == 0.0 { 1e-12 } else { mu * 10.0 };
            if mu > 1e10 {
                break;
            }
        }
        if !accepted {
            break;
        }
    }
    let projected_gradient = projected_grad_inf_norm(&current, &grad, ctx.lower, ctx.upper);
    (current, current_cost, projected_gradient)
}

// ============================================================================
// Implicit differentiation of the stationarity equations
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn lift_parameters_ift<T: Real>(
    ctx: &FitContext<'_>,
    base_settle_t: &[T],
    base_payments_t: &[Vec<T>],
    day_counter: &DayCounter,
    helpers: &[BondFitHelper<T>],
    primal_weights: &[f64],
    base_settle_primal: &[f64],
    base_payments_primal: &[Vec<f64>],
    use_explicit_options_weights: bool,
    theta_star: &[f64],
    converged: bool,
) -> Result<(Vec<T>, Option<DMatrix<f64>>), FittedBondCurveError> {
    let p = theta_star.len();
    let m = helpers.len();
    let active = helpers
        .iter()
        .any(|h| h.quote_value().has_nonzero_derivative_lanes())
        || base_settle_t
            .iter()
            .chain(base_payments_t.iter().flatten())
            .any(Real::has_nonzero_derivative_lanes);
    let primal: Vec<T> = theta_star.iter().copied().map(T::from_f64).collect();
    if !converged {
        return if active {
            Err(FittedBondCurveError::OptimizationFailed(
                "quote sensitivities require a converged fit",
            ))
        } else {
            Ok((primal, None))
        };
    }

    // Solve H d(theta)/dq = -d(gradient)/dq, including the derivative
    // of the duration weights and the nonzero-residual Hessian terms.
    let primal_sys = assemble_stationarity_system(
        ctx,
        theta_star,
        primal_weights,
        base_settle_primal,
        base_payments_primal,
        |i| ctx.resolved[i].primal_quote,
        StationarityMode::IftPrimal,
    )
    .expect("primal stationarity assembly does not reject");
    let ift_jacobian = solve_stationarity(&primal_sys.hess, primal_sys.jtw.as_ref().unwrap(), p)
        .map(|solution| DMatrix::from_row_slice(p, m, &solution));

    if !active {
        return Ok((primal, ift_jacobian));
    }

    // Build AD weights in `T` matching the primal weight rule.
    let mut weights_t = Vec::with_capacity(m);
    for (idx, h) in helpers.iter().enumerate() {
        if use_explicit_options_weights || h.weight.is_some() {
            weights_t.push(T::from_f64(primal_weights[idx]));
        } else {
            weights_t.push(h.inverse_modified_duration_ad(day_counter)? / ctx.weight_scale);
        }
    }
    if ctx.normalize_weights {
        let sq_sum = weights_t
            .iter()
            .copied()
            .fold(T::zero(), |acc, w| acc + w * w);
        let norm = sq_sum.sqrt();
        for w in &mut weights_t {
            *w /= norm;
        }
    }

    let mut theta_ad = primal;
    // The full active Hessian makes this a Newton update. Each step
    // doubles the order of the remaining error, starting at order one.
    let n_ift_steps = T::newton_lift_steps();
    for _ in 0..n_ift_steps {
        let sys = assemble_stationarity_system(
            ctx,
            &theta_ad,
            &weights_t,
            base_settle_t,
            base_payments_t,
            |i| helpers[i].quote_value(),
            StationarityMode::IftAd,
        )
        .expect("AD stationarity assembly does not reject");
        let delta = solve_stationarity(&sys.hess, &sys.grad, p)
            .ok_or(FittedBondCurveError::SingularJacobian)?;
        for k in 0..p {
            // Preserve the converged primal root bit-for-bit.
            let step_centered = delta[k] - T::from_f64(delta[k].val());
            theta_ad[k] -= step_centered;
        }
    }

    if theta_ad.iter().any(|v| !v.all_lanes_finite()) {
        return Err(FittedBondCurveError::SingularJacobian);
    }

    Ok((theta_ad, ift_jacobian))
}
