//! OREAnalytics-aligned Zero-to-Par Sensitivity Conversion (`parsensitivityanalysis.hpp`)
//! and Full-Reval vs Second-Order Taylor P&L Explain (`pnlexplainreport.hpp` &
//! `historicalsensipnlcalculator.hpp`).
//!
//! # Mathematical Conventions
//!
//! ## Zero-to-Par Conversion
//! Let $z \in \mathbb{R}^N$ denote zero-rate (or credit hazard-rate) curve pillars and
//! $c^{\text{par}}(z) \in \mathbb{R}^N$ denote fair par rates (or par CDS spreads) of $N$
//! benchmark instruments. The par Jacobian $J \in \mathbb{R}^{N \times N}$ has entries
//! $$J_{rc} = \frac{\partial c_r^{\text{par}}}{\partial z_c}$$
//! (row $r$ = par instrument, column $c$ = zero/hazard pillar). By the chain rule:
//! - Forward sensitivity conversion: $\delta_{\text{par}} = J^{-T} \delta_{\text{zero}}$
//! - Inverse sensitivity conversion: $\delta_{\text{zero}} = J^{T} \delta_{\text{par}}$
//! - Par-stress scenario conversion: $\Delta z = J^{-1} \Delta c^{\text{par}}$
//! - First-order P&L invariance: $\delta_{\text{zero}}^T \Delta z = \delta_{\text{par}}^T \Delta c^{\text{par}}$.
//!
//! ## Full-Reval vs Taylor P&L Explain
//! Over a market move $(t_0, m_0) \to (t_0, m_1)$ with factor shift $\Delta q = q_1 - q_0$
//! and optional time step $(t_0, m_0) \to (t_1, m_0)$:
//! - Clean full-reval P&L: $\mathrm{PnL}_{\text{clean}} = V(t_0, m_1) - V(t_0, m_0)$
//! - Theta & roll-down P&L: $\mathrm{PnL}_{\theta} = V(t_1, m_0) - V(t_0, m_0) + \mathrm{CF}_{t_0 \to t_1}$
//! - First-order delta P&L: $\mathrm{PnL}_{\Delta} = \nabla_q V(t_0, m_0) \cdot \Delta q$
//! - Second-order gamma P&L: $\mathrm{PnL}_{\Gamma} = \tfrac{1}{2} \Delta q^T H_q V(t_0, m_0) \Delta q$
//!   split into diagonal pure gamma and off-diagonal cross gamma
//! - Unexplained P&L: $\varepsilon = \mathrm{PnL}_{\text{clean}} - (\mathrm{PnL}_{\Delta} + \mathrm{PnL}_{\Gamma}) = O(\|\Delta q\|^3)$.

use crate::risk_measures::dot;
use nalgebra::DMatrix;
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real, ScaledJetCoeff, TapeScope};
use ql_credit::{CreditDefaultSwap, IsdaCdsEngine, ProtectionSide, SurvivalProbabilityCurve};
use ql_curves::{
    DepositInstrument, DiscountCurve, DiscountedIrsMultiHelper, FraInstrument, IrsSwapInstrument,
    MultiCurveSystem, OisSwapInstrument, TenorBasisMultiHelper, YieldTermStructure,
};
use ql_instruments::DatedOvernightFutureRateHelper;
use ql_math::sample_moments::OrderedSum;
use ql_time::{Date, DayCounter, Frequency};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;
use thiserror::Error;

use crate::{
    MultiCurveMarketSnapshot, MultiCurvePortfolioDag, MultiCurvePortfolioError,
    MultiCurvePortfolioHessianSummary, MultiCurveTrade, RiskFactorLayout,
    XccyBasisFloatMultiHelper, same_overnight_future_template,
};

// ============================================================================
// Errors & Configuration
// ============================================================================

/// Errors produced by [`ZeroToParConverter`] and par instrument evaluators.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum ParSensitivityError {
    #[error("zero-to-par conversion requires at least one pillar and instrument")]
    EmptySystem,
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    #[error("curve index {curve_idx} out of range (have {num_curves} curves)")]
    CurveIndexOutOfRange { curve_idx: usize, num_curves: usize },
    #[error("invalid par instrument specification: {0}")]
    InvalidInstrument(String),
    #[error("invalid Jacobian regularization configuration: {0}")]
    InvalidRegularization(String),
    #[error("non-finite value encountered in {0}")]
    NonFiniteValue(&'static str),
    #[error("par Jacobian is singular or numerically non-invertible (min |diag| = {min_abs_diag})")]
    SingularJacobian { min_abs_diag: f64 },
    #[error("credit pricing error during par Jacobian construction: {0}")]
    Credit(String),
    #[error("curve error during zero-to-par conversion: {0}")]
    Curve(String),
}

/// Errors produced by [`PnlExplainEngine`].
#[derive(Debug, Clone, PartialEq, Error)]
pub enum PnlExplainError {
    #[error(transparent)]
    Portfolio(#[from] MultiCurvePortfolioError),
    #[error("market snapshot layout mismatch: {0}")]
    LayoutMismatch(String),
    #[error("invalid P&L explain request: {0}")]
    InvalidRequest(String),
    #[error("non-finite value encountered in {0}")]
    NonFiniteValue(&'static str),
}

/// Diagonal regularization policy matching ORE `ParSensitivityAnalysis::regularisationThreshold`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParJacobianRegularization {
    /// Invert the exact unregularized Jacobian $J$.
    None,
    /// ORE diagonal floor: whenever $|J_{ii}| < \text{threshold}$, replace $J_{ii}$ with
    /// $\operatorname{sign}(J_{ii}) \cdot \text{threshold}$ (with $\operatorname{sign}(0) = +1$).
    DiagonalFloor { threshold: f64 },
    /// Conditional diagonal Tikhonov ridge: whenever $|J_{ii}| < \text{threshold}$, add
    /// $\operatorname{sign}(J_{ii}) \cdot \lambda$ to $J_{ii}$.
    Tikhonov { threshold: f64, lambda: f64 },
}

impl ParJacobianRegularization {
    /// Upstream ORE `ParSensitivityAnalysis::regularisationThreshold` default (`0.01`).
    pub const ORE_DEFAULT_THRESHOLD: f64 = 0.01;

    fn validate(self) -> Result<(), ParSensitivityError> {
        match self {
            Self::None => Ok(()),
            Self::DiagonalFloor { threshold } => {
                if !threshold.is_finite() || threshold <= 0.0 {
                    return Err(ParSensitivityError::InvalidRegularization(
                        "DiagonalFloor threshold must be finite and strictly positive".into(),
                    ));
                }
                Ok(())
            }
            Self::Tikhonov { threshold, lambda } => {
                if !threshold.is_finite() || threshold < 0.0 {
                    return Err(ParSensitivityError::InvalidRegularization(
                        "Tikhonov threshold must be finite and non-negative".into(),
                    ));
                }
                if !lambda.is_finite() || lambda <= 0.0 {
                    return Err(ParSensitivityError::InvalidRegularization(
                        "Tikhonov lambda must be finite and strictly positive".into(),
                    ));
                }
                Ok(())
            }
        }
    }
}

impl Default for ParJacobianRegularization {
    fn default() -> Self {
        Self::DiagonalFloor {
            threshold: Self::ORE_DEFAULT_THRESHOLD,
        }
    }
}

// ============================================================================
// Par Instruments (Rates & Credit CDS)
// ============================================================================

/// Object-safe par-rate evaluator for custom IR calibration instruments.
///
/// Implementing [`Self::par_rate_f64`], [`Self::par_rate_dual1`], and optionally
/// [`Self::par_rate_dual2`] enables [`ParCurveInstrument::try_par_rate`] to lift exact
/// primal, first-order (`Dual<N>`, `TapeVar<f64>`), and second-order (`Dual2<N>`,
/// second-order `TapeVar<f64>`) sensitivities across arbitrary `<T: Real>` scalars.
pub trait CustomParRateEvaluator: Send + Sync {
    /// Evaluate the implied par rate in primal `f64`.
    fn par_rate_f64(&self, curves: &[DiscountCurve<f64>]) -> Result<f64, String>;

    /// Evaluate the implied par rate and exact first-order tangent over `[DiscountCurve<Dual<1>>]`.
    fn par_rate_dual1(&self, curves: &[DiscountCurve<Dual<1>>]) -> Result<Dual<1>, String>;

    /// Optional exact second-order jet evaluation over `[DiscountCurve<Dual2<2>>]`.
    /// When `None`, [`ParCurveInstrument::try_par_rate`] computes second partials via
    /// positive-discount central differences of [`Self::par_rate_dual1`].
    fn par_rate_dual2(
        &self,
        _curves: &[DiscountCurve<Dual2<2>>],
    ) -> Option<Result<Dual2<2>, String>> {
        None
    }
}

/// Generic `<T: Real>` par-rate kernel that automatically implements [`CustomParRateEvaluator`]
/// across `f64`, `Dual<1>`, and `Dual2<2>` from a single generic implementation.
pub trait GenericParRateKernel: Send + Sync {
    /// Evaluate the implied par rate over generic `<T: Real>` discount curves.
    fn eval_par_rate<T: Real>(&self, curves: &[DiscountCurve<T>]) -> Result<T, String>;
}

impl<K: GenericParRateKernel> CustomParRateEvaluator for K {
    fn par_rate_f64(&self, curves: &[DiscountCurve<f64>]) -> Result<f64, String> {
        self.eval_par_rate(curves)
    }

    fn par_rate_dual1(&self, curves: &[DiscountCurve<Dual<1>>]) -> Result<Dual<1>, String> {
        self.eval_par_rate(curves)
    }

    fn par_rate_dual2(
        &self,
        curves: &[DiscountCurve<Dual2<2>>],
    ) -> Option<Result<Dual2<2>, String>> {
        Some(self.eval_par_rate(curves))
    }
}

/// Benchmark interest-rate par instrument evaluated on a slice of [`DiscountCurve`]s.
#[derive(Clone)]
pub enum ParCurveInstrument {
    /// Money-market deposit par rate on `curves[curve_idx]`.
    Deposit {
        curve_idx: usize,
        start: Date,
        end: Date,
        day_counter: DayCounter,
    },
    /// Forward-rate agreement par rate on `curves[curve_idx]`.
    Fra {
        curve_idx: usize,
        fixing_start: Date,
        fixing_end: Date,
        day_counter: DayCounter,
    },
    /// Overnight index swap par rate on `curves[curve_idx]`.
    Ois {
        curve_idx: usize,
        start: Date,
        end: Date,
        frequency: Frequency,
        day_counter: DayCounter,
    },
    /// Single- or multi-curve interest-rate swap projecting floating coupons on
    /// `curves[proj_curve_idx]` and discounting both legs on `curves[disc_curve_idx]`.
    Irs {
        proj_curve_idx: usize,
        disc_curve_idx: usize,
        start: Date,
        end: Date,
        fixed_frequency: Frequency,
        fixed_day_counter: DayCounter,
        float_frequency: Option<Frequency>,
        float_day_counter: Option<DayCounter>,
        curve_day_counter: Option<DayCounter>,
    },
    /// Floating-vs-floating tenor basis swap par spread on `curves[curve_b]` equating
    /// `PV(leg_a) == PV(leg_b + spread)` under discounting curve `curves[disc_curve_idx]`.
    TenorBasis {
        curve_a: usize,
        curve_b: usize,
        disc_curve_idx: usize,
        start: Date,
        end: Date,
        freq_a: Frequency,
        freq_b: Frequency,
        day_counter_a: DayCounter,
        day_counter_b: DayCounter,
        curve_day_counter: DayCounter,
    },
    /// Dated overnight index future convexity-adjusted par rate $R_{\text{fut}} = (100 - P_{\text{fut}})/100$
    /// evaluated on `curves[curve_idx]`.
    OvernightFuture {
        curve_idx: usize,
        helper: DatedOvernightFutureRateHelper,
    },
    /// Cross-currency floating-leg CSA basis par spread projecting on `curves[proj_curve_idx]`
    /// and discounting on `curves[disc_curve_idx]`.
    XccyBasisFloat {
        disc_curve_idx: usize,
        proj_curve_idx: usize,
        start: Date,
        end: Date,
        frequency: Frequency,
        accrual_dc: DayCounter,
        curve_dc: DayCounter,
    },
    /// Custom IR par-rate instrument backed by a [`CustomParRateEvaluator`] over `[DiscountCurve<T>]`.
    Custom {
        tag: u64,
        pillar_curve_idx: usize,
        evaluator: Arc<dyn CustomParRateEvaluator>,
    },
}

impl fmt::Debug for ParCurveInstrument {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Deposit {
                curve_idx,
                start,
                end,
                day_counter,
            } => f
                .debug_struct("Deposit")
                .field("curve_idx", curve_idx)
                .field("start", start)
                .field("end", end)
                .field("day_counter", day_counter)
                .finish(),
            Self::Fra {
                curve_idx,
                fixing_start,
                fixing_end,
                day_counter,
            } => f
                .debug_struct("Fra")
                .field("curve_idx", curve_idx)
                .field("fixing_start", fixing_start)
                .field("fixing_end", fixing_end)
                .field("day_counter", day_counter)
                .finish(),
            Self::Ois {
                curve_idx,
                start,
                end,
                frequency,
                day_counter,
            } => f
                .debug_struct("Ois")
                .field("curve_idx", curve_idx)
                .field("start", start)
                .field("end", end)
                .field("frequency", frequency)
                .field("day_counter", day_counter)
                .finish(),
            Self::Irs {
                proj_curve_idx,
                disc_curve_idx,
                start,
                end,
                ..
            } => f
                .debug_struct("Irs")
                .field("proj_curve_idx", proj_curve_idx)
                .field("disc_curve_idx", disc_curve_idx)
                .field("start", start)
                .field("end", end)
                .finish(),
            Self::TenorBasis {
                curve_a,
                curve_b,
                disc_curve_idx,
                start,
                end,
                ..
            } => f
                .debug_struct("TenorBasis")
                .field("curve_a", curve_a)
                .field("curve_b", curve_b)
                .field("disc_curve_idx", disc_curve_idx)
                .field("start", start)
                .field("end", end)
                .finish(),
            Self::OvernightFuture { curve_idx, helper } => f
                .debug_struct("OvernightFuture")
                .field("curve_idx", curve_idx)
                .field("helper", helper)
                .finish(),
            Self::XccyBasisFloat {
                disc_curve_idx,
                proj_curve_idx,
                start,
                end,
                frequency,
                ..
            } => f
                .debug_struct("XccyBasisFloat")
                .field("disc_curve_idx", disc_curve_idx)
                .field("proj_curve_idx", proj_curve_idx)
                .field("start", start)
                .field("end", end)
                .field("frequency", frequency)
                .finish(),
            Self::Custom {
                tag,
                pillar_curve_idx,
                ..
            } => f
                .debug_struct("Custom")
                .field("tag", tag)
                .field("pillar_curve_idx", pillar_curve_idx)
                .finish(),
        }
    }
}

impl PartialEq for ParCurveInstrument {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Deposit {
                    curve_idx: c1,
                    start: s1,
                    end: e1,
                    day_counter: d1,
                },
                Self::Deposit {
                    curve_idx: c2,
                    start: s2,
                    end: e2,
                    day_counter: d2,
                },
            ) => c1 == c2 && s1 == s2 && e1 == e2 && d1 == d2,
            (
                Self::Fra {
                    curve_idx: c1,
                    fixing_start: s1,
                    fixing_end: e1,
                    day_counter: d1,
                },
                Self::Fra {
                    curve_idx: c2,
                    fixing_start: s2,
                    fixing_end: e2,
                    day_counter: d2,
                },
            ) => c1 == c2 && s1 == s2 && e1 == e2 && d1 == d2,
            (
                Self::Ois {
                    curve_idx: c1,
                    start: s1,
                    end: e1,
                    frequency: f1,
                    day_counter: d1,
                },
                Self::Ois {
                    curve_idx: c2,
                    start: s2,
                    end: e2,
                    frequency: f2,
                    day_counter: d2,
                },
            ) => c1 == c2 && s1 == s2 && e1 == e2 && f1 == f2 && d1 == d2,
            (
                Self::Irs {
                    proj_curve_idx: p1,
                    disc_curve_idx: dc1,
                    start: s1,
                    end: e1,
                    fixed_frequency: ff1,
                    fixed_day_counter: fdc1,
                    float_frequency: flf1,
                    float_day_counter: fldc1,
                    curve_day_counter: cdc1,
                },
                Self::Irs {
                    proj_curve_idx: p2,
                    disc_curve_idx: dc2,
                    start: s2,
                    end: e2,
                    fixed_frequency: ff2,
                    fixed_day_counter: fdc2,
                    float_frequency: flf2,
                    float_day_counter: fldc2,
                    curve_day_counter: cdc2,
                },
            ) => {
                p1 == p2
                    && dc1 == dc2
                    && s1 == s2
                    && e1 == e2
                    && ff1 == ff2
                    && fdc1 == fdc2
                    && flf1 == flf2
                    && fldc1 == fldc2
                    && cdc1 == cdc2
            }
            (
                Self::TenorBasis {
                    curve_a: ca1,
                    curve_b: cb1,
                    disc_curve_idx: d1,
                    start: s1,
                    end: e1,
                    freq_a: fa1,
                    freq_b: fb1,
                    day_counter_a: dca1,
                    day_counter_b: dcb1,
                    curve_day_counter: cdc1,
                },
                Self::TenorBasis {
                    curve_a: ca2,
                    curve_b: cb2,
                    disc_curve_idx: d2,
                    start: s2,
                    end: e2,
                    freq_a: fa2,
                    freq_b: fb2,
                    day_counter_a: dca2,
                    day_counter_b: dcb2,
                    curve_day_counter: cdc2,
                },
            ) => {
                ca1 == ca2
                    && cb1 == cb2
                    && d1 == d2
                    && s1 == s2
                    && e1 == e2
                    && fa1 == fa2
                    && fb1 == fb2
                    && dca1 == dca2
                    && dcb1 == dcb2
                    && cdc1 == cdc2
            }
            (
                Self::OvernightFuture {
                    curve_idx: c1,
                    helper: h1,
                },
                Self::OvernightFuture {
                    curve_idx: c2,
                    helper: h2,
                },
            ) => c1 == c2 && same_overnight_future_template(h1, h2),
            (
                Self::XccyBasisFloat {
                    disc_curve_idx: d1,
                    proj_curve_idx: p1,
                    start: s1,
                    end: e1,
                    frequency: f1,
                    accrual_dc: adc1,
                    curve_dc: cdc1,
                },
                Self::XccyBasisFloat {
                    disc_curve_idx: d2,
                    proj_curve_idx: p2,
                    start: s2,
                    end: e2,
                    frequency: f2,
                    accrual_dc: adc2,
                    curve_dc: cdc2,
                },
            ) => {
                d1 == d2
                    && p1 == p2
                    && s1 == s2
                    && e1 == e2
                    && f1 == f2
                    && adc1 == adc2
                    && cdc1 == cdc2
            }
            (
                Self::Custom {
                    tag: t1,
                    pillar_curve_idx: c1,
                    evaluator: e1,
                },
                Self::Custom {
                    tag: t2,
                    pillar_curve_idx: c2,
                    evaluator: e2,
                },
            ) => t1 == t2 && c1 == c2 && Arc::ptr_eq(e1, e2),
            _ => false,
        }
    }
}

impl ParCurveInstrument {
    /// Convenience constructor for a deposit on `curve_idx`.
    pub fn deposit(curve_idx: usize, start: Date, end: Date, day_counter: DayCounter) -> Self {
        Self::Deposit {
            curve_idx,
            start,
            end,
            day_counter,
        }
    }

    /// Convenience constructor for a FRA on `curve_idx`.
    pub fn fra(
        curve_idx: usize,
        fixing_start: Date,
        fixing_end: Date,
        day_counter: DayCounter,
    ) -> Self {
        Self::Fra {
            curve_idx,
            fixing_start,
            fixing_end,
            day_counter,
        }
    }

    /// Convenience constructor for an OIS swap on `curve_idx`.
    pub fn ois(
        curve_idx: usize,
        start: Date,
        end: Date,
        frequency: Frequency,
        day_counter: DayCounter,
    ) -> Self {
        Self::Ois {
            curve_idx,
            start,
            end,
            frequency,
            day_counter,
        }
    }

    /// Convenience constructor for a single-curve IRS on `curve_idx`.
    pub fn single_curve_irs(
        curve_idx: usize,
        start: Date,
        end: Date,
        frequency: Frequency,
        day_counter: DayCounter,
    ) -> Self {
        Self::Irs {
            proj_curve_idx: curve_idx,
            disc_curve_idx: curve_idx,
            start,
            end,
            fixed_frequency: frequency,
            fixed_day_counter: day_counter,
            float_frequency: None,
            float_day_counter: None,
            curve_day_counter: None,
        }
    }

    /// Convenience constructor for a dual-curve IRS (`proj_curve_idx` vs `disc_curve_idx`).
    #[allow(clippy::too_many_arguments)]
    pub fn dual_curve_irs(
        proj_curve_idx: usize,
        disc_curve_idx: usize,
        start: Date,
        end: Date,
        fixed_frequency: Frequency,
        fixed_day_counter: DayCounter,
        float_frequency: Frequency,
        float_day_counter: DayCounter,
        curve_day_counter: DayCounter,
    ) -> Self {
        Self::Irs {
            proj_curve_idx,
            disc_curve_idx,
            start,
            end,
            fixed_frequency,
            fixed_day_counter,
            float_frequency: Some(float_frequency),
            float_day_counter: Some(float_day_counter),
            curve_day_counter: Some(curve_day_counter),
        }
    }

    /// Convenience constructor for a floating-vs-floating tenor basis swap.
    #[allow(clippy::too_many_arguments)]
    pub fn tenor_basis(
        curve_a: usize,
        curve_b: usize,
        disc_curve_idx: usize,
        start: Date,
        end: Date,
        freq_a: Frequency,
        freq_b: Frequency,
        day_counter_a: DayCounter,
        day_counter_b: DayCounter,
        curve_day_counter: DayCounter,
    ) -> Self {
        Self::TenorBasis {
            curve_a,
            curve_b,
            disc_curve_idx,
            start,
            end,
            freq_a,
            freq_b,
            day_counter_a,
            day_counter_b,
            curve_day_counter,
        }
    }

    /// Convenience constructor for a convexity-adjusted overnight index future on `curve_idx`.
    pub fn overnight_future(curve_idx: usize, helper: DatedOvernightFutureRateHelper) -> Self {
        Self::OvernightFuture {
            curve_idx,
            helper: helper.with_curve_index(curve_idx),
        }
    }

    /// Convenience constructor for a cross-currency CSA basis floating swap.
    #[allow(clippy::too_many_arguments)]
    pub fn xccy_basis_float(
        disc_curve_idx: usize,
        proj_curve_idx: usize,
        start: Date,
        end: Date,
        frequency: Frequency,
        accrual_dc: DayCounter,
        curve_dc: DayCounter,
    ) -> Self {
        Self::XccyBasisFloat {
            disc_curve_idx,
            proj_curve_idx,
            start,
            end,
            frequency,
            accrual_dc,
            curve_dc,
        }
    }

    /// Convenience constructor for a custom par-rate instrument backed by a [`CustomParRateEvaluator`].
    pub fn custom(
        tag: u64,
        pillar_curve_idx: usize,
        evaluator: Arc<dyn CustomParRateEvaluator>,
    ) -> Self {
        Self::Custom {
            tag,
            pillar_curve_idx,
            evaluator,
        }
    }

    /// Convenience constructor for a custom par-rate instrument backed by a [`GenericParRateKernel`].
    pub fn from_generic_kernel<K: GenericParRateKernel + 'static>(
        tag: u64,
        pillar_curve_idx: usize,
        kernel: K,
    ) -> Self {
        Self::Custom {
            tag,
            pillar_curve_idx,
            evaluator: Arc::new(kernel),
        }
    }

    /// Evaluate the exact par rate of this instrument over generic `<T: Real>` curves.
    pub fn try_par_rate<T: Real>(
        &self,
        curves: &[DiscountCurve<T>],
    ) -> Result<T, ParSensitivityError> {
        TapeScope::rollback_on_err(|| {
            let rate = match self {
                Self::Deposit {
                    curve_idx,
                    start,
                    end,
                    day_counter,
                } => {
                    if start >= end {
                        return Err(ParSensitivityError::InvalidInstrument(
                            "Deposit requires start < end".into(),
                        ));
                    }
                    let curve = curves.get(*curve_idx).ok_or(
                        ParSensitivityError::CurveIndexOutOfRange {
                            curve_idx: *curve_idx,
                            num_curves: curves.len(),
                        },
                    )?;
                    DepositInstrument::new(*start, *end, 0.0, day_counter.clone()).par_rate(curve)
                }
                Self::Fra {
                    curve_idx,
                    fixing_start,
                    fixing_end,
                    day_counter,
                } => {
                    if fixing_start >= fixing_end {
                        return Err(ParSensitivityError::InvalidInstrument(
                            "FRA requires fixing_start < fixing_end".into(),
                        ));
                    }
                    let curve = curves.get(*curve_idx).ok_or(
                        ParSensitivityError::CurveIndexOutOfRange {
                            curve_idx: *curve_idx,
                            num_curves: curves.len(),
                        },
                    )?;
                    FraInstrument {
                        fixing_start: *fixing_start,
                        fixing_end: *fixing_end,
                        quote: 0.0,
                        day_counter: day_counter.clone(),
                    }
                    .par_rate(curve)
                }
                Self::Ois {
                    curve_idx,
                    start,
                    end,
                    frequency,
                    day_counter,
                } => {
                    if start >= end || matches!(frequency, Frequency::NoFrequency) {
                        return Err(ParSensitivityError::InvalidInstrument(
                            "OIS requires start < end and valid frequency".into(),
                        ));
                    }
                    let curve = curves.get(*curve_idx).ok_or(
                        ParSensitivityError::CurveIndexOutOfRange {
                            curve_idx: *curve_idx,
                            num_curves: curves.len(),
                        },
                    )?;
                    OisSwapInstrument {
                        start: *start,
                        end: *end,
                        fixed_rate: 0.0,
                        frequency: *frequency,
                        day_counter: day_counter.clone(),
                    }
                    .par_rate(curve)
                }
                Self::Irs {
                    proj_curve_idx,
                    disc_curve_idx,
                    start,
                    end,
                    fixed_frequency,
                    fixed_day_counter,
                    float_frequency,
                    float_day_counter,
                    curve_day_counter,
                } => {
                    if start >= end
                        || matches!(fixed_frequency, Frequency::NoFrequency)
                        || matches!(float_frequency, Some(Frequency::NoFrequency))
                    {
                        return Err(ParSensitivityError::InvalidInstrument(
                            "IRS requires start < end and valid frequencies".into(),
                        ));
                    }
                    let proj = curves.get(*proj_curve_idx).ok_or(
                        ParSensitivityError::CurveIndexOutOfRange {
                            curve_idx: *proj_curve_idx,
                            num_curves: curves.len(),
                        },
                    )?;
                    let disc = curves.get(*disc_curve_idx).ok_or(
                        ParSensitivityError::CurveIndexOutOfRange {
                            curve_idx: *disc_curve_idx,
                            num_curves: curves.len(),
                        },
                    )?;
                    let mut helper = DiscountedIrsMultiHelper::new(
                        *proj_curve_idx,
                        *disc_curve_idx,
                        IrsSwapInstrument {
                            start: *start,
                            end: *end,
                            fixed_rate: 0.0,
                            frequency: *fixed_frequency,
                            day_counter: fixed_day_counter.clone(),
                        },
                    );
                    if let Some(ff) = *float_frequency {
                        let fdc = float_day_counter
                            .clone()
                            .unwrap_or_else(|| fixed_day_counter.clone());
                        helper = helper.with_float_leg(ff, fdc);
                    } else if let Some(fdc) = float_day_counter.clone() {
                        helper = helper.with_float_leg(*fixed_frequency, fdc);
                    }
                    if let Some(cdc) = curve_day_counter.clone() {
                        helper = helper.with_curve_day_counter(cdc);
                    }
                    helper.par_rate(proj, disc)
                }
                Self::TenorBasis {
                    curve_a,
                    curve_b,
                    disc_curve_idx,
                    start,
                    end,
                    freq_a,
                    freq_b,
                    day_counter_a,
                    day_counter_b,
                    curve_day_counter,
                } => {
                    if start >= end
                        || matches!(freq_a, Frequency::NoFrequency)
                        || matches!(freq_b, Frequency::NoFrequency)
                    {
                        return Err(ParSensitivityError::InvalidInstrument(
                            "TenorBasis requires start < end and valid frequencies".into(),
                        ));
                    }
                    let ca =
                        curves
                            .get(*curve_a)
                            .ok_or(ParSensitivityError::CurveIndexOutOfRange {
                                curve_idx: *curve_a,
                                num_curves: curves.len(),
                            })?;
                    let cb =
                        curves
                            .get(*curve_b)
                            .ok_or(ParSensitivityError::CurveIndexOutOfRange {
                                curve_idx: *curve_b,
                                num_curves: curves.len(),
                            })?;
                    let disc = curves.get(*disc_curve_idx).ok_or(
                        ParSensitivityError::CurveIndexOutOfRange {
                            curve_idx: *disc_curve_idx,
                            num_curves: curves.len(),
                        },
                    )?;
                    TenorBasisMultiHelper::new(
                        *curve_b,
                        *curve_a,
                        *curve_b,
                        *disc_curve_idx,
                        *start,
                        *end,
                        *freq_a,
                        *freq_b,
                        0.0,
                        curve_day_counter.clone(),
                    )
                    .with_leg_day_counters(day_counter_a.clone(), day_counter_b.clone())
                    .par_spread(ca, cb, disc)
                }
                Self::OvernightFuture { curve_idx, helper } => {
                    let curve = curves.get(*curve_idx).ok_or(
                        ParSensitivityError::CurveIndexOutOfRange {
                            curve_idx: *curve_idx,
                            num_curves: curves.len(),
                        },
                    )?;
                    helper
                        .implied_futures_rate(curve, helper.convexity().lift::<T>())
                        .map_err(|e| {
                            ParSensitivityError::InvalidInstrument(format!(
                                "OvernightFuture par rate failed: {e}"
                            ))
                        })?
                }
                Self::XccyBasisFloat {
                    disc_curve_idx,
                    proj_curve_idx,
                    start,
                    end,
                    frequency,
                    accrual_dc,
                    curve_dc,
                } => {
                    if start >= end || matches!(frequency, Frequency::NoFrequency) {
                        return Err(ParSensitivityError::InvalidInstrument(
                            "XccyBasisFloat requires start < end and valid frequency".into(),
                        ));
                    }
                    let disc = curves.get(*disc_curve_idx).ok_or(
                        ParSensitivityError::CurveIndexOutOfRange {
                            curve_idx: *disc_curve_idx,
                            num_curves: curves.len(),
                        },
                    )?;
                    let proj = curves.get(*proj_curve_idx).ok_or(
                        ParSensitivityError::CurveIndexOutOfRange {
                            curve_idx: *proj_curve_idx,
                            num_curves: curves.len(),
                        },
                    )?;
                    if *start < disc.reference_date() {
                        return Err(ParSensitivityError::InvalidInstrument(
                            "XccyBasisFloat requires start >= discount curve reference date".into(),
                        ));
                    }
                    XccyBasisFloatMultiHelper::new(
                        *disc_curve_idx,
                        *proj_curve_idx,
                        *start,
                        *end,
                        *frequency,
                        0.0,
                        accrual_dc.clone(),
                        curve_dc.clone(),
                    )
                    .par_spread(proj, disc)
                }
                Self::Custom {
                    pillar_curve_idx,
                    evaluator,
                    ..
                } => eval_custom_par_rate(curves, *pillar_curve_idx, evaluator.as_ref())?,
            };
            if !rate.all_lanes_finite() {
                return Err(ParSensitivityError::NonFiniteValue("par instrument rate"));
            }
            Ok(rate)
        })
    }
}

fn eval_custom_par_rate<T: Real>(
    curves: &[DiscountCurve<T>],
    pillar_curve_idx: usize,
    evaluator: &dyn CustomParRateEvaluator,
) -> Result<T, ParSensitivityError> {
    if pillar_curve_idx >= curves.len() {
        return Err(ParSensitivityError::CurveIndexOutOfRange {
            curve_idx: pillar_curve_idx,
            num_curves: curves.len(),
        });
    }
    let mut primal_curves = Vec::with_capacity(curves.len());
    let mut active_nodes: Vec<(usize, usize, T)> = Vec::new();
    for (c_idx, curve) in curves.iter().enumerate() {
        let mut dfs = Vec::with_capacity(curve.discounts.len());
        for (k, &p) in curve.discounts.iter().enumerate() {
            if !p.all_lanes_finite() || !p.val().is_finite() || p.val() <= 0.0 {
                return Err(ParSensitivityError::Curve(
                    "custom par instrument requires finite positive discount factors".into(),
                ));
            }
            dfs.push(p.val());
            if p.has_nonzero_derivative_lanes() {
                active_nodes.push((c_idx, k, p));
            }
        }
        primal_curves.push(curve.to_ad_curve(&dfs));
    }

    if active_nodes.is_empty() {
        let val = evaluator
            .par_rate_f64(&primal_curves)
            .map_err(ParSensitivityError::InvalidInstrument)?;
        if !val.is_finite() {
            return Err(ParSensitivityError::NonFiniteValue("custom par rate"));
        }
        return Ok(T::from_f64(val));
    }

    let mut curves_d1: Vec<DiscountCurve<Dual<1>>> = primal_curves
        .iter()
        .map(|c| {
            c.to_ad_curve(
                &c.discounts
                    .iter()
                    .copied()
                    .map(Dual::from_value)
                    .collect::<Vec<_>>(),
            )
        })
        .collect();

    let m = active_nodes.len();
    let mut grad = vec![0.0_f64; m];
    let mut primal_val = 0.0_f64;
    for (a, &(c_a, k_a, _)) in active_nodes.iter().enumerate() {
        curves_d1[c_a].discounts[k_a].d[0] = 1.0;
        let res = evaluator
            .par_rate_dual1(&curves_d1)
            .map_err(ParSensitivityError::InvalidInstrument)?;
        curves_d1[c_a].discounts[k_a].d[0] = 0.0;
        if !res.val.is_finite() || !res.d[0].is_finite() {
            return Err(ParSensitivityError::NonFiniteValue(
                "custom par rate derivative",
            ));
        }
        if a == 0 {
            primal_val = res.val;
        }
        grad[a] = res.d[0];
    }

    let hess = if T::needs_second_order() {
        let mut h_mat = vec![vec![0.0_f64; m]; m];
        let mut curves_d2: Vec<DiscountCurve<Dual2<2>>> = primal_curves
            .iter()
            .map(|c| {
                c.to_ad_curve(
                    &c.discounts
                        .iter()
                        .copied()
                        .map(Dual2::from_value)
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let (c0, k0, _) = active_nodes[0];
        curves_d2[c0].discounts[k0].d1[0] = 1.0;
        curves_d2[c0].discounts[k0].d1[1] = 1.0;
        let has_exact_jet2 = match evaluator.par_rate_dual2(&curves_d2) {
            Some(first) => {
                let first_res = first.map_err(ParSensitivityError::InvalidInstrument)?;
                if !first_res.d2[0][1].is_finite() {
                    return Err(ParSensitivityError::NonFiniteValue(
                        "custom par rate Hessian",
                    ));
                }
                h_mat[0][0] = first_res.d2[0][1];
                true
            }
            None => false,
        };
        curves_d2[c0].discounts[k0].d1 = [0.0, 0.0];

        if has_exact_jet2 {
            for a in 0..m {
                let (c_a, k_a, _) = active_nodes[a];
                curves_d2[c_a].discounts[k_a].d1[0] = 1.0;
                for b in a..m {
                    if a == 0 && b == 0 {
                        continue;
                    }
                    let (c_b, k_b, _) = active_nodes[b];
                    curves_d2[c_b].discounts[k_b].d1[1] = 1.0;
                    let res = evaluator
                        .par_rate_dual2(&curves_d2)
                        .ok_or_else(|| {
                            ParSensitivityError::InvalidInstrument(
                                "inconsistent custom par_rate_dual2 availability".into(),
                            )
                        })?
                        .map_err(ParSensitivityError::InvalidInstrument)?;
                    curves_d2[c_b].discounts[k_b].d1[1] = 0.0;
                    let hab = res.d2[0][1];
                    if !hab.is_finite() {
                        return Err(ParSensitivityError::NonFiniteValue(
                            "custom par rate Hessian",
                        ));
                    }
                    h_mat[a][b] = hab;
                    h_mat[b][a] = hab;
                }
                curves_d2[c_a].discounts[k_a].d1[0] = 0.0;
            }
        } else {
            for a in 0..m {
                let (c_a, k_a, _) = active_nodes[a];
                curves_d1[c_a].discounts[k_a].d[0] = 1.0;
                for b in a..m {
                    let (c_b, k_b, _) = active_nodes[b];
                    let x = primal_curves[c_b].discounts[k_b];
                    let lo = (x * (1.0 - 1e-6)).min(x.next_down()).max(f64::MIN_POSITIVE);
                    let hi = (x * (1.0 + 1e-6)).max(x.next_up());
                    curves_d1[c_b].discounts[k_b].val = lo;
                    let minus = evaluator
                        .par_rate_dual1(&curves_d1)
                        .map_err(ParSensitivityError::InvalidInstrument)?;
                    curves_d1[c_b].discounts[k_b].val = hi;
                    let plus = evaluator
                        .par_rate_dual1(&curves_d1)
                        .map_err(ParSensitivityError::InvalidInstrument)?;
                    curves_d1[c_b].discounts[k_b].val = x;
                    let hab = (plus.d[0] - minus.d[0]) / (hi - lo);
                    if !hab.is_finite() {
                        return Err(ParSensitivityError::NonFiniteValue(
                            "custom par rate FD Hessian",
                        ));
                    }
                    h_mat[a][b] = hab;
                    h_mat[b][a] = hab;
                }
                curves_d1[c_a].discounts[k_a].d[0] = 0.0;
            }
        }
        Some(h_mat)
    } else {
        None
    };

    let active_inputs: Vec<T> = active_nodes.iter().map(|&(_, _, x)| x).collect();
    Ok(T::lift_jet2_fn(
        &active_inputs,
        primal_val,
        |a| ScaledJetCoeff::from_f64(grad[a]),
        |a, b| {
            hess.as_ref().map_or(ScaledJetCoeff::ZERO, |hm| {
                ScaledJetCoeff::from_f64(hm[a][b])
            })
        },
    ))
}

/// Credit zero-pillar parameterization for par CDS conversion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CreditZeroPillarKind {
    /// Piecewise-constant forward hazard rates $\lambda_i$ matching
    /// [`SurvivalProbabilityCurve::hazard_rates`].
    #[default]
    PiecewiseHazardRate,
    /// Cumulative average hazard rates $h_i = -\ln Q(t_i) / t_i$ at pillar times $t_i$.
    AverageHazardRate,
}

/// Benchmark par Credit Default Swap instrument for credit zero-to-par conversion.
#[derive(Clone, Debug, PartialEq)]
pub struct ParCdsInstrument {
    pub payment_times: Vec<f64>,
    pub accrual_fractions: Vec<f64>,
    pub recovery_rate: f64,
}

impl ParCdsInstrument {
    /// Build a standard quarterly par CDS matching `ql_credit::SurvivalProbabilityCurve::bootstrap_quotes`.
    pub fn quarterly(maturity_years: f64, recovery_rate: f64) -> Result<Self, ParSensitivityError> {
        if !(0.0..1.0).contains(&recovery_rate) {
            return Err(ParSensitivityError::InvalidInstrument(
                "ParCds recovery_rate must be finite and in [0, 1)".into(),
            ));
        }
        let payment_times =
            ql_credit::quarterly_cds_payment_times(maturity_years).map_err(|_| {
                ParSensitivityError::InvalidInstrument("invalid quarterly CDS horizon".into())
            })?;
        let mut previous = 0.;
        let accrual_fractions = payment_times
            .iter()
            .map(|&t| {
                let dt = t - previous;
                previous = t;
                dt
            })
            .collect();
        Ok(Self {
            payment_times,
            accrual_fractions,
            recovery_rate,
        })
    }

    /// Build a par CDS with explicit coupon payment times and accrual fractions.
    pub fn from_schedule(
        payment_times: Vec<f64>,
        accrual_fractions: Vec<f64>,
        recovery_rate: f64,
    ) -> Result<Self, ParSensitivityError> {
        if payment_times.is_empty()
            || payment_times.len() != accrual_fractions.len()
            || payment_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
            || payment_times.windows(2).any(|w| w[1] <= w[0])
            || accrual_fractions
                .iter()
                .any(|a| !a.is_finite() || *a <= 0.0)
            || !recovery_rate.is_finite()
            || !(0.0..1.0).contains(&recovery_rate)
        {
            return Err(ParSensitivityError::InvalidInstrument(
                "invalid ParCds schedule or recovery_rate".into(),
            ));
        }
        Ok(Self {
            payment_times,
            accrual_fractions,
            recovery_rate,
        })
    }

    /// Evaluate the exact ISDA fair par CDS spread over generic `<T: Real>` curves.
    pub fn try_par_spread<T: Real>(
        &self,
        discount: &impl YieldTermStructure<T>,
        credit: &SurvivalProbabilityCurve<T>,
    ) -> Result<T, ParSensitivityError> {
        TapeScope::rollback_on_err(|| {
            let cds = CreditDefaultSwap {
                side: ProtectionSide::Buyer,
                notional: 1.0,
                running_spread: 0.0,
                recovery_rate: self.recovery_rate,
                payment_times: self.payment_times.clone(),
                accrual_fractions: self.accrual_fractions.clone(),
            };
            let valuation = IsdaCdsEngine::try_price(&cds, discount, credit)
                .map_err(|e| ParSensitivityError::Credit(e.to_string()))?;
            if !valuation.fair_spread.all_lanes_finite() {
                return Err(ParSensitivityError::NonFiniteValue("par CDS fair spread"));
            }
            Ok(valuation.fair_spread)
        })
    }
}

// ============================================================================
// ZeroToParConverter
// ============================================================================

/// Zero-to-Par sensitivity and par-stress scenario converter (`orea/engine/parsensitivityanalysis.hpp`).
///
/// Stores the exact $N \times N$ par Jacobian $J_{rc} = \partial c_r^{\text{par}} / \partial z_c$,
/// its optionally regularized counterpart $\tilde{J}$, and precomputed LU factorizations for
/// exact forward sensitivity conversion ($\delta_{\text{par}} = \tilde{J}^{-T} \delta_{\text{zero}}$),
/// inverse conversion ($\delta_{\text{zero}} = \tilde{J}^{T} \delta_{\text{par}}$), and par-stress
/// scenario mapping ($\Delta z = \tilde{J}^{-1} \Delta c^{\text{par}}$).
#[derive(Clone, Debug)]
pub struct ZeroToParConverter {
    jacobian: DMatrix<f64>,
    inverse_jacobian: DMatrix<f64>,
    system: IftSystemSensitivity,
    base_par_rates: Vec<f64>,
    regularization: ParJacobianRegularization,
    regularized_indices: Vec<usize>,
    condition_number_inf: f64,
}

// A compensated product sum for ordinary marks. Severe cancellation
// (condition above 1/sqrt(epsilon)) retries the original products with
// the same wide accumulator as active risk and extreme exponents.
#[derive(Clone, Copy, Default)]
struct CashProducts {
    cash: OrderedSum<f64>,
    gross: f64,
}

impl CashProducts {
    #[inline]
    fn product(&mut self, a: f64, b: f64, c: f64) {
        let ab = a * b;
        let p = ab * c;
        let low = a.mul_add(b, -ab) * c + ab.mul_add(c, -p);
        self.cash.add_pair(p, low);
        self.gross += p.abs();
    }

    fn plus(mut self, other: Self) -> Self {
        let (hi, lo) = other.cash.split_value();
        self.cash.add_pair(hi, lo);
        self.gross += other.gross;
        self
    }

    fn value(self) -> Option<f64> {
        let (hi, lo) = self.cash.split_value();
        let v = hi + lo;
        (v.is_finite() && v.abs() >= f64::EPSILON.sqrt() * self.gross).then_some(v)
    }
}

fn scaled_matrix_vector(m: &DMatrix<f64>, x: &[f64], transpose: bool) -> Vec<f64> {
    let mut terms = Vec::new();
    let one = ScaledJetCoeff::from_f64(1.);
    (0..x.len())
        .map(|i| {
            let at = |j| m[if transpose { (j, i) } else { (i, j) }];
            // Keep the usual dot when its forward-error bound is small.
            let (mut value, mut gross) = (0.0, 0.0);
            for (j, &v) in x.iter().enumerate() {
                let p = at(j) * v;
                value += p;
                gross += p.abs();
            }
            if value.is_normal() && value.abs() >= gross * (x.len() as f64 * f64::EPSILON / 2e-13) {
                return value;
            }
            let mut sum = CashProducts::default();
            for (j, &v) in x.iter().enumerate() {
                let a = at(j);
                if a != 0. && v != 0. {
                    if !(a * v).is_normal() {
                        sum.gross = f64::INFINITY;
                        break;
                    }
                    sum.product(a, v, 1.);
                }
            }
            sum.value().unwrap_or_else(|| {
                terms.clear();
                terms.extend(x.iter().enumerate().map(|(j, &v)| (one, [at(j), v])));
                ql_ad::sum_products(&terms)
            })
        })
        .collect()
}

fn inverse_residual_ok(j: &DMatrix<f64>, inverse: &DMatrix<f64>) -> bool {
    if inverse.iter().any(|x| !x.is_finite()) {
        return false;
    }
    let mut residual = j * inverse;
    for i in 0..j.nrows() {
        residual[(i, i)] -= 1.;
    }
    residual.iter().all(|x| x.abs() <= 1e-4)
}

// The shared IFT also supports least squares. Require an actual inverse
// in comparable quote units, (D⁻¹J)(J⁻¹D) ≈ I. Scale each complete
// product because either intermediate matrix can exceed binary64.
fn equilibrated_inverse_ok(j: &DMatrix<f64>, inverse: &DMatrix<f64>) -> bool {
    let n = j.nrows();
    let scales: Vec<_> = j.row_iter().map(|row| row.amax()).collect();
    if scales.contains(&0.) || inverse.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let mut terms = Vec::with_capacity(n);
    (0..n).all(|i| {
        (0..n).all(|k| {
            let factor = ScaledJetCoeff::from_f64(scales[k]) / scales[i];
            terms.clear();
            terms.extend((0..n).map(|p| (factor, [j[(i, p)], inverse[(p, k)]])));
            let v = ql_ad::sum_products(&terms);
            (v - f64::from(i == k)).abs() <= 1e-4
        })
    })
}

fn matrix_inf_norm(m: &DMatrix<f64>) -> ScaledJetCoeff {
    let mut norm = ScaledJetCoeff::ZERO;
    for r in 0..m.nrows() {
        let terms = || (0..m.ncols()).map(|c| m[(r, c)].abs());
        let ordinary = terms().sum::<f64>();
        let row = if ordinary.is_finite() {
            ScaledJetCoeff::from_f64(ordinary)
        } else {
            // An unrepresentable row norm may still yield a finite condition number.
            terms().fold(ScaledJetCoeff::ZERO, |s, v| s + ScaledJetCoeff::from_f64(v))
        };
        if (row - norm).hi > 0. {
            norm = row;
        }
    }
    norm
}

fn validate_discount_curves(curves: &[DiscountCurve<f64>]) -> Result<usize, ParSensitivityError> {
    if curves.is_empty() {
        return Err(ParSensitivityError::EmptySystem);
    }
    let mut total = 0usize;
    for c in curves {
        if c.times.is_empty() || c.times.len() != c.discounts.len() {
            return Err(ParSensitivityError::Curve(
                "discount curve must have non-empty matching times and discounts".into(),
            ));
        }
        if c.times.iter().any(|t| !t.is_finite() || *t <= 0.0)
            || c.times.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(ParSensitivityError::Curve(
                "discount curve times must be finite, positive, and strictly increasing".into(),
            ));
        }
        if c.discounts.iter().any(|p| !p.is_finite() || *p <= 0.0) {
            return Err(ParSensitivityError::Curve(
                "discount factors must be finite and strictly positive".into(),
            ));
        }
        total += c.times.len();
    }
    Ok(total)
}

impl ZeroToParConverter {
    /// Construct a [`ZeroToParConverter`] from a precomputed $N \times N$ par Jacobian
    /// $J_{rc} = \partial c_r^{\text{par}} / \partial z_c$ and base par rates.
    pub fn from_jacobian(
        jacobian: DMatrix<f64>,
        base_par_rates: Vec<f64>,
        regularization: ParJacobianRegularization,
    ) -> Result<Self, ParSensitivityError> {
        regularization.validate()?;
        let n = jacobian.nrows();
        if n == 0 || jacobian.ncols() == 0 {
            return Err(ParSensitivityError::EmptySystem);
        }
        if jacobian.ncols() != n {
            return Err(ParSensitivityError::DimensionMismatch {
                expected: n,
                actual: jacobian.ncols(),
            });
        }
        if base_par_rates.len() != n {
            return Err(ParSensitivityError::DimensionMismatch {
                expected: n,
                actual: base_par_rates.len(),
            });
        }
        if jacobian.iter().any(|x| !x.is_finite()) {
            return Err(ParSensitivityError::NonFiniteValue("par Jacobian"));
        }
        if base_par_rates.iter().any(|x| !x.is_finite()) {
            return Err(ParSensitivityError::NonFiniteValue("base par rates"));
        }

        let mut regularized = jacobian.clone();
        let mut regularized_indices = Vec::new();
        for i in 0..n {
            let d = regularized[(i, i)];
            match regularization {
                ParJacobianRegularization::None => {}
                ParJacobianRegularization::DiagonalFloor { threshold } => {
                    if d.abs() < threshold {
                        regularized[(i, i)] = if d < 0.0 { -threshold } else { threshold };
                        regularized_indices.push(i);
                    }
                }
                ParJacobianRegularization::Tikhonov { threshold, lambda } => {
                    if d.abs() < threshold {
                        regularized[(i, i)] = d + if d < 0.0 { -lambda } else { lambda };
                        regularized_indices.push(i);
                    }
                }
            }
        }

        let min_abs_diag = (0..n)
            .map(|i| regularized[(i, i)].abs())
            .fold(f64::INFINITY, f64::min);
        let singular = || ParSensitivityError::SingularJacobian { min_abs_diag };
        if regularized.iter().any(|x| !x.is_finite()) {
            return Err(singular());
        }
        // J dz − dc = 0. Cache the primal and adjoint factorizations
        // once and retain the inverse for reporting and extreme units.
        let system = IftSystemSensitivity::new(regularized, -DMatrix::identity(n, n));
        let j = &system.j_theta;
        let inverse_jacobian = if let Some(inverse) = system
            .lu
            .try_inverse()
            .filter(|x| inverse_residual_ok(j, x))
        {
            inverse
        } else {
            let inverse = system.jacobian_dtheta_dq();
            if !equilibrated_inverse_ok(j, &inverse) {
                return Err(singular());
            }
            inverse
        };
        let condition_number_inf =
            (matrix_inf_norm(j) * matrix_inf_norm(&inverse_jacobian)).to_f64();
        Ok(Self {
            system,
            jacobian,
            inverse_jacobian,
            base_par_rates,
            regularization,
            regularized_indices,
            condition_number_inf,
        })
    }

    /// Build a single-curve IR [`ZeroToParConverter`] using exact `Dual<1>` sensitivities of
    /// `Deposit`, `FRA`, `OIS`, `IRS`, `TenorBasis`, `OvernightFuture`, and `XccyBasisFloat`
    /// par rates/spreads w.r.t. continuously compounded zero pillars
    /// $z_k = -\ln P(t_k) / t_k$.
    pub fn from_discount_curve(
        curve: &DiscountCurve<f64>,
        instruments: &[ParCurveInstrument],
        regularization: ParJacobianRegularization,
    ) -> Result<Self, ParSensitivityError> {
        Self::from_discount_curves(std::slice::from_ref(curve), instruments, regularization)
    }

    /// Build a multi-curve IR [`ZeroToParConverter`] over a slice of [`DiscountCurve`]s using
    /// exact `Dual<1>` sensitivities of par rates w.r.t. continuously compounded zero pillars
    /// $z_{c,k} = -\ln P_c(t_{c,k}) / t_{c,k}$ concatenated in curve-major order.
    pub fn from_discount_curves(
        curves: &[DiscountCurve<f64>],
        instruments: &[ParCurveInstrument],
        regularization: ParJacobianRegularization,
    ) -> Result<Self, ParSensitivityError> {
        let n = validate_discount_curves(curves)?;
        if instruments.len() != n {
            return Err(ParSensitivityError::DimensionMismatch {
                expected: n,
                actual: instruments.len(),
            });
        }

        let mut curves_dual: Vec<DiscountCurve<Dual<1>>> = curves
            .iter()
            .map(|c| {
                c.to_ad_curve(
                    &c.discounts
                        .iter()
                        .copied()
                        .map(Dual::from_value)
                        .collect::<Vec<_>>(),
                )
            })
            .collect();

        let mut jacobian = DMatrix::<f64>::zeros(n, n);
        let mut base_par_rates = vec![0.0_f64; n];
        let mut col = 0usize;

        for (c_idx, curve) in curves.iter().enumerate() {
            for k in 0..curve.times.len() {
                let t = curve.times[k];
                let p = curve.discounts[k];
                // P(t) = exp(-z * t) => dP/dz = -t * P
                curves_dual[c_idx].discounts[k] = Dual {
                    val: p,
                    d: [-t * p],
                };
                for (row, inst) in instruments.iter().enumerate() {
                    let par = inst.try_par_rate(&curves_dual)?;
                    if col == 0 {
                        base_par_rates[row] = par.val;
                    }
                    jacobian[(row, col)] = par.d[0];
                }
                curves_dual[c_idx].discounts[k] = Dual::from_value(p);
                col += 1;
            }
        }

        Self::from_jacobian(jacobian, base_par_rates, regularization)
    }

    /// Build a multi-curve IR [`ZeroToParConverter`] directly from a calibrated
    /// [`MultiCurveSystem`]. For independently shifted curves, use
    /// [`Self::from_discount_curves`].
    pub fn from_multicurve_system(
        system: &MultiCurveSystem,
        instruments: &[ParCurveInstrument],
        regularization: ParJacobianRegularization,
    ) -> Result<Self, ParSensitivityError> {
        if !system.matches_snapshot() {
            return Err(ParSensitivityError::Curve(
                "multi-curve system changed after calibration".into(),
            ));
        }
        Self::from_discount_curves(&system.curves, instruments, regularization)
    }

    /// Build a credit par CDS [`ZeroToParConverter`] over a [`SurvivalProbabilityCurve`] and
    /// discounting [`DiscountCurve`] using exact `Dual<1>` ISDA CDS fair-spread derivatives.
    pub fn from_credit_curve(
        credit: &SurvivalProbabilityCurve<f64>,
        discount: &DiscountCurve<f64>,
        instruments: &[ParCdsInstrument],
        pillar_kind: CreditZeroPillarKind,
        regularization: ParJacobianRegularization,
    ) -> Result<Self, ParSensitivityError> {
        let _ = validate_discount_curves(std::slice::from_ref(discount))?;
        let n = validate_credit_curve(credit)?;
        if instruments.len() != n {
            return Err(ParSensitivityError::DimensionMismatch {
                expected: n,
                actual: instruments.len(),
            });
        }

        let disc_dual = discount.to_ad_curve(
            &discount
                .discounts
                .iter()
                .copied()
                .map(Dual::<1>::from_value)
                .collect::<Vec<_>>(),
        );
        let mut credit_dual = credit.to_ad(
            &credit
                .hazard_rates
                .iter()
                .copied()
                .map(Dual::<1>::from_value)
                .collect::<Vec<_>>(),
        );

        let mut jacobian = DMatrix::<f64>::zeros(n, n);
        let mut base_par_rates = vec![0.0_f64; n];

        for col in 0..n {
            match pillar_kind {
                CreditZeroPillarKind::PiecewiseHazardRate => {
                    credit_dual.hazard_rates[col].d[0] = 1.0;
                }
                CreditZeroPillarKind::AverageHazardRate => {
                    // Q(t_k) = exp(-h_avg_k * t_k) => lambda_k = (h_avg_k * t_k - h_avg_{k-1} * t_{k-1}) / dt_k
                    let t_col = credit.pillar_times[col];
                    let dt_col = if col == 0 {
                        t_col
                    } else {
                        t_col - credit.pillar_times[col - 1]
                    };
                    credit_dual.hazard_rates[col].d[0] = t_col / dt_col;
                    if col + 1 < n {
                        let dt_next = credit.pillar_times[col + 1] - t_col;
                        credit_dual.hazard_rates[col + 1].d[0] = -t_col / dt_next;
                    }
                }
            }

            for (row, cds_inst) in instruments.iter().enumerate() {
                let spread = cds_inst.try_par_spread(&disc_dual, &credit_dual)?;
                if col == 0 {
                    base_par_rates[row] = spread.val;
                }
                jacobian[(row, col)] = spread.d[0];
            }

            credit_dual.hazard_rates[col].d[0] = 0.0;
            if matches!(pillar_kind, CreditZeroPillarKind::AverageHazardRate) && col + 1 < n {
                credit_dual.hazard_rates[col + 1].d[0] = 0.0;
            }
        }

        Self::from_jacobian(jacobian, base_par_rates, regularization)
    }

    /// Number of zero/par pillars $N$.
    #[inline]
    pub fn dim(&self) -> usize {
        self.base_par_rates.len()
    }

    /// Exact unregularized $N \times N$ Jacobian $J_{rc} = \partial c_r^{\text{par}} / \partial z_c$.
    #[inline]
    pub fn jacobian(&self) -> &DMatrix<f64> {
        &self.jacobian
    }

    /// Regularized $N \times N$ Jacobian $\tilde{J}$ used for inversion.
    #[inline]
    pub fn regularized_jacobian(&self) -> &DMatrix<f64> {
        &self.system.j_theta
    }

    /// Inverse Jacobian $\tilde{J}^{-1}$ mapping par rate shifts to zero shifts:
    /// $\Delta z = \tilde{J}^{-1} \Delta c^{\text{par}}$.
    #[inline]
    pub fn inverse_jacobian(&self) -> &DMatrix<f64> {
        &self.inverse_jacobian
    }

    /// Transposed inverse Jacobian $\tilde{J}^{-T}$ mapping zero sensitivities to par
    /// sensitivities: $\delta_{\text{par}} = \tilde{J}^{-T} \delta_{\text{zero}}$.
    #[inline]
    pub fn conversion_matrix(&self) -> DMatrix<f64> {
        self.inverse_jacobian.transpose()
    }

    /// Fair par rates / spreads evaluated at the base curves.
    #[inline]
    pub fn base_par_rates(&self) -> &[f64] {
        &self.base_par_rates
    }

    /// Regularization policy active on this converter.
    #[inline]
    pub fn regularization(&self) -> ParJacobianRegularization {
        self.regularization
    }

    /// Diagonal indices whose entries triggered regularization.
    #[inline]
    pub fn regularized_indices(&self) -> &[usize] {
        &self.regularized_indices
    }

    /// Infinity-norm condition number $\|\tilde{J}\|_\infty \|\tilde{J}^{-1}\|_\infty$.
    #[inline]
    pub fn condition_number_inf(&self) -> f64 {
        self.condition_number_inf
    }

    fn solve(&self, rhs: &[f64], transpose: bool) -> Vec<f64> {
        if self.system.has_reliable_pivots() {
            if transpose {
                self.system.vjp(rhs)
            } else {
                self.system.jvp(rhs)
            }
        } else {
            scaled_matrix_vector(&self.inverse_jacobian, rhs, transpose)
        }
    }

    fn multiply(&self, rhs: &[f64], transpose: bool) -> Vec<f64> {
        scaled_matrix_vector(self.regularized_jacobian(), rhs, transpose)
    }

    /// Forward zero-to-par sensitivity conversion:
    /// $$\delta_{\text{par}} = \tilde{J}^{-T} \delta_{\text{zero}}.$$
    pub fn convert_zero_to_par(
        &self,
        zero_sensitivities: &[f64],
    ) -> Result<Vec<f64>, ParSensitivityError> {
        let n = self.dim();
        if zero_sensitivities.len() != n {
            return Err(ParSensitivityError::DimensionMismatch {
                expected: n,
                actual: zero_sensitivities.len(),
            });
        }
        if zero_sensitivities.iter().any(|x| !x.is_finite()) {
            return Err(ParSensitivityError::NonFiniteValue("zero_sensitivities"));
        }
        let par = self.solve(zero_sensitivities, true);
        if par.iter().any(|x| !x.is_finite()) {
            return Err(ParSensitivityError::NonFiniteValue("par_sensitivities"));
        }
        Ok(par)
    }

    /// ORE `ParSensitivityConverter::convertSensitivity` with distinct zero and par shift sizes:
    /// $$\delta_{\text{par}}^{\text{scaled}} = \operatorname{diag}(\Delta c_{\text{shift}}) \, \tilde{J}^{-T} \, \operatorname{diag}(\Delta z_{\text{shift}})^{-1} \, \delta_{\text{zero}}^{\text{scaled}}.$$
    pub fn convert_zero_to_par_scaled(
        &self,
        zero_sensitivities: &[f64],
        zero_shifts: &[f64],
        par_shifts: &[f64],
    ) -> Result<Vec<f64>, ParSensitivityError> {
        let n = self.dim();
        for values in [zero_sensitivities, zero_shifts, par_shifts] {
            if values.len() != n {
                return Err(ParSensitivityError::DimensionMismatch {
                    expected: n,
                    actual: values.len(),
                });
            }
        }
        if zero_sensitivities.iter().any(|s| !s.is_finite()) {
            return Err(ParSensitivityError::NonFiniteValue("zero_sensitivities"));
        }
        if zero_shifts.iter().any(|s| !s.is_finite() || *s <= 0.0)
            || par_shifts.iter().any(|s| !s.is_finite() || *s <= 0.0)
        {
            return Err(ParSensitivityError::InvalidInstrument(
                "zero_shifts and par_shifts must be finite and strictly positive".into(),
            ));
        }
        let zero_derivs: Vec<f64> = zero_sensitivities
            .iter()
            .zip(zero_shifts.iter())
            .map(|(&sensi, &dz)| sensi / dz)
            .collect();
        if zero_derivs
            .iter()
            .zip(zero_sensitivities)
            .all(|(d, x)| d.is_normal() || *x == 0.)
            && let Ok(mut par) = self.convert_zero_to_par(&zero_derivs)
            // A zero from a tiny solve can become representable after multiplying by dc.
            && par.iter().zip(par_shifts).all(|(v,dc)| v.is_normal() || (*v == 0. && *dc <= 1.))
        {
            for (p, &dc) in par.iter_mut().zip(par_shifts) {
                *p *= dc;
            }
            if par.iter().all(|p| p.is_finite()) {
                return Ok(par);
            }
        }
        // Keep both shift units in each term if dividing before the solve
        // or scaling its result leaves the representable range.
        let mut terms = Vec::with_capacity(n);
        par_shifts
            .iter()
            .enumerate()
            .map(|(i, &dc)| {
                terms.clear();
                terms.extend((0..n).map(|j| {
                    (
                        ScaledJetCoeff::from_f64(dc) / zero_shifts[j],
                        [self.inverse_jacobian[(j, i)], zero_sensitivities[j]],
                    )
                }));
                let value = ql_ad::sum_products(&terms);
                value
                    .is_finite()
                    .then_some(value)
                    .ok_or(ParSensitivityError::NonFiniteValue("par_sensitivities"))
            })
            .collect()
    }

    /// Inverse par-to-zero sensitivity conversion:
    /// $$\delta_{\text{zero}} = \tilde{J}^{T} \delta_{\text{par}}.$$
    pub fn convert_par_to_zero(
        &self,
        par_sensitivities: &[f64],
    ) -> Result<Vec<f64>, ParSensitivityError> {
        let n = self.dim();
        if par_sensitivities.len() != n {
            return Err(ParSensitivityError::DimensionMismatch {
                expected: n,
                actual: par_sensitivities.len(),
            });
        }
        if par_sensitivities.iter().any(|x| !x.is_finite()) {
            return Err(ParSensitivityError::NonFiniteValue("par_sensitivities"));
        }
        let zero = self.multiply(par_sensitivities, true);
        if zero.iter().any(|x| !x.is_finite()) {
            return Err(ParSensitivityError::NonFiniteValue("zero_sensitivities"));
        }
        Ok(zero)
    }

    /// Convert a par-rate stress scenario $\Delta c^{\text{par}}$ into equivalent first-order
    /// zero/hazard pillar shifts $\Delta z = \tilde{J}^{-1} \Delta c^{\text{par}}$.
    pub fn convert_par_stress_to_zero_shifts(
        &self,
        par_rate_shifts: &[f64],
    ) -> Result<Vec<f64>, ParSensitivityError> {
        let n = self.dim();
        if par_rate_shifts.len() != n {
            return Err(ParSensitivityError::DimensionMismatch {
                expected: n,
                actual: par_rate_shifts.len(),
            });
        }
        if par_rate_shifts.iter().any(|x| !x.is_finite()) {
            return Err(ParSensitivityError::NonFiniteValue("par_rate_shifts"));
        }
        let dz = self.solve(par_rate_shifts, false);
        if dz.iter().any(|x| !x.is_finite()) {
            return Err(ParSensitivityError::NonFiniteValue("zero_shifts"));
        }
        Ok(dz)
    }

    /// Map zero/hazard pillar shifts $\Delta z$ into first-order par-rate changes
    /// $\Delta c^{\text{par}} = \tilde{J} \Delta z$.
    pub fn convert_zero_shifts_to_par_shifts(
        &self,
        zero_shifts: &[f64],
    ) -> Result<Vec<f64>, ParSensitivityError> {
        let n = self.dim();
        if zero_shifts.len() != n {
            return Err(ParSensitivityError::DimensionMismatch {
                expected: n,
                actual: zero_shifts.len(),
            });
        }
        if zero_shifts.iter().any(|x| !x.is_finite()) {
            return Err(ParSensitivityError::NonFiniteValue("zero_shifts"));
        }
        let dc = self.multiply(zero_shifts, false);
        if dc.iter().any(|x| !x.is_finite()) {
            return Err(ParSensitivityError::NonFiniteValue("par_rate_shifts"));
        }
        Ok(dc)
    }
}

/// Convert raw discount-factor sensitivities $\partial V / \partial P_{c,k}$ into
/// continuously compounded zero-rate sensitivities
/// $\partial V / \partial z_{c,k} = -t_{c,k} P_{c,k} \, \partial V / \partial P_{c,k}$.
pub fn discount_to_zero_sensitivities(
    curves: &[DiscountCurve<f64>],
    discount_sensitivities: &[f64],
) -> Result<Vec<f64>, ParSensitivityError> {
    convert_discount_zero_units(curves, discount_sensitivities, false)
}

/// Convert continuously compounded zero-rate sensitivities $\partial V / \partial z_{c,k}$
/// into discount-factor sensitivities
/// $\partial V / \partial P_{c,k} = -\frac{1}{t_{c,k} P_{c,k}} \partial V / \partial z_{c,k}$.
pub fn zero_to_discount_sensitivities(
    curves: &[DiscountCurve<f64>],
    zero_sensitivities: &[f64],
) -> Result<Vec<f64>, ParSensitivityError> {
    convert_discount_zero_units(curves, zero_sensitivities, true)
}

fn convert_discount_zero_units(
    curves: &[DiscountCurve<f64>],
    sensitivities: &[f64],
    to_discount: bool,
) -> Result<Vec<f64>, ParSensitivityError> {
    let n = validate_discount_curves(curves)?;
    if sensitivities.len() != n {
        return Err(ParSensitivityError::DimensionMismatch {
            expected: n,
            actual: sensitivities.len(),
        });
    }
    let kind = |discount| {
        if discount {
            "discount_sensitivities"
        } else {
            "zero_sensitivities"
        }
    };
    curves
        .iter()
        .flat_map(|c| c.times.iter().zip(&c.discounts))
        .zip(sensitivities)
        .map(|((&t, &p), &s)| {
            if !s.is_finite() {
                return Err(ParSensitivityError::NonFiniteValue(kind(!to_discount)));
            }
            let unit = t * p;
            let v = if unit.is_normal() {
                if to_discount { -s / unit } else { -unit * s }
            } else {
                let unit = ScaledJetCoeff::from_f64(t) * p;
                if to_discount {
                    (-ScaledJetCoeff::from_f64(s) / unit).to_f64()
                } else {
                    (-unit * s).to_f64()
                }
            };
            v.is_finite()
                .then_some(v)
                .ok_or(ParSensitivityError::NonFiniteValue(kind(to_discount)))
        })
        .collect()
}

/// Apply zero-rate pillar shifts $\Delta z_{c,k}$ to a slice of [`DiscountCurve`]s:
/// $P_{c,k}^{\text{new}} = P_{c,k} \exp(-\Delta z_{c,k} t_{c,k})$.
pub fn apply_zero_shifts_to_curves(
    curves: &[DiscountCurve<f64>],
    delta_z: &[f64],
) -> Result<Vec<DiscountCurve<f64>>, ParSensitivityError> {
    let n = validate_discount_curves(curves)?;
    if delta_z.len() != n {
        return Err(ParSensitivityError::DimensionMismatch {
            expected: n,
            actual: delta_z.len(),
        });
    }
    if delta_z.iter().any(|x| !x.is_finite()) {
        return Err(ParSensitivityError::NonFiniteValue("delta_z"));
    }
    let mut out = Vec::with_capacity(curves.len());
    let mut idx = 0usize;
    for curve in curves {
        let mut shifted = Vec::with_capacity(curve.times.len());
        for (&t, &p) in curve.times.iter().zip(curve.discounts.iter()) {
            let log_shift = -delta_z[idx] * t;
            let growth = log_shift.exp();
            let p_new = if growth.is_normal() {
                p * growth
            } else {
                (ScaledJetCoeff::from_f64(p)
                    * ql_math::scaled_math::scaled_exp(ScaledJetCoeff::from_f64(-delta_z[idx]) * t))
                .to_f64()
            };
            if !p_new.is_finite() || p_new <= 0.0 {
                return Err(ParSensitivityError::Curve(
                    "shifted discount factor is non-positive or non-finite".into(),
                ));
            }
            shifted.push(p_new);
            idx += 1;
        }
        out.push(
            DiscountCurve::try_new(curve.reference_date, curve.times.clone(), shifted)
                .map_err(|e| ParSensitivityError::Curve(e.to_string()))?,
        );
    }
    Ok(out)
}

fn validate_credit_curve(
    credit: &SurvivalProbabilityCurve<f64>,
) -> Result<usize, ParSensitivityError> {
    let n = credit.pillar_times.len();
    if n == 0 || n != credit.hazard_rates.len() {
        return Err(ParSensitivityError::EmptySystem);
    }
    if credit
        .pillar_times
        .iter()
        .any(|t| !t.is_finite() || *t <= 0.0)
        || credit.pillar_times.windows(2).any(|w| w[1] <= w[0])
        || credit
            .hazard_rates
            .iter()
            .any(|h| !h.is_finite() || *h < 0.0)
    {
        return Err(ParSensitivityError::Credit(
            "invalid survival curve pillar times or hazard rates".into(),
        ));
    }
    Ok(n)
}

/// Apply hazard-rate pillar shifts $\Delta z$ (in either [`CreditZeroPillarKind::PiecewiseHazardRate`]
/// or [`CreditZeroPillarKind::AverageHazardRate`] coordinates) to a [`SurvivalProbabilityCurve`].
pub fn apply_hazard_shifts_to_credit_curve(
    credit: &SurvivalProbabilityCurve<f64>,
    delta_z: &[f64],
    pillar_kind: CreditZeroPillarKind,
) -> Result<SurvivalProbabilityCurve<f64>, ParSensitivityError> {
    let n = validate_credit_curve(credit)?;
    if delta_z.len() != n {
        return Err(ParSensitivityError::DimensionMismatch {
            expected: n,
            actual: delta_z.len(),
        });
    }
    if delta_z.iter().any(|x| !x.is_finite()) {
        return Err(ParSensitivityError::NonFiniteValue("delta_z"));
    }
    // Shift only the increments of cumulative hazard. Reconstructing the
    // entire base curve loses a small forward after a large first pillar.
    let mut prev_t = 0.;
    let mut prev_shift = ScaledJetCoeff::ZERO;
    let new_hazards = credit
        .pillar_times
        .iter()
        .zip(&credit.hazard_rates)
        .zip(delta_z)
        .map(|((&t, &base), &dz)| match pillar_kind {
            CreditZeroPillarKind::PiecewiseHazardRate => base + dz,
            CreditZeroPillarKind::AverageHazardRate => {
                let shift = ScaledJetCoeff::from_f64(dz) * t;
                let rate = ScaledJetCoeff::from_f64(base) + (shift - prev_shift) / (t - prev_t);
                prev_t = t;
                prev_shift = shift;
                rate.to_f64()
            }
        })
        .collect();
    SurvivalProbabilityCurve::try_new(
        credit.reference_date,
        credit.pillar_times.clone(),
        new_hazards,
    )
    .map_err(|e| ParSensitivityError::Credit(e.to_string()))
}

// ============================================================================
// Full-Reval vs Second-Order Taylor P&L Explain Engine
// ============================================================================

/// Extract the contiguous risk-factor vector $q$ from a [`MultiCurveMarketSnapshot`] in the
/// exact order defined by [`MultiCurveMarketSnapshot::risk_factor_layout`].
pub fn snapshot_factor_vector(snapshot: &MultiCurveMarketSnapshot) -> Vec<f64> {
    let layout = snapshot.risk_factor_layout();
    let mut out = Vec::with_capacity(layout.total_factors);
    for g in &snapshot.curve_groups {
        out.extend_from_slice(&g.quotes);
    }
    out.extend_from_slice(&snapshot.fx_spots);
    out.extend_from_slice(&snapshot.eq_spots);
    out.extend_from_slice(&snapshot.ir_lgm_alphas);
    out.extend_from_slice(&snapshot.fx_vols);
    out.extend_from_slice(&snapshot.eq_vols);
    out.extend_from_slice(&snapshot.correlations);
    out
}

/// Request specifying base $(t_0, m_0)$, market-moved $(t_0, m_1)$, and optional aged
/// $(t_1, m_0)$ / $(t_1, m_1)$ snapshots for [`PnlExplainEngine`].
#[derive(Clone, Debug)]
pub struct PnlExplainRequest<'a> {
    /// Portfolio trades priced at $t_0$.
    pub trades: &'a [MultiCurveTrade],
    /// Base market snapshot $(t_0, m_0)$.
    pub base_snapshot: &'a MultiCurveMarketSnapshot,
    /// Market-moved snapshot $(t_0, m_1)$ for clean full-reval P&L $V(t_0, m_1) - V(t_0, m_0)$.
    pub target_snapshot: &'a MultiCurveMarketSnapshot,
    /// Optional aged snapshot $(t_1, m_0)$ for theta & roll-down $V(t_1, m_0) - V(t_0, m_0) + \mathrm{CF}$.
    pub aged_base_snapshot: Option<&'a MultiCurveMarketSnapshot>,
    /// Optional aged & market-moved snapshot $(t_1, m_1)$ for full dirty P&L
    /// $V(t_1, m_1) - V(t_0, m_0) + \mathrm{CF}$.
    pub aged_target_snapshot: Option<&'a MultiCurveMarketSnapshot>,
    /// Optional aged trade definitions (e.g., decremented `expiry` on `CcLgmFxOption`) used
    /// when evaluating `aged_base_snapshot` / `aged_target_snapshot`. Defaults to `trades`.
    pub aged_trades: Option<&'a [MultiCurveTrade]>,
    /// Signed per-trade receipts between dates, keyed by trade ID. All
    /// supplied values must be finite. Only trades in the book contribute.
    pub realized_cashflows_by_trade: BTreeMap<usize, f64>,
    /// Whether to compute per-trade P&L attribution rows in addition to portfolio totals.
    pub include_trade_breakdown: bool,
}

impl<'a> PnlExplainRequest<'a> {
    /// Create a clean market-only P&L explain request $(t_0, m_0) \to (t_0, m_1)$.
    pub fn clean(
        trades: &'a [MultiCurveTrade],
        base_snapshot: &'a MultiCurveMarketSnapshot,
        target_snapshot: &'a MultiCurveMarketSnapshot,
    ) -> Self {
        Self {
            trades,
            base_snapshot,
            target_snapshot,
            aged_base_snapshot: None,
            aged_target_snapshot: None,
            aged_trades: None,
            realized_cashflows_by_trade: BTreeMap::new(),
            include_trade_breakdown: true,
        }
    }

    pub fn with_aged_base(mut self, aged_base_snapshot: &'a MultiCurveMarketSnapshot) -> Self {
        self.aged_base_snapshot = Some(aged_base_snapshot);
        self
    }

    pub fn with_aged_target(mut self, aged_target_snapshot: &'a MultiCurveMarketSnapshot) -> Self {
        self.aged_target_snapshot = Some(aged_target_snapshot);
        self
    }

    pub fn with_aged_trades(mut self, aged_trades: &'a [MultiCurveTrade]) -> Self {
        self.aged_trades = Some(aged_trades);
        self
    }

    pub fn with_realized_cashflows(
        mut self,
        realized_cashflows_by_trade: BTreeMap<usize, f64>,
    ) -> Self {
        self.realized_cashflows_by_trade = realized_cashflows_by_trade;
        self
    }

    pub fn with_trade_breakdown(mut self, include_trade_breakdown: bool) -> Self {
        self.include_trade_breakdown = include_trade_breakdown;
        self
    }
}

/// Complete full-reval vs second-order Taylor P&L attribution (per trade or portfolio total).
/// Portfolio changes are netted from individual marks before rounding
/// book totals. They can retain moves below one ulp of either book NPV.
#[derive(Clone, Debug, PartialEq)]
pub struct PnlExplainAttribution {
    pub base_npv: f64,
    pub target_clean_npv: f64,
    pub aged_base_npv: Option<f64>,
    pub aged_target_npv: Option<f64>,
    pub realized_cashflows: f64,
    /// $V(t_0, m_1) - V(t_0, m_0)$.
    pub full_reval_clean_pnl: f64,
    /// $V(t_1, m_0) - V(t_0, m_0) + \mathrm{CF}$ (or $\mathrm{CF}$ when no aged snapshot is given).
    pub theta_and_rolldown_pnl: f64,
    /// $V(t_1, m_1) - V(t_0, m_0) + \mathrm{CF}$ when `aged_target_snapshot` is given, else
    /// `full_reval_clean_pnl + theta_and_rolldown_pnl`.
    pub full_reval_dirty_pnl: f64,
    /// Higher-order time-market cross term `full_reval_dirty_pnl - full_reval_clean_pnl - theta_and_rolldown_pnl`.
    pub time_market_cross_pnl: f64,

    // First-order Delta decomposition
    /// $\nabla_q V(t_0, m_0) \cdot \Delta q$.
    pub first_order_delta_pnl: f64,
    pub ir_delta_pnl: f64,
    pub ir_delta_pnl_by_group: Vec<f64>,
    pub fx_delta_pnl: f64,
    pub eq_delta_pnl: f64,
    /// `ir_vol_vega_pnl + fx_vol_vega_pnl + eq_vol_vega_pnl`.
    pub vol_vega_pnl: f64,
    pub ir_vol_vega_pnl: f64,
    pub fx_vol_vega_pnl: f64,
    pub eq_vol_vega_pnl: f64,
    pub corr_pnl: f64,

    // Second-order Gamma decomposition
    /// $\tfrac{1}{2} \Delta q^T H_q V(t_0, m_0) \Delta q = \text{pure\_gamma\_pnl} + \text{cross\_gamma\_pnl}$.
    pub second_order_gamma_pnl: f64,
    /// Diagonal term $\tfrac{1}{2} \sum_i H_{ii} (\Delta q_i)^2$.
    pub pure_gamma_pnl: f64,
    /// Off-diagonal term $\tfrac{1}{2} \sum_{i \ne j} H_{ij} \Delta q_i \Delta q_j$.
    pub cross_gamma_pnl: f64,
    pub ir_gamma_pnl: f64,
    pub fx_gamma_pnl: f64,
    pub eq_gamma_pnl: f64,
    pub vol_gamma_pnl: f64,
    pub corr_gamma_pnl: f64,
    pub cross_asset_gamma_pnl: f64,

    // Taylor totals & unexplained residuals
    /// Clean Taylor explained P&L: `first_order_delta_pnl + second_order_gamma_pnl`.
    pub taylor_explained_pnl: f64,
    /// Dirty Taylor explained P&L: `theta_and_rolldown_pnl + first_order_delta_pnl + second_order_gamma_pnl`.
    pub taylor_explained_dirty_pnl: f64,
    /// Clean unexplained residual: `full_reval_clean_pnl - taylor_explained_pnl` ($O(\|\Delta q\|^3)$).
    pub unexplained_pnl: f64,
    /// Dirty unexplained residual: `full_reval_dirty_pnl - taylor_explained_dirty_pnl`.
    pub unexplained_dirty_pnl: f64,
    /// Ratio `taylor_explained_pnl / full_reval_clean_pnl` when `|full_reval_clean_pnl| > 1e-15`.
    pub explained_ratio: Option<f64>,
}

/// Per-trade P&L attribution entry inside [`PnlExplainReport`].
#[derive(Clone, Debug, PartialEq)]
pub struct TradePnlExplainRow {
    pub trade_id: usize,
    pub attribution: PnlExplainAttribution,
}

/// Portfolio- and trade-level P&L Explain report produced by [`PnlExplainEngine`].
#[derive(Clone, Debug, PartialEq)]
pub struct PnlExplainReport {
    pub layout: RiskFactorLayout,
    pub factor_shifts: Vec<f64>,
    pub portfolio: PnlExplainAttribution,
    pub trades: Vec<TradePnlExplainRow>,
}

/// Single scenario sensitivity-Taylor P&L point (`orea/engine/historicalsensipnlcalculator.hpp`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HistoricalTaylorPnlPoint {
    pub first_order_delta_pnl: f64,
    pub pure_gamma_pnl: f64,
    pub cross_gamma_pnl: f64,
    pub second_order_gamma_pnl: f64,
    pub total_taylor_pnl: f64,
}

#[inline]
fn factor_block_id(layout: &RiskFactorLayout, idx: usize) -> usize {
    if idx < layout.total_curve_quotes {
        0 // IR
    } else if idx < layout.fx_spot_offset + layout.num_fx_spots {
        1 // FX
    } else if idx < layout.eq_spot_offset + layout.num_eq_spots {
        2 // EQ
    } else if idx < layout.correlation_offset {
        3 // Vol (IR LGM + FX vol + EQ vol)
    } else {
        4 // Corr
    }
}

type TaylorTerm<T> = (ScaledJetCoeff, [T; 3]);

struct TaylorPnl<T> {
    delta: T,
    pure: T,
    cross: T,
    gamma: T,
    total: T,
    blocks: [f64; 6],
}

// No tape nodes or quadratic term storage on the ordinary cash path.
fn passive_taylor<T: Real>(
    grad: &[T],
    active: &[(usize, T)],
    hessian: &impl Fn(usize, usize) -> T,
    block: &impl Fn(usize, usize) -> Option<usize>,
) -> Option<TaylorPnl<T>> {
    let ordinary = |x: T| {
        let v = x.val();
        (!x.has_nonzero_derivative_lanes() && (v == 0. || (1e-100..=1e100).contains(&v.abs())))
            .then_some(v)
    };
    let (mut delta, mut pure, mut cross) = (
        CashProducts::default(),
        CashProducts::default(),
        CashProducts::default(),
    );
    let mut groups = [CashProducts::default(); 6];
    for &(i, x) in active {
        delta.product(ordinary(grad[i])?, ordinary(x)?, 1.);
    }
    for (pos, &(i, x)) in active.iter().enumerate() {
        for &(j, y) in &active[pos..] {
            let mut add = |h: f64| {
                if h != 0. {
                    let part = if i == j { &mut pure } else { &mut cross };
                    part.product(h, x.val(), y.val());
                    if let Some(b) = block(i, j) {
                        groups[b].product(h, x.val(), y.val());
                    }
                }
            };
            let a = ordinary(hessian(i, j))?;
            if i == j {
                add(0.5 * a);
            } else {
                let b = ordinary(hessian(j, i))?;
                if a == b {
                    add(a)
                } else {
                    add(0.5 * a);
                    add(0.5 * b);
                }
            }
        }
    }
    let gamma = pure.plus(cross);
    let mut blocks = [0.; 6];
    for (v, g) in blocks.iter_mut().zip(groups) {
        *v = g.value()?;
    }
    Some(TaylorPnl {
        delta: T::from_f64(delta.value()?),
        pure: T::from_f64(pure.value()?),
        cross: T::from_f64(cross.value()?),
        gamma: T::from_f64(gamma.value()?),
        total: T::from_f64(gamma.plus(delta).value()?),
        blocks,
    })
}

// Each term is a monetary product. Keep the active factors until after
// netting, including across diagonal, off-diagonal and linear terms.
fn quadratic_taylor_kernel<T: Real>(
    grad: &[T],
    shifts: &[T],
    hessian: impl Fn(usize, usize) -> T,
    block: impl Fn(usize, usize) -> Option<usize>,
) -> TaylorPnl<T> {
    let live = |x: T| x.val() != 0. || x.has_nonzero_derivative_lanes();
    let active: Vec<_> = shifts
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, x)| live(x))
        .collect();
    if let Some(taylor) = passive_taylor(grad, &active, &hessian, &block) {
        return taylor;
    }
    let mut blocks: [Vec<_>; 6] = std::array::from_fn(|_| Vec::new());
    let one = ScaledJetCoeff::from_f64(1.);
    let mut terms: Vec<_> = active
        .iter()
        .filter(|&&(i, _)| live(grad[i]))
        .map(|&(i, x)| (one, [grad[i], x, T::one()]))
        .collect();
    let first = terms.len();
    let half = ScaledJetCoeff::from_f64(0.5);
    let mut add = |i, j, x, y, terms: &mut Vec<TaylorTerm<T>>| {
        let h = hessian(i, j);
        if live(h) {
            let term = (half, [h, x, y]);
            terms.push(term);
            if let Some(b) = block(i, j) {
                blocks[b].push((half, [h.val(), x.val(), y.val()]));
            }
        }
    };
    for &(i, x) in &active {
        add(i, i, x, x, &mut terms);
    }
    let second = terms.len();
    for (pos, &(i, x)) in active.iter().enumerate() {
        for &(j, y) in &active[pos + 1..] {
            add(i, j, x, y, &mut terms);
            add(j, i, y, x, &mut terms);
        }
    }
    let delta = T::sum_products(&terms[..first]);
    let pure = T::sum_products(&terms[first..second]);
    let cross = T::sum_products(&terms[second..]);
    let gamma = if first == second {
        cross
    } else if second == terms.len() {
        pure
    } else {
        T::sum_products(&terms[first..])
    };
    let total = if first == 0 {
        gamma
    } else if first == terms.len() {
        delta
    } else {
        T::sum_products(&terms)
    };
    TaylorPnl {
        delta,
        pure,
        cross,
        gamma,
        total,
        blocks: blocks.map(|terms| f64::sum_products(&terms)),
    }
}

/// Generic `<T: Real>` second-order Taylor P&L decomposition over a factor shift vector
/// `delta_q`, wrapped in `TapeScope::rollback_on_err`.
///
/// Returns `(first_order_delta_pnl, pure_gamma_pnl, cross_gamma_pnl, total_taylor_pnl)`.
pub fn try_taylor_pnl_components<T: Real>(
    grad: &[T],
    hessian_row_major: &[T],
    delta_q: &[T],
) -> Result<(T, T, T, T), PnlExplainError> {
    TapeScope::rollback_on_err(|| {
        let n = delta_q.len();
        let square = n.checked_mul(n).ok_or_else(|| {
            PnlExplainError::LayoutMismatch("Taylor Hessian dimension overflow".into())
        })?;
        if grad.len() != n || hessian_row_major.len() != square {
            return Err(PnlExplainError::LayoutMismatch(format!(
                "expected grad len {n} and hessian len {square}, got {} and {}",
                grad.len(),
                hessian_row_major.len()
            )));
        }
        if grad.iter().any(|x| !x.all_lanes_finite())
            || hessian_row_major.iter().any(|x| !x.all_lanes_finite())
            || delta_q.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(PnlExplainError::NonFiniteValue("Taylor P&L inputs"));
        }
        let TaylorPnl {
            delta,
            pure,
            cross,
            total,
            ..
        } = quadratic_taylor_kernel(
            grad,
            delta_q,
            |i, j| hessian_row_major[i * n + j],
            |_, _| None,
        );
        if ![delta, pure, cross, total]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(PnlExplainError::NonFiniteValue("Taylor P&L output"));
        }
        Ok((delta, pure, cross, total))
    })
}

// Save only the marks needed after the DAG advances to another market.
// Positions stay in request order, including for the validated aged book.
pub(crate) struct BookMarks {
    pub(crate) total: f64,
    values: Vec<f64>,
}

impl BookMarks {
    pub(crate) fn from_cache(
        dag: &MultiCurvePortfolioDag,
        trades: &[MultiCurveTrade],
        total: f64,
    ) -> Result<Self, MultiCurvePortfolioError> {
        let values = trades
            .iter()
            .map(|trade| {
                dag.cached_trade_npv(trade.id())
                    .ok_or(MultiCurvePortfolioError::CacheUnavailable)
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { total, values })
    }

    pub(crate) fn evaluate(
        dag: &mut MultiCurvePortfolioDag,
        trades: &[MultiCurveTrade],
        market: &MultiCurveMarketSnapshot,
    ) -> Result<Self, MultiCurvePortfolioError> {
        let total = dag.evaluate_portfolio(trades, market)?.total_npv;
        Self::from_cache(dag, trades, total)
    }

    fn net(&self, row: Option<usize>, other: &[(f64, &Self)], extra: f64) -> f64 {
        let rows = row.map_or(0..self.values.len(), |i| i..i + 1);
        let mut sum = OrderedSum::default();
        for i in rows {
            sum.add(self.values[i]);
            for &(sign, book) in other {
                sum.add(sign * book.values[i]);
            }
        }
        sum.add(extra);
        sum.value()
    }

    pub(crate) fn pnl_from(&self, base: &Self) -> f64 {
        self.net(None, &[(-1., base)], 0.)
    }
}

struct PnlMarks<'a> {
    base: &'a BookMarks,
    clean: &'a BookMarks,
    aged_base: Option<&'a BookMarks>,
    aged_target: Option<&'a BookMarks>,
    cash: &'a BookMarks,
}

fn build_attribution(
    layout: &RiskFactorLayout,
    marks: &PnlMarks<'_>,
    row: Option<usize>,
    quote_deltas: &[f64],
    quote_hessian: &DMatrix<f64>,
    delta_q: &[f64],
) -> Result<PnlExplainAttribution, PnlExplainError> {
    let n = layout.total_factors;
    if quote_deltas.len() != n
        || delta_q.len() != n
        || quote_hessian.nrows() != n
        || quote_hessian.ncols() != n
    {
        return Err(PnlExplainError::LayoutMismatch(
            "sensitivity dimensions do not match risk factor layout".into(),
        ));
    }

    let PnlMarks {
        base,
        clean,
        aged_base,
        aged_target,
        cash,
    } = *marks;
    let value = |marks: &BookMarks| row.map_or(marks.total, |i| marks.values[i]);
    let base_npv = value(base);
    let target_clean_npv = value(clean);
    let aged_base_npv = aged_base.map(value);
    let aged_target_npv = aged_target.map(value);
    let realized_cashflows = value(cash);
    let full_reval_clean_pnl = clean.net(row, &[(-1., base)], 0.);
    let theta_plus = |extra: f64| match (aged_base, aged_target) {
        (Some(t), _) => t.net(row, &[(-1., base), (1., cash)], extra),
        (None, Some(t)) => t.net(row, &[(-1., clean), (1., cash)], extra),
        (None, None) => cash.net(row, &[], extra),
    };
    let theta_and_rolldown_pnl = theta_plus(0.);
    let full_reval_dirty_pnl = match (aged_base, aged_target) {
        (_, Some(t)) => t.net(row, &[(-1., base), (1., cash)], 0.),
        (Some(t), None) => clean.net(row, &[(-1., base), (1., t), (-1., base), (1., cash)], 0.),
        _ => clean.net(row, &[(-1., base), (1., cash)], 0.),
    };
    // Receipts cancel between aged marks and never enter the mixed term.
    let time_market_cross_pnl = match (aged_base, aged_target) {
        (Some(b), Some(t)) => t.net(row, &[(-1., b), (-1., clean), (1., base)], 0.),
        _ => 0.,
    };

    let contribution =
        |range: std::ops::Range<usize>| dot(&quote_deltas[range.clone()], &delta_q[range]);
    let n_groups = layout.group_quote_offsets.len().saturating_sub(1);
    let ir_delta_pnl_by_group: Vec<_> = (0..n_groups)
        .map(|g| contribution(layout.curve_quote_range(g)))
        .collect();
    let ir_delta_pnl = contribution(0..layout.total_curve_quotes);
    let fx_delta_pnl = contribution(layout.fx_spot_offset..layout.eq_spot_offset);
    let eq_delta_pnl = contribution(layout.eq_spot_offset..layout.ir_lgm_alpha_offset);
    let ir_vol_vega_pnl = contribution(layout.ir_lgm_alpha_offset..layout.fx_vol_offset);
    let fx_vol_vega_pnl = contribution(layout.fx_vol_offset..layout.eq_vol_offset);
    let eq_vol_vega_pnl = contribution(layout.eq_vol_offset..layout.correlation_offset);
    let vol_vega_pnl = contribution(layout.ir_lgm_alpha_offset..layout.correlation_offset);
    let corr_pnl = contribution(layout.correlation_offset..n);

    let taylor = quadratic_taylor_kernel(
        quote_deltas,
        delta_q,
        |i, j| quote_hessian[(i, j)],
        |i, j| {
            let id = factor_block_id(layout, i);
            let block = if id == factor_block_id(layout, j) {
                id
            } else {
                5
            };
            Some(block)
        },
    );
    let block_gammas = taylor.blocks;
    let cross_asset_gamma_pnl = block_gammas[5];
    let first_order_delta_pnl = taylor.delta;
    let pure_gamma_pnl = taylor.pure;
    let cross_gamma_pnl = taylor.cross;
    let second_order_gamma_pnl = taylor.gamma;
    let taylor_explained_pnl = taylor.total;
    let taylor_explained_dirty_pnl = theta_plus(taylor_explained_pnl);
    let unexplained_pnl = clean.net(row, &[(-1., base)], -taylor_explained_pnl);
    let unexplained_dirty_pnl = match (aged_base, aged_target) {
        (Some(b), Some(t)) => t.net(row, &[(-1., b)], -taylor_explained_pnl),
        _ => unexplained_pnl,
    };
    let explained_ratio = if full_reval_clean_pnl.abs() > 1e-15 {
        Some(taylor_explained_pnl / full_reval_clean_pnl)
    } else {
        None
    };

    if ![
        realized_cashflows,
        theta_and_rolldown_pnl,
        full_reval_clean_pnl,
        full_reval_dirty_pnl,
        time_market_cross_pnl,
        taylor_explained_pnl,
        taylor_explained_dirty_pnl,
        unexplained_pnl,
        unexplained_dirty_pnl,
        first_order_delta_pnl,
        pure_gamma_pnl,
        cross_gamma_pnl,
        second_order_gamma_pnl,
        ir_delta_pnl,
        fx_delta_pnl,
        eq_delta_pnl,
        vol_vega_pnl,
        ir_vol_vega_pnl,
        fx_vol_vega_pnl,
        eq_vol_vega_pnl,
        corr_pnl,
    ]
    .into_iter()
    .chain(ir_delta_pnl_by_group.iter().copied())
    .chain(block_gammas)
    .chain(explained_ratio)
    .all(f64::is_finite)
    {
        return Err(PnlExplainError::NonFiniteValue("P&L attribution result"));
    }

    Ok(PnlExplainAttribution {
        base_npv,
        target_clean_npv,
        aged_base_npv,
        aged_target_npv,
        realized_cashflows,
        full_reval_clean_pnl,
        theta_and_rolldown_pnl,
        full_reval_dirty_pnl,
        time_market_cross_pnl,
        first_order_delta_pnl,
        ir_delta_pnl,
        ir_delta_pnl_by_group,
        fx_delta_pnl,
        eq_delta_pnl,
        vol_vega_pnl,
        ir_vol_vega_pnl,
        fx_vol_vega_pnl,
        eq_vol_vega_pnl,
        corr_pnl,
        second_order_gamma_pnl,
        pure_gamma_pnl,
        cross_gamma_pnl,
        ir_gamma_pnl: block_gammas[0],
        fx_gamma_pnl: block_gammas[1],
        eq_gamma_pnl: block_gammas[2],
        vol_gamma_pnl: block_gammas[3],
        corr_gamma_pnl: block_gammas[4],
        cross_asset_gamma_pnl,
        taylor_explained_pnl,
        taylor_explained_dirty_pnl,
        unexplained_pnl,
        unexplained_dirty_pnl,
        explained_ratio,
    })
}

/// Full-revaluation vs second-order Taylor P&L Explain engine integrating directly with
/// [`MultiCurvePortfolioDag`] and [`MultiCurveMarketSnapshot`].
#[derive(Clone, Copy, Debug, Default)]
pub struct PnlExplainEngine;

impl PnlExplainEngine {
    pub fn new() -> Self {
        Self
    }

    /// Execute a clean market-only P&L explain $(t_0, m_0) \to (t_0, m_1)$ with per-trade breakdown.
    pub fn explain_clean(
        &self,
        dag: &mut MultiCurvePortfolioDag,
        trades: &[MultiCurveTrade],
        base_snapshot: &MultiCurveMarketSnapshot,
        target_snapshot: &MultiCurveMarketSnapshot,
    ) -> Result<PnlExplainReport, PnlExplainError> {
        self.explain(
            dag,
            &PnlExplainRequest::clean(trades, base_snapshot, target_snapshot),
        )
    }

    /// Reprice an explicit same-day stress against the base book.
    ///
    /// A change to calibration terms or LGM reversions is allowed only
    /// with all quote values, curve group names and reference dates fixed.
    /// In that case the full mark change is unexplained by quote risk.
    /// If any quote moves, the same checks as [`Self::explain_clean`] apply.
    pub fn explain_stress(
        &self,
        dag: &mut MultiCurvePortfolioDag,
        trades: &[MultiCurveTrade],
        base_snapshot: &MultiCurveMarketSnapshot,
        target_snapshot: &MultiCurveMarketSnapshot,
    ) -> Result<PnlExplainReport, PnlExplainError> {
        Self::attribute(
            dag,
            &PnlExplainRequest::clean(trades, base_snapshot, target_snapshot),
            true,
        )
    }

    /// Execute full-reval vs second-order Taylor P&L explain (clean, theta/roll-down, and
    /// optional dirty full-reval) across the portfolio and optionally every individual trade.
    pub fn explain(
        &self,
        dag: &mut MultiCurvePortfolioDag,
        request: &PnlExplainRequest<'_>,
    ) -> Result<PnlExplainReport, PnlExplainError> {
        Self::attribute(dag, request, false)
    }

    fn attribute(
        dag: &mut MultiCurvePortfolioDag,
        request: &PnlExplainRequest<'_>,
        allow_fixed_quote_stress: bool,
    ) -> Result<PnlExplainReport, PnlExplainError> {
        let base_layout = request.base_snapshot.risk_factor_layout();
        let target_layout = request.target_snapshot.risk_factor_layout();
        if base_layout != target_layout {
            return Err(PnlExplainError::LayoutMismatch(
                "base_snapshot and target_snapshot have incompatible risk factor layouts".into(),
            ));
        }
        if request.base_snapshot.ref_date != request.target_snapshot.ref_date {
            return Err(PnlExplainError::InvalidRequest(
                "target_snapshot.ref_date must equal base_snapshot.ref_date for clean P&L; pass aged_base_snapshot / aged_target_snapshot for time passage".into(),
            ));
        }
        let q0 = snapshot_factor_vector(request.base_snapshot);
        let q1 = snapshot_factor_vector(request.target_snapshot);
        let fixed_quote_stress = allow_fixed_quote_stress
            && q0 == q1
            && request
                .base_snapshot
                .same_curve_groups(request.target_snapshot);
        if !fixed_quote_stress
            && !request
                .base_snapshot
                .same_quote_definitions(request.target_snapshot)
        {
            return Err(PnlExplainError::LayoutMismatch(
                "clean P&L requires matching curve groups and ordered instruments".into(),
            ));
        }
        if !fixed_quote_stress
            && request.base_snapshot.ir_lgm_reversions != request.target_snapshot.ir_lgm_reversions
        {
            return Err(PnlExplainError::InvalidRequest(
                "LGM reversions must be fixed for clean P&L because they have no quote sensitivities".into(),
            ));
        }
        if let Some(aged_base) = request.aged_base_snapshot
            && aged_base.ref_date < request.base_snapshot.ref_date
        {
            return Err(PnlExplainError::InvalidRequest(
                "aged_base_snapshot.ref_date must not precede base_snapshot.ref_date".into(),
            ));
        }
        if let Some(aged_target) = request.aged_target_snapshot
            && aged_target.ref_date < request.base_snapshot.ref_date
        {
            return Err(PnlExplainError::InvalidRequest(
                "aged_target_snapshot.ref_date must not precede base_snapshot.ref_date".into(),
            ));
        }
        if let (Some(aged_base), Some(aged_target)) =
            (request.aged_base_snapshot, request.aged_target_snapshot)
            && aged_base.ref_date != aged_target.ref_date
        {
            return Err(PnlExplainError::InvalidRequest(
                "aged_base_snapshot.ref_date and aged_target_snapshot.ref_date must match".into(),
            ));
        }
        let mut seen_ids = BTreeSet::new();
        for trade in request.trades {
            if !seen_ids.insert(trade.id()) {
                return Err(MultiCurvePortfolioError::DuplicateTradeId(trade.id()).into());
            }
        }
        if let Some(aged_trades) = request.aged_trades
            && (aged_trades.len() != request.trades.len()
                || aged_trades
                    .iter()
                    .zip(request.trades.iter())
                    .any(|(a, b)| a.id() != b.id()))
        {
            return Err(PnlExplainError::InvalidRequest(
                "aged_trades must have the same length and trade IDs in the same order as trades"
                    .into(),
            ));
        }
        if request
            .realized_cashflows_by_trade
            .values()
            .any(|v| !v.is_finite())
        {
            return Err(PnlExplainError::NonFiniteValue(
                "realized_cashflows_by_trade",
            ));
        }

        let delta_q: Vec<f64> = q1.iter().zip(q0.iter()).map(|(&a, &b)| a - b).collect();
        if delta_q.iter().any(|x| !x.is_finite()) {
            return Err(PnlExplainError::NonFiniteValue("factor_shifts"));
        }

        // Value the whole book once so a failed base leaves no partial marks.
        let base = dag.evaluate_with_quote_hessian(request.trades, request.base_snapshot)?;
        let mut trade_base_data = Vec::new();
        if request.include_trade_breakdown {
            trade_base_data.reserve(request.trades.len());
            for trade in request.trades {
                let id = trade.id();
                trade_base_data.push((id, dag.cached_quote_risk(id, &base.layout)?));
            }
        }

        let base_marks = BookMarks::from_cache(dag, request.trades, base.total_npv)?;
        let clean = BookMarks::evaluate(dag, request.trades, request.target_snapshot)?;
        let trades_t1 = request.aged_trades.unwrap_or(request.trades);
        let mut aged = |market| BookMarks::evaluate(dag, trades_t1, market);
        let aged_base = request.aged_base_snapshot.map(&mut aged).transpose()?;
        let aged_target = request.aged_target_snapshot.map(aged).transpose()?;
        let mut receipts = OrderedSum::default();
        let values = request
            .trades
            .iter()
            .map(|t| {
                let amount = request
                    .realized_cashflows_by_trade
                    .get(&t.id())
                    .copied()
                    .unwrap_or(0.);
                receipts.add(amount);
                amount
            })
            .collect();
        let cash = BookMarks {
            total: receipts.value(),
            values,
        };
        let marks = PnlMarks {
            base: &base_marks,
            clean: &clean,
            aged_base: aged_base.as_ref(),
            aged_target: aged_target.as_ref(),
            cash: &cash,
        };
        let portfolio = build_attribution(
            &base_layout,
            &marks,
            None,
            &base.quote_deltas,
            &base.quote_hessian,
            &delta_q,
        )?;
        let mut trade_rows = Vec::with_capacity(trade_base_data.len());
        for (i, (trade_id, (_, deltas, hess))) in trade_base_data.into_iter().enumerate() {
            let attribution =
                build_attribution(&base_layout, &marks, Some(i), &deltas, &hess, &delta_q)?;
            trade_rows.push(TradePnlExplainRow {
                trade_id,
                attribution,
            });
        }

        Ok(PnlExplainReport {
            layout: base_layout,
            factor_shifts: delta_q,
            portfolio,
            trades: trade_rows,
        })
    }

    /// Evaluate historical second-order Taylor P&Ls across a series of factor-shift vectors
    /// $\Delta q^{(s)}$ (`orea/engine/historicalsensipnlcalculator.hpp`).
    pub fn evaluate_historical_taylor_pnls(
        &self,
        base_summary: &MultiCurvePortfolioHessianSummary,
        factor_shift_scenarios: &[Vec<f64>],
    ) -> Result<Vec<HistoricalTaylorPnlPoint>, PnlExplainError> {
        let n = base_summary.layout.total_factors;
        if base_summary.quote_deltas.len() != n
            || base_summary.quote_hessian.nrows() != n
            || base_summary.quote_hessian.ncols() != n
        {
            return Err(PnlExplainError::LayoutMismatch(
                "base_summary sensitivities do not match layout.total_factors".into(),
            ));
        }

        if base_summary
            .quote_deltas
            .iter()
            .chain(base_summary.quote_hessian.iter())
            .any(|x| !x.is_finite())
        {
            return Err(PnlExplainError::NonFiniteValue(
                "historical Taylor sensitivities",
            ));
        }
        let mut out = Vec::with_capacity(factor_shift_scenarios.len());
        for (s_idx, dq) in factor_shift_scenarios.iter().enumerate() {
            if dq.len() != n {
                return Err(PnlExplainError::LayoutMismatch(format!(
                    "scenario {s_idx} has length {}, expected {n}",
                    dq.len()
                )));
            }
            if dq.iter().any(|x| !x.is_finite()) {
                return Err(PnlExplainError::NonFiniteValue("scenario factor shifts"));
            }
            let t = quadratic_taylor_kernel(
                &base_summary.quote_deltas,
                dq,
                |i, j| base_summary.quote_hessian[(i, j)],
                |_, _| None,
            );
            if ![t.delta, t.pure, t.cross, t.gamma, t.total]
                .into_iter()
                .all(f64::is_finite)
            {
                return Err(PnlExplainError::NonFiniteValue("historical Taylor P&L"));
            }
            out.push(HistoricalTaylorPnlPoint {
                first_order_delta_pnl: t.delta,
                pure_gamma_pnl: t.pure,
                cross_gamma_pnl: t.cross,
                second_order_gamma_pnl: t.gamma,
                total_taylor_pnl: t.total,
            });
        }
        Ok(out)
    }
}
