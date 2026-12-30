//! Single-curve forward market models on a discrete tenor.
mod adjoint;
mod alpha_form;
mod calibration;
mod coterminal;
mod covariance;
mod curve;
mod driver;
mod evolution;
mod exercise_cash;
mod factors;
mod grid;
mod mapping;
mod max_homogeneity;
mod path;
mod pathwise;
mod period;
mod periodic_fit;
mod periodic_prior;
mod profile_geometry;
mod stopping;
mod swaption;
mod terminal_evolution;

pub use adjoint::{MarketPathAdjoint, StepAdjoint};
pub use alpha_form::{
    AlphaBounds, AlphaForm, AlphaFormCalibration, AlphaFormFit, AlphaFormFitError, AlphaPolicy,
};
pub use calibration::{
    CalibrationRoot, CapletApproximation, CoterminalCalibration, CoterminalFit, CoterminalFitError,
};
pub use coterminal::{CoterminalStep, SwapRateStep};
pub use covariance::TenorCovariance;
pub use curve::TenorCurve;
pub use driver::MarketModelDriver;
pub use evolution::{ForwardDynamics, ForwardScheme, ForwardStep};
pub use exercise_cash::TenorPayment;
pub use exercise_cash::{
    ExercisePayment, ExerciseSwapCoupon, MarketExerciseCash, MarketExerciseKind,
    MarketExerciseRight, MarketExerciseSettlement, MarketExerciseSwap, MarketExerciseTerms,
};
pub use factors::factor_reduced_root;
pub(crate) use factors::{correlation_min_eigenvalue, hedge_deviation};
pub use grid::{
    BondMeasure, ForwardEvolution, SwapRateEvolution, TenorEvolution, TenorEvolutionGrid,
};
pub use max_homogeneity::{
    HomogeneityError, HomogeneityPriority, HomogeneityProjection, MaxHomogeneityCalibration,
    MaxHomogeneityFit,
};
pub use path::MarketModelPath;
pub use pathwise::{
    CouponBookRisk, CouponRisk, ForwardCoupon, ForwardCouponKind, MarketCouponBook,
};
pub use period::TenorRestriction;
pub use periodic_fit::{PeriodicCalibration, PeriodicFit, PeriodicFitError, PeriodicStop};
pub use periodic_prior::PeriodicSwaptionPrior;
pub use profile_geometry::{
    ProfileGeometry, ProfileGeometryError, ProfileSolution, closest_profile, profile_cylinder_range,
};
use ql_ad::Real;
pub use stopping::{
    MarketMcEstimate, MarketRiskEstimate, MarketStoppingDual, MarketStoppingEstimate,
    MarketStoppingPolicy, MarketStoppingRisk, MarketStoppingShock,
};
pub use swaption::FrozenSwaption;
pub use terminal_evolution::TerminalForwardScheme;
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum MarketModelError {
    #[error("inconsistent market-model dimensions")]
    Shape,
    #[error("invalid tenor, rate or numeraire index")]
    Index,
    #[error("invalid market-model input or nonpositive bond accrual")]
    Domain,
    #[error("unrepresentable market-model result")]
    Numerical,
    #[error("market-model sensitivity is undefined at this boundary")]
    UndefinedRisk,
}

// Keep the fused primal when a negative rate nearly cancels principal.
// Real::mul_add need not be fused for a differentiated scalar.
pub(crate) fn accrual_factor<T: Real>(f: T, tau: f64) -> T {
    let gross = f.val().mul_add(tau, 1.0);
    if gross.abs() < 0.5 {
        (f - f.val()) * tau + gross
    } else {
        f.mul_add(T::from_f64(tau), T::one())
    }
}

fn finite<T: Real>(v: T) -> Result<T, MarketModelError> {
    v.all_lanes_finite()
        .then_some(v)
        .ok_or(MarketModelError::Numerical)
}

fn positive<T: Real>(v: T) -> Result<T, MarketModelError> {
    (v.val() > 0.0 && v.all_lanes_finite())
        .then_some(v)
        .ok_or(MarketModelError::Numerical)
}
