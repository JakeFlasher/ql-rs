#![forbid(unsafe_code)]

//! Pure immutable Chinese convertible-bond numerical engine.
//!
//! The implementation is deliberately layered: validated terms are resolved
//! into one event book, and every model consumes that resolved representation.
//! Callers use `spec -> validate -> resolve -> price` and receive typed numerical
//! capabilities/errors for unsupported clauses.

/// Wire schema identifier for the first public CB contract representation.
pub const CB_SCHEMA_VERSION: &str = "cb-schema/v1";

/// Stable pure-engine entry points:
/// `ConvertibleBondSpec::validate`, `resolve_contract`,
/// `price_tf_lattice`, `price_afv_pde`, `try_price_cb`, `price_cb_batch`,
/// `CbCalibrator`, and `ForwardRateCurve`.
pub use ql_time::Date;

pub mod afv;
pub mod analytics;
pub mod calendar;
pub mod calibration;
pub mod cashflows;
pub mod conformance;
pub mod contract;
pub mod diagnostics;
pub mod errors;
pub mod events;
pub mod governance;
pub mod hybrid_amc;
pub mod lattice;
pub mod lsmc;
pub mod market;
pub mod pide;
pub mod resolve;
pub mod risk;
pub mod state;
pub mod structural;

pub use afv::*;
pub use analytics::*;
pub use calendar::*;
pub use calibration::*;
pub use cashflows::*;
pub use conformance::*;
pub use contract::*;
pub use diagnostics::*;
pub use errors::*;
pub use events::*;
pub use governance::*;
pub use hybrid_amc::{
    HwGaussianStep, HwHazardCbModel, HybridCb3DEval, HybridCb3DJetOrder3, HybridCb3DValueGradient,
    HybridCb3DValueGradientHessian, HybridCbChebyshevSlice, HybridCbChebyshevSlice3D,
    HybridCbChebyshevSurface, HybridCbCoefficientResponsePatch, HybridCbConditionalState,
    HybridCbCreditPoint, HybridCbEvaluatorValue, HybridCbEventSide, HybridCbGradientBranch,
    HybridCbHorizonRequest, HybridCbHorizonSlice, HybridCbJointCounterparty, HybridCbJointEquity,
    HybridCbJointIssuer, HybridCbJointPathWithCreditStates, HybridCbJointPathWithTangents,
    HybridCbJointPoint, HybridCbJointSampler, HybridCbPathPoint, HybridCbPathTangents,
    HybridCbRiskDirection, HybridCbSurfaceDiagnostics, HybridCbSurfaceEval, HybridCbSurfaceRequest,
    HybridCbSurfaceValueGradientEval, ParameterResponseSource, PreparedHybridCbModel,
    calibration_forward, default_jump_compensator, factor_psd_covariance,
    fit_hybrid_cb_chebyshev_slice, fit_hybrid_cb_chebyshev_slice_3d,
    fit_hybrid_cb_chebyshev_surface, hw_b_kernel, hw_c_kernel, hw_d_kernel, hw_discount_shift,
    hw_e_kernel, hw_gaussian_step, interpolate_slv_leverage, prepare_hybrid_cb_model,
    price_hybrid_amc_cb, price_hybrid_amc_cb_conditioned, price_lsmc_cb_with_slv,
};
pub use lattice::*;
pub use lsmc::*;
pub use market::*;
pub use pide::*;
// Shared checked risk primitives for portfolio adapters without another dependency edge.
pub use ql_xva::{
    ChebyshevJet3D, ChebyshevJet3DOrder3, CheckedSensitivityImModel, SensitivityImFactor,
    SensitivityImScalar, SensitivityImStatus,
};
pub use resolve::*;
pub use risk::*;
pub use state::*;
pub use structural::*;
