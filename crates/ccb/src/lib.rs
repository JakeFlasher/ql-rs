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

#[doc(hidden)]
pub mod __internal_test_hooks {
    use std::collections::BTreeMap;

    use crate::afv::HestonCbConfig;
    use crate::calibration::PreparedEbRollingPanel;
    use crate::errors::{CbPricingError, CcbError};
    use crate::governance::{
        ActorIdV11, ExactCertificateV11, ExactEdgeV11, ExactGameResultV11, ExactProfileV11,
        ExactRatio, ExactValueV11, ExactVerifyConfigV11, HistoryV11, InstitutionalInstant,
    };
    use crate::market::ConvertibleMarketSnapshot;
    use crate::pide::{
        AhRawAfxNumerics, DeliveryClauseConfig, DeliverySpreads, EbNameState, EbTwoNameClaim,
        EbTwoNameDeliveryPolicy, EbTwoNameJumpModel, EbTwoNamePideConfig, EbTwoNameTangentRequest,
    };
    use crate::resolve::ResolvedConvertibleBond;
    use crate::structural::EbPropertyIntervalV10;
    use crate::structural::eb_trust_margin::{EbTrustConfigV13, EbTrustNodeV13, EbTrustStateV13};

    pub type V11Values = BTreeMap<ActorIdV11, ExactValueV11>;

    pub trait V11Game {
        type State: Clone;
        fn initial(&self) -> Self::State;
        fn initial_history(&self) -> HistoryV11 {
            Vec::new()
        }
        fn len(&self) -> usize;
        fn is_empty(&self) -> bool {
            self.len() == 0
        }
        fn at(&self, n: usize) -> &InstitutionalInstant;
        fn edges(&self, n: usize) -> &[ExactEdgeV11];
        fn stages(&self, n: usize) -> usize;
        fn menu(&self, n: usize, k: usize) -> (&ActorIdV11, Vec<&str>);
        fn enter(&self, state: &Self::State, n: usize) -> Result<Self::State, CbPricingError>;
        fn action(
            &self,
            state: &Self::State,
            n: usize,
            k: usize,
            a: usize,
        ) -> Result<Self::State, CbPricingError>;
        fn finish(&self, state: &Self::State, n: usize) -> Result<Self::State, CbPricingError>;
        fn terminal(&self, state: &Self::State, n: usize) -> Result<V11Values, CbPricingError>;
        fn actors(&self) -> Vec<ActorIdV11>;
        fn validate_node(&self, _: usize) -> Result<(), CbPricingError> {
            Ok(())
        }
    }

    pub fn inst_action(message: &str) -> CbPricingError {
        crate::governance::inst_action(message)
    }

    pub fn v11_ceil(a: &ExactRatio) -> Result<u128, CbPricingError> {
        crate::governance::v11_ceil(a)
    }

    pub fn v11_gain(b: &ExactValueV11, v: &ExactValueV11) -> Result<ExactRatio, CbPricingError> {
        crate::governance::v11_gain(b, v)
    }

    pub fn v11_solve<G: V11Game>(
        game: &G,
        limits: &ExactVerifyConfigV11,
        max_menu: usize,
    ) -> Result<ExactGameResultV11, CbPricingError> {
        crate::governance::v11_solve(game, limits, max_menu)
    }

    pub fn v11_verify<G: V11Game>(
        game: &G,
        limits: &ExactVerifyConfigV11,
        max_menu: usize,
        profile: &ExactProfileV11,
    ) -> Result<ExactCertificateV11, CbPricingError> {
        crate::governance::v11_verify(game, limits, max_menu, profile)
    }

    pub fn eb10_count(p: &[EbPropertyIntervalV10]) -> Result<u64, CbPricingError> {
        crate::structural::eb10_count(p)
    }

    pub fn eb_trust_adequacy(
        c: &EbTrustConfigV13,
        s: &EbTrustStateV13,
        mark: &ExactRatio,
        at: &InstitutionalInstant,
    ) -> Result<(ExactRatio, ExactRatio, u64, u64), CbPricingError> {
        crate::structural::eb_trust_margin::adequacy(c, s, mark, at)
    }

    pub fn eb_trust_terminal(
        c: &EbTrustConfigV13,
        initial: &EbTrustStateV13,
        nodes: &[EbTrustNodeV13],
        s: &EbTrustStateV13,
        n: usize,
    ) -> Result<V11Values, CbPricingError> {
        crate::structural::eb_trust_margin::terminal_values(c, initial, nodes, s, n)
    }

    pub fn afv_add_heston_mixed_derivative(
        values: &mut [Vec<f64>],
        variance_grid: &[f64],
        spots: &[f64],
        config: &HestonCbConfig,
        dt: f64,
        dx: f64,
    ) {
        let mut scratch = vec![0.; spots.len() * 2];
        crate::afv::add_heston_mixed_derivative(
            values,
            variance_grid,
            spots,
            config,
            dt,
            dx,
            scratch.split_at_mut(spots.len()),
        );
    }

    pub fn afv_dupire_variance_at(
        total_variance: &impl Fn(f64, f64) -> Result<f64, CbPricingError>,
        t: f64,
        k: f64,
    ) -> Result<f64, CbPricingError> {
        crate::afv::dupire_variance_at(total_variance, t, k)
    }

    pub fn lsmc_halton_prime(dimension: usize) -> u32 {
        crate::lsmc::halton_prime(dimension)
    }

    pub fn lsmc_halton_normal(base_path: u64, dimension: usize, rng: &ql_math::PhiloxRng) -> f64 {
        crate::lsmc::halton_normal(base_path, dimension, rng)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eb_rolling_pledge_layout_index(
        histories: usize,
        levels: usize,
        contexts: usize,
        nodes: usize,
        r: usize,
        h: usize,
        g: usize,
        c: usize,
        state: EbNameState,
        j: usize,
    ) -> usize {
        crate::pide::eb_rolling_pledge::layout_index(
            histories,
            levels,
            contexts,
            nodes,
            r,
            h,
            g,
            c,
            state.index(),
            j,
        )
    }

    pub fn eb_rolling_pledge_layout_cells(
        histories: usize,
        levels: usize,
        contexts: usize,
        nodes: usize,
        strikes: usize,
    ) -> Option<usize> {
        crate::pide::eb_rolling_pledge::layout_cells(histories, levels, contexts, nodes, strikes)
    }

    pub fn with_pide_work<T>(
        work: &mut [u64; 2],
        limits: [u64; 2],
        max_total: u64,
        message: &'static str,
        price: impl FnOnce() -> Result<T, CbPricingError>,
    ) -> Result<T, CbPricingError> {
        crate::pide::with_pide_work(work, limits, max_total, message, price)
    }

    pub fn charge_pide_work(rollbacks: usize, transport: usize) -> Result<(), CbPricingError> {
        crate::pide::charge_pide_work(rollbacks, transport)
    }

    #[allow(clippy::type_complexity)]
    pub fn pide_raw_covariance_factor(
        cov: [[ql_ad::Dual<32>; 3]; 3],
    ) -> Result<(Vec<[ql_ad::Dual<32>; 3]>, [bool; 32]), CbPricingError> {
        crate::pide::raw_covariance_factor(cov)
    }

    #[allow(clippy::type_complexity)]
    pub fn pide_raw_moment_row(
        mu: [ql_ad::Dual<32>; 3],
        cov: [[ql_ad::Dual<32>; 3]; 3],
        dt: f64,
        n: &AhRawAfxNumerics,
    ) -> Result<(Vec<([ql_ad::Dual<32>; 3], ql_ad::Dual<32>)>, f64), CbPricingError> {
        crate::pide::raw_moment_row_nodes(mu, cov, dt, n)
    }

    pub fn pide_eval_pending_basis_bridge(
        spots: Vec<f64>,
        share: Vec<f64>,
        share_cash: Vec<f64>,
        cash: Vec<f64>,
        recovery: Vec<f64>,
        query_spot: f64,
    ) -> Result<[f64; 4], CbPricingError> {
        crate::pide::eval_pending_basis_bridge(spots, share, share_cash, cash, recovery, query_spot)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eb_price_measured_work(
        c: &ResolvedConvertibleBond,
        m: &ConvertibleMarketSnapshot,
        model: &EbTwoNameJumpModel,
        claim: EbTwoNameClaim<'_>,
        delivery: &EbTwoNameDeliveryPolicy,
        clauses: &DeliveryClauseConfig,
        spreads: DeliverySpreads,
        numerics: &EbTwoNamePideConfig,
        risk: &EbTwoNameTangentRequest<'_>,
    ) -> Result<usize, CbPricingError> {
        crate::pide::eb_price_measured(
            c,
            m,
            model,
            claim,
            delivery,
            None,
            clauses,
            spreads,
            numerics,
            risk,
            &[],
            None,
        )
        .map(|(_, work)| work)
    }

    pub fn eb_rolling_panel_objective(
        prepared: &PreparedEbRollingPanel<'_>,
        z: &[f64],
        work: &mut [usize; 2],
    ) -> Result<f64, CcbError> {
        crate::calibration::eb_rolling_panel::panel_evaluation_objective(prepared, z, work)
    }

    pub fn evaluate_eb_rolling_panel_with_work(
        prepared: &PreparedEbRollingPanel<'_>,
        physical_coordinates: &[f64],
        work: &mut [usize; 2],
    ) -> Result<crate::calibration::EbRollingPanelEvaluation, CcbError> {
        crate::calibration::eb_rolling_panel::evaluate_eb_rolling_panel_with_work(
            prepared,
            physical_coordinates,
            work,
        )
    }
}
