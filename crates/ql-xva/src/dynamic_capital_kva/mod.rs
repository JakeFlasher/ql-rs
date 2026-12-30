//! Dynamic Pathwise Basel III / Endgame Capital-Integrated XVA Engine.
//!
//! Combines:
//! 1. **Dynamic Pathwise CRE52 `SA-CCR`** along multi-currency `CrossAssetModel` paths
//!    (`IrLgm1f`, `FxBs`, `InfDk`/`InfJy`, `CrLgm1f`) with MPoR-CSA collateral,
//!    $C^2$-smoothed margined/unmargined replacement cost, state-dependent option
//!    supervisory deltas from forward rates/FX, FX-translated effective notionals,
//!    CRE52 3-maturity-bucket IR quadratic aggregation + FX/Credit hedging sets, and
//!    the CRE52.23 exponential PFE multiplier.
//! 2. **Zero-Nested-MC Pathwise MAR50 `SA-CVA` & `BA-CVA`** via a standardized
//!    Hermite/Chebyshev **Differential Ridge Surrogate** (Huge–Savine 2020) trained on
//!    pathwise remaining unilateral CVA realizations $Y_{m,p}$ and exact pathwise
//!    state gradients $Z_{m,p} = \nabla_{X_{t_m}} Y_{m,p}$, mapped through the
//!    state-to-factor Jacobian net of dynamic CVA CDS/IRS/FX hedges.
//! 3. **Basel Endgame 72.5% Output-Floor (`RBC20.11`) + `LEV30` Leverage Ratio &
//!    Albanese–Crépey (2017) Fungible-Reserve `KVA` Backward Recursion** with coupled
//!    `FCA` reserve deduction `(E - C - CVA_t - KVA_t)_+`.
//! 4. **Generic `<T: Real>` Valuation, 1-Pass Pykhtin–Rosen Euler Trade Attribution,
//!    and 8-Lane `ArenaTape<F64x8>` Prefix-Checkpointed SIMD AAD** supporting both
//!    `FrozenSurrogate` and exact Cholesky `FullRegressionVjp` normal-equation adjoints
//!    plus [`crate::cg_xva_checkpoint::CgXvaParPullback`] par-quote projection.

mod pipeline;
mod regulatory;
pub mod simd_aad_and_allocation;
mod surrogate;
mod trade_grads;

pub use pipeline::try_evaluate_dynamic_capital_kva;
pub(crate) use pipeline::*;
pub(crate) use regulatory::*;
pub use regulatory::{
    build_t0_ba_cva_spec, build_t0_sa_ccr_netting_set,
    build_t0_sa_ccr_netting_set_with_bermudan_marks,
};
pub use simd_aad_and_allocation::*;
pub use surrogate::try_fit_differential_cva_surrogate;
pub(crate) use surrogate::*;
pub(crate) use trade_grads::*;

use crate::basel_endgame::{BaselEndgameError, BaselEndgameSpec};
use crate::cam_amc_cube::{
    BermudanSettlement, CamAmcBasisKind, CamAmcCubeError, cholesky_with_ridge_ladder,
    dense_cholesky_solve, dense_cholesky_solve_f64_lower, eval_poly_1d, generate_multi_indices,
    nearest_time_index, standardized_feature_moments,
};
use crate::cg_xva_checkpoint::CgXvaParPullback;
use crate::cg_xva_csa_wwr_predeal::{
    CgXvaCsaGradients, CgXvaCsaSpec, CgXvaKvaSpec, CgXvaKvaTradeAddonSpec, CgXvaWwrSpec,
    DefaultIncrements, ExposurePathState, MtaRules, build_addon_schedule_from_specs,
    build_csa_balances, build_exposure_state, compute_cr_v_dom, csa_partials, eval_unpaid_cf,
};
use crate::cg_xva_extensions::{
    CgXvaExtendedGradientBundle, CgXvaMarketExtensions, CgXvaParSwaptionVegaReport,
    TradeEvalPrecomp, build_curves_and_cam_ext,
};
use crate::cg_xva_sensi::{
    CashflowWindow, CgSimulationGrid, CgXvaConfig, CgXvaEngine, CgXvaMarketInputs, CgXvaTradeSpec,
    CgXvaZeroCurveSpec, FittedBermudanPolicy, MvaDimMode, Q_99, build_sim_grid,
    eval_conditional_regression_dim_weighted_generic, eval_frozen_policy_on_states,
    eval_trade_at_ext, eval_trade_cashflows_in_interval_ext,
    eval_vanilla_swap_cashflows_in_interval, fit_single_bermudan_policy, gaussian_dim, path_mean,
    primal_market, time_tol, validate_cg_inputs_ext,
};
use crate::cg_xva_simd_aad::CgXvaSimdAadDiagnostics;
use crate::cube::path_buffer;
use crate::sa_cva::{
    PreparedSaCvaV16, SA_CVA_HEDGE_DISALLOWANCE_R_V16, SaCvaComponentV16, SaCvaErrorV16,
    SaCvaFactorV16, SaCvaHedgeKindV16, SaCvaHedgeRecognitionV16, SaCvaHedgeV16, SaCvaInputV16,
    SaCvaQualityV16, SaCvaRiskClassV16, SaCvaRiskTypeV16, SaCvaSpecV16, SaCvaTenorV16,
    SaCvaUnitV16, SaCvaWorkspaceV16, phi1_decay_v16, prepare_sa_cva_v16, try_evaluate_sa_cva_v16,
};
use crate::saccr::{
    BaCvaCounterpartySpecWithHedgeRw, BaCvaPortfolioSpecWithHedgeRw, BaCvaSingleNameHedgeWithRw,
    SaCcrAssetClass, SaCcrEadError, SaCcrNettingSet, SaCcrOptionSpec, SaCcrReport, SaCcrTrade,
};
use ql_ad::{Real, TapeScope};
use ql_curves::{YieldTermStructure, ZeroCurve};
use ql_models::{CrossAssetError, CrossAssetModel};
use thiserror::Error;

pub(crate) const MAR50_IR_TENORS: [(SaCvaTenorV16, f64); 5] = [
    (SaCvaTenorV16::Y1, 1.0),
    (SaCvaTenorV16::Y2, 2.0),
    (SaCvaTenorV16::Y5, 5.0),
    (SaCvaTenorV16::Y10, 10.0),
    (SaCvaTenorV16::Y30, 30.0),
];

pub(crate) const MAR50_CR_TENORS: [(SaCvaTenorV16, f64); 5] = [
    (SaCvaTenorV16::M6, 0.5),
    (SaCvaTenorV16::Y1, 1.0),
    (SaCvaTenorV16::Y3, 3.0),
    (SaCvaTenorV16::Y5, 5.0),
    (SaCvaTenorV16::Y10, 10.0),
];

const SA_CVA_LIQUID_CCYS: [&str; 7] = ["USD", "EUR", "GBP", "AUD", "CAD", "SEK", "JPY"];
const MAX_SURROGATE_DEGREE: usize = 6;

// ===========================================================================
// 1. Error Type & Public Configuration / Report Types
// ===========================================================================

/// Errors returned by the dynamic pathwise Basel III / Endgame capital-integrated XVA engine.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum DynamicCapitalKvaError {
    #[error(transparent)]
    CamAmc(#[from] CamAmcCubeError),
    #[error(transparent)]
    Cube(#[from] crate::cube::CubeError),
    #[error(transparent)]
    CrossAsset(#[from] CrossAssetError),
    #[error(transparent)]
    SaCva(#[from] SaCvaErrorV16),
    #[error(transparent)]
    SaCcr(#[from] SaCcrEadError),
    #[error(transparent)]
    BaselEndgame(#[from] BaselEndgameError),
    #[error("invalid dynamic capital KVA configuration: {0}")]
    InvalidConfig(String),
    #[error("invalid dynamic capital KVA input: {0}")]
    InvalidInput(String),
    #[error("non-finite value encountered in {0}")]
    NonFinite(String),
    #[error("singular differential surrogate regression system: {0}")]
    SingularSurrogate(String),
}

pub(crate) type DynResult<T> = Result<T, DynamicCapitalKvaError>;

// A surviving path's continuation is quoted at the current date. Only
// a zero joint survival has no conditional value. The reciprocal itself
// can exceed the floating-point range even for a finite conditional cashflow.
fn conditional_amount<T: Real>(num: T, joint: T) -> impl Fn(T) -> T {
    let factor = (joint.val() >= 1e-60 && num.val().abs() <= 1e60).then(|| num / joint);
    move |x| match factor {
        Some(scale) => scale * x,
        None if joint.val() > 0. => ql_math::scaled_math::mul_ratio(x, num, joint),
        None => T::zero(),
    }
}

/// Smoothing strategy for piecewise-linear regulatory kinks (`RC`, `PFE` multiplier,
/// output floor, leverage ratio, and fungible-reserve capital-at-risk).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum SmoothClampMode {
    /// Exact piecewise-linear `max`/`min`/`abs` (bit-exact $t=0$ regulatory snapshot parity).
    #[default]
    Exact,
    /// Absolute-width $C^2$ (actually $C^3$) compact-support quintic smooth clamp with
    /// half-width `eps > 0` (exact outside `[-eps, eps]`).
    SmoothC2 { eps: f64 },
    /// Scale-invariant, degree-1 positively homogeneous $C^2$ quintic smooth max on
    /// non-negative pairs `(a, b)` with band `s = rel_eps * (a + b)`, preserving exact
    /// Euler homogeneity $\sum_i x_i \partial_i f = f$ even inside the smoothing band.
    HomogeneousSmoothC2 { rel_eps: f64 },
}

/// Pathwise SA-CCR EAD evaluation mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DynamicSaCcrMode {
    /// Full dynamic pathwise Basel CRE52 SA-CCR (margined/unmargined RC, state-dependent
    /// option supervisory deltas, FX-translated effective notionals, 3-maturity-bucket IR
    /// quadratic aggregation, FX/Credit hedging sets, and CRE52.23 PFE multiplier).
    #[default]
    PathwiseCre52,
    /// Legacy static-addon SA-CCR schedule matching [`crate::cg_xva_csa_wwr_predeal::try_evaluate_cg_xva_enhanced`].
    StaticAddonLegacy,
}

/// Regulatory CVA capital methodology used inside $\mathrm{RWA}_{\mathrm{SA}}$ and $\mathrm{RWA}_{\mathrm{model}}$.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DynamicCvaCapitalMethod {
    /// Zero-nested-MC pathwise Basel MAR50 `SA-CVA` driven by the Differential CVA Surrogate.
    #[default]
    SaCva,
    /// Pathwise Basel MAR50 `BA-CVA` driven by pathwise SA-CCR EAD and single-name CDS hedges.
    BaCva,
    /// Legacy static CVA risk-weight multiplier on EAD (`RWA_CVA = cva_static_rw * EAD`) for
    /// exact reduction parity with [`crate::cg_xva_csa_wwr_predeal::try_evaluate_cg_xva_enhanced`].
    StaticRiskWeightOnEad,
}

/// Internal-model RWA specification paired against the 72.5% standardized output floor (`RBC20.11`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum DynamicInternalModelRwaSpec<T: Real = f64> {
    /// No internal model relief: $\mathrm{RWA}_{\mathrm{model}} = \mathrm{RWA}_{\mathrm{SA}}$.
    #[default]
    StandardizedOnly,
    /// Explicit internal-model CCR risk weight and CVA RWA scale factor:
    /// $\mathrm{RWA}_{\mathrm{model}} = \mathrm{RW}_{\mathrm{CCR}}^{\mathrm{model}} \cdot \mathrm{EAD} + s_{\mathrm{CVA}} \cdot \mathrm{RWA}_{\mathrm{CVA}}$.
    ExplicitRiskWeight { ccr_rw_model: T, cva_rwa_scale: T },
    /// CRE31.5 IRB credit risk with optional IMM EAD scaling and CVA RWA.
    /// The caller applies any applicable PD and LGD floors. Effective maturity
    /// uses remaining tenors weighted by notional, bounded to one to five years.
    IrbVasicek {
        pd: T,
        lgd: T,
        ead_imm_scale: T,
        include_cva_rwa: bool,
    },
}

/// Leverage-ratio derivative exposure measure convention (`LEV30.14`–`LEV30.30`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DynamicLeverageExposureMode {
    /// Under Basel `LEV30.14–16`, $\mathrm{EM}_{\mathrm{LR}} = \alpha (\mathrm{RC}_{\mathrm{LR}} + \mathrm{AddOn}^{\mathrm{agg}})$
    /// with PFE multiplier fixed at `1.0`. Set `recognize_cash_vm` only for eligible
    /// cash VM under LEV30.24–25. The replacement cost uses the current mark
    /// and excludes independent collateral and the MPoR unpaid cashflow gap.
    Lev30SaCcr { alpha: f64, recognize_cash_vm: bool },
    /// Direct sum $\mathrm{EM}_{\mathrm{LR}} = \mathrm{RC} + \mathrm{PFE}$.
    DirectRcPlusPfe,
}

impl Default for DynamicLeverageExposureMode {
    fn default() -> Self {
        Self::Lev30SaCcr {
            alpha: 1.4,
            recognize_cash_vm: true,
        }
    }
}

/// Configuration for the standardized Hermite/Chebyshev Differential Ridge Surrogate
/// minimizing $\frac{1}{P}\sum_p [(\Phi_{m,p}\beta_m - Y_{m,p})^2 + \lambda_{\mathrm{diff}}\|D\Phi_{m,p}\beta_m - Z_{m,p}\|_W^2] + \nu\|\beta_m\|_2^2$.
#[derive(Clone, Debug, PartialEq)]
pub struct DifferentialSurrogateConfig {
    pub basis_kind: CamAmcBasisKind,
    pub degree: usize,
    pub lambda_diff: f64,
    pub ridge_nu: f64,
    /// Optional per-state-coordinate multiplier weights in $W$. Defaults to all ones.
    pub coord_weights: Option<Vec<f64>>,
    /// When `true` (default, Huge–Savine 2020), scales $W_j = \alpha_j \sigma_{m,j}^2$ so
    /// primal and differential residuals are dimensionless and invariant to factor units.
    pub use_standardized_diff_weights: bool,
}

impl Default for DifferentialSurrogateConfig {
    fn default() -> Self {
        Self {
            basis_kind: CamAmcBasisKind::Hermite,
            degree: 2,
            lambda_diff: 1.0,
            ridge_nu: 1e-6,
            coord_weights: None,
            use_standardized_diff_weights: true,
        }
    }
}

/// Adjoint differentiation mode through the Differential CVA and KVA continuation surrogates
/// during 8-lane SIMD AAD (`ArenaTape<F64x8>`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SurrogateAdjointMode {
    /// Holds fitted surrogate weights $\beta_m$ and standardization moments $(\mu_m, \sigma_m)$
    /// fixed, differentiating only through the evaluation points $\Phi(X_{m,p}), D\Phi(X_{m,p})$.
    FrozenSurrogate,
    /// Propagates the exact Cholesky normal-equation adjoint through $\beta_m = G_m^{-1} r_m$,
    /// standardization moments $(\mu_m, \sigma_m)$, values $Y_{m,p}$, and differential labels $Z_{m,p}$.
    #[default]
    FullRegressionVjp,
}

/// Dynamic CVA hedge recognized under Basel MAR50 `SA-CVA` and `BA-CVA`.
#[derive(Clone, Debug, PartialEq)]
pub enum DynamicCvaHedgeSpec<T: Real = f64> {
    /// Dynamic single-name counterparty CDS neutralizing a fraction `ratio` $\in [0, 1]$ of
    /// pathwise counterparty credit-spread CVA sensitivities (with MAR50 $R = 0.01$ disallowance).
    SingleNameCdsDeltaRatio {
        ratio: T,
        ba_cva_hedge_correlation: f64,
    },
    /// Fixed-notional single-name counterparty CDS hedge with maturity decay.
    SingleNameCdsFixed {
        notional: T,
        maturity: f64,
        recovery_rate: f64,
        tenor: SaCvaTenorV16,
        reference_rw: T,
        ba_cva_hedge_correlation: f64,
    },
    /// Dynamic interest-rate swap hedge neutralizing fraction `ratio` of currency `ccy_idx`
    /// IR CVA sensitivities (`SaCvaHedgeKind::MarketRisk`).
    InterestRateDeltaRatio { ccy_idx: usize, ratio: T },
    /// Dynamic FX forward hedge neutralizing fraction `ratio` of foreign currency
    /// `foreign_ccy_idx` FX CVA sensitivity (`SaCvaHedgeKind::MarketRisk`).
    FxDeltaRatio { foreign_ccy_idx: usize, ratio: T },
}

/// Zero-coupon inflation swap (`ZCIIS`) priced on an optional Jarrow–Yildirim (`InfJy`) overlay.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicInfJyZciisTrade<T: Real = f64> {
    pub notional: T,
    pub fixed_rate: T,
    pub maturity: f64,
    pub receive_inflation: bool,
}

/// Optional Jarrow–Yildirim 2-factor inflation (`InfJyComponent`) overlay coupled to domestic
/// nominal IR `cam.ir[0]` for pathwise CPI / real-rate simulation and ZCIIS valuation.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicInfJyOverlay<T: Real = f64> {
    pub real_zero_curve: CgXvaZeroCurveSpec<T>,
    pub real_reversion: f64,
    pub real_vol: f64,
    pub base_cpi: f64,
    pub cpi_vol: f64,
    pub rho_nom_real: f64,
    pub rho_nom_cpi: f64,
    pub rho_real_cpi: f64,
    pub trades: Vec<DynamicInfJyZciisTrade<T>>,
}

/// Complete dynamic Basel III / Endgame capital & KVA specification.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicCapitalKvaSpec<T: Real = f64> {
    pub hurdle_rate: T,
    pub capital_funding_spread: T,
    pub cet1_plus_buffers_ratio: T,
    pub output_floor_ratio: T,
    pub leverage_ratio_min: T,
    pub ccr_sa_risk_weight: T,
    pub cva_sa_sector: u8,
    pub cva_sa_quality: SaCvaQualityV16,
    pub cva_ba_risk_weight: T,
    pub cva_static_risk_weight: T,
    pub sa_cva_m_cva: f64,
    pub saccr_alpha: f64,
    /// Common displacement. Shifted strike and forward must stay positive at each live option node.
    pub saccr_ir_option_shift: f64,
    pub saccr_credit_sf: f64,
    /// Signed independent cash collateral eligible under CRE52.17. Supply
    /// the net prudential amount separately from any contractual CSA amount.
    /// CRE52 uses this plus transferred net VM, or this amount alone for an
    /// unmargined set and the unmargined cap. Positive amounts are held.
    pub saccr_nica: T,
    pub saccr_mode: DynamicSaCcrMode,
    pub cva_capital_method: DynamicCvaCapitalMethod,
    pub internal_model_rwa: DynamicInternalModelRwaSpec<T>,
    pub leverage_exposure_mode: DynamicLeverageExposureMode,
    pub smooth_mode: SmoothClampMode,
    pub surrogate: DifferentialSurrogateConfig,
    /// Albanese–Crépey fungible capital-at-risk offset fraction $\gamma \in [0, 1]$:
    /// `0.0` = Green–Kenyon–Dennis zero-offset, `1.0` = full fungible reserve offset.
    pub fungible_reserve_fraction: T,
    /// Weight on conditional CVA reserve deducted from positive exposure in coupled `FCA`.
    pub fca_cva_deduction_weight: T,
    /// Weight on conditional KVA reserve deducted from positive exposure in coupled `FCA`.
    pub fca_kva_deduction_weight: T,
    pub cva_hedges: Vec<DynamicCvaHedgeSpec<T>>,
    /// Optional explicit add-ons for base trades in [`DynamicSaCcrMode::StaticAddonLegacy`].
    /// The Jarrow–Yildirim overlay appends its own inflation add-ons.
    pub legacy_trade_addons: Vec<CgXvaKvaTradeAddonSpec>,
}

impl<T: Real> DynamicCapitalKvaSpec<T> {
    /// Basel III Endgame default configuration (72.5% output floor, 10.5% CET1+CCoB+buffers,
    /// 3% leverage ratio minimum, CRE52 SA-CCR, Differential-Surrogate MAR50 SA-CVA,
    /// IG Financial counterparty).
    pub fn basel_endgame_default(hurdle_rate: T) -> Self {
        Self {
            hurdle_rate,
            capital_funding_spread: T::zero(),
            cet1_plus_buffers_ratio: T::from_f64(0.105),
            output_floor_ratio: T::from_f64(0.725),
            leverage_ratio_min: T::from_f64(0.03),
            ccr_sa_risk_weight: T::from_f64(0.50),
            cva_sa_sector: 3,
            cva_sa_quality: SaCvaQualityV16::InvestmentGrade,
            cva_ba_risk_weight: T::from_f64(0.05),
            cva_static_risk_weight: T::zero(),
            sa_cva_m_cva: 1.0,
            saccr_alpha: 1.4,
            saccr_ir_option_shift: 0.03,
            saccr_credit_sf: 0.0054,
            saccr_nica: T::zero(),
            saccr_mode: DynamicSaCcrMode::PathwiseCre52,
            cva_capital_method: DynamicCvaCapitalMethod::SaCva,
            internal_model_rwa: DynamicInternalModelRwaSpec::StandardizedOnly,
            leverage_exposure_mode: DynamicLeverageExposureMode::default(),
            smooth_mode: SmoothClampMode::Exact,
            surrogate: DifferentialSurrogateConfig::default(),
            fungible_reserve_fraction: T::zero(),
            fca_cva_deduction_weight: T::zero(),
            fca_kva_deduction_weight: T::zero(),
            cva_hedges: Vec::new(),
            legacy_trade_addons: Vec::new(),
        }
    }

    /// Exact static-addon / zero-offset reduction matching [`CgXvaKvaSpec`] in
    /// [`crate::cg_xva_csa_wwr_predeal::try_evaluate_cg_xva_enhanced`].
    pub fn from_legacy_kva_spec(kva: &CgXvaKvaSpec<T>) -> Self {
        Self {
            hurdle_rate: kva.hurdle_rate,
            capital_funding_spread: kva.capital_funding_spread,
            cet1_plus_buffers_ratio: kva.capital_ratio,
            output_floor_ratio: T::from_f64(0.725),
            leverage_ratio_min: T::zero(),
            ccr_sa_risk_weight: kva.ccr_risk_weight,
            cva_sa_sector: 3,
            cva_sa_quality: SaCvaQualityV16::InvestmentGrade,
            cva_ba_risk_weight: T::from_f64(0.05),
            cva_static_risk_weight: kva.cva_risk_weight,
            sa_cva_m_cva: 1.0,
            saccr_alpha: kva.alpha,
            saccr_ir_option_shift: 0.03,
            saccr_credit_sf: 0.01,
            saccr_nica: T::zero(),
            saccr_mode: DynamicSaCcrMode::StaticAddonLegacy,
            cva_capital_method: DynamicCvaCapitalMethod::StaticRiskWeightOnEad,
            internal_model_rwa: DynamicInternalModelRwaSpec::StandardizedOnly,
            leverage_exposure_mode: DynamicLeverageExposureMode::DirectRcPlusPfe,
            smooth_mode: SmoothClampMode::Exact,
            surrogate: DifferentialSurrogateConfig::default(),
            fungible_reserve_fraction: T::zero(),
            fca_cva_deduction_weight: T::zero(),
            fca_kva_deduction_weight: T::zero(),
            cva_hedges: Vec::new(),
            legacy_trade_addons: kva.trade_addons.clone(),
        }
    }

    pub fn validate(&self, n_ccy: usize, n_tr: usize) -> DynResult<()> {
        let finite_fields = [
            ("hurdle_rate", self.hurdle_rate),
            ("capital_funding_spread", self.capital_funding_spread),
            ("cet1_plus_buffers_ratio", self.cet1_plus_buffers_ratio),
            ("output_floor_ratio", self.output_floor_ratio),
            ("leverage_ratio_min", self.leverage_ratio_min),
            ("ccr_sa_risk_weight", self.ccr_sa_risk_weight),
            ("cva_ba_risk_weight", self.cva_ba_risk_weight),
            ("cva_static_risk_weight", self.cva_static_risk_weight),
            ("saccr_nica", self.saccr_nica),
            ("fungible_reserve_fraction", self.fungible_reserve_fraction),
            ("fca_cva_deduction_weight", self.fca_cva_deduction_weight),
            ("fca_kva_deduction_weight", self.fca_kva_deduction_weight),
        ];
        for (name, v) in finite_fields {
            if !v.all_lanes_finite() {
                return Err(DynamicCapitalKvaError::NonFinite(name.into()));
            }
        }
        if self.hurdle_rate.val() < 0.0
            || self.cet1_plus_buffers_ratio.val() < 0.0
            || !(0.0..=1.0).contains(&self.output_floor_ratio.val())
            || self.leverage_ratio_min.val() < 0.0
            || self.ccr_sa_risk_weight.val() < 0.0
            || self.cva_ba_risk_weight.val() < 0.0
            || self.cva_static_risk_weight.val() < 0.0
            || !(0.0..=1.0).contains(&self.fungible_reserve_fraction.val())
            || !(0.0..=1.0).contains(&self.fca_cva_deduction_weight.val())
            || !(0.0..=1.0).contains(&self.fca_kva_deduction_weight.val())
        {
            return Err(DynamicCapitalKvaError::InvalidConfig(
                "capital ratios, risk weights, or reserve weights out of valid domain".into(),
            ));
        }
        if !(1..=8).contains(&self.cva_sa_sector) {
            return Err(DynamicCapitalKvaError::InvalidConfig(
                "cva_sa_sector must lie in 1..=8".into(),
            ));
        }
        if !self.sa_cva_m_cva.is_finite()
            || self.sa_cva_m_cva < 1.0
            || !self.saccr_alpha.is_finite()
            || self.saccr_alpha < 0.0
            || !self.saccr_ir_option_shift.is_finite()
            || self.saccr_ir_option_shift < 0.0
            || !self.saccr_credit_sf.is_finite()
            || self.saccr_credit_sf < 0.0
        {
            return Err(DynamicCapitalKvaError::InvalidConfig(
                "invalid sa_cva_m_cva, saccr_alpha, option shift, or credit supervisory factor"
                    .into(),
            ));
        }
        match self.smooth_mode {
            SmoothClampMode::Exact => {}
            SmoothClampMode::SmoothC2 { eps } => {
                if !eps.is_finite() || eps <= 0.0 {
                    return Err(DynamicCapitalKvaError::InvalidConfig(
                        "SmoothC2 eps must be finite and > 0".into(),
                    ));
                }
            }
            SmoothClampMode::HomogeneousSmoothC2 { rel_eps } => {
                if !rel_eps.is_finite() || !(0.0 < rel_eps && rel_eps < 0.5) {
                    return Err(DynamicCapitalKvaError::InvalidConfig(
                        "HomogeneousSmoothC2 rel_eps must lie in (0, 0.5)".into(),
                    ));
                }
            }
        }
        if self.surrogate.degree > MAX_SURROGATE_DEGREE
            || !self.surrogate.lambda_diff.is_finite()
            || self.surrogate.lambda_diff < 0.0
            || !self.surrogate.ridge_nu.is_finite()
            || self.surrogate.ridge_nu < 0.0
        {
            return Err(DynamicCapitalKvaError::InvalidConfig(
                "invalid DifferentialSurrogateConfig degree/lambda_diff/ridge_nu".into(),
            ));
        }
        if let Some(ws) = &self.surrogate.coord_weights
            && ws.iter().any(|w| !w.is_finite() || *w < 0.0)
        {
            return Err(DynamicCapitalKvaError::InvalidConfig(
                "surrogate coord_weights must be finite and >= 0".into(),
            ));
        }
        match self.internal_model_rwa {
            DynamicInternalModelRwaSpec::StandardizedOnly => {}
            DynamicInternalModelRwaSpec::ExplicitRiskWeight {
                ccr_rw_model,
                cva_rwa_scale,
            } => {
                if !ccr_rw_model.all_lanes_finite() || !cva_rwa_scale.all_lanes_finite() {
                    return Err(DynamicCapitalKvaError::NonFinite(
                        "internal_model_rwa".into(),
                    ));
                }
                if ccr_rw_model.val() < 0.0 || cva_rwa_scale.val() < 0.0 {
                    return Err(DynamicCapitalKvaError::InvalidConfig(
                        "ExplicitRiskWeight parameters must be >= 0".into(),
                    ));
                }
            }
            DynamicInternalModelRwaSpec::IrbVasicek {
                pd,
                lgd,
                ead_imm_scale,
                ..
            } => {
                if !pd.all_lanes_finite()
                    || !lgd.all_lanes_finite()
                    || !ead_imm_scale.all_lanes_finite()
                {
                    return Err(DynamicCapitalKvaError::NonFinite("IrbVasicek".into()));
                }
                if !(0.0 < pd.val() && pd.val() < 1.0)
                    || !(0.0..=1.0).contains(&lgd.val())
                    || ead_imm_scale.val() < 0.0
                {
                    return Err(DynamicCapitalKvaError::InvalidConfig(
                        "IrbVasicek requires pd in (0,1), lgd in [0,1], ead_imm_scale >= 0".into(),
                    ));
                }
            }
        }
        if let DynamicLeverageExposureMode::Lev30SaCcr { alpha, .. } = self.leverage_exposure_mode
            && (!alpha.is_finite() || alpha < 0.0)
        {
            return Err(DynamicCapitalKvaError::InvalidConfig(
                "Lev30SaCcr alpha must be finite and >= 0".into(),
            ));
        }
        if !self.legacy_trade_addons.is_empty() && self.legacy_trade_addons.len() != n_tr {
            return Err(DynamicCapitalKvaError::InvalidConfig(
                "legacy_trade_addons length must match trades.len()".into(),
            ));
        }
        for addon in &self.legacy_trade_addons {
            addon
                .validate("legacy_trade_addons")
                .map_err(|e| DynamicCapitalKvaError::InvalidConfig(e.to_string()))?;
        }
        for h in &self.cva_hedges {
            match h {
                DynamicCvaHedgeSpec::SingleNameCdsDeltaRatio {
                    ratio,
                    ba_cva_hedge_correlation,
                } => {
                    if !ratio.all_lanes_finite() {
                        return Err(DynamicCapitalKvaError::NonFinite("cva_hedge.ratio".into()));
                    }
                    if !(0.0..=1.0).contains(&ratio.val())
                        || !ba_cva_hedge_correlation.is_finite()
                        || !(0.0..=1.0).contains(ba_cva_hedge_correlation)
                    {
                        return Err(DynamicCapitalKvaError::InvalidConfig(
                            "SingleNameCdsDeltaRatio requires ratio and correlation in [0, 1]"
                                .into(),
                        ));
                    }
                }
                DynamicCvaHedgeSpec::SingleNameCdsFixed {
                    notional,
                    maturity,
                    recovery_rate,
                    reference_rw,
                    ba_cva_hedge_correlation,
                    tenor,
                } => {
                    if !notional.all_lanes_finite() || !reference_rw.all_lanes_finite() {
                        return Err(DynamicCapitalKvaError::NonFinite(
                            "SingleNameCdsFixed".into(),
                        ));
                    }
                    if !MAR50_CR_TENORS.iter().any(|(tn, _)| tn == tenor) {
                        return Err(DynamicCapitalKvaError::InvalidConfig(format!(
                            "SingleNameCdsFixed tenor {tenor:?} must be a MAR50 credit tenor (M6, Y1, Y3, Y5, Y10)"
                        )));
                    }
                    if notional.val() < 0.0
                        || reference_rw.val() < 0.0
                        || !maturity.is_finite()
                        || *maturity <= 0.0
                        || !recovery_rate.is_finite()
                        || !(0.0..1.0).contains(recovery_rate)
                        || !ba_cva_hedge_correlation.is_finite()
                        || !(0.0..=1.0).contains(ba_cva_hedge_correlation)
                    {
                        return Err(DynamicCapitalKvaError::InvalidConfig(
                            "invalid SingleNameCdsFixed hedge parameters".into(),
                        ));
                    }
                }
                DynamicCvaHedgeSpec::InterestRateDeltaRatio { ccy_idx, ratio } => {
                    if !ratio.all_lanes_finite() {
                        return Err(DynamicCapitalKvaError::NonFinite("ir_hedge.ratio".into()));
                    }
                    if *ccy_idx >= n_ccy || !(0.0..=1.0).contains(&ratio.val()) {
                        return Err(DynamicCapitalKvaError::InvalidConfig(
                            "InterestRateDeltaRatio ccy_idx out of range or ratio not in [0, 1]"
                                .into(),
                        ));
                    }
                }
                DynamicCvaHedgeSpec::FxDeltaRatio {
                    foreign_ccy_idx,
                    ratio,
                } => {
                    if !ratio.all_lanes_finite() {
                        return Err(DynamicCapitalKvaError::NonFinite("fx_hedge.ratio".into()));
                    }
                    if *foreign_ccy_idx == 0
                        || *foreign_ccy_idx >= n_ccy
                        || !(0.0..=1.0).contains(&ratio.val())
                    {
                        return Err(DynamicCapitalKvaError::InvalidConfig(
                            "FxDeltaRatio foreign_ccy_idx out of range or ratio not in [0, 1]"
                                .into(),
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Unified options bundle for dynamic capital-integrated XVA valuation and 8-lane SIMD AAD.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicCapitalKvaOptions<T: Real = f64> {
    /// The contractual independent amount enters the collateral call before
    /// thresholds. The opening balance is settled at target. Later cash VM
    /// follows the same lag and transfer fraction as total collateral, toward
    /// the thresholded mark excluding the independent amount. Only same-sign
    /// targets and balances qualify, so a zero cash balance implies zero VM.
    /// An offsetting independent amount may reduce net cash below gross VM.
    /// Funding and closeout use actual collateral. CRE52 uses this VM and
    /// [`DynamicCapitalKvaSpec::saccr_nica`], each counted once.
    pub csa: Option<CgXvaCsaSpec<T>>,
    pub wwr: CgXvaWwrSpec,
    pub capital: DynamicCapitalKvaSpec<T>,
    pub inf_jy: Option<DynamicInfJyOverlay<T>>,
    pub compute_euler_allocation: bool,
    pub compute_correlation_sensitivities: bool,
    pub surrogate_adjoint_mode: SurrogateAdjointMode,
    /// Also compute time-zero capital and sensitivities. Disabling the
    /// snapshot permits the lightweight BA-CVA and static-weight paths.
    /// See [`DynamicCapitalKvaValuation::expected_sa_cva_profile`].
    pub record_t0_snapshot: bool,
}

impl<T: Real> DynamicCapitalKvaOptions<T> {
    pub fn new(capital: DynamicCapitalKvaSpec<T>) -> Self {
        Self {
            csa: None,
            wwr: CgXvaWwrSpec::default(),
            capital,
            inf_jy: None,
            compute_euler_allocation: false,
            compute_correlation_sensitivities: false,
            surrogate_adjoint_mode: SurrogateAdjointMode::FullRegressionVjp,
            record_t0_snapshot: true,
        }
    }

    pub fn with_csa(mut self, csa: CgXvaCsaSpec<T>) -> Self {
        self.csa = Some(csa);
        self
    }

    pub fn with_wwr(mut self, wwr: CgXvaWwrSpec) -> Self {
        self.compute_correlation_sensitivities |= wwr.is_active();
        self.wwr = wwr;
        self
    }

    pub fn with_inf_jy(mut self, overlay: DynamicInfJyOverlay<T>) -> Self {
        self.inf_jy = Some(overlay);
        self
    }

    pub fn with_euler_allocation(mut self, on: bool) -> Self {
        self.compute_euler_allocation = on;
        self
    }

    pub fn with_correlation_sensitivities(mut self, on: bool) -> Self {
        self.compute_correlation_sensitivities = on;
        self
    }

    pub fn with_surrogate_adjoint_mode(mut self, mode: SurrogateAdjointMode) -> Self {
        self.surrogate_adjoint_mode = mode;
        self
    }

    pub fn with_record_t0_snapshot(mut self, on: bool) -> Self {
        self.record_t0_snapshot = on;
        self
    }

    fn report_sa_cva(&self) -> bool {
        self.record_t0_snapshot
            || self.capital.cva_capital_method == DynamicCvaCapitalMethod::SaCva
            || self.capital.fca_cva_deduction_weight.val() > 0.
    }

    fn gap_window(&self, m: usize, times: &[f64]) -> Option<CashflowWindow> {
        let csa = self.csa.as_ref().filter(|c| c.include_mpor_cashflow_gap)?;
        let lo = m
            .checked_sub(csa.mpor_steps.max(1))
            .map_or(0., |j| times[j]);
        let window = CashflowWindow::new(lo, times[m]);
        (!window.is_empty()).then_some(if csa.mpor_steps == 0 {
            window.on_date()
        } else {
            window
        })
    }

    pub(crate) fn need_cf_date(&self) -> bool {
        self.csa
            .as_ref()
            .is_some_and(|c| c.include_mpor_cashflow_gap && c.mpor_steps == 0)
    }

    pub(crate) fn validate<M: Real>(
        &self,
        market: &CgXvaMarketInputs<M>,
        ext: &CgXvaMarketExtensions<M>,
        n_tr: usize,
    ) -> DynResult<()> {
        if let Some(csa) = &self.csa {
            let p = [
                csa.threshold_call,
                csa.threshold_post,
                csa.mta_call,
                csa.mta_post,
                csa.independent_amount,
                csa.csa_spread,
            ];
            if p.iter().any(|v| !v.all_lanes_finite()) {
                return Err(DynamicCapitalKvaError::NonFinite("CgXvaCsaSpec".into()));
            }
            if p[..4].iter().any(|v| v.val() < 0.0)
                || !csa.mta_smooth_eps.is_finite()
                || csa.mta_smooth_eps < 0.0
            {
                return Err(DynamicCapitalKvaError::InvalidConfig(
                    "invalid CgXvaCsaSpec".into(),
                ));
            }
        }
        let n_cr = ext.credit_factors.len();
        if self.wwr.cpty_cr_idx.is_some_and(|i| i >= n_cr)
            || self.wwr.own_cr_idx.is_some_and(|i| i >= n_cr)
        {
            return Err(DynamicCapitalKvaError::InvalidConfig(
                "wwr credit factor out of range".into(),
            ));
        }
        if let (Some(c), Some(o)) = (self.wwr.cpty_cr_idx, self.wwr.own_cr_idx)
            && c == o
        {
            return Err(DynamicCapitalKvaError::InvalidConfig(
                "wwr cpty_cr_idx and own_cr_idx must be distinct".into(),
            ));
        }
        if let Some(jy) = &self.inf_jy {
            if jy.real_zero_curve.pillar_times.is_empty()
                || jy.real_zero_curve.pillar_times.len() != jy.real_zero_curve.zero_rates.len()
                || jy
                    .real_zero_curve
                    .pillar_times
                    .iter()
                    .any(|t| !t.is_finite() || *t <= 0.0)
                || jy
                    .real_zero_curve
                    .pillar_times
                    .windows(2)
                    .any(|w| w[1] <= w[0])
                || jy
                    .real_zero_curve
                    .zero_rates
                    .iter()
                    .any(|r| !r.all_lanes_finite())
            {
                return Err(DynamicCapitalKvaError::InvalidConfig(
                    "invalid InfJy real_zero_curve".into(),
                ));
            }
            if !jy.real_reversion.is_finite()
                || !jy.real_vol.is_finite()
                || jy.real_vol < 0.0
                || !jy.base_cpi.is_finite()
                || jy.base_cpi <= 0.0
                || !jy.cpi_vol.is_finite()
                || jy.cpi_vol < 0.0
            {
                return Err(DynamicCapitalKvaError::InvalidConfig(
                    "invalid InfJy parameters".into(),
                ));
            }
            for tr in &jy.trades {
                if !tr.notional.all_lanes_finite()
                    || !tr.fixed_rate.all_lanes_finite()
                    || tr.notional.val() < 0.0
                    || tr.fixed_rate.val() <= -1.0
                    || !tr.maturity.is_finite()
                    || tr.maturity <= 0.0
                {
                    return Err(DynamicCapitalKvaError::InvalidConfig(
                        "invalid DynamicInfJyZciisTrade".into(),
                    ));
                }
            }
        }
        self.capital.validate(market.zero_curves.len(), n_tr)
    }
}

/// Exact $t = 0$ regulatory snapshot & Differential-Surrogate CVA sensitivity summary.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicCapitalT0Snapshot<T: Real = f64> {
    pub sa_ccr: SaCcrReport<T>,
    pub sa_cva_factors: Vec<SaCvaFactorV16>,
    pub sa_cva_cva_sensis: Vec<T>,
    pub sa_cva_hedge_sensis: Vec<T>,
    pub sa_cva_capital: T,
    pub sa_cva_rwa: T,
    pub ba_cva_capital: T,
    pub ba_cva_rwa: T,
    pub rwa_model: T,
    pub rwa_sa: T,
    pub rwa_effective: T,
    pub output_floor_binding: bool,
    pub leverage_exposure: T,
    pub k_req_rwa: T,
    pub k_req_lr: T,
    pub k_req: T,
    pub leverage_ratio_binding: bool,
    /// Includes the opening CSA target and unpaid settlement risk. Future
    /// conditional labels keep prior margins fixed while differentiating
    /// new calls, fixings, and the domestic numeraire roll.
    /// Analytical Differential-Surrogate state gradient $\nabla_{X_0} \widehat{\mathrm{CVA}}_0(X_0)$.
    pub cva_state_gradient: Vec<T>,
    /// $\partial \widehat{\mathrm{CVA}}_0 / \partial S_{\mathrm{FX}, j}(0)$ per foreign currency.
    pub cva_fx_deltas_cash_per_spot: Vec<T>,
    /// Mapped parallel IR sensitivity $\partial \widehat{\mathrm{CVA}}_0 / \partial r_c$ per currency.
    pub cva_ir_parallel_dv01_raw: Vec<T>,
    /// Unmapped LGM1F state sensitivity $\partial \widehat{\mathrm{CVA}}_0 / \partial z_c(0)$ per currency.
    pub cva_ir_lgm_state_sensi: Vec<T>,
    /// Counterparty credit spread sensitivities across MAR50 tenors `[M6, Y1, Y3, Y5, Y10]`.
    pub cva_credit_spread_sensis: Vec<T>,
    /// Parallel counterparty hazard-rate sensitivity $\mathrm{LGD}_c \sum_b s_b^{\mathrm{CS}}$.
    pub cva_hazard_parallel_sensi: T,
}

impl<T: Real> DynamicCapitalT0Snapshot<T> {
    /// Builds a matching [`BaselEndgameSpec`] at $t = 0$ for cross-checking output floor and
    /// leverage ratio parity against [`crate::basel_endgame::try_evaluate_basel_endgame`].
    pub fn to_basel_endgame_spec(
        &self,
        tier1_capital: T,
        output_floor: T,
        leverage_min: T,
    ) -> BaselEndgameSpec<T> {
        BaselEndgameSpec {
            rwa_standard: self.rwa_sa,
            rwa_model: self.rwa_model,
            tier1_capital,
            total_exposure: self.leverage_exposure,
            floor: output_floor,
            leverage_min,
            ..BaselEndgameSpec::default()
        }
    }
}

/// Single-pass Pykhtin–Rosen Euler trade attribution across all XVA components.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicCapitalTradeAllocation<T: Real = f64> {
    pub trade_index: usize,
    pub t0_mtm: T,
    pub allocated_epe: Vec<T>,
    pub allocated_ene: Vec<T>,
    pub cva: T,
    pub dva: T,
    pub fca: T,
    pub fba: T,
    pub colva: T,
    pub mva: T,
    pub kva: T,
    pub total_xva: T,
}

/// Complete dynamic capital-integrated XVA valuation report.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicCapitalKvaValuation<T: Real = f64> {
    pub exposure_times: Vec<f64>,
    pub discounted_epe: Vec<T>,
    pub discounted_ene: Vec<T>,
    pub expected_collateral: Vec<T>,
    pub dynamic_im_profile: Vec<T>,
    pub expected_ead_profile: Vec<T>,
    pub expected_rc_profile: Vec<T>,
    pub expected_pfe_profile: Vec<T>,
    pub expected_addon_profile: Vec<T>,
    /// Zero-filled when using BA-CVA or static weights without a time-zero
    /// snapshot and the CVA deduction weight is zero. Its right derivative
    /// in FCA still uses the fitted CVA reserve.
    pub expected_sa_cva_profile: Vec<T>,
    pub expected_ba_cva_profile: Vec<T>,
    pub expected_rwa_model_profile: Vec<T>,
    pub expected_rwa_sa_profile: Vec<T>,
    pub expected_rwa_effective_profile: Vec<T>,
    pub expected_em_lr_profile: Vec<T>,
    pub expected_k_req_profile: Vec<T>,
    pub expected_capital_at_risk_profile: Vec<T>,
    pub expected_kva_reserve_profile: Vec<T>,
    pub output_floor_binding_prob: Vec<f64>,
    pub leverage_ratio_binding_prob: Vec<f64>,
    pub rwa_model_binding_prob: Vec<f64>,
    pub t0_mtm: T,
    pub cva: T,
    pub dva: T,
    pub fca: T,
    pub fba: T,
    pub colva: T,
    pub mva: T,
    pub kva: T,
    pub total_xva: T,
    pub t0_snapshot: Option<DynamicCapitalT0Snapshot<T>>,
    pub trade_allocations: Vec<DynamicCapitalTradeAllocation<T>>,
}

/// Reverse-mode AAD sensitivities wrt [`DynamicCapitalKvaSpec`] scalar parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DynamicCapitalParamGradients {
    pub d_hurdle_rate: f64,
    pub d_capital_funding_spread: f64,
    pub d_cet1_plus_buffers_ratio: f64,
    pub d_output_floor_ratio: f64,
    pub d_leverage_ratio_min: f64,
    pub d_ccr_sa_risk_weight: f64,
    pub d_cva_ba_risk_weight: f64,
    pub d_cva_static_risk_weight: f64,
    pub d_fungible_reserve_fraction: f64,
    pub d_fca_cva_deduction_weight: f64,
    pub d_fca_kva_deduction_weight: f64,
    pub d_saccr_nica: f64,
}

impl DynamicCapitalParamGradients {
    pub(crate) fn all_finite(&self) -> bool {
        [
            self.d_hurdle_rate,
            self.d_capital_funding_spread,
            self.d_cet1_plus_buffers_ratio,
            self.d_output_floor_ratio,
            self.d_leverage_ratio_min,
            self.d_ccr_sa_risk_weight,
            self.d_cva_ba_risk_weight,
            self.d_cva_static_risk_weight,
            self.d_fungible_reserve_fraction,
            self.d_fca_cva_deduction_weight,
            self.d_fca_kva_deduction_weight,
            self.d_saccr_nica,
        ]
        .iter()
        .all(|x| x.is_finite())
    }
}

/// Extended reverse-mode AAD gradient bundle for dynamic capital-integrated XVA.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicCapitalGradientBundle {
    pub ext: CgXvaExtendedGradientBundle,
    pub d_correlation: Vec<Vec<f64>>,
    pub csa: CgXvaCsaGradients,
    pub capital: DynamicCapitalParamGradients,
}

/// Par-quote sensitivities pulled back via [`ql_ad::IftSystemSensitivity::vjp`].
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicCapitalParQuoteSensitivities {
    pub d_cva_d_par_quotes: Vec<f64>,
    pub d_kva_d_par_quotes: Vec<f64>,
    pub d_total_xva_d_par_quotes: Vec<f64>,
    pub d_t0_mtm_d_par_quotes: Vec<f64>,
}

/// Complete valuation, 8-lane SIMD AAD gradients (`cva`, `kva`, `total_xva`, `t0_mtm`),
/// optional par-quote & par-swaption vega pullbacks, and SIMD tape diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicCapitalSimdAadReport {
    pub valuation: DynamicCapitalKvaValuation<f64>,
    pub cva_gradients: DynamicCapitalGradientBundle,
    pub kva_gradients: DynamicCapitalGradientBundle,
    pub total_xva_gradients: DynamicCapitalGradientBundle,
    pub t0_mtm_gradients: DynamicCapitalGradientBundle,
    pub par_quote_sensitivities: Option<DynamicCapitalParQuoteSensitivities>,
    pub par_swaption_vegas: Option<CgXvaParSwaptionVegaReport>,
    pub diagnostics: CgXvaSimdAadDiagnostics,
    pub surrogate_adjoint_mode: SurrogateAdjointMode,
}

/// Output of the standalone Differential Ridge Surrogate fitter [`try_fit_differential_cva_surrogate`].
#[derive(Clone, Debug, PartialEq)]
pub struct DifferentialSurrogateResult<T: Real = f64> {
    pub means: Vec<T>,
    pub stds: Vec<T>,
    pub active: Vec<bool>,
    pub multi_indices: Vec<Vec<usize>>,
    pub beta: Vec<T>,
    pub predicted_values: Vec<T>,
    /// Row-major `[n_paths][state_dim]` analytical gradients $\nabla_X \hat{f}(X_p)$.
    pub predicted_gradients: Vec<T>,
}

impl CgXvaEngine {
    /// Evaluates the dynamic pathwise Basel III / Endgame capital-integrated XVA engine
    /// over generic `T: Real` (`f64`, `Dual<N>`, `TapeVar`).
    pub fn try_evaluate_dynamic_capital_kva<T: Real>(
        &self,
        market: &CgXvaMarketInputs<T>,
        extensions: &CgXvaMarketExtensions<T>,
        options: &DynamicCapitalKvaOptions<T>,
        trades: &[CgXvaTradeSpec],
        exposure_times: &[f64],
    ) -> DynResult<DynamicCapitalKvaValuation<T>> {
        try_evaluate_dynamic_capital_kva(
            &self.config,
            market,
            extensions,
            options,
            trades,
            exposure_times,
        )
    }

    /// Evaluates the dynamic pathwise Basel III / Endgame capital-integrated XVA engine and
    /// computes exact 8-lane `ArenaTape<F64x8>` SIMD AAD gradients for `cva`, `kva`, `total_xva`,
    /// and `t0_mtm` with optional par-quote IFT pullback.
    pub fn try_compute_dynamic_capital_kva_simd_aad(
        &self,
        market: &CgXvaMarketInputs<f64>,
        extensions: &CgXvaMarketExtensions<f64>,
        options: &DynamicCapitalKvaOptions<f64>,
        trades: &[CgXvaTradeSpec],
        exposure_times: &[f64],
        pullback: Option<CgXvaParPullback<'_>>,
    ) -> DynResult<DynamicCapitalSimdAadReport> {
        try_compute_dynamic_capital_kva_simd_aad(
            &self.config,
            market,
            extensions,
            options,
            trades,
            exposure_times,
            pullback,
        )
    }
}

// ===========================================================================
// 2. C^2 Smooth Clamp & Scale-Homogeneous Smooth-Max Primitives
// ===========================================================================

#[inline]
pub(crate) fn spos_c2_val_deriv<T: Real>(x: T, eps: f64) -> (T, T, T) {
    if eps <= 0.0 {
        return if x.val() > 0.0 {
            (x, T::one(), T::zero())
        } else {
            (T::zero(), T::zero(), T::zero())
        };
    }
    let xv = x.val();
    if xv <= -eps {
        (T::zero(), T::zero(), T::zero())
    } else if xv >= eps {
        (x, T::one(), T::zero())
    } else {
        let eps_t = T::from_f64(eps);
        let u = (x + eps_t) * T::from_f64(0.5 / eps);
        let u2 = u * u;
        let u3 = u2 * u;
        let u4 = u2 * u2;
        let val = eps_t * u4 * (T::from_f64(5.0) - T::from_f64(6.0) * u + T::from_f64(2.0) * u2);
        let d1 = u3 * (T::from_f64(10.0) - T::from_f64(15.0) * u + T::from_f64(6.0) * u2);
        let om = T::one() - u;
        let d2 = T::from_f64(15.0 / eps) * u2 * om * om;
        (val, d1, d2)
    }
}

#[inline]
pub(crate) fn spos_mode<T: Real>(x: T, mode: SmoothClampMode) -> (T, T, T) {
    match mode {
        SmoothClampMode::Exact | SmoothClampMode::HomogeneousSmoothC2 { .. } => {
            spos_c2_val_deriv(x, 0.0)
        }
        SmoothClampMode::SmoothC2 { eps } => spos_c2_val_deriv(x, eps),
    }
}

/// Smooth maximum of two potentially signed values `(a, b)` returning `(val, d_val/da, d_val/db)`.
#[inline]
pub(crate) fn smax_signed_mode<T: Real>(a: T, b: T, mode: SmoothClampMode) -> (T, T, T) {
    match mode {
        SmoothClampMode::Exact => {
            if a.val() >= b.val() {
                (a, T::one(), T::zero())
            } else {
                (b, T::zero(), T::one())
            }
        }
        SmoothClampMode::SmoothC2 { eps } => {
            let (p, g, _) = spos_c2_val_deriv(a - b, eps);
            (b + p, g, T::one() - g)
        }
        SmoothClampMode::HomogeneousSmoothC2 { rel_eps } => {
            if a.val() >= 0.0 && b.val() >= 0.0 {
                smax_nonneg_hom(a, b, rel_eps)
            } else if a.val() >= b.val() {
                (a, T::one(), T::zero())
            } else {
                (b, T::zero(), T::one())
            }
        }
    }
}

/// Scale-invariant, degree-1 positively homogeneous $C^2$ quintic smooth max on non-negative `(a, b)`.
#[inline]
pub(crate) fn smax_nonneg_hom<T: Real>(a: T, b: T, rel_eps: f64) -> (T, T, T) {
    let sum = a + b;
    if sum.val() <= 0. {
        return (T::zero(), T::zero(), T::zero());
    }
    let eta = T::from_f64(rel_eps);
    let s = eta * sum;
    let diff = a - b;
    if diff.val() <= -s.val() {
        return (b, T::zero(), T::one());
    }
    if diff.val() >= s.val() {
        return (a, T::one(), T::zero());
    }
    let u = (diff + s) / (T::from_f64(2.0) * s);
    let u2 = u * u;
    let u3 = u2 * u;
    let u4 = u2 * u2;
    let p = u4 * (T::from_f64(5.0) - T::from_f64(6.0) * u + T::from_f64(2.0) * u2);
    let dp =
        T::from_f64(2.0) * u3 * (T::from_f64(10.0) - T::from_f64(15.0) * u + T::from_f64(6.0) * u2);
    let val = b + s * p;
    let da = eta * p + (b / sum) * dp;
    let db = T::one() + eta * p - (a / sum) * dp;
    (val, da, db)
}

#[inline]
pub(crate) fn smin_unit_mode<T: Real>(x: T, mode: SmoothClampMode) -> (T, T) {
    let eps = match mode {
        SmoothClampMode::Exact => 0.0,
        SmoothClampMode::SmoothC2 { eps } => eps.min(0.05),
        SmoothClampMode::HomogeneousSmoothC2 { rel_eps } => rel_eps.min(0.05),
    };
    if eps <= 0.0 {
        if x.val() < 1.0 {
            (x, T::one())
        } else {
            (T::one(), T::zero())
        }
    } else {
        let (p, g, _) = spos_c2_val_deriv(x - T::one(), eps);
        (x - p, T::one() - g)
    }
}

#[inline]
pub(crate) fn sabs_mode<T: Real>(x: T, mode: SmoothClampMode) -> (T, T) {
    match mode {
        SmoothClampMode::Exact | SmoothClampMode::HomogeneousSmoothC2 { .. } => {
            if x.val() > 0.0 {
                (x, T::one())
            } else if x.val() < 0.0 {
                (-x, -T::one())
            } else {
                (T::zero(), T::zero())
            }
        }
        SmoothClampMode::SmoothC2 { eps } => {
            let (p1, g1, _) = spos_c2_val_deriv(x, eps);
            let (p2, g2, _) = spos_c2_val_deriv(-x, eps);
            (p1 + p2, g1 - g2)
        }
    }
}

#[inline]
pub(crate) fn ssqrt_nonneg_mode<T: Real>(q: T, mode: SmoothClampMode) -> (T, T) {
    match mode {
        SmoothClampMode::Exact | SmoothClampMode::HomogeneousSmoothC2 { .. } => {
            if q.val() > 0.0 {
                let s = q.sqrt();
                (s, T::from_f64(0.5) / s)
            } else {
                (T::zero(), T::zero())
            }
        }
        SmoothClampMode::SmoothC2 { eps } => {
            let e = eps * 1e-3;
            // At an empty bucket the shifted root is zero even when the
            // squared smoothing width rounds to zero in normalized units.
            if q.val() <= 0. && e * e == 0. {
                if e == 0. {
                    return (T::zero(), T::zero());
                }
                let slope = T::from_f64(0.5 / e);
                return (q.max_val(T::zero()) * slope, slope);
            }
            let s = (q.max_val(T::zero()) + T::from_f64(e * e)).sqrt();
            (s - T::from_f64(e), T::from_f64(0.5) / s)
        }
    }
}
