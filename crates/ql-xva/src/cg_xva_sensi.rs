//! Computation-Graph XVA Valuation and Reverse-Mode AAD Sensitivity Engine
//! (`OREAnalytics` `orea/engine/xvaenginecg.hpp`).
//!
//! Evolves [`ql_models::CrossAssetStepPropagator`] over pre-generated Gaussian draws
//! (`PhiloxRng` or `QuantLibBurleySobol`) under the domestic `LGM1F` numeraire
//! $N_0(t, z_0)$, computes bilateral CVA, DVA, FCA, FBA, and dynamic MVA proxy over
//! generic `T: Real`, and computes exact reverse-mode AAD sensitivities on
//! [`ql_ad::ArenaTape`] via [`ql_ad::TapeScope::guard`].

pub(crate) use crate::cam_amc_cube::time_tol;
use crate::cam_amc_cube::{
    BermudanSettlement, CamAmcBasisKind, CamAmcBermudanSwaption, CamAmcCubeError,
    CamConstNotionalXccyFixedFloat, CamFxForward, CamFxResetSwap, CamPathGenerator, CamVanillaSwap,
    CamZeroCouponInflationSwap, XccyLegKind, dense_cholesky_factor, dense_cholesky_solve_f64_lower,
    eval_poly_1d, fx_spot_for_ccy, generate_multi_indices, nearest_time_index, scramble_seed_u32,
    validate_bermudan_schedule, validate_schedule,
};
use crate::cg_xva_checkpoint::{
    CgXvaCheckpointedSensitivityReport, CgXvaParPullback,
    try_compute_cg_xva_checkpointed_aad_greeks,
    try_compute_cg_xva_checkpointed_aad_greeks_with_extensions,
    try_compute_cg_xva_checkpointed_aad_greeks_with_ift,
};
use crate::cg_xva_extensions::{
    CamFxOption, CamSingleNameCds, CgXvaExtendedCheckpointedReport, CgXvaExtendedSensitivityReport,
    CgXvaExtendedSimdAadReport, CgXvaMarketExtensions, TradeEvalPrecomp, TradePrecompEntry,
    VolParamLayout, build_curves_and_cam_ext, build_curves_and_cam_ext_with_flat_vols,
    build_tv_extensions, eval_cds_at_cg, eval_cds_cashflows_in_interval, eval_fx_option_at,
    eval_fx_option_cashflows_in_interval, eval_mtm_reset_xccy_at,
    eval_mtm_reset_xccy_cashflows_in_interval, eval_zciis_at_cg, eval_zciis_cashflows_in_interval,
    extract_extended_gradient_bundle_from_adjoints, register_extended_tape_inputs,
    try_convert_ir_par_swaption_vegas_ext, validate_cg_extensions_and_new_trades,
};
use crate::cg_xva_simd_aad::try_compute_cg_xva_simd_aad_greeks_with_extensions;
use crate::cube::{CubeError, path_buffer};
use ql_ad::{AdjointResult, CONST_IDX, Dual, Real, TapeScope, TapeVar};
use ql_curves::{YieldTermStructure, ZeroCurve};
use ql_mc::{MAX_SOBOL_DIMENSION, PhiloxRng, QuantLibBurleySobol};
use ql_models::{CrossAssetModel, CrossAssetStepPropagator, FxBsComponent, IrLgm1fParametrization};
use ql_time::Date;

pub(crate) const Q_99: f64 = 2.326_347_874_040_840_8;
const MAX_REGRESSION_DEGREE: usize = 8;

#[inline]
pub(crate) fn safe_pos_sqrt<T: Real>(x: T) -> T {
    if x.val() > 0.0 { x.sqrt() } else { T::zero() }
}

/// Continuously compounded zero-rate pillar curve for one model currency.
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaZeroCurveSpec<T: Real = f64> {
    pub ccy: String,
    pub pillar_times: Vec<f64>,
    pub zero_rates: Vec<T>,
}

/// Piecewise-constant hazard-rate curve on pillars $0 < t_1 < \dots < t_K$.
///
/// Rate `hazard_rates[j]` applies on $(t_{j-1}, t_j]$ (with $t_0 = 0$) and
/// `hazard_rates[K-1]` flat-extrapolates beyond $t_K$, giving survival probability
/// $S(t) = \exp(-\int_0^t \lambda(u)\,du)$.
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaHazardCurveSpec<T: Real = f64> {
    pub pillar_times: Vec<f64>,
    pub hazard_rates: Vec<T>,
}

impl<T: Real> CgXvaHazardCurveSpec<T> {
    pub(crate) fn validate(&self, label: &str) -> Result<(), CamAmcCubeError> {
        if self.pillar_times.is_empty() || self.pillar_times.len() != self.hazard_rates.len() {
            return Err(CamAmcCubeError::InvalidConfiguration(format!(
                "{label}: pillar_times and hazard_rates must be non-empty with equal length"
            )));
        }
        if self
            .pillar_times
            .iter()
            .any(|t| !t.is_finite() || *t <= 0.0)
            || self.pillar_times.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(CamAmcCubeError::InvalidConfiguration(format!(
                "{label}: pillar_times must be finite, strictly positive, and strictly increasing"
            )));
        }
        if self
            .hazard_rates
            .iter()
            .any(|h| !h.all_lanes_finite() || h.val() < 0.0)
        {
            return Err(CamAmcCubeError::InvalidConfiguration(format!(
                "{label}: hazard_rates must be finite and non-negative"
            )));
        }
        Ok(())
    }

    /// Evaluates survival probability $S(t) = \exp(-\int_0^t \lambda(u)\,du)$.
    pub fn survival_probability(&self, t: f64) -> T {
        let len = self.pillar_times.len().min(self.hazard_rates.len());
        if !t.is_finite() || t <= 0.0 || len == 0 {
            return T::one();
        }
        let mut cum = T::zero();
        let mut prev = 0.0;
        let last_idx = len - 1;
        for (j, (&pillar, &rate)) in self
            .pillar_times
            .iter()
            .zip(&self.hazard_rates)
            .take(len)
            .enumerate()
        {
            let upper = if j == last_idx { t } else { t.min(pillar) };
            if upper > prev {
                cum += rate * T::from_f64(upper - prev);
            }
            prev = pillar;
            if t <= pillar {
                break;
            }
        }
        (-cum).exp()
    }
}

/// Complete multi-currency market, credit, and funding inputs for [`CgXvaEngine`].
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaMarketInputs<T: Real = f64> {
    pub reference_date: Date,
    /// Zero-rate curves per currency: index `0` = domestic, `1..C` = foreign.
    pub zero_curves: Vec<CgXvaZeroCurveSpec<T>>,
    /// Hull-White / LGM1F mean reversion per currency (length `C`).
    pub ir_reversions: Vec<f64>,
    /// Hull-White / LGM1F short-rate volatility per currency (length `C`).
    pub ir_vols: Vec<f64>,
    /// Initial FX spots $S_{\mathrm{FX}, j}(0)$ (domestic per 1 foreign) for `1..C` (length `C - 1`).
    pub fx_spots: Vec<T>,
    /// FX log-spot volatility per foreign currency (length `C - 1`).
    pub fx_vols: Vec<f64>,
    /// Brownian correlation matrix of dimension `(2C - 1) x (2C - 1)` in `[ir[0..C], fx[0..C-1]]` order.
    pub correlation: Vec<Vec<f64>>,
    /// Counterparty hazard curve.
    pub cpty_hazard: CgXvaHazardCurveSpec<T>,
    /// Own (bank) hazard curve.
    pub own_hazard: CgXvaHazardCurveSpec<T>,
    /// Counterparty loss given default $1 - R_c \in [0, 1]$.
    pub lgd_counterparty: T,
    /// Own loss given default $1 - R_b \in [0, 1]$.
    pub lgd_own: T,
    /// Borrowing funding spread applied to positive exposure (`FCA`).
    pub funding_borrow_spread: T,
    /// Lending funding spread applied to negative exposure (`FBA`).
    pub funding_lend_spread: T,
    /// Funding spread on dynamic initial margin (`MVA`).
    pub im_funding_spread: T,
    /// Optional symmetric bilateral CSA variation-margin threshold (`None` = uncollateralized).
    pub csa_threshold: Option<T>,
}

/// Co-terminal Bermudan payer/receiver swaption AMC trade for [`CgXvaEngine`].
///
/// Fits LSMC continuation regressions and optimal exercise decisions in Pass 1 (`f64`),
/// then evaluates frozen-policy continuation/exercise sensitivities in Pass 2 (`TapeVar`)
/// via the Danskin envelope theorem and symmetric ridge-projection adjoints.
#[derive(Clone, Debug, PartialEq)]
pub struct CamBermudanSwaption {
    pub ccy_idx: usize,
    pub notional: f64,
    pub fixed_rate: f64,
    pub exercise_times: Vec<f64>,
    pub swap_start_times: Option<Vec<f64>>,
    pub payment_times: Vec<f64>,
    pub accruals: Vec<f64>,
    pub is_payer: bool,
    pub settlement: BermudanSettlement,
    pub basis_kind: CamAmcBasisKind,
    pub regression_degree: usize,
    pub ridge_lambda: f64,
}

impl CamBermudanSwaption {
    /// Creates a co-terminal Bermudan swaption with default Chebyshev ridge regression settings.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ccy_idx: usize,
        notional: f64,
        fixed_rate: f64,
        exercise_times: Vec<f64>,
        payment_times: Vec<f64>,
        accruals: Vec<f64>,
        is_payer: bool,
        settlement: BermudanSettlement,
    ) -> Self {
        let default_deg = if ccy_idx == 0 { 3 } else { 2 };
        Self {
            ccy_idx,
            notional,
            fixed_rate,
            exercise_times,
            swap_start_times: None,
            payment_times,
            accruals,
            is_payer,
            settlement,
            basis_kind: CamAmcBasisKind::Chebyshev,
            regression_degree: default_deg,
            ridge_lambda: 1e-8,
        }
    }

    /// Converts a [`CamAmcBermudanSwaption`] into a CG-XVA [`CamBermudanSwaption`].
    pub fn from_amc_bermudan(spec: &CamAmcBermudanSwaption<f64>) -> Self {
        let mut out = Self::new(
            spec.ccy_idx,
            spec.notional,
            spec.fixed_rate,
            spec.exercise_times.clone(),
            spec.payment_times.clone(),
            spec.accruals.clone(),
            spec.is_payer,
            spec.settlement,
        );
        out.swap_start_times = spec.swap_start_times.clone();
        out
    }

    /// Sets explicit forward swap start times aligned with `exercise_times`.
    pub fn with_swap_start_times(mut self, swap_start_times: Vec<f64>) -> Self {
        self.swap_start_times = Some(swap_start_times);
        self
    }

    /// Configures the LSMC polynomial basis family, total degree, and ridge regularization.
    pub fn with_regression(
        mut self,
        basis_kind: CamAmcBasisKind,
        regression_degree: usize,
        ridge_lambda: f64,
    ) -> Self {
        self.basis_kind = basis_kind;
        self.regression_degree = regression_degree;
        self.ridge_lambda = ridge_lambda;
        self
    }
}

/// Netting-set trade supported by [`CgXvaEngine`].
#[derive(Clone, Debug, PartialEq)]
pub enum CgXvaTradeSpec {
    VanillaSwap(CamVanillaSwap<f64>),
    FxForward(CamFxForward<f64>),
    ConstNotionalXccy(CamConstNotionalXccyFixedFloat<f64>),
    BermudanSwaption(CamBermudanSwaption),
    FxOption(CamFxOption<f64>),
    MtmResetXccy(CamFxResetSwap<f64>),
    Zciis(CamZeroCouponInflationSwap<f64>),
    Cds(CamSingleNameCds<f64>),
}

/// Dynamic Initial Margin (DIM) estimation mode for MVA in [`CgXvaEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum MvaDimMode {
    /// Unconditional cross-sectional MPOR Gaussian scaling of clean P&L increments.
    #[default]
    UnconditionalGaussian,
    /// Pathwise conditional regression-DIM: regresses squared clean P&L increments
    /// onto a standardized polynomial state basis $\phi(X_{t_m})$ in Pass 1 and
    /// propagates exact conditional-variance and basis-state adjoints in Pass 2.
    ConditionalRegression {
        regression_degree: usize,
        basis_kind: CamAmcBasisKind,
        ridge_lambda: f64,
    },
}

impl MvaDimMode {
    /// Standard degree-2 Chebyshev ridge conditional regression-DIM mode.
    pub fn conditional_regression() -> Self {
        Self::ConditionalRegression {
            regression_degree: 2,
            basis_kind: CamAmcBasisKind::Chebyshev,
            ridge_lambda: 1e-8,
        }
    }
}

/// Configuration for [`CgXvaEngine`].
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaConfig {
    pub n_paths: usize,
    pub seed: u64,
    pub path_generator: CamPathGenerator,
    /// Margin period of risk $\Delta t_{\text{mpor}}$ (years) used by the dynamic MVA proxy.
    pub mpor_years: f64,
    /// Dynamic initial margin (DIM) methodology used to compute MVA.
    pub dim_mode: MvaDimMode,
}

impl Default for CgXvaConfig {
    fn default() -> Self {
        Self {
            n_paths: 512,
            seed: 0x2026_0601_u64,
            path_generator: CamPathGenerator::PhiloxAntithetic,
            mpor_years: 10.0 / 252.0,
            dim_mode: MvaDimMode::UnconditionalGaussian,
        }
    }
}

impl CgXvaConfig {
    pub fn with_paths(mut self, n_paths: usize) -> Self {
        self.n_paths = n_paths;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn with_path_generator(mut self, path_generator: CamPathGenerator) -> Self {
        self.path_generator = path_generator;
        self
    }

    pub fn with_mpor_years(mut self, mpor_years: f64) -> Self {
        self.mpor_years = mpor_years;
        self
    }

    pub fn with_dim_mode(mut self, dim_mode: MvaDimMode) -> Self {
        self.dim_mode = dim_mode;
        self
    }
}

/// Valuation output of [`CgXvaEngine::try_evaluate_cg_xva`].
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaValuation<T: Real = f64> {
    pub exposure_times: Vec<f64>,
    pub discounted_epe: Vec<T>,
    pub discounted_ene: Vec<T>,
    pub dynamic_im_profile: Vec<T>,
    pub t0_mtm: T,
    pub cva: T,
    pub dva: T,
    pub fca: T,
    pub fba: T,
    pub mva: T,
    pub total_xva: T,
}

/// Reverse-mode AAD partial derivatives of one scalar XVA metric (`cva` or `total_xva`)
/// with respect to all market, volatility, credit, and funding inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaGradientBundle {
    /// $\partial \mathrm{XVA} / \partial z_{c, j}$ per currency `c` and zero pillar `j`.
    pub d_zero_rates: Vec<Vec<f64>>,
    /// $\partial \mathrm{XVA} / \partial S_{\mathrm{FX}, f}$ per foreign currency `f`.
    pub d_fx_spots: Vec<f64>,
    /// $\partial \mathrm{XVA} / \partial \sigma^{\mathrm{IR}}_c$ per currency `c`.
    pub d_ir_vols: Vec<f64>,
    /// $\partial \mathrm{XVA} / \partial \sigma^{\mathrm{FX}}_f$ per foreign currency `f`.
    pub d_fx_vols: Vec<f64>,
    /// $\partial \mathrm{XVA} / \partial \lambda^{\mathrm{cpty}}_j$ per counterparty hazard pillar `j`.
    pub d_cpty_hazard_rates: Vec<f64>,
    /// $\partial \mathrm{XVA} / \partial \lambda^{\mathrm{own}}_j$ per own hazard pillar `j`.
    pub d_own_hazard_rates: Vec<f64>,
    /// $\partial \mathrm{XVA} / \partial s_{\mathrm{borrow}}$.
    pub d_funding_borrow_spread: f64,
    /// $\partial \mathrm{XVA} / \partial s_{\mathrm{lend}}$.
    pub d_funding_lend_spread: f64,
    /// $\partial \mathrm{XVA} / \partial s_{\mathrm{IM}}$.
    pub d_im_funding_spread: f64,
}

impl CgXvaGradientBundle {
    /// 1 bp zero-rate delta (`DV01`) per currency and pillar.
    pub fn dv01_1bp(&self) -> Vec<Vec<f64>> {
        self.d_zero_rates
            .iter()
            .map(|row| row.iter().map(|&g| g * 1e-4).collect())
            .collect()
    }

    /// 1 bp IR short-rate volatility vega per currency.
    pub fn ir_vega_1bp(&self) -> Vec<f64> {
        self.d_ir_vols.iter().map(|&g| g * 1e-4).collect()
    }

    /// 1 vol-point (1%) FX volatility vega per foreign currency.
    pub fn fx_vega_1pct(&self) -> Vec<f64> {
        self.d_fx_vols.iter().map(|&g| g * 1e-2).collect()
    }

    /// 1 bp counterparty credit-spread delta (`CS01`) per hazard pillar.
    pub fn cpty_cs01_1bp(&self) -> Vec<f64> {
        self.d_cpty_hazard_rates.iter().map(|&g| g * 1e-4).collect()
    }

    /// 1 bp own credit-spread delta (`CS01`) per hazard pillar.
    pub fn own_cs01_1bp(&self) -> Vec<f64> {
        self.d_own_hazard_rates.iter().map(|&g| g * 1e-4).collect()
    }
}

/// Complete valuation and AAD gradient report returned by [`CgXvaEngine::try_compute_cg_xva_aad_greeks`].
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaSensitivityReport {
    pub valuation: CgXvaValuation<f64>,
    pub cva_gradients: CgXvaGradientBundle,
    pub total_xva_gradients: CgXvaGradientBundle,
    pub tape_ops: usize,
}

/// Computation-graph multi-currency XVA valuation and reverse-mode AAD sensitivity engine.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct CgXvaEngine {
    pub config: CgXvaConfig,
}

impl CgXvaEngine {
    pub fn new(config: CgXvaConfig) -> Self {
        Self { config }
    }

    /// Evaluates bilateral CVA, DVA, FCA, FBA, and dynamic MVA proxy under $\mathbb{Q}^{N_0}$
    /// over generic `T: Real` (supporting `f64`, `Dual`, `Dual2`, and `TapeVar`).
    pub fn try_evaluate_cg_xva<T: Real>(
        &self,
        market: &CgXvaMarketInputs<T>,
        trades: &[CgXvaTradeSpec],
        exposure_times: &[f64],
    ) -> Result<CgXvaValuation<T>, CamAmcCubeError> {
        try_evaluate_cg_xva(&self.config, market, trades, exposure_times)
    }

    /// Computes exact `cva` and `total_xva` sensitivities with respect to all zero-curve
    /// pillars, FX spots, counterparty/own hazard pillars, and funding spreads via
    /// reverse-mode AAD on [`ql_ad::ArenaTape`].
    pub fn try_compute_cg_xva_aad_greeks(
        &self,
        market: &CgXvaMarketInputs<f64>,
        trades: &[CgXvaTradeSpec],
        exposure_times: &[f64],
    ) -> Result<CgXvaSensitivityReport, CamAmcCubeError> {
        try_compute_cg_xva_aad_greeks(&self.config, market, trades, exposure_times)
    }

    /// Computes exact `cva`, `total_xva`, and `t0_mtm` sensitivities via the two-pass
    /// prefix-marked $O(1\text{-path})$ checkpointed reverse-mode AAD engine.
    pub fn try_compute_cg_xva_checkpointed_aad_greeks(
        &self,
        market: &CgXvaMarketInputs<f64>,
        trades: &[CgXvaTradeSpec],
        exposure_times: &[f64],
    ) -> Result<CgXvaCheckpointedSensitivityReport, CamAmcCubeError> {
        try_compute_cg_xva_checkpointed_aad_greeks(&self.config, market, trades, exposure_times)
    }

    /// Computes two-pass checkpointed CG-XVA sensitivities with optional
    /// [`ql_ad::IftSystemSensitivity`] par-quote pullback.
    pub fn try_compute_cg_xva_checkpointed_aad_greeks_with_ift(
        &self,
        market: &CgXvaMarketInputs<f64>,
        trades: &[CgXvaTradeSpec],
        exposure_times: &[f64],
        pullback: Option<CgXvaParPullback<'_>>,
    ) -> Result<CgXvaCheckpointedSensitivityReport, CamAmcCubeError> {
        try_compute_cg_xva_checkpointed_aad_greeks_with_ift(
            &self.config,
            market,
            trades,
            exposure_times,
            pullback,
        )
    }

    /// Evaluates bilateral CVA, DVA, FCA, FBA, and dynamic MVA proxy with optional
    /// [`CgXvaMarketExtensions`] (piecewise LGM1F IR grids, `InfDk` inflation, `CrLgm1f` credit).
    pub fn try_evaluate_cg_xva_with_extensions<T: Real>(
        &self,
        market: &CgXvaMarketInputs<T>,
        extensions: &CgXvaMarketExtensions<T>,
        trades: &[CgXvaTradeSpec],
        exposure_times: &[f64],
    ) -> Result<CgXvaValuation<T>, CamAmcCubeError> {
        try_evaluate_cg_xva_with_extensions(
            &self.config,
            market,
            extensions,
            trades,
            exposure_times,
        )
    }

    /// Computes monolithic reverse-mode AAD sensitivities with optional [`CgXvaMarketExtensions`]
    /// and par swaption vega conversion.
    pub fn try_compute_cg_xva_aad_greeks_with_extensions(
        &self,
        market: &CgXvaMarketInputs<f64>,
        extensions: &CgXvaMarketExtensions<f64>,
        trades: &[CgXvaTradeSpec],
        exposure_times: &[f64],
    ) -> Result<CgXvaExtendedSensitivityReport, CamAmcCubeError> {
        try_compute_cg_xva_aad_greeks_with_extensions(
            &self.config,
            market,
            extensions,
            trades,
            exposure_times,
        )
    }

    /// Computes two-pass prefix-checkpointed scalar AAD sensitivities with optional
    /// [`CgXvaMarketExtensions`], par-quote IFT pullback, and par swaption vega conversion.
    pub fn try_compute_cg_xva_checkpointed_aad_greeks_with_extensions(
        &self,
        market: &CgXvaMarketInputs<f64>,
        extensions: &CgXvaMarketExtensions<f64>,
        trades: &[CgXvaTradeSpec],
        exposure_times: &[f64],
        pullback: Option<CgXvaParPullback<'_>>,
    ) -> Result<CgXvaExtendedCheckpointedReport, CamAmcCubeError> {
        try_compute_cg_xva_checkpointed_aad_greeks_with_extensions(
            &self.config,
            market,
            extensions,
            trades,
            exposure_times,
            pullback,
        )
    }

    /// Computes 8-lane portable-SIMD prefix-checkpointed AAD sensitivities with optional
    /// [`CgXvaMarketExtensions`], par-quote IFT pullback, and par swaption vega conversion.
    pub fn try_compute_cg_xva_simd_aad_greeks_with_extensions(
        &self,
        market: &CgXvaMarketInputs<f64>,
        extensions: &CgXvaMarketExtensions<f64>,
        trades: &[CgXvaTradeSpec],
        exposure_times: &[f64],
        pullback: Option<CgXvaParPullback<'_>>,
    ) -> Result<CgXvaExtendedSimdAadReport, CamAmcCubeError> {
        try_compute_cg_xva_simd_aad_greeks_with_extensions(
            &self.config,
            market,
            extensions,
            trades,
            exposure_times,
            pullback,
        )
    }
}

// ---------------------------------------------------------------------------
// Validation, Grid Construction, and Pre-Generated Gaussian Draws
// ---------------------------------------------------------------------------

fn validate_bermudan_swaption(
    b: &CamBermudanSwaption,
    n_ccy: usize,
) -> Result<(), CamAmcCubeError> {
    if b.ccy_idx >= n_ccy {
        return Err(CamAmcCubeError::InvalidTrade(format!(
            "CamBermudanSwaption ccy_idx {} out of range ({n_ccy})",
            b.ccy_idx
        )));
    }
    if !b.notional.is_finite() || b.notional < 0.0 || !b.fixed_rate.is_finite() {
        return Err(CamAmcCubeError::InvalidTrade(
            "CamBermudanSwaption notional must be finite and >= 0, fixed_rate finite".into(),
        ));
    }
    if b.exercise_times.is_empty()
        || b.exercise_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
        || b.exercise_times
            .windows(2)
            .any(|w| w[1] - w[0] <= time_tol(w[0].abs().max(w[1].abs())))
    {
        return Err(CamAmcCubeError::InvalidTrade(
            "CamBermudanSwaption exercise_times must be non-empty, finite, > 0, strictly increasing"
                .into(),
        ));
    }
    if b.regression_degree > MAX_REGRESSION_DEGREE
        || !b.ridge_lambda.is_finite()
        || b.ridge_lambda < 0.0
    {
        return Err(CamAmcCubeError::InvalidTrade(format!(
            "CamBermudanSwaption regression_degree must be <= {MAX_REGRESSION_DEGREE} and ridge_lambda finite >= 0"
        )));
    }
    validate_bermudan_schedule(
        &b.exercise_times,
        &b.payment_times,
        &b.accruals,
        b.swap_start_times.as_deref(),
        "CamBermudanSwaption",
    )
}

pub(crate) fn validate_cg_inputs<T: Real>(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<T>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
) -> Result<(), CamAmcCubeError> {
    validate_cg_inputs_ext(
        config,
        market,
        &CgXvaMarketExtensions::default(),
        trades,
        exposure_times,
    )
}

pub(crate) fn validate_cg_inputs_ext<T: Real>(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<T>,
    extensions: &CgXvaMarketExtensions<T>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
) -> Result<(), CamAmcCubeError> {
    if config.n_paths == 0 {
        return Err(CamAmcCubeError::InvalidConfiguration(
            "n_paths must be >= 1".into(),
        ));
    }
    if !config.mpor_years.is_finite() || config.mpor_years < 0.0 {
        return Err(CamAmcCubeError::InvalidConfiguration(
            "mpor_years must be finite and non-negative".into(),
        ));
    }
    if let MvaDimMode::ConditionalRegression {
        regression_degree,
        ridge_lambda,
        ..
    } = config.dim_mode
        && (regression_degree > MAX_REGRESSION_DEGREE
            || !ridge_lambda.is_finite()
            || ridge_lambda < 0.0)
    {
        return Err(CamAmcCubeError::InvalidConfiguration(format!(
            "ConditionalRegression degree must be <= {MAX_REGRESSION_DEGREE} and ridge_lambda finite >= 0"
        )));
    }
    if exposure_times.is_empty()
        || exposure_times.iter().any(|t| !t.is_finite() || *t < 0.0)
        || exposure_times
            .windows(2)
            .any(|w| w[1] - w[0] <= time_tol(w[0].abs().max(w[1].abs())))
    {
        return Err(CamAmcCubeError::Cube(CubeError::InvalidTimeGrid));
    }

    let n_ccy = market.zero_curves.len();
    if n_ccy == 0 {
        return Err(CamAmcCubeError::InvalidConfiguration(
            "at least one currency zero curve is required".into(),
        ));
    }
    if market.ir_reversions.len() != n_ccy
        || market.ir_vols.len() != n_ccy
        || market.fx_spots.len() != n_ccy - 1
        || market.fx_vols.len() != n_ccy - 1
    {
        return Err(CamAmcCubeError::InvalidConfiguration(
            "IR/FX model parameter vector lengths must match zero_curves.len()".into(),
        ));
    }
    if market.ir_reversions.iter().any(|x| !x.is_finite())
        || market.ir_vols.iter().any(|x| !x.is_finite() || *x < 0.0)
        || market.fx_vols.iter().any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err(CamAmcCubeError::InvalidConfiguration(
            "IR reversions and IR/FX volatilities must be finite with non-negative vols".into(),
        ));
    }
    market.cpty_hazard.validate("cpty_hazard")?;
    market.own_hazard.validate("own_hazard")?;

    for (val, name) in [
        (market.lgd_counterparty, "lgd_counterparty"),
        (market.lgd_own, "lgd_own"),
        (market.funding_borrow_spread, "funding_borrow_spread"),
        (market.funding_lend_spread, "funding_lend_spread"),
        (market.im_funding_spread, "im_funding_spread"),
    ] {
        if !val.all_lanes_finite() {
            return Err(CamAmcCubeError::NonFiniteValue(name.into()));
        }
    }
    if !(0.0..=1.0).contains(&market.lgd_counterparty.val())
        || !(0.0..=1.0).contains(&market.lgd_own.val())
    {
        return Err(CamAmcCubeError::InvalidConfiguration(
            "LGD values must lie in [0, 1]".into(),
        ));
    }
    if let Some(h) = market.csa_threshold
        && (!h.all_lanes_finite() || h.val() < 0.0)
    {
        return Err(CamAmcCubeError::InvalidConfiguration(
            "csa_threshold must be finite and non-negative".into(),
        ));
    }

    for tr in trades {
        match tr {
            CgXvaTradeSpec::VanillaSwap(s) => {
                if s.ccy_idx >= n_ccy {
                    return Err(CamAmcCubeError::InvalidTrade(format!(
                        "VanillaSwap ccy_idx {} out of range ({n_ccy})",
                        s.ccy_idx
                    )));
                }
                if !s.notional.is_finite() || !s.fixed_rate.is_finite() {
                    return Err(CamAmcCubeError::InvalidTrade(
                        "VanillaSwap notional and fixed_rate must be finite".into(),
                    ));
                }
                validate_schedule(s.start_time, &s.payment_times, &s.accruals, "VanillaSwap")?;
            }
            CgXvaTradeSpec::FxForward(f) => {
                if f.foreign_ccy_idx == 0 || f.foreign_ccy_idx >= n_ccy {
                    return Err(CamAmcCubeError::InvalidTrade(format!(
                        "FxForward foreign_ccy_idx {} must be in 1..{n_ccy}",
                        f.foreign_ccy_idx
                    )));
                }
                if !f.foreign_notional.is_finite()
                    || !f.domestic_notional.is_finite()
                    || f.foreign_notional < 0.0
                    || f.domestic_notional < 0.0
                    || !f.maturity.is_finite()
                    || f.maturity <= 0.0
                {
                    return Err(CamAmcCubeError::InvalidTrade(
                        "FxForward notionals/maturity invalid".into(),
                    ));
                }
            }
            CgXvaTradeSpec::ConstNotionalXccy(x) => {
                if x.foreign_ccy_idx == 0 || x.foreign_ccy_idx >= n_ccy {
                    return Err(CamAmcCubeError::InvalidTrade(format!(
                        "ConstNotionalXccy foreign_ccy_idx {} must be in 1..{n_ccy}",
                        x.foreign_ccy_idx
                    )));
                }
                if !x.domestic_notional.is_finite()
                    || !x.foreign_notional.is_finite()
                    || x.domestic_notional < 0.0
                    || x.foreign_notional < 0.0
                {
                    return Err(CamAmcCubeError::InvalidTrade(
                        "ConstNotionalXccy notionals must be finite and non-negative".into(),
                    ));
                }
                for leg in [x.domestic_leg, x.foreign_leg] {
                    let rate_or_spread = match leg {
                        XccyLegKind::Fixed { rate } => rate,
                        XccyLegKind::Floating { spread } => spread,
                    };
                    if !rate_or_spread.is_finite() {
                        return Err(CamAmcCubeError::InvalidTrade(
                            "ConstNotionalXccy leg rate/spread must be finite".into(),
                        ));
                    }
                }
                validate_schedule(
                    x.start_time,
                    &x.payment_times,
                    &x.accruals,
                    "ConstNotionalXccy",
                )?;
            }
            CgXvaTradeSpec::BermudanSwaption(b) => {
                validate_bermudan_swaption(b, n_ccy)?;
            }
            CgXvaTradeSpec::FxOption(_)
            | CgXvaTradeSpec::MtmResetXccy(_)
            | CgXvaTradeSpec::Zciis(_)
            | CgXvaTradeSpec::Cds(_) => {}
        }
    }
    validate_cg_extensions_and_new_trades(market, extensions, trades)?;
    Ok(())
}

pub(crate) fn build_sim_grid(trades: &[CgXvaTradeSpec], exposure_times: &[f64]) -> Vec<f64> {
    let max_exp = exposure_times.last().copied().unwrap_or(0.0);
    let mut times = Vec::with_capacity(exposure_times.len() + 16);
    times.push(0.0);
    times.extend_from_slice(exposure_times);
    for tr in trades {
        match tr {
            CgXvaTradeSpec::VanillaSwap(s) => {
                if s.start_time > 0.0 && s.start_time <= max_exp {
                    times.push(s.start_time);
                }
                for &tp in &s.payment_times {
                    if tp <= max_exp {
                        times.push(tp);
                    }
                }
            }
            CgXvaTradeSpec::FxForward(f) => {
                if f.maturity <= max_exp {
                    times.push(f.maturity);
                }
            }
            CgXvaTradeSpec::ConstNotionalXccy(x) => {
                if x.start_time > 0.0 && x.start_time <= max_exp {
                    times.push(x.start_time);
                }
                for &tp in &x.payment_times {
                    if tp <= max_exp {
                        times.push(tp);
                    }
                }
            }
            CgXvaTradeSpec::BermudanSwaption(b) => {
                times.extend_from_slice(&b.exercise_times);
                if let Some(starts) = &b.swap_start_times {
                    times.extend_from_slice(starts);
                }
                for &tp in &b.payment_times {
                    if tp <= max_exp {
                        times.push(tp);
                    }
                }
            }
            CgXvaTradeSpec::FxOption(opt) => {
                if opt.expiry <= max_exp {
                    times.push(opt.expiry);
                }
            }
            CgXvaTradeSpec::MtmResetXccy(x) => {
                if x.start_time > 0.0 && x.start_time <= max_exp {
                    times.push(x.start_time);
                }
                for &tp in &x.payment_times {
                    if tp <= max_exp {
                        times.push(tp);
                    }
                }
            }
            CgXvaTradeSpec::Zciis(z) => {
                if z.maturity <= max_exp {
                    times.push(z.maturity);
                }
            }
            CgXvaTradeSpec::Cds(c) => {
                if c.start_time > 0.0 && c.start_time <= max_exp {
                    times.push(c.start_time);
                }
                for (j, &tp) in c.payment_times.iter().enumerate() {
                    let s_j = if j == 0 {
                        c.start_time
                    } else {
                        c.payment_times[j - 1]
                    };
                    let mid = 0.5 * (s_j + tp);
                    if mid <= max_exp {
                        times.push(mid);
                    }
                    if tp <= max_exp {
                        times.push(tp);
                    }
                }
            }
        }
    }
    times.sort_by(f64::total_cmp);
    times.dedup_by(|a, b| (*a - *b).abs() <= time_tol(a.abs().max(b.abs())));
    times
}

pub(crate) fn find_time_idx(grid: &[f64], t: f64) -> Result<usize, CamAmcCubeError> {
    nearest_time_index(grid, t).ok_or_else(|| {
        CamAmcCubeError::InvalidConfiguration(format!("time {t} missing from CG simulation grid"))
    })
}

/// Pre-generates standard normal draws of shape `[n_paths][total_step_rank]` in pure `f64`
/// so reverse-mode AAD records only differentiable market operations.
fn pregenerate_normal_draws(
    step_ranks: &[usize],
    total_dim: usize,
    n_paths: usize,
    seed: u64,
    generator: CamPathGenerator,
) -> Result<Vec<f64>, CamAmcCubeError> {
    if total_dim == 0 {
        return Ok(Vec::new());
    }
    let mut draws = path_buffer(1, n_paths, total_dim, 0.0)?;
    match generator {
        CamPathGenerator::PhiloxAntithetic => {
            let rng = PhiloxRng::new(seed);
            let max_rank = step_ranks.iter().copied().max().unwrap_or(0);
            let blocks_per_step = max_rank.div_ceil(4).max(1);

            for pair in 0..n_paths.div_ceil(2) {
                let p_plus = 2 * pair;
                let p_minus = p_plus + 1;
                let has_minus = p_minus < n_paths;
                let mut offset = 0usize;
                for (k, &rank) in step_ranks.iter().enumerate() {
                    for block in 0..rank.div_ceil(4) {
                        let key = (k * blocks_per_step + block) as u32;
                        let draw = rng.normal4(pair as u64, key);
                        for (lane, &g) in draw.iter().enumerate() {
                            let r = block * 4 + lane;
                            if r < rank {
                                draws[p_plus * total_dim + offset + r] = g;
                                if has_minus {
                                    draws[p_minus * total_dim + offset + r] = -g;
                                }
                            }
                        }
                    }
                    offset += rank;
                }
            }
        }
        CamPathGenerator::SobolQmc => {
            if total_dim > MAX_SOBOL_DIMENSION {
                return Err(CamAmcCubeError::InvalidConfiguration(format!(
                    "Sobol QMC dimension {total_dim} exceeds maximum {MAX_SOBOL_DIMENSION}"
                )));
            }
            let mut sobol = QuantLibBurleySobol::try_new(total_dim, scramble_seed_u32(seed))
                .map_err(|e| CamAmcCubeError::Qmc(e.to_string()))?;
            for p in 0..n_paths {
                sobol
                    .next_normal_point(&mut draws[p * total_dim..(p + 1) * total_dim])
                    .map_err(|e| CamAmcCubeError::Qmc(e.to_string()))?;
            }
        }
    }
    Ok(draws)
}

// ---------------------------------------------------------------------------
// Analytical Trade Pricing on CAM States under Q^{N_0}
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn eval_floating_leg_unit_pv<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    ccy_idx: usize,
    start_time: f64,
    payment_times: &[f64],
    accruals: &[f64],
    spread: f64,
    t_m: f64,
    z_now: T,
    mut z_at_reset: impl FnMut(f64) -> Option<T>,
) -> T {
    let Some(first_idx) = payment_times.iter().position(|&tp| tp > t_m + time_tol(tp)) else {
        return T::zero();
    };
    let s_first = if first_idx == 0 {
        start_time
    } else {
        payment_times[first_idx - 1]
    };
    let t_first = payment_times[first_idx];
    let Some(&t_last) = payment_times.last() else {
        return T::zero();
    };
    let ir = &cam.ir[ccy_idx];
    let curve = &curves[ccy_idx];

    let p_last = ir.discount_bond(curve, t_m, t_last, z_now);
    let head = if s_first >= t_m - time_tol(t_m) {
        ir.discount_bond(curve, t_m, s_first.max(t_m), z_now)
    } else {
        let z_reset = z_at_reset(s_first).unwrap_or(z_now);
        let p_reset = ir.discount_bond(curve, s_first, t_first, z_reset);
        ir.discount_bond(curve, t_m, t_first, z_now) / p_reset
    };

    let mut pv = head - p_last;
    if spread != 0.0 {
        let mut spread_pv = T::zero();
        for j in first_idx..payment_times.len() {
            let p_j = ir.discount_bond(curve, t_m, payment_times[j], z_now);
            spread_pv += T::from_f64(accruals[j]) * p_j;
        }
        pv += T::from_f64(spread) * spread_pv;
    }
    pv
}

#[allow(clippy::too_many_arguments)]
fn eval_fixed_leg_unit_pv<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    ccy_idx: usize,
    payment_times: &[f64],
    accruals: &[f64],
    fixed_rate: f64,
    t_m: f64,
    z_now: T,
) -> T {
    let ir = &cam.ir[ccy_idx];
    let curve = &curves[ccy_idx];
    let mut fixed_pv = T::zero();
    for (&tp, &tau) in payment_times.iter().zip(accruals) {
        if tp > t_m + time_tol(tp) {
            fixed_pv += T::from_f64(tau) * ir.discount_bond(curve, t_m, tp, z_now);
        }
    }
    T::from_f64(fixed_rate) * fixed_pv
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_xccy_leg_pv<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    ccy_idx: usize,
    notional: f64,
    start_time: f64,
    payment_times: &[f64],
    accruals: &[f64],
    leg: XccyLegKind<f64>,
    exchange_initial: bool,
    exchange_final: bool,
    t_m: f64,
    z_now: T,
    z_at_reset: impl FnMut(f64) -> Option<T>,
) -> T {
    let Some(&t_last) = payment_times.last() else {
        return T::zero();
    };
    if t_m >= t_last - time_tol(t_last) {
        return T::zero();
    }
    let ir = &cam.ir[ccy_idx];
    let curve = &curves[ccy_idx];
    let mut unit_pv = match leg {
        XccyLegKind::Fixed { rate } => eval_fixed_leg_unit_pv(
            cam,
            curves,
            ccy_idx,
            payment_times,
            accruals,
            rate,
            t_m,
            z_now,
        ),
        XccyLegKind::Floating { spread } => eval_floating_leg_unit_pv(
            cam,
            curves,
            ccy_idx,
            start_time,
            payment_times,
            accruals,
            spread,
            t_m,
            z_now,
            z_at_reset,
        ),
    };
    if exchange_final {
        unit_pv += ir.discount_bond(curve, t_m, t_last, z_now);
    }
    if exchange_initial && t_m < start_time - time_tol(start_time) {
        unit_pv -= ir.discount_bond(curve, t_m, start_time, z_now);
    }
    T::from_f64(notional) * unit_pv
}

pub(crate) fn eval_vanilla_swap_at<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    s: &CamVanillaSwap<f64>,
    t_m: f64,
    state: &[T],
    mut z_at_reset: impl FnMut(usize, f64) -> Option<T>,
) -> T {
    let Some(&t_last) = s.payment_times.last() else {
        return T::zero();
    };
    if t_m >= t_last - time_tol(t_last) {
        return T::zero();
    }
    let z_c = state[cam.ir_state_idx(s.ccy_idx)];
    let float_pv = eval_floating_leg_unit_pv(
        cam,
        curves,
        s.ccy_idx,
        s.start_time,
        &s.payment_times,
        &s.accruals,
        0.0,
        t_m,
        z_c,
        |ts| z_at_reset(s.ccy_idx, ts),
    );
    let fixed_pv = eval_fixed_leg_unit_pv(
        cam,
        curves,
        s.ccy_idx,
        &s.payment_times,
        &s.accruals,
        s.fixed_rate,
        t_m,
        z_c,
    );
    let ccy_pv = T::from_f64(s.notional)
        * if s.is_payer {
            float_pv - fixed_pv
        } else {
            fixed_pv - float_pv
        };
    ccy_pv * fx_spot_for_ccy(cam, state, s.ccy_idx)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_trade_at_ext<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    trade: &CgXvaTradeSpec,
    precomp: &TradePrecompEntry<T>,
    eval_idx: usize,
    t_m: f64,
    state: &[T],
    mut state_at_time: impl FnMut(usize, f64) -> Option<T>,
) -> T {
    match (trade, precomp) {
        (CgXvaTradeSpec::VanillaSwap(s), _) => {
            eval_vanilla_swap_at(cam, curves, s, t_m, state, |ccy, ts| {
                state_at_time(cam.ir_state_idx(ccy), ts)
            })
        }
        (CgXvaTradeSpec::FxForward(f), _) => {
            if t_m >= f.maturity - time_tol(f.maturity) {
                return T::zero();
            }
            let z0 = state[cam.ir_state_idx(0)];
            let zf = state[cam.ir_state_idx(f.foreign_ccy_idx)];
            let s_fx = fx_spot_for_ccy(cam, state, f.foreign_ccy_idx);
            let p0 = cam.ir[0].discount_bond(&curves[0], t_m, f.maturity, z0);
            let pf = cam.ir[f.foreign_ccy_idx].discount_bond(
                &curves[f.foreign_ccy_idx],
                t_m,
                f.maturity,
                zf,
            );
            let raw =
                T::from_f64(f.foreign_notional) * s_fx * pf - T::from_f64(f.domestic_notional) * p0;
            if f.receive_foreign { raw } else { -raw }
        }
        (CgXvaTradeSpec::ConstNotionalXccy(x), _) => {
            let z0 = state[cam.ir_state_idx(0)];
            let zf = state[cam.ir_state_idx(x.foreign_ccy_idx)];
            let s_fx = fx_spot_for_ccy(cam, state, x.foreign_ccy_idx);
            let dom_pv = eval_xccy_leg_pv(
                cam,
                curves,
                0,
                x.domestic_notional,
                x.start_time,
                &x.payment_times,
                &x.accruals,
                x.domestic_leg,
                x.exchange_initial_notional,
                x.exchange_final_notional,
                t_m,
                z0,
                |ts| state_at_time(cam.ir_state_idx(0), ts),
            );
            let for_pv = eval_xccy_leg_pv(
                cam,
                curves,
                x.foreign_ccy_idx,
                x.foreign_notional,
                x.start_time,
                &x.payment_times,
                &x.accruals,
                x.foreign_leg,
                x.exchange_initial_notional,
                x.exchange_final_notional,
                t_m,
                zf,
                |ts| state_at_time(cam.ir_state_idx(x.foreign_ccy_idx), ts),
            );
            let diff = s_fx * for_pv - dom_pv;
            if x.receive_foreign_leg { diff } else { -diff }
        }
        (CgXvaTradeSpec::FxOption(opt), TradePrecompEntry::FxOption { std_per_eval }) => {
            eval_fx_option_at(cam, curves, opt, std_per_eval[eval_idx], t_m, state)
        }
        (CgXvaTradeSpec::MtmResetXccy(x), TradePrecompEntry::MtmResetXccy { conv_per_eval }) => {
            eval_mtm_reset_xccy_at(
                cam,
                curves,
                x,
                &conv_per_eval[eval_idx],
                t_m,
                state,
                state_at_time,
            )
        }
        (
            CgXvaTradeSpec::Zciis(z),
            TradePrecompEntry::Zciis {
                g0,
                delta_v_per_eval,
                ..
            },
        ) => eval_zciis_at_cg(cam, curves, z, *g0, delta_v_per_eval[eval_idx], t_m, state),
        (
            CgXvaTradeSpec::Cds(c),
            TradePrecompEntry::Cds {
                s0_start,
                s0_pay,
                dv_s_per_eval,
                dv_s_at_start,
                dv_t_mid_per_eval,
                dv_t_pay_per_eval,
                ..
            },
        ) => eval_cds_at_cg(
            cam,
            curves,
            c,
            s0_start,
            s0_pay,
            &dv_s_per_eval[eval_idx],
            dv_s_at_start,
            &dv_t_mid_per_eval[eval_idx],
            &dv_t_pay_per_eval[eval_idx],
            t_m,
            state,
            state_at_time,
        ),
        // Bermudan swaptions are path-dependent AMC trades evaluated by `cg_xva_checkpoint`.
        _ => T::zero(),
    }
}

/// Returns true iff payment/settlement time `tp` falls inside the half-open interval `(t_lo, t_hi]`.
#[inline]
pub(crate) fn time_in_interval(tp: f64, t_lo: f64, t_hi: f64) -> bool {
    if t_hi <= t_lo + time_tol(t_hi.max(t_lo)) {
        return false;
    }
    tp > t_lo + time_tol(tp.max(t_lo)) && tp <= t_hi + time_tol(tp.max(t_hi))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_vanilla_swap_cashflows_in_interval<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    s: &CamVanillaSwap<f64>,
    t_lo: f64,
    t_hi: f64,
    sim_grid: &[f64],
    states: &[T],
    state_stride: usize,
    numeraires: &[T],
    num_stride: usize,
    n0_hi: T,
) -> T {
    if t_hi <= t_lo + time_tol(t_hi.max(t_lo)) {
        return T::zero();
    }
    let dim = cam.state_dim();
    let ir = &cam.ir[s.ccy_idx];
    let curve = &curves[s.ccy_idx];
    let mut total = T::zero();
    for (j, (&tp, &tau)) in s.payment_times.iter().zip(&s.accruals).enumerate() {
        if !time_in_interval(tp, t_lo, t_hi) {
            continue;
        }
        let Some(pk) = nearest_time_index(sim_grid, tp) else {
            continue;
        };
        let state_tp = &states[pk * state_stride..pk * state_stride + dim];
        let s_j = if j == 0 {
            s.start_time
        } else {
            s.payment_times[j - 1]
        };
        let z_reset = nearest_time_index(sim_grid, s_j)
            .map(|rk| states[rk * state_stride + cam.ir_state_idx(s.ccy_idx)])
            .unwrap_or_else(|| state_tp[cam.ir_state_idx(s.ccy_idx)]);
        let p_reset = ir.discount_bond(curve, s_j, tp, z_reset);
        let cf_float = T::one() / p_reset - T::one();
        let cf_fixed = T::from_f64(s.fixed_rate * tau);
        let cf_ccy = T::from_f64(s.notional)
            * if s.is_payer {
                cf_float - cf_fixed
            } else {
                cf_fixed - cf_float
            };
        let cf_dom = cf_ccy * fx_spot_for_ccy(cam, state_tp, s.ccy_idx);
        if tp < t_hi - time_tol(t_hi) {
            total += cf_dom * (n0_hi / numeraires[pk * num_stride]);
        } else {
            total += cf_dom;
        }
    }
    total
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_xccy_leg_cashflows_in_interval<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    ccy_idx: usize,
    notional: f64,
    start_time: f64,
    payment_times: &[f64],
    accruals: &[f64],
    leg: XccyLegKind<f64>,
    exchange_initial: bool,
    exchange_final: bool,
    t_lo: f64,
    t_hi: f64,
    sim_grid: &[f64],
    states: &[T],
    state_stride: usize,
    numeraires: &[T],
    num_stride: usize,
    n0_hi: T,
) -> T {
    let dim = cam.state_dim();
    let ir = &cam.ir[ccy_idx];
    let curve = &curves[ccy_idx];
    let mut total = T::zero();
    let last_idx = payment_times.len().checked_sub(1);

    if exchange_initial
        && time_in_interval(start_time, t_lo, t_hi)
        && let Some(pk) = nearest_time_index(sim_grid, start_time)
    {
        let state_tp = &states[pk * state_stride..pk * state_stride + dim];
        let cf_dom = T::from_f64(-notional) * fx_spot_for_ccy(cam, state_tp, ccy_idx);
        if start_time < t_hi - time_tol(t_hi) {
            total += cf_dom * (n0_hi / numeraires[pk * num_stride]);
        } else {
            total += cf_dom;
        }
    }

    for (j, (&tp, &tau)) in payment_times.iter().zip(accruals).enumerate() {
        if !time_in_interval(tp, t_lo, t_hi) {
            continue;
        }
        let Some(pk) = nearest_time_index(sim_grid, tp) else {
            continue;
        };
        let state_tp = &states[pk * state_stride..pk * state_stride + dim];
        let mut unit_cf = match leg {
            XccyLegKind::Fixed { rate } => T::from_f64(rate * tau),
            XccyLegKind::Floating { spread } => {
                let s_j = if j == 0 {
                    start_time
                } else {
                    payment_times[j - 1]
                };
                let z_reset = nearest_time_index(sim_grid, s_j)
                    .map(|rk| states[rk * state_stride + cam.ir_state_idx(ccy_idx)])
                    .unwrap_or_else(|| state_tp[cam.ir_state_idx(ccy_idx)]);
                let p_reset = ir.discount_bond(curve, s_j, tp, z_reset);
                (T::one() / p_reset - T::one()) + T::from_f64(spread * tau)
            }
        };
        if exchange_final && Some(j) == last_idx {
            unit_cf += T::one();
        }
        let cf_dom = T::from_f64(notional) * unit_cf * fx_spot_for_ccy(cam, state_tp, ccy_idx);
        if tp < t_hi - time_tol(t_hi) {
            total += cf_dom * (n0_hi / numeraires[pk * num_stride]);
        } else {
            total += cf_dom;
        }
    }
    total
}

/// Evaluates domestic-currency cashflows paid by `trade` during `(t_lo, t_hi]`,
/// compounded from each payment time `tp` to `t_hi` under the domestic numeraire $N_0$.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_trade_cashflows_in_interval_ext<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    trade: &CgXvaTradeSpec,
    precomp: &TradePrecompEntry<T>,
    t_lo: f64,
    t_hi: f64,
    sim_grid: &[f64],
    states: &[T],
    state_stride: usize,
    numeraires: &[T],
    num_stride: usize,
    n0_hi: T,
) -> T {
    if t_hi <= t_lo + time_tol(t_hi.max(t_lo)) {
        return T::zero();
    }
    let dim = cam.state_dim();
    match (trade, precomp) {
        (CgXvaTradeSpec::VanillaSwap(s), _) => eval_vanilla_swap_cashflows_in_interval(
            cam,
            curves,
            s,
            t_lo,
            t_hi,
            sim_grid,
            states,
            state_stride,
            numeraires,
            num_stride,
            n0_hi,
        ),
        (CgXvaTradeSpec::FxForward(f), _) => {
            if !time_in_interval(f.maturity, t_lo, t_hi) {
                return T::zero();
            }
            let Some(pk) = nearest_time_index(sim_grid, f.maturity) else {
                return T::zero();
            };
            let state_tp = &states[pk * state_stride..pk * state_stride + dim];
            let s_fx = fx_spot_for_ccy(cam, state_tp, f.foreign_ccy_idx);
            let raw = T::from_f64(f.foreign_notional) * s_fx - T::from_f64(f.domestic_notional);
            let cf_dom = if f.receive_foreign { raw } else { -raw };
            if f.maturity < t_hi - time_tol(t_hi) {
                cf_dom * (n0_hi / numeraires[pk * num_stride])
            } else {
                cf_dom
            }
        }
        (CgXvaTradeSpec::ConstNotionalXccy(x), _) => {
            let dom_cf = eval_xccy_leg_cashflows_in_interval(
                cam,
                curves,
                0,
                x.domestic_notional,
                x.start_time,
                &x.payment_times,
                &x.accruals,
                x.domestic_leg,
                x.exchange_initial_notional,
                x.exchange_final_notional,
                t_lo,
                t_hi,
                sim_grid,
                states,
                state_stride,
                numeraires,
                num_stride,
                n0_hi,
            );
            let for_cf = eval_xccy_leg_cashflows_in_interval(
                cam,
                curves,
                x.foreign_ccy_idx,
                x.foreign_notional,
                x.start_time,
                &x.payment_times,
                &x.accruals,
                x.foreign_leg,
                x.exchange_initial_notional,
                x.exchange_final_notional,
                t_lo,
                t_hi,
                sim_grid,
                states,
                state_stride,
                numeraires,
                num_stride,
                n0_hi,
            );
            let diff = for_cf - dom_cf;
            if x.receive_foreign_leg { diff } else { -diff }
        }
        (CgXvaTradeSpec::FxOption(opt), _) => eval_fx_option_cashflows_in_interval(
            cam,
            opt,
            t_lo,
            t_hi,
            sim_grid,
            states,
            state_stride,
            numeraires,
            num_stride,
            n0_hi,
        ),
        (CgXvaTradeSpec::MtmResetXccy(x), _) => eval_mtm_reset_xccy_cashflows_in_interval(
            cam,
            curves,
            x,
            t_lo,
            t_hi,
            sim_grid,
            states,
            state_stride,
            numeraires,
            num_stride,
            n0_hi,
        ),
        (
            CgXvaTradeSpec::Zciis(z),
            TradePrecompEntry::Zciis {
                g0, delta_v_mat, ..
            },
        ) => eval_zciis_cashflows_in_interval(
            cam,
            z,
            *g0,
            *delta_v_mat,
            t_lo,
            t_hi,
            sim_grid,
            states,
            state_stride,
            numeraires,
            num_stride,
            n0_hi,
        ),
        (
            CgXvaTradeSpec::Cds(c),
            TradePrecompEntry::Cds {
                s0_start,
                s0_pay,
                dv_s_at_start,
                dv_t_mid_at_mid,
                dv_t_pay_at_pay,
                ..
            },
        ) => eval_cds_cashflows_in_interval(
            cam,
            c,
            s0_start,
            s0_pay,
            dv_s_at_start,
            dv_t_mid_at_mid,
            dv_t_pay_at_pay,
            t_lo,
            t_hi,
            sim_grid,
            states,
            state_stride,
            numeraires,
            num_stride,
            n0_hi,
        ),
        _ => T::zero(),
    }
}

pub(crate) fn build_curves_and_cam<T: Real>(
    market: &CgXvaMarketInputs<T>,
) -> Result<(Vec<ZeroCurve<T>>, CrossAssetModel<T>), CamAmcCubeError> {
    let ir_vols: Vec<T> = market.ir_vols.iter().map(|&v| T::from_f64(v)).collect();
    let fx_vols: Vec<T> = market.fx_vols.iter().map(|&v| T::from_f64(v)).collect();
    build_curves_and_cam_with_vols(market, &ir_vols, &fx_vols)
}

pub(crate) fn build_curves_and_cam_with_vols<T: Real>(
    market: &CgXvaMarketInputs<T>,
    ir_vols: &[T],
    fx_vols: &[T],
) -> Result<(Vec<ZeroCurve<T>>, CrossAssetModel<T>), CamAmcCubeError> {
    let n_ccy = market.zero_curves.len();
    let mut curves = Vec::with_capacity(n_ccy);
    for spec in &market.zero_curves {
        let zc = ZeroCurve::try_new(
            market.reference_date,
            spec.pillar_times.clone(),
            spec.zero_rates.clone(),
        )
        .map_err(|e| {
            CamAmcCubeError::InvalidConfiguration(format!("zero curve {}: {e}", spec.ccy))
        })?;
        curves.push(zc);
    }

    let mut ir_comps = Vec::with_capacity(n_ccy);
    for c in 0..n_ccy {
        ir_comps.push(IrLgm1fParametrization::from_hull_white_constant(
            T::from_f64(market.ir_reversions[c]),
            ir_vols[c],
        )?);
    }
    let mut fx_comps = Vec::with_capacity(n_ccy - 1);
    for f in 0..(n_ccy - 1) {
        fx_comps.push(FxBsComponent::constant(market.fx_spots[f], fx_vols[f])?);
    }
    let corr_t: Vec<Vec<T>> = market
        .correlation
        .iter()
        .map(|row| row.iter().map(|&v| T::from_f64(v)).collect())
        .collect();
    let cam = CrossAssetModel::try_ir_fx(ir_comps, fx_comps, corr_t)?;
    Ok((curves, cam))
}

fn dense_cholesky_solve_generic<T: Real>(lower: &[T], rhs: &[T], n: usize) -> Vec<T> {
    let mut y = vec![T::zero(); n];
    for i in 0..n {
        let mut s = rhs[i];
        for (j, &yj) in y.iter().enumerate().take(i) {
            s -= lower[i * n + j] * yj;
        }
        y[i] = s / lower[i * n + i];
    }
    let mut beta = vec![T::zero(); n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for (j, &bj) in beta.iter().enumerate().skip(i + 1) {
            s -= lower[j * n + i] * bj;
        }
        beta[i] = s / lower[i * n + i];
    }
    beta
}

/// Evaluates pathwise conditional regression-DIM over generic `T: Real`:
/// regresses centered squared clean P&L increments $y_p = (dV_p - \overline{dV})^2$ onto a
/// standardized polynomial state basis $\phi(X_{t_m, p})$, returning
/// `(mean_im, discounted_expected_im)`.
#[allow(clippy::too_many_arguments)]
fn eval_conditional_regression_dim_generic<T: Real>(
    states_m: &[T],
    n_paths: usize,
    state_dim: usize,
    dv_buf: &[T],
    n0_m: &[T],
    scale: f64,
    max_degree: usize,
    basis_kind: CamAmcBasisKind,
    ridge_lambda: f64,
) -> Result<(T, T), CamAmcCubeError> {
    let (m, d, _) = eval_conditional_regression_dim_weighted_generic(
        states_m,
        n_paths,
        state_dim,
        dv_buf,
        None,
        n0_m,
        None,
        scale,
        max_degree,
        basis_kind,
        ridge_lambda,
    )?;
    Ok((m, d))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_conditional_regression_dim_weighted_generic<T: Real>(
    states_m: &[T],
    n_paths: usize,
    state_dim: usize,
    dv_buf: &[T],
    trade_dv: Option<&[Vec<T>]>,
    n0_m: &[T],
    path_weights: Option<&[T]>,
    scale: f64,
    max_degree: usize,
    basis_kind: CamAmcBasisKind,
    ridge_lambda: f64,
) -> Result<(T, T, Vec<T>), CamAmcCubeError> {
    let inv_p = T::from_f64(1.0 / n_paths as f64);
    let mean_dv = dv_buf.iter().copied().fold(T::zero(), |a, x| a + x) * inv_p;
    let e_vec: Vec<T> = dv_buf.iter().map(|&dv| dv - mean_dv).collect();
    let y: Vec<T> = e_vec.iter().map(|&e| e * e).collect();

    let mut means = vec![T::zero(); state_dim];
    for p in 0..n_paths {
        let off = p * state_dim;
        for j in 0..state_dim {
            means[j] += states_m[off + j];
        }
    }
    for m in &mut means {
        *m *= inv_p;
    }
    let mut vars = vec![T::zero(); state_dim];
    for p in 0..n_paths {
        let off = p * state_dim;
        for j in 0..state_dim {
            let d = states_m[off + j] - means[j];
            vars[j] += d * d;
        }
    }
    let mut active = vec![false; state_dim];
    let mut stds = vec![T::one(); state_dim];
    for j in 0..state_dim {
        let v = vars[j] * inv_p;
        if v.val() > 1e-24 {
            active[j] = true;
            stds[j] = v.sqrt();
        }
    }

    let multi_indices = generate_multi_indices(state_dim, max_degree, &active);
    let nb = multi_indices.len();
    let stride = max_degree + 1;
    let mut poly_1d = vec![T::zero(); state_dim * stride];
    let mut psi = vec![T::zero(); n_paths * nb];
    let mut gram = vec![T::zero(); nb * nb];
    let mut rhs = vec![T::zero(); nb];

    for p in 0..n_paths {
        let off = p * state_dim;
        for j in 0..state_dim {
            let sl = &mut poly_1d[j * stride..(j + 1) * stride];
            if active[j] {
                let z = (states_m[off + j] - means[j]) / stds[j];
                eval_poly_1d(z, max_degree, basis_kind, sl);
            } else {
                sl[0] = T::one();
            }
        }
        let row = &mut psi[p * nb..(p + 1) * nb];
        for (b, midx) in multi_indices.iter().enumerate() {
            let mut prod = T::one();
            for (j, &deg) in midx.iter().enumerate() {
                if deg > 0 {
                    prod *= poly_1d[j * stride + deg];
                }
            }
            row[b] = prod;
        }
        for i in 0..nb {
            rhs[i] += row[i] * y[p];
            for j in 0..=i {
                gram[i * nb + j] += row[i] * row[j];
            }
        }
    }
    for i in 0..nb {
        rhs[i] *= inv_p;
        for j in 0..=i {
            let v = gram[i * nb + j] * inv_p;
            gram[i * nb + j] = v;
            gram[j * nb + i] = v;
        }
    }

    let base_ridge = ridge_lambda.max(1e-12);
    let mut rg = vec![T::zero(); nb * nb];
    let lower = [1.0, 1e2, 1e4, 1e6]
        .into_iter()
        .find_map(|r_scale| {
            rg.copy_from_slice(&gram);
            for i in 1..nb {
                rg[i * nb + i] += T::from_f64(base_ridge * r_scale);
            }
            dense_cholesky_factor(&rg, nb, 1e-18).ok()
        })
        .ok_or_else(|| {
            CamAmcCubeError::SingularRegression(
                "CG-XVA conditional regression-DIM Gram matrix remained non-positive-definite"
                    .into(),
            )
        })?;
    let beta = dense_cholesky_solve_generic(&lower, &rhs, nb);

    let scale_t = T::from_f64(scale);
    let mut hat_v = vec![T::zero(); n_paths];
    let mut sum_im = T::zero();
    let mut sum_disc_im = T::zero();
    for p in 0..n_paths {
        let row = &psi[p * nb..(p + 1) * nb];
        let mut hv = T::zero();
        for b in 0..nb {
            hv += row[b] * beta[b];
        }
        hat_v[p] = hv;
        let im_p = scale_t * safe_pos_sqrt(hv);
        let sw_p = path_weights.map_or_else(T::one, |w| w[p]);
        sum_im += im_p;
        sum_disc_im += sw_p * im_p / n0_m[p];
    }
    let trade_disc_im = if let Some(dvt) = trade_dv {
        dvt.iter()
            .map(|dvi| {
                let mi = dvi.iter().copied().fold(T::zero(), |a, x| a + x) * inv_p;
                let mut rh = vec![T::zero(); nb];
                for p in 0..n_paths {
                    let yi = (dvi[p] - mi) * e_vec[p];
                    let row = &psi[p * nb..(p + 1) * nb];
                    for b in 0..nb {
                        rh[b] += row[b] * yi;
                    }
                }
                for r in &mut rh {
                    *r *= inv_p;
                }
                let bi = dense_cholesky_solve_generic(&lower, &rh, nb);
                let mut acc = T::zero();
                for p in 0..n_paths {
                    if hat_v[p].val() > 0.0 {
                        let row = &psi[p * nb..(p + 1) * nb];
                        let mut hvi = T::zero();
                        for b in 0..nb {
                            hvi += row[b] * bi[b];
                        }
                        let sw_p = path_weights.map_or_else(T::one, |w| w[p]);
                        acc += sw_p * (scale_t * hvi / hat_v[p].sqrt()) / n0_m[p];
                    }
                }
                acc * inv_p
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok((sum_im * inv_p, sum_disc_im * inv_p, trade_disc_im))
}

/// Pass-1 (`f64`) conditional regression-DIM outputs and exact scalar cotangents wrt
/// clean P&L increments $dV_{m, p}$, numeraires $N_0(t_m, p)$, and states $X_{t_m, p}$.
pub(crate) struct ConditionalDimPass1Output {
    pub(crate) mean_im: f64,
    pub(crate) disc_eim: f64,
    pub(crate) d_dv: Vec<f64>,
    pub(crate) d_n0: Vec<f64>,
    pub(crate) d_state: Vec<f64>,
}

/// Pass-1 (`f64`) weighted conditional regression-DIM outputs including per-path IM and optional
/// per-trade Euler-projected discounted survival-weighted IM.
pub(crate) struct WeightedCondDimPass1Output {
    pub(crate) mean_im: f64,
    pub(crate) disc_eim: f64,
    pub(crate) im_path: Vec<f64>,
    pub(crate) d_dv: Vec<f64>,
    pub(crate) d_n0: Vec<f64>,
    pub(crate) d_state: Vec<f64>,
    pub(crate) trade_disc_im: Vec<f64>,
}

/// Fits conditional regression-DIM in `f64` at exposure step `m` and computes exact
/// Pass-1 cotangents through both the squared clean P&L targets $y_p$ and the
/// standardized state basis $\Psi(X_{t_m})$.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_conditional_dim_regression_f64(
    states_m: &[f64],
    n_paths: usize,
    state_dim: usize,
    dv_buf: &[f64],
    n0_m: &[f64],
    scale: f64,
    w_mva: f64,
    max_degree: usize,
    basis_kind: CamAmcBasisKind,
    ridge_lambda: f64,
) -> Result<ConditionalDimPass1Output, CamAmcCubeError> {
    let out = fit_conditional_dim_regression_weighted_f64(
        states_m,
        n_paths,
        state_dim,
        dv_buf,
        None,
        n0_m,
        None,
        scale,
        w_mva,
        max_degree,
        basis_kind,
        ridge_lambda,
    )?;
    Ok(ConditionalDimPass1Output {
        mean_im: out.mean_im,
        disc_eim: out.disc_eim,
        d_dv: out.d_dv,
        d_n0: out.d_n0,
        d_state: out.d_state,
    })
}

/// Fits survival-weighted conditional regression-DIM in `f64` with optional Euler trade projection.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_conditional_dim_regression_weighted_f64(
    states_m: &[f64],
    n_paths: usize,
    state_dim: usize,
    dv_buf: &[f64],
    trade_dv: Option<&[Vec<f64>]>,
    n0_m: &[f64],
    path_weights: Option<&[f64]>,
    scale: f64,
    w_mva: f64,
    max_degree: usize,
    basis_kind: CamAmcBasisKind,
    ridge_lambda: f64,
) -> Result<WeightedCondDimPass1Output, CamAmcCubeError> {
    let inv_p = 1.0 / n_paths as f64;
    let mean_dv = dv_buf.iter().sum::<f64>() * inv_p;
    let e_vec: Vec<f64> = dv_buf.iter().map(|&dv| dv - mean_dv).collect();
    let y: Vec<f64> = e_vec.iter().map(|&e| e * e).collect();

    let mut means = vec![0.0; state_dim];
    for p in 0..n_paths {
        let off = p * state_dim;
        for j in 0..state_dim {
            means[j] += states_m[off + j];
        }
    }
    for m in &mut means {
        *m *= inv_p;
    }
    let mut vars = vec![0.0; state_dim];
    for p in 0..n_paths {
        let off = p * state_dim;
        for j in 0..state_dim {
            let d = states_m[off + j] - means[j];
            vars[j] += d * d;
        }
    }
    let mut active = vec![false; state_dim];
    let mut stds = vec![1.0; state_dim];
    for j in 0..state_dim {
        let v = vars[j] * inv_p;
        if v > 1e-24 {
            active[j] = true;
            stds[j] = v.sqrt();
        }
    }

    let multi_indices = generate_multi_indices(state_dim, max_degree, &active);
    let nb = multi_indices.len();
    let stride = max_degree + 1;
    let mut z_mat = vec![0.0; n_paths * state_dim];
    let mut poly_vals = vec![0.0; n_paths * state_dim * stride];
    let mut poly_derivs = vec![0.0; n_paths * state_dim * stride];
    let mut poly_dual = vec![Dual::<1>::zero(); stride];
    let mut psi = vec![0.0; n_paths * nb];
    let mut gram = vec![0.0; nb * nb];
    let mut rhs = vec![0.0; nb];

    for p in 0..n_paths {
        let s_off = p * state_dim;
        for j in 0..state_dim {
            let p_off = (p * state_dim + j) * stride;
            if active[j] {
                let z = (states_m[s_off + j] - means[j]) / stds[j];
                z_mat[s_off + j] = z;
                eval_poly_1d(
                    Dual::<1>::variable(z, 0),
                    max_degree,
                    basis_kind,
                    &mut poly_dual,
                );
                for deg in 0..stride {
                    poly_vals[p_off + deg] = poly_dual[deg].val;
                    poly_derivs[p_off + deg] = poly_dual[deg].d[0];
                }
            } else {
                poly_vals[p_off] = 1.0;
            }
        }
        let row = &mut psi[p * nb..(p + 1) * nb];
        for (b, midx) in multi_indices.iter().enumerate() {
            let mut prod = 1.0;
            for (j, &deg) in midx.iter().enumerate() {
                if deg > 0 {
                    prod *= poly_vals[(p * state_dim + j) * stride + deg];
                }
            }
            row[b] = prod;
        }
        for i in 0..nb {
            rhs[i] += row[i] * y[p];
            for j in 0..=i {
                gram[i * nb + j] += row[i] * row[j];
            }
        }
    }
    for i in 0..nb {
        rhs[i] *= inv_p;
        for j in 0..=i {
            let v = gram[i * nb + j] * inv_p;
            gram[i * nb + j] = v;
            gram[j * nb + i] = v;
        }
    }

    let base_ridge = ridge_lambda.max(1e-12);
    let mut rg = vec![0.0; nb * nb];
    let lower = [1.0, 1e2, 1e4, 1e6]
        .into_iter()
        .find_map(|r_scale| {
            rg.copy_from_slice(&gram);
            for i in 1..nb {
                rg[i * nb + i] += base_ridge * r_scale;
            }
            dense_cholesky_factor(&rg, nb, 1e-18).ok()
        })
        .ok_or_else(|| {
            CamAmcCubeError::SingularRegression(
                "CG-XVA conditional regression-DIM Gram matrix remained non-positive-definite"
                    .into(),
            )
        })?;
    let beta = dense_cholesky_solve_f64_lower(&lower, &rhs, nb);

    let mut hat_v = vec![0.0; n_paths];
    let mut im_path = vec![0.0; n_paths];
    let mut u_vec = vec![0.0; n_paths];
    let mut d_n0 = vec![0.0; n_paths];
    let mut sum_im = 0.0;
    let mut sum_disc_im = 0.0;
    for p in 0..n_paths {
        let row = &psi[p * nb..(p + 1) * nb];
        let mut hv = 0.0;
        for b in 0..nb {
            hv += row[b] * beta[b];
        }
        hat_v[p] = hv;
        let im_p = scale * safe_pos_sqrt(hv);
        im_path[p] = im_p;
        let sw_p = path_weights.map_or(1.0, |w| w[p]);
        sum_im += im_p;
        sum_disc_im += sw_p * im_p / n0_m[p];
        let w_eff = w_mva * sw_p;
        if w_eff != 0.0 && im_p > 0.0 {
            d_n0[p] = -w_eff * inv_p * im_p / (n0_m[p] * n0_m[p]);
            u_vec[p] = w_eff * inv_p * (0.5 * scale / hv.sqrt()) / n0_m[p];
        }
    }

    let mut rhs_u = vec![0.0; nb];
    for p in 0..n_paths {
        let up = u_vec[p];
        if up != 0.0 {
            let row = &psi[p * nb..(p + 1) * nb];
            for b in 0..nb {
                rhs_u[b] += row[b] * up;
            }
        }
    }
    for r in &mut rhs_u {
        *r *= inv_p;
    }
    let w_vec = dense_cholesky_solve_f64_lower(&lower, &rhs_u, nb);

    let mut tilde_u = vec![0.0; n_paths];
    let mut raw_g = vec![0.0; n_paths];
    let mut sum_raw_g = 0.0;
    for p in 0..n_paths {
        let row = &psi[p * nb..(p + 1) * nb];
        let mut tu = 0.0;
        for b in 0..nb {
            tu += row[b] * w_vec[b];
        }
        tilde_u[p] = tu;
        let rg_p = 2.0 * tu * e_vec[p];
        raw_g[p] = rg_p;
        sum_raw_g += rg_p;
    }
    let mean_raw_g = sum_raw_g * inv_p;
    let d_dv: Vec<f64> = raw_g.iter().map(|&rg_p| rg_p - mean_raw_g).collect();

    // Exact basis-state cotangents: dL / dPsi_p = (u_p - tilde_u_p) * beta + (y_p - hat_v_p) * w.
    let mut g_z = vec![0.0; n_paths * state_dim];
    for p in 0..n_paths {
        let du_p = u_vec[p] - tilde_u[p];
        let res_p = y[p] - hat_v[p];
        if du_p == 0.0 && res_p == 0.0 {
            continue;
        }
        for (b, midx) in multi_indices.iter().enumerate() {
            let gamma_b = du_p * beta[b] + res_p * w_vec[b];
            if gamma_b == 0.0 {
                continue;
            }
            for (j, &deg_j) in midx.iter().enumerate() {
                if deg_j == 0 || !active[j] {
                    continue;
                }
                let mut prod = poly_derivs[(p * state_dim + j) * stride + deg_j];
                for (l, &deg_l) in midx.iter().enumerate() {
                    if l != j && deg_l > 0 {
                        prod *= poly_vals[(p * state_dim + l) * stride + deg_l];
                    }
                }
                g_z[p * state_dim + j] += gamma_b * prod;
            }
        }
    }

    let mut d_state = vec![0.0; n_paths * state_dim];
    for j in 0..state_dim {
        if !active[j] {
            continue;
        }
        let mut sum_gz = 0.0;
        let mut sum_gz_z = 0.0;
        for p in 0..n_paths {
            let gz = g_z[p * state_dim + j];
            sum_gz += gz;
            sum_gz_z += gz * z_mat[p * state_dim + j];
        }
        let mean_gz = sum_gz * inv_p;
        let mean_gz_z = sum_gz_z * inv_p;
        let inv_std = 1.0 / stds[j];
        for p in 0..n_paths {
            let gz = g_z[p * state_dim + j];
            let z = z_mat[p * state_dim + j];
            d_state[p * state_dim + j] = (gz - mean_gz - z * mean_gz_z) * inv_std;
        }
    }

    let trade_disc_im = if let Some(dvt) = trade_dv {
        dvt.iter()
            .map(|dvi| {
                let mi = dvi.iter().sum::<f64>() * inv_p;
                let mut rh = vec![0.0; nb];
                for p in 0..n_paths {
                    let yi = (dvi[p] - mi) * e_vec[p];
                    let row = &psi[p * nb..(p + 1) * nb];
                    for b in 0..nb {
                        rh[b] += row[b] * yi;
                    }
                }
                for r in &mut rh {
                    *r *= inv_p;
                }
                let bi = dense_cholesky_solve_f64_lower(&lower, &rh, nb);
                let mut acc = 0.0;
                for p in 0..n_paths {
                    if hat_v[p] > 0.0 {
                        let row = &psi[p * nb..(p + 1) * nb];
                        let hvi: f64 = row.iter().zip(&bi).map(|(&a, &b)| a * b).sum();
                        let sw_p = path_weights.map_or(1.0, |w| w[p]);
                        acc += sw_p * (scale * hvi / hat_v[p].sqrt()) / n0_m[p];
                    }
                }
                acc * inv_p
            })
            .collect()
    } else {
        Vec::new()
    };

    Ok(WeightedCondDimPass1Output {
        mean_im: sum_im * inv_p,
        disc_eim: sum_disc_im * inv_p,
        im_path,
        d_dv,
        d_n0,
        d_state,
        trade_disc_im,
    })
}

/// Evaluates bilateral CVA, DVA, FCA, FBA, and dynamic MVA proxy on `CrossAssetStepPropagator<T>`
/// over pre-generated normal draws (`PhiloxRng` / `QuantLibBurleySobol`) under the domestic
/// `LGM1F` numeraire $N_0(t, z_0)$.
pub fn try_evaluate_cg_xva<T: Real>(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<T>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
) -> Result<CgXvaValuation<T>, CamAmcCubeError> {
    try_evaluate_cg_xva_inner(config, market, trades, exposure_times, None)
}

/// Evaluates bilateral CVA, DVA, FCA, FBA, and dynamic MVA proxy with optional
/// [`CgXvaMarketExtensions`] (piecewise LGM1F IR grids, `InfDk` inflation, `CrLgm1f` credit).
pub fn try_evaluate_cg_xva_with_extensions<T: Real>(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<T>,
    extensions: &CgXvaMarketExtensions<T>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
) -> Result<CgXvaValuation<T>, CamAmcCubeError> {
    let layout = VolParamLayout::build(market, extensions);
    let flat_vols: Vec<T> = layout
        .primal_values
        .iter()
        .map(|&v| T::from_f64(v))
        .collect();
    try_evaluate_cg_xva_ext_with_flat_vols(
        config,
        market,
        extensions,
        &layout,
        &flat_vols,
        trades,
        exposure_times,
        None,
    )
}

pub(crate) fn try_evaluate_cg_xva_inner<T: Real>(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<T>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
    frozen_policy: Option<&CgXvaFrozenBermudanPolicy>,
) -> Result<CgXvaValuation<T>, CamAmcCubeError> {
    let ir_vols: Vec<T> = market.ir_vols.iter().map(|&v| T::from_f64(v)).collect();
    let fx_vols: Vec<T> = market.fx_vols.iter().map(|&v| T::from_f64(v)).collect();
    try_evaluate_cg_xva_with_vols(
        config,
        market,
        &ir_vols,
        &fx_vols,
        trades,
        exposure_times,
        frozen_policy,
    )
}

pub(crate) fn try_evaluate_cg_xva_with_vols<T: Real>(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<T>,
    ir_vols: &[T],
    fx_vols: &[T],
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
    frozen_policy: Option<&CgXvaFrozenBermudanPolicy>,
) -> Result<CgXvaValuation<T>, CamAmcCubeError> {
    let extensions = CgXvaMarketExtensions::default();
    let layout = VolParamLayout::build(market, &extensions);
    let mut flat_vols = Vec::with_capacity(ir_vols.len() + fx_vols.len());
    flat_vols.extend_from_slice(ir_vols);
    flat_vols.extend_from_slice(fx_vols);
    try_evaluate_cg_xva_ext_with_flat_vols(
        config,
        market,
        &extensions,
        &layout,
        &flat_vols,
        trades,
        exposure_times,
        frozen_policy,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_evaluate_cg_xva_ext_with_flat_vols<T: Real>(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<T>,
    extensions: &CgXvaMarketExtensions<T>,
    layout: &VolParamLayout,
    flat_vols: &[T],
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
    frozen_policy: Option<&CgXvaFrozenBermudanPolicy>,
) -> Result<CgXvaValuation<T>, CamAmcCubeError> {
    TapeScope::rollback_on_err(|| {
        validate_cg_inputs_ext(config, market, extensions, trades, exposure_times)?;
        if let Some(pol) = frozen_policy {
            validate_frozen_policy(config, trades, exposure_times, pol)?;
        }

        let (curves, inf_curves, cam) =
            build_curves_and_cam_ext_with_flat_vols(market, extensions, layout, flat_vols)?;
        let precomp =
            TradeEvalPrecomp::build(&cam, &inf_curves, extensions, trades, exposure_times)?;

        let n_paths = config.n_paths;
        let state_dim = cam.state_dim();
        let (x0, sim_grid, exp_to_sim, states, numeraires) = {
            let grid = CgSimulationGrid::new(config, trades, exposure_times, &cam, &curves)?;
            let x0 = cam.initial_state();
            let (states, numeraires) = grid.simulate(&cam, &curves, &x0)?;
            (x0, grid.times, grid.exp_to_sim, states, numeraires)
        };

        // Exact analytical t = 0 netting-set MtM plus optional AMC Bermudan swaptions.
        let mut t0_mtm = T::zero();
        for (ti, tr) in trades.iter().enumerate() {
            t0_mtm += eval_trade_at_ext(
                &cam,
                &curves,
                tr,
                &precomp.entries[ti],
                0,
                0.0,
                &x0,
                |idx, _| Some(x0[idx]),
            );
        }
        let berm_grids = if let Some(pol) = frozen_policy {
            let (berm_t0, mtm_grid, cf_grid) = eval_frozen_policy_on_states(
                pol,
                &cam,
                &curves,
                &sim_grid,
                exposure_times,
                &exp_to_sim,
                n_paths,
                &states,
                &numeraires,
            );
            t0_mtm += berm_t0;
            Some((mtm_grid, cf_grid))
        } else if trades
            .iter()
            .any(|t| matches!(t, CgXvaTradeSpec::BermudanSwaption(_)))
        {
            let (berm_t0, mtm_grid, cf_grid) = evaluate_bermudan_trades_monolithic(
                market,
                extensions,
                &cam,
                &curves,
                trades,
                &sim_grid,
                exposure_times,
                &exp_to_sim,
                n_paths,
                &states,
                &numeraires,
            )?;
            t0_mtm += berm_t0;
            Some((mtm_grid, cf_grid))
        } else {
            None
        };

        let nt = exposure_times.len();
        let inv_np = T::from_f64(1.0 / n_paths as f64);

        let mut discounted_epe = Vec::with_capacity(nt);
        let mut discounted_ene = Vec::with_capacity(nt);
        let mut dynamic_im_profile = Vec::with_capacity(nt);

        let mut v_prev = vec![t0_mtm; n_paths];
        let mut v_curr = vec![T::zero(); n_paths];
        let mut dv_buf = vec![T::zero(); n_paths];

        let mut cva = T::zero();
        let mut dva = T::zero();
        let mut fca = T::zero();
        let mut fba = T::zero();
        let mut mva = T::zero();

        let mut sc_prev = T::one();
        let mut sb_prev = T::one();
        let mut prev_t = 0.0_f64;

        for (m, (&t_m, &sim_k)) in exposure_times.iter().zip(&exp_to_sim).enumerate() {
            let dt = t_m - prev_t;
            let mut sum_pos_disc = T::zero();
            let mut sum_neg_disc = T::zero();
            let mut sum_dv = T::zero();

            for p in 0..n_paths {
                let st_off = (sim_k * n_paths + p) * state_dim;
                let state_p = &states[st_off..st_off + state_dim];
                let n0 = numeraires[sim_k * n_paths + p];

                let mut v = T::zero();
                let mut cf = T::zero();
                for (ti, tr) in trades.iter().enumerate() {
                    v += eval_trade_at_ext(
                        &cam,
                        &curves,
                        tr,
                        &precomp.entries[ti],
                        m + 1,
                        t_m,
                        state_p,
                        |idx, ts| {
                            nearest_time_index(&sim_grid, ts)
                                .map(|rk| states[(rk * n_paths + p) * state_dim + idx])
                        },
                    );
                    if dt > 0.0 {
                        cf += eval_trade_cashflows_in_interval_ext(
                            &cam,
                            &curves,
                            tr,
                            &precomp.entries[ti],
                            prev_t,
                            t_m,
                            &sim_grid,
                            &states[p * state_dim..],
                            n_paths * state_dim,
                            &numeraires[p..],
                            n_paths,
                            n0,
                        );
                    }
                }
                if let Some((bm, bcf)) = &berm_grids {
                    v += bm[m * n_paths + p];
                    cf += bcf[m * n_paths + p];
                }

                v_curr[p] = v;
                // Clean P&L increment over (prev_t, t_m]: add back cashflows paid in (prev_t, t_m]
                // to eliminate ex-cashflow MtM jump spikes in dynamic IM/MVA.
                let dv = v + cf - v_prev[p];
                dv_buf[p] = dv;
                sum_dv += dv;

                let exposure = if let Some(h) = market.csa_threshold {
                    if v.val() > h.val() {
                        h
                    } else if v.val() < -h.val() {
                        -h
                    } else {
                        v
                    }
                } else {
                    v
                };

                if exposure.val() > 0.0 {
                    sum_pos_disc += exposure / n0;
                } else if exposure.val() < 0.0 {
                    sum_neg_disc -= exposure / n0;
                }
            }

            let disc_epe_m = sum_pos_disc * inv_np;
            let disc_ene_m = sum_neg_disc * inv_np;
            discounted_epe.push(disc_epe_m);
            discounted_ene.push(disc_ene_m);

            let (dim_m, mva_disc_im_m) = if dt > 0.0 && config.mpor_years > 0.0 {
                let scale = Q_99 * (config.mpor_years / dt).sqrt();
                match config.dim_mode {
                    MvaDimMode::UnconditionalGaussian => {
                        let mean_dv = sum_dv * inv_np;
                        let mut var_dv = T::zero();
                        for &dv in &dv_buf {
                            let centered = dv - mean_dv;
                            var_dv += centered * centered;
                        }
                        var_dv *= inv_np;
                        let dim = T::from_f64(scale) * safe_pos_sqrt(var_dv);
                        let df0 = curves[0].discount_factor(t_m);
                        (dim, dim * df0)
                    }
                    MvaDimMode::ConditionalRegression {
                        regression_degree,
                        basis_kind,
                        ridge_lambda,
                    } => {
                        let states_m =
                            &states[sim_k * n_paths * state_dim..(sim_k + 1) * n_paths * state_dim];
                        let n0_m = &numeraires[sim_k * n_paths..(sim_k + 1) * n_paths];
                        eval_conditional_regression_dim_generic(
                            states_m,
                            n_paths,
                            state_dim,
                            &dv_buf,
                            n0_m,
                            scale,
                            regression_degree,
                            basis_kind,
                            ridge_lambda,
                        )?
                    }
                }
            } else {
                (T::zero(), T::zero())
            };
            dynamic_im_profile.push(dim_m);

            let sc_curr = market.cpty_hazard.survival_probability(t_m);
            let sb_curr = market.own_hazard.survival_probability(t_m);

            if dt > 0.0 {
                let dt_t = T::from_f64(dt);
                cva += market.lgd_counterparty * sb_prev * (sc_prev - sc_curr) * disc_epe_m;
                dva += market.lgd_own * sc_prev * (sb_prev - sb_curr) * disc_ene_m;
                fca += market.funding_borrow_spread * sc_curr * sb_curr * dt_t * disc_epe_m;
                fba += market.funding_lend_spread * sc_curr * sb_curr * dt_t * disc_ene_m;
                mva += market.im_funding_spread * mva_disc_im_m * sc_curr * sb_curr * dt_t;
            }

            std::mem::swap(&mut v_prev, &mut v_curr);
            sc_prev = sc_curr;
            sb_prev = sb_curr;
            prev_t = t_m;
        }

        let total_xva = cva - dva + fca - fba + mva;
        if !total_xva.all_lanes_finite() || !cva.all_lanes_finite() || !mva.all_lanes_finite() {
            return Err(CamAmcCubeError::NonFiniteValue(
                "CG XVA valuation produced non-finite values".into(),
            ));
        }

        Ok(CgXvaValuation {
            exposure_times: exposure_times.to_vec(),
            discounted_epe,
            discounted_ene,
            dynamic_im_profile,
            t0_mtm,
            cva,
            dva,
            fca,
            fba,
            mva,
            total_xva,
        })
    })
}

pub(crate) struct TapeInputHandles {
    pub(crate) zero_rates: Vec<Vec<TapeVar<f64>>>,
    pub(crate) fx_spots: Vec<TapeVar<f64>>,
    pub(crate) ir_vols: Vec<TapeVar<f64>>,
    pub(crate) fx_vols: Vec<TapeVar<f64>>,
    pub(crate) cpty_hazard_rates: Vec<TapeVar<f64>>,
    pub(crate) own_hazard_rates: Vec<TapeVar<f64>>,
    pub(crate) funding_borrow_spread: TapeVar<f64>,
    pub(crate) funding_lend_spread: TapeVar<f64>,
    pub(crate) im_funding_spread: TapeVar<f64>,
}

pub(crate) fn register_tape_inputs(market: &CgXvaMarketInputs<f64>) -> TapeInputHandles {
    TapeScope::with_active(|tape| {
        let zero_rates: Vec<Vec<TapeVar<f64>>> = market
            .zero_curves
            .iter()
            .map(|c| c.zero_rates.iter().map(|&r| tape.input(r)).collect())
            .collect();
        let fx_spots: Vec<TapeVar<f64>> = market.fx_spots.iter().map(|&s| tape.input(s)).collect();
        let ir_vols: Vec<TapeVar<f64>> = market.ir_vols.iter().map(|&v| tape.input(v)).collect();
        let fx_vols: Vec<TapeVar<f64>> = market.fx_vols.iter().map(|&v| tape.input(v)).collect();
        let cpty_hazard_rates: Vec<TapeVar<f64>> = market
            .cpty_hazard
            .hazard_rates
            .iter()
            .map(|&h| tape.input(h))
            .collect();
        let own_hazard_rates: Vec<TapeVar<f64>> = market
            .own_hazard
            .hazard_rates
            .iter()
            .map(|&h| tape.input(h))
            .collect();
        let funding_borrow_spread = tape.input(market.funding_borrow_spread);
        let funding_lend_spread = tape.input(market.funding_lend_spread);
        let im_funding_spread = tape.input(market.im_funding_spread);
        TapeInputHandles {
            zero_rates,
            fx_spots,
            ir_vols,
            fx_vols,
            cpty_hazard_rates,
            own_hazard_rates,
            funding_borrow_spread,
            funding_lend_spread,
            im_funding_spread,
        }
    })
}

pub(crate) fn build_tv_market(
    market: &CgXvaMarketInputs<f64>,
    handles: &TapeInputHandles,
) -> CgXvaMarketInputs<TapeVar<f64>> {
    let tv_zero_curves: Vec<CgXvaZeroCurveSpec<TapeVar<f64>>> = market
        .zero_curves
        .iter()
        .zip(&handles.zero_rates)
        .map(|(spec, vars)| CgXvaZeroCurveSpec {
            ccy: spec.ccy.clone(),
            pillar_times: spec.pillar_times.clone(),
            zero_rates: vars.clone(),
        })
        .collect();
    CgXvaMarketInputs {
        reference_date: market.reference_date,
        zero_curves: tv_zero_curves,
        ir_reversions: market.ir_reversions.clone(),
        ir_vols: market.ir_vols.clone(),
        fx_spots: handles.fx_spots.clone(),
        fx_vols: market.fx_vols.clone(),
        correlation: market.correlation.clone(),
        cpty_hazard: CgXvaHazardCurveSpec {
            pillar_times: market.cpty_hazard.pillar_times.clone(),
            hazard_rates: handles.cpty_hazard_rates.clone(),
        },
        own_hazard: CgXvaHazardCurveSpec {
            pillar_times: market.own_hazard.pillar_times.clone(),
            hazard_rates: handles.own_hazard_rates.clone(),
        },
        lgd_counterparty: TapeVar::from_f64(market.lgd_counterparty),
        lgd_own: TapeVar::from_f64(market.lgd_own),
        funding_borrow_spread: handles.funding_borrow_spread,
        funding_lend_spread: handles.funding_lend_spread,
        im_funding_spread: handles.im_funding_spread,
        csa_threshold: market.csa_threshold.map(TapeVar::from_f64),
    }
}

pub(crate) fn extract_gradient_bundle_from_adjoints(
    adjoints: &[f64],
    handles: &TapeInputHandles,
) -> Result<CgXvaGradientBundle, CamAmcCubeError> {
    let grad = |v: TapeVar<f64>| -> f64 {
        if v.idx == CONST_IDX {
            0.0
        } else {
            adjoints.get(v.idx as usize).copied().unwrap_or(0.0)
        }
    };
    let d_zero_rates: Vec<Vec<f64>> = handles
        .zero_rates
        .iter()
        .map(|row| row.iter().map(|&v| grad(v)).collect())
        .collect();
    let d_fx_spots: Vec<f64> = handles.fx_spots.iter().map(|&v| grad(v)).collect();
    let d_ir_vols: Vec<f64> = handles.ir_vols.iter().map(|&v| grad(v)).collect();
    let d_fx_vols: Vec<f64> = handles.fx_vols.iter().map(|&v| grad(v)).collect();
    let d_cpty_hazard_rates: Vec<f64> =
        handles.cpty_hazard_rates.iter().map(|&v| grad(v)).collect();
    let d_own_hazard_rates: Vec<f64> = handles.own_hazard_rates.iter().map(|&v| grad(v)).collect();
    let d_funding_borrow_spread = grad(handles.funding_borrow_spread);
    let d_funding_lend_spread = grad(handles.funding_lend_spread);
    let d_im_funding_spread = grad(handles.im_funding_spread);

    let all_finite = d_zero_rates.iter().flatten().all(|x| x.is_finite())
        && d_fx_spots.iter().all(|x| x.is_finite())
        && d_ir_vols.iter().all(|x| x.is_finite())
        && d_fx_vols.iter().all(|x| x.is_finite())
        && d_cpty_hazard_rates.iter().all(|x| x.is_finite())
        && d_own_hazard_rates.iter().all(|x| x.is_finite())
        && d_funding_borrow_spread.is_finite()
        && d_funding_lend_spread.is_finite()
        && d_im_funding_spread.is_finite();
    if !all_finite {
        return Err(CamAmcCubeError::NonFiniteValue(
            "non-finite AAD gradient in CG XVA sensitivity sweep".into(),
        ));
    }

    Ok(CgXvaGradientBundle {
        d_zero_rates,
        d_fx_spots,
        d_ir_vols,
        d_fx_vols,
        d_cpty_hazard_rates,
        d_own_hazard_rates,
        d_funding_borrow_spread,
        d_funding_lend_spread,
        d_im_funding_spread,
    })
}

fn extract_gradient_bundle(
    adj: &AdjointResult,
    handles: &TapeInputHandles,
) -> Result<CgXvaGradientBundle, CamAmcCubeError> {
    extract_gradient_bundle_from_adjoints(&adj.adjoints, handles)
}

/// Computes `cva` and `total_xva` reverse-mode AAD gradients across all domestic/foreign
/// zero-curve pillars, FX spots, IR/FX volatilities, counterparty/own hazard pillars (`CS01`),
/// and funding spreads on a scoped [`ql_ad::ArenaTape`], always clearing the tape before returning.
pub fn try_compute_cg_xva_aad_greeks(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<f64>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
) -> Result<CgXvaSensitivityReport, CamAmcCubeError> {
    let guard = TapeScope::guard();
    let result = (|| -> Result<CgXvaSensitivityReport, CamAmcCubeError> {
        let handles = register_tape_inputs(market);
        let tv_market = build_tv_market(market, &handles);

        let tv_val = try_evaluate_cg_xva_with_vols(
            config,
            &tv_market,
            &handles.ir_vols,
            &handles.fx_vols,
            trades,
            exposure_times,
            None,
        )?;
        let tape_ops = TapeScope::with_active(|t| t.ops.len());

        let cva_adj = TapeScope::gradient_from(tv_val.cva);
        let tot_adj = TapeScope::gradient_from(tv_val.total_xva);
        let cva_gradients = extract_gradient_bundle(&cva_adj, &handles)?;
        let total_xva_gradients = extract_gradient_bundle(&tot_adj, &handles)?;

        let valuation = CgXvaValuation {
            exposure_times: tv_val.exposure_times,
            discounted_epe: tv_val.discounted_epe.iter().map(|v| v.val()).collect(),
            discounted_ene: tv_val.discounted_ene.iter().map(|v| v.val()).collect(),
            dynamic_im_profile: tv_val.dynamic_im_profile.iter().map(|v| v.val()).collect(),
            t0_mtm: tv_val.t0_mtm.val(),
            cva: tv_val.cva.val(),
            dva: tv_val.dva.val(),
            fca: tv_val.fca.val(),
            fba: tv_val.fba.val(),
            mva: tv_val.mva.val(),
            total_xva: tv_val.total_xva.val(),
        };

        Ok(CgXvaSensitivityReport {
            valuation,
            cva_gradients,
            total_xva_gradients,
            tape_ops,
        })
    })();

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
    result
}

/// Computes monolithic reverse-mode AAD sensitivities for `cva`, `total_xva`, and `t0_mtm`
/// with optional [`CgXvaMarketExtensions`] (piecewise LGM1F IR grids, `InfDk` inflation,
/// `CrLgm1f` credit) and optional par swaption vega conversion via
/// [`ql_models::LgmSwaptionVegaParConverter`].
pub fn try_compute_cg_xva_aad_greeks_with_extensions(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<f64>,
    extensions: &CgXvaMarketExtensions<f64>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
) -> Result<CgXvaExtendedSensitivityReport, CamAmcCubeError> {
    TapeScope::rollback_on_err(|| {
        validate_cg_inputs_ext(config, market, extensions, trades, exposure_times)?;
        let layout = VolParamLayout::build(market, extensions);
        let guard = TapeScope::guard();
        let result = (|| -> Result<CgXvaExtendedSensitivityReport, CamAmcCubeError> {
            let handles = register_extended_tape_inputs(market, extensions);
            let tv_market = build_tv_market(market, &handles.base);
            let tv_ext = build_tv_extensions(extensions, &handles);
            let flat_vols = handles.flat_vol_vars();

            let tv_val = try_evaluate_cg_xva_ext_with_flat_vols(
                config,
                &tv_market,
                &tv_ext,
                &layout,
                &flat_vols,
                trades,
                exposure_times,
                None,
            )?;
            let tape_ops = TapeScope::with_active(|t| t.ops.len());

            let cva_adj = TapeScope::gradient_from(tv_val.cva);
            let tot_adj = TapeScope::gradient_from(tv_val.total_xva);
            let t0_adj = TapeScope::gradient_from(tv_val.t0_mtm);
            let cva_gradients =
                extract_extended_gradient_bundle_from_adjoints(&cva_adj.adjoints, &handles)?;
            let total_xva_gradients =
                extract_extended_gradient_bundle_from_adjoints(&tot_adj.adjoints, &handles)?;
            let t0_mtm_gradients =
                extract_extended_gradient_bundle_from_adjoints(&t0_adj.adjoints, &handles)?;

            let valuation = CgXvaValuation {
                exposure_times: tv_val.exposure_times,
                discounted_epe: tv_val.discounted_epe.iter().map(|v| v.val()).collect(),
                discounted_ene: tv_val.discounted_ene.iter().map(|v| v.val()).collect(),
                dynamic_im_profile: tv_val.dynamic_im_profile.iter().map(|v| v.val()).collect(),
                t0_mtm: tv_val.t0_mtm.val(),
                cva: tv_val.cva.val(),
                dva: tv_val.dva.val(),
                fca: tv_val.fca.val(),
                fba: tv_val.fba.val(),
                mva: tv_val.mva.val(),
                total_xva: tv_val.total_xva.val(),
            };

            Ok(CgXvaExtendedSensitivityReport {
                valuation,
                cva_gradients,
                total_xva_gradients,
                t0_mtm_gradients,
                par_swaption_vegas: None,
                tape_ops,
            })
        })();

        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
        let mut report = result?;
        if !extensions.swaption_vega_par_specs.is_empty() {
            report.par_swaption_vegas = Some(try_convert_ir_par_swaption_vegas_ext(
                market,
                extensions,
                &report.cva_gradients,
                &report.total_xva_gradients,
                &report.t0_mtm_gradients,
                &extensions.swaption_vega_par_specs,
            )?);
        }
        Ok(report)
    })
}

// ---------------------------------------------------------------------------
// Bermudan Swaption Basis Projection & Frozen Danskin LSMC Policy
// ---------------------------------------------------------------------------

fn bermudan_underlying_swap(berm: &CamBermudanSwaption, ex_idx: usize) -> CamVanillaSwap<f64> {
    let ex_t = berm.exercise_times[ex_idx];
    let start_time = berm.swap_start_times.as_ref().map_or(ex_t, |s| s[ex_idx]);
    let (mut payment_times, mut accruals) = (Vec::new(), Vec::new());
    for (&tp, &tau) in berm.payment_times.iter().zip(&berm.accruals) {
        if tp > start_time + time_tol(tp) {
            payment_times.push(tp);
            accruals.push(tau);
        }
    }
    CamVanillaSwap {
        ccy_idx: berm.ccy_idx,
        notional: berm.notional,
        fixed_rate: berm.fixed_rate,
        start_time,
        payment_times,
        accruals,
        is_payer: berm.is_payer,
    }
}

fn bermudan_feature_indices<T: Real>(cam: &CrossAssetModel<T>, ccy_idx: usize) -> Vec<usize> {
    if ccy_idx == 0 {
        vec![cam.ir_state_idx(0)]
    } else {
        vec![
            cam.ir_state_idx(0),
            cam.ir_state_idx(ccy_idx),
            cam.fx_state_idx(ccy_idx - 1),
        ]
    }
}

/// Symmetric standardized polynomial ridge-projection operator
/// $\Pi = \frac{1}{P} \Psi (\frac{1}{P} \Psi^\top \Psi + \lambda D)^{-1} \Psi^\top$.
#[derive(Clone, Debug)]
pub(crate) struct PrimalBasisProjection {
    n_paths: usize,
    nb: usize,
    psi: Vec<f64>,
    lower: Vec<f64>,
}

impl PrimalBasisProjection {
    #[allow(clippy::too_many_arguments)]
    fn fit_from_states(
        states_f64: &[f64],
        sim_k: usize,
        n_paths: usize,
        state_dim: usize,
        feat_indices: &[usize],
        max_degree: usize,
        kind: CamAmcBasisKind,
        ridge_lambda: f64,
    ) -> Result<Self, CamAmcCubeError> {
        let fd = feat_indices.len();
        let inv_p = 1.0 / n_paths as f64;
        let (mut means, mut vars, mut stds, mut active) =
            (vec![0.0; fd], vec![0.0; fd], vec![1.0; fd], vec![false; fd]);
        for p in 0..n_paths {
            let off = (sim_k * n_paths + p) * state_dim;
            for (j, &idx) in feat_indices.iter().enumerate() {
                means[j] += states_f64[off + idx];
            }
        }
        for m in &mut means {
            *m *= inv_p;
        }
        for p in 0..n_paths {
            let off = (sim_k * n_paths + p) * state_dim;
            for (j, &idx) in feat_indices.iter().enumerate() {
                let d = states_f64[off + idx] - means[j];
                vars[j] += d * d;
            }
        }
        for j in 0..fd {
            if vars[j] * inv_p > 1e-24 {
                stds[j] = (vars[j] * inv_p).sqrt();
                active[j] = true;
            }
        }

        let multi_indices = generate_multi_indices(fd, max_degree, &active);
        let nb = multi_indices.len();
        let stride = max_degree + 1;
        let mut poly_1d = vec![0.0; fd * stride];
        let mut psi = vec![0.0; n_paths * nb];
        let mut gram = vec![0.0; nb * nb];

        for p in 0..n_paths {
            let off = (sim_k * n_paths + p) * state_dim;
            for (j, &idx) in feat_indices.iter().enumerate() {
                let sl = &mut poly_1d[j * stride..(j + 1) * stride];
                if active[j] {
                    eval_poly_1d(
                        (states_f64[off + idx] - means[j]) / stds[j],
                        max_degree,
                        kind,
                        sl,
                    );
                } else {
                    sl[0] = 1.0;
                }
            }
            let row = &mut psi[p * nb..(p + 1) * nb];
            for (b, midx) in multi_indices.iter().enumerate() {
                let mut prod = 1.0;
                for (j, &deg) in midx.iter().enumerate() {
                    if deg > 0 {
                        prod *= poly_1d[j * stride + deg];
                    }
                }
                row[b] = prod;
            }
            for i in 0..nb {
                for j in 0..=i {
                    gram[i * nb + j] += row[i] * row[j];
                }
            }
        }
        for i in 0..nb {
            for j in 0..=i {
                let v = gram[i * nb + j] * inv_p;
                gram[i * nb + j] = v;
                gram[j * nb + i] = v;
            }
        }

        let base_ridge = ridge_lambda.max(1e-12);
        let mut rg = vec![0.0; nb * nb];
        let lower = [1.0, 1e2, 1e4, 1e6]
            .into_iter()
            .find_map(|scale| {
                rg.copy_from_slice(&gram);
                for i in 1..nb {
                    rg[i * nb + i] += base_ridge * scale;
                }
                dense_cholesky_factor(&rg, nb, 1e-18).ok()
            })
            .ok_or_else(|| {
                CamAmcCubeError::SingularRegression(
                    "CG-XVA Bermudan Gram matrix remained non-positive-definite".into(),
                )
            })?;
        Ok(Self {
            n_paths,
            nb,
            psi,
            lower,
        })
    }

    pub(crate) fn project<T: Real>(&self, values: &[T]) -> Vec<T> {
        let inv_p = T::from_f64(1.0 / self.n_paths as f64);
        let mut rhs = vec![T::zero(); self.nb];
        for (p, &val) in values.iter().enumerate().take(self.n_paths) {
            let row = &self.psi[p * self.nb..(p + 1) * self.nb];
            for (b, &phi_b) in row.iter().enumerate() {
                rhs[b] += T::from_f64(phi_b) * val;
            }
        }
        for r in &mut rhs {
            *r *= inv_p;
        }
        let beta = dense_cholesky_solve_f64_lower(&self.lower, &rhs, self.nb);
        let mut out = vec![T::zero(); self.n_paths];
        for (p, slot) in out.iter_mut().enumerate().take(self.n_paths) {
            let row = &self.psi[p * self.nb..(p + 1) * self.nb];
            let mut acc = T::zero();
            for (b, &phi_b) in row.iter().enumerate() {
                acc += T::from_f64(phi_b) * beta[b];
            }
            *slot = acc;
        }
        out
    }
}

#[derive(Clone, Debug)]
pub(crate) struct FittedBermudanPolicy {
    pub(crate) trade_idx: usize,
    pub(crate) settlement: BermudanSettlement,
    pub(crate) ex_swaps: Vec<CamVanillaSwap<f64>>,
    pub(crate) ex_times: Vec<f64>,
    pub(crate) ex_sim_indices: Vec<usize>,
    pub(crate) intrinsic_def_f64: Vec<f64>,
    pub(crate) tau_star: Vec<Option<usize>>,
    pub(crate) exp_projections: Vec<Option<PrimalBasisProjection>>,
    pub(crate) exp_tail_stop: Vec<Option<Vec<Option<usize>>>>,
    pub(crate) exp_u_hat: Vec<Option<Vec<f64>>>,
}

/// Pre-fitted Pass-1 LSMC exercise boundaries and basis projections for all
/// [`CamBermudanSwaption`] trades in a netting set.
#[derive(Clone, Debug)]
pub struct CgXvaFrozenBermudanPolicy {
    pub(crate) n_paths: usize,
    pub(crate) exposure_times: Vec<f64>,
    pub(crate) policies: Vec<FittedBermudanPolicy>,
}

impl CgXvaFrozenBermudanPolicy {
    /// Number of Bermudan swaption trades captured by this frozen policy.
    pub fn num_bermudan_trades(&self) -> usize {
        self.policies.len()
    }
}

fn validate_frozen_policy(
    config: &CgXvaConfig,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
    policy: &CgXvaFrozenBermudanPolicy,
) -> Result<(), CamAmcCubeError> {
    if policy.n_paths != config.n_paths
        || policy.exposure_times.len() != exposure_times.len()
        || policy
            .exposure_times
            .iter()
            .zip(exposure_times)
            .any(|(a, b)| (a - b).abs() > time_tol(a.abs().max(b.abs())))
    {
        return Err(CamAmcCubeError::InvalidConfiguration(
            "frozen Bermudan policy does not match config.n_paths or exposure_times".into(),
        ));
    }
    let berm_specs: Vec<(usize, &CamBermudanSwaption)> = trades
        .iter()
        .enumerate()
        .filter_map(|(i, t)| match t {
            CgXvaTradeSpec::BermudanSwaption(b) => Some((i, b)),
            _ => None,
        })
        .collect();
    if berm_specs.len() != policy.policies.len()
        || berm_specs
            .iter()
            .zip(&policy.policies)
            .any(|(&(ti, b), pol)| {
                pol.trade_idx != ti
                    || pol.settlement != b.settlement
                    || pol.ex_times.len() != b.exercise_times.len()
                    || pol
                        .ex_times
                        .iter()
                        .zip(&b.exercise_times)
                        .any(|(a, c)| (a - c).abs() > time_tol(a.abs().max(c.abs())))
                    || pol.ex_swaps.first().is_some_and(|s| s.ccy_idx != b.ccy_idx)
            })
    {
        return Err(CamAmcCubeError::InvalidConfiguration(
            "frozen Bermudan policy does not match Bermudan trades in netting set".into(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_single_bermudan_policy(
    trade_idx: usize,
    berm: &CamBermudanSwaption,
    cam: &CrossAssetModel<f64>,
    curves: &[ZeroCurve<f64>],
    sim_grid: &[f64],
    exposure_times: &[f64],
    exp_to_sim: &[usize],
    n_paths: usize,
    states_f64: &[f64],
    numeraires_f64: &[f64],
) -> Result<(FittedBermudanPolicy, f64, Vec<f64>), CamAmcCubeError> {
    let (n_ex, nt, state_dim) = (
        berm.exercise_times.len(),
        exposure_times.len(),
        cam.state_dim(),
    );
    let ex_swaps: Vec<_> = (0..n_ex)
        .map(|j| bermudan_underlying_swap(berm, j))
        .collect();
    let ex_sim_indices: Vec<usize> = berm
        .exercise_times
        .iter()
        .map(|&t| find_time_idx(sim_grid, t))
        .collect::<Result<_, _>>()?;
    let last_ex_sim_k = *ex_sim_indices.last().unwrap();
    let feat_indices = bermudan_feature_indices(cam, berm.ccy_idx);

    struct BermDate {
        sim_k: usize,
        ex_idx: Option<usize>,
        exp_indices: Vec<usize>,
    }
    let mut date_map: Vec<BermDate> = ex_sim_indices
        .iter()
        .enumerate()
        .map(|(j, &sim_k)| BermDate {
            sim_k,
            ex_idx: Some(j),
            exp_indices: Vec::new(),
        })
        .collect();
    for (m, (&t, &sim_k)) in exposure_times.iter().zip(exp_to_sim).enumerate() {
        if t <= time_tol(0.0) || sim_k > last_ex_sim_k {
            continue;
        }
        if let Some(d) = date_map.iter_mut().find(|d| d.sim_k == sim_k) {
            d.exp_indices.push(m);
        } else {
            date_map.push(BermDate {
                sim_k,
                ex_idx: None,
                exp_indices: vec![m],
            });
        }
    }
    date_map.sort_by_key(|d| d.sim_k);

    let mut intrinsic_def = vec![0.0; n_ex * n_paths];
    for j in 0..n_ex {
        let (sim_k, t_ex) = (ex_sim_indices[j], berm.exercise_times[j]);
        for p in 0..n_paths {
            let off = (sim_k * n_paths + p) * state_dim;
            let pv = eval_vanilla_swap_at(
                cam,
                curves,
                &ex_swaps[j],
                t_ex,
                &states_f64[off..off + state_dim],
                |_, _| None,
            );
            intrinsic_def[j * n_paths + p] = pv / numeraires_f64[sim_k * n_paths + p];
        }
    }

    let mut v_next = vec![0.0; n_paths];
    let mut tail_stop: Vec<Option<usize>> = vec![None; n_paths];
    let mut ex_triggered = vec![false; n_ex * n_paths];
    let mut exp_projections: Vec<Option<PrimalBasisProjection>> = vec![None; nt];
    let mut exp_tail_stop: Vec<Option<Vec<Option<usize>>>> = vec![None; nt];
    let mut exp_u_hat: Vec<Option<Vec<f64>>> = vec![None; nt];

    for d in date_map.iter().rev() {
        let need_cont = match d.ex_idx {
            Some(j) => j + 1 < n_ex,
            None => !d.exp_indices.is_empty(),
        };
        let proj = if need_cont {
            Some(PrimalBasisProjection::fit_from_states(
                states_f64,
                d.sim_k,
                n_paths,
                state_dim,
                &feat_indices,
                berm.regression_degree,
                berm.basis_kind,
                berm.ridge_lambda,
            )?)
        } else {
            None
        };
        let u_hat = proj.as_ref().map(|pr| pr.project(&v_next));
        if let (Some(pr), Some(uh)) = (proj.as_ref(), u_hat.as_ref()) {
            for &m in &d.exp_indices {
                exp_projections[m] = Some(pr.clone());
                exp_tail_stop[m] = Some(tail_stop.clone());
                exp_u_hat[m] = Some(uh.clone());
            }
        }
        if let Some(j) = d.ex_idx {
            for p in 0..n_paths {
                let intr = intrinsic_def[j * n_paths + p];
                let cont = u_hat.as_ref().map_or(0.0, |uh| uh[p].max(0.0));
                if intr > 0.0 && intr >= cont {
                    ex_triggered[j * n_paths + p] = true;
                    v_next[p] = intr;
                    tail_stop[p] = Some(j);
                }
            }
        }
    }

    let mut tau_star = vec![None; n_paths];
    let mut t0_sum = 0.0;
    for p in 0..n_paths {
        for j in 0..n_ex {
            if ex_triggered[j * n_paths + p] {
                tau_star[p] = Some(j);
                t0_sum += intrinsic_def[j * n_paths + p];
                break;
            }
        }
    }
    let t0_mtm = t0_sum / n_paths as f64;

    let mut mtm_grid = vec![0.0; nt * n_paths];
    for (m, (&t_m, &sim_k)) in exposure_times.iter().zip(exp_to_sim).enumerate() {
        if t_m <= time_tol(0.0) {
            mtm_grid[m * n_paths..(m + 1) * n_paths].fill(t0_mtm);
            continue;
        }
        for p in 0..n_paths {
            let val = if let Some(j_star) = tau_star[p].filter(|&j| ex_sim_indices[j] <= sim_k) {
                if matches!(berm.settlement, BermudanSettlement::Physical) {
                    let off = (sim_k * n_paths + p) * state_dim;
                    eval_vanilla_swap_at(
                        cam,
                        curves,
                        &ex_swaps[j_star],
                        t_m,
                        &states_f64[off..off + state_dim],
                        |ccy, ts| {
                            nearest_time_index(sim_grid, ts).map(|rk| {
                                states_f64[(rk * n_paths + p) * state_dim + cam.ir_state_idx(ccy)]
                            })
                        },
                    )
                } else {
                    0.0
                }
            } else if let Some(uh) = exp_u_hat[m].as_ref() {
                numeraires_f64[sim_k * n_paths + p] * uh[p].max(0.0)
            } else {
                0.0
            };
            mtm_grid[m * n_paths + p] = val;
        }
    }

    Ok((
        FittedBermudanPolicy {
            trade_idx,
            settlement: berm.settlement,
            ex_swaps,
            ex_times: berm.exercise_times.clone(),
            ex_sim_indices,
            intrinsic_def_f64: intrinsic_def,
            tau_star,
            exp_projections,
            exp_tail_stop,
            exp_u_hat,
        },
        t0_mtm,
        mtm_grid,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_frozen_policy_on_states<T: Real>(
    frozen: &CgXvaFrozenBermudanPolicy,
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    sim_grid: &[f64],
    exposure_times: &[f64],
    exp_to_sim: &[usize],
    n_paths: usize,
    states: &[T],
    numeraires: &[T],
) -> (T, Vec<T>, Vec<T>) {
    let (nt, state_dim) = (exposure_times.len(), cam.state_dim());
    let inv_np = T::from_f64(1.0 / n_paths as f64);
    let mut total_t0 = T::zero();
    let mut total_mtm = vec![T::zero(); nt * n_paths];
    let mut total_cf = vec![T::zero(); nt * n_paths];

    for pol in &frozen.policies {
        let n_ex = pol.ex_times.len();
        let mut intrinsic_def = vec![T::zero(); n_ex * n_paths];
        for j in 0..n_ex {
            let (sim_k, t_ex) = (pol.ex_sim_indices[j], pol.ex_times[j]);
            for p in 0..n_paths {
                let off = (sim_k * n_paths + p) * state_dim;
                let pv = eval_vanilla_swap_at(
                    cam,
                    curves,
                    &pol.ex_swaps[j],
                    t_ex,
                    &states[off..off + state_dim],
                    |_, _| None,
                );
                intrinsic_def[j * n_paths + p] = pv / numeraires[sim_k * n_paths + p];
            }
        }
        let mut t0_sum = T::zero();
        for (p, &tau) in pol.tau_star.iter().enumerate() {
            if let Some(j_star) = tau {
                t0_sum += intrinsic_def[j_star * n_paths + p];
            }
        }
        let t0_b = t0_sum * inv_np;
        total_t0 += t0_b;

        let mut prev_t = 0.0_f64;
        for (m, (&t_m, &sim_k)) in exposure_times.iter().zip(exp_to_sim).enumerate() {
            if t_m <= time_tol(0.0) {
                for p in 0..n_paths {
                    total_mtm[m * n_paths + p] += t0_b;
                }
                prev_t = t_m;
                continue;
            }
            let projected = match (
                pol.exp_projections[m].as_ref(),
                pol.exp_tail_stop[m].as_ref(),
            ) {
                (Some(proj), Some(ts)) => {
                    let targets: Vec<T> = ts
                        .iter()
                        .enumerate()
                        .map(|(p, &opt_j)| {
                            opt_j.map_or(T::zero(), |j| intrinsic_def[j * n_paths + p])
                        })
                        .collect();
                    Some(proj.project(&targets))
                }
                _ => None,
            };
            for p in 0..n_paths {
                let val = if let Some(j_star) =
                    pol.tau_star[p].filter(|&j| pol.ex_sim_indices[j] <= sim_k)
                {
                    let t_ex = pol.ex_times[j_star];
                    let n0_m = numeraires[sim_k * n_paths + p];
                    match pol.settlement {
                        BermudanSettlement::Physical => {
                            let cf = eval_vanilla_swap_cashflows_in_interval(
                                cam,
                                curves,
                                &pol.ex_swaps[j_star],
                                prev_t.max(t_ex),
                                t_m,
                                sim_grid,
                                &states[p * state_dim..],
                                n_paths * state_dim,
                                &numeraires[p..],
                                n_paths,
                                n0_m,
                            );
                            total_cf[m * n_paths + p] += cf;
                            let off = (sim_k * n_paths + p) * state_dim;
                            eval_vanilla_swap_at(
                                cam,
                                curves,
                                &pol.ex_swaps[j_star],
                                t_m,
                                &states[off..off + state_dim],
                                |ccy, ts| {
                                    nearest_time_index(sim_grid, ts).map(|rk| {
                                        states
                                            [(rk * n_paths + p) * state_dim + cam.ir_state_idx(ccy)]
                                    })
                                },
                            )
                        }
                        BermudanSettlement::CashSettled => {
                            if time_in_interval(t_ex, prev_t, t_m) {
                                total_cf[m * n_paths + p] +=
                                    intrinsic_def[j_star * n_paths + p] * n0_m;
                            }
                            T::zero()
                        }
                    }
                } else if let Some(uh) = projected.as_ref() {
                    if uh[p].val() > 0.0 {
                        numeraires[sim_k * n_paths + p] * uh[p]
                    } else {
                        T::zero()
                    }
                } else {
                    T::zero()
                };
                total_mtm[m * n_paths + p] += val;
            }
            prev_t = t_m;
        }
    }
    (total_t0, total_mtm, total_cf)
}

pub(crate) fn primal_market<T: Real>(m: &CgXvaMarketInputs<T>) -> CgXvaMarketInputs<f64> {
    CgXvaMarketInputs {
        reference_date: m.reference_date,
        zero_curves: m
            .zero_curves
            .iter()
            .map(|c| CgXvaZeroCurveSpec {
                ccy: c.ccy.clone(),
                pillar_times: c.pillar_times.clone(),
                zero_rates: c.zero_rates.iter().map(|x| x.val()).collect(),
            })
            .collect(),
        ir_reversions: m.ir_reversions.clone(),
        ir_vols: m.ir_vols.clone(),
        fx_spots: m.fx_spots.iter().map(|x| x.val()).collect(),
        fx_vols: m.fx_vols.clone(),
        correlation: m.correlation.clone(),
        cpty_hazard: CgXvaHazardCurveSpec {
            pillar_times: m.cpty_hazard.pillar_times.clone(),
            hazard_rates: m.cpty_hazard.hazard_rates.iter().map(|x| x.val()).collect(),
        },
        own_hazard: CgXvaHazardCurveSpec {
            pillar_times: m.own_hazard.pillar_times.clone(),
            hazard_rates: m.own_hazard.hazard_rates.iter().map(|x| x.val()).collect(),
        },
        lgd_counterparty: m.lgd_counterparty.val(),
        lgd_own: m.lgd_own.val(),
        funding_borrow_spread: m.funding_borrow_spread.val(),
        funding_lend_spread: m.funding_lend_spread.val(),
        im_funding_spread: m.im_funding_spread.val(),
        csa_threshold: m.csa_threshold.map(|x| x.val()),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_bermudan_trades_monolithic<T: Real>(
    market: &CgXvaMarketInputs<T>,
    extensions: &CgXvaMarketExtensions<T>,
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    trades: &[CgXvaTradeSpec],
    sim_grid: &[f64],
    exposure_times: &[f64],
    exp_to_sim: &[usize],
    n_paths: usize,
    states: &[T],
    numeraires: &[T],
) -> Result<(T, Vec<T>, Vec<T>), CamAmcCubeError> {
    let m_f64 = primal_market(market);
    let ext_f64 = extensions.primal_extensions();
    let (curves_f64, _, cam_f64) = build_curves_and_cam_ext(&m_f64, &ext_f64)?;
    let states_f64: Vec<f64> = states.iter().map(|x| x.val()).collect();
    let numeraires_f64: Vec<f64> = numeraires.iter().map(|x| x.val()).collect();
    let mut policies = Vec::new();
    for (idx, tr) in trades.iter().enumerate() {
        if let CgXvaTradeSpec::BermudanSwaption(b) = tr {
            let (pol, _, _) = fit_single_bermudan_policy(
                idx,
                b,
                &cam_f64,
                &curves_f64,
                sim_grid,
                exposure_times,
                exp_to_sim,
                n_paths,
                &states_f64,
                &numeraires_f64,
            )?;
            policies.push(pol);
        }
    }
    let frozen = CgXvaFrozenBermudanPolicy {
        n_paths,
        exposure_times: exposure_times.to_vec(),
        policies,
    };
    Ok(eval_frozen_policy_on_states(
        &frozen,
        cam,
        curves,
        sim_grid,
        exposure_times,
        exp_to_sim,
        n_paths,
        states,
        numeraires,
    ))
}

/// Event times and independent draws shared by valuation, policy fitting
/// and the scalar and SIMD checkpoint sweeps. Streaming paths need no state cube.
pub(crate) struct CgSimulationGrid<T: Real> {
    pub(crate) times: Vec<f64>,
    pub(crate) exp_to_sim: Vec<usize>,
    pub(crate) propagator: Option<CrossAssetStepPropagator<T>>,
    pub(crate) step_ranks: Vec<usize>,
    pub(crate) total_dim: usize,
    pub(crate) max_rank: usize,
    pub(crate) draws: Vec<f64>,
    n_paths: usize,
}

impl<T: Real> CgSimulationGrid<T> {
    pub(crate) fn new(
        config: &CgXvaConfig,
        trades: &[CgXvaTradeSpec],
        exposure_times: &[f64],
        cam: &CrossAssetModel<T>,
        curves: &[ZeroCurve<T>],
    ) -> Result<Self, CamAmcCubeError> {
        let sim_grid = build_sim_grid(trades, exposure_times);
        Self::from_sim_grid(config, sim_grid, exposure_times, cam, curves)
    }

    pub(crate) fn from_sim_grid(
        config: &CgXvaConfig,
        sim_grid: Vec<f64>,
        exposure_times: &[f64],
        cam: &CrossAssetModel<T>,
        curves: &[ZeroCurve<T>],
    ) -> Result<Self, CamAmcCubeError> {
        let exp_to_sim = exposure_times
            .iter()
            .map(|&t| find_time_idx(&sim_grid, t))
            .collect::<Result<_, _>>()?;
        let refs: Vec<&dyn YieldTermStructure<T>> = curves
            .iter()
            .map(|c| c as &dyn YieldTermStructure<T>)
            .collect();
        let propagator = (sim_grid.len() >= 2)
            .then(|| CrossAssetStepPropagator::new(cam, &refs, &sim_grid))
            .transpose()?;
        let step_ranks: Vec<_> = propagator
            .iter()
            .flat_map(|p| p.steps())
            .map(|s| s.active_rank)
            .collect();
        let total_dim = step_ranks
            .iter()
            .copied()
            .try_fold(0usize, usize::checked_add)
            .ok_or(CubeError::DimensionOverflow)?;
        let max_rank = step_ranks.iter().copied().max().unwrap_or(0);
        let n_paths = config.n_paths;
        let draws = pregenerate_normal_draws(
            &step_ranks,
            total_dim,
            n_paths,
            config.seed,
            config.path_generator,
        )?;
        Ok(Self {
            times: sim_grid,
            exp_to_sim,
            propagator,
            step_ranks,
            total_dim,
            max_rank,
            draws,
            n_paths,
        })
    }

    pub(crate) fn simulate(
        &self,
        cam: &CrossAssetModel<T>,
        curves: &[ZeroCurve<T>],
        initial: &[T],
    ) -> Result<(Vec<T>, Vec<T>), CamAmcCubeError> {
        let (n_sim, n_paths, dim) = (self.times.len(), self.n_paths, cam.state_dim());
        let mut states = path_buffer(n_sim, n_paths, dim, T::zero())?;
        let mut numeraires = path_buffer(n_sim, n_paths, 1, T::one())?;
        for path in states[..n_paths * dim].chunks_exact_mut(dim) {
            path.copy_from_slice(initial);
        }
        let Some(prop) = &self.propagator else {
            return Ok((states, numeraires));
        };
        let z0_idx = cam.ir_state_idx(0);
        let mut curr = vec![T::zero(); dim];
        let mut next = vec![T::zero(); dim];
        let mut shocks = vec![T::zero(); self.max_rank];
        for p in 0..n_paths {
            curr.copy_from_slice(initial);
            let mut cursor = p * self.total_dim;
            for (k, &rank) in self.step_ranks.iter().enumerate() {
                for (z, &r) in shocks[..rank]
                    .iter_mut()
                    .zip(&self.draws[cursor..cursor + rank])
                {
                    *z = T::from_f64(r);
                }
                cursor += rank;
                prop.step(k).advance(&curr, &shocks[..rank], &mut next);
                let node = (k + 1) * n_paths + p;
                states[node * dim..(node + 1) * dim].copy_from_slice(&next);
                numeraires[node] = cam.ir[0].numeraire(&curves[0], self.times[k + 1], next[z0_idx]);
                std::mem::swap(&mut curr, &mut next);
            }
        }
        Ok((states, numeraires))
    }
}

/// Fits the Pass-1 LSMC optimal exercise policy and basis projections in `f64` for all
/// [`CamBermudanSwaption`] trades in `trades`.
pub fn try_fit_frozen_bermudan_policy(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<f64>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
) -> Result<CgXvaFrozenBermudanPolicy, CamAmcCubeError> {
    validate_cg_inputs(config, market, trades, exposure_times)?;
    let (curves, cam) = build_curves_and_cam(market)?;
    let grid = CgSimulationGrid::new(config, trades, exposure_times, &cam, &curves)?;
    let (states, numeraires) = grid.simulate(&cam, &curves, &cam.initial_state())?;
    let CgSimulationGrid {
        times: sim_grid,
        exp_to_sim,
        ..
    } = grid;
    let mut policies = Vec::new();
    for (idx, tr) in trades.iter().enumerate() {
        if let CgXvaTradeSpec::BermudanSwaption(b) = tr {
            let (pol, _, _) = fit_single_bermudan_policy(
                idx,
                b,
                &cam,
                &curves,
                &sim_grid,
                exposure_times,
                &exp_to_sim,
                config.n_paths,
                &states,
                &numeraires,
            )?;
            policies.push(pol);
        }
    }
    Ok(CgXvaFrozenBermudanPolicy {
        n_paths: config.n_paths,
        exposure_times: exposure_times.to_vec(),
        policies,
    })
}

/// Evaluates CG-XVA over generic `T: Real` holding all [`CamBermudanSwaption`] exercise
/// decisions and basis projections frozen to `policy` (wrapped in [`TapeScope::rollback_on_err`]).
pub fn try_evaluate_cg_xva_with_frozen_policy<T: Real>(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<T>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
    policy: &CgXvaFrozenBermudanPolicy,
) -> Result<CgXvaValuation<T>, CamAmcCubeError> {
    try_evaluate_cg_xva_inner(config, market, trades, exposure_times, Some(policy))
}
