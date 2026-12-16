//! Computation-Graph XVA Valuation and Reverse-Mode AAD Sensitivity Engine
//! (`OREAnalytics` `orea/engine/xvaenginecg.hpp`).
//!
//! Evolves [`ql_models::CrossAssetStepPropagator`] over pre-generated Gaussian draws
//! (`PhiloxRng` or `QuantLibBurleySobol`) under the domestic `LGM1F` numeraire
//! $N_0(t, z_0)$, computes bilateral CVA, DVA, FCA, FBA, and dynamic MVA proxy over
//! generic `T: Real`, and computes exact reverse-mode AAD sensitivities on
//! [`ql_ad::ArenaTape`] via [`ql_ad::TapeScope::guard`].

use crate::cam_amc_cube::{
    BermudanSettlement, CamAmcBasisKind, CamAmcBermudanSwaption, CamAmcCubeError,
    CamConstNotionalXccyFixedFloat, CamFxForward, CamPathGenerator, CamVanillaSwap, XccyLegKind,
};
use crate::cg_xva_checkpoint::{
    CgXvaCheckpointedSensitivityReport, CgXvaParPullback,
    try_compute_cg_xva_checkpointed_aad_greeks,
    try_compute_cg_xva_checkpointed_aad_greeks_with_ift,
};
use crate::cube::CubeError;
use ql_ad::{AdjointResult, CONST_IDX, Real, TapeScope, TapeVar};
use ql_curves::{YieldTermStructure, ZeroCurve};
use ql_mc::{MAX_SOBOL_DIMENSION, PhiloxRng, QuantLibBurleySobol};
use ql_models::{CrossAssetModel, CrossAssetStepPropagator, FxBsComponent, IrLgm1fParametrization};
use ql_time::Date;

pub(crate) const Q_99: f64 = 2.326_347_874_040_840_8;
const TIME_DEDUP_REL_TOL: f64 = 1e-12;
const TIME_LOOKUP_REL_TOL: f64 = 1e-10;
const MAX_REGRESSION_DEGREE: usize = 8;

#[inline]
pub(crate) fn time_tol(t: f64) -> f64 {
    TIME_DEDUP_REL_TOL * (1.0 + t.abs())
}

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
}

/// Configuration for [`CgXvaEngine`].
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaConfig {
    pub n_paths: usize,
    pub seed: u64,
    pub path_generator: CamPathGenerator,
    /// Margin period of risk $\Delta t_{\text{mpor}}$ (years) used by the dynamic MVA proxy.
    pub mpor_years: f64,
}

impl Default for CgXvaConfig {
    fn default() -> Self {
        Self {
            n_paths: 512,
            seed: 0x2026_0601_u64,
            path_generator: CamPathGenerator::PhiloxAntithetic,
            mpor_years: 10.0 / 252.0,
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
/// with respect to all market, credit, and funding inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaGradientBundle {
    /// $\partial \mathrm{XVA} / \partial z_{c, j}$ per currency `c` and zero pillar `j`.
    pub d_zero_rates: Vec<Vec<f64>>,
    /// $\partial \mathrm{XVA} / \partial S_{\mathrm{FX}, f}$ per foreign currency `f`.
    pub d_fx_spots: Vec<f64>,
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
}

// ---------------------------------------------------------------------------
// Validation, Grid Construction, and Pre-Generated Gaussian Draws
// ---------------------------------------------------------------------------

pub(crate) fn validate_schedule(
    start_time: f64,
    payment_times: &[f64],
    accruals: &[f64],
    label: &str,
) -> Result<(), CamAmcCubeError> {
    if !start_time.is_finite() || start_time < 0.0 {
        return Err(CamAmcCubeError::InvalidTrade(format!(
            "{label}: start_time must be finite and >= 0"
        )));
    }
    if payment_times.is_empty() || payment_times.len() != accruals.len() {
        return Err(CamAmcCubeError::InvalidTrade(format!(
            "{label}: payment_times and accruals must be non-empty with equal length"
        )));
    }
    if payment_times
        .iter()
        .any(|t| !t.is_finite() || *t <= start_time)
        || payment_times.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(CamAmcCubeError::InvalidTrade(format!(
            "{label}: payment_times must be finite, strictly increasing, and > start_time"
        )));
    }
    if accruals.iter().any(|a| !a.is_finite() || *a <= 0.0) {
        return Err(CamAmcCubeError::InvalidTrade(format!(
            "{label}: accruals must be finite and strictly positive"
        )));
    }
    Ok(())
}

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
        || b.exercise_times.windows(2).any(|w| w[1] <= w[0])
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
    validate_schedule(
        b.exercise_times[0],
        &b.payment_times,
        &b.accruals,
        "CamBermudanSwaption",
    )?;
    let last_pay = *b.payment_times.last().unwrap();
    let last_ex = *b.exercise_times.last().unwrap();
    if last_pay <= last_ex + time_tol(last_pay) {
        return Err(CamAmcCubeError::InvalidTrade(
            "CamBermudanSwaption last exercise time must precede final payment time".into(),
        ));
    }
    if let Some(starts) = &b.swap_start_times {
        if starts.len() != b.exercise_times.len() {
            return Err(CamAmcCubeError::InvalidTrade(
                "CamBermudanSwaption swap_start_times length must match exercise_times".into(),
            ));
        }
        for (&ex_t, &st_t) in b.exercise_times.iter().zip(starts) {
            if !st_t.is_finite() || st_t < ex_t || last_pay <= st_t + time_tol(last_pay) {
                return Err(CamAmcCubeError::InvalidTrade(
                    "CamBermudanSwaption swap_start_times must satisfy exercise_time <= swap_start < final payment"
                        .into(),
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_cg_inputs<T: Real>(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<T>,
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
    if exposure_times.is_empty()
        || exposure_times.iter().any(|t| !t.is_finite() || *t < 0.0)
        || exposure_times.windows(2).any(|w| w[1] <= w[0])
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
        }
    }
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
            CgXvaTradeSpec::FxForward(_) => {}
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
        }
    }
    times.sort_by(f64::total_cmp);
    times.dedup_by(|a, b| (*a - *b).abs() <= time_tol(a.abs().max(b.abs())));
    times
}

pub(crate) fn find_time_idx(grid: &[f64], t: f64) -> Result<usize, CamAmcCubeError> {
    let pos = grid.partition_point(|&g| g < t);
    let tol = TIME_LOOKUP_REL_TOL * (1.0 + t.abs());
    let right = (pos < grid.len()).then(|| (pos, (grid[pos] - t).abs()));
    let left = (pos > 0).then(|| (pos - 1, (grid[pos - 1] - t).abs()));
    let best = match (left, right) {
        (Some((li, ld)), Some((ri, rd))) => {
            if ld <= rd {
                Some((li, ld))
            } else {
                Some((ri, rd))
            }
        }
        (Some(l), None) => Some(l),
        (None, Some(r)) => Some(r),
        (None, None) => None,
    };
    if let Some((idx, dist)) = best
        && dist <= tol
    {
        return Ok(idx);
    }
    Err(CamAmcCubeError::InvalidConfiguration(format!(
        "time {t} missing from CG simulation grid"
    )))
}

fn scramble_seed_u32(seed: u64) -> u32 {
    let folded = (seed ^ (seed >> 32)) as u32;
    if folded == 0 { 1 } else { folded }
}

/// Pre-generates standard normal draws of shape `[n_paths][total_step_rank]` in pure `f64`
/// so reverse-mode AAD records only differentiable market operations.
pub(crate) fn pregenerate_normal_draws(
    step_ranks: &[usize],
    n_paths: usize,
    seed: u64,
    generator: CamPathGenerator,
) -> Result<Vec<f64>, CamAmcCubeError> {
    let total_dim: usize = step_ranks.iter().sum();
    if total_dim == 0 {
        return Ok(Vec::new());
    }
    let mut draws = vec![0.0_f64; n_paths * total_dim];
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

#[inline]
fn fx_spot_for_ccy<T: Real>(cam: &CrossAssetModel<T>, state: &[T], ccy_idx: usize) -> T {
    if ccy_idx == 0 {
        T::one()
    } else {
        state[cam.fx_state_idx(ccy_idx - 1)].exp()
    }
}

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
fn eval_xccy_leg_pv<T: Real>(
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

pub(crate) fn eval_trade_at<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    trade: &CgXvaTradeSpec,
    t_m: f64,
    state: &[T],
    mut z_at_reset: impl FnMut(usize, f64) -> Option<T>,
) -> T {
    match trade {
        CgXvaTradeSpec::VanillaSwap(s) => {
            eval_vanilla_swap_at(cam, curves, s, t_m, state, z_at_reset)
        }
        CgXvaTradeSpec::FxForward(f) => {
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
        CgXvaTradeSpec::ConstNotionalXccy(x) => {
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
                |ts| z_at_reset(0, ts),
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
                |ts| z_at_reset(x.foreign_ccy_idx, ts),
            );
            let diff = s_fx * for_pv - dom_pv;
            if x.receive_foreign_leg { diff } else { -diff }
        }
        // Bermudan swaptions are path-dependent AMC trades evaluated by `cg_xva_checkpoint`.
        CgXvaTradeSpec::BermudanSwaption(_) => T::zero(),
    }
}

pub(crate) fn build_curves_and_cam<T: Real>(
    market: &CgXvaMarketInputs<T>,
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
            T::from_f64(market.ir_vols[c]),
        )?);
    }
    let mut fx_comps = Vec::with_capacity(n_ccy - 1);
    for f in 0..(n_ccy - 1) {
        fx_comps.push(FxBsComponent::constant(
            market.fx_spots[f],
            T::from_f64(market.fx_vols[f]),
        )?);
    }
    let corr_t: Vec<Vec<T>> = market
        .correlation
        .iter()
        .map(|row| row.iter().map(|&v| T::from_f64(v)).collect())
        .collect();
    let cam = CrossAssetModel::try_ir_fx(ir_comps, fx_comps, corr_t)?;
    Ok((curves, cam))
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

pub(crate) fn try_evaluate_cg_xva_inner<T: Real>(
    config: &CgXvaConfig,
    market: &CgXvaMarketInputs<T>,
    trades: &[CgXvaTradeSpec],
    exposure_times: &[f64],
    frozen_policy: Option<&CgXvaFrozenBermudanPolicy>,
) -> Result<CgXvaValuation<T>, CamAmcCubeError> {
    TapeScope::rollback_on_err(|| {
        validate_cg_inputs(config, market, trades, exposure_times)?;
        if let Some(pol) = frozen_policy {
            validate_frozen_policy(config, trades, exposure_times, pol)?;
        }

        let (curves, cam) = build_curves_and_cam(market)?;

        let sim_grid = build_sim_grid(trades, exposure_times);
        let exp_to_sim: Vec<usize> = exposure_times
            .iter()
            .map(|&t| find_time_idx(&sim_grid, t))
            .collect::<Result<_, _>>()?;

        let curve_refs: Vec<&dyn YieldTermStructure<T>> = curves
            .iter()
            .map(|c| c as &dyn YieldTermStructure<T>)
            .collect();

        let propagator = if sim_grid.len() >= 2 {
            Some(CrossAssetStepPropagator::new(&cam, &curve_refs, &sim_grid)?)
        } else {
            None
        };

        let n_sim = sim_grid.len();
        let n_paths = config.n_paths;
        let state_dim = cam.state_dim();
        let x0 = cam.initial_state();
        let z0_idx = cam.ir_state_idx(0);

        let mut states = vec![T::zero(); n_sim * n_paths * state_dim];
        let mut numeraires = vec![T::one(); n_sim * n_paths];
        for p in 0..n_paths {
            let off = p * state_dim;
            states[off..off + state_dim].copy_from_slice(&x0);
        }

        if let Some(prop) = &propagator {
            let step_ranks: Vec<usize> = prop.steps().iter().map(|s| s.active_rank).collect();
            let total_dim: usize = step_ranks.iter().sum();
            let max_rank = step_ranks.iter().copied().max().unwrap_or(0);
            let draws =
                pregenerate_normal_draws(&step_ranks, n_paths, config.seed, config.path_generator)?;

            let mut z_buf = vec![T::zero(); max_rank];
            let mut curr = vec![T::zero(); state_dim];
            let mut next = vec![T::zero(); state_dim];

            for p in 0..n_paths {
                curr.copy_from_slice(&x0);
                let mut cursor = p * total_dim;
                for (k, &rank) in step_ranks.iter().enumerate() {
                    for r in 0..rank {
                        z_buf[r] = T::from_f64(draws[cursor + r]);
                    }
                    cursor += rank;
                    prop.step(k).advance(&curr, &z_buf[..rank], &mut next);
                    let t_next = sim_grid[k + 1];
                    let off = ((k + 1) * n_paths + p) * state_dim;
                    states[off..off + state_dim].copy_from_slice(&next);
                    numeraires[(k + 1) * n_paths + p] =
                        cam.ir[0].numeraire(&curves[0], t_next, next[z0_idx]);
                    std::mem::swap(&mut curr, &mut next);
                }
            }
        }

        // Exact analytical t = 0 netting-set MtM plus optional AMC Bermudan swaptions.
        let mut t0_mtm = T::zero();
        for tr in trades {
            t0_mtm += eval_trade_at(&cam, &curves, tr, 0.0, &x0, |_, _| Some(T::zero()));
        }
        let berm_mtm = if let Some(pol) = frozen_policy {
            let (berm_t0, grid) = eval_frozen_policy_on_states(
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
            Some(grid)
        } else if trades
            .iter()
            .any(|t| matches!(t, CgXvaTradeSpec::BermudanSwaption(_)))
        {
            let (berm_t0, grid) = evaluate_bermudan_trades_monolithic(
                market,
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
            Some(grid)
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
                for tr in trades {
                    v += eval_trade_at(&cam, &curves, tr, t_m, state_p, |ccy, ts| {
                        find_time_idx(&sim_grid, ts).ok().map(|rk| {
                            let roff = (rk * n_paths + p) * state_dim + cam.ir_state_idx(ccy);
                            states[roff]
                        })
                    });
                }
                if let Some(bm) = &berm_mtm {
                    v += bm[m * n_paths + p];
                }

                v_curr[p] = v;
                let dv = v - v_prev[p];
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

            // Dynamic IM proxy: 99% MPOR Gaussian scaling of pathwise MtM increments.
            let dim_m = if dt > 0.0 && config.mpor_years > 0.0 {
                let mean_dv = sum_dv * inv_np;
                let mut var_dv = T::zero();
                for &dv in &dv_buf {
                    let centered = dv - mean_dv;
                    var_dv += centered * centered;
                }
                var_dv *= inv_np;
                let scale = Q_99 * (config.mpor_years / dt).sqrt();
                T::from_f64(scale) * safe_pos_sqrt(var_dv)
            } else {
                T::zero()
            };
            dynamic_im_profile.push(dim_m);

            let sc_curr = market.cpty_hazard.survival_probability(t_m);
            let sb_curr = market.own_hazard.survival_probability(t_m);

            if dt > 0.0 {
                let dt_t = T::from_f64(dt);
                let df0 = curves[0].discount_factor(t_m);
                cva += market.lgd_counterparty * sb_prev * (sc_prev - sc_curr) * disc_epe_m;
                dva += market.lgd_own * sc_prev * (sb_prev - sb_curr) * disc_ene_m;
                fca += market.funding_borrow_spread * sc_curr * sb_curr * dt_t * disc_epe_m;
                fba += market.funding_lend_spread * sc_curr * sb_curr * dt_t * disc_ene_m;
                mva += market.im_funding_spread * dim_m * df0 * sc_curr * sb_curr * dt_t;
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
    let d_cpty_hazard_rates: Vec<f64> =
        handles.cpty_hazard_rates.iter().map(|&v| grad(v)).collect();
    let d_own_hazard_rates: Vec<f64> = handles.own_hazard_rates.iter().map(|&v| grad(v)).collect();
    let d_funding_borrow_spread = grad(handles.funding_borrow_spread);
    let d_funding_lend_spread = grad(handles.funding_lend_spread);
    let d_im_funding_spread = grad(handles.im_funding_spread);

    let all_finite = d_zero_rates.iter().flatten().all(|x| x.is_finite())
        && d_fx_spots.iter().all(|x| x.is_finite())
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
/// zero-curve pillars, FX spots, counterparty/own hazard pillars (`CS01`), and funding
/// spreads on a scoped [`ql_ad::ArenaTape`], always clearing the tape before returning.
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

        let tv_val = try_evaluate_cg_xva(config, &tv_market, trades, exposure_times)?;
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

fn generate_multi_indices(dim: usize, max_degree: usize, active: &[bool]) -> Vec<Vec<usize>> {
    fn rec(c: usize, rem: usize, active: &[bool], cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if c == active.len() {
            out.push(cur.clone());
            return;
        }
        let lim = if active[c] { rem } else { 0 };
        for d in 0..=lim {
            cur[c] = d;
            rec(c + 1, rem - d, active, cur, out);
        }
        cur[c] = 0;
    }
    let (mut cur, mut out) = (vec![0usize; dim], Vec::new());
    rec(0, max_degree, active, &mut cur, &mut out);
    out
}

fn eval_poly_1d_f64(z: f64, max_deg: usize, kind: CamAmcBasisKind, out: &mut [f64]) {
    out[0] = 1.0;
    if max_deg == 0 {
        return;
    }
    match kind {
        CamAmcBasisKind::Monomial => {
            let mut pow = 1.0;
            for slot in out.iter_mut().take(max_deg + 1).skip(1) {
                pow *= z;
                *slot = pow;
            }
        }
        CamAmcBasisKind::Chebyshev => {
            let u = 0.5 * z;
            out[1] = u;
            let (mut p2, mut p1, two_u) = (1.0, u, 2.0 * u);
            for slot in out.iter_mut().take(max_deg + 1).skip(2) {
                let tn = two_u * p1 - p2;
                *slot = tn;
                p2 = p1;
                p1 = tn;
            }
        }
        CamAmcBasisKind::Hermite => {
            out[1] = z;
            let (mut p2, mut p1, mut fact) = (1.0, z, 1.0_f64);
            for (n, slot) in out.iter_mut().enumerate().take(max_deg + 1).skip(2) {
                let nf = n as f64;
                let hn = z * p1 - (nf - 1.0) * p2;
                fact *= nf;
                *slot = hn / fact.sqrt();
                p2 = p1;
                p1 = hn;
            }
        }
    }
}

fn cholesky_factor_f64(mat: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut lower = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = mat[i * n + j];
            for k in 0..j {
                sum -= lower[i * n + k] * lower[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    return None;
                }
                lower[i * n + i] = sum.sqrt();
            } else {
                lower[i * n + j] = sum / lower[j * n + j];
            }
        }
    }
    Some(lower)
}

fn cholesky_solve_generic<T: Real>(lower: &[f64], rhs: &[T], n: usize) -> Vec<T> {
    let mut y = vec![T::zero(); n];
    for i in 0..n {
        let mut s = rhs[i];
        for k in 0..i {
            s -= T::from_f64(lower[i * n + k]) * y[k];
        }
        y[i] = s / T::from_f64(lower[i * n + i]);
    }
    let mut x = vec![T::zero(); n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= T::from_f64(lower[k * n + i]) * x[k];
        }
        x[i] = s / T::from_f64(lower[i * n + i]);
    }
    x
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
                    eval_poly_1d_f64(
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
        let lower = [1.0, 1e2, 1e4, 1e6]
            .into_iter()
            .find_map(|scale| {
                let mut rg = gram.clone();
                for i in 1..nb {
                    rg[i * nb + i] += base_ridge * scale;
                }
                cholesky_factor_f64(&rg, nb)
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
        let beta = cholesky_solve_generic(&self.lower, &rhs, self.nb);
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
    pub(crate) tau_star: Vec<Option<usize>>,
    pub(crate) exp_projections: Vec<Option<PrimalBasisProjection>>,
    pub(crate) exp_tail_stop: Vec<Option<Vec<Option<usize>>>>,
    pub(crate) exp_u_hat: Vec<Option<Vec<f64>>>,
}

/// Pre-fitted Pass-1 LSMC exercise boundaries and basis projections for all
/// [`CamBermudanSwaption`] trades in a netting set.
#[derive(Clone, Debug)]
pub struct CgXvaFrozenBermudanPolicy {
    n_paths: usize,
    exposure_times: Vec<f64>,
    policies: Vec<FittedBermudanPolicy>,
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

    #[derive(Clone, Copy)]
    struct BermDate {
        sim_k: usize,
        ex_idx: Option<usize>,
        exp_idx: Option<usize>,
    }
    let mut date_map: Vec<BermDate> = ex_sim_indices
        .iter()
        .enumerate()
        .map(|(j, &sim_k)| BermDate {
            sim_k,
            ex_idx: Some(j),
            exp_idx: None,
        })
        .collect();
    for (m, (&t, &sim_k)) in exposure_times.iter().zip(exp_to_sim).enumerate() {
        if t <= time_tol(0.0) || sim_k > last_ex_sim_k {
            continue;
        }
        if let Some(d) = date_map.iter_mut().find(|d| d.sim_k == sim_k) {
            d.exp_idx = Some(m);
        } else {
            date_map.push(BermDate {
                sim_k,
                ex_idx: None,
                exp_idx: Some(m),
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
            None => d.exp_idx.is_some(),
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
        if let (Some(m), Some(pr), Some(uh)) = (d.exp_idx, proj.clone(), u_hat.clone()) {
            exp_projections[m] = Some(pr);
            exp_tail_stop[m] = Some(tail_stop.clone());
            exp_u_hat[m] = Some(uh);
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
                            find_time_idx(sim_grid, ts).ok().map(|rk| {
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
fn eval_frozen_policy_on_states<T: Real>(
    frozen: &CgXvaFrozenBermudanPolicy,
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    sim_grid: &[f64],
    exposure_times: &[f64],
    exp_to_sim: &[usize],
    n_paths: usize,
    states: &[T],
    numeraires: &[T],
) -> (T, Vec<T>) {
    let (nt, state_dim) = (exposure_times.len(), cam.state_dim());
    let inv_np = T::from_f64(1.0 / n_paths as f64);
    let mut total_t0 = T::zero();
    let mut total_mtm = vec![T::zero(); nt * n_paths];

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

        for (m, (&t_m, &sim_k)) in exposure_times.iter().zip(exp_to_sim).enumerate() {
            if t_m <= time_tol(0.0) {
                for p in 0..n_paths {
                    total_mtm[m * n_paths + p] += t0_b;
                }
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
                    if matches!(pol.settlement, BermudanSettlement::Physical) {
                        let off = (sim_k * n_paths + p) * state_dim;
                        eval_vanilla_swap_at(
                            cam,
                            curves,
                            &pol.ex_swaps[j_star],
                            t_m,
                            &states[off..off + state_dim],
                            |ccy, ts| {
                                find_time_idx(sim_grid, ts).ok().map(|rk| {
                                    states[(rk * n_paths + p) * state_dim + cam.ir_state_idx(ccy)]
                                })
                            },
                        )
                    } else {
                        T::zero()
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
        }
    }
    (total_t0, total_mtm)
}

fn primal_market<T: Real>(m: &CgXvaMarketInputs<T>) -> CgXvaMarketInputs<f64> {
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
fn evaluate_bermudan_trades_monolithic<T: Real>(
    market: &CgXvaMarketInputs<T>,
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    trades: &[CgXvaTradeSpec],
    sim_grid: &[f64],
    exposure_times: &[f64],
    exp_to_sim: &[usize],
    n_paths: usize,
    states: &[T],
    numeraires: &[T],
) -> Result<(T, Vec<T>), CamAmcCubeError> {
    let m_f64 = primal_market(market);
    let (curves_f64, cam_f64) = build_curves_and_cam(&m_f64)?;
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_all_paths_f64(
    cam: &CrossAssetModel<f64>,
    curves: &[ZeroCurve<f64>],
    propagator: Option<&CrossAssetStepPropagator<f64>>,
    sim_grid: &[f64],
    step_ranks: &[usize],
    total_dim: usize,
    max_rank: usize,
    draws: &[f64],
    n_paths: usize,
) -> (Vec<f64>, Vec<f64>) {
    let (n_sim, state_dim) = (sim_grid.len(), cam.state_dim());
    let (x0, z0_idx) = (cam.initial_state(), cam.ir_state_idx(0));
    let mut states = vec![0.0_f64; n_sim * n_paths * state_dim];
    let mut numeraires = vec![1.0_f64; n_sim * n_paths];
    for p in 0..n_paths {
        states[p * state_dim..(p + 1) * state_dim].copy_from_slice(&x0);
    }
    if let Some(prop) = propagator {
        let (mut curr, mut next, mut z_buf) = (
            vec![0.0; state_dim],
            vec![0.0; state_dim],
            vec![0.0; max_rank],
        );
        for p in 0..n_paths {
            curr.copy_from_slice(&x0);
            let mut cursor = p * total_dim;
            for (k, &rank) in step_ranks.iter().enumerate() {
                z_buf[..rank].copy_from_slice(&draws[cursor..cursor + rank]);
                cursor += rank;
                prop.step(k).advance(&curr, &z_buf[..rank], &mut next);
                let off = ((k + 1) * n_paths + p) * state_dim;
                states[off..off + state_dim].copy_from_slice(&next);
                numeraires[(k + 1) * n_paths + p] =
                    cam.ir[0].numeraire(&curves[0], sim_grid[k + 1], next[z0_idx]);
                std::mem::swap(&mut curr, &mut next);
            }
        }
    }
    (states, numeraires)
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
    let sim_grid = build_sim_grid(trades, exposure_times);
    let exp_to_sim: Vec<usize> = exposure_times
        .iter()
        .map(|&t| find_time_idx(&sim_grid, t))
        .collect::<Result<_, _>>()?;
    let refs: Vec<&dyn YieldTermStructure<f64>> = curves
        .iter()
        .map(|c| c as &dyn YieldTermStructure<f64>)
        .collect();
    let prop = (sim_grid.len() >= 2)
        .then(|| CrossAssetStepPropagator::new(&cam, &refs, &sim_grid))
        .transpose()?;
    let step_ranks: Vec<usize> = prop.as_ref().map_or_else(Vec::new, |p| {
        p.steps().iter().map(|s| s.active_rank).collect()
    });
    let total_dim: usize = step_ranks.iter().sum();
    let max_rank = step_ranks.iter().copied().max().unwrap_or(0);
    let draws = if prop.is_some() {
        pregenerate_normal_draws(
            &step_ranks,
            config.n_paths,
            config.seed,
            config.path_generator,
        )?
    } else {
        Vec::new()
    };
    let (states, numeraires) = simulate_all_paths_f64(
        &cam,
        &curves,
        prop.as_ref(),
        &sim_grid,
        &step_ranks,
        total_dim,
        max_rank,
        &draws,
        config.n_paths,
    );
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
