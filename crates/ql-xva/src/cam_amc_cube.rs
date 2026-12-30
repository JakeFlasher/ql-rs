//! Multi-currency ORE-style Cross-Asset Exposure Cube and out-of-sample 2-pass
//! American Monte Carlo (`AMC`) valuation engine (`CrossAssetAmcCubeEngine`).
//!
//! States are evolved under the domestic `LGM1F` numeraire measure $\mathbb{Q}^{N_0}$
//! via [`ql_models::CrossAssetStepPropagator`], where
//! $$N_0(t, z_0) = \frac{1}{P_0(0, t)} \exp\!\left(H_0(t)\, z_0 + \tfrac{1}{2} H_0(t)^2 \zeta_0(t)\right).$$
//! All backward LSMC regressions project numeraire-deflated values $U(t) = V(t) / N_0(t)$
//! onto standardized cross-asset polynomial bases with ridge regularization, then recover
//! undiscounted domestic horizon MtM via $V(t) = N_0(t, z_0(t)) \cdot \hat{U}(t, X_t)$.

use crate::cube::{CubeError, NettingSetSwap, NpvCube, path_buffer, valid_exposure_times};
use crate::metrics::{
    BilateralFundingSpec, BilateralXvaReport, CsaTerms, ExposureSum, StepXvaWeights,
    XvaCloseOutConvention, exposure_mean, split_csa, valid_survival_curve,
};
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_instruments::{ResolvedVanillaSwap, SwapType};
use ql_math::quadrature::gauss_legendre;
use ql_math::sample_moments::AntitheticStats;
use ql_mc::{MAX_SOBOL_DIMENSION, PhiloxRng, QuantLibBurleySobol};
use ql_models::{
    CrossAssetCurveProvider, CrossAssetError, CrossAssetModel, CrossAssetStepPropagator,
};
use ql_scripting::{
    CompiledDslProgram, DslExpr, DslStmt, ScriptDomainError, ScriptDslProgram,
    evaluate_compiled_dsl_path,
};
use ql_time::{Date, DayCounter};
use std::collections::HashMap;
use thiserror::Error;

#[derive(Clone, Copy)]
struct DynCurveRef<'a, T: Real>(&'a dyn YieldTermStructure<T>);

impl<T: Real> YieldTermStructure<T> for DynCurveRef<'_, T> {
    #[inline]
    fn reference_date(&self) -> Date {
        self.0.reference_date()
    }
    #[inline]
    fn discount_factor(&self, t: f64) -> T {
        self.0.discount_factor(t)
    }
    #[inline]
    fn zero_rate(&self, t: f64) -> T {
        self.0.zero_rate(t)
    }
    #[inline]
    fn instantaneous_forward(&self, t: f64) -> T {
        self.0.instantaneous_forward(t)
    }
    #[inline]
    fn integration_knots(&self) -> &[f64] {
        self.0.integration_knots()
    }
    #[inline]
    fn forward_rate(&self, d1: Date, d2: Date, dc: DayCounter) -> T {
        self.0.forward_rate(d1, d2, dc)
    }
}

const TIME_DEDUP_REL_TOL: f64 = 1e-12;
const TIME_LOOKUP_REL_TOL: f64 = 1e-10;

#[inline]
pub(crate) fn time_tol(t: f64) -> f64 {
    TIME_DEDUP_REL_TOL * (1.0 + t.abs())
}

#[inline]
pub(crate) fn same_sim_time(a: f64, b: f64) -> bool {
    (a - b).abs() <= time_tol(a.abs().max(b.abs()))
}

#[inline]
fn canonical_f64_bits(x: f64) -> u64 {
    if x == 0.0 {
        0.0_f64.to_bits()
    } else {
        x.to_bits()
    }
}

/// Errors returned by [`CrossAssetAmcCubeEngine`], [`compute_cam_numeraire_xva`], and
/// [`analytical_t0_trade_value`].
#[derive(Clone, Debug, Error, PartialEq)]
pub enum CamAmcCubeError {
    #[error(transparent)]
    CrossAsset(#[from] CrossAssetError),
    #[error(transparent)]
    ScriptDomain(#[from] ScriptDomainError),
    #[error(transparent)]
    Cube(#[from] CubeError),
    #[error("QMC generator error: {0}")]
    Qmc(String),
    #[error("invalid CAM AMC cube configuration: {0}")]
    InvalidConfiguration(String),
    #[error("invalid CAM trade specification: {0}")]
    InvalidTrade(String),
    #[error("singular AMC regression system: {0}")]
    SingularRegression(String),
    #[error("non-finite value encountered: {0}")]
    NonFiniteValue(String),
}

/// Storage convention for [`NpvCube`] values produced by [`CrossAssetAmcCubeEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CamCubeValueMode {
    /// Undiscounted domestic horizon mark-to-market $V(t_m, X_{t_m})$.
    /// Directly compatible with `compute_xva`, `compute_bilateral_xva`, and `solve_anticipated_bsde_xva`.
    UndiscountedDomesticMtm,
    /// Numeraire-deflated domestic mark-to-market $V(t_m, X_{t_m}) / N_0(t_m, z_0(t_m))$.
    NumeraireDeflatedDomestic,
}

/// Polynomial basis family used for AMC backward continuation regressions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CamAmcBasisKind {
    /// Standardized multivariate monomials $z_1^{\alpha_1} \cdots z_d^{\alpha_d}$.
    Monomial,
    /// Standardized Chebyshev polynomials of the first kind $T_n(z / 2)$.
    Chebyshev,
    /// Orthonormalized probabilists' Hermite polynomials $He_n(z) / \sqrt{n!}$.
    Hermite,
}

/// Gaussian path driver for [`CrossAssetAmcCubeEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CamPathGenerator {
    /// Counter-based Philox-4x32-10 normals with exact antithetic pairing.
    PhiloxAntithetic,
    /// Independent Owen/Burley-scrambled Joe-Kuo D6 Sobol quasi-Monte Carlo.
    SobolQmc,
}

/// Market curve bundle for [`CrossAssetAmcCubeEngine`], supplying one IR discount curve per
/// model currency and optional inflation curves matching `cam.inf`.
pub struct CamMarketData<'a, T: Real = f64> {
    pub ir_curves: Vec<&'a dyn YieldTermStructure<T>>,
    pub inflation_curves: Vec<&'a dyn YieldTermStructure<T>>,
}

impl<'a, T: Real> CamMarketData<'a, T> {
    pub fn from_ir_curves(ir_curves: Vec<&'a dyn YieldTermStructure<T>>) -> Self {
        Self {
            ir_curves,
            inflation_curves: Vec::new(),
        }
    }

    pub fn with_inflation_curves(
        mut self,
        inflation_curves: Vec<&'a dyn YieldTermStructure<T>>,
    ) -> Self {
        self.inflation_curves = inflation_curves;
        self
    }

    #[inline]
    fn ir_curve(&self, ccy_idx: usize) -> DynCurveRef<'a, T> {
        DynCurveRef(self.ir_curves[ccy_idx])
    }

    #[inline]
    fn inf_curve(&self, inf_idx: usize) -> DynCurveRef<'a, T> {
        DynCurveRef(self.inflation_curves[inf_idx])
    }
}

impl<T: Real> CrossAssetCurveProvider<T> for CamMarketData<'_, T> {
    #[inline]
    fn num_ir_curves(&self) -> usize {
        self.ir_curves.len()
    }

    #[inline]
    fn ir_discount_factor(&self, ccy_idx: usize, t: f64) -> T {
        self.ir_curves[ccy_idx].discount_factor(t)
    }

    fn ir_log_discount_ratio(&self, ccy_idx: usize, start: f64, ds: T, end: f64, dt: T) -> T {
        self.ir_curves
            .ir_log_discount_ratio(ccy_idx, start, ds, end, dt)
    }
}

/// Configuration for [`CrossAssetAmcCubeEngine`].
#[derive(Clone, Debug, PartialEq)]
pub struct CamAmcCubeConfig {
    pub n_paths: usize,
    pub n_train_paths: usize,
    pub valuation_seed: u64,
    pub training_seed: u64,
    pub path_generator: CamPathGenerator,
    pub value_mode: CamCubeValueMode,
    pub basis_kind: CamAmcBasisKind,
    pub regression_degree: usize,
    pub ridge_lambda: f64,
}

impl Default for CamAmcCubeConfig {
    fn default() -> Self {
        Self {
            n_paths: 2_048,
            n_train_paths: 2_048,
            valuation_seed: 0x2026_0501_u64,
            training_seed: 0x9E37_79B9_7F4A_7C15_u64,
            path_generator: CamPathGenerator::PhiloxAntithetic,
            value_mode: CamCubeValueMode::UndiscountedDomesticMtm,
            basis_kind: CamAmcBasisKind::Chebyshev,
            regression_degree: 2,
            ridge_lambda: 1e-8,
        }
    }
}

impl CamAmcCubeConfig {
    pub fn with_paths(mut self, n_paths: usize, n_train_paths: usize) -> Self {
        self.n_paths = n_paths;
        self.n_train_paths = n_train_paths;
        self
    }

    /// Stochastic regressions require distinct effective streams. Sobol uses
    /// the XOR of the two 32-bit halves, with zero remapped to one.
    pub fn with_seeds(mut self, valuation_seed: u64, training_seed: u64) -> Self {
        self.valuation_seed = valuation_seed;
        self.training_seed = training_seed;
        self
    }

    pub fn with_path_generator(mut self, path_generator: CamPathGenerator) -> Self {
        self.path_generator = path_generator;
        self
    }

    pub fn with_value_mode(mut self, value_mode: CamCubeValueMode) -> Self {
        self.value_mode = value_mode;
        self
    }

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

/// Coupon leg type for cross-currency swaps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum XccyLegKind<T: Real = f64> {
    Fixed { rate: T },
    Floating { spread: T },
}

/// Exercise settlement convention for [`CamAmcBermudanSwaption`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BermudanSettlement {
    /// Exercising enters the underlying co-terminal swap, creating post-exercise swap exposure.
    Physical,
    /// Exercising settles intrinsic value in cash at the exercise date with zero subsequent exposure.
    CashSettled,
}

/// Final-fixing gain treatment when a [`CamAmcFxTarf`] reaches its target cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TarfCapMode {
    /// Positive gain on the knock-out fixing is capped at `max(target - accrued, 0)`.
    Capped,
    /// Full positive gain on the knock-out fixing is paid before termination.
    Full,
    /// No positive gain is paid on the knock-out fixing once the breach occurs.
    NoFinalGain,
}

/// Mapping from a Savine DSL asset index to a [`CrossAssetModel`] state component.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CamDslAssetBinding {
    /// Equity spot $S_{\mathrm{eq}, k}(t) = \exp(s_k(t))$.
    Equity(usize),
    /// FX spot $S_{\mathrm{FX}, j}(t) = \exp(x_j(t))$ (foreign currency `j + 1` in domestic units).
    Fx(usize),
    /// Instantaneous short rate $r_c(t, z_c(t))$ in currency `c`.
    IrShortRate(usize),
    /// Dodgson-Kainth CPI index level $I_k(t) = I_k(0) \cdot (I_k(t)/I_k(0))$.
    InflationIndex(usize),
    /// Conditional Schwartz commodity forward $F_{\mathrm{com}, k}(t, T; z_{\mathrm{com}})$.
    CommodityForward {
        com_idx: usize,
        initial_forward: f64,
        maturity: f64,
    },
}

/// Single-currency fixed-vs-floating swap valued analytically on `CrossAssetModel` state $z_c(t)$,
/// converted to domestic currency via $S_{\mathrm{FX}, c-1}(t)$ when `ccy_idx >= 1`.
#[derive(Clone, Debug, PartialEq)]
pub struct CamVanillaSwap<T: Real = f64> {
    pub ccy_idx: usize,
    pub notional: T,
    pub fixed_rate: T,
    pub start_time: f64,
    pub payment_times: Vec<f64>,
    pub accruals: Vec<f64>,
    pub is_payer: bool,
}

impl<T: Real> CamVanillaSwap<T> {
    /// Builds a domestic [`CamVanillaSwap`] from a legacy [`NettingSetSwap`].
    pub fn from_netting_set_swap(swap: &NettingSetSwap, ccy_idx: usize) -> Self {
        let accruals = if swap.accruals.len() == swap.payment_times.len() {
            swap.accruals.clone()
        } else {
            (0..swap.payment_times.len())
                .map(|i| swap.accruals.get(i).copied().unwrap_or(1.0))
                .collect()
        };
        Self {
            ccy_idx,
            notional: T::from_f64(swap.notional),
            fixed_rate: T::from_f64(swap.fixed_rate),
            start_time: 0.0,
            payment_times: swap.payment_times.clone(),
            accruals,
            is_payer: swap.is_payer,
        }
    }

    /// Converts the outstanding coupons of a single-curve projection swap.
    ///
    /// Both legs must share a payment clock. Floating coupons must reset at
    /// the start of consecutive periods, with a constant geared notional.
    /// The caller supplies already resolved times on the CAM clock. A coupon
    /// requiring a historical fixing cannot be reconstructed from a CAM path.
    ///
    /// Floating spreads reduce the fixed payments. When the net fixed rate
    /// varies, the returned positive accruals are equivalent coupon weights
    /// at the first net rate. Use the original accruals to quote an annuity.
    pub fn from_resolved_vanilla_swap(
        swap: &ResolvedVanillaSwap,
        ccy_idx: usize,
    ) -> Result<Self, CamAmcCubeError> {
        let (fixed, float) = (&swap.fixed_leg, &swap.floating_leg);
        let invalid =
            |msg: &str| CamAmcCubeError::InvalidTrade(format!("ResolvedVanillaSwap: {msg}"));
        let n = float.payment_times.len();
        if n == 0
            || fixed.payment_times != float.payment_times
            || fixed.payment_dates != float.payment_dates
            || float.accrual_end_times != float.payment_times
            || float.accrual_end_dates != float.payment_dates
            || float.accrual_start_times.len() != n
            || float.accrual_start_dates.len() != n
            || float.payment_dates.len() != n
            || float.accrual_start_dates[0] >= float.payment_dates[0]
            || float.accrual_start_times[1..] != float.payment_times[..n - 1]
            || float.accrual_start_dates[1..] != float.payment_dates[..n - 1]
            || (!float.fixing_dates.is_empty() && float.fixing_dates != float.accrual_start_dates)
            || float.payment_dates.windows(2).any(|p| p[0] >= p[1])
            || float.payment_times.windows(2).any(|p| p[0] >= p[1])
            || float.payment_times.iter().any(|t| !t.is_finite())
        {
            return Err(invalid(
                "expected aligned payments and contiguous floating resets",
            ));
        }
        for leg in [fixed, float] {
            if leg.notionals.len() != n
                || leg.year_fractions.len() != n
                || leg.rates_or_spreads.len() != n
                || (!leg.gearings.is_empty() && leg.gearings.len() != n)
                || leg
                    .notionals
                    .iter()
                    .chain(&leg.rates_or_spreads)
                    .chain(&leg.gearings)
                    .any(|x| !x.is_finite())
                || leg
                    .year_fractions
                    .iter()
                    .any(|&x| !x.is_finite() || x <= 0.)
            {
                return Err(invalid("invalid coupon data"));
            }
        }
        let first = float.payment_times.partition_point(|t| *t <= 0.);
        let Some(&start_time) = float.accrual_start_times.get(first) else {
            return Err(invalid("no remaining coupons"));
        };
        let payment_times = &float.payment_times[first..];
        validate_schedule(
            start_time,
            payment_times,
            &fixed.year_fractions[first..],
            "ResolvedVanillaSwap",
        )?;
        let geared = |i: usize| float.notionals[i] * float.gearings.get(i).copied().unwrap_or(1.);
        let notional = geared(first);
        let mut accruals = fixed.year_fractions[first..].to_vec();
        let mut fixed_rate = 0.;
        for (i, tau) in (first..n).zip(&mut accruals) {
            if !notional.is_finite() || geared(i) != notional || float.year_fractions[i] < 1e-16 {
                return Err(invalid(
                    "expected a constant floating notional after gearing",
                ));
            }
            // Signed cash per unit of the effective floating notional.
            let k = fixed.rates_or_spreads[i];
            let spread = float.rates_or_spreads[i];
            let rate = if spread == 0. && fixed.notionals[i] == notional {
                k
            } else {
                let wide = ql_ad::ScaledJetCoeff::from_f64;
                let cash = wide(fixed.notionals[i]) * k * *tau
                    - wide(float.notionals[i]) * spread * float.year_fractions[i];
                if cash.is_zero() {
                    0.
                } else {
                    let rate = (cash / notional / *tau).to_f64();
                    if rate == 0. {
                        return Err(invalid("effective fixed coupon underflow"));
                    }
                    rate
                }
            };
            if i == first {
                fixed_rate = rate;
            }
            if rate != fixed_rate {
                *tau *= rate / fixed_rate;
            }
            if !fixed_rate.is_finite() || !tau.is_finite() || *tau <= 0. {
                return Err(invalid("cannot represent net fixed payments with one rate"));
            }
        }
        Ok(Self {
            ccy_idx,
            notional: T::from_f64(notional),
            fixed_rate: T::from_f64(fixed_rate),
            start_time,
            payment_times: payment_times.to_vec(),
            accruals,
            is_payer: matches!(swap.swap_type, SwapType::Payer),
        })
    }
}

/// Domestic-vs-foreign FX forward paying/receiving fixed notionals at `maturity`.
///
/// When `receive_foreign` is `true`, domestic horizon MtM at $t_m < T$ is
/// $N_{\mathrm{for}} S_{\mathrm{FX}}(t_m) P_f(t_m, T; z_f) - N_{\mathrm{dom}} P_0(t_m, T; z_0)$.
#[derive(Clone, Debug, PartialEq)]
pub struct CamFxForward<T: Real = f64> {
    pub foreign_ccy_idx: usize,
    pub foreign_notional: T,
    pub domestic_notional: T,
    pub maturity: f64,
    pub receive_foreign: bool,
}

impl<T: Real> CamFxForward<T> {
    /// Constructs an FX forward from foreign notional and contractual strike $K = N_{\mathrm{dom}} / N_{\mathrm{for}}$.
    pub fn from_strike(
        foreign_ccy_idx: usize,
        foreign_notional: T,
        strike: T,
        maturity: f64,
        receive_foreign: bool,
    ) -> Self {
        Self {
            foreign_ccy_idx,
            foreign_notional,
            domestic_notional: foreign_notional * strike,
            maturity,
            receive_foreign,
        }
    }
}

/// Constant-notional cross-currency swap between domestic currency `0` and `foreign_ccy_idx >= 1`,
/// with optional initial and final principal exchanges.
#[derive(Clone, Debug, PartialEq)]
pub struct CamConstNotionalXccyFixedFloat<T: Real = f64> {
    pub foreign_ccy_idx: usize,
    pub domestic_notional: T,
    pub foreign_notional: T,
    pub start_time: f64,
    pub payment_times: Vec<f64>,
    pub accruals: Vec<f64>,
    pub domestic_leg: XccyLegKind<T>,
    pub foreign_leg: XccyLegKind<T>,
    pub receive_foreign_leg: bool,
    pub exchange_initial_notional: bool,
    pub exchange_final_notional: bool,
}

/// Mark-to-market FX-resetting cross-currency swap where the domestic leg notional for period
/// $[s_j, T_j]$ resets to $N_{\mathrm{for}} S_{\mathrm{FX}}(s_j)$ with principal reset exchanges
/// $N_{\mathrm{for}}(S_{\mathrm{FX}}(s_j) - S_{\mathrm{FX}}(T_j))$ at intermediate payment dates.
/// The final exchange flag applies only to the last payment.
#[derive(Clone, Debug, PartialEq)]
pub struct CamFxResetSwap<T: Real = f64> {
    pub foreign_ccy_idx: usize,
    pub foreign_notional: T,
    pub start_time: f64,
    pub payment_times: Vec<f64>,
    pub accruals: Vec<f64>,
    pub domestic_leg: XccyLegKind<T>,
    pub foreign_leg: XccyLegKind<T>,
    pub receive_foreign_leg: bool,
    pub exchange_initial_notional: bool,
    pub exchange_final_notional: bool,
}

impl<T: Real> CamFxResetSwap<T> {
    // At a reset the old principal is returned and the new principal advanced.
    pub(crate) fn returns_principal(&self, period: usize) -> bool {
        period + 1 < self.payment_times.len() || self.exchange_final_notional
    }
}

/// Zero-coupon inflation-indexed swap (`ZCIIS`) exchanging $I(T)/I(0) - 1$ against
/// $(1 + K)^{T_{\mathrm{comp}}} - 1$ at `maturity`, valued analytically via Dodgson-Kainth
/// CPI zero-coupon bond reconstruction on `cam.inf[inf_idx]`.
#[derive(Clone, Debug, PartialEq)]
pub struct CamZeroCouponInflationSwap<T: Real = f64> {
    pub inf_idx: usize,
    pub notional: T,
    pub fixed_rate: T,
    pub maturity: f64,
    pub fixed_term_years: f64,
    pub receive_inflation: bool,
}

/// Co-terminal Bermudan payer/receiver swaption in currency `ccy_idx`, valued via out-of-sample
/// 2-pass numeraire-deflated American Monte Carlo (`AMC`) without nested simulation.
#[derive(Clone, Debug, PartialEq)]
pub struct CamAmcBermudanSwaption<T: Real = f64> {
    pub ccy_idx: usize,
    pub notional: T,
    pub fixed_rate: T,
    pub exercise_times: Vec<f64>,
    pub swap_start_times: Option<Vec<f64>>,
    pub payment_times: Vec<f64>,
    pub accruals: Vec<f64>,
    pub is_payer: bool,
    pub settlement: BermudanSettlement,
    /// Optional $C^2$ fuzzy gate half-width (in deflated domestic value units) for smooth AD
    /// across the exercise boundary. The gate excludes nonpositive intrinsic
    /// values and `0.0` selects the hard exercise rule.
    pub exercise_half_width: f64,
}

/// FX Target Accrual Redemption Forward (`TARF`) on foreign currency `foreign_ccy_idx >= 1`.
///
/// At each fixing date $T_j$, positive gain $(S_{\mathrm{FX}}(T_j) - K)^+$ (in FX points per
/// unit foreign notional) accrues toward `target`, while downside losses $(K - S_{\mathrm{FX}}(T_j))^+$
/// are scaled by `leverage`. A $C^2$ smooth gate with `half_width` controls knock-out survival
/// for exact pathwise AD, and AMC exposure regresses onto `(z_0, z_f, x_fx, accrued_gain)`.
#[derive(Clone, Debug, PartialEq)]
pub struct CamAmcFxTarf<T: Real = f64> {
    pub foreign_ccy_idx: usize,
    pub notional_foreign: T,
    pub strike: T,
    pub leverage: T,
    pub target: T,
    pub fixing_times: Vec<f64>,
    pub cap_mode: TarfCapMode,
    pub half_width: f64,
    pub is_long: bool,
}

/// Scripted multi-asset / multi-currency trade wrapping a [`CompiledDslProgram`] from
/// `ql_scripting` (`parse_script_dsl` + `compile_dsl_fuzzy`), evaluated via
/// [`evaluate_compiled_dsl_path`] on CAM simulated paths with AMC exposure regression.
#[derive(Clone, Debug, PartialEq)]
pub struct CamAmcDslScript<T: Real = f64> {
    pub compiled: CompiledDslProgram,
    pub asset_bindings: Vec<CamDslAssetBinding>,
    pub notional_scale: T,
}

impl<T: Real> CamAmcDslScript<T> {
    pub fn new(compiled: CompiledDslProgram, asset_bindings: Vec<CamDslAssetBinding>) -> Self {
        Self {
            compiled,
            asset_bindings,
            notional_scale: T::one(),
        }
    }

    pub fn with_notional_scale(mut self, notional_scale: T) -> Self {
        self.notional_scale = notional_scale;
        self
    }
}

/// Trade union supported inside each legal netting set of [`CrossAssetAmcCubeEngine`].
#[derive(Clone, Debug, PartialEq)]
pub enum CamNettingTrade<T: Real = f64> {
    VanillaSwap(CamVanillaSwap<T>),
    FxForward(CamFxForward<T>),
    ConstNotionalXccy(CamConstNotionalXccyFixedFloat<T>),
    FxResetSwap(CamFxResetSwap<T>),
    ZeroCouponInflationSwap(CamZeroCouponInflationSwap<T>),
    AmcBermudanSwaption(CamAmcBermudanSwaption<T>),
    AmcFxTarf(CamAmcFxTarf<T>),
    AmcDslScript(CamAmcDslScript<T>),
}

impl<T: Real> CamNettingTrade<T> {
    #[inline]
    pub fn is_amc(&self) -> bool {
        matches!(
            self,
            Self::AmcBermudanSwaption(_) | Self::AmcFxTarf(_) | Self::AmcDslScript(_)
        )
    }
}

// A matched trade with an independently seeded term can still carry risk.
fn offset_terms<T: Real>(
    trade: &CamNettingTrade<T>,
) -> Option<(CamNettingTrade<T>, f64, f64, bool)> {
    use CamNettingTrade::*;
    let inactive = |x: T| !x.has_nonzero_derivative_lanes();
    let inactive_leg = |leg| match leg {
        XccyLegKind::Fixed { rate } => inactive(rate),
        XccyLegKind::Floating { spread } => inactive(spread),
    };
    if trade.is_amc() {
        return None;
    }
    let mut terms = trade.clone();
    let (size, tag, side) = match &mut terms {
        VanillaSwap(s) => {
            if !inactive(s.notional) {
                return None;
            }
            if s.notional.val() < 0. {
                s.notional = -s.notional;
                s.is_payer = !s.is_payer;
            }
            (s.notional, s.fixed_rate, &mut s.is_payer)
        }
        FxForward(f) => (
            f.foreign_notional,
            f.domestic_notional,
            &mut f.receive_foreign,
        ),
        ConstNotionalXccy(x) if inactive_leg(x.domestic_leg) && inactive_leg(x.foreign_leg) => (
            x.foreign_notional,
            x.domestic_notional,
            &mut x.receive_foreign_leg,
        ),
        FxResetSwap(x) if inactive_leg(x.domestic_leg) && inactive_leg(x.foreign_leg) => (
            x.foreign_notional,
            T::from_f64(x.start_time),
            &mut x.receive_foreign_leg,
        ),
        ZeroCouponInflationSwap(z) => (z.notional, z.fixed_rate, &mut z.receive_inflation),
        _ => return None,
    };
    let sign = std::mem::take(side);
    (inactive(size) && inactive(tag)).then_some((terms, size.val(), tag.val(), sign))
}

/// Full output of [`CrossAssetAmcCubeEngine::simulate_cube`], including the [`NpvCube`],
/// pathwise domestic numeraires $N_0(t_m, z_0(t_m))$, Markovian states, domestic short rates,
/// and $t = 0$ valuation diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct CamAmcCubeOutput<T: Real = f64> {
    pub cube: NpvCube<T>,
    pub value_mode: CamCubeValueMode,
    pub state_dim: usize,
    /// Domestic numeraire $N_0(t_m, z_0(t_m))$ indexed `[m * n_paths + p]`.
    pub numeraire: Vec<T>,
    /// Simulated CAM state vector indexed `[(m * n_paths + p) * state_dim + s]`.
    pub states: Vec<T>,
    /// Domestic short rate $r_0(t_m, z_0(t_m))$ indexed `[m * n_paths + p]`.
    pub short_rates: Vec<T>,
    /// Per-netting-set, per-trade $t = 0$ domestic value (exact analytical or out-of-sample AMC).
    pub t0_trade_values: Vec<Vec<T>>,
    /// Per-trade sampling error conditional on the trained policy, zero for analytical trades.
    /// Philox uses independent pairs. For a single Sobol scramble this is a
    /// path-dispersion diagnostic, not an error estimate across scrambles.
    pub t0_trade_mc_std_errors: Vec<Vec<f64>>,
    /// Total $t = 0$ domestic value per netting set.
    pub t0_netting_set_values: Vec<T>,
}

fn convert_cube<T: Real>(cube: &mut NpvCube<T>, numeraires: &[T], target: CamCubeValueMode) {
    let n = cube.n_paths;
    for ns in 0..cube.n_netting_sets {
        for k in 0..cube.times.len() {
            let num = &numeraires[k * n..(k + 1) * n];
            for (v, &numeraire) in cube.time_slice_mut(ns, k).iter_mut().zip(num) {
                *v = match target {
                    CamCubeValueMode::UndiscountedDomesticMtm => *v * numeraire,
                    CamCubeValueMode::NumeraireDeflatedDomestic => *v / numeraire,
                };
            }
        }
    }
}

impl<T: Real> CamAmcCubeOutput<T> {
    fn in_units(&self, target: CamCubeValueMode) -> NpvCube<T> {
        let mut cube = self.cube.clone();
        if self.value_mode != target {
            convert_cube(&mut cube, &self.numeraire, target);
        }
        cube
    }

    /// Undiscounted domestic horizon mark to market.
    pub fn undiscounted_cube(&self) -> NpvCube<T> {
        self.in_units(CamCubeValueMode::UndiscountedDomesticMtm)
    }

    /// Domestic mark to market divided by the pathwise numeraire.
    pub fn deflated_cube(&self) -> NpvCube<T> {
        self.in_units(CamCubeValueMode::NumeraireDeflatedDomestic)
    }

    fn validate_exposures(&self) -> Result<(), CamAmcCubeError> {
        let (nt, np, ns) = (
            self.cube.times.len(),
            self.cube.n_paths,
            self.cube.n_netting_sets,
        );
        if nt == 0 || np == 0 || ns == 0 {
            return Err(CamAmcCubeError::InvalidConfiguration(
                "exposure cube must have positive netting sets, times, and paths".into(),
            ));
        }
        if nt.checked_mul(np) != Some(self.numeraire.len()) {
            return Err(CamAmcCubeError::InvalidConfiguration(
                "numeraire length does not match cube times * n_paths".into(),
            ));
        }
        if NpvCube::<T>::data_len(ns, nt, np) != Some(self.cube.data.len()) {
            return Err(CamAmcCubeError::InvalidConfiguration(
                "exposure cube data length does not match dimensions".into(),
            ));
        }
        if !valid_exposure_times(&self.cube.times) {
            return Err(CamAmcCubeError::Cube(CubeError::InvalidTimeGrid));
        }
        if self
            .numeraire
            .iter()
            .any(|n| !n.all_lanes_finite() || n.val() <= 0.0)
        {
            return Err(CamAmcCubeError::NonFiniteValue(
                "domestic numeraire must be finite and strictly positive".into(),
            ));
        }
        Ok(())
    }

    /// Extracts primal `f64` arrays laid out directly for
    /// [`crate::AnticipatedBsdeXvaSpec`] (`solve_anticipated_bsde_xva`).
    pub fn extract_absde_inputs(
        &self,
        netting_set_idx: usize,
    ) -> Result<CamAbsdeInputs, CamAmcCubeError> {
        if netting_set_idx >= self.cube.n_netting_sets {
            return Err(CamAmcCubeError::InvalidConfiguration(format!(
                "netting_set_idx {netting_set_idx} out of bounds for {} netting sets",
                self.cube.n_netting_sets
            )));
        }
        let nt = self.cube.times.len();
        let np = self.cube.n_paths;
        self.validate_exposures()?;
        if self.state_dim == 0
            || self.short_rates.len() != self.numeraire.len()
            || self.numeraire.len().checked_mul(self.state_dim) != Some(self.states.len())
        {
            return Err(CamAmcCubeError::InvalidConfiguration(
                "state or short-rate dimensions do not match the exposure cube".into(),
            ));
        }
        let states: Vec<f64> = self.states.iter().map(|x| x.val()).collect();
        let short_rates: Vec<f64> = self.short_rates.iter().map(|x| x.val()).collect();
        let mut clean_mtm = Vec::with_capacity(nt * np);
        for k in 0..nt {
            let slice = self.cube.time_slice(netting_set_idx, k);
            let num = &self.numeraire[k * np..(k + 1) * np];
            for p in 0..np {
                if !slice[p].all_lanes_finite() {
                    return Err(CamAmcCubeError::NonFiniteValue("exposure cube data".into()));
                }
                let v = match self.value_mode {
                    CamCubeValueMode::UndiscountedDomesticMtm => slice[p].val(),
                    CamCubeValueMode::NumeraireDeflatedDomestic => slice[p].val() * num[p].val(),
                };
                clean_mtm.push(v);
            }
        }
        if states
            .iter()
            .chain(&short_rates)
            .chain(&clean_mtm)
            .any(|v| !v.is_finite())
        {
            return Err(CamAmcCubeError::NonFiniteValue("ABSDE inputs".into()));
        }
        Ok(CamAbsdeInputs {
            states,
            clean_mtm,
            short_rates,
        })
    }
}

/// Primal `f64` arrays extracted from [`CamAmcCubeOutput`] ready to populate
/// [`crate::AnticipatedBsdeXvaSpec`].
#[derive(Clone, Debug, PartialEq)]
pub struct CamAbsdeInputs {
    pub states: Vec<f64>,
    pub clean_mtm: Vec<f64>,
    pub short_rates: Vec<f64>,
}

/// Exact numeraire-weighted XVA report returned by [`compute_cam_numeraire_xva`].
#[derive(Clone, Debug, PartialEq)]
pub struct CamNumeraireXvaReport<T: Real = f64> {
    pub discounted_epe_profile: Vec<T>,
    pub discounted_ene_profile: Vec<T>,
    pub undiscounted_epe_profile: Vec<T>,
    pub undiscounted_ene_profile: Vec<T>,
    pub bilateral: BilateralXvaReport<T>,
}

/// Multi-currency Cross-Asset Exposure Cube & American Monte Carlo (`AMC`) calculator.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossAssetAmcCubeEngine {
    pub config: CamAmcCubeConfig,
}

impl Default for CrossAssetAmcCubeEngine {
    fn default() -> Self {
        Self::new(CamAmcCubeConfig::default())
    }
}

impl CrossAssetAmcCubeEngine {
    pub fn new(config: CamAmcCubeConfig) -> Self {
        Self { config }
    }

    /// Simulates one legal netting set and returns the full [`CamAmcCubeOutput`].
    pub fn simulate_single_netting_set<T: Real>(
        &self,
        cam: &CrossAssetModel<T>,
        market: &CamMarketData<'_, T>,
        trades: &[CamNettingTrade<T>],
        exposure_times: &[f64],
    ) -> Result<CamAmcCubeOutput<T>, CamAmcCubeError> {
        self.simulate_cube(
            cam,
            market,
            std::slice::from_ref(&trades.to_vec()),
            exposure_times,
        )
    }

    /// Simulates one or more legally distinct netting sets across `exposure_times` under
    /// $\mathbb{Q}^{N_0}$, fitting independent out-of-sample AMC regressions for any path-dependent
    /// or early-exercise trades.
    pub fn simulate_cube<T: Real>(
        &self,
        cam: &CrossAssetModel<T>,
        market: &CamMarketData<'_, T>,
        netting_sets: &[Vec<CamNettingTrade<T>>],
        exposure_times: &[f64],
    ) -> Result<CamAmcCubeOutput<T>, CamAmcCubeError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            validate_engine_inputs(&self.config, cam, market, netting_sets, exposure_times)?;

            let any_amc = netting_sets
                .iter()
                .any(|ns| ns.iter().any(CamNettingTrade::is_amc));
            let sim_grid = build_simulation_union_grid(netting_sets, exposure_times);
            let cube_to_sim: Vec<usize> = exposure_times
                .iter()
                .map(|&t| find_time_index(&sim_grid, t))
                .collect::<Result<_, _>>()?;

            let propagator = if sim_grid.len() >= 2 {
                Some(CrossAssetStepPropagator::new(cam, market, &sim_grid)?)
            } else {
                None
            };

            let val_paths = simulate_cam_paths(
                cam,
                market,
                propagator.as_ref(),
                &sim_grid,
                self.config.n_paths,
                self.config.valuation_seed,
                self.config.path_generator,
            )?;

            let train_paths = if any_amc {
                Some(simulate_cam_paths(
                    cam,
                    market,
                    propagator.as_ref(),
                    &sim_grid,
                    self.config.n_train_paths,
                    self.config.training_seed,
                    self.config.path_generator,
                )?)
            } else {
                None
            };

            let n_ns = netting_sets.len();
            let nt = exposure_times.len();
            let np = self.config.n_paths;
            let state_dim = cam.state_dim();

            let mut cube = NpvCube::<T>::try_new(n_ns, exposure_times.to_vec(), np)?;
            let mut t0_trade_values = Vec::with_capacity(n_ns);
            let mut t0_trade_mc_std_errors = Vec::with_capacity(n_ns);
            let mut t0_netting_set_values = Vec::with_capacity(n_ns);
            let x0 = cam.initial_state();

            for (ns_idx, trades) in netting_sets.iter().enumerate() {
                let mut ns_t0_vals = Vec::with_capacity(trades.len());
                let mut ns_t0_ses = Vec::with_capacity(trades.len());
                let mut ns_total = T::zero();

                let pairs = crate::cube::OffsetPairs::find(trades, offset_terms);
                for (i, trade) in trades.iter().enumerate() {
                    let (t0_val, t0_se) = evaluate_trade_into_cube(
                        trade,
                        pairs.keep(i),
                        ns_idx,
                        cam,
                        market,
                        &x0,
                        &self.config,
                        exposure_times,
                        &cube_to_sim,
                        &val_paths,
                        train_paths.as_ref(),
                        &mut cube,
                    )?;
                    ns_total += pairs.net(i, t0_val);
                    ns_t0_vals.push(t0_val);
                    ns_t0_ses.push(t0_se);
                }

                t0_trade_values.push(ns_t0_vals);
                t0_trade_mc_std_errors.push(ns_t0_ses);
                t0_netting_set_values.push(ns_total);
            }

            // Extract numeraire, state vectors, and domestic short rates on the exposure grid.
            let mut numeraire = Vec::with_capacity(nt * np);
            let mut states = Vec::with_capacity(nt * np * state_dim);
            let mut short_rates = Vec::with_capacity(nt * np);
            let z0_idx = cam.ir_state_idx(0);

            for (&t_m, &sim_k) in exposure_times.iter().zip(&cube_to_sim) {
                let num_slice = val_paths.numeraire_slice(sim_k);
                numeraire.extend_from_slice(num_slice);
                let state_slice = val_paths.state_slice(sim_k);
                states.extend_from_slice(state_slice);
                for p in 0..np {
                    let z0 = state_slice[p * state_dim + z0_idx];
                    short_rates.push(cam.ir[0].short_rate(&market.ir_curve(0), t_m, z0));
                }
            }

            if self.config.value_mode == CamCubeValueMode::NumeraireDeflatedDomestic {
                convert_cube(&mut cube, &numeraire, self.config.value_mode);
            }

            if cube.data.iter().any(|v| !v.all_lanes_finite())
                || numeraire
                    .iter()
                    .any(|v| !v.all_lanes_finite() || v.val() <= 0.0)
                || short_rates.iter().any(|v| !v.all_lanes_finite())
                || states.iter().any(|v| !v.all_lanes_finite())
                || t0_netting_set_values.iter().any(|v| !v.all_lanes_finite())
            {
                return Err(CamAmcCubeError::NonFiniteValue(
                    "simulated exposure cube contains non-finite values or nonpositive numeraires"
                        .into(),
                ));
            }

            Ok(CamAmcCubeOutput {
                cube,
                value_mode: self.config.value_mode,
                state_dim,
                numeraire,
                states,
                short_rates,
                t0_trade_values,
                t0_trade_mc_std_errors,
                t0_netting_set_values,
            })
        })
    }
}

/// Computes exact numeraire-weighted bilateral XVA directly under $\mathbb{Q}^{N_0}$ by deflating
/// pathwise residual exposures $E(t_k, p) / N_0(t_k, z_0(t_k, p))$ before expectation.
/// Both survival curves start at one at time zero and must be nonincreasing.
///
/// Produces identical output whether `output.value_mode` is `UndiscountedDomesticMtm` or
/// `NumeraireDeflatedDomestic`, and agrees to machine precision with [`crate::compute_bilateral_xva`]
/// when domestic discounting is deterministic or when `compute_bilateral_xva` is supplied a
/// deflated cube with unit OIS discount factors under risk-free uncollateralized close-out.
pub fn compute_cam_numeraire_xva<T: Real>(
    output: &CamAmcCubeOutput<T>,
    csa: Option<&CsaTerms<T>>,
    cpty_survival: &[T],
    own_survival: &[T],
    spec: &BilateralFundingSpec<T>,
) -> Result<CamNumeraireXvaReport<T>, CamAmcCubeError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let nt = output.cube.times.len();
        let np = output.cube.n_paths;
        let n_ns = output.cube.n_netting_sets;

        output.validate_exposures()?;
        for (slice, label) in [
            (cpty_survival, "cpty_survival"),
            (own_survival, "own_survival"),
        ] {
            if !valid_survival_curve(&output.cube.times, slice) {
                return Err(CamAmcCubeError::InvalidConfiguration(format!(
                    "{label} must match the grid and be finite, nonnegative and nonincreasing from one at time zero"
                )));
            }
        }
        let spec_vals = [
            spec.lgd_counterparty,
            spec.lgd_own,
            spec.funding_borrow_spread,
            spec.funding_lend_spread,
            spec.collateral_pay_spread,
            spec.collateral_rec_spread,
        ];
        if spec_vals.iter().any(|v| !v.all_lanes_finite())
            || !(0.0..=1.0).contains(&spec.lgd_counterparty.val())
            || !(0.0..=1.0).contains(&spec.lgd_own.val())
        {
            return Err(CamAmcCubeError::InvalidConfiguration(
                "invalid BilateralFundingSpec LGD or spreads".into(),
            ));
        }
        if let Some(c) = csa
            && (!c.collateral.all_lanes_finite()
                || !c.threshold.all_lanes_finite()
                || c.threshold.val() < 0.0)
        {
            return Err(CamAmcCubeError::InvalidConfiguration(
                "CSA terms must be finite with non-negative threshold".into(),
            ));
        }
        let inv_np = T::from_f64(1.0 / np as f64);

        let mut discounted_epe_profile = vec![T::zero(); nt];
        let mut discounted_ene_profile = vec![T::zero(); nt];
        let mut undiscounted_epe_profile = vec![T::zero(); nt];
        let mut undiscounted_ene_profile = vec![T::zero(); nt];

        let weights: Vec<_> = (0..nt)
            .rev()
            .map(|k| {
                (
                    k,
                    StepXvaWeights::new(
                        &output.cube.times,
                        k,
                        T::one(),
                        cpty_survival,
                        own_survival,
                        spec,
                    ),
                )
            })
            .collect();

        let mean = |sum: ExposureSum<T>| sum.per_path(inv_np, T::one());
        let mut total = BilateralXvaReport::zero();
        let mut discounted_paths = vec![T::zero(); np];

        for ns in 0..n_ns {
            let mut report = BilateralXvaReport::zero();
            let mut continuation = T::zero();
            for &(k, ref w) in &weights {
                let num_slice = &output.numeraire[k * np..(k + 1) * np];
                let cube_slice = output.cube.time_slice(ns, k);
                let mut raw_undisc_pos = ExposureSum::new();
                let mut raw_undisc_neg = ExposureSum::new();
                let mut raw_disc_pos = ExposureSum::new();
                let mut raw_disc_neg = ExposureSum::new();
                let mut disc_col_pos = ExposureSum::new();
                let mut disc_col_neg = ExposureSum::new();
                for (p, &n0) in num_slice.iter().enumerate() {
                    let stored = cube_slice[p];
                    if !stored.all_lanes_finite() {
                        return Err(CamAmcCubeError::NonFiniteValue("exposure cube data".into()));
                    }
                    let deflated = output.value_mode == CamCubeValueMode::NumeraireDeflatedDomestic;
                    let v = if deflated { stored * n0 } else { stored };
                    let (e, x) = split_csa(v, csa);
                    let discounted = if deflated && csa.is_none() {
                        stored
                    } else {
                        e / n0
                    };
                    if ![v, e, x, discounted].iter().all(Real::all_lanes_finite) {
                        return Err(CamAmcCubeError::NonFiniteValue("net exposure".into()));
                    }
                    discounted_paths[p] = discounted;
                    raw_undisc_pos.push(e.max_val(T::zero()));
                    raw_undisc_neg.push((-e).max_val(T::zero()));
                    raw_disc_pos.push(discounted.max_val(T::zero()));
                    raw_disc_neg.push((-discounted).max_val(T::zero()));
                    disc_col_pos.push(x.max_val(T::zero()) / n0);
                    disc_col_neg.push((-x).max_val(T::zero()) / n0);
                }

                // CAM exposes raw profiles. Only replacement charges use the shifted paths.
                let epe = mean(raw_disc_pos);
                let ene = mean(raw_disc_neg);
                undiscounted_epe_profile[k] += mean(raw_undisc_pos);
                undiscounted_ene_profile[k] += mean(raw_undisc_neg);
                discounted_epe_profile[k] += epe;
                discounted_ene_profile[k] += ene;
                if [
                    undiscounted_epe_profile[k],
                    undiscounted_ene_profile[k],
                    discounted_epe_profile[k],
                    discounted_ene_profile[k],
                ]
                .iter()
                .any(|v| !v.all_lanes_finite())
                {
                    return Err(CamAmcCubeError::NonFiniteValue("exposure profile".into()));
                }
                if w.dt <= 0.0 {
                    continue;
                }

                let co = (spec.collateral_pay_spread * mean(disc_col_pos)
                    + spec.collateral_rec_spread * mean(disc_col_neg))
                    * w.col_scale;
                let step = match spec.close_out {
                    XvaCloseOutConvention::RiskFree => w.charges(epe, ene, co),
                    XvaCloseOutConvention::Replacement => {
                        let step = w.solve(
                            &discounted_paths,
                            continuation,
                            co,
                            spec.close_out,
                            mean,
                            true,
                        );
                        if !step.report.finite() {
                            return Err(CamAmcCubeError::NonFiniteValue(
                                "numeraire close-out".into(),
                            ));
                        }
                        if !step.converged {
                            return Err(CamAmcCubeError::InvalidConfiguration(
                                "replacement close-out failed to converge".into(),
                            ));
                        }
                        step.report
                    }
                };
                continuation += step.total_xva;
                report.accumulate(&step);
            }
            total.accumulate(&report);
        }

        let bilateral = total.finish();
        if !bilateral.finite() {
            return Err(CamAmcCubeError::NonFiniteValue(
                "numeraire XVA output".into(),
            ));
        }
        Ok(CamNumeraireXvaReport {
            discounted_epe_profile,
            discounted_ene_profile,
            undiscounted_epe_profile,
            undiscounted_ene_profile,
            bilateral,
        })
    })
}

enum AnalyticalTradeRef<'a, T: Real> {
    VanillaSwap(&'a CamVanillaSwap<T>),
    FxForward(&'a CamFxForward<T>),
    ConstNotionalXccy(&'a CamConstNotionalXccyFixedFloat<T>),
    FxResetSwap(&'a CamFxResetSwap<T>),
    ZeroCouponInflationSwap(&'a CamZeroCouponInflationSwap<T>),
}

impl<'a, T: Real> AnalyticalTradeRef<'a, T> {
    fn from_trade(trade: &'a CamNettingTrade<T>) -> Option<Self> {
        match trade {
            CamNettingTrade::VanillaSwap(s) => Some(Self::VanillaSwap(s)),
            CamNettingTrade::FxForward(f) => Some(Self::FxForward(f)),
            CamNettingTrade::ConstNotionalXccy(x) => Some(Self::ConstNotionalXccy(x)),
            CamNettingTrade::FxResetSwap(x) => Some(Self::FxResetSwap(x)),
            CamNettingTrade::ZeroCouponInflationSwap(z) => Some(Self::ZeroCouponInflationSwap(z)),
            CamNettingTrade::AmcBermudanSwaption(_)
            | CamNettingTrade::AmcFxTarf(_)
            | CamNettingTrade::AmcDslScript(_) => None,
        }
    }
}

fn eval_analytical_t0_value<T: Real>(
    cam: &CrossAssetModel<T>,
    market: &CamMarketData<'_, T>,
    trade: AnalyticalTradeRef<'_, T>,
    x0: &[T],
) -> Result<T, CamAmcCubeError> {
    let val = match trade {
        AnalyticalTradeRef::VanillaSwap(s) => {
            eval_vanilla_swap_at(cam, market, s, 0.0, x0, |_| Some(T::zero()))
        }
        AnalyticalTradeRef::FxForward(f) => eval_fx_forward_at(cam, market, f, 0.0, x0),
        AnalyticalTradeRef::ConstNotionalXccy(x) => {
            eval_const_notional_xccy_at(cam, market, x, 0.0, x0, |_, _| Some(T::zero()))
        }
        AnalyticalTradeRef::FxResetSwap(x) => {
            let conv = precompute_fx_reset_convexity_at(cam, x, 0.0);
            eval_fx_reset_swap_at(
                cam,
                market,
                x,
                0.0,
                x0,
                &conv,
                |_| Some((T::zero(), cam.fx[x.foreign_ccy_idx - 1].spot0())),
                |_| Some(T::zero()),
            )
        }
        AnalyticalTradeRef::ZeroCouponInflationSwap(z) => {
            let base_factor = precompute_zciis_base_factor(cam, market, z, 0.0)?;
            eval_zciis_at(cam, market, z, 0.0, x0, base_factor)
        }
    };
    if !val.all_lanes_finite() {
        return Err(CamAmcCubeError::NonFiniteValue(
            "analytical t=0 value is non-finite".into(),
        ));
    }
    Ok(val)
}

/// Evaluates the exact analytical $t = 0$ domestic present value of an analytical
/// [`CamNettingTrade`], returning `Ok(None)` for AMC trades.
pub fn analytical_t0_trade_value<T: Real>(
    cam: &CrossAssetModel<T>,
    market: &CamMarketData<'_, T>,
    trade: &CamNettingTrade<T>,
) -> Result<Option<T>, CamAmcCubeError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        cam.validate()?;
        if market.ir_curves.len() != cam.num_currencies() {
            return Err(CamAmcCubeError::InvalidConfiguration(
                "market.ir_curves.len() must equal cam.num_currencies()".into(),
            ));
        }
        validate_trade(cam, market, trade)?;
        let Some(analytical) = AnalyticalTradeRef::from_trade(trade) else {
            return Ok(None);
        };
        let x0 = cam.initial_state();
        eval_analytical_t0_value(cam, market, analytical, &x0).map(Some)
    })
}

// ---------------------------------------------------------------------------
// Validation & Union Simulation Grid
// ---------------------------------------------------------------------------

fn validate_engine_inputs<T: Real>(
    config: &CamAmcCubeConfig,
    cam: &CrossAssetModel<T>,
    market: &CamMarketData<'_, T>,
    netting_sets: &[Vec<CamNettingTrade<T>>],
    exposure_times: &[f64],
) -> Result<(), CamAmcCubeError> {
    cam.validate()?;
    if market.ir_curves.len() != cam.num_currencies() {
        return Err(CamAmcCubeError::InvalidConfiguration(
            "market.ir_curves.len() must equal cam.num_currencies()".into(),
        ));
    }
    if netting_sets.is_empty() {
        return Err(CamAmcCubeError::InvalidConfiguration(
            "at least one netting set is required".into(),
        ));
    }
    if config.n_paths == 0 {
        return Err(CamAmcCubeError::InvalidConfiguration(
            "n_paths must be >= 1".into(),
        ));
    }
    if !valid_exposure_times(exposure_times) {
        return Err(CamAmcCubeError::Cube(CubeError::InvalidTimeGrid));
    }

    let any_amc = netting_sets
        .iter()
        .any(|ns| ns.iter().any(CamNettingTrade::is_amc));
    if any_amc {
        if config.n_train_paths < 2 {
            return Err(CamAmcCubeError::InvalidConfiguration(
                "AMC trades require n_train_paths >= 2".into(),
            ));
        }
        if config.regression_degree == 0 || config.regression_degree > 5 {
            return Err(CamAmcCubeError::InvalidConfiguration(
                "regression_degree must lie in 1..=5".into(),
            ));
        }
        if !config.ridge_lambda.is_finite() || config.ridge_lambda < 0.0 {
            return Err(CamAmcCubeError::InvalidConfiguration(
                "ridge_lambda must be finite and non-negative".into(),
            ));
        }
    }

    for trades in netting_sets {
        for trade in trades {
            validate_trade(cam, market, trade)?;
        }
    }
    Ok(())
}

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

pub(crate) fn validate_bermudan_schedule(
    exercise: &[f64],
    payments: &[f64],
    accruals: &[f64],
    starts: Option<&[f64]>,
    label: &str,
) -> Result<(), CamAmcCubeError> {
    // Each engine has already checked its own exercise grid and exercise policy.
    validate_schedule(exercise[0], payments, accruals, label)?;
    let last = payments[payments.len() - 1];
    let too_late = |t| last <= t + time_tol(last);
    if too_late(exercise[exercise.len() - 1]) {
        return Err(CamAmcCubeError::InvalidTrade(format!(
            "{label} last exercise time must precede final payment time"
        )));
    }
    if let Some(starts) = starts {
        if starts.len() != exercise.len() {
            return Err(CamAmcCubeError::InvalidTrade(format!(
                "{label} swap_start_times length must match exercise_times"
            )));
        }
        if exercise
            .iter()
            .zip(starts)
            .any(|(&ex, &st)| !st.is_finite() || st < ex || too_late(st))
        {
            return Err(CamAmcCubeError::InvalidTrade(format!(
                "{label} swap_start_times must satisfy exercise_time <= swap_start < final payment"
            )));
        }
    }
    Ok(())
}

fn validate_leg_kind<T: Real>(leg: XccyLegKind<T>, label: &str) -> Result<(), CamAmcCubeError> {
    let val = match leg {
        XccyLegKind::Fixed { rate } => rate,
        XccyLegKind::Floating { spread } => spread,
    };
    if !val.all_lanes_finite() {
        return Err(CamAmcCubeError::InvalidTrade(format!(
            "{label}: non-finite rate or spread"
        )));
    }
    Ok(())
}

fn validate_trade<T: Real>(
    cam: &CrossAssetModel<T>,
    market: &CamMarketData<'_, T>,
    trade: &CamNettingTrade<T>,
) -> Result<(), CamAmcCubeError> {
    let n_ccy = cam.num_currencies();
    match trade {
        CamNettingTrade::VanillaSwap(s) => {
            if s.ccy_idx >= n_ccy {
                return Err(CamAmcCubeError::InvalidTrade(format!(
                    "CamVanillaSwap ccy_idx {} out of range ({n_ccy} currencies)",
                    s.ccy_idx
                )));
            }
            if !s.notional.all_lanes_finite() || !s.fixed_rate.all_lanes_finite() {
                return Err(CamAmcCubeError::InvalidTrade(
                    "CamVanillaSwap notional and fixed_rate must be finite".into(),
                ));
            }
            validate_schedule(
                s.start_time,
                &s.payment_times,
                &s.accruals,
                "CamVanillaSwap",
            )?;
        }
        CamNettingTrade::FxForward(f) => {
            if f.foreign_ccy_idx == 0 || f.foreign_ccy_idx >= n_ccy {
                return Err(CamAmcCubeError::InvalidTrade(format!(
                    "CamFxForward foreign_ccy_idx {} must be in 1..{n_ccy}",
                    f.foreign_ccy_idx
                )));
            }
            if !f.foreign_notional.all_lanes_finite()
                || !f.domestic_notional.all_lanes_finite()
                || f.foreign_notional.val() < 0.0
                || f.domestic_notional.val() < 0.0
            {
                return Err(CamAmcCubeError::InvalidTrade(
                    "CamFxForward notionals must be finite and non-negative".into(),
                ));
            }
            if !f.maturity.is_finite() || f.maturity <= 0.0 {
                return Err(CamAmcCubeError::InvalidTrade(
                    "CamFxForward maturity must be finite and > 0".into(),
                ));
            }
        }
        CamNettingTrade::ConstNotionalXccy(x) => {
            if x.foreign_ccy_idx == 0 || x.foreign_ccy_idx >= n_ccy {
                return Err(CamAmcCubeError::InvalidTrade(format!(
                    "CamConstNotionalXccyFixedFloat foreign_ccy_idx {} must be in 1..{n_ccy}",
                    x.foreign_ccy_idx
                )));
            }
            if !x.domestic_notional.all_lanes_finite()
                || !x.foreign_notional.all_lanes_finite()
                || x.domestic_notional.val() < 0.0
                || x.foreign_notional.val() < 0.0
            {
                return Err(CamAmcCubeError::InvalidTrade(
                    "CamConstNotionalXccyFixedFloat notionals must be finite and non-negative"
                        .into(),
                ));
            }
            validate_leg_kind(
                x.domestic_leg,
                "CamConstNotionalXccyFixedFloat domestic_leg",
            )?;
            validate_leg_kind(x.foreign_leg, "CamConstNotionalXccyFixedFloat foreign_leg")?;
            validate_schedule(
                x.start_time,
                &x.payment_times,
                &x.accruals,
                "CamConstNotionalXccyFixedFloat",
            )?;
        }
        CamNettingTrade::FxResetSwap(x) => {
            if x.foreign_ccy_idx == 0 || x.foreign_ccy_idx >= n_ccy {
                return Err(CamAmcCubeError::InvalidTrade(format!(
                    "CamFxResetSwap foreign_ccy_idx {} must be in 1..{n_ccy}",
                    x.foreign_ccy_idx
                )));
            }
            if !x.foreign_notional.all_lanes_finite() || x.foreign_notional.val() < 0.0 {
                return Err(CamAmcCubeError::InvalidTrade(
                    "CamFxResetSwap foreign_notional must be finite and non-negative".into(),
                ));
            }
            validate_leg_kind(x.domestic_leg, "CamFxResetSwap domestic_leg")?;
            validate_leg_kind(x.foreign_leg, "CamFxResetSwap foreign_leg")?;
            validate_schedule(
                x.start_time,
                &x.payment_times,
                &x.accruals,
                "CamFxResetSwap",
            )?;
        }
        CamNettingTrade::ZeroCouponInflationSwap(z) => {
            if z.inf_idx >= cam.inf.len() || z.inf_idx >= market.inflation_curves.len() {
                return Err(CamAmcCubeError::InvalidTrade(format!(
                    "CamZeroCouponInflationSwap inf_idx {} out of range (cam.inf={}, market.inf={})",
                    z.inf_idx,
                    cam.inf.len(),
                    market.inflation_curves.len()
                )));
            }
            if !z.notional.all_lanes_finite()
                || !z.fixed_rate.all_lanes_finite()
                || z.fixed_rate.val() <= -1.0
            {
                return Err(CamAmcCubeError::InvalidTrade(
                    "CamZeroCouponInflationSwap notional/fixed_rate invalid".into(),
                ));
            }
            if !z.maturity.is_finite()
                || z.maturity <= 0.0
                || !z.fixed_term_years.is_finite()
                || z.fixed_term_years <= 0.0
            {
                return Err(CamAmcCubeError::InvalidTrade(
                    "CamZeroCouponInflationSwap maturity and fixed_term_years must be > 0".into(),
                ));
            }
        }
        CamNettingTrade::AmcBermudanSwaption(b) => {
            if b.ccy_idx >= n_ccy {
                return Err(CamAmcCubeError::InvalidTrade(format!(
                    "CamAmcBermudanSwaption ccy_idx {} out of range ({n_ccy})",
                    b.ccy_idx
                )));
            }
            if !b.notional.all_lanes_finite()
                || b.notional.val() < 0.0
                || !b.fixed_rate.all_lanes_finite()
            {
                return Err(CamAmcCubeError::InvalidTrade(
                    "CamAmcBermudanSwaption notional/fixed_rate invalid".into(),
                ));
            }
            if b.exercise_times.is_empty()
                || b.exercise_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
                || b.exercise_times.windows(2).any(|w| w[1] <= w[0])
            {
                return Err(CamAmcCubeError::InvalidTrade(
                    "CamAmcBermudanSwaption exercise_times must be non-empty, finite, > 0, and strictly increasing".into(),
                ));
            }
            if !b.exercise_half_width.is_finite() || b.exercise_half_width < 0.0 {
                return Err(CamAmcCubeError::InvalidTrade(
                    "CamAmcBermudanSwaption exercise_half_width must be finite and >= 0".into(),
                ));
            }
            validate_bermudan_schedule(
                &b.exercise_times,
                &b.payment_times,
                &b.accruals,
                b.swap_start_times.as_deref(),
                "CamAmcBermudanSwaption",
            )?;
        }
        CamNettingTrade::AmcFxTarf(t) => {
            if t.foreign_ccy_idx == 0 || t.foreign_ccy_idx >= n_ccy {
                return Err(CamAmcCubeError::InvalidTrade(format!(
                    "CamAmcFxTarf foreign_ccy_idx {} must be in 1..{n_ccy}",
                    t.foreign_ccy_idx
                )));
            }
            if !t.notional_foreign.all_lanes_finite()
                || t.notional_foreign.val() <= 0.0
                || !t.strike.all_lanes_finite()
                || t.strike.val() <= 0.0
                || !t.leverage.all_lanes_finite()
                || t.leverage.val() < 0.0
                || !t.target.all_lanes_finite()
                || t.target.val() <= 0.0
                || !t.half_width.is_finite()
                || t.half_width < 0.0
            {
                return Err(CamAmcCubeError::InvalidTrade(
                    "CamAmcFxTarf parameters must be finite with positive notional, strike, target and non-negative leverage/half_width".into(),
                ));
            }
            if t.fixing_times.is_empty()
                || t.fixing_times.iter().any(|x| !x.is_finite() || *x <= 0.0)
                || t.fixing_times.windows(2).any(|w| w[1] <= w[0])
            {
                return Err(CamAmcCubeError::InvalidTrade(
                    "CamAmcFxTarf fixing_times must be non-empty, finite, > 0, and strictly increasing".into(),
                ));
            }
        }
        CamNettingTrade::AmcDslScript(d) => {
            if !d.notional_scale.all_lanes_finite() {
                return Err(CamAmcCubeError::InvalidTrade(
                    "CamAmcDslScript notional_scale must be finite".into(),
                ));
            }
            if d.compiled.program.requires_batch_regression() {
                return Err(CamAmcCubeError::InvalidTrade(
                    "CamAmcDslScript does not support inline Exercise or CondExp. Use ql_scripting::eval_multi_ccy_amc_cg_aad".into(),
                ));
            }
            for ev in &d.compiled.program.events {
                ev.validate_payment_times().map_err(|e| {
                    if ev.time.is_finite() && ev.time >= 0. {
                        CamAmcCubeError::InvalidTrade(format!("CamAmcDslScript {e}"))
                    } else {
                        CamAmcCubeError::ScriptDomain(e)
                    }
                })?;
            }
            let (req_assets, req_ccy) = d
                .compiled
                .program
                .validate_fuzzy(d.compiled.half_width, &d.compiled.historical)?;
            if d.compiled.num_currencies < req_ccy {
                return Err(CamAmcCubeError::InvalidTrade(format!(
                    "CamAmcDslScript compiled.num_currencies {} must be >= {req_ccy}",
                    d.compiled.num_currencies
                )));
            }
            if d.compiled.num_assets < req_assets {
                return Err(CamAmcCubeError::InvalidTrade(format!(
                    "CamAmcDslScript compiled.num_assets {} must be >= {req_assets}",
                    d.compiled.num_assets
                )));
            }
            if d.compiled.num_currencies > n_ccy {
                return Err(CamAmcCubeError::InvalidTrade(format!(
                    "CamAmcDslScript references {} currencies but CAM has {n_ccy}",
                    d.compiled.num_currencies
                )));
            }
            if d.asset_bindings.len() != d.compiled.num_assets {
                return Err(CamAmcCubeError::InvalidTrade(format!(
                    "CamAmcDslScript asset_bindings len {} != compiled.num_assets {}",
                    d.asset_bindings.len(),
                    d.compiled.num_assets
                )));
            }
            for &binding in &d.asset_bindings {
                match binding {
                    CamDslAssetBinding::Equity(k) if k >= cam.eq.len() => {
                        return Err(CamAmcCubeError::InvalidTrade(format!(
                            "CamAmcDslScript equity binding {k} out of range ({})",
                            cam.eq.len()
                        )));
                    }
                    CamDslAssetBinding::Fx(j) if j >= cam.fx.len() => {
                        return Err(CamAmcCubeError::InvalidTrade(format!(
                            "CamAmcDslScript FX binding {j} out of range ({})",
                            cam.fx.len()
                        )));
                    }
                    CamDslAssetBinding::IrShortRate(c) if c >= n_ccy => {
                        return Err(CamAmcCubeError::InvalidTrade(format!(
                            "CamAmcDslScript IR binding {c} out of range ({n_ccy})"
                        )));
                    }
                    CamDslAssetBinding::InflationIndex(i)
                        if i >= cam.inf.len() || i >= market.inflation_curves.len() =>
                    {
                        return Err(CamAmcCubeError::InvalidTrade(format!(
                            "CamAmcDslScript inflation binding {i} out of range"
                        )));
                    }
                    CamDslAssetBinding::CommodityForward {
                        com_idx,
                        initial_forward,
                        maturity,
                    } if com_idx >= cam.com.len()
                        || !initial_forward.is_finite()
                        || initial_forward <= 0.0
                        || !maturity.is_finite()
                        || maturity <= 0.0 =>
                    {
                        return Err(CamAmcCubeError::InvalidTrade(
                            "CamAmcDslScript invalid commodity binding".into(),
                        ));
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

fn build_simulation_union_grid<T: Real>(
    netting_sets: &[Vec<CamNettingTrade<T>>],
    exposure_times: &[f64],
) -> Vec<f64> {
    let max_exp = exposure_times.last().copied().unwrap_or(0.0);
    let mut times = Vec::with_capacity(exposure_times.len() + 32);
    times.push(0.0);
    times.extend_from_slice(exposure_times);

    for trades in netting_sets {
        for trade in trades {
            match trade {
                CamNettingTrade::VanillaSwap(s) => {
                    if s.start_time > 0.0 && s.start_time <= max_exp {
                        times.push(s.start_time);
                    }
                    for &tp in &s.payment_times {
                        if tp <= max_exp {
                            times.push(tp);
                        }
                    }
                }
                CamNettingTrade::FxForward(_) | CamNettingTrade::ZeroCouponInflationSwap(_) => {}
                CamNettingTrade::ConstNotionalXccy(x) => {
                    if x.start_time > 0.0 && x.start_time <= max_exp {
                        times.push(x.start_time);
                    }
                    for &tp in &x.payment_times {
                        if tp <= max_exp {
                            times.push(tp);
                        }
                    }
                }
                CamNettingTrade::FxResetSwap(x) => {
                    if x.start_time > 0.0 && x.start_time <= max_exp {
                        times.push(x.start_time);
                    }
                    for &tp in &x.payment_times {
                        if tp <= max_exp {
                            times.push(tp);
                        }
                    }
                }
                CamNettingTrade::AmcBermudanSwaption(b) => {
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
                CamNettingTrade::AmcFxTarf(t) => {
                    times.extend_from_slice(&t.fixing_times);
                }
                CamNettingTrade::AmcDslScript(d) => {
                    for ev in &d.compiled.program.events {
                        times.push(ev.time);
                    }
                }
            }
        }
    }

    times.sort_by(f64::total_cmp);
    times.dedup_by(|a, b| same_sim_time(*a, *b));
    times
}

pub(crate) fn nearest_time_index(grid: &[f64], t: f64) -> Option<usize> {
    let right = grid.partition_point(|&g| g < t);
    let distance = |i: usize| (grid[i] - t).abs();
    // An exact tie belongs to the earlier grid point.
    (right.saturating_sub(1)..(right + 1).min(grid.len()))
        .min_by(|&i, &j| distance(i).total_cmp(&distance(j)))
        .filter(|&i| distance(i) <= TIME_LOOKUP_REL_TOL * (1.0 + t.abs()))
}

fn find_time_index(grid: &[f64], t: f64) -> Result<usize, CamAmcCubeError> {
    nearest_time_index(grid, t).ok_or_else(|| {
        CamAmcCubeError::InvalidConfiguration(format!(
            "time {t} missing from simulation union grid"
        ))
    })
}

// ---------------------------------------------------------------------------
// Path Simulation under Domestic LGM1F Numeraire Measure Q^{N_0}
// ---------------------------------------------------------------------------

struct SimPaths<T: Real> {
    has_random_draws: bool,
    times: Vec<f64>,
    n_paths: usize,
    state_dim: usize,
    /// Layout: `[(step_idx * n_paths + path_idx) * state_dim + s]`.
    states: Vec<T>,
    /// Layout: `[step_idx * n_paths + path_idx]`.
    numeraires: Vec<T>,
}

impl<T: Real> SimPaths<T> {
    #[inline]
    fn state(&self, step_idx: usize, path_idx: usize) -> &[T] {
        let base = (step_idx * self.n_paths + path_idx) * self.state_dim;
        &self.states[base..base + self.state_dim]
    }

    #[inline]
    fn state_slice(&self, step_idx: usize) -> &[T] {
        let base = step_idx * self.n_paths * self.state_dim;
        &self.states[base..base + self.n_paths * self.state_dim]
    }

    #[inline]
    fn numeraire(&self, step_idx: usize, path_idx: usize) -> T {
        self.numeraires[step_idx * self.n_paths + path_idx]
    }

    #[inline]
    fn numeraire_slice(&self, step_idx: usize) -> &[T] {
        let base = step_idx * self.n_paths;
        &self.numeraires[base..base + self.n_paths]
    }
}

pub(crate) fn scramble_seed_u32(seed: u64) -> u32 {
    let folded = (seed ^ (seed >> 32)) as u32;
    if folded == 0 { 1 } else { folded }
}

fn simulate_cam_paths<T: Real>(
    cam: &CrossAssetModel<T>,
    market: &CamMarketData<'_, T>,
    propagator: Option<&CrossAssetStepPropagator<T>>,
    sim_grid: &[f64],
    n_paths: usize,
    seed: u64,
    generator: CamPathGenerator,
) -> Result<SimPaths<T>, CamAmcCubeError> {
    let n_times = sim_grid.len();
    let d = cam.state_dim();
    let x0 = cam.initial_state();
    let z0_idx = cam.ir_state_idx(0);

    let mut states = path_buffer(n_times, n_paths, d, T::zero())?;
    let mut numeraires = path_buffer(n_times, n_paths, 1, T::one())?;

    // Step 0 (t = 0): all paths start at X(0) with N_0(0, 0) = 1.
    for p in 0..n_paths {
        let dst = &mut states[p * d..(p + 1) * d];
        dst.copy_from_slice(&x0);
    }

    let Some(prop) = propagator else {
        return Ok(SimPaths {
            has_random_draws: false,
            times: sim_grid.to_vec(),
            n_paths,
            state_dim: d,
            states,
            numeraires,
        });
    };

    let n_steps = prop.num_steps();
    let max_rank = prop
        .steps()
        .iter()
        .map(|s| s.active_rank)
        .max()
        .unwrap_or(0);

    match generator {
        CamPathGenerator::PhiloxAntithetic => {
            let rng = PhiloxRng::new(seed);
            let blocks_per_step = max_rank.div_ceil(4).max(1);
            let mut z_plus = vec![T::zero(); max_rank];
            let mut z_minus = vec![T::zero(); max_rank];
            let mut curr_plus = vec![T::zero(); d];
            let mut curr_minus = vec![T::zero(); d];
            let mut next_plus = vec![T::zero(); d];
            let mut next_minus = vec![T::zero(); d];

            for pair in 0..n_paths.div_ceil(2) {
                let p_plus = 2 * pair;
                let p_minus = p_plus + 1;
                let has_minus = p_minus < n_paths;
                curr_plus.copy_from_slice(&x0);
                if has_minus {
                    curr_minus.copy_from_slice(&x0);
                }

                for k in 0..n_steps {
                    let step = prop.step(k);
                    let rank = step.active_rank;
                    for block in 0..rank.div_ceil(4) {
                        let key = (k * blocks_per_step + block) as u32;
                        let draw = rng.normal4(pair as u64, key);
                        for (lane, &g) in draw.iter().enumerate() {
                            let r = block * 4 + lane;
                            if r < rank {
                                z_plus[r] = T::from_f64(g);
                                z_minus[r] = T::from_f64(-g);
                            }
                        }
                    }

                    step.advance(&curr_plus, &z_plus[..rank], &mut next_plus);
                    let t_next = sim_grid[k + 1];
                    let off_plus = ((k + 1) * n_paths + p_plus) * d;
                    states[off_plus..off_plus + d].copy_from_slice(&next_plus);
                    numeraires[(k + 1) * n_paths + p_plus] =
                        cam.ir[0].numeraire(&market.ir_curve(0), t_next, next_plus[z0_idx]);
                    std::mem::swap(&mut curr_plus, &mut next_plus);

                    if has_minus {
                        step.advance(&curr_minus, &z_minus[..rank], &mut next_minus);
                        let off_minus = ((k + 1) * n_paths + p_minus) * d;
                        states[off_minus..off_minus + d].copy_from_slice(&next_minus);
                        numeraires[(k + 1) * n_paths + p_minus] =
                            cam.ir[0].numeraire(&market.ir_curve(0), t_next, next_minus[z0_idx]);
                        std::mem::swap(&mut curr_minus, &mut next_minus);
                    }
                }
            }
        }
        CamPathGenerator::SobolQmc => {
            let total_dim: usize = prop.steps().iter().map(|s| s.active_rank).sum();
            if total_dim > MAX_SOBOL_DIMENSION {
                return Err(CamAmcCubeError::InvalidConfiguration(format!(
                    "Sobol QMC dimension {total_dim} exceeds maximum {MAX_SOBOL_DIMENSION}"
                )));
            }
            let mut sobol = if total_dim > 0 {
                Some(
                    QuantLibBurleySobol::try_new(total_dim, scramble_seed_u32(seed))
                        .map_err(|e| CamAmcCubeError::Qmc(e.to_string()))?,
                )
            } else {
                None
            };
            let mut raw_normals = vec![0.0_f64; total_dim];
            let mut step_draws = vec![T::zero(); max_rank];
            let mut curr = vec![T::zero(); d];
            let mut next = vec![T::zero(); d];

            for p in 0..n_paths {
                if let Some(sobol_gen) = sobol.as_mut() {
                    sobol_gen
                        .next_normal_point(&mut raw_normals)
                        .map_err(|e| CamAmcCubeError::Qmc(e.to_string()))?;
                }
                curr.copy_from_slice(&x0);
                let mut dim_cursor = 0usize;
                for k in 0..n_steps {
                    let step = prop.step(k);
                    let rank = step.active_rank;
                    for r in 0..rank {
                        step_draws[r] = T::from_f64(raw_normals[dim_cursor + r]);
                    }
                    dim_cursor += rank;
                    step.advance(&curr, &step_draws[..rank], &mut next);
                    let t_next = sim_grid[k + 1];
                    let off = ((k + 1) * n_paths + p) * d;
                    states[off..off + d].copy_from_slice(&next);
                    numeraires[(k + 1) * n_paths + p] =
                        cam.ir[0].numeraire(&market.ir_curve(0), t_next, next[z0_idx]);
                    std::mem::swap(&mut curr, &mut next);
                }
            }
        }
    }

    Ok(SimPaths {
        has_random_draws: max_rank > 0,
        times: sim_grid.to_vec(),
        n_paths,
        state_dim: d,
        states,
        numeraires,
    })
}

// ---------------------------------------------------------------------------
// Analytical Trade Valuation Helpers
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn fx_spot_for_ccy<T: Real>(cam: &CrossAssetModel<T>, state: &[T], ccy_idx: usize) -> T {
    if ccy_idx == 0 {
        T::one()
    } else {
        state[cam.fx_state_idx(ccy_idx - 1)].exp()
    }
}

/// Evaluates the exact floating-leg PV (without notional exchanges, per unit notional) in
/// currency `ccy_idx` at time `t_m`, respecting fixing-in-advance for any active mid-period
/// coupon $s_{j^*} < t_m < T_{j^*}$.
// P(t,front)/P(reset,front) - P(t,last) after a fixing, or
// P(t,start) - P(t,last) beforehand. For a small difference, use the
// unrounded forward growth over each interval, including the historic one.
pub(crate) struct FloatingLeg<S> {
    pub value: S,
    pub head: S,
    pub tail: S,
    pub front: f64,
    pub reset: Option<f64>,
}

pub(crate) trait FloatingCurve<S>
where
    S: Copy
        + std::ops::Add<Output = S>
        + std::ops::Sub<Output = S>
        + std::ops::Mul<Output = S>
        + std::ops::Div<Output = S>,
{
    fn bond(&self, t: f64, end: f64, z: S) -> S;
    fn growth(&self, t: f64, z: S, start: f64, end: f64) -> S;
    fn difference(gap: S, base: S, precise: impl FnOnce() -> S) -> S;
    fn leg(
        &self,
        t: f64,
        z: S,
        start: f64,
        pay: f64,
        last: f64,
        mut z_at: impl FnMut(f64) -> Option<S>,
    ) -> FloatingLeg<S> {
        let tail = self.bond(t, last, z);
        let reset = (start < t - time_tol(t)).then(|| z_at(start).unwrap_or(z));
        let front = if reset.is_some() { pay } else { start.max(t) };
        let base = self.bond(t, front, z);
        let head = reset.map_or(base, |zr| base / self.bond(start, pay, zr));
        let gap = head - tail;
        let value = Self::difference(gap, tail, || {
            let live = self.growth(t, z, front, last);
            let growth = reset.map_or(live, |zr| {
                let fixed = self.growth(start, zr, start, pay);
                (live + fixed) + live * fixed
            });
            tail * growth
        });
        FloatingLeg {
            value,
            head,
            tail,
            front,
            reset: reset.map(|_| start),
        }
    }
    fn coupon(&self, s: f64, t: f64, z: S, one: S) -> (S, S) {
        let inv = one / self.bond(s, t, z);
        let gap = inv - one;
        let amount = Self::difference(gap, one, || self.growth(s, z, s, t));
        (amount, inv)
    }
}

// A curve built from explicit zero quotes can supply its forward carry
// directly. Other yield structures retain their own discount semantics.
pub(crate) trait ForwardCarry<T: Real>: YieldTermStructure<T> {
    fn carry(&self, start: f64, end: f64) -> Option<T>;
}
impl<T: Real> ForwardCarry<T> for ql_curves::ZeroCurve<T> {
    fn carry(&self, start: f64, end: f64) -> Option<T> {
        let b = self.zero_rate(end);
        if start == 0. {
            return Some(b * end);
        }
        let a = self.zero_rate(start);
        Some((b - a) * end + a * (end - start))
    }
}
impl<T: Real> ForwardCarry<T> for DynCurveRef<'_, T> {
    fn carry(&self, start: f64, end: f64) -> Option<T> {
        self.0.flat_zero_rate().map(|r| r * (end - start))
    }
}
impl<T: Real, C: ForwardCarry<T>> FloatingCurve<T> for (&ql_models::IrLgm1fParametrization<T>, &C) {
    fn bond(&self, t: f64, end: f64, z: T) -> T {
        self.0.discount_bond(self.1, t, end, z)
    }
    fn growth(&self, t: f64, z: T, start: f64, end: f64) -> T {
        if start == end {
            return T::zero();
        }
        if let Some(carry) = self.1.carry(start, end) {
            let ir = self.0;
            let dh = ir.h_increment(start, end);
            return (carry + dh * z + dh * (ir.h(start) + ir.h(end)) * ir.zeta(t) * 0.5).exp_m1();
        }
        ql_models::CamImpliedYieldCurve::try_new(self.0, self.1, t, z)
            .and_then(|c| c.forward_ibor_rate(start, end, Some(1.)))
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
    fn difference(gap: T, base: T, precise: impl FnOnce() -> T) -> T {
        if gap.val().abs() <= crate::cube::SMALL_INTEREST * base.val().abs()
            && gap.all_lanes_finite()
        {
            precise()
        } else {
            gap
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_floating_leg_unit_pv<T: Real>(
    ir: &ql_models::IrLgm1fParametrization<T>,
    curve: &impl ForwardCarry<T>,
    start_time: f64,
    payment_times: &[f64],
    accruals: &[f64],
    spread: T,
    t_m: f64,
    z_now: T,
    z_at_reset: impl FnMut(f64) -> Option<T>,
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
    let mut pv = (ir, curve)
        .leg(t_m, z_now, s_first, t_first, t_last, z_at_reset)
        .value;
    if spread.val() != 0.0 || spread.has_nonzero_derivative_lanes() {
        let mut spread_pv = T::zero();
        for j in first_idx..payment_times.len() {
            let p_j = ir.discount_bond(curve, t_m, payment_times[j], z_now);
            spread_pv += T::from_f64(accruals[j]) * p_j;
        }
        pv += spread * spread_pv;
    }
    pv
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_fixed_leg_unit_pv<T: Real>(
    ir: &ql_models::IrLgm1fParametrization<T>,
    curve: &impl YieldTermStructure<T>,
    payment_times: &[f64],
    accruals: &[f64],
    fixed_rate: T,
    t_m: f64,
    z_now: T,
) -> T {
    let mut fixed_pv = T::zero();
    for (&tp, &tau) in payment_times.iter().zip(accruals) {
        if tp > t_m + time_tol(tp) {
            fixed_pv += T::from_f64(tau) * ir.discount_bond(curve, t_m, tp, z_now);
        }
    }
    fixed_rate * fixed_pv
}

fn eval_vanilla_swap_at<T: Real>(
    cam: &CrossAssetModel<T>,
    market: &CamMarketData<'_, T>,
    swap: &CamVanillaSwap<T>,
    t_m: f64,
    state: &[T],
    z_at_reset: impl FnMut(f64) -> Option<T>,
) -> T {
    let Some(&t_last) = swap.payment_times.last() else {
        return T::zero();
    };
    if t_m >= t_last - time_tol(t_last) {
        return T::zero();
    }
    let z_c = state[cam.ir_state_idx(swap.ccy_idx)];
    let float_pv = eval_floating_leg_unit_pv(
        &cam.ir[swap.ccy_idx],
        &market.ir_curve(swap.ccy_idx),
        swap.start_time,
        &swap.payment_times,
        &swap.accruals,
        T::zero(),
        t_m,
        z_c,
        z_at_reset,
    );
    let fixed_pv = eval_fixed_leg_unit_pv(
        &cam.ir[swap.ccy_idx],
        &market.ir_curve(swap.ccy_idx),
        &swap.payment_times,
        &swap.accruals,
        swap.fixed_rate,
        t_m,
        z_c,
    );
    let ccy_pv = swap.notional
        * if swap.is_payer {
            float_pv - fixed_pv
        } else {
            fixed_pv - float_pv
        };
    ccy_pv * fx_spot_for_ccy(cam, state, swap.ccy_idx)
}

fn eval_fx_forward_at<T: Real>(
    cam: &CrossAssetModel<T>,
    market: &CamMarketData<'_, T>,
    fwd: &CamFxForward<T>,
    t_m: f64,
    state: &[T],
) -> T {
    if t_m >= fwd.maturity - time_tol(fwd.maturity) {
        return T::zero();
    }
    let z0 = state[cam.ir_state_idx(0)];
    let zf = state[cam.ir_state_idx(fwd.foreign_ccy_idx)];
    let s_fx = fx_spot_for_ccy(cam, state, fwd.foreign_ccy_idx);
    let p0 = cam.ir[0].discount_bond(&market.ir_curve(0), t_m, fwd.maturity, z0);
    let pf = cam.ir[fwd.foreign_ccy_idx].discount_bond(
        &market.ir_curve(fwd.foreign_ccy_idx),
        t_m,
        fwd.maturity,
        zf,
    );
    let raw = fwd.foreign_notional * s_fx * pf - fwd.domestic_notional * p0;
    if fwd.receive_foreign { raw } else { -raw }
}

#[allow(clippy::too_many_arguments)]
fn eval_xccy_constant_leg_pv<T: Real>(
    cam: &CrossAssetModel<T>,
    market: &CamMarketData<'_, T>,
    ccy_idx: usize,
    notional: T,
    start_time: f64,
    payment_times: &[f64],
    accruals: &[f64],
    leg: XccyLegKind<T>,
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
    let curve = market.ir_curve(ccy_idx);
    let mut unit_pv = match leg {
        XccyLegKind::Fixed { rate } => eval_fixed_leg_unit_pv(
            &cam.ir[ccy_idx],
            &market.ir_curve(ccy_idx),
            payment_times,
            accruals,
            rate,
            t_m,
            z_now,
        ),
        XccyLegKind::Floating { spread } => eval_floating_leg_unit_pv(
            &cam.ir[ccy_idx],
            &market.ir_curve(ccy_idx),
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
        unit_pv += ir.discount_bond(&curve, t_m, t_last, z_now);
    }
    if exchange_initial && t_m < start_time - time_tol(start_time) {
        unit_pv -= ir.discount_bond(&curve, t_m, start_time, z_now);
    }
    notional * unit_pv
}

fn eval_const_notional_xccy_at<T: Real>(
    cam: &CrossAssetModel<T>,
    market: &CamMarketData<'_, T>,
    xccy: &CamConstNotionalXccyFixedFloat<T>,
    t_m: f64,
    state: &[T],
    mut z_at_reset: impl FnMut(usize, f64) -> Option<T>,
) -> T {
    let z0 = state[cam.ir_state_idx(0)];
    let zf = state[cam.ir_state_idx(xccy.foreign_ccy_idx)];
    let s_fx = fx_spot_for_ccy(cam, state, xccy.foreign_ccy_idx);

    let dom_pv = eval_xccy_constant_leg_pv(
        cam,
        market,
        0,
        xccy.domestic_notional,
        xccy.start_time,
        &xccy.payment_times,
        &xccy.accruals,
        xccy.domestic_leg,
        xccy.exchange_initial_notional,
        xccy.exchange_final_notional,
        t_m,
        z0,
        |s| z_at_reset(0, s),
    );
    let for_pv = eval_xccy_constant_leg_pv(
        cam,
        market,
        xccy.foreign_ccy_idx,
        xccy.foreign_notional,
        xccy.start_time,
        &xccy.payment_times,
        &xccy.accruals,
        xccy.foreign_leg,
        xccy.exchange_initial_notional,
        xccy.exchange_final_notional,
        t_m,
        zf,
        |s| z_at_reset(xccy.foreign_ccy_idx, s),
    );
    let diff = s_fx * for_pv - dom_pv;
    if xccy.receive_foreign_leg {
        diff
    } else {
        -diff
    }
}

/// Exact cross-asset convexity factor $\exp(\gamma_j(t_m))$ for period $[s_j, T_j]$ ($t_m < s_j$)
/// of an MtM FX-resetting cross-currency swap:
/// $$\gamma_j(t_m) = -(H_0(T_j) - H_0(s_j)) \int_{t_m}^{s_j} \alpha_0(u)\Bigl[(H_0(s_j) - H_0(u))\alpha_0(u) + \rho_{z_0, x_f}\sigma_{x_f}(u) - \rho_{z_0, z_f}(H_f(s_j) - H_f(u))\alpha_f(u)\Bigr]\,du.$$
fn precompute_fx_reset_convexity_at<T: Real>(
    cam: &CrossAssetModel<T>,
    xccy: &CamFxResetSwap<T>,
    t_m: f64,
) -> Vec<T> {
    let f_ccy = xccy.foreign_ccy_idx;
    let fx_idx = f_ccy - 1;
    let rho_0_fx = cam.corr[cam.ir_factor_idx(0)][cam.fx_factor_idx(fx_idx)];
    let rho_0_f = cam.corr[cam.ir_factor_idx(0)][cam.ir_factor_idx(f_ccy)];

    let mut knots = Vec::new();
    knots.extend_from_slice(cam.ir[0].knot_times());
    knots.extend_from_slice(cam.ir[f_ccy].knot_times());
    knots.extend_from_slice(cam.fx[fx_idx].knot_times());
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|a, b| same_sim_time(*a, *b));

    let rule = gauss_legendre(16);
    let nodes = rule.nodes();
    let weights = rule.weights();

    let mut factors = Vec::with_capacity(xccy.payment_times.len());
    for j in 0..xccy.payment_times.len() {
        let s_j = if j == 0 {
            xccy.start_time
        } else {
            xccy.payment_times[j - 1]
        };
        let t_j = xccy.payment_times[j];
        if s_j <= t_m + time_tol(t_m) {
            factors.push(T::one());
            continue;
        }
        let dh0 = cam.ir[0].h(t_j) - cam.ir[0].h(s_j);
        let h0_s = cam.ir[0].h(s_j);
        let hf_s = cam.ir[f_ccy].h(s_j);

        let mut bounds = Vec::with_capacity(knots.len() + 2);
        bounds.push(t_m);
        for &k in &knots {
            if k > t_m + 1e-13 && k < s_j - 1e-13 && k - *bounds.last().unwrap() > 1e-13 {
                bounds.push(k);
            }
        }
        bounds.push(s_j);

        let mut integral = T::zero();
        for pair in bounds.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let span = b - a;
            if span <= 0.0 {
                continue;
            }
            let n_sub = ((span * 2.0).ceil() as usize).clamp(1, 32);
            let sub_dt = span / n_sub as f64;
            for sub in 0..n_sub {
                let sa = a + sub as f64 * sub_dt;
                let sb = if sub + 1 == n_sub { b } else { sa + sub_dt };
                let mid = 0.5 * (sa + sb);
                let half = 0.5 * (sb - sa);
                let mut sub_sum = T::zero();
                for (&x, &w) in nodes.iter().zip(weights.iter()) {
                    let u = mid + half * x;
                    let a0 = cam.ir[0].alpha(u);
                    let af = cam.ir[f_ccy].alpha(u);
                    let sx = cam.fx[fx_idx].sigma(u);
                    let term = (h0_s - cam.ir[0].h(u)) * a0 + rho_0_fx * sx
                        - rho_0_f * (hf_s - cam.ir[f_ccy].h(u)) * af;
                    sub_sum += (a0 * term) * w;
                }
                integral += sub_sum * half;
            }
        }
        factors.push((-dh0 * integral).exp());
    }
    factors
}

#[allow(clippy::too_many_arguments)]
fn eval_fx_reset_swap_at<T: Real>(
    cam: &CrossAssetModel<T>,
    market: &CamMarketData<'_, T>,
    xccy: &CamFxResetSwap<T>,
    t_m: f64,
    state: &[T],
    convexity_factors: &[T],
    mut dom_and_fx_at_reset: impl FnMut(f64) -> Option<(T, T)>,
    for_z_at_reset: impl FnMut(f64) -> Option<T>,
) -> T {
    let n_periods = xccy.payment_times.len();
    let Some(&t_last) = xccy.payment_times.last() else {
        return T::zero();
    };
    if t_m >= t_last - time_tol(t_last) {
        return T::zero();
    }

    let f_ccy = xccy.foreign_ccy_idx;
    let z0 = state[cam.ir_state_idx(0)];
    let zf = state[cam.ir_state_idx(f_ccy)];
    let s_fx = fx_spot_for_ccy(cam, state, f_ccy);

    // Foreign constant-notional leg converted to domestic currency.
    let for_pv = eval_xccy_constant_leg_pv(
        cam,
        market,
        f_ccy,
        xccy.foreign_notional,
        xccy.start_time,
        &xccy.payment_times,
        &xccy.accruals,
        xccy.foreign_leg,
        xccy.exchange_initial_notional,
        xccy.exchange_final_notional,
        t_m,
        zf,
        for_z_at_reset,
    );
    let for_dom_pv = s_fx * for_pv;

    // Domestic FX-resetting leg valued conditionally in domestic currency.
    let ir0 = &cam.ir[0];
    let irf = &cam.ir[f_ccy];
    let c0 = market.ir_curve(0);
    let cf = market.ir_curve(f_ccy);
    let nf = xccy.foreign_notional;

    let Some(first_idx) = xccy
        .payment_times
        .iter()
        .position(|&tp| tp > t_m + time_tol(tp))
    else {
        return T::zero();
    };

    let mut dom_pv = T::zero();
    if xccy.exchange_initial_notional && t_m < xccy.start_time - time_tol(xccy.start_time) {
        dom_pv -= nf * s_fx * irf.discount_bond(&cf, t_m, xccy.start_time, zf);
    }

    for j in first_idx..n_periods {
        let s_j = if j == 0 {
            xccy.start_time
        } else {
            xccy.payment_times[j - 1]
        };
        let t_j = xccy.payment_times[j];
        let tau_j = T::from_f64(xccy.accruals[j]);
        let returns_principal = xccy.returns_principal(j);

        if s_j <= t_m + time_tol(t_m) {
            // Reset has already occurred at s_j <= t_m: use realized simulated FX and rate.
            let (z0_s, fx_s) = dom_and_fx_at_reset(s_j).unwrap_or((z0, s_fx));
            let p0_now_tj = ir0.discount_bond(&c0, t_m, t_j, z0);
            let coupon_plus_ret = match xccy.domestic_leg {
                XccyLegKind::Fixed { rate } => {
                    let principal_ret = if returns_principal {
                        T::one()
                    } else {
                        T::zero()
                    };
                    (rate * tau_j + principal_ret) * p0_now_tj
                }
                XccyLegKind::Floating { spread } => {
                    let p0_s_tj = ir0.discount_bond(&c0, s_j, t_j, z0_s);
                    let extra = if returns_principal {
                        T::zero()
                    } else {
                        -T::one()
                    };
                    (T::one() / p0_s_tj + spread * tau_j + extra) * p0_now_tj
                }
            };
            dom_pv += nf * fx_s * coupon_plus_ret;
        } else {
            // Future reset s_j > t_m: exact analytical conditional expectation A_j(t_m).
            let pf_sj = irf.discount_bond(&cf, t_m, s_j, zf);
            let p0_sj = ir0.discount_bond(&c0, t_m, s_j, z0);
            let p0_tj = ir0.discount_bond(&c0, t_m, t_j, z0);
            let a_j = s_fx * pf_sj * (p0_tj / p0_sj) * convexity_factors[j];

            match xccy.domestic_leg {
                XccyLegKind::Fixed { rate } => {
                    let mult = if returns_principal {
                        T::one() + rate * tau_j
                    } else {
                        rate * tau_j
                    };
                    dom_pv += nf * mult * a_j;
                }
                XccyLegKind::Floating { spread } => {
                    dom_pv += nf * s_fx * pf_sj;
                    let a_mult = if returns_principal {
                        spread * tau_j
                    } else {
                        spread * tau_j - T::one()
                    };
                    if a_mult.val() != 0.0 || a_mult.has_nonzero_derivative_lanes() {
                        dom_pv += nf * a_mult * a_j;
                    }
                }
            }
        }

        // Intermediate MtM principal reset outflow -N_f * S_FX(T_j) at T_j for j < M - 1.
        if j + 1 < n_periods {
            dom_pv -= nf * s_fx * irf.discount_bond(&cf, t_m, t_j, zf);
        }
    }

    let diff = for_dom_pv - dom_pv;
    if xccy.receive_foreign_leg {
        diff
    } else {
        -diff
    }
}

fn precompute_zciis_base_factor<T: Real>(
    cam: &CrossAssetModel<T>,
    market: &CamMarketData<'_, T>,
    zciis: &CamZeroCouponInflationSwap<T>,
    t_m: f64,
) -> Result<T, CamAmcCubeError> {
    if t_m >= zciis.maturity - time_tol(zciis.maturity) {
        return Ok(T::zero());
    }
    let (idx0, fwd0) = cam.inf_dk_index_and_forward_ratio(
        zciis.inf_idx,
        &market.inf_curve(zciis.inf_idx),
        t_m,
        zciis.maturity,
        T::zero(),
        T::zero(),
    )?;
    Ok(idx0 * fwd0)
}

fn eval_zciis_at<T: Real>(
    cam: &CrossAssetModel<T>,
    market: &CamMarketData<'_, T>,
    zciis: &CamZeroCouponInflationSwap<T>,
    t_m: f64,
    state: &[T],
    base_cpi_factor: T,
) -> T {
    if t_m >= zciis.maturity - time_tol(zciis.maturity) {
        return T::zero();
    }
    let inf_comp = &cam.inf[zciis.inf_idx];
    let ccy = inf_comp.currency_idx();
    let (z_inf_idx, y_inf_idx) = cam.inf_state_indices(zciis.inf_idx);
    let z_inf = state[z_inf_idx];
    let y_inf = state[y_inf_idx];
    let z_c = state[cam.ir_state_idx(ccy)];

    let nom_bond = cam.ir[ccy].discount_bond(&market.ir_curve(ccy), t_m, zciis.maturity, z_c);
    let h_inf_t = inf_comp.h(zciis.maturity);
    let cpi_bond = base_cpi_factor * (h_inf_t * z_inf - y_inf).exp() * nom_bond;
    let fixed_factor =
        ((T::one() + zciis.fixed_rate).ln() * T::from_f64(zciis.fixed_term_years)).exp();
    let fixed_pv = fixed_factor * nom_bond;
    let ccy_pv = zciis.notional
        * if zciis.receive_inflation {
            cpi_bond - fixed_pv
        } else {
            fixed_pv - cpi_bond
        };
    ccy_pv * fx_spot_for_ccy(cam, state, ccy)
}

// ---------------------------------------------------------------------------
// Smooth C2 Gate & AD-Preserving Multivariate Ridge Regression
// ---------------------------------------------------------------------------

#[inline]
fn smooth_step_c2<T: Real>(x: T, threshold: T, half_width: f64) -> T {
    x.smooth_heaviside_c2(threshold, half_width)
        .max_val(T::zero())
        .min_val(T::one())
}

pub(crate) fn deflated_intrinsic<T: Real>(pv: T, numeraire: T) -> Result<T, CamAmcCubeError> {
    let value = pv / numeraire;
    if !numeraire.all_lanes_finite() || numeraire.val() <= 0. || !value.all_lanes_finite() {
        return Err(CamAmcCubeError::NonFiniteValue(
            "Bermudan exercise value".into(),
        ));
    }
    Ok(value)
}

fn exercise_weight<T: Real>(intrinsic: T, continuation: T, width: f64) -> T {
    if intrinsic.val() <= 0. {
        return T::zero();
    }
    let gate = smooth_step_c2(intrinsic, continuation, width);
    // If the fuzzy boundary extends below zero, taper its overlapping
    // portion to zero with matching first and second derivatives.
    let overlap = T::from_f64(width) - continuation;
    if intrinsic.val() < overlap.val() {
        gate * smooth_step_c2(intrinsic / overlap, T::from_f64(0.5), 0.5)
    } else {
        gate
    }
}

/// Check the dense Gram, design and polynomial buffers before enumerating terms.
pub(crate) fn generate_multi_indices<T: Real>(
    max_degree: usize,
    active: &[bool],
    design_rows: usize,
    polynomial_rows: usize,
) -> Result<Vec<Vec<usize>>, CubeError> {
    let count = active.iter().filter(|&&a| a).count();
    let nb =
        ql_math::total_degree_basis_size(count, max_degree).ok_or(CubeError::DimensionOverflow)?;
    let stride = max_degree
        .checked_add(1)
        .ok_or(CubeError::DimensionOverflow)?;
    for (rows, cols) in [(nb, nb), (design_rows, nb), (polynomial_rows, stride)] {
        let n = rows.checked_mul(cols).ok_or(CubeError::DimensionOverflow)?;
        std::alloc::Layout::array::<T>(n).map_err(|_| CubeError::DimensionOverflow)?;
    }
    ql_math::total_degree_multi_indices(active, max_degree).ok_or(CubeError::DimensionOverflow)
}

pub(crate) fn standardized_value<T: Real>(x: T, mean: T, std: T) -> T {
    if (x.val() - mean.val()).is_finite() {
        (x - mean) / std
    } else {
        x / std - mean / std
    }
}

pub(crate) fn eval_poly_1d<T: Real>(z: T, max_deg: usize, kind: CamAmcBasisKind, out: &mut [T]) {
    out[0] = T::one();
    if max_deg == 0 {
        return;
    }
    match kind {
        CamAmcBasisKind::Monomial => {
            let mut pow = T::one();
            for slot in out.iter_mut().take(max_deg + 1).skip(1) {
                pow *= z;
                *slot = pow;
            }
        }
        CamAmcBasisKind::Chebyshev => {
            // Evaluate Chebyshev T_n on scaled standardized coordinate u = z / 2.
            let u = z * T::from_f64(0.5);
            out[1] = u;
            let mut t_prev2 = T::one();
            let mut t_prev1 = u;
            let two_u = u * T::from_f64(2.0);
            for slot in out.iter_mut().take(max_deg + 1).skip(2) {
                let t_n = two_u * t_prev1 - t_prev2;
                *slot = t_n;
                t_prev2 = t_prev1;
                t_prev1 = t_n;
            }
        }
        CamAmcBasisKind::Hermite => {
            out[1] = z;
            let mut h_prev2 = T::one();
            let mut h_prev1 = z;
            let mut fact = 1.0_f64;
            for (n, slot) in out.iter_mut().enumerate().take(max_deg + 1).skip(2) {
                let n_f = n as f64;
                let h_n = z * h_prev1 - T::from_f64(n_f - 1.0) * h_prev2;
                fact *= n_f;
                *slot = h_n / T::from_f64(fact.sqrt());
                h_prev2 = h_prev1;
                h_prev1 = h_n;
            }
        }
    }
}

struct FittedRegression<T: Real> {
    means: Vec<T>,
    stds: Vec<T>,
    active: Vec<bool>,
    multi_indices: Vec<Vec<usize>>,
    max_degree: usize,
    kind: CamAmcBasisKind,
    beta: Vec<T>,
}

impl<T: Real> FittedRegression<T> {
    /// Fits a weighted ridge regression model minimizing
    /// $\frac{1}{P} \sum_p \bigl(w_p \cdot \psi(x_p)^\top \beta - y_p\bigr)^2 + \lambda \|\beta_{1..}\|_2^2$
    /// in full `<T: Real>` arithmetic to preserve pathwise AD derivatives.
    fn fit_weighted(
        config: &CamAmcCubeConfig,
        train: &SimPaths<T>,
        features: &[T],
        targets: &[T],
        weights: Option<&[T]>,
        feat_dim: usize,
        max_degree: usize,
    ) -> Result<Self, CamAmcCubeError> {
        let overlaps = match config.path_generator {
            CamPathGenerator::PhiloxAntithetic => config.training_seed == config.valuation_seed,
            CamPathGenerator::SobolQmc => {
                scramble_seed_u32(config.training_seed) == scramble_seed_u32(config.valuation_seed)
            }
        };
        if train.has_random_draws && overlaps {
            return Err(CamAmcCubeError::InvalidConfiguration(
                "AMC regression requires independent training and valuation streams".into(),
            ));
        }
        let n_paths = train.n_paths;
        let kind = config.basis_kind;
        let ridge_lambda = config.ridge_lambda;
        let inv_p = T::from_f64(1.0 / n_paths as f64);
        let (means, stds, active) =
            standardized_feature_moments(n_paths, feat_dim, |p, j| features[p * feat_dim + j]);
        let multi_indices = generate_multi_indices::<T>(max_degree, &active, 0, feat_dim)?;
        let nb = multi_indices.len();

        let mut gram = vec![T::zero(); nb * nb];
        let mut sums = vec![ExposureSum::new(); nb];
        let mut poly_1d = vec![T::zero(); (max_degree + 1) * feat_dim];
        let mut phi = vec![T::zero(); nb];

        for p in 0..n_paths {
            let w_p = weights.map_or(T::one(), |ws| ws[p]);
            if w_p.val() == 0.0 && !w_p.has_nonzero_derivative_lanes() {
                continue;
            }
            let row = &features[p * feat_dim..(p + 1) * feat_dim];
            for j in 0..feat_dim {
                let slice = &mut poly_1d[j * (max_degree + 1)..(j + 1) * (max_degree + 1)];
                if active[j] {
                    let z = standardized_value(row[j], means[j], stds[j]);
                    eval_poly_1d(z, max_degree, kind, slice);
                } else {
                    slice[0] = T::one();
                }
            }
            for (b, idx) in multi_indices.iter().enumerate() {
                let mut prod = w_p;
                for (j, &deg) in idx.iter().enumerate() {
                    if deg > 0 {
                        prod *= poly_1d[j * (max_degree + 1) + deg];
                    }
                }
                phi[b] = prod;
            }
            let y_p = targets[p];
            for i in 0..nb {
                let pi = phi[i];
                sums[i].push(pi * y_p);
                for j in 0..=i {
                    gram[i * nb + j] += pi * phi[j];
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

        if gram[0].val() <= 1e-24 {
            return Ok(Self {
                means,
                stds,
                active,
                multi_indices,
                max_degree,
                kind,
                beta: vec![T::zero(); nb],
            });
        }

        let lower = cholesky_with_ridge_ladder(&gram, nb, ridge_lambda).ok_or_else(|| {
            CamAmcCubeError::SingularRegression(
                "Gram matrix remained non-positive-definite after ridge regularization".into(),
            )
        })?;
        let rhs: Vec<_> = sums
            .into_iter()
            .map(|s| s.per_path_with_zeros(inv_p))
            .collect();
        let beta = dense_cholesky_solve(&lower, &rhs, nb);

        Ok(Self {
            means,
            stds,
            active,
            multi_indices,
            max_degree,
            kind,
            beta,
        })
    }

    fn eval_row(&self, row: &[T], poly_buf: &mut [T]) -> T {
        let feat_dim = self.means.len();
        let stride = self.max_degree + 1;
        for j in 0..feat_dim {
            let slice = &mut poly_buf[j * stride..(j + 1) * stride];
            if self.active[j] {
                let z = standardized_value(row[j], self.means[j], self.stds[j]);
                eval_poly_1d(z, self.max_degree, self.kind, slice);
            } else {
                slice[0] = T::one();
            }
        }
        let mut acc = T::zero();
        for (b, idx) in self.multi_indices.iter().enumerate() {
            let mut prod = T::one();
            for (j, &deg) in idx.iter().enumerate() {
                if deg > 0 {
                    prod *= poly_buf[j * stride + deg];
                }
            }
            acc += self.beta[b] * prod;
        }
        acc
    }

    fn eval_batch(&self, features: &[T], n_paths: usize) -> Vec<T> {
        let feat_dim = self.means.len();
        let mut poly_buf = vec![T::zero(); (self.max_degree + 1) * feat_dim];
        let mut out = Vec::with_capacity(n_paths);
        for p in 0..n_paths {
            let row = &features[p * feat_dim..(p + 1) * feat_dim];
            out.push(self.eval_row(row, &mut poly_buf));
        }
        out
    }
}

pub(crate) fn standardized_feature_moments<T: Real>(
    n_paths: usize,
    n_feat: usize,
    get: impl Fn(usize, usize) -> T,
) -> (Vec<T>, Vec<T>, Vec<bool>) {
    let inv_p = T::from_f64(1.0 / n_paths as f64);
    let mut sums = vec![ExposureSum::new(); n_feat];
    let mut peaks = vec![0.0_f64; n_feat];
    let mut constant = vec![true; n_feat];
    for p in 0..n_paths {
        for (j, sum) in sums.iter_mut().enumerate() {
            let x = get(p, j);
            sum.push(x);
            peaks[j] = peaks[j].max(x.val().abs());
            if constant[j] && p > 0 && x.val() != get(0, j).val() {
                constant[j] = false;
            }
        }
    }
    let mut means = Vec::with_capacity(n_feat);
    let mut active = vec![false; n_feat];
    let mut stds = vec![T::one(); n_feat];
    for j in 0..n_feat {
        let mean = sums[j].per_path(inv_p, T::one());
        means.push(mean);
        if constant[j] {
            continue;
        }
        let sd = crate::metrics::path_std_dev(n_paths, mean, peaks[j], 1e-12, |p| get(p, j));
        if sd.val() != 0.0 {
            active[j] = true;
            stds[j] = sd;
        }
    }
    (means, stds, active)
}

// Leave the intercept unpenalized. Only the successful factorization
// belongs on the differentiation tape.
pub(crate) fn cholesky_with_ridge_ladder<T: Real>(
    gram: &[T],
    nb: usize,
    ridge_lambda: f64,
) -> Option<Vec<T>> {
    let base_ridge = ridge_lambda.max(1e-12);
    let mut regularized = vec![T::zero(); nb * nb];
    for scale in [1.0, 1e2, 1e4, 1e6] {
        let attempt = ql_ad::TapeScope::rollback_on_err(|| {
            regularized.copy_from_slice(gram);
            let lambda = T::from_f64(base_ridge * scale);
            for i in 1..nb {
                regularized[i * nb + i] += lambda;
            }
            dense_cholesky_factor(&regularized, nb, 1e-18)
        });
        if let Ok(lower) = attempt {
            return Some(lower);
        }
    }
    None
}

/// Dense row-major lower-triangular Cholesky factorization $A = L L^\top$.
/// Returns `Err((pivot_index, pivot_value))` if a diagonal pivot is non-finite
/// or at most `min_pivot`.
pub(crate) fn dense_cholesky_factor<T: Real>(
    a: &[T],
    n: usize,
    min_pivot: f64,
) -> Result<Vec<T>, (usize, f64)> {
    let mut lower = vec![T::zero(); n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for m in 0..j {
                sum -= lower[i * n + m] * lower[j * n + m];
            }
            if i == j {
                if !sum.all_lanes_finite() || sum.val() <= min_pivot {
                    return Err((i, sum.val()));
                }
                lower[i * n + i] = sum.sqrt();
            } else {
                lower[i * n + j] = sum / lower[j * n + j];
            }
        }
    }
    Ok(lower)
}

#[inline]
fn dense_cholesky_solve_with<T: Real>(
    n: usize,
    rhs: &[T],
    entry: impl Fn(usize, usize) -> T,
) -> Vec<T> {
    let mut y = vec![T::zero(); n];
    for i in 0..n {
        let mut s = rhs[i];
        for (j, &yj) in y.iter().enumerate().take(i) {
            s -= entry(i, j) * yj;
        }
        y[i] = s / entry(i, i);
    }
    let mut beta = vec![T::zero(); n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for (j, &bj) in beta.iter().enumerate().skip(i + 1) {
            s -= entry(j, i) * bj;
        }
        beta[i] = s / entry(i, i);
    }
    beta
}

pub(crate) fn dense_cholesky_solve<T: Real>(lower: &[T], rhs: &[T], n: usize) -> Vec<T> {
    dense_cholesky_solve_with(n, rhs, |i, j| lower[i * n + j])
}

pub(crate) fn dense_cholesky_solve_f64_lower<T: Real>(
    lower: &[f64],
    rhs: &[T],
    n: usize,
) -> Vec<T> {
    dense_cholesky_solve_with(n, rhs, |i, j| T::from_f64(lower[i * n + j]))
}

fn sample_mean_and_se<T: Real>(
    samples: &[T],
    generator: CamPathGenerator,
) -> Result<(T, f64), CamAmcCubeError> {
    let invalid = |_| CamAmcCubeError::NonFiniteValue("AMC payoff statistic".into());
    let mut stats = AntitheticStats::new(generator == CamPathGenerator::PhiloxAntithetic);
    for sample in samples {
        stats.push(sample.val()).map_err(invalid)?;
    }
    let (_, se) = stats.finish().map_err(invalid)?;
    let mean = exposure_mean(samples);
    if !mean.all_lanes_finite() {
        return Err(CamAmcCubeError::NonFiniteValue("AMC payoff mean".into()));
    }
    Ok((mean, se))
}

// ---------------------------------------------------------------------------
// Trade Dispatch into Exposure Cube (Analytical + 2-Pass Out-of-Sample AMC)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn evaluate_trade_into_cube<T: Real>(
    trade: &CamNettingTrade<T>,
    keep: bool,
    ns_idx: usize,
    cam: &CrossAssetModel<T>,
    market: &CamMarketData<'_, T>,
    x0: &[T],
    config: &CamAmcCubeConfig,
    exposure_times: &[f64],
    cube_to_sim: &[usize],
    val_paths: &SimPaths<T>,
    train_paths: Option<&SimPaths<T>>,
    cube: &mut NpvCube<T>,
) -> Result<(T, f64), CamAmcCubeError> {
    let append = |slot: &mut T, value: T| {
        if keep || !value.all_lanes_finite() {
            *slot += value;
        }
    };
    match trade {
        CamNettingTrade::VanillaSwap(swap) => {
            let t0 =
                eval_analytical_t0_value(cam, market, AnalyticalTradeRef::VanillaSwap(swap), x0)?;
            let np = val_paths.n_paths;
            let z_idx = cam.ir_state_idx(swap.ccy_idx);
            for (m, (&t_m, &sim_k)) in exposure_times.iter().zip(cube_to_sim).enumerate() {
                let first_reset_sim = first_active_reset_sim_idx(
                    swap.start_time,
                    &swap.payment_times,
                    t_m,
                    &val_paths.times,
                )?;
                let slice = cube.time_slice_mut(ns_idx, m);
                for (p, slot) in slice.iter_mut().enumerate().take(np) {
                    let st = val_paths.state(sim_k, p);
                    let mark = eval_vanilla_swap_at(cam, market, swap, t_m, st, |_| {
                        first_reset_sim.map(|rk| val_paths.state(rk, p)[z_idx])
                    });
                    append(slot, mark);
                }
            }
            Ok((t0, 0.0))
        }
        CamNettingTrade::FxForward(fwd) => {
            let t0 = eval_analytical_t0_value(cam, market, AnalyticalTradeRef::FxForward(fwd), x0)?;
            let np = val_paths.n_paths;
            for (m, (&t_m, &sim_k)) in exposure_times.iter().zip(cube_to_sim).enumerate() {
                let slice = cube.time_slice_mut(ns_idx, m);
                for (p, slot) in slice.iter_mut().enumerate().take(np) {
                    let mark = eval_fx_forward_at(cam, market, fwd, t_m, val_paths.state(sim_k, p));
                    append(slot, mark);
                }
            }
            Ok((t0, 0.0))
        }
        CamNettingTrade::ConstNotionalXccy(xccy) => {
            let t0 = eval_analytical_t0_value(
                cam,
                market,
                AnalyticalTradeRef::ConstNotionalXccy(xccy),
                x0,
            )?;
            let np = val_paths.n_paths;
            for (m, (&t_m, &sim_k)) in exposure_times.iter().zip(cube_to_sim).enumerate() {
                let first_reset_sim = first_active_reset_sim_idx(
                    xccy.start_time,
                    &xccy.payment_times,
                    t_m,
                    &val_paths.times,
                )?;
                let slice = cube.time_slice_mut(ns_idx, m);
                for (p, slot) in slice.iter_mut().enumerate().take(np) {
                    let st = val_paths.state(sim_k, p);
                    let mark = eval_const_notional_xccy_at(cam, market, xccy, t_m, st, |ccy, _| {
                        first_reset_sim.map(|rk| val_paths.state(rk, p)[cam.ir_state_idx(ccy)])
                    });
                    append(slot, mark);
                }
            }
            Ok((t0, 0.0))
        }
        CamNettingTrade::FxResetSwap(xccy) => {
            let t0 =
                eval_analytical_t0_value(cam, market, AnalyticalTradeRef::FxResetSwap(xccy), x0)?;
            let np = val_paths.n_paths;
            let z0_idx = cam.ir_state_idx(0);
            let zf_idx = cam.ir_state_idx(xccy.foreign_ccy_idx);
            let fx_idx = cam.fx_state_idx(xccy.foreign_ccy_idx - 1);
            for (m, (&t_m, &sim_k)) in exposure_times.iter().zip(cube_to_sim).enumerate() {
                let conv = precompute_fx_reset_convexity_at(cam, xccy, t_m);
                let first_reset_sim = first_active_reset_sim_idx(
                    xccy.start_time,
                    &xccy.payment_times,
                    t_m,
                    &val_paths.times,
                )?;
                let slice = cube.time_slice_mut(ns_idx, m);
                for (p, slot) in slice.iter_mut().enumerate().take(np) {
                    let st = val_paths.state(sim_k, p);
                    let mark = eval_fx_reset_swap_at(
                        cam,
                        market,
                        xccy,
                        t_m,
                        st,
                        &conv,
                        |_| {
                            first_reset_sim.map(|rk| {
                                let rs = val_paths.state(rk, p);
                                (rs[z0_idx], rs[fx_idx].exp())
                            })
                        },
                        |_| first_reset_sim.map(|rk| val_paths.state(rk, p)[zf_idx]),
                    );
                    append(slot, mark);
                }
            }
            Ok((t0, 0.0))
        }
        CamNettingTrade::ZeroCouponInflationSwap(zciis) => {
            let t0 = eval_analytical_t0_value(
                cam,
                market,
                AnalyticalTradeRef::ZeroCouponInflationSwap(zciis),
                x0,
            )?;
            let np = val_paths.n_paths;
            for (m, (&t_m, &sim_k)) in exposure_times.iter().zip(cube_to_sim).enumerate() {
                let base_factor = precompute_zciis_base_factor(cam, market, zciis, t_m)?;
                let slice = cube.time_slice_mut(ns_idx, m);
                for (p, slot) in slice.iter_mut().enumerate().take(np) {
                    let mark = eval_zciis_at(
                        cam,
                        market,
                        zciis,
                        t_m,
                        val_paths.state(sim_k, p),
                        base_factor,
                    );
                    append(slot, mark);
                }
            }
            Ok((t0, 0.0))
        }
        CamNettingTrade::AmcBermudanSwaption(berm) => {
            let train = train_paths.expect("training paths generated when AMC trade is present");
            evaluate_bermudan_amc(
                berm,
                ns_idx,
                cam,
                market,
                config,
                exposure_times,
                cube_to_sim,
                train,
                val_paths,
                cube,
            )
        }
        CamNettingTrade::AmcFxTarf(tarf) => {
            let train = train_paths.expect("training paths generated when AMC trade is present");
            evaluate_fx_tarf_amc(
                tarf,
                ns_idx,
                cam,
                config,
                exposure_times,
                cube_to_sim,
                train,
                val_paths,
                cube,
            )
        }
        CamNettingTrade::AmcDslScript(dsl) => {
            let train = train_paths.expect("training paths generated when AMC trade is present");
            evaluate_dsl_script_amc(
                dsl,
                ns_idx,
                cam,
                market,
                config,
                exposure_times,
                cube_to_sim,
                train,
                val_paths,
                cube,
            )
        }
    }
}

fn first_active_reset_sim_idx(
    start_time: f64,
    payment_times: &[f64],
    t_m: f64,
    sim_grid: &[f64],
) -> Result<Option<usize>, CamAmcCubeError> {
    let Some(first_idx) = payment_times.iter().position(|&tp| tp > t_m + time_tol(tp)) else {
        return Ok(None);
    };
    let s_first = if first_idx == 0 {
        start_time
    } else {
        payment_times[first_idx - 1]
    };
    if s_first <= t_m + time_tol(t_m) {
        Ok(Some(find_time_index(sim_grid, s_first)?))
    } else {
        Ok(None)
    }
}

// ---------------------------------------------------------------------------
// AMC Trade 1: Multi-Currency Bermudan Swaption (2-Pass Out-of-Sample LSMC)
// ---------------------------------------------------------------------------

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

fn extract_state_features<T: Real>(
    paths: &SimPaths<T>,
    sim_k: usize,
    feature_indices: &[usize],
) -> Vec<T> {
    let np = paths.n_paths;
    let fd = feature_indices.len();
    let mut out = Vec::with_capacity(np * fd);
    for p in 0..np {
        let st = paths.state(sim_k, p);
        for &idx in feature_indices {
            out.push(st[idx]);
        }
    }
    out
}

fn bermudan_underlying_swap<T: Real>(
    berm: &CamAmcBermudanSwaption<T>,
    ex_idx: usize,
) -> CamVanillaSwap<T> {
    let ex_t = berm.exercise_times[ex_idx];
    let swap_start = berm
        .swap_start_times
        .as_ref()
        .map_or(ex_t, |starts| starts[ex_idx]);
    let mut payment_times = Vec::new();
    let mut accruals = Vec::new();
    for (&tp, &tau) in berm.payment_times.iter().zip(&berm.accruals) {
        if tp > swap_start + time_tol(tp) {
            payment_times.push(tp);
            accruals.push(tau);
        }
    }
    CamVanillaSwap {
        ccy_idx: berm.ccy_idx,
        notional: berm.notional,
        fixed_rate: berm.fixed_rate,
        start_time: swap_start,
        payment_times,
        accruals,
        is_payer: berm.is_payer,
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_bermudan_amc<T: Real>(
    berm: &CamAmcBermudanSwaption<T>,
    ns_idx: usize,
    cam: &CrossAssetModel<T>,
    market: &CamMarketData<'_, T>,
    config: &CamAmcCubeConfig,
    exposure_times: &[f64],
    cube_to_sim: &[usize],
    train_paths: &SimPaths<T>,
    val_paths: &SimPaths<T>,
    cube: &mut NpvCube<T>,
) -> Result<(T, f64), CamAmcCubeError> {
    let n_ex = berm.exercise_times.len();
    let ex_swaps: Vec<CamVanillaSwap<T>> = (0..n_ex)
        .map(|j| bermudan_underlying_swap(berm, j))
        .collect();
    let ex_sim_indices: Vec<usize> = berm
        .exercise_times
        .iter()
        .map(|&t| find_time_index(&train_paths.times, t))
        .collect::<Result<_, _>>()?;
    let last_ex_sim_k = *ex_sim_indices.last().unwrap();

    let feat_indices = bermudan_feature_indices(cam, berm.ccy_idx);
    let feat_dim = feat_indices.len();
    let reg_deg = if feat_dim == 1 {
        config.regression_degree.max(3)
    } else {
        config.regression_degree
    };

    // Fit once per simulation date. Several explicit exposure rows may
    // share it, while each contractual exercise keeps its own index.
    let mut dates: Vec<_> = ex_sim_indices
        .iter()
        .enumerate()
        .map(|(j, &k)| (k, Some(j)))
        .collect();
    for (&t, &k) in exposure_times.iter().zip(cube_to_sim) {
        if t > time_tol(0.0) && k < last_ex_sim_k && ex_sim_indices.binary_search(&k).is_err() {
            dates.push((k, None));
        }
    }
    dates.sort_by_key(|&(k, _)| k);
    dates.dedup();

    // Pass 1 (Training): backward dynamic programming on numeraire-deflated values.
    let n_train = train_paths.n_paths;
    let mut v_next = vec![T::zero(); n_train];
    let mut ex_regressions: Vec<Option<FittedRegression<T>>> = (0..n_ex).map(|_| None).collect();
    let mut cube_regressions = HashMap::new();

    for &(sim_k, ex_idx) in dates.iter().rev() {
        let need_cont = ex_idx.is_none_or(|j| j + 1 < n_ex);
        let fitted = if need_cont {
            let feats = extract_state_features(train_paths, sim_k, &feat_indices);
            Some(FittedRegression::fit_weighted(
                config,
                train_paths,
                &feats,
                &v_next,
                None,
                feat_dim,
                reg_deg,
            )?)
        } else {
            None
        };

        if let Some(j) = ex_idx {
            let swap_j = &ex_swaps[j];
            let cont_preds = fitted.as_ref().map(|reg| {
                let feats = extract_state_features(train_paths, sim_k, &feat_indices);
                reg.eval_batch(&feats, n_train)
            });

            for p in 0..n_train {
                let st = train_paths.state(sim_k, p);
                let intrinsic_dom =
                    eval_vanilla_swap_at(cam, market, swap_j, berm.exercise_times[j], st, |_| None);
                let intrinsic_def =
                    deflated_intrinsic(intrinsic_dom, train_paths.numeraire(sim_k, p))?;
                let cont_est = cont_preds
                    .as_ref()
                    .map_or(T::zero(), |preds| preds[p].max_val(T::zero()));
                let w_ex = exercise_weight(intrinsic_def, cont_est, berm.exercise_half_width);
                // Longstaff-Schwartz rule: retain realized continuation value on continuation paths.
                v_next[p] = w_ex * intrinsic_def + (T::one() - w_ex) * v_next[p];
            }
            ex_regressions[j] = fitted;
        } else if let Some(reg) = fitted {
            cube_regressions.insert(sim_k, reg);
        }
    }

    // Pass 2 (Valuation): independent forward pass across valuation paths.
    let n_val = val_paths.n_paths;
    let mut alive = vec![T::one(); n_val];
    let mut exercised_weights = vec![vec![T::zero(); n_val]; n_ex];
    let mut t0_deflated_payoffs = vec![T::zero(); n_val];

    for j in 0..n_ex {
        let sim_k = ex_sim_indices[j];
        let t_ex = berm.exercise_times[j];
        let swap_j = &ex_swaps[j];
        let cont_preds = ex_regressions[j].as_ref().map(|reg| {
            let feats = extract_state_features(val_paths, sim_k, &feat_indices);
            reg.eval_batch(&feats, n_val)
        });

        for p in 0..n_val {
            let st = val_paths.state(sim_k, p);
            let intrinsic_dom = eval_vanilla_swap_at(cam, market, swap_j, t_ex, st, |_| None);
            let intrinsic_def = deflated_intrinsic(intrinsic_dom, val_paths.numeraire(sim_k, p))?;
            let cont_est = cont_preds
                .as_ref()
                .map_or(T::zero(), |preds| preds[p].max_val(T::zero()));
            let w_ex = exercise_weight(intrinsic_def, cont_est, berm.exercise_half_width);
            let ex_w = alive[p] * w_ex;
            exercised_weights[j][p] = ex_w;
            alive[p] *= T::one() - w_ex;
            t0_deflated_payoffs[p] += ex_w * intrinsic_def;
        }
    }

    let (t0_mean, t0_se) = sample_mean_and_se(&t0_deflated_payoffs, config.path_generator)?;

    // Populate cube across all exposure dates t_m (pre-exercise option continuation + post-exercise
    // physical underlying swap MtM).
    let z_ccy_idx = cam.ir_state_idx(berm.ccy_idx);
    for (m, (&t_m, &sim_k)) in exposure_times.iter().zip(cube_to_sim).enumerate() {
        if t_m <= time_tol(0.0) {
            let slice = cube.time_slice_mut(ns_idx, m);
            for slot in slice.iter_mut().take(n_val) {
                *slot += t0_mean;
            }
            continue;
        }

        // The mark follows every exercise mapped to this simulation date.
        let ex_match = ex_sim_indices.iter().rposition(|&ek| ek == sim_k);
        let cont_reg = match ex_match {
            Some(j) => ex_regressions[j].as_ref(),
            None => cube_regressions.get(&sim_k),
        };
        let cont_preds = cont_reg.map(|reg| {
            let feats = extract_state_features(val_paths, sim_k, &feat_indices);
            reg.eval_batch(&feats, n_val)
        });

        // Precompute active reset indices for any underlying swap already entered by sim_k.
        let mut active_ex_swaps: Vec<(usize, Option<usize>)> = Vec::new();
        for (j, &ek) in ex_sim_indices.iter().enumerate() {
            if ek <= sim_k {
                let reset_idx = if matches!(berm.settlement, BermudanSettlement::Physical) {
                    first_active_reset_sim_idx(
                        ex_swaps[j].start_time,
                        &ex_swaps[j].payment_times,
                        t_m,
                        &val_paths.times,
                    )?
                } else {
                    None
                };
                active_ex_swaps.push((j, reset_idx));
            }
        }

        let slice = cube.time_slice_mut(ns_idx, m);
        for (p, slot) in slice.iter_mut().enumerate().take(n_val) {
            // Alive fraction strictly after all exercises <= t_m.
            let mut ex_sum = T::zero();
            for &(j, _) in &active_ex_swaps {
                ex_sum += exercised_weights[j][p];
            }
            let alive_at_m = T::one() - ex_sum;
            let n0 = val_paths.numeraire(sim_k, p);

            let mut mtm = T::zero();
            if let Some(preds) = cont_preds.as_ref() {
                mtm += alive_at_m * n0 * preds[p].max_val(T::zero());
            }

            if matches!(berm.settlement, BermudanSettlement::Physical) {
                let st = val_paths.state(sim_k, p);
                for &(j, reset_idx) in &active_ex_swaps {
                    let w_j = exercised_weights[j][p];
                    if w_j.val() != 0.0 || w_j.has_nonzero_derivative_lanes() {
                        let swap_mtm =
                            eval_vanilla_swap_at(cam, market, &ex_swaps[j], t_m, st, |_| {
                                reset_idx.map(|rk| val_paths.state(rk, p)[z_ccy_idx])
                            });
                        mtm += w_j * swap_mtm;
                    }
                }
            }
            *slot += mtm;
        }
    }

    Ok((t0_mean, t0_se))
}

// ---------------------------------------------------------------------------
// AMC Trade 2: FX Target Accrual Redemption Forward (TARF)
// ---------------------------------------------------------------------------

struct TarfPathTrace<T: Real> {
    /// Deflated domestic cashflow at each fixing `f` on path `p`: `[f * n_paths + p]`.
    deflated_cf: Vec<T>,
    /// Accrued gain after fixing `f` on path `p`: `[f * n_paths + p]`.
    accrued_after: Vec<T>,
    /// Survival weight after fixing `f` on path `p`: `[f * n_paths + p]`.
    alive_after: Vec<T>,
}

fn trace_fx_tarf_paths<T: Real>(
    tarf: &CamAmcFxTarf<T>,
    cam: &CrossAssetModel<T>,
    paths: &SimPaths<T>,
    fixing_sim_indices: &[usize],
) -> TarfPathTrace<T> {
    let n_fix = fixing_sim_indices.len();
    let np = paths.n_paths;
    let fx_idx = cam.fx_state_idx(tarf.foreign_ccy_idx - 1);
    let sign = if tarf.is_long { T::one() } else { -T::one() };

    let mut deflated_cf = vec![T::zero(); n_fix * np];
    let mut accrued_after = vec![T::zero(); n_fix * np];
    let mut alive_after = vec![T::one(); n_fix * np];

    for p in 0..np {
        let mut accrued = T::zero();
        let mut alive = T::one();

        for (f, &sim_k) in fixing_sim_indices.iter().enumerate() {
            let s_fx = paths.state(sim_k, p)[fx_idx].exp();
            let raw_gain = (s_fx - tarf.strike).max_val(T::zero());
            let raw_loss = (tarf.strike - s_fx).max_val(T::zero());
            let uncapped = accrued + raw_gain;
            let ko_w = smooth_step_c2(uncapped, tarf.target, tarf.half_width);

            let eff_gain = match tarf.cap_mode {
                TarfCapMode::Capped => {
                    let rem = (tarf.target - accrued).max_val(T::zero());
                    raw_gain.min_val(rem)
                }
                TarfCapMode::Full => raw_gain,
                TarfCapMode::NoFinalGain => raw_gain * (T::one() - ko_w),
            };

            let cf_dom =
                sign * tarf.notional_foreign * alive * (eff_gain - tarf.leverage * raw_loss);
            deflated_cf[f * np + p] = cf_dom / paths.numeraire(sim_k, p);

            alive *= T::one() - ko_w;
            accrued = uncapped.min_val(tarf.target);

            accrued_after[f * np + p] = accrued;
            alive_after[f * np + p] = alive;
        }
    }

    TarfPathTrace {
        deflated_cf,
        accrued_after,
        alive_after,
    }
}

fn build_tarf_features<T: Real>(
    cam: &CrossAssetModel<T>,
    foreign_ccy_idx: usize,
    paths: &SimPaths<T>,
    trace: &TarfPathTrace<T>,
    sim_k: usize,
    last_fix_opt: Option<usize>,
) -> (Vec<T>, Vec<T>) {
    let np = paths.n_paths;
    let z0_idx = cam.ir_state_idx(0);
    let zf_idx = cam.ir_state_idx(foreign_ccy_idx);
    let fx_idx = cam.fx_state_idx(foreign_ccy_idx - 1);

    let mut features = Vec::with_capacity(np * 4);
    let mut alive_vec = Vec::with_capacity(np);
    for p in 0..np {
        let st = paths.state(sim_k, p);
        let (acc, alive) = match last_fix_opt {
            Some(f) => (
                trace.accrued_after[f * np + p],
                trace.alive_after[f * np + p],
            ),
            None => (T::zero(), T::one()),
        };
        features.push(st[z0_idx]);
        features.push(st[zf_idx]);
        features.push(st[fx_idx]);
        features.push(acc);
        alive_vec.push(alive);
    }
    (features, alive_vec)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_fx_tarf_amc<T: Real>(
    tarf: &CamAmcFxTarf<T>,
    ns_idx: usize,
    cam: &CrossAssetModel<T>,
    config: &CamAmcCubeConfig,
    exposure_times: &[f64],
    cube_to_sim: &[usize],
    train_paths: &SimPaths<T>,
    val_paths: &SimPaths<T>,
    cube: &mut NpvCube<T>,
) -> Result<(T, f64), CamAmcCubeError> {
    let n_fix = tarf.fixing_times.len();
    let fixing_sim_indices: Vec<usize> = tarf
        .fixing_times
        .iter()
        .map(|&t| find_time_index(&train_paths.times, t))
        .collect::<Result<_, _>>()?;

    let train_trace = trace_fx_tarf_paths(tarf, cam, train_paths, &fixing_sim_indices);
    let val_trace = trace_fx_tarf_paths(tarf, cam, val_paths, &fixing_sim_indices);

    let n_train = train_paths.n_paths;
    let n_val = val_paths.n_paths;

    // Out-of-sample t = 0 value and MC standard error from valuation paths.
    let mut val_t0_samples = vec![T::zero(); n_val];
    for f in 0..n_fix {
        let cf_slice = &val_trace.deflated_cf[f * n_val..(f + 1) * n_val];
        for p in 0..n_val {
            val_t0_samples[p] += cf_slice[p];
        }
    }
    let (t0_mean, t0_se) = sample_mean_and_se(&val_t0_samples, config.path_generator)?;

    let mut targets_train = vec![T::zero(); n_train];
    for (m, (&t_m, &sim_k)) in exposure_times.iter().zip(cube_to_sim).enumerate() {
        if t_m <= time_tol(0.0) {
            let slice = cube.time_slice_mut(ns_idx, m);
            for slot in slice.iter_mut().take(n_val) {
                *slot += t0_mean;
            }
            continue;
        }
        let first_future = tarf
            .fixing_times
            .iter()
            .position(|&tf| tf > t_m + time_tol(tf));
        let Some(start_f) = first_future else {
            continue;
        };
        let last_past = start_f.checked_sub(1);

        targets_train.fill(T::zero());
        for f in start_f..n_fix {
            let cf_slice = &train_trace.deflated_cf[f * n_train..(f + 1) * n_train];
            for p in 0..n_train {
                targets_train[p] += cf_slice[p];
            }
        }

        let (train_feats, train_alive) = build_tarf_features(
            cam,
            tarf.foreign_ccy_idx,
            train_paths,
            &train_trace,
            sim_k,
            last_past,
        );
        let reg = FittedRegression::fit_weighted(
            config,
            train_paths,
            &train_feats,
            &targets_train,
            Some(&train_alive),
            4,
            config.regression_degree,
        )?;

        let (val_feats, val_alive) = build_tarf_features(
            cam,
            tarf.foreign_ccy_idx,
            val_paths,
            &val_trace,
            sim_k,
            last_past,
        );
        let preds = reg.eval_batch(&val_feats, n_val);
        let slice = cube.time_slice_mut(ns_idx, m);
        for p in 0..n_val {
            let n0 = val_paths.numeraire(sim_k, p);
            slice[p] += n0 * val_alive[p] * preds[p];
        }
    }

    Ok((t0_mean, t0_se))
}

// ---------------------------------------------------------------------------
// AMC Trade 3: Savine DSL Scripted Trade on CrossAssetModel
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct DslPaymentSlot {
    ccy_idx: usize,
    pay_time: f64,
}

struct DslPrefixProbe {
    compiled: CompiledDslProgram,
    /// Virtual payment lanes `1..=payment_slots.len()` for this event.
    /// Lane `0` is a zero-valued sink for rewritten `Autocall` survival updates.
    payment_slots: Vec<DslPaymentSlot>,
    /// Sentinel lane for post-event `alive`.
    alive_lane: usize,
    /// First sentinel lane for post-event `alive * vars[v]` (`v in 0..n_vars`).
    vars_lane_start: usize,
}

fn strip_earlier_event_payments(stmts: &[DslStmt]) -> Vec<DslStmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for st in stmts {
        match st {
            DslStmt::Assign { .. } => out.push(st.clone()),
            DslStmt::Pay { .. } | DslStmt::Exercise { .. } => {}
            DslStmt::Autocall {
                spot_expr,
                barrier,
                half_width,
                ..
            } => out.push(DslStmt::Autocall {
                spot_expr: spot_expr.clone(),
                barrier: *barrier,
                half_width: *half_width,
                redemption: DslExpr::Const(0.0),
                discount_time: 0.0,
            }),
            DslStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let new_then = strip_earlier_event_payments(then_body);
                let new_else = strip_earlier_event_payments(else_body);
                if !new_then.is_empty() || !new_else.is_empty() {
                    out.push(DslStmt::If {
                        cond: cond.clone(),
                        then_body: new_then,
                        else_body: new_else,
                    });
                }
            }
        }
    }
    out
}

fn intern_dsl_payment_lane(
    ccy_idx: usize,
    pay_time: f64,
    slot_map: &mut HashMap<(usize, u64), usize>,
    slots: &mut Vec<DslPaymentSlot>,
) -> usize {
    let key = (ccy_idx, canonical_f64_bits(pay_time));
    if let Some(&lane) = slot_map.get(&key) {
        lane
    } else {
        let lane = 1 + slots.len();
        slots.push(DslPaymentSlot { ccy_idx, pay_time });
        slot_map.insert(key, lane);
        lane
    }
}

fn route_event_payments_to_virtual_lanes(
    stmts: &[DslStmt],
    slot_map: &mut HashMap<(usize, u64), usize>,
    slots: &mut Vec<DslPaymentSlot>,
) -> Vec<DslStmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for st in stmts {
        match st {
            DslStmt::Assign { .. } => out.push(st.clone()),
            DslStmt::Pay {
                amount,
                currency_index,
                discount_time,
            } => {
                let lane =
                    intern_dsl_payment_lane(*currency_index, *discount_time, slot_map, slots);
                out.push(DslStmt::Pay {
                    amount: amount.clone(),
                    currency_index: lane,
                    discount_time: 0.0,
                });
            }
            DslStmt::Autocall {
                spot_expr,
                barrier,
                half_width,
                redemption,
                discount_time,
            } => {
                let lane = intern_dsl_payment_lane(0, *discount_time, slot_map, slots);
                out.push(DslStmt::Pay {
                    amount: DslExpr::Mul(
                        Box::new(DslExpr::Barrier {
                            x: Box::new(spot_expr.clone()),
                            threshold: *barrier,
                            half_width: *half_width,
                        }),
                        Box::new(redemption.clone()),
                    ),
                    currency_index: lane,
                    discount_time: 0.0,
                });
                out.push(DslStmt::Autocall {
                    spot_expr: spot_expr.clone(),
                    barrier: *barrier,
                    half_width: *half_width,
                    redemption: DslExpr::Const(0.0),
                    discount_time: 0.0,
                });
            }
            DslStmt::Exercise { .. } => {}
            DslStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let new_then = route_event_payments_to_virtual_lanes(then_body, slot_map, slots);
                let new_else = route_event_payments_to_virtual_lanes(else_body, slot_map, slots);
                out.push(DslStmt::If {
                    cond: cond.clone(),
                    then_body: new_then,
                    else_body: new_else,
                });
            }
        }
    }
    out
}

fn build_dsl_prefix_probes(compiled: &CompiledDslProgram) -> Vec<DslPrefixProbe> {
    let n_vars = compiled.program.vars.len();
    let n_events = compiled.program.events.len();

    let mut probes = Vec::with_capacity(n_events);
    for k in 1..=n_events {
        let mut events = Vec::with_capacity(k);
        for ev in &compiled.program.events[..k - 1] {
            events.push(ql_scripting::DslEvent {
                time: ev.time,
                statements: strip_earlier_event_payments(&ev.statements),
            });
        }
        let target_ev = &compiled.program.events[k - 1];
        let mut slot_map: HashMap<(usize, u64), usize> = HashMap::new();
        let mut payment_slots: Vec<DslPaymentSlot> = Vec::new();
        let mut target_stmts = route_event_payments_to_virtual_lanes(
            &target_ev.statements,
            &mut slot_map,
            &mut payment_slots,
        );

        let alive_lane = 1 + payment_slots.len();
        let vars_lane_start = alive_lane + 1;
        let probe_ccy = vars_lane_start + n_vars;

        // Append sentinel Pay statements into extra currency lanes to extract exact
        // post-event `alive` and `alive * vars[v]` directly via `evaluate_compiled_dsl_path`.
        target_stmts.push(DslStmt::Pay {
            amount: DslExpr::Const(1.0),
            currency_index: alive_lane,
            discount_time: 0.0,
        });
        for v in 0..n_vars {
            target_stmts.push(DslStmt::Pay {
                amount: DslExpr::Var(v),
                currency_index: vars_lane_start + v,
                discount_time: 0.0,
            });
        }
        events.push(ql_scripting::DslEvent {
            time: target_ev.time,
            statements: target_stmts,
        });

        probes.push(DslPrefixProbe {
            compiled: CompiledDslProgram {
                program: ScriptDslProgram {
                    vars: compiled.program.vars.clone(),
                    events,
                },
                num_assets: compiled.num_assets,
                num_currencies: probe_ccy,
                half_width: compiled.half_width,
                historical: compiled.historical.clone(),
            },
            payment_slots,
            alive_lane,
            vars_lane_start,
        });
    }
    probes
}

fn dsl_active_cam_state_indices<T: Real>(
    cam: &CrossAssetModel<T>,
    dsl: &CamAmcDslScript<T>,
) -> Vec<usize> {
    let mut indices = vec![cam.ir_state_idx(0)];
    for c in 1..dsl.compiled.num_currencies {
        indices.push(cam.ir_state_idx(c));
        indices.push(cam.fx_state_idx(c - 1));
    }
    for &b in &dsl.asset_bindings {
        match b {
            CamDslAssetBinding::Equity(k) => {
                indices.push(cam.eq_state_idx(k));
                indices.push(cam.ir_state_idx(cam.eq[k].currency_idx()));
            }
            CamDslAssetBinding::Fx(j) => {
                indices.push(cam.fx_state_idx(j));
                indices.push(cam.ir_state_idx(j + 1));
            }
            CamDslAssetBinding::IrShortRate(c) => indices.push(cam.ir_state_idx(c)),
            CamDslAssetBinding::InflationIndex(i) => {
                let (zi, yi) = cam.inf_state_indices(i);
                indices.push(zi);
                indices.push(yi);
            }
            CamDslAssetBinding::CommodityForward { com_idx, .. } => {
                indices.push(cam.com_state_idx(com_idx));
            }
        }
    }
    indices.sort_unstable();
    indices.dedup();
    indices
}

struct DeferredDslPayment<T: Real> {
    event_idx: usize,
    ccy_idx: usize,
    pay_time: f64,
    /// Pathwise undiscounted cashflow `delta` in currency `ccy_idx` (length `n_paths`).
    cashflows: Vec<T>,
}

struct DslPathTrace<T: Real> {
    /// Deflated domestic cashflow at each event `e` on path `p`: `[e * n_paths + p]`.
    deflated_cf: Vec<T>,
    /// Survival weight after event `e` on path `p`: `[e * n_paths + p]`.
    alive_after: Vec<T>,
    /// `alive * vars[v]` after event `e` on path `p`: `[(e * n_paths + p) * n_vars + v]`.
    alive_vars_after: Vec<T>,
    /// Already-fixed deferred payments (`pay_time > ev_time + time_tol(ev_time)`) recorded for
    /// exact pathwise horizon MtM on valuation paths.
    deferred_payments: Vec<DeferredDslPayment<T>>,
}

fn eval_dsl_binding<T: Real>(
    binding: CamDslAssetBinding,
    cam: &CrossAssetModel<T>,
    market: &CamMarketData<'_, T>,
    t: f64,
    state: &[T],
    inf_base_index_factors: &[T],
) -> Result<T, CamAmcCubeError> {
    Ok(match binding {
        CamDslAssetBinding::Equity(k) => state[cam.eq_state_idx(k)].exp(),
        CamDslAssetBinding::Fx(j) => state[cam.fx_state_idx(j)].exp(),
        CamDslAssetBinding::IrShortRate(c) => {
            cam.ir[c].short_rate(&market.ir_curve(c), t, state[cam.ir_state_idx(c)])
        }
        CamDslAssetBinding::InflationIndex(i) => {
            let comp = &cam.inf[i];
            let (zi, yi) = cam.inf_state_indices(i);
            let idx_ratio = inf_base_index_factors[i] * (comp.h(t) * state[zi] - state[yi]).exp();
            comp.base_cpi() * idx_ratio
        }
        CamDslAssetBinding::CommodityForward {
            com_idx,
            initial_forward,
            maturity,
        } => cam.commodity_forward_price(
            com_idx,
            T::from_f64(initial_forward),
            t,
            maturity.max(t),
            state[cam.com_state_idx(com_idx)],
        )?,
    })
}

fn trace_dsl_paths<T: Real>(
    dsl: &CamAmcDslScript<T>,
    probes: &[DslPrefixProbe],
    event_sim_indices: &[usize],
    cam: &CrossAssetModel<T>,
    market: &CamMarketData<'_, T>,
    paths: &SimPaths<T>,
    record_deferred: bool,
) -> Result<DslPathTrace<T>, CamAmcCubeError> {
    let n_events = dsl.compiled.program.events.len();
    let n_assets = dsl.compiled.num_assets;
    let n_vars = dsl.compiled.program.vars.len();
    let np = paths.n_paths;
    let max_probe_ccy = probes
        .iter()
        .map(|pr| pr.compiled.num_currencies)
        .max()
        .unwrap_or(1);
    let probe_unit_fx = vec![T::one(); max_probe_ccy];

    // Precompute deterministic DK inflation base index factor at each event time if needed.
    let uses_inf = dsl
        .asset_bindings
        .iter()
        .any(|b| matches!(b, CamDslAssetBinding::InflationIndex(_)));
    let mut event_inf_factors: Vec<Vec<T>> = Vec::with_capacity(n_events);
    for ev in &dsl.compiled.program.events {
        if uses_inf {
            let mut row = Vec::with_capacity(cam.inf.len());
            for i in 0..cam.inf.len() {
                let (idx0, _) = cam.inf_dk_index_and_forward_ratio(
                    i,
                    &market.inf_curve(i),
                    ev.time,
                    ev.time,
                    T::zero(),
                    T::zero(),
                )?;
                row.push(idx0);
            }
            event_inf_factors.push(row);
        } else {
            event_inf_factors.push(Vec::new());
        }
    }

    let mut deferred_payments: Vec<DeferredDslPayment<T>> = Vec::new();
    let mut slot_to_deferred: Vec<Vec<Option<usize>>> = Vec::with_capacity(n_events);
    for (e, probe) in probes.iter().enumerate() {
        let ev_t = dsl.compiled.program.events[e].time;
        let mut row = vec![None; probe.payment_slots.len()];
        if record_deferred {
            for (s, slot) in probe.payment_slots.iter().enumerate() {
                if slot.pay_time > ev_t + time_tol(ev_t) {
                    let def_idx = deferred_payments.len();
                    deferred_payments.push(DeferredDslPayment {
                        event_idx: e,
                        ccy_idx: slot.ccy_idx,
                        pay_time: slot.pay_time,
                        cashflows: vec![T::zero(); np],
                    });
                    row[s] = Some(def_idx);
                }
            }
        }
        slot_to_deferred.push(row);
    }

    let mut deflated_cf = vec![T::zero(); n_events * np];
    let mut alive_after = vec![T::one(); n_events * np];
    let mut alive_vars_after = vec![T::zero(); n_events * np * n_vars];

    let mut path_spots = vec![T::zero(); n_events * n_assets];

    for p in 0..np {
        for (e, &sim_k) in event_sim_indices.iter().enumerate() {
            let ev_t = dsl.compiled.program.events[e].time;
            let st = paths.state(sim_k, p);
            for (a, &binding) in dsl.asset_bindings.iter().enumerate() {
                path_spots[e * n_assets + a] =
                    eval_dsl_binding(binding, cam, market, ev_t, st, &event_inf_factors[e])?;
            }
        }

        for (e, probe) in probes.iter().enumerate() {
            let res = evaluate_compiled_dsl_path(
                &probe.compiled,
                &path_spots[..(e + 1) * n_assets],
                &[],
                &probe_unit_fx[..probe.compiled.num_currencies],
            )?;
            let sim_k = event_sim_indices[e];
            let ev_t = dsl.compiled.program.events[e].time;
            let st = paths.state(sim_k, p);
            let n0 = paths.numeraire(sim_k, p);

            let mut ev_dom_cf = T::zero();
            for (s, slot) in probe.payment_slots.iter().enumerate() {
                let delta = res.per_currency_pv[1 + s];
                if let Some(def_idx) = slot_to_deferred[e][s] {
                    deferred_payments[def_idx].cashflows[p] = delta;
                }
                if delta.val() == 0.0 && !delta.has_nonzero_derivative_lanes() {
                    continue;
                }
                let c = slot.ccy_idx;
                let df_pay = if slot.pay_time > ev_t + time_tol(ev_t) {
                    cam.ir[c].discount_bond(
                        &market.ir_curve(c),
                        ev_t,
                        slot.pay_time,
                        st[cam.ir_state_idx(c)],
                    )
                } else {
                    T::one()
                };
                ev_dom_cf += delta * df_pay * fx_spot_for_ccy(cam, st, c);
            }
            deflated_cf[e * np + p] = (dsl.notional_scale * ev_dom_cf) / n0;
            alive_after[e * np + p] = res.per_currency_pv[probe.alive_lane];
            for v in 0..n_vars {
                alive_vars_after[(e * np + p) * n_vars + v] =
                    res.per_currency_pv[probe.vars_lane_start + v];
            }
        }
    }

    Ok(DslPathTrace {
        deflated_cf,
        alive_after,
        alive_vars_after,
        deferred_payments,
    })
}

fn build_dsl_features<T: Real>(
    cam_indices: &[usize],
    n_vars: usize,
    paths: &SimPaths<T>,
    trace: &DslPathTrace<T>,
    sim_k: usize,
    last_ev_opt: Option<usize>,
) -> (Vec<T>, Vec<T>) {
    let np = paths.n_paths;
    let feat_dim = cam_indices.len() + if last_ev_opt.is_some() { n_vars } else { 0 };
    let mut features = Vec::with_capacity(np * feat_dim);
    let mut alive_vec = Vec::with_capacity(np);
    for p in 0..np {
        let st = paths.state(sim_k, p);
        for &idx in cam_indices {
            features.push(st[idx]);
        }
        match last_ev_opt {
            Some(e) => {
                alive_vec.push(trace.alive_after[e * np + p]);
                let base = (e * np + p) * n_vars;
                for v in 0..n_vars {
                    features.push(trace.alive_vars_after[base + v]);
                }
            }
            None => {
                alive_vec.push(T::one());
            }
        }
    }
    (features, alive_vec)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_dsl_script_amc<T: Real>(
    dsl: &CamAmcDslScript<T>,
    ns_idx: usize,
    cam: &CrossAssetModel<T>,
    market: &CamMarketData<'_, T>,
    config: &CamAmcCubeConfig,
    exposure_times: &[f64],
    cube_to_sim: &[usize],
    train_paths: &SimPaths<T>,
    val_paths: &SimPaths<T>,
    cube: &mut NpvCube<T>,
) -> Result<(T, f64), CamAmcCubeError> {
    let n_events = dsl.compiled.program.events.len();
    let n_vars = dsl.compiled.program.vars.len();

    let event_sim_indices: Vec<usize> = dsl
        .compiled
        .program
        .events
        .iter()
        .map(|ev| find_time_index(&train_paths.times, ev.time))
        .collect::<Result<_, _>>()?;

    let probes = build_dsl_prefix_probes(&dsl.compiled);
    let cam_indices = dsl_active_cam_state_indices(cam, dsl);

    let train_trace = trace_dsl_paths(
        dsl,
        &probes,
        &event_sim_indices,
        cam,
        market,
        train_paths,
        false,
    )?;
    let val_trace = trace_dsl_paths(
        dsl,
        &probes,
        &event_sim_indices,
        cam,
        market,
        val_paths,
        true,
    )?;

    let n_train = train_paths.n_paths;
    let n_val = val_paths.n_paths;

    let mut val_t0_samples = vec![T::zero(); n_val];
    for e in 0..n_events {
        let cf_slice = &val_trace.deflated_cf[e * n_val..(e + 1) * n_val];
        for p in 0..n_val {
            val_t0_samples[p] += cf_slice[p];
        }
    }
    let (t0_mean, t0_se) = sample_mean_and_se(&val_t0_samples, config.path_generator)?;

    let mut targets_train = vec![T::zero(); n_train];
    for (m, (&t_m, &sim_k)) in exposure_times.iter().zip(cube_to_sim).enumerate() {
        if t_m <= time_tol(0.0) {
            let slice = cube.time_slice_mut(ns_idx, m);
            for slot in slice.iter_mut().take(n_val) {
                *slot += t0_mean;
            }
            continue;
        }
        let start_e = dsl
            .compiled
            .program
            .events
            .iter()
            .position(|ev| ev.time > t_m + time_tol(t_m))
            .unwrap_or(n_events);

        // 1. Out-of-sample AMC continuation value for future events (ev.time > t_m + time_tol(t_m)).
        if start_e < n_events {
            let last_past = start_e.checked_sub(1);
            let feat_dim = cam_indices.len() + if last_past.is_some() { n_vars } else { 0 };

            targets_train.fill(T::zero());
            for e in start_e..n_events {
                let cf_slice = &train_trace.deflated_cf[e * n_train..(e + 1) * n_train];
                for p in 0..n_train {
                    targets_train[p] += cf_slice[p];
                }
            }

            let (train_feats, train_alive) = build_dsl_features(
                &cam_indices,
                n_vars,
                train_paths,
                &train_trace,
                sim_k,
                last_past,
            );
            let reg = FittedRegression::fit_weighted(
                config,
                train_paths,
                &train_feats,
                &targets_train,
                Some(&train_alive),
                feat_dim,
                config.regression_degree,
            )?;

            let (val_feats, val_alive) = build_dsl_features(
                &cam_indices,
                n_vars,
                val_paths,
                &val_trace,
                sim_k,
                last_past,
            );
            let preds = reg.eval_batch(&val_feats, n_val);
            let slice = cube.time_slice_mut(ns_idx, m);
            for p in 0..n_val {
                let n0 = val_paths.numeraire(sim_k, p);
                slice[p] += n0 * val_alive[p] * preds[p];
            }
        }

        // 2. Exact pathwise realized MtM for already-fixed unpaid cashflows
        //    (ev.time <= t_m + time_tol(t_m) < pay_time).
        for dp in &val_trace.deferred_payments {
            if dp.event_idx < start_e && dp.pay_time > t_m + time_tol(t_m) {
                let c = dp.ccy_idx;
                let ir_c = &cam.ir[c];
                let curve_c = market.ir_curve(c);
                let z_c_idx = cam.ir_state_idx(c);
                let slice = cube.time_slice_mut(ns_idx, m);
                for (p, slot) in slice.iter_mut().enumerate().take(n_val) {
                    let delta = dp.cashflows[p];
                    if delta.val() == 0.0 && !delta.has_nonzero_derivative_lanes() {
                        continue;
                    }
                    let st = val_paths.state(sim_k, p);
                    let df = ir_c.discount_bond(&curve_c, t_m, dp.pay_time, st[z_c_idx]);
                    let fx = fx_spot_for_ccy(cam, st, c);
                    *slot += dsl.notional_scale * delta * df * fx;
                }
            }
        }
    }

    Ok((t0_mean, t0_se))
}
