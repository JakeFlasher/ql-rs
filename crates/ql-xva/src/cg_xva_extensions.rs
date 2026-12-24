//! Extended Trade Specifications, Multi-Bucket LGM1F Par-Swaption Vega Reporting,
//! Inflation (`InfDk`) & Credit (`CrLgm1f`) Market Extensions, and Prefix Vol-Integral
//! Linearizers for [`crate::cg_xva_sensi::CgXvaEngine`].
//!
//! Keeps the legacy [`crate::cg_xva_sensi::CgXvaMarketInputs`],
//! [`crate::cg_xva_sensi::CgXvaGradientBundle`], and
//! [`crate::cg_xva_sensi::CgXvaSensitivityReport`] contracts strictly non-breaking while
//! adding:
//! - Multi-bucket piecewise-constant LGM1F interest-rate volatility grids
//!   ([`CgXvaIrLgmGridSpec`]) wired into [`ql_models::LgmSwaptionVegaParConverter`]
//!   (plus exact 1-pillar legacy `from_hull_white_constant` fallback scaling).
//! - Analytical and 8-lane SIMD pricing, cashflow add-backs, and prefix `Dual<1>`
//!   vol-integral linearizers for `FxOption`, `MtmResetXccy`, `Zciis`, and `Cds`.

use crate::cam_amc_cube::{
    CamAmcCubeError, CamFxResetSwap, CamZeroCouponInflationSwap, XccyLegKind, fx_spot_for_ccy,
    nearest_time_index, time_tol, validate_schedule,
};
use crate::cg_xva_checkpoint::{
    CgXvaParPullback, CgXvaParQuoteSensitivities, PropagatorVolJacobians,
};
use crate::cg_xva_sensi::{
    CgXvaGradientBundle, CgXvaHazardCurveSpec, CgXvaMarketInputs, CgXvaTradeSpec, CgXvaValuation,
    CgXvaZeroCurveSpec, time_in_interval,
};
use crate::cg_xva_simd_aad::CgXvaSimdAadDiagnostics;
use ql_ad::{CONST_IDX, Dual, Real, TapeScope, TapeVar, TapeVar8};
use ql_curves::{YieldTermStructure, ZeroCurve};
use ql_math::ou_moments::decay_ratio;
use ql_math::quadrature::gauss_legendre;
use ql_models::{
    AnalyticCcLgmFxOptionEngine, CrLgm1fComponent, CrossAssetModel, CrossAssetStepPropagator,
    FxBsComponent, InfDkComponent, IrLgm1fParametrization, LgmSwaptionPillar,
    LgmSwaptionVegaParConverter, SwaptionImpliedVolKind,
};

// ---------------------------------------------------------------------------
// New Trade Specifications (`CamFxOption`, `CamSingleNameCds`)
// ---------------------------------------------------------------------------

/// European FX option on foreign currency `foreign_ccy_idx >= 1` settled in domestic currency `0`.
///
/// Priced analytically under coupled domestic/foreign `LGM1F` and Black-Scholes `FX` volatility
/// via [`AnalyticCcLgmFxOptionEngine::forward_implied_variance`].
#[derive(Clone, Debug, PartialEq)]
pub struct CamFxOption<T: Real = f64> {
    pub foreign_ccy_idx: usize,
    pub foreign_notional: T,
    pub strike: T,
    pub expiry: f64,
    pub is_call: bool,
    pub is_long: bool,
}

impl<T: Real> CamFxOption<T> {
    /// Creates a European FX option specification.
    pub fn new(
        foreign_ccy_idx: usize,
        foreign_notional: T,
        strike: T,
        expiry: f64,
        is_call: bool,
        is_long: bool,
    ) -> Self {
        Self {
            foreign_ccy_idx,
            foreign_notional,
            strike,
            expiry,
            is_call,
            is_long,
        }
    }

    /// Creates a European FX call option.
    pub fn call(
        foreign_ccy_idx: usize,
        foreign_notional: T,
        strike: T,
        expiry: f64,
        is_long: bool,
    ) -> Self {
        Self::new(
            foreign_ccy_idx,
            foreign_notional,
            strike,
            expiry,
            true,
            is_long,
        )
    }

    /// Creates a European FX put option.
    pub fn put(
        foreign_ccy_idx: usize,
        foreign_notional: T,
        strike: T,
        expiry: f64,
        is_long: bool,
    ) -> Self {
        Self::new(
            foreign_ccy_idx,
            foreign_notional,
            strike,
            expiry,
            false,
            is_long,
        )
    }
}

/// Single-name Credit Default Swap (`CDS`) linked to [`CrLgm1fComponent`] index `cr_idx`
/// denominated in currency `ccy_idx`.
///
/// Valued via midpoint default-settlement discretization with exact Cox-projected survival
/// $Q^{(w)}(t, u)$ under the coupled `CrossAssetModel` measure $\mathbb{Q}^{N_0}$:
/// protection minus premium and accrued-on-default PV, plus surviving coupon and
/// midpoint Cox-projected default-settlement cashflows.
#[derive(Clone, Debug, PartialEq)]
pub struct CamSingleNameCds<T: Real = f64> {
    pub cr_idx: usize,
    pub ccy_idx: usize,
    pub notional: T,
    pub spread: T,
    pub recovery_rate: f64,
    pub start_time: f64,
    pub payment_times: Vec<f64>,
    pub accruals: Vec<f64>,
    pub buy_protection: bool,
}

impl<T: Real> CamSingleNameCds<T> {
    /// Checked computation of the exact $t = 0$ fair par CDS spread (midpoint protection and
    /// accrued-on-default) yielding zero initial NPV under `ccy_curve` and `hazard_curve`.
    pub fn try_fair_spread(
        &self,
        ccy_curve: &impl YieldTermStructure<T>,
        hazard_curve: &CgXvaHazardCurveSpec<T>,
    ) -> Result<T, CamAmcCubeError> {
        TapeScope::rollback_on_err(|| {
            if self.payment_times.is_empty() || self.payment_times.len() != self.accruals.len() {
                return Err(CamAmcCubeError::InvalidTrade(
                    "CamSingleNameCds payment_times and accruals must be non-empty and equal length"
                        .into(),
                ));
            }
            if !self.recovery_rate.is_finite()
                || !(0.0..=1.0).contains(&self.recovery_rate)
                || !self.start_time.is_finite()
                || self.start_time < 0.0
            {
                return Err(CamAmcCubeError::InvalidTrade(
                    "CamSingleNameCds recovery_rate or start_time invalid".into(),
                ));
            }
            let lgd = T::from_f64(1.0 - self.recovery_rate);
            let mut prot = T::zero();
            let mut risky_annuity = T::zero();
            for (j, (&tp, &tau)) in self.payment_times.iter().zip(&self.accruals).enumerate() {
                let s_j = if j == 0 {
                    self.start_time
                } else {
                    self.payment_times[j - 1]
                };
                if !tp.is_finite() || tp <= s_j || !tau.is_finite() || tau <= 0.0 {
                    return Err(CamAmcCubeError::InvalidTrade(
                        "CamSingleNameCds schedule times/accruals invalid".into(),
                    ));
                }
                let mid = 0.5 * (s_j + tp);
                let s0_start = hazard_curve.survival_probability(s_j);
                let s0_pay = hazard_curve.survival_probability(tp);
                let d_s = s0_start - s0_pay;
                let df_mid = ccy_curve.discount_factor(mid);
                let df_pay = ccy_curve.discount_factor(tp);
                prot += lgd * d_s * df_mid;
                risky_annuity += T::from_f64(tau) * (s0_pay * df_pay + d_s * df_mid * 0.5);
            }
            if risky_annuity.val() <= 0.0 || !risky_annuity.all_lanes_finite() {
                return Err(CamAmcCubeError::InvalidTrade(
                    "CamSingleNameCds risky annuity must be strictly positive".into(),
                ));
            }
            let fair = prot / risky_annuity;
            if !fair.all_lanes_finite() {
                return Err(CamAmcCubeError::InvalidTrade(
                    "CamSingleNameCds fair spread non-finite".into(),
                ));
            }
            Ok(fair)
        })
    }

    /// Computes the exact $t = 0$ fair par CDS spread (midpoint protection and accrued-on-default)
    /// that yields zero initial NPV under `ccy_curve` and `hazard_curve`.
    pub fn fair_spread(
        &self,
        ccy_curve: &impl YieldTermStructure<T>,
        hazard_curve: &CgXvaHazardCurveSpec<T>,
    ) -> T {
        self.try_fair_spread(ccy_curve, hazard_curve)
            .unwrap_or_else(|_| T::zero())
    }
}

// ---------------------------------------------------------------------------
// Multi-Bucket LGM1F Grids & Swaption Vega-Par Reporting Types
// ---------------------------------------------------------------------------

/// Piecewise-constant LGM1F parameterization `(reversion_times, reversions, alpha_times, alphas)`
/// for one currency, aligned with [`IrLgm1fParametrization::from_lgm_grids`].
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaIrLgmGridSpec {
    pub reversion_times: Vec<f64>,
    pub reversions: Vec<f64>,
    pub alpha_times: Vec<f64>,
    pub alphas: Vec<f64>,
}

impl CgXvaIrLgmGridSpec {
    /// Creates a piecewise-constant LGM1F grid specification.
    pub fn new(
        reversion_times: Vec<f64>,
        reversions: Vec<f64>,
        alpha_times: Vec<f64>,
        alphas: Vec<f64>,
    ) -> Self {
        Self {
            reversion_times,
            reversions,
            alpha_times,
            alphas,
        }
    }

    /// Extracts a piecewise-constant [`CgXvaIrLgmGridSpec`] from a calibrated
    /// [`IrLgm1fParametrization`] and strictly increasing swaption `expiries`.
    pub fn from_calibrated_swaptions(
        reversion_times: Vec<f64>,
        reversions: Vec<f64>,
        expiries: &[f64],
        ir: &IrLgm1fParametrization<f64>,
    ) -> Result<Self, CamAmcCubeError> {
        if expiries.is_empty()
            || expiries.iter().any(|t| !t.is_finite() || *t <= 0.0)
            || expiries.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(CamAmcCubeError::InvalidConfiguration(
                "CgXvaIrLgmGridSpec::from_calibrated_swaptions requires strictly increasing positive expiries".into(),
            ));
        }
        let mut alphas = Vec::with_capacity(expiries.len());
        let mut prev = 0.0;
        for &t in expiries {
            alphas.push(ir.alpha(0.5 * (prev + t)));
            prev = t;
        }
        let alpha_times = expiries[..expiries.len() - 1].to_vec();
        let spec = Self {
            reversion_times,
            reversions,
            alpha_times,
            alphas,
        };
        spec.validate()?;
        // Verify exact (H(t), zeta(t)) agreement across expiries & bucket midpoints so
        // non-piecewise-constant (e.g. Hull-White constant) or mismatched `ir` inputs are rejected.
        let rebuilt = spec.try_to_ir_parametrization::<f64>(None)?;
        let mut prev_t = 0.0;
        for &t in expiries {
            for probe in [0.5 * (prev_t + t), t] {
                let h_ref = ir.h(probe);
                let h_new = rebuilt.h(probe);
                if (h_new - h_ref).abs() > 1e-12 * (1.0 + h_ref.abs()) {
                    return Err(CamAmcCubeError::InvalidConfiguration(
                        "CgXvaIrLgmGridSpec::from_calibrated_swaptions: reversion grid does not match input IrLgm1fParametrization H(t)".into(),
                    ));
                }
                let z_ref = ir.zeta(probe);
                let z_new = rebuilt.zeta(probe);
                if (z_new - z_ref).abs() > 1e-12 * (1.0 + z_ref.abs()) {
                    return Err(CamAmcCubeError::InvalidConfiguration(
                        "CgXvaIrLgmGridSpec::from_calibrated_swaptions: input IrLgm1fParametrization is not piecewise-constant on the supplied expiries".into(),
                    ));
                }
            }
            prev_t = t;
        }
        Ok(spec)
    }

    /// Validates knot grids and parameter lengths against [`IrLgm1fParametrization::from_lgm_grids`].
    pub fn validate(&self) -> Result<(), CamAmcCubeError> {
        let _ = self.try_to_ir_parametrization::<f64>(None)?;
        Ok(())
    }

    /// Builds an [`IrLgm1fParametrization<T>`], optionally substituting active step `alphas_override`.
    pub fn try_to_ir_parametrization<T: Real>(
        &self,
        alphas_override: Option<&[T]>,
    ) -> Result<IrLgm1fParametrization<T>, CamAmcCubeError> {
        let revs: Vec<T> = self.reversions.iter().map(|&r| T::from_f64(r)).collect();
        let alphas: Vec<T> = match alphas_override {
            Some(ov) => ov.to_vec(),
            None => self.alphas.iter().map(|&a| T::from_f64(a)).collect(),
        };
        Ok(IrLgm1fParametrization::from_lgm_grids(
            &self.reversion_times,
            revs,
            &self.alpha_times,
            alphas,
        )?)
    }

    /// Pure-`f64` overlap $\Delta_{c, k}(t)$ of $[0, t]$ with step-alpha bucket `k`
    /// ($0 \le k < \text{alphas.len()}$), such that $\zeta_c(t) = \sum_k \alpha_{c, k}^2 \Delta_{c, k}(t)$.
    #[inline]
    pub fn bucket_overlap(&self, k: usize, t: f64) -> f64 {
        if t <= 0.0 || k >= self.alphas.len() {
            return 0.0;
        }
        let start = if k == 0 { 0.0 } else { self.alpha_times[k - 1] };
        let end = if k + 1 == self.alphas.len() {
            f64::INFINITY
        } else {
            self.alpha_times[k]
        };
        (t.min(end) - start).max(0.0)
    }
}

/// Per-currency European swaption vega-par conversion specification for [`LgmSwaptionVegaParConverter`].
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaSwaptionVegaParCurrencySpec {
    pub ccy_idx: usize,
    pub pillars: Vec<LgmSwaptionPillar<f64>>,
    pub vol_kind: SwaptionImpliedVolKind,
}

/// Par swaption vega report for one currency, converting model step-alpha sensitivities
/// $v_\alpha$ into market par swaption vegas $J^{-\top} v_\alpha$.
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaCurrencyParSwaptionVega {
    pub ccy_idx: usize,
    pub ccy: String,
    pub vol_kind: SwaptionImpliedVolKind,
    pub option_times: Vec<f64>,
    pub base_prices: Vec<f64>,
    pub base_implied_vols: Vec<f64>,
    pub dpardzero: Vec<Vec<f64>>,
    pub dzerodpar: Vec<Vec<f64>>,
    pub cva_model_alpha_sensi: Vec<f64>,
    pub total_xva_model_alpha_sensi: Vec<f64>,
    pub t0_mtm_model_alpha_sensi: Vec<f64>,
    pub cva_par_vega: Vec<f64>,
    pub total_xva_par_vega: Vec<f64>,
    pub t0_mtm_par_vega: Vec<f64>,
}

impl CgXvaCurrencyParSwaptionVega {
    /// 1 bp (1e-4) CVA par swaption vegas per expiry pillar.
    pub fn cva_par_vega_1bp(&self) -> Vec<f64> {
        self.cva_par_vega.iter().map(|&v| v * 1e-4).collect()
    }

    /// 1 bp (1e-4) total-XVA par swaption vegas per expiry pillar.
    pub fn total_xva_par_vega_1bp(&self) -> Vec<f64> {
        self.total_xva_par_vega.iter().map(|&v| v * 1e-4).collect()
    }

    /// 1 bp (1e-4) $t=0$ MtM par swaption vegas per expiry pillar.
    pub fn t0_mtm_par_vega_1bp(&self) -> Vec<f64> {
        self.t0_mtm_par_vega.iter().map(|&v| v * 1e-4).collect()
    }

    /// 1% (1e-2) CVA par swaption vegas per expiry pillar.
    pub fn cva_par_vega_1pct(&self) -> Vec<f64> {
        self.cva_par_vega.iter().map(|&v| v * 1e-2).collect()
    }

    /// 1% (1e-2) total-XVA par swaption vegas per expiry pillar.
    pub fn total_xva_par_vega_1pct(&self) -> Vec<f64> {
        self.total_xva_par_vega.iter().map(|&v| v * 1e-2).collect()
    }

    /// 1% (1e-2) $t=0$ MtM par swaption vegas per expiry pillar.
    pub fn t0_mtm_par_vega_1pct(&self) -> Vec<f64> {
        self.t0_mtm_par_vega.iter().map(|&v| v * 1e-2).collect()
    }
}

/// Multi-currency par swaption vega report produced via [`LgmSwaptionVegaParConverter`].
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaParSwaptionVegaReport {
    pub currencies: Vec<CgXvaCurrencyParSwaptionVega>,
}

impl CgXvaParSwaptionVegaReport {
    /// Looks up the par swaption vega breakdown for currency `ccy_idx`.
    pub fn currency(&self, ccy_idx: usize) -> Option<&CgXvaCurrencyParSwaptionVega> {
        self.currencies.iter().find(|c| c.ccy_idx == ccy_idx)
    }

    /// 1 bp (1e-4) CVA par swaption vegas per configured currency.
    pub fn cva_par_vega_1bp(&self) -> Vec<Vec<f64>> {
        self.currencies
            .iter()
            .map(|c| c.cva_par_vega_1bp())
            .collect()
    }

    /// 1 bp (1e-4) total-XVA par swaption vegas per configured currency.
    pub fn total_xva_par_vega_1bp(&self) -> Vec<Vec<f64>> {
        self.currencies
            .iter()
            .map(|c| c.total_xva_par_vega_1bp())
            .collect()
    }

    /// 1 bp (1e-4) $t=0$ MtM par swaption vegas per configured currency.
    pub fn t0_mtm_par_vega_1bp(&self) -> Vec<Vec<f64>> {
        self.currencies
            .iter()
            .map(|c| c.t0_mtm_par_vega_1bp())
            .collect()
    }

    /// 1% (1e-2) CVA par swaption vegas per configured currency.
    pub fn cva_par_vega_1pct(&self) -> Vec<Vec<f64>> {
        self.currencies
            .iter()
            .map(|c| c.cva_par_vega_1pct())
            .collect()
    }

    /// 1% (1e-2) total-XVA par swaption vegas per configured currency.
    pub fn total_xva_par_vega_1pct(&self) -> Vec<Vec<f64>> {
        self.currencies
            .iter()
            .map(|c| c.total_xva_par_vega_1pct())
            .collect()
    }

    /// 1% (1e-2) $t=0$ MtM par swaption vegas per configured currency.
    pub fn t0_mtm_par_vega_1pct(&self) -> Vec<Vec<f64>> {
        self.currencies
            .iter()
            .map(|c| c.t0_mtm_par_vega_1pct())
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Inflation & Credit Factor Specifications and Market Extensions
// ---------------------------------------------------------------------------

/// Dodgson-Kainth (`INF-DK`) inflation factor specification for [`CgXvaMarketExtensions`].
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaInflationFactorSpec<T: Real = f64> {
    pub ccy_idx: usize,
    pub base_cpi: f64,
    pub reversion: f64,
    pub vol: f64,
    /// Continuously compounded zero-coupon inflation rate curve where $G_I(0, t) = 1 / P_{\mathrm{inf}}(0, t)$.
    pub zero_curve: CgXvaZeroCurveSpec<T>,
}

/// Gaussian 1-factor LGM (`CR-LGM1F`) reference credit factor specification for [`CgXvaMarketExtensions`].
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaCreditFactorSpec<T: Real = f64> {
    pub ccy_idx: usize,
    pub reversion: f64,
    pub vol: f64,
    /// Piecewise-constant reference hazard curve supplying initial survival $S_0(u)$.
    pub hazard_curve: CgXvaHazardCurveSpec<T>,
}

/// Non-breaking market extension bundle for [`crate::cg_xva_sensi::CgXvaEngine`], supplying
/// optional piecewise-constant LGM1F IR grids, Dodgson-Kainth inflation factors, LGM1F credit
/// factors, full cross-asset correlation, and par swaption vega conversion specs.
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaMarketExtensions<T: Real = f64> {
    /// Optional per-currency piecewise-constant LGM1F grids (`len == 0` or `len == C`).
    pub ir_lgm_grids: Vec<Option<CgXvaIrLgmGridSpec>>,
    /// Dodgson-Kainth (`INF-DK`) inflation factors (`0..N_inf`).
    pub inflation_factors: Vec<CgXvaInflationFactorSpec<T>>,
    /// Gaussian LGM1F (`CR-LGM1F`) reference credit factors (`0..N_cr`).
    pub credit_factors: Vec<CgXvaCreditFactorSpec<T>>,
    /// Optional full Brownian correlation matrix of dimension
    /// `(2C - 1 + N_inf + N_cr) x (2C - 1 + N_inf + N_cr)` in
    /// `[ir[0..C], fx[0..C-1], inf[0..N_inf], cr[0..N_cr]]` order.
    pub full_correlation: Option<Vec<Vec<f64>>>,
    /// Optional per-currency European swaption vega-par conversion specifications.
    pub swaption_vega_par_specs: Vec<CgXvaSwaptionVegaParCurrencySpec>,
}

impl<T: Real> Default for CgXvaMarketExtensions<T> {
    fn default() -> Self {
        Self {
            ir_lgm_grids: Vec::new(),
            inflation_factors: Vec::new(),
            credit_factors: Vec::new(),
            full_correlation: None,
            swaption_vega_par_specs: Vec::new(),
        }
    }
}

impl<T: Real> CgXvaMarketExtensions<T> {
    /// Sets per-currency piecewise-constant LGM1F IR grids (`len == 0` or `len == C`).
    pub fn with_ir_lgm_grids(mut self, ir_lgm_grids: Vec<Option<CgXvaIrLgmGridSpec>>) -> Self {
        self.ir_lgm_grids = ir_lgm_grids;
        self
    }

    /// Sets Dodgson-Kainth inflation factors.
    pub fn with_inflation_factors(
        mut self,
        inflation_factors: Vec<CgXvaInflationFactorSpec<T>>,
    ) -> Self {
        self.inflation_factors = inflation_factors;
        self
    }

    /// Sets Gaussian LGM1F credit factors.
    pub fn with_credit_factors(mut self, credit_factors: Vec<CgXvaCreditFactorSpec<T>>) -> Self {
        self.credit_factors = credit_factors;
        self
    }

    /// Sets the full Brownian correlation matrix over `[ir, fx, inf, cr]`.
    pub fn with_full_correlation(mut self, full_correlation: Vec<Vec<f64>>) -> Self {
        self.full_correlation = Some(full_correlation);
        self
    }

    /// Sets per-currency par swaption vega conversion specs.
    pub fn with_swaption_vega_par_specs(
        mut self,
        swaption_vega_par_specs: Vec<CgXvaSwaptionVegaParCurrencySpec>,
    ) -> Self {
        self.swaption_vega_par_specs = swaption_vega_par_specs;
        self
    }

    /// Returns the optional piecewise LGM1F grid for currency `c`.
    #[inline]
    pub fn ir_lgm_grid(&self, c: usize) -> Option<&CgXvaIrLgmGridSpec> {
        self.ir_lgm_grids.get(c).and_then(|opt| opt.as_ref())
    }

    pub(crate) fn primal_extensions(&self) -> CgXvaMarketExtensions<f64> {
        CgXvaMarketExtensions {
            ir_lgm_grids: self.ir_lgm_grids.clone(),
            inflation_factors: self
                .inflation_factors
                .iter()
                .map(|inf| CgXvaInflationFactorSpec {
                    ccy_idx: inf.ccy_idx,
                    base_cpi: inf.base_cpi,
                    reversion: inf.reversion,
                    vol: inf.vol,
                    zero_curve: CgXvaZeroCurveSpec {
                        ccy: inf.zero_curve.ccy.clone(),
                        pillar_times: inf.zero_curve.pillar_times.clone(),
                        zero_rates: inf.zero_curve.zero_rates.iter().map(|x| x.val()).collect(),
                    },
                })
                .collect(),
            credit_factors: self
                .credit_factors
                .iter()
                .map(|cr| CgXvaCreditFactorSpec {
                    ccy_idx: cr.ccy_idx,
                    reversion: cr.reversion,
                    vol: cr.vol,
                    hazard_curve: CgXvaHazardCurveSpec {
                        pillar_times: cr.hazard_curve.pillar_times.clone(),
                        hazard_rates: cr
                            .hazard_curve
                            .hazard_rates
                            .iter()
                            .map(|x| x.val())
                            .collect(),
                    },
                })
                .collect(),
            full_correlation: self.full_correlation.clone(),
            swaption_vega_par_specs: self.swaption_vega_par_specs.clone(),
        }
    }

    pub(crate) fn resolved_correlation<M: Real>(
        &self,
        market: &CgXvaMarketInputs<M>,
    ) -> Result<Vec<Vec<f64>>, CamAmcCubeError> {
        let n_ccy = market.zero_curves.len();
        if n_ccy == 0 {
            return Err(CamAmcCubeError::InvalidConfiguration(
                "market.zero_curves must be non-empty".into(),
            ));
        }
        let base_dim = 2 * n_ccy - 1;
        let full_dim = base_dim + self.inflation_factors.len() + self.credit_factors.len();
        if let Some(fc) = &self.full_correlation {
            if fc.len() != full_dim || fc.iter().any(|r| r.len() != full_dim) {
                return Err(CamAmcCubeError::InvalidConfiguration(format!(
                    "full_correlation must be {full_dim}x{full_dim} for C={n_ccy}, N_inf={}, N_cr={}",
                    self.inflation_factors.len(),
                    self.credit_factors.len()
                )));
            }
            return Ok(fc.clone());
        }
        if market.correlation.len() != base_dim
            || market.correlation.iter().any(|r| r.len() != base_dim)
        {
            return Err(CamAmcCubeError::InvalidConfiguration(format!(
                "market.correlation must be {base_dim}x{base_dim}"
            )));
        }
        let mut mat = vec![vec![0.0; full_dim]; full_dim];
        for i in 0..base_dim {
            mat[i][..base_dim].copy_from_slice(&market.correlation[i]);
        }
        for (i, row) in mat.iter_mut().enumerate().skip(base_dim) {
            row[i] = 1.0;
        }
        Ok(mat)
    }
}

/// Extended reverse-mode AAD partial derivatives bundle wrapping the legacy
/// [`CgXvaGradientBundle`] together with piecewise LGM1F step-alpha sensitivities and
/// inflation/credit curve & volatility sensitivities.
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaExtendedGradientBundle {
    /// Legacy multi-currency IR/FX/credit/funding gradient bundle.
    /// When `ir_lgm_grids[c]` is configured, `base.d_ir_vols[c] == d_ir_lgm_alphas[c].iter().sum()`.
    pub base: CgXvaGradientBundle,
    /// Per-currency piecewise-constant LGM1F step-alpha sensitivities $v_{\alpha, c}$
    /// (`len == grid.alphas.len()` when `ir_lgm_grids[c]` is `Some`, empty otherwise).
    pub d_ir_lgm_alphas: Vec<Vec<f64>>,
    /// $\partial \mathrm{XVA} / \partial z^{\mathrm{inf}}_{i, j}$ per inflation factor `i` and pillar `j`.
    pub d_inf_zero_rates: Vec<Vec<f64>>,
    /// $\partial \mathrm{XVA} / \partial \sigma^{\mathrm{inf}}_i$ per inflation factor `i`.
    pub d_inf_vols: Vec<f64>,
    /// $\partial \mathrm{XVA} / \partial \lambda^{\mathrm{ref}}_{k, j}$ per reference credit factor `k` and pillar `j`.
    pub d_cr_hazard_rates: Vec<Vec<f64>>,
    /// $\partial \mathrm{XVA} / \partial \sigma^{\mathrm{cr}}_k$ per reference credit factor `k`.
    pub d_cr_vols: Vec<f64>,
}

impl CgXvaExtendedGradientBundle {
    /// 1 bp per-bucket IR LGM1F alpha vegas per currency.
    pub fn ir_lgm_alpha_vega_1bp(&self) -> Vec<Vec<f64>> {
        self.d_ir_lgm_alphas
            .iter()
            .map(|row| row.iter().map(|&g| g * 1e-4).collect())
            .collect()
    }

    /// 1 bp inflation zero-rate delta (`IE01`) per inflation factor and pillar.
    pub fn inf_dv01_1bp(&self) -> Vec<Vec<f64>> {
        self.d_inf_zero_rates
            .iter()
            .map(|row| row.iter().map(|&g| g * 1e-4).collect())
            .collect()
    }

    /// 1 bp inflation volatility vega per inflation factor.
    pub fn inf_vega_1bp(&self) -> Vec<f64> {
        self.d_inf_vols.iter().map(|&g| g * 1e-4).collect()
    }

    /// 1 bp reference credit-spread delta (`CS01`) per reference credit factor and pillar.
    pub fn cr_cs01_1bp(&self) -> Vec<Vec<f64>> {
        self.d_cr_hazard_rates
            .iter()
            .map(|row| row.iter().map(|&g| g * 1e-4).collect())
            .collect()
    }

    /// 1 bp reference credit volatility vega per credit factor.
    pub fn cr_vega_1bp(&self) -> Vec<f64> {
        self.d_cr_vols.iter().map(|&g| g * 1e-4).collect()
    }
}

/// Complete valuation, extended AAD gradients, and optional par swaption vegas returned by
/// [`crate::cg_xva_sensi::try_compute_cg_xva_aad_greeks_with_extensions`].
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaExtendedSensitivityReport {
    pub valuation: CgXvaValuation<f64>,
    pub cva_gradients: CgXvaExtendedGradientBundle,
    pub total_xva_gradients: CgXvaExtendedGradientBundle,
    pub t0_mtm_gradients: CgXvaExtendedGradientBundle,
    pub par_swaption_vegas: Option<CgXvaParSwaptionVegaReport>,
    pub tape_ops: usize,
}

impl CgXvaExtendedSensitivityReport {
    /// Converts model IR step-alpha (or 1-pillar legacy HW) sensitivities into par swaption vegas.
    pub fn try_convert_ir_par_swaption_vegas(
        &self,
        market: &CgXvaMarketInputs<f64>,
        extensions: &CgXvaMarketExtensions<f64>,
        specs: &[CgXvaSwaptionVegaParCurrencySpec],
    ) -> Result<CgXvaParSwaptionVegaReport, CamAmcCubeError> {
        try_convert_ir_par_swaption_vegas_ext(
            market,
            extensions,
            &self.cva_gradients,
            &self.total_xva_gradients,
            &self.t0_mtm_gradients,
            specs,
        )
    }
}

/// Complete valuation, extended AAD gradients, optional IFT par-quote & par swaption vegas,
/// and tape diagnostics returned by
/// [`crate::cg_xva_checkpoint::try_compute_cg_xva_checkpointed_aad_greeks_with_extensions`].
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaExtendedCheckpointedReport {
    pub valuation: CgXvaValuation<f64>,
    pub cva_gradients: CgXvaExtendedGradientBundle,
    pub total_xva_gradients: CgXvaExtendedGradientBundle,
    pub t0_mtm_gradients: CgXvaExtendedGradientBundle,
    pub par_quote_sensitivities: Option<CgXvaParQuoteSensitivities>,
    pub par_swaption_vegas: Option<CgXvaParSwaptionVegaReport>,
    pub prefix_tape_nodes: usize,
    pub peak_tape_nodes: usize,
}

impl CgXvaExtendedCheckpointedReport {
    /// Pulls back base `cva`, `total_xva`, and `t0_mtm` gradients into par-quote sensitivities.
    pub fn try_pullback_to_par_quotes(
        &self,
        market: &CgXvaMarketInputs<f64>,
        pullback: CgXvaParPullback<'_>,
    ) -> Result<CgXvaParQuoteSensitivities, CamAmcCubeError> {
        crate::cg_xva_checkpoint::try_pullback_report_gradients_to_par_quotes(
            &self.cva_gradients.base,
            &self.total_xva_gradients.base,
            &self.t0_mtm_gradients.base,
            market,
            pullback,
        )
    }

    /// Converts model IR step-alpha (or 1-pillar legacy HW) sensitivities into par swaption vegas.
    pub fn try_convert_ir_par_swaption_vegas(
        &self,
        market: &CgXvaMarketInputs<f64>,
        extensions: &CgXvaMarketExtensions<f64>,
        specs: &[CgXvaSwaptionVegaParCurrencySpec],
    ) -> Result<CgXvaParSwaptionVegaReport, CamAmcCubeError> {
        try_convert_ir_par_swaption_vegas_ext(
            market,
            extensions,
            &self.cva_gradients,
            &self.total_xva_gradients,
            &self.t0_mtm_gradients,
            specs,
        )
    }
}

/// Complete valuation, extended AAD gradients, optional IFT par-quote & par swaption vegas,
/// and 8-lane SIMD tape diagnostics returned by
/// [`crate::cg_xva_simd_aad::try_compute_cg_xva_simd_aad_greeks_with_extensions`].
#[derive(Clone, Debug, PartialEq)]
pub struct CgXvaExtendedSimdAadReport {
    pub valuation: CgXvaValuation<f64>,
    pub cva_gradients: CgXvaExtendedGradientBundle,
    pub total_xva_gradients: CgXvaExtendedGradientBundle,
    pub t0_mtm_gradients: CgXvaExtendedGradientBundle,
    pub par_quote_sensitivities: Option<CgXvaParQuoteSensitivities>,
    pub par_swaption_vegas: Option<CgXvaParSwaptionVegaReport>,
    pub diagnostics: CgXvaSimdAadDiagnostics,
}

impl CgXvaExtendedSimdAadReport {
    /// Pulls back base `cva`, `total_xva`, and `t0_mtm` gradients into par-quote sensitivities.
    pub fn try_pullback_to_par_quotes(
        &self,
        market: &CgXvaMarketInputs<f64>,
        pullback: CgXvaParPullback<'_>,
    ) -> Result<CgXvaParQuoteSensitivities, CamAmcCubeError> {
        crate::cg_xva_checkpoint::try_pullback_report_gradients_to_par_quotes(
            &self.cva_gradients.base,
            &self.total_xva_gradients.base,
            &self.t0_mtm_gradients.base,
            market,
            pullback,
        )
    }

    /// Converts model IR step-alpha (or 1-pillar legacy HW) sensitivities into par swaption vegas.
    pub fn try_convert_ir_par_swaption_vegas(
        &self,
        market: &CgXvaMarketInputs<f64>,
        extensions: &CgXvaMarketExtensions<f64>,
        specs: &[CgXvaSwaptionVegaParCurrencySpec],
    ) -> Result<CgXvaParSwaptionVegaReport, CamAmcCubeError> {
        try_convert_ir_par_swaption_vegas_ext(
            market,
            extensions,
            &self.cva_gradients,
            &self.total_xva_gradients,
            &self.t0_mtm_gradients,
            specs,
        )
    }
}

// ---------------------------------------------------------------------------
// LgmSwaptionVegaParConverter Integration (Multi-Bucket & 1-Pillar HW Fallback)
// ---------------------------------------------------------------------------

fn validate_market_ir_fx_shapes<T: Real>(
    market: &CgXvaMarketInputs<T>,
) -> Result<(), CamAmcCubeError> {
    let n_ccy = market.zero_curves.len();
    if n_ccy == 0 {
        return Err(CamAmcCubeError::InvalidConfiguration(
            "market.zero_curves must be non-empty".into(),
        ));
    }
    if market.ir_reversions.len() != n_ccy {
        return Err(CamAmcCubeError::InvalidConfiguration(format!(
            "market.ir_reversions length {} must match zero_curves.len() ({n_ccy})",
            market.ir_reversions.len()
        )));
    }
    if market.ir_vols.len() != n_ccy {
        return Err(CamAmcCubeError::InvalidConfiguration(format!(
            "market.ir_vols length {} must match zero_curves.len() ({n_ccy})",
            market.ir_vols.len()
        )));
    }
    let n_fx = n_ccy - 1;
    if market.fx_spots.len() != n_fx {
        return Err(CamAmcCubeError::InvalidConfiguration(format!(
            "market.fx_spots length {} must match n_ccy - 1 ({n_fx})",
            market.fx_spots.len()
        )));
    }
    if market.fx_vols.len() != n_fx {
        return Err(CamAmcCubeError::InvalidConfiguration(format!(
            "market.fx_vols length {} must match n_ccy - 1 ({n_fx})",
            market.fx_vols.len()
        )));
    }
    if market.ir_reversions.iter().any(|r| !r.is_finite()) {
        return Err(CamAmcCubeError::InvalidConfiguration(
            "market.ir_reversions must be finite".into(),
        ));
    }
    if market.ir_vols.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(CamAmcCubeError::InvalidConfiguration(
            "market.ir_vols must be finite and non-negative".into(),
        ));
    }
    if market
        .fx_spots
        .iter()
        .any(|s| !s.all_lanes_finite() || s.val() <= 0.0)
    {
        return Err(CamAmcCubeError::InvalidConfiguration(
            "market.fx_spots must be finite and strictly positive".into(),
        ));
    }
    if market.fx_vols.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(CamAmcCubeError::InvalidConfiguration(
            "market.fx_vols must be finite and non-negative".into(),
        ));
    }
    Ok(())
}

pub(crate) fn validate_swaption_vega_par_specs<T: Real>(
    market: &CgXvaMarketInputs<T>,
    extensions: &CgXvaMarketExtensions<T>,
    specs: &[CgXvaSwaptionVegaParCurrencySpec],
) -> Result<(), CamAmcCubeError> {
    validate_market_ir_fx_shapes(market)?;
    let n_ccy = market.zero_curves.len();
    let mut seen = vec![false; n_ccy];
    for spec in specs {
        if spec.ccy_idx >= n_ccy {
            return Err(CamAmcCubeError::InvalidConfiguration(format!(
                "swaption vega-par ccy_idx {} out of range ({n_ccy})",
                spec.ccy_idx
            )));
        }
        if seen[spec.ccy_idx] {
            return Err(CamAmcCubeError::InvalidConfiguration(format!(
                "duplicate swaption vega-par spec for ccy_idx {}",
                spec.ccy_idx
            )));
        }
        seen[spec.ccy_idx] = true;
        if spec.pillars.is_empty() {
            return Err(CamAmcCubeError::InvalidConfiguration(format!(
                "swaption vega-par spec for ccy_idx {} requires at least one pillar",
                spec.ccy_idx
            )));
        }
        let mut prev_expiry = 0.0;
        for (p_idx, pillar) in spec.pillars.iter().enumerate() {
            if !pillar.expiry.is_finite() || pillar.expiry <= 0.0 {
                return Err(CamAmcCubeError::InvalidConfiguration(format!(
                    "ccy_idx {} pillar[{p_idx}] expiry must be finite and positive",
                    spec.ccy_idx
                )));
            }
            if p_idx > 0 && pillar.expiry <= prev_expiry {
                return Err(CamAmcCubeError::InvalidConfiguration(format!(
                    "ccy_idx {} pillar expiries must be strictly increasing",
                    spec.ccy_idx
                )));
            }
            prev_expiry = pillar.expiry;
            if !pillar.swap_start.is_finite() || pillar.swap_start < pillar.expiry {
                return Err(CamAmcCubeError::InvalidConfiguration(format!(
                    "ccy_idx {} pillar[{p_idx}] swap_start must be >= expiry",
                    spec.ccy_idx
                )));
            }
            if pillar.payment_times.is_empty()
                || pillar.payment_times.len() != pillar.accruals.len()
            {
                return Err(CamAmcCubeError::InvalidConfiguration(format!(
                    "ccy_idx {} pillar[{p_idx}] payment_times and accruals must be non-empty and equal length",
                    spec.ccy_idx
                )));
            }
            let mut prev_pay = pillar.swap_start;
            for (&tp, &tau) in pillar.payment_times.iter().zip(&pillar.accruals) {
                if !tp.is_finite() || tp <= prev_pay || !tau.is_finite() || tau <= 0.0 {
                    return Err(CamAmcCubeError::InvalidConfiguration(format!(
                        "ccy_idx {} pillar[{p_idx}] payment schedule or accruals invalid",
                        spec.ccy_idx
                    )));
                }
                prev_pay = tp;
            }
            if let Some(strike) = pillar.strike
                && (!strike.is_finite()
                    || (spec.vol_kind == SwaptionImpliedVolKind::Black && strike <= 0.0))
            {
                return Err(CamAmcCubeError::InvalidConfiguration(format!(
                    "ccy_idx {} pillar[{p_idx}] strike invalid for {:?}",
                    spec.ccy_idx, spec.vol_kind
                )));
            }
        }
        if let Some(grid) = extensions.ir_lgm_grid(spec.ccy_idx) {
            grid.validate()?;
            let n = spec.pillars.len();
            if grid.alphas.len() != n {
                return Err(CamAmcCubeError::InvalidConfiguration(format!(
                    "ccy_idx {} has {} swaption pillars but CgXvaIrLgmGridSpec has {} alphas",
                    spec.ccy_idx,
                    n,
                    grid.alphas.len()
                )));
            }
            if grid.alpha_times.len() != n - 1 && grid.alpha_times.len() != n {
                return Err(CamAmcCubeError::InvalidConfiguration(format!(
                    "ccy_idx {} alpha_times length {} inconsistent with {n} swaption pillars",
                    spec.ccy_idx,
                    grid.alpha_times.len()
                )));
            }
            for k in 0..n.saturating_sub(1) {
                let knot = grid.alpha_times[k];
                let exp = spec.pillars[k].expiry;
                if (knot - exp).abs() > time_tol(knot.abs().max(exp.abs())) {
                    return Err(CamAmcCubeError::InvalidConfiguration(format!(
                        "ccy_idx {} alpha_times[{k}]={knot} does not match swaption pillar expiry {exp}",
                        spec.ccy_idx
                    )));
                }
            }
            if grid.alpha_times.len() == n {
                let knot = grid.alpha_times[n - 1];
                let exp = spec.pillars[n - 1].expiry;
                if (knot - exp).abs() > time_tol(knot.abs().max(exp.abs())) {
                    return Err(CamAmcCubeError::InvalidConfiguration(format!(
                        "ccy_idx {} alpha_times[{}]={knot} does not match swaption pillar expiry {exp}",
                        spec.ccy_idx,
                        n - 1
                    )));
                }
            }
        } else if spec.pillars.len() != 1 {
            return Err(CamAmcCubeError::InvalidConfiguration(format!(
                "ccy_idx {} has {} swaption pillars without a matching CgXvaIrLgmGridSpec (legacy Hull-White constant fallback supports exactly 1 pillar)",
                spec.ccy_idx,
                spec.pillars.len()
            )));
        } else if market.ir_vols[spec.ccy_idx] <= 0.0 {
            return Err(CamAmcCubeError::InvalidConfiguration(format!(
                "ccy_idx {} requires strictly positive ir_vols for legacy swaption vega-par conversion",
                spec.ccy_idx
            )));
        }
    }
    Ok(())
}

/// Converts model IR step-alpha (or 1-pillar legacy Hull-White constant) sensitivities for
/// `cva`, `total_xva`, and `t0_mtm` into market par swaption implied-volatility vegas via
/// [`LgmSwaptionVegaParConverter`].
pub fn try_convert_ir_par_swaption_vegas_ext(
    market: &CgXvaMarketInputs<f64>,
    extensions: &CgXvaMarketExtensions<f64>,
    cva_grads: &CgXvaExtendedGradientBundle,
    total_xva_grads: &CgXvaExtendedGradientBundle,
    t0_mtm_grads: &CgXvaExtendedGradientBundle,
    specs: &[CgXvaSwaptionVegaParCurrencySpec],
) -> Result<CgXvaParSwaptionVegaReport, CamAmcCubeError> {
    TapeScope::rollback_on_err(|| {
        validate_market_ir_fx_shapes(market)?;
        validate_cg_extensions_and_new_trades(market, extensions, &[])?;
        validate_swaption_vega_par_specs(market, extensions, specs)?;

        let (curves, _, cam) = build_curves_and_cam_ext(market, extensions)?;
        let mut currencies = Vec::with_capacity(specs.len());

        for spec in specs {
            let c = spec.ccy_idx;
            let converter = LgmSwaptionVegaParConverter::try_new(
                &cam.ir[c],
                &curves[c],
                &spec.pillars,
                spec.vol_kind,
            )?;

            let (cva_alpha, tot_alpha, t0_alpha) = if let Some(grid) = extensions.ir_lgm_grid(c) {
                let n = grid.alphas.len();
                let check_len =
                    |v: &Vec<Vec<f64>>, label: &str| -> Result<Vec<f64>, CamAmcCubeError> {
                        let row = v.get(c).ok_or_else(|| {
                            CamAmcCubeError::InvalidConfiguration(format!(
                                "{label}: missing d_ir_lgm_alphas for ccy_idx {c}"
                            ))
                        })?;
                        if row.len() != n {
                            return Err(CamAmcCubeError::InvalidConfiguration(format!(
                                "{label}: d_ir_lgm_alphas[{c}] len {} != expected {n}",
                                row.len()
                            )));
                        }
                        Ok(row.clone())
                    };
                (
                    check_len(&cva_grads.d_ir_lgm_alphas, "cva")?,
                    check_len(&total_xva_grads.d_ir_lgm_alphas, "total_xva")?,
                    check_len(&t0_mtm_grads.d_ir_lgm_alphas, "t0_mtm")?,
                )
            } else {
                // Exact 1-pillar legacy `from_hull_white_constant` fallback scaling:
                // ratio = (sigma_HW * int_0^{T_0} alpha_c(u) du) / zeta_c(T_0).
                if c >= cva_grads.base.d_ir_vols.len()
                    || c >= total_xva_grads.base.d_ir_vols.len()
                    || c >= t0_mtm_grads.base.d_ir_vols.len()
                {
                    return Err(CamAmcCubeError::InvalidConfiguration(format!(
                        "missing d_ir_vols entry for ccy_idx {c}"
                    )));
                }
                let t0 = spec.pillars[0].expiry;
                let kappa = market.ir_reversions[c];
                let sigma_hw = market.ir_vols[c];
                let zeta_t0 = cam.ir[c].zeta(t0);
                if !zeta_t0.is_finite() || zeta_t0 <= 0.0 {
                    return Err(CamAmcCubeError::InvalidConfiguration(format!(
                        "ccy_idx {c} has non-positive zeta({t0}) in swaption vega-par conversion"
                    )));
                }
                let alpha_int = sigma_hw * decay_ratio(-kappa * t0) * t0;
                let ratio = (sigma_hw * alpha_int) / zeta_t0;
                if !ratio.is_finite() {
                    return Err(CamAmcCubeError::NonFiniteValue(
                        "non-finite legacy Hull-White swaption vega-par scaling ratio".into(),
                    ));
                }
                (
                    vec![cva_grads.base.d_ir_vols[c] * ratio],
                    vec![total_xva_grads.base.d_ir_vols[c] * ratio],
                    vec![t0_mtm_grads.base.d_ir_vols[c] * ratio],
                )
            };

            let cva_par_vega = converter.convert_model_alpha_sensi_to_par_vega(&cva_alpha)?;
            let total_xva_par_vega = converter.convert_model_alpha_sensi_to_par_vega(&tot_alpha)?;
            let t0_mtm_par_vega = converter.convert_model_alpha_sensi_to_par_vega(&t0_alpha)?;

            currencies.push(CgXvaCurrencyParSwaptionVega {
                ccy_idx: c,
                ccy: market.zero_curves[c].ccy.clone(),
                vol_kind: spec.vol_kind,
                option_times: converter.option_times().to_vec(),
                base_prices: converter.base_prices().to_vec(),
                base_implied_vols: converter.base_implied_vols().to_vec(),
                dpardzero: converter.dpardzero().to_vec(),
                dzerodpar: converter.dzerodpar().to_vec(),
                cva_model_alpha_sensi: cva_alpha,
                total_xva_model_alpha_sensi: tot_alpha,
                t0_mtm_model_alpha_sensi: t0_alpha,
                cva_par_vega,
                total_xva_par_vega,
                t0_mtm_par_vega,
            });
        }

        Ok(CgXvaParSwaptionVegaReport { currencies })
    })
}

/// Legacy 1-pillar `from_hull_white_constant` par swaption vega conversion helper used by
/// [`crate::cg_xva_simd_aad::CgXvaSimdAadSensitivityReport::try_convert_ir_par_swaption_vegas`]
/// and [`crate::cg_xva_checkpoint::CgXvaCheckpointedSensitivityReport::try_convert_ir_par_swaption_vegas`].
pub(crate) fn try_convert_legacy_ir_par_swaption_vegas(
    market: &CgXvaMarketInputs<f64>,
    cva_grads: &CgXvaGradientBundle,
    total_xva_grads: &CgXvaGradientBundle,
    t0_mtm_grads: &CgXvaGradientBundle,
    specs: &[CgXvaSwaptionVegaParCurrencySpec],
) -> Result<CgXvaParSwaptionVegaReport, CamAmcCubeError> {
    let wrap = |base: &CgXvaGradientBundle| CgXvaExtendedGradientBundle {
        base: base.clone(),
        d_ir_lgm_alphas: vec![Vec::new(); market.zero_curves.len()],
        d_inf_zero_rates: Vec::new(),
        d_inf_vols: Vec::new(),
        d_cr_hazard_rates: Vec::new(),
        d_cr_vols: Vec::new(),
    };
    try_convert_ir_par_swaption_vegas_ext(
        market,
        &CgXvaMarketExtensions::default(),
        &wrap(cva_grads),
        &wrap(total_xva_grads),
        &wrap(t0_mtm_grads),
        specs,
    )
}

// ---------------------------------------------------------------------------
// Extended Validation, Active Vol Layout, and CrossAssetModel Construction
// ---------------------------------------------------------------------------

/// Flat indexing layout of all active volatility parameters across IR (multi-bucket LGM1F
/// alphas or constant HW sigma), FX, Inflation (`InfDk`), and Credit (`CrLgm1f`).
#[derive(Clone, Debug)]
pub(crate) struct VolParamLayout {
    pub(crate) total_vols: usize,
    /// Per currency `c`: `(start_idx, count, is_lgm_grid)`.
    pub(crate) ir_ranges: Vec<(usize, usize, bool)>,
    pub(crate) fx_start: usize,
    pub(crate) n_fx: usize,
    pub(crate) inf_start: usize,
    pub(crate) n_inf: usize,
    pub(crate) cr_start: usize,
    pub(crate) n_cr: usize,
    pub(crate) primal_values: Vec<f64>,
}

impl VolParamLayout {
    pub(crate) fn build<T: Real>(
        market: &CgXvaMarketInputs<T>,
        extensions: &CgXvaMarketExtensions<T>,
    ) -> Self {
        let n_ccy = market.zero_curves.len();
        let n_fx = n_ccy.saturating_sub(1);
        let n_inf = extensions.inflation_factors.len();
        let n_cr = extensions.credit_factors.len();
        let mut primal_values = Vec::with_capacity(n_ccy + n_fx + n_inf + n_cr);
        let mut ir_ranges = Vec::with_capacity(n_ccy);

        for (c, &ir_vol) in market.ir_vols.iter().enumerate().take(n_ccy) {
            let start = primal_values.len();
            if let Some(grid) = extensions.ir_lgm_grid(c) {
                primal_values.extend_from_slice(&grid.alphas);
                ir_ranges.push((start, grid.alphas.len(), true));
            } else {
                primal_values.push(ir_vol);
                ir_ranges.push((start, 1, false));
            }
        }
        let fx_start = primal_values.len();
        primal_values.extend_from_slice(&market.fx_vols);
        let inf_start = primal_values.len();
        for inf in &extensions.inflation_factors {
            primal_values.push(inf.vol);
        }
        let cr_start = primal_values.len();
        for cr in &extensions.credit_factors {
            primal_values.push(cr.vol);
        }
        let total_vols = primal_values.len();
        Self {
            total_vols,
            ir_ranges,
            fx_start,
            n_fx,
            inf_start,
            n_inf,
            cr_start,
            n_cr,
            primal_values,
        }
    }

    #[inline]
    pub(crate) fn vol_belongs_to_ir(&self, v: usize, ccy: usize) -> bool {
        let (s, len, _) = self.ir_ranges[ccy];
        v >= s && v < s + len
    }

    #[inline]
    pub(crate) fn vol_belongs_to_fx(&self, v: usize, fx_idx: usize) -> bool {
        v == self.fx_start + fx_idx
    }

    #[inline]
    pub(crate) fn vol_belongs_to_inf(&self, v: usize, inf_idx: usize) -> bool {
        v == self.inf_start + inf_idx
    }

    #[inline]
    pub(crate) fn vol_belongs_to_cr(&self, v: usize, cr_idx: usize) -> bool {
        v == self.cr_start + cr_idx
    }
}

pub(crate) fn validate_cg_extensions_and_new_trades<T: Real>(
    market: &CgXvaMarketInputs<T>,
    extensions: &CgXvaMarketExtensions<T>,
    trades: &[CgXvaTradeSpec],
) -> Result<(), CamAmcCubeError> {
    let n_ccy = market.zero_curves.len();
    if !extensions.ir_lgm_grids.is_empty() && extensions.ir_lgm_grids.len() != n_ccy {
        return Err(CamAmcCubeError::InvalidConfiguration(format!(
            "ir_lgm_grids length {} must be 0 or match zero_curves.len() ({n_ccy})",
            extensions.ir_lgm_grids.len()
        )));
    }
    for (c, opt_grid) in extensions.ir_lgm_grids.iter().enumerate() {
        if let Some(grid) = opt_grid {
            grid.validate().map_err(|e| {
                CamAmcCubeError::InvalidConfiguration(format!("ir_lgm_grids[{c}]: {e}"))
            })?;
        }
    }

    for (i, inf) in extensions.inflation_factors.iter().enumerate() {
        if inf.ccy_idx >= n_ccy {
            return Err(CamAmcCubeError::InvalidConfiguration(format!(
                "inflation_factors[{i}] ccy_idx {} out of range ({n_ccy})",
                inf.ccy_idx
            )));
        }
        if !inf.base_cpi.is_finite()
            || inf.base_cpi <= 0.0
            || !inf.reversion.is_finite()
            || !inf.vol.is_finite()
            || inf.vol < 0.0
        {
            return Err(CamAmcCubeError::InvalidConfiguration(format!(
                "inflation_factors[{i}] base_cpi/reversion/vol invalid"
            )));
        }
        ZeroCurve::try_new(
            market.reference_date,
            inf.zero_curve.pillar_times.clone(),
            inf.zero_curve.zero_rates.clone(),
        )
        .map_err(|e| {
            CamAmcCubeError::InvalidConfiguration(format!(
                "inflation_factors[{i}] zero curve {}: {e}",
                inf.zero_curve.ccy
            ))
        })?;
    }

    for (k, cr) in extensions.credit_factors.iter().enumerate() {
        if cr.ccy_idx >= n_ccy {
            return Err(CamAmcCubeError::InvalidConfiguration(format!(
                "credit_factors[{k}] ccy_idx {} out of range ({n_ccy})",
                cr.ccy_idx
            )));
        }
        if !cr.reversion.is_finite() || !cr.vol.is_finite() || cr.vol < 0.0 {
            return Err(CamAmcCubeError::InvalidConfiguration(format!(
                "credit_factors[{k}] reversion/vol invalid"
            )));
        }
        cr.hazard_curve
            .validate(&format!("credit_factors[{k}].hazard_curve"))?;
    }

    let _ = extensions.resolved_correlation(market)?;
    if !extensions.swaption_vega_par_specs.is_empty() {
        validate_swaption_vega_par_specs(market, extensions, &extensions.swaption_vega_par_specs)?;
    }

    let n_inf = extensions.inflation_factors.len();
    let n_cr = extensions.credit_factors.len();
    for tr in trades {
        match tr {
            CgXvaTradeSpec::FxOption(opt) => {
                if opt.foreign_ccy_idx == 0 || opt.foreign_ccy_idx >= n_ccy {
                    return Err(CamAmcCubeError::InvalidTrade(format!(
                        "FxOption foreign_ccy_idx {} must be in 1..{n_ccy}",
                        opt.foreign_ccy_idx
                    )));
                }
                if !opt.foreign_notional.is_finite()
                    || opt.foreign_notional < 0.0
                    || !opt.strike.is_finite()
                    || opt.strike <= 0.0
                    || !opt.expiry.is_finite()
                    || opt.expiry <= 0.0
                {
                    return Err(CamAmcCubeError::InvalidTrade(
                        "FxOption notional/strike/expiry invalid".into(),
                    ));
                }
            }
            CgXvaTradeSpec::MtmResetXccy(x) => {
                if x.foreign_ccy_idx == 0 || x.foreign_ccy_idx >= n_ccy {
                    return Err(CamAmcCubeError::InvalidTrade(format!(
                        "MtmResetXccy foreign_ccy_idx {} must be in 1..{n_ccy}",
                        x.foreign_ccy_idx
                    )));
                }
                if !x.foreign_notional.is_finite() || x.foreign_notional < 0.0 {
                    return Err(CamAmcCubeError::InvalidTrade(
                        "MtmResetXccy foreign_notional must be finite and non-negative".into(),
                    ));
                }
                for leg in [x.domestic_leg, x.foreign_leg] {
                    let v = match leg {
                        XccyLegKind::Fixed { rate } => rate,
                        XccyLegKind::Floating { spread } => spread,
                    };
                    if !v.is_finite() {
                        return Err(CamAmcCubeError::InvalidTrade(
                            "MtmResetXccy leg rate/spread must be finite".into(),
                        ));
                    }
                }
                validate_schedule(x.start_time, &x.payment_times, &x.accruals, "MtmResetXccy")?;
            }
            CgXvaTradeSpec::Zciis(z) => {
                if z.inf_idx >= n_inf {
                    return Err(CamAmcCubeError::InvalidTrade(format!(
                        "Zciis inf_idx {} out of range ({n_inf} inflation factors configured)",
                        z.inf_idx
                    )));
                }
                if !z.notional.is_finite()
                    || z.notional < 0.0
                    || !z.fixed_rate.is_finite()
                    || z.fixed_rate <= -1.0
                    || !z.maturity.is_finite()
                    || z.maturity <= 0.0
                    || !z.fixed_term_years.is_finite()
                    || z.fixed_term_years <= 0.0
                {
                    return Err(CamAmcCubeError::InvalidTrade(
                        "Zciis notional/fixed_rate/maturity/fixed_term_years invalid".into(),
                    ));
                }
            }
            CgXvaTradeSpec::Cds(c) => {
                if c.cr_idx >= n_cr {
                    return Err(CamAmcCubeError::InvalidTrade(format!(
                        "Cds cr_idx {} out of range ({n_cr} credit factors configured)",
                        c.cr_idx
                    )));
                }
                if c.ccy_idx >= n_ccy {
                    return Err(CamAmcCubeError::InvalidTrade(format!(
                        "Cds ccy_idx {} out of range ({n_ccy})",
                        c.ccy_idx
                    )));
                }
                if c.ccy_idx != extensions.credit_factors[c.cr_idx].ccy_idx {
                    return Err(CamAmcCubeError::InvalidTrade(format!(
                        "Cds ccy_idx {} must match credit_factors[{}].ccy_idx {}",
                        c.ccy_idx, c.cr_idx, extensions.credit_factors[c.cr_idx].ccy_idx
                    )));
                }
                if !c.notional.is_finite()
                    || c.notional < 0.0
                    || !c.spread.is_finite()
                    || !c.recovery_rate.is_finite()
                    || !(0.0..=1.0).contains(&c.recovery_rate)
                {
                    return Err(CamAmcCubeError::InvalidTrade(
                        "Cds notional/spread/recovery_rate invalid".into(),
                    ));
                }
                validate_schedule(c.start_time, &c.payment_times, &c.accruals, "Cds")?;
            }
            CgXvaTradeSpec::VanillaSwap(_)
            | CgXvaTradeSpec::FxForward(_)
            | CgXvaTradeSpec::ConstNotionalXccy(_)
            | CgXvaTradeSpec::BermudanSwaption(_) => {}
        }
    }
    Ok(())
}

pub(crate) type ExtendedCurvesAndCam<T> =
    (Vec<ZeroCurve<T>>, Vec<ZeroCurve<T>>, CrossAssetModel<T>);

pub(crate) fn build_curves_and_cam_ext<T: Real>(
    market: &CgXvaMarketInputs<T>,
    extensions: &CgXvaMarketExtensions<T>,
) -> Result<ExtendedCurvesAndCam<T>, CamAmcCubeError> {
    let layout = VolParamLayout::build(market, extensions);
    let flat_vols: Vec<T> = layout
        .primal_values
        .iter()
        .map(|&v| T::from_f64(v))
        .collect();
    build_curves_and_cam_ext_with_flat_vols(market, extensions, &layout, &flat_vols)
}

pub(crate) fn build_curves_and_cam_ext_with_flat_vols<T: Real>(
    market: &CgXvaMarketInputs<T>,
    extensions: &CgXvaMarketExtensions<T>,
    layout: &VolParamLayout,
    flat_vols: &[T],
) -> Result<ExtendedCurvesAndCam<T>, CamAmcCubeError> {
    let corr_f64 = extensions.resolved_correlation(market)?;
    let corr_t: Vec<Vec<T>> = corr_f64
        .iter()
        .map(|row| row.iter().map(|&v| T::from_f64(v)).collect())
        .collect();
    build_curves_and_cam_ext_with_flat_vols_and_corr(market, extensions, layout, flat_vols, corr_t)
}

pub(crate) fn build_curves_and_cam_ext_with_flat_vols_and_corr<T: Real>(
    market: &CgXvaMarketInputs<T>,
    extensions: &CgXvaMarketExtensions<T>,
    layout: &VolParamLayout,
    flat_vols: &[T],
    corr_t: Vec<Vec<T>>,
) -> Result<ExtendedCurvesAndCam<T>, CamAmcCubeError> {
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

    let mut inf_curves = Vec::with_capacity(extensions.inflation_factors.len());
    for (i, inf) in extensions.inflation_factors.iter().enumerate() {
        let zc = ZeroCurve::try_new(
            market.reference_date,
            inf.zero_curve.pillar_times.clone(),
            inf.zero_curve.zero_rates.clone(),
        )
        .map_err(|e| {
            CamAmcCubeError::InvalidConfiguration(format!(
                "inflation_factors[{i}] zero curve {}: {e}",
                inf.zero_curve.ccy
            ))
        })?;
        inf_curves.push(zc);
    }

    let mut ir_comps = Vec::with_capacity(n_ccy);
    for c in 0..n_ccy {
        let (start, count, is_grid) = layout.ir_ranges[c];
        if is_grid {
            let grid = extensions.ir_lgm_grid(c).unwrap();
            ir_comps.push(grid.try_to_ir_parametrization(Some(&flat_vols[start..start + count]))?);
        } else {
            ir_comps.push(IrLgm1fParametrization::from_hull_white_constant(
                T::from_f64(market.ir_reversions[c]),
                flat_vols[start],
            )?);
        }
    }

    let mut fx_comps = Vec::with_capacity(layout.n_fx);
    for f in 0..layout.n_fx {
        fx_comps.push(FxBsComponent::constant(
            market.fx_spots[f],
            flat_vols[layout.fx_start + f],
        )?);
    }

    let mut inf_comps = Vec::with_capacity(layout.n_inf);
    for (i, inf) in extensions.inflation_factors.iter().enumerate() {
        inf_comps.push(InfDkComponent::from_hull_white_constant(
            inf.ccy_idx,
            T::from_f64(inf.base_cpi),
            T::from_f64(inf.reversion),
            flat_vols[layout.inf_start + i],
        )?);
    }

    let mut cr_comps = Vec::with_capacity(layout.n_cr);
    for (k, cr) in extensions.credit_factors.iter().enumerate() {
        cr_comps.push(CrLgm1fComponent::from_hull_white_constant(
            cr.ccy_idx,
            T::from_f64(cr.reversion),
            flat_vols[layout.cr_start + k],
        )?);
    }

    let cam = CrossAssetModel::try_new(
        ir_comps,
        fx_comps,
        inf_comps,
        cr_comps,
        Vec::new(),
        Vec::new(),
        corr_t,
    )?;
    Ok((curves, inf_curves, cam))
}

// ---------------------------------------------------------------------------
// Analytical Vol Integrals for MtmResetXccy, Zciis, and Cds (Generic T: Real)
// ---------------------------------------------------------------------------

pub(crate) fn collect_cam_knots<T: Real>(cam: &CrossAssetModel<T>) -> Vec<f64> {
    let mut knots = Vec::new();
    for ir in &cam.ir {
        knots.extend_from_slice(ir.knot_times());
    }
    for fx in &cam.fx {
        knots.extend_from_slice(fx.knot_times());
    }
    for inf in &cam.inf {
        knots.extend_from_slice(inf.lgm().knot_times());
    }
    for cr in &cam.cr {
        knots.extend_from_slice(cr.lgm().knot_times());
    }
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|a, b| (*a - *b).abs() <= time_tol(a.abs().max(b.abs())));
    knots
}

pub(crate) fn integrate_gl16_piecewise<T: Real>(
    t0: f64,
    t1: f64,
    knots: &[f64],
    rate_scale: f64,
    mut f: impl FnMut(f64) -> T,
) -> T {
    if t1 <= t0 + 1e-15 {
        return T::zero();
    }
    let rule = gauss_legendre(16);
    let nodes = rule.nodes();
    let weights = rule.weights();

    let mut bounds = Vec::with_capacity(knots.len() + 2);
    bounds.push(t0);
    for &k in knots {
        if k > t0 + 1e-13 && k < t1 - 1e-13 && k - *bounds.last().unwrap() > 1e-13 {
            bounds.push(k);
        }
    }
    bounds.push(t1);

    let mut acc = T::zero();
    for pair in bounds.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let span = b - a;
        if span <= 0.0 {
            continue;
        }
        let n_sub = ((span * rate_scale.max(2.0)).ceil() as usize).clamp(1, 64);
        let sub_dt = span / n_sub as f64;
        for sub in 0..n_sub {
            let sa = a + sub as f64 * sub_dt;
            let sb = if sub + 1 == n_sub { b } else { sa + sub_dt };
            let mid = 0.5 * (sa + sb);
            let half = 0.5 * (sb - sa);
            let mut sub_sum = T::zero();
            for (&x, &w) in nodes.iter().zip(weights.iter()) {
                sub_sum += f(mid + half * x) * w;
            }
            acc += sub_sum * half;
        }
    }
    acc
}

pub(crate) fn max_ir_rate_scale<T: Real>(ir: &IrLgm1fParametrization<T>) -> f64 {
    let mut rate = ir.kappa(0.0).val().abs() * 2.0;
    for &k in ir.knot_times() {
        rate = rate.max(ir.kappa(k).val().abs() * 2.0);
    }
    rate
}

/// Exact cross-asset convexity factor $\exp(\gamma_j(t_m))$ for period $[s_j, T_j]$ ($t_m < s_j$)
/// of [`CamFxResetSwap`], matching `cam_amc_cube::precompute_fx_reset_convexity_at`.
pub(crate) fn compute_fx_reset_convexity_factor<T: Real>(
    cam: &CrossAssetModel<T>,
    f_ccy: usize,
    t_m: f64,
    s_j: f64,
    t_j: f64,
) -> T {
    if s_j <= t_m + time_tol(t_m) {
        return T::one();
    }
    let fx_idx = f_ccy - 1;
    let rho_0_fx = cam.corr[cam.ir_factor_idx(0)][cam.fx_factor_idx(fx_idx)];
    let rho_0_f = cam.corr[cam.ir_factor_idx(0)][cam.ir_factor_idx(f_ccy)];
    let dh0 = cam.ir[0].h(t_j) - cam.ir[0].h(s_j);
    let h0_s = cam.ir[0].h(s_j);
    let hf_s = cam.ir[f_ccy].h(s_j);
    let knots = collect_cam_knots(cam);
    let rate = 2.0_f64
        .max(max_ir_rate_scale(&cam.ir[0]))
        .max(max_ir_rate_scale(&cam.ir[f_ccy]));
    let integral = integrate_gl16_piecewise(t_m, s_j, &knots, rate, |u| {
        let a0 = cam.ir[0].alpha(u);
        let af = cam.ir[f_ccy].alpha(u);
        let sx = cam.fx[fx_idx].sigma(u);
        let term = (h0_s - cam.ir[0].h(u)) * a0 + rho_0_fx * sx
            - rho_0_f * (hf_s - cam.ir[f_ccy].h(u)) * af;
        a0 * term
    });
    (-dh0 * integral).exp()
}

/// Exact Dodgson-Kainth inflation convexity shift
/// $\Delta V_I(t, T) = V_I(t, T) - V_I(0, T) = -\int_0^t \mathcal{I}_I(u; T)\,du$.
pub(crate) fn compute_inf_delta_v<T: Real>(
    cam: &CrossAssetModel<T>,
    inf_idx: usize,
    t: f64,
    big_t: f64,
) -> T {
    if t <= 1e-15 {
        return T::zero();
    }
    let comp = &cam.inf[inf_idx];
    let ccy = comp.currency_idx();
    let f_inf = cam.inf_factor_idx(inf_idx);
    let rho_d_y = cam.corr[cam.ir_factor_idx(0)][f_inf];
    let rho_c_y = cam.corr[cam.ir_factor_idx(ccy)][f_inf];
    let rho_x_y = if ccy > 0 {
        cam.corr[cam.fx_factor_idx(ccy - 1)][f_inf]
    } else {
        T::zero()
    };
    let hy_big_t = comp.h(big_t);
    let hc_big_t = cam.ir[ccy].h(big_t);
    let knots = collect_cam_knots(cam);
    let rate = 2.0_f64
        .max(max_ir_rate_scale(&cam.ir[0]))
        .max(max_ir_rate_scale(&cam.ir[ccy]))
        .max(max_ir_rate_scale(comp.lgm()));
    -integrate_gl16_piecewise(0.0, t, &knots, rate, |u| {
        let y_load = (hy_big_t - comp.h(u)) * comp.alpha(u);
        let mut acc = T::from_f64(0.5) * y_load * y_load;
        acc -= rho_d_y * cam.ir[0].h(u) * cam.ir[0].alpha(u) * y_load;
        acc -= rho_c_y * (hc_big_t - cam.ir[ccy].h(u)) * cam.ir[ccy].alpha(u) * y_load;
        if ccy > 0 {
            acc += rho_x_y * cam.fx[ccy - 1].sigma(u) * y_load;
        }
        acc
    })
}

/// Exact Gaussian LGM1F credit convexity shift
/// $\Delta V_{\mathrm{cr}}(t, u; w) = V_{\mathrm{cr}}(t, u; w) - V_{\mathrm{cr}}(0, u; w)$
/// for survival horizon `surv_horizon` ($u$) discounted at `pay_time` ($w$), ensuring exact
/// $\mathbb{Q}^{N_0}$ martingale conservation for both domestic and foreign CDS under arbitrary
/// IR-CR and FX-CR correlations.
pub(crate) fn compute_cr_delta_v<T: Real>(
    cam: &CrossAssetModel<T>,
    cr_idx: usize,
    t: f64,
    surv_horizon: f64,
    pay_time: f64,
) -> T {
    if t <= 1e-15 {
        return T::zero();
    }
    let comp = &cam.cr[cr_idx];
    let ccy = comp.currency_idx();
    let f_cr = cam.cr_factor_idx(cr_idx);
    let rho_d_l = cam.corr[cam.ir_factor_idx(0)][f_cr];
    let rho_c_l = cam.corr[cam.ir_factor_idx(ccy)][f_cr];
    let rho_x_l = if ccy > 0 {
        cam.corr[cam.fx_factor_idx(ccy - 1)][f_cr]
    } else {
        T::zero()
    };
    let hl_u = comp.h(surv_horizon);
    let hc_w = cam.ir[ccy].h(pay_time);
    let knots = collect_cam_knots(cam);
    let rate = 2.0_f64
        .max(max_ir_rate_scale(&cam.ir[0]))
        .max(max_ir_rate_scale(&cam.ir[ccy]))
        .max(max_ir_rate_scale(comp.lgm()));
    -integrate_gl16_piecewise(0.0, t, &knots, rate, |v| {
        let l_load = (hl_u - comp.h(v)) * comp.alpha(v);
        let mut acc = T::from_f64(0.5) * l_load * l_load;
        acc += rho_d_l * cam.ir[0].h(v) * cam.ir[0].alpha(v) * l_load;
        acc += rho_c_l * (hc_w - cam.ir[ccy].h(v)) * cam.ir[ccy].alpha(v) * l_load;
        if ccy > 0 {
            acc -= rho_x_l * cam.fx[ccy - 1].sigma(v) * l_load;
        }
        acc
    })
}

// ---------------------------------------------------------------------------
// Precomputed Trade Vol/Curve Tables (Generic T: Real and 8-Lane SIMD TapeVar8)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) enum TradePrecompEntry<T> {
    None,
    FxOption {
        /// Precomputed $\sqrt{V_{\mathrm{FX}}(t, T)}$ per `eval_idx` (`0` = `t=0`, `m+1` = `exposure_times[m]`),
        /// `None` when $t \ge T$ or $V_{\mathrm{FX}}(t, T) \le 10^{-30}$.
        std_per_eval: Vec<Option<T>>,
    },
    MtmResetXccy {
        /// `[eval_idx][period_j]`: $\exp(\gamma_j(t))$.
        conv_per_eval: Vec<Vec<T>>,
    },
    Zciis {
        /// Initial CPI growth factor $G_I(0, T) = 1 / P_{\mathrm{inf}}(0, T)$.
        g0: T,
        /// `[eval_idx]`: $\Delta V_I(t, T) = V_I(t, T) - V_I(0, T)$.
        delta_v_per_eval: Vec<T>,
        /// $\Delta V_I(T, T) = -V_I(0, T)$ for maturity cashflow add-back.
        delta_v_mat: T,
    },
    Cds {
        /// `[period_j]`: $S_0(s_j)$ and $S_0(T_j)$.
        s0_start: Vec<T>,
        s0_pay: Vec<T>,
        /// `[eval_idx][period_j]`: $\Delta V_{\mathrm{cr}}(t, s_j; m_j)$ for $t \le s_j$.
        dv_s_per_eval: Vec<Vec<T>>,
        /// `[period_j]`: $\Delta V_{\mathrm{cr}}(s_j, s_j; m_j)$ for realized $S^{(m_j)}(s_j)$.
        dv_s_at_start: Vec<T>,
        /// `[eval_idx][period_j]`: $\Delta V_{\mathrm{cr}}(t, T_j; m_j)$ for $t < m_j$.
        dv_t_mid_per_eval: Vec<Vec<T>>,
        /// `[period_j]`: $\Delta V_{\mathrm{cr}}(m_j, T_j; m_j)$ for default settlement at $m_j$.
        dv_t_mid_at_mid: Vec<T>,
        /// `[eval_idx][period_j]`: $\Delta V_{\mathrm{cr}}(t, T_j; T_j)$ for $t < T_j$.
        dv_t_pay_per_eval: Vec<Vec<T>>,
        /// `[period_j]`: $\Delta V_{\mathrm{cr}}(T_j, T_j; T_j)$ for surviving coupon at $T_j$.
        dv_t_pay_at_pay: Vec<T>,
    },
}

/// Per-trade precomputed deterministic curve/vol tables shared across `t0_mtm` (`eval_idx = 0`)
/// and every exposure date (`eval_idx = m + 1`).
#[derive(Clone, Debug)]
pub(crate) struct TradeEvalPrecomp<T> {
    pub(crate) entries: Vec<TradePrecompEntry<T>>,
}

impl<T: Real> TradeEvalPrecomp<T> {
    pub(crate) fn build(
        cam: &CrossAssetModel<T>,
        inf_curves: &[ZeroCurve<T>],
        extensions: &CgXvaMarketExtensions<T>,
        trades: &[CgXvaTradeSpec],
        exposure_times: &[f64],
    ) -> Result<Self, CamAmcCubeError> {
        let mut eval_times = Vec::with_capacity(exposure_times.len() + 1);
        eval_times.push(0.0);
        eval_times.extend_from_slice(exposure_times);
        let n_eval = eval_times.len();

        let mut entries = Vec::with_capacity(trades.len());
        for tr in trades {
            let entry = match tr {
                CgXvaTradeSpec::FxOption(opt) => {
                    let fx_idx = opt.foreign_ccy_idx - 1;
                    let eng = AnalyticCcLgmFxOptionEngine::from_cam(cam, fx_idx)?;
                    let mut std_per_eval = Vec::with_capacity(n_eval);
                    for &t in &eval_times {
                        if t >= opt.expiry - time_tol(opt.expiry) {
                            std_per_eval.push(None);
                        } else {
                            let var = eng.forward_implied_variance(t, opt.expiry)?;
                            if var.val() > 0.0 {
                                std_per_eval.push(Some(var.sqrt()));
                            } else {
                                // Preserve exact right-hand FX vega at zero total variance.
                                let dt = (opt.expiry - t).max(0.0);
                                let std_zero = cam.fx[fx_idx].sigma(t) * T::from_f64(dt.sqrt());
                                std_per_eval.push(Some(std_zero));
                            }
                        }
                    }
                    TradePrecompEntry::FxOption { std_per_eval }
                }
                CgXvaTradeSpec::MtmResetXccy(x) => {
                    let n_per = x.payment_times.len();
                    let mut conv_per_eval = Vec::with_capacity(n_eval);
                    for &t in &eval_times {
                        let mut row = Vec::with_capacity(n_per);
                        for j in 0..n_per {
                            let s_j = if j == 0 {
                                x.start_time
                            } else {
                                x.payment_times[j - 1]
                            };
                            let t_j = x.payment_times[j];
                            row.push(compute_fx_reset_convexity_factor(
                                cam,
                                x.foreign_ccy_idx,
                                t,
                                s_j,
                                t_j,
                            ));
                        }
                        conv_per_eval.push(row);
                    }
                    TradePrecompEntry::MtmResetXccy { conv_per_eval }
                }
                CgXvaTradeSpec::Zciis(z) => {
                    let g0 = T::one() / inf_curves[z.inf_idx].discount_factor(z.maturity);
                    let mut delta_v_per_eval = Vec::with_capacity(n_eval);
                    for &t in &eval_times {
                        if t >= z.maturity - time_tol(z.maturity) {
                            delta_v_per_eval.push(T::zero());
                        } else {
                            delta_v_per_eval
                                .push(compute_inf_delta_v(cam, z.inf_idx, t, z.maturity));
                        }
                    }
                    let delta_v_mat = compute_inf_delta_v(cam, z.inf_idx, z.maturity, z.maturity);
                    TradePrecompEntry::Zciis {
                        g0,
                        delta_v_per_eval,
                        delta_v_mat,
                    }
                }
                CgXvaTradeSpec::Cds(c) => {
                    let haz = &extensions.credit_factors[c.cr_idx].hazard_curve;
                    let n_per = c.payment_times.len();
                    let mut s0_start = Vec::with_capacity(n_per);
                    let mut s0_pay = Vec::with_capacity(n_per);
                    let mut dv_s_at_start = Vec::with_capacity(n_per);
                    let mut dv_t_mid_at_mid = Vec::with_capacity(n_per);
                    let mut dv_t_pay_at_pay = Vec::with_capacity(n_per);
                    for j in 0..n_per {
                        let s_j = if j == 0 {
                            c.start_time
                        } else {
                            c.payment_times[j - 1]
                        };
                        let t_j = c.payment_times[j];
                        let m_j = 0.5 * (s_j + t_j);
                        s0_start.push(haz.survival_probability(s_j));
                        s0_pay.push(haz.survival_probability(t_j));
                        dv_s_at_start.push(compute_cr_delta_v(cam, c.cr_idx, s_j, s_j, m_j));
                        dv_t_mid_at_mid.push(compute_cr_delta_v(cam, c.cr_idx, m_j, t_j, m_j));
                        dv_t_pay_at_pay.push(compute_cr_delta_v(cam, c.cr_idx, t_j, t_j, t_j));
                    }
                    let mut dv_s_per_eval = Vec::with_capacity(n_eval);
                    let mut dv_t_mid_per_eval = Vec::with_capacity(n_eval);
                    let mut dv_t_pay_per_eval = Vec::with_capacity(n_eval);
                    for &t in &eval_times {
                        let mut r_s = Vec::with_capacity(n_per);
                        let mut r_tm = Vec::with_capacity(n_per);
                        let mut r_tp = Vec::with_capacity(n_per);
                        for j in 0..n_per {
                            let s_j = if j == 0 {
                                c.start_time
                            } else {
                                c.payment_times[j - 1]
                            };
                            let t_j = c.payment_times[j];
                            let m_j = 0.5 * (s_j + t_j);
                            r_s.push(if t < s_j - time_tol(s_j) {
                                compute_cr_delta_v(cam, c.cr_idx, t, s_j, m_j)
                            } else {
                                dv_s_at_start[j]
                            });
                            r_tm.push(if t < m_j - time_tol(m_j) {
                                compute_cr_delta_v(cam, c.cr_idx, t, t_j, m_j)
                            } else {
                                T::zero()
                            });
                            r_tp.push(if t < t_j - time_tol(t_j) {
                                compute_cr_delta_v(cam, c.cr_idx, t, t_j, t_j)
                            } else {
                                T::zero()
                            });
                        }
                        dv_s_per_eval.push(r_s);
                        dv_t_mid_per_eval.push(r_tm);
                        dv_t_pay_per_eval.push(r_tp);
                    }
                    TradePrecompEntry::Cds {
                        s0_start,
                        s0_pay,
                        dv_s_per_eval,
                        dv_s_at_start,
                        dv_t_mid_per_eval,
                        dv_t_mid_at_mid,
                        dv_t_pay_per_eval,
                        dv_t_pay_at_pay,
                    }
                }
                _ => TradePrecompEntry::None,
            };
            entries.push(entry);
        }
        Ok(Self { entries })
    }
}

// ---------------------------------------------------------------------------
// Unified Prefix `Dual<1>` Vol-Integral Linearizer (Propagator + All 4 Trades)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub(crate) struct LinearizedScalar {
    pub(crate) primal: f64,
    pub(crate) derivs: Vec<(usize, f64)>,
}

impl LinearizedScalar {
    #[inline]
    pub(crate) fn from_primal(primal: f64) -> Self {
        Self {
            primal,
            derivs: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn push_deriv(&mut self, v: usize, dv: f64) {
        if dv != 0.0 {
            self.derivs.push((v, dv));
        }
    }

    pub(crate) fn to_tape_var(&self, vol_deltas: &[TapeVar<f64>]) -> TapeVar<f64> {
        let mut acc = TapeVar::from_f64(self.primal);
        for &(v, dv) in &self.derivs {
            if dv != 0.0 {
                let term = vol_deltas[v] * TapeVar::from_f64(dv);
                acc = if acc.idx == CONST_IDX && self.primal == 0.0 {
                    term
                } else {
                    acc + term
                };
            }
        }
        acc
    }

    pub(crate) fn to_tape_var8(&self, vol_deltas: &[TapeVar8]) -> TapeVar8 {
        let mut acc = TapeVar8::from_f64(self.primal);
        for &(v, dv) in &self.derivs {
            if dv != 0.0 {
                let term = vol_deltas[v] * dv;
                acc = if acc.idx == CONST_IDX && self.primal == 0.0 {
                    term
                } else {
                    acc + term
                };
            }
        }
        acc
    }
}

#[derive(Clone, Debug)]
pub(crate) enum TradeVolJacEntry {
    None,
    FxOption {
        /// `[eval_idx]`: linearized $\sqrt{V_{\mathrm{FX}}(t, T)}$ (only `Some` when $t < T$).
        std_per_eval: Vec<Option<LinearizedScalar>>,
    },
    MtmResetXccy {
        conv_per_eval: Vec<Vec<LinearizedScalar>>,
    },
    Zciis {
        delta_v_per_eval: Vec<LinearizedScalar>,
        delta_v_mat: LinearizedScalar,
    },
    Cds {
        dv_s_per_eval: Vec<Vec<LinearizedScalar>>,
        dv_s_at_start: Vec<LinearizedScalar>,
        dv_t_mid_per_eval: Vec<Vec<LinearizedScalar>>,
        dv_t_mid_at_mid: Vec<LinearizedScalar>,
        dv_t_pay_per_eval: Vec<Vec<LinearizedScalar>>,
        dv_t_pay_at_pay: Vec<LinearizedScalar>,
    },
}

pub(crate) struct PrefixVolJacobiansExt {
    pub(crate) prop: PropagatorVolJacobians,
    pub(crate) trade_jacs: Vec<TradeVolJacEntry>,
}

impl PrefixVolJacobiansExt {
    /// Materializes scalar `TapeVar<f64>` precomputed trade tables ONCE before `set_mark()`.
    pub(crate) fn build_tv_precomp(
        &self,
        trades: &[CgXvaTradeSpec],
        inf_curves_tv: &[ZeroCurve<TapeVar<f64>>],
        cr_hazards_tv: &[CgXvaHazardCurveSpec<TapeVar<f64>>],
        vol_deltas: &[TapeVar<f64>],
    ) -> TradeEvalPrecomp<TapeVar<f64>> {
        let mut entries = Vec::with_capacity(trades.len());
        for (tr, jac) in trades.iter().zip(&self.trade_jacs) {
            let entry = match (tr, jac) {
                (CgXvaTradeSpec::FxOption(_), TradeVolJacEntry::FxOption { std_per_eval }) => {
                    let std_tv = std_per_eval
                        .iter()
                        .map(|opt_s| opt_s.as_ref().map(|ls| ls.to_tape_var(vol_deltas)))
                        .collect();
                    TradePrecompEntry::FxOption {
                        std_per_eval: std_tv,
                    }
                }
                (
                    CgXvaTradeSpec::MtmResetXccy(_),
                    TradeVolJacEntry::MtmResetXccy { conv_per_eval },
                ) => {
                    let conv_tv = conv_per_eval
                        .iter()
                        .map(|row| row.iter().map(|ls| ls.to_tape_var(vol_deltas)).collect())
                        .collect();
                    TradePrecompEntry::MtmResetXccy {
                        conv_per_eval: conv_tv,
                    }
                }
                (
                    CgXvaTradeSpec::Zciis(z),
                    TradeVolJacEntry::Zciis {
                        delta_v_per_eval,
                        delta_v_mat,
                    },
                ) => {
                    let g0 = TapeVar::one() / inf_curves_tv[z.inf_idx].discount_factor(z.maturity);
                    TradePrecompEntry::Zciis {
                        g0,
                        delta_v_per_eval: delta_v_per_eval
                            .iter()
                            .map(|ls| ls.to_tape_var(vol_deltas))
                            .collect(),
                        delta_v_mat: delta_v_mat.to_tape_var(vol_deltas),
                    }
                }
                (
                    CgXvaTradeSpec::Cds(c),
                    TradeVolJacEntry::Cds {
                        dv_s_per_eval,
                        dv_s_at_start,
                        dv_t_mid_per_eval,
                        dv_t_mid_at_mid,
                        dv_t_pay_per_eval,
                        dv_t_pay_at_pay,
                    },
                ) => {
                    let haz = &cr_hazards_tv[c.cr_idx];
                    let n_per = c.payment_times.len();
                    let mut s0_start = Vec::with_capacity(n_per);
                    let mut s0_pay = Vec::with_capacity(n_per);
                    for j in 0..n_per {
                        let s_j = if j == 0 {
                            c.start_time
                        } else {
                            c.payment_times[j - 1]
                        };
                        s0_start.push(haz.survival_probability(s_j));
                        s0_pay.push(haz.survival_probability(c.payment_times[j]));
                    }
                    let map_mat = |mat: &[Vec<LinearizedScalar>]| -> Vec<Vec<TapeVar<f64>>> {
                        mat.iter()
                            .map(|row| row.iter().map(|ls| ls.to_tape_var(vol_deltas)).collect())
                            .collect()
                    };
                    let map_vec = |v: &[LinearizedScalar]| -> Vec<TapeVar<f64>> {
                        v.iter().map(|ls| ls.to_tape_var(vol_deltas)).collect()
                    };
                    TradePrecompEntry::Cds {
                        s0_start,
                        s0_pay,
                        dv_s_per_eval: map_mat(dv_s_per_eval),
                        dv_s_at_start: map_vec(dv_s_at_start),
                        dv_t_mid_per_eval: map_mat(dv_t_mid_per_eval),
                        dv_t_mid_at_mid: map_vec(dv_t_mid_at_mid),
                        dv_t_pay_per_eval: map_mat(dv_t_pay_per_eval),
                        dv_t_pay_at_pay: map_vec(dv_t_pay_at_pay),
                    }
                }
                _ => TradePrecompEntry::None,
            };
            entries.push(entry);
        }
        TradeEvalPrecomp { entries }
    }

    /// Materializes 8-lane SIMD `TapeVar8` precomputed trade tables ONCE before
    /// [`ql_ad::SimdTapeScope::set_mark`].
    pub(crate) fn build_simd_precomp(
        &self,
        trades: &[CgXvaTradeSpec],
        inf_g0_fn: impl Fn(usize, f64) -> TapeVar8,
        cr_surv_fn: impl Fn(usize, f64) -> TapeVar8,
        vol_deltas: &[TapeVar8],
    ) -> TradeEvalPrecomp<TapeVar8> {
        let mut entries = Vec::with_capacity(trades.len());
        for (tr, jac) in trades.iter().zip(&self.trade_jacs) {
            let entry = match (tr, jac) {
                (CgXvaTradeSpec::FxOption(_), TradeVolJacEntry::FxOption { std_per_eval }) => {
                    let std_8 = std_per_eval
                        .iter()
                        .map(|opt_s| opt_s.as_ref().map(|ls| ls.to_tape_var8(vol_deltas)))
                        .collect();
                    TradePrecompEntry::FxOption {
                        std_per_eval: std_8,
                    }
                }
                (
                    CgXvaTradeSpec::MtmResetXccy(_),
                    TradeVolJacEntry::MtmResetXccy { conv_per_eval },
                ) => {
                    let conv_8 = conv_per_eval
                        .iter()
                        .map(|row| row.iter().map(|ls| ls.to_tape_var8(vol_deltas)).collect())
                        .collect();
                    TradePrecompEntry::MtmResetXccy {
                        conv_per_eval: conv_8,
                    }
                }
                (
                    CgXvaTradeSpec::Zciis(z),
                    TradeVolJacEntry::Zciis {
                        delta_v_per_eval,
                        delta_v_mat,
                    },
                ) => TradePrecompEntry::Zciis {
                    g0: inf_g0_fn(z.inf_idx, z.maturity),
                    delta_v_per_eval: delta_v_per_eval
                        .iter()
                        .map(|ls| ls.to_tape_var8(vol_deltas))
                        .collect(),
                    delta_v_mat: delta_v_mat.to_tape_var8(vol_deltas),
                },
                (
                    CgXvaTradeSpec::Cds(c),
                    TradeVolJacEntry::Cds {
                        dv_s_per_eval,
                        dv_s_at_start,
                        dv_t_mid_per_eval,
                        dv_t_mid_at_mid,
                        dv_t_pay_per_eval,
                        dv_t_pay_at_pay,
                    },
                ) => {
                    let n_per = c.payment_times.len();
                    let mut s0_start = Vec::with_capacity(n_per);
                    let mut s0_pay = Vec::with_capacity(n_per);
                    for j in 0..n_per {
                        let s_j = if j == 0 {
                            c.start_time
                        } else {
                            c.payment_times[j - 1]
                        };
                        s0_start.push(cr_surv_fn(c.cr_idx, s_j));
                        s0_pay.push(cr_surv_fn(c.cr_idx, c.payment_times[j]));
                    }
                    let map_mat = |mat: &[Vec<LinearizedScalar>]| -> Vec<Vec<TapeVar8>> {
                        mat.iter()
                            .map(|row| row.iter().map(|ls| ls.to_tape_var8(vol_deltas)).collect())
                            .collect()
                    };
                    let map_vec = |v: &[LinearizedScalar]| -> Vec<TapeVar8> {
                        v.iter().map(|ls| ls.to_tape_var8(vol_deltas)).collect()
                    };
                    TradePrecompEntry::Cds {
                        s0_start,
                        s0_pay,
                        dv_s_per_eval: map_mat(dv_s_per_eval),
                        dv_s_at_start: map_vec(dv_s_at_start),
                        dv_t_mid_per_eval: map_mat(dv_t_mid_per_eval),
                        dv_t_mid_at_mid: map_vec(dv_t_mid_at_mid),
                        dv_t_pay_per_eval: map_mat(dv_t_pay_per_eval),
                        dv_t_pay_at_pay: map_vec(dv_t_pay_at_pay),
                    }
                }
                _ => TradePrecompEntry::None,
            };
            entries.push(entry);
        }
        TradeEvalPrecomp { entries }
    }
}

pub(crate) fn init_trade_vol_jacs(
    cam_f64: &CrossAssetModel<f64>,
    trades: &[CgXvaTradeSpec],
    eval_times: &[f64],
) -> Result<Vec<TradeVolJacEntry>, CamAmcCubeError> {
    let n_eval = eval_times.len();
    let mut trade_jacs = Vec::with_capacity(trades.len());
    for tr in trades {
        let entry = match tr {
            CgXvaTradeSpec::FxOption(opt) => {
                let eng = AnalyticCcLgmFxOptionEngine::from_cam(cam_f64, opt.foreign_ccy_idx - 1)?;
                let mut std_per_eval = Vec::with_capacity(n_eval);
                for &t in eval_times {
                    if t >= opt.expiry - time_tol(opt.expiry) {
                        std_per_eval.push(None);
                    } else {
                        let v0 = eng.forward_implied_variance(t, opt.expiry)?;
                        let s0 = if v0 > 0.0 { v0.sqrt() } else { 0.0 };
                        std_per_eval.push(Some(LinearizedScalar::from_primal(s0)));
                    }
                }
                TradeVolJacEntry::FxOption { std_per_eval }
            }
            CgXvaTradeSpec::MtmResetXccy(x) => {
                let n_per = x.payment_times.len();
                let mut conv_per_eval = Vec::with_capacity(n_eval);
                for &t in eval_times {
                    let mut row = Vec::with_capacity(n_per);
                    for j in 0..n_per {
                        let s_j = if j == 0 {
                            x.start_time
                        } else {
                            x.payment_times[j - 1]
                        };
                        let val = compute_fx_reset_convexity_factor(
                            cam_f64,
                            x.foreign_ccy_idx,
                            t,
                            s_j,
                            x.payment_times[j],
                        );
                        row.push(LinearizedScalar::from_primal(val));
                    }
                    conv_per_eval.push(row);
                }
                TradeVolJacEntry::MtmResetXccy { conv_per_eval }
            }
            CgXvaTradeSpec::Zciis(z) => {
                let mut delta_v_per_eval = Vec::with_capacity(n_eval);
                for &t in eval_times {
                    let dv = if t >= z.maturity - time_tol(z.maturity) {
                        0.0
                    } else {
                        compute_inf_delta_v(cam_f64, z.inf_idx, t, z.maturity)
                    };
                    delta_v_per_eval.push(LinearizedScalar::from_primal(dv));
                }
                let dv_mat = compute_inf_delta_v(cam_f64, z.inf_idx, z.maturity, z.maturity);
                TradeVolJacEntry::Zciis {
                    delta_v_per_eval,
                    delta_v_mat: LinearizedScalar::from_primal(dv_mat),
                }
            }
            CgXvaTradeSpec::Cds(c) => {
                let n_per = c.payment_times.len();
                let mut dv_s_at_start = Vec::with_capacity(n_per);
                let mut dv_t_mid_at_mid = Vec::with_capacity(n_per);
                let mut dv_t_pay_at_pay = Vec::with_capacity(n_per);
                for j in 0..n_per {
                    let s_j = if j == 0 {
                        c.start_time
                    } else {
                        c.payment_times[j - 1]
                    };
                    let t_j = c.payment_times[j];
                    let m_j = 0.5 * (s_j + t_j);
                    dv_s_at_start.push(LinearizedScalar::from_primal(compute_cr_delta_v(
                        cam_f64, c.cr_idx, s_j, s_j, m_j,
                    )));
                    dv_t_mid_at_mid.push(LinearizedScalar::from_primal(compute_cr_delta_v(
                        cam_f64, c.cr_idx, m_j, t_j, m_j,
                    )));
                    dv_t_pay_at_pay.push(LinearizedScalar::from_primal(compute_cr_delta_v(
                        cam_f64, c.cr_idx, t_j, t_j, t_j,
                    )));
                }
                let mut dv_s_per_eval = Vec::with_capacity(n_eval);
                let mut dv_t_mid_per_eval = Vec::with_capacity(n_eval);
                let mut dv_t_pay_per_eval = Vec::with_capacity(n_eval);
                for &t in eval_times {
                    let mut r_s = Vec::with_capacity(n_per);
                    let mut r_tm = Vec::with_capacity(n_per);
                    let mut r_tp = Vec::with_capacity(n_per);
                    for j in 0..n_per {
                        let s_j = if j == 0 {
                            c.start_time
                        } else {
                            c.payment_times[j - 1]
                        };
                        let t_j = c.payment_times[j];
                        let m_j = 0.5 * (s_j + t_j);
                        r_s.push(LinearizedScalar::from_primal(if t < s_j - time_tol(s_j) {
                            compute_cr_delta_v(cam_f64, c.cr_idx, t, s_j, m_j)
                        } else {
                            dv_s_at_start[j].primal
                        }));
                        r_tm.push(LinearizedScalar::from_primal(if t < m_j - time_tol(m_j) {
                            compute_cr_delta_v(cam_f64, c.cr_idx, t, t_j, m_j)
                        } else {
                            0.0
                        }));
                        r_tp.push(LinearizedScalar::from_primal(if t < t_j - time_tol(t_j) {
                            compute_cr_delta_v(cam_f64, c.cr_idx, t, t_j, t_j)
                        } else {
                            0.0
                        }));
                    }
                    dv_s_per_eval.push(r_s);
                    dv_t_mid_per_eval.push(r_tm);
                    dv_t_pay_per_eval.push(r_tp);
                }
                TradeVolJacEntry::Cds {
                    dv_s_per_eval,
                    dv_s_at_start,
                    dv_t_mid_per_eval,
                    dv_t_mid_at_mid,
                    dv_t_pay_per_eval,
                    dv_t_pay_at_pay,
                }
            }
            _ => TradeVolJacEntry::None,
        };
        trade_jacs.push(entry);
    }
    Ok(trade_jacs)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn record_trade_vol_derivs(
    cam_f64: &CrossAssetModel<f64>,
    cam_d: &CrossAssetModel<Dual<1>>,
    layout: &VolParamLayout,
    v: usize,
    is_corr: bool,
    trades: &[CgXvaTradeSpec],
    eval_times: &[f64],
    trade_jacs: &mut [TradeVolJacEntry],
) -> Result<(), CamAmcCubeError> {
    for (tr, jac) in trades.iter().zip(trade_jacs.iter_mut()) {
        match (tr, jac) {
            (CgXvaTradeSpec::FxOption(opt), TradeVolJacEntry::FxOption { std_per_eval }) => {
                let f_ccy = opt.foreign_ccy_idx;
                let fx_idx = f_ccy - 1;
                if is_corr
                    || layout.vol_belongs_to_ir(v, 0)
                    || layout.vol_belongs_to_ir(v, f_ccy)
                    || layout.vol_belongs_to_fx(v, fx_idx)
                {
                    let eng_d = AnalyticCcLgmFxOptionEngine::from_cam(cam_d, fx_idx)?;
                    for (ei, &t) in eval_times.iter().enumerate() {
                        if let Some(ls) = std_per_eval[ei].as_mut() {
                            if ls.primal > 0.0 {
                                let var_d = eng_d.forward_implied_variance(t, opt.expiry)?;
                                ls.push_deriv(v, 0.5 * var_d.d[0] / ls.primal);
                            } else if !is_corr && layout.vol_belongs_to_fx(v, fx_idx) {
                                let dt = (opt.expiry - t).max(0.0);
                                ls.push_deriv(v, dt.sqrt());
                            }
                        }
                    }
                }
            }
            (CgXvaTradeSpec::MtmResetXccy(x), TradeVolJacEntry::MtmResetXccy { conv_per_eval }) => {
                let f_ccy = x.foreign_ccy_idx;
                let fx_idx = f_ccy - 1;
                if is_corr
                    || layout.vol_belongs_to_ir(v, 0)
                    || layout.vol_belongs_to_ir(v, f_ccy)
                    || layout.vol_belongs_to_fx(v, fx_idx)
                {
                    let n_per = x.payment_times.len();
                    for (ei, &t) in eval_times.iter().enumerate() {
                        for j in 0..n_per {
                            let s_j = if j == 0 {
                                x.start_time
                            } else {
                                x.payment_times[j - 1]
                            };
                            if s_j > t + time_tol(t) {
                                let c_d = compute_fx_reset_convexity_factor(
                                    cam_d,
                                    f_ccy,
                                    t,
                                    s_j,
                                    x.payment_times[j],
                                );
                                conv_per_eval[ei][j].push_deriv(v, c_d.d[0]);
                            }
                        }
                    }
                }
            }
            (
                CgXvaTradeSpec::Zciis(z),
                TradeVolJacEntry::Zciis {
                    delta_v_per_eval,
                    delta_v_mat,
                },
            ) => {
                let ccy = cam_f64.inf[z.inf_idx].currency_idx();
                let active = is_corr
                    || layout.vol_belongs_to_ir(v, 0)
                    || layout.vol_belongs_to_ir(v, ccy)
                    || (ccy > 0 && layout.vol_belongs_to_fx(v, ccy - 1))
                    || layout.vol_belongs_to_inf(v, z.inf_idx);
                if active {
                    for (ei, &t) in eval_times.iter().enumerate() {
                        if t > 1e-15 && t < z.maturity - time_tol(z.maturity) {
                            let dv_d = compute_inf_delta_v(cam_d, z.inf_idx, t, z.maturity);
                            delta_v_per_eval[ei].push_deriv(v, dv_d.d[0]);
                        }
                    }
                    let dv_m = compute_inf_delta_v(cam_d, z.inf_idx, z.maturity, z.maturity);
                    delta_v_mat.push_deriv(v, dv_m.d[0]);
                }
            }
            (
                CgXvaTradeSpec::Cds(c),
                TradeVolJacEntry::Cds {
                    dv_s_per_eval,
                    dv_s_at_start,
                    dv_t_mid_per_eval,
                    dv_t_mid_at_mid,
                    dv_t_pay_per_eval,
                    dv_t_pay_at_pay,
                },
            ) => {
                let ccy = c.ccy_idx;
                let active = is_corr
                    || layout.vol_belongs_to_ir(v, 0)
                    || layout.vol_belongs_to_ir(v, ccy)
                    || (ccy > 0 && layout.vol_belongs_to_fx(v, ccy - 1))
                    || layout.vol_belongs_to_cr(v, c.cr_idx);
                if active {
                    let n_per = c.payment_times.len();
                    for j in 0..n_per {
                        let s_j = if j == 0 {
                            c.start_time
                        } else {
                            c.payment_times[j - 1]
                        };
                        let t_j = c.payment_times[j];
                        let m_j = 0.5 * (s_j + t_j);
                        let ds = compute_cr_delta_v(cam_d, c.cr_idx, s_j, s_j, m_j).d[0];
                        dv_s_at_start[j].push_deriv(v, ds);
                        let dm = compute_cr_delta_v(cam_d, c.cr_idx, m_j, t_j, m_j).d[0];
                        dv_t_mid_at_mid[j].push_deriv(v, dm);
                        let dp = compute_cr_delta_v(cam_d, c.cr_idx, t_j, t_j, t_j).d[0];
                        dv_t_pay_at_pay[j].push_deriv(v, dp);
                    }
                    for (ei, &t) in eval_times.iter().enumerate() {
                        for j in 0..n_per {
                            let s_j = if j == 0 {
                                c.start_time
                            } else {
                                c.payment_times[j - 1]
                            };
                            let t_j = c.payment_times[j];
                            let m_j = 0.5 * (s_j + t_j);
                            if t < s_j - time_tol(s_j) && t > 1e-15 {
                                let ds = compute_cr_delta_v(cam_d, c.cr_idx, t, s_j, m_j).d[0];
                                dv_s_per_eval[ei][j].push_deriv(v, ds);
                            }
                            if t > 1e-15 && t < m_j - time_tol(m_j) {
                                let dm = compute_cr_delta_v(cam_d, c.cr_idx, t, t_j, m_j).d[0];
                                dv_t_mid_per_eval[ei][j].push_deriv(v, dm);
                            }
                            if t > 1e-15 && t < t_j - time_tol(t_j) {
                                let dp = compute_cr_delta_v(cam_d, c.cr_idx, t, t_j, t_j).d[0];
                                dv_t_pay_per_eval[ei][j].push_deriv(v, dp);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

pub(crate) fn lift_market_dual<const N: usize>(
    market: &CgXvaMarketInputs<f64>,
) -> CgXvaMarketInputs<Dual<N>> {
    let lv = |v: &[f64]| v.iter().map(|&x| Dual::<N>::from_value(x)).collect();
    CgXvaMarketInputs {
        reference_date: market.reference_date,
        zero_curves: market
            .zero_curves
            .iter()
            .map(|c| CgXvaZeroCurveSpec {
                ccy: c.ccy.clone(),
                pillar_times: c.pillar_times.clone(),
                zero_rates: lv(&c.zero_rates),
            })
            .collect(),
        ir_reversions: market.ir_reversions.clone(),
        ir_vols: market.ir_vols.clone(),
        fx_spots: lv(&market.fx_spots),
        fx_vols: market.fx_vols.clone(),
        correlation: market.correlation.clone(),
        cpty_hazard: CgXvaHazardCurveSpec {
            pillar_times: market.cpty_hazard.pillar_times.clone(),
            hazard_rates: lv(&market.cpty_hazard.hazard_rates),
        },
        own_hazard: CgXvaHazardCurveSpec {
            pillar_times: market.own_hazard.pillar_times.clone(),
            hazard_rates: lv(&market.own_hazard.hazard_rates),
        },
        lgd_counterparty: Dual::from_value(market.lgd_counterparty),
        lgd_own: Dual::from_value(market.lgd_own),
        funding_borrow_spread: Dual::from_value(market.funding_borrow_spread),
        funding_lend_spread: Dual::from_value(market.funding_lend_spread),
        im_funding_spread: Dual::from_value(market.im_funding_spread),
        csa_threshold: market.csa_threshold.map(Dual::from_value),
    }
}

pub(crate) fn lift_ext_dual<const N: usize>(
    extensions: &CgXvaMarketExtensions<f64>,
) -> CgXvaMarketExtensions<Dual<N>> {
    let lv = |v: &[f64]| v.iter().map(|&x| Dual::<N>::from_value(x)).collect();
    CgXvaMarketExtensions {
        ir_lgm_grids: extensions.ir_lgm_grids.clone(),
        inflation_factors: extensions
            .inflation_factors
            .iter()
            .map(|inf| CgXvaInflationFactorSpec {
                ccy_idx: inf.ccy_idx,
                base_cpi: inf.base_cpi,
                reversion: inf.reversion,
                vol: inf.vol,
                zero_curve: CgXvaZeroCurveSpec {
                    ccy: inf.zero_curve.ccy.clone(),
                    pillar_times: inf.zero_curve.pillar_times.clone(),
                    zero_rates: lv(&inf.zero_curve.zero_rates),
                },
            })
            .collect(),
        credit_factors: extensions
            .credit_factors
            .iter()
            .map(|cr| CgXvaCreditFactorSpec {
                ccy_idx: cr.ccy_idx,
                reversion: cr.reversion,
                vol: cr.vol,
                hazard_curve: CgXvaHazardCurveSpec {
                    pillar_times: cr.hazard_curve.pillar_times.clone(),
                    hazard_rates: lv(&cr.hazard_curve.hazard_rates),
                },
            })
            .collect(),
        full_correlation: extensions.full_correlation.clone(),
        swaption_vega_par_specs: extensions.swaption_vega_par_specs.clone(),
    }
}

/// Computes exact `Dual<1>` prefix Jacobians of both [`CrossAssetStepPropagator`] (`drift` and
/// `diffusion_sqrt` across `state_dim = (2C - 1) + 2*N_inf + 2*N_cr`) and all vol-dependent
/// trade integrals (`FxOption` $V_{\mathrm{FX}}$, `MtmResetXccy` $\exp(\gamma_j)$, `Zciis`
/// $\Delta V_I$, `Cds` $\Delta V_{\mathrm{cr}}$) in one unified loop over `0..layout.total_vols`.
pub(crate) fn compute_prefix_vol_jacobians_ext(
    market: &CgXvaMarketInputs<f64>,
    extensions: &CgXvaMarketExtensions<f64>,
    layout: &VolParamLayout,
    cam_f64: &CrossAssetModel<f64>,
    trades: &[CgXvaTradeSpec],
    sim_grid: &[f64],
    exposure_times: &[f64],
) -> Result<PrefixVolJacobiansExt, CamAmcCubeError> {
    compute_prefix_vol_corr_jacobians_ext(
        market,
        extensions,
        layout,
        cam_f64,
        trades,
        sim_grid,
        exposure_times,
        &[],
        true,
        |_, _| {},
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_prefix_vol_corr_jacobians_ext(
    market: &CgXvaMarketInputs<f64>,
    extensions: &CgXvaMarketExtensions<f64>,
    layout: &VolParamLayout,
    cam_f64: &CrossAssetModel<f64>,
    trades: &[CgXvaTradeSpec],
    sim_grid: &[f64],
    exposure_times: &[f64],
    corr_pairs: &[(usize, usize)],
    build_prop: bool,
    mut on_cam: impl FnMut(usize, &CrossAssetModel<Dual<1>>),
) -> Result<PrefixVolJacobiansExt, CamAmcCubeError> {
    let n_vol = layout.total_vols;
    let n_tot = n_vol + corr_pairs.len();
    let n_steps = sim_grid.len().saturating_sub(1);
    let state_dim = cam_f64.state_dim();
    let mut eval_times = Vec::with_capacity(exposure_times.len() + 1);
    eval_times.push(0.0);
    eval_times.extend_from_slice(exposure_times);

    let mut d_drift = if build_prop && n_steps > 0 {
        vec![vec![0.0; n_tot * state_dim]; n_steps]
    } else {
        Vec::new()
    };
    let mut d_l = if build_prop && n_steps > 0 {
        vec![vec![0.0; n_tot * state_dim * state_dim]; n_steps]
    } else {
        Vec::new()
    };

    let mut trade_jacs = init_trade_vol_jacs(cam_f64, trades, &eval_times)?;
    let has_vol_trades = trades.iter().any(|t| {
        matches!(
            t,
            CgXvaTradeSpec::FxOption(_)
                | CgXvaTradeSpec::MtmResetXccy(_)
                | CgXvaTradeSpec::Zciis(_)
                | CgXvaTradeSpec::Cds(_)
        )
    });
    if !build_prop && !has_vol_trades {
        return Ok(PrefixVolJacobiansExt {
            prop: PropagatorVolJacobians {
                n_vol: 0,
                d_drift,
                d_l,
            },
            trade_jacs,
        });
    }

    let corr_f64 = extensions.resolved_correlation(market)?;
    let market_d = lift_market_dual::<1>(market);
    let ext_d = lift_ext_dual::<1>(extensions);
    let mut flat_vols_d: Vec<Dual<1>> = layout
        .primal_values
        .iter()
        .map(|&v| Dual::<1>::from_value(v))
        .collect();
    let mut corr_d: Vec<Vec<Dual<1>>> = corr_f64
        .iter()
        .map(|row| row.iter().map(|&v| Dual::<1>::from_value(v)).collect())
        .collect();

    for pi in 0..n_tot {
        let is_corr = pi >= n_vol;
        if !is_corr {
            flat_vols_d[pi] = Dual::<1>::variable(layout.primal_values[pi], 0);
        } else {
            let (i, j) = corr_pairs[pi - n_vol];
            let v = Dual::<1>::variable(corr_f64[i][j], 0);
            (corr_d[i][j], corr_d[j][i]) = (v, v);
        }
        let (curves_d, _, cam_d) = if corr_pairs.is_empty() {
            build_curves_and_cam_ext_with_flat_vols(&market_d, &ext_d, layout, &flat_vols_d)?
        } else {
            build_curves_and_cam_ext_with_flat_vols_and_corr(
                &market_d,
                &ext_d,
                layout,
                &flat_vols_d,
                corr_d.clone(),
            )?
        };
        if build_prop {
            if n_steps > 0 {
                let refs_d: Vec<&dyn YieldTermStructure<Dual<1>>> = curves_d
                    .iter()
                    .map(|c| c as &dyn YieldTermStructure<Dual<1>>)
                    .collect();
                let prop_d = CrossAssetStepPropagator::new(&cam_d, &refs_d, sim_grid)?;
                for (k, step) in prop_d.steps().iter().enumerate() {
                    for r in 0..state_dim {
                        d_drift[k][pi * state_dim + r] = step.drift[r].d[0];
                        for c in 0..step.active_rank {
                            let idx = r * state_dim + c;
                            d_l[k][pi * state_dim * state_dim + idx] =
                                step.diffusion_sqrt[idx].d[0];
                        }
                    }
                }
            }
            on_cam(pi, &cam_d);
        }
        if has_vol_trades {
            record_trade_vol_derivs(
                cam_f64,
                &cam_d,
                layout,
                pi,
                is_corr,
                trades,
                &eval_times,
                &mut trade_jacs,
            )?;
        }
        if !is_corr {
            flat_vols_d[pi] = Dual::<1>::from_value(layout.primal_values[pi]);
        } else {
            let (i, j) = corr_pairs[pi - n_vol];
            let v = Dual::<1>::from_value(corr_f64[i][j]);
            (corr_d[i][j], corr_d[j][i]) = (v, v);
        }
    }

    Ok(PrefixVolJacobiansExt {
        prop: PropagatorVolJacobians {
            n_vol: if build_prop { n_tot } else { 0 },
            d_drift,
            d_l,
        },
        trade_jacs,
    })
}

// ---------------------------------------------------------------------------
// Generic <T: Real> Pricing & Interval Cashflows for FxOption, MtmResetXccy, Zciis, Cds
// ---------------------------------------------------------------------------

/// Cancellation-free scalar local jet `(price, delta, interval, vega)` for discounted Black76
/// in `(F = s_df, K = k_dd, s = std)` when `0 <= s <= 1e-4` (matching `ql_vol::small_near_option`).
/// Satisfies exact put-call parity `call - put == F - K` in value and every first derivative.
pub(crate) fn black76_small_std_jet_f64(
    f: f64,
    k: f64,
    s: f64,
    is_call: bool,
) -> (f64, f64, f64, f64) {
    let dk = f - k;
    let inv_sqrt_tau = 1.0 / std::f64::consts::TAU.sqrt();
    if s <= 0.0 {
        if dk.abs() <= 1e-14 * k.max(f).max(1.0) {
            let delta = if is_call { 0.5 } else { -0.5 };
            let mid = 0.5 * (f + k);
            return (0.0, delta, 0.0, mid * inv_sqrt_tau);
        }
        return if dk > 0.0 {
            if is_call {
                (dk, 1.0, 0.0, 0.0)
            } else {
                (0.0, 0.0, 0.0, 0.0)
            }
        } else if is_call {
            (0.0, 0.0, 0.0, 0.0)
        } else {
            (-dk, -1.0, 0.0, 0.0)
        };
    }
    let r = dk / k;
    if r == 0.0 {
        let s2 = s * s;
        let poly = 1.0 + s2 * (s2 / 640.0 - 1.0 / 24.0);
        let dpoly = 1.0 + s2 * (5.0 * s2 / 640.0 - 3.0 / 24.0);
        let mid = 0.5 * (f + k);
        let price = mid * s * poly * inv_sqrt_tau;
        let vega = mid * dpoly * inv_sqrt_tau;
        let interval = s * poly * inv_sqrt_tau;
        let delta = if is_call { 0.5 } else { -0.5 };
        return (price, delta, interval, vega);
    }
    let log = r.ln_1p();
    let u = if r.abs() < f64::MIN_POSITIVE && (k * s).is_normal() {
        dk / (k * s)
    } else if r.abs() < f64::MIN_POSITIVE {
        (dk / s) / k
    } else {
        log / s
    };
    if u.abs() > 96.0 {
        return if dk > 0.0 {
            if is_call {
                (dk, 1.0, 0.0, 0.0)
            } else {
                (0.0, 0.0, 0.0, 0.0)
            }
        } else if is_call {
            (0.0, 0.0, 0.0, 0.0)
        } else {
            (-dk, -1.0, 0.0, 0.0)
        };
    }
    let (d1, d2) = (u + 0.5 * s, u - 0.5 * s);
    let phi_u = (-0.5 * u * u).exp() * inv_sqrt_tau;
    let phi_d1 = (-0.5 * d1 * d1).exp() * inv_sqrt_tau;
    let vega = f * phi_d1;
    let (l2, s2) = (log * log, s * s);
    let correction = 1.0 + (l2 - s2) / 24.0 + (l2 * l2 - 6.0 * s2 * l2 + 3.0 * s2 * s2) / 1920.0;
    let interval = (phi_u * s) * correction;
    let delta = if is_call {
        d1.norm_cdf()
    } else {
        -(-d1).norm_cdf()
    };
    let price = if u.abs() < 12.0 {
        if is_call {
            dk.mul_add(d2.norm_cdf(), (f * s * phi_u) * correction)
        } else {
            (-dk).mul_add((-d1).norm_cdf(), (k * s * phi_u) * correction)
        }
    } else {
        let inv = 1.0 / (u * u);
        let mut term = inv;
        let mut j_sum = term;
        for n in 1..48 {
            term *= -(2 * n + 1) as f64 * inv;
            j_sum += term;
            if term.abs() <= f64::EPSILON * j_sum.abs() {
                break;
            }
        }
        let time_value = (f * s * phi_u) * j_sum.max(0.0);
        let intrinsic = if is_call { dk.max(0.0) } else { (-dk).max(0.0) };
        intrinsic + time_value
    };
    (price, delta, interval, vega)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_fx_option_at<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    opt: &CamFxOption<f64>,
    std_opt: Option<T>,
    t_m: f64,
    state: &[T],
) -> T {
    if t_m >= opt.expiry - time_tol(opt.expiry) {
        return T::zero();
    }
    let z0 = state[cam.ir_state_idx(0)];
    let zf = state[cam.ir_state_idx(opt.foreign_ccy_idx)];
    let s_fx = fx_spot_for_ccy(cam, state, opt.foreign_ccy_idx);
    let d_dom = cam.ir[0].discount_bond(&curves[0], t_m, opt.expiry, z0);
    let d_for = cam.ir[opt.foreign_ccy_idx].discount_bond(
        &curves[opt.foreign_ccy_idx],
        t_m,
        opt.expiry,
        zf,
    );
    let s_df = s_fx * d_for;
    let k_dd = d_dom * T::from_f64(opt.strike);

    let unit_pv = if let Some(std) = std_opt {
        if std.val() <= 1e-4 {
            let (f0, k0, s0) = (s_df.val(), k_dd.val(), std.val());
            let (price, delta, interval, vega) = black76_small_std_jet_f64(f0, k0, s0, opt.is_call);
            let d = s_df - k_dd;
            let dk = f0 - k0;
            T::from_f64(price)
                + (d - T::from_f64(dk)) * T::from_f64(delta)
                + (k_dd - T::from_f64(k0)) * T::from_f64(interval)
                + (std - T::from_f64(s0)) * T::from_f64(vega)
        } else {
            let log_m = (s_df / k_dd).ln();
            let d1 = log_m / std + std * T::from_f64(0.5);
            let d2 = d1 - std;
            if opt.is_call {
                s_df * d1.norm_cdf() - k_dd * d2.norm_cdf()
            } else {
                k_dd * (-d2).norm_cdf() - s_df * (-d1).norm_cdf()
            }
        }
    } else {
        let diff = s_df - k_dd;
        if opt.is_call {
            if diff.val() >= 0.0 { diff } else { T::zero() }
        } else if diff.val() >= 0.0 {
            T::zero()
        } else {
            -diff
        }
    };
    let signed_notional = if opt.is_long {
        opt.foreign_notional
    } else {
        -opt.foreign_notional
    };
    unit_pv * T::from_f64(signed_notional)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_fx_option_cashflows_in_interval<T: Real>(
    cam: &CrossAssetModel<T>,
    opt: &CamFxOption<f64>,
    t_lo: f64,
    t_hi: f64,
    sim_grid: &[f64],
    states: &[T],
    state_stride: usize,
    numeraires: &[T],
    num_stride: usize,
    n0_hi: T,
) -> T {
    if !time_in_interval(opt.expiry, t_lo, t_hi) {
        return T::zero();
    }
    let Some(pk) = nearest_time_index(sim_grid, opt.expiry) else {
        return T::zero();
    };
    let dim = cam.state_dim();
    let state_tp = &states[pk * state_stride..pk * state_stride + dim];
    let s_fx = fx_spot_for_ccy(cam, state_tp, opt.foreign_ccy_idx);
    let diff = s_fx - T::from_f64(opt.strike);
    let payoff = if opt.is_call {
        if diff.val() >= 0.0 { diff } else { T::zero() }
    } else if diff.val() >= 0.0 {
        T::zero()
    } else {
        -diff
    };
    let signed_notional = if opt.is_long {
        opt.foreign_notional
    } else {
        -opt.foreign_notional
    };
    let cf_dom = payoff * T::from_f64(signed_notional);
    if opt.expiry < t_hi - time_tol(t_hi) {
        cf_dom * (n0_hi / numeraires[pk * num_stride])
    } else {
        cf_dom
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_mtm_reset_xccy_at<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    xccy: &CamFxResetSwap<f64>,
    convexity_factors: &[T],
    t_m: f64,
    state: &[T],
    mut state_at_time: impl FnMut(usize, f64) -> Option<T>,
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

    // Foreign constant-notional leg PV converted to domestic currency.
    let for_pv = crate::cg_xva_sensi::eval_xccy_leg_pv(
        cam,
        curves,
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
        |ts| state_at_time(cam.ir_state_idx(f_ccy), ts),
    );
    let for_dom_pv = s_fx * for_pv;

    // Domestic FX-resetting leg PV in domestic currency (matching cam_amc_cube::eval_fx_reset_swap_at).
    let ir0 = &cam.ir[0];
    let irf = &cam.ir[f_ccy];
    let c0 = &curves[0];
    let cf = &curves[f_ccy];
    let nf = T::from_f64(xccy.foreign_notional);

    let Some(first_idx) = xccy
        .payment_times
        .iter()
        .position(|&tp| tp > t_m + time_tol(tp))
    else {
        return T::zero();
    };

    let mut dom_pv = T::zero();
    if xccy.exchange_initial_notional && t_m < xccy.start_time - time_tol(xccy.start_time) {
        dom_pv -= nf * s_fx * irf.discount_bond(cf, t_m, xccy.start_time, zf);
    }

    let z0_idx = cam.ir_state_idx(0);
    let fx_idx = cam.fx_state_idx(f_ccy - 1);
    for j in first_idx..n_periods {
        let s_j = if j == 0 {
            xccy.start_time
        } else {
            xccy.payment_times[j - 1]
        };
        let t_j = xccy.payment_times[j];
        let tau_j = T::from_f64(xccy.accruals[j]);

        if s_j <= t_m + time_tol(t_m) {
            let z0_s = state_at_time(z0_idx, s_j).unwrap_or(z0);
            let fx_s = state_at_time(fx_idx, s_j).map_or(s_fx, |x| x.exp());
            let p0_now_tj = ir0.discount_bond(c0, t_m, t_j, z0);
            let coupon_plus_ret = match xccy.domestic_leg {
                XccyLegKind::Fixed { rate } => {
                    let principal_ret = if xccy.exchange_final_notional {
                        T::one()
                    } else {
                        T::zero()
                    };
                    (T::from_f64(rate) * tau_j + principal_ret) * p0_now_tj
                }
                XccyLegKind::Floating { spread } => {
                    let p0_s_tj = ir0.discount_bond(c0, s_j, t_j, z0_s);
                    let extra = if xccy.exchange_final_notional {
                        T::zero()
                    } else {
                        -T::one()
                    };
                    (T::one() / p0_s_tj + T::from_f64(spread) * tau_j + extra) * p0_now_tj
                }
            };
            dom_pv += nf * fx_s * coupon_plus_ret;
        } else {
            let pf_sj = irf.discount_bond(cf, t_m, s_j, zf);
            let p0_sj = ir0.discount_bond(c0, t_m, s_j, z0);
            let p0_tj = ir0.discount_bond(c0, t_m, t_j, z0);
            let a_j = s_fx * pf_sj * (p0_tj / p0_sj) * convexity_factors[j];

            match xccy.domestic_leg {
                XccyLegKind::Fixed { rate } => {
                    let mult = if xccy.exchange_final_notional {
                        1.0 + rate * xccy.accruals[j]
                    } else {
                        rate * xccy.accruals[j]
                    };
                    dom_pv += nf * T::from_f64(mult) * a_j;
                }
                XccyLegKind::Floating { spread } => {
                    dom_pv += nf * s_fx * pf_sj;
                    let a_mult = if xccy.exchange_final_notional {
                        spread * xccy.accruals[j]
                    } else {
                        spread * xccy.accruals[j] - 1.0
                    };
                    if a_mult != 0.0 {
                        dom_pv += nf * T::from_f64(a_mult) * a_j;
                    }
                }
            }
        }

        if xccy.exchange_final_notional && j + 1 < n_periods {
            dom_pv -= nf * s_fx * irf.discount_bond(cf, t_m, t_j, zf);
        }
    }

    let diff = for_dom_pv - dom_pv;
    if xccy.receive_foreign_leg {
        diff
    } else {
        -diff
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_mtm_reset_xccy_cashflows_in_interval<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    xccy: &CamFxResetSwap<f64>,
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
    let f_ccy = xccy.foreign_ccy_idx;
    let for_cf = crate::cg_xva_sensi::eval_xccy_leg_cashflows_in_interval(
        cam,
        curves,
        f_ccy,
        xccy.foreign_notional,
        xccy.start_time,
        &xccy.payment_times,
        &xccy.accruals,
        xccy.foreign_leg,
        xccy.exchange_initial_notional,
        xccy.exchange_final_notional,
        t_lo,
        t_hi,
        sim_grid,
        states,
        state_stride,
        numeraires,
        num_stride,
        n0_hi,
    );

    let ir0 = &cam.ir[0];
    let c0 = &curves[0];
    let nf = T::from_f64(xccy.foreign_notional);
    let z0_idx = cam.ir_state_idx(0);
    let n_periods = xccy.payment_times.len();
    let mut dom_cf = T::zero();

    if xccy.exchange_initial_notional
        && time_in_interval(xccy.start_time, t_lo, t_hi)
        && let Some(pk) = nearest_time_index(sim_grid, xccy.start_time)
    {
        let st_tp = &states[pk * state_stride..pk * state_stride + dim];
        let cf = -nf * fx_spot_for_ccy(cam, st_tp, f_ccy);
        if xccy.start_time < t_hi - time_tol(t_hi) {
            dom_cf += cf * (n0_hi / numeraires[pk * num_stride]);
        } else {
            dom_cf += cf;
        }
    }

    for (j, (&tp, &tau)) in xccy.payment_times.iter().zip(&xccy.accruals).enumerate() {
        if !time_in_interval(tp, t_lo, t_hi) {
            continue;
        }
        let Some(pk) = nearest_time_index(sim_grid, tp) else {
            continue;
        };
        let st_tp = &states[pk * state_stride..pk * state_stride + dim];
        let s_j = if j == 0 {
            xccy.start_time
        } else {
            xccy.payment_times[j - 1]
        };
        let (z0_s, fx_s) = if let Some(rk) = nearest_time_index(sim_grid, s_j) {
            let st_r = &states[rk * state_stride..rk * state_stride + dim];
            (st_r[z0_idx], fx_spot_for_ccy(cam, st_r, f_ccy))
        } else {
            (st_tp[z0_idx], fx_spot_for_ccy(cam, st_tp, f_ccy))
        };
        let coupon_plus_ret = match xccy.domestic_leg {
            XccyLegKind::Fixed { rate } => {
                let principal = if xccy.exchange_final_notional {
                    1.0
                } else {
                    0.0
                };
                T::from_f64(rate * tau + principal)
            }
            XccyLegKind::Floating { spread } => {
                let p0_s_tp = ir0.discount_bond(c0, s_j, tp, z0_s);
                let extra = if xccy.exchange_final_notional {
                    0.0
                } else {
                    -1.0
                };
                T::one() / p0_s_tp + T::from_f64(spread * tau + extra)
            }
        };
        let mut cf_j = nf * fx_s * coupon_plus_ret;
        if xccy.exchange_final_notional && j + 1 < n_periods {
            cf_j -= nf * fx_spot_for_ccy(cam, st_tp, f_ccy);
        }
        if tp < t_hi - time_tol(t_hi) {
            dom_cf += cf_j * (n0_hi / numeraires[pk * num_stride]);
        } else {
            dom_cf += cf_j;
        }
    }

    let diff = for_cf - dom_cf;
    if xccy.receive_foreign_leg {
        diff
    } else {
        -diff
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_zciis_at_cg<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    zciis: &CamZeroCouponInflationSwap<f64>,
    g0: T,
    delta_v: T,
    t_m: f64,
    state: &[T],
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

    let nom_bond = cam.ir[ccy].discount_bond(&curves[ccy], t_m, zciis.maturity, z_c);
    let h_inf_t = inf_comp.h(zciis.maturity);
    let cpi_bond = g0 * (h_inf_t * z_inf - y_inf + delta_v).exp() * nom_bond;
    let fixed_factor = ((1.0 + zciis.fixed_rate).ln() * zciis.fixed_term_years).exp();
    let fixed_pv = T::from_f64(fixed_factor) * nom_bond;
    let ccy_pv = T::from_f64(zciis.notional)
        * if zciis.receive_inflation {
            cpi_bond - fixed_pv
        } else {
            fixed_pv - cpi_bond
        };
    ccy_pv * fx_spot_for_ccy(cam, state, ccy)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_zciis_cashflows_in_interval<T: Real>(
    cam: &CrossAssetModel<T>,
    zciis: &CamZeroCouponInflationSwap<f64>,
    g0: T,
    delta_v_mat: T,
    t_lo: f64,
    t_hi: f64,
    sim_grid: &[f64],
    states: &[T],
    state_stride: usize,
    numeraires: &[T],
    num_stride: usize,
    n0_hi: T,
) -> T {
    if !time_in_interval(zciis.maturity, t_lo, t_hi) {
        return T::zero();
    }
    let Some(pk) = nearest_time_index(sim_grid, zciis.maturity) else {
        return T::zero();
    };
    let dim = cam.state_dim();
    let st_tp = &states[pk * state_stride..pk * state_stride + dim];
    let inf_comp = &cam.inf[zciis.inf_idx];
    let ccy = inf_comp.currency_idx();
    let (z_inf_idx, y_inf_idx) = cam.inf_state_indices(zciis.inf_idx);
    let index_ratio =
        g0 * (inf_comp.h(zciis.maturity) * st_tp[z_inf_idx] - st_tp[y_inf_idx] + delta_v_mat).exp();
    let fixed_factor = T::from_f64(((1.0 + zciis.fixed_rate).ln() * zciis.fixed_term_years).exp());
    let cf_ccy = T::from_f64(zciis.notional)
        * if zciis.receive_inflation {
            index_ratio - fixed_factor
        } else {
            fixed_factor - index_ratio
        };
    let cf_dom = cf_ccy * fx_spot_for_ccy(cam, st_tp, ccy);
    if zciis.maturity < t_hi - time_tol(t_hi) {
        cf_dom * (n0_hi / numeraires[pk * num_stride])
    } else {
        cf_dom
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_cds_at_cg<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    cds: &CamSingleNameCds<f64>,
    s0_start: &[T],
    s0_pay: &[T],
    dv_s: &[T],
    dv_s_at_start: &[T],
    dv_t_mid: &[T],
    dv_t_pay: &[T],
    t_m: f64,
    state: &[T],
    mut state_at_time: impl FnMut(usize, f64) -> Option<T>,
) -> T {
    let Some(&t_last) = cds.payment_times.last() else {
        return T::zero();
    };
    if t_m >= t_last - time_tol(t_last) {
        return T::zero();
    }
    let ccy = cds.ccy_idx;
    let cr_comp = &cam.cr[cds.cr_idx];
    let (z_cr_idx, y_cr_idx) = cam.cr_state_indices(cds.cr_idx);
    let z_cr = state[z_cr_idx];
    let y_cr = state[y_cr_idx];
    let z_c = state[cam.ir_state_idx(ccy)];
    let ir_c = &cam.ir[ccy];
    let curve_c = &curves[ccy];
    let lgd = 1.0 - cds.recovery_rate;

    let mut raw_ccy_pv = T::zero();
    for (j, (&t_j, &tau_j)) in cds.payment_times.iter().zip(&cds.accruals).enumerate() {
        if t_m >= t_j - time_tol(t_j) {
            continue;
        }
        let s_j = if j == 0 {
            cds.start_time
        } else {
            cds.payment_times[j - 1]
        };
        let m_j = 0.5 * (s_j + t_j);
        let h_tj = cr_comp.h(t_j);

        // Surviving coupon at T_j.
        let q_pay = s0_pay[j] * (-h_tj * z_cr + y_cr + dv_t_pay[j]).exp();
        let p_pay = ir_c.discount_bond(curve_c, t_m, t_j, z_c);
        raw_ccy_pv -= T::from_f64(cds.spread * tau_j) * q_pay * p_pay;

        // Protection minus accrued-on-default settling at midpoint m_j.
        if t_m < m_j - time_tol(m_j) {
            let h_sj = cr_comp.h(s_j);
            let q_start = if s_j <= t_m + time_tol(t_m) {
                let z_s = state_at_time(z_cr_idx, s_j).unwrap_or(z_cr);
                let y_s = state_at_time(y_cr_idx, s_j).unwrap_or(y_cr);
                s0_start[j] * (-h_sj * z_s + y_s + dv_s_at_start[j]).exp()
            } else {
                s0_start[j] * (-h_sj * z_cr + y_cr + dv_s[j]).exp()
            };
            let q_end_mid = s0_pay[j] * (-h_tj * z_cr + y_cr + dv_t_mid[j]).exp();
            let p_mid = ir_c.discount_bond(curve_c, t_m, m_j, z_c);
            let net_def_coeff = lgd - 0.5 * cds.spread * tau_j;
            raw_ccy_pv += T::from_f64(net_def_coeff) * (q_start - q_end_mid) * p_mid;
        }
    }

    let signed_notional = if cds.buy_protection {
        cds.notional
    } else {
        -cds.notional
    };
    raw_ccy_pv * T::from_f64(signed_notional) * fx_spot_for_ccy(cam, state, ccy)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_cds_cashflows_in_interval<T: Real>(
    cam: &CrossAssetModel<T>,
    cds: &CamSingleNameCds<f64>,
    s0_start: &[T],
    s0_pay: &[T],
    dv_s_at_start: &[T],
    dv_t_mid_at_mid: &[T],
    dv_t_pay_at_pay: &[T],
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
    let ccy = cds.ccy_idx;
    let cr_comp = &cam.cr[cds.cr_idx];
    let (z_cr_idx, y_cr_idx) = cam.cr_state_indices(cds.cr_idx);
    let lgd = 1.0 - cds.recovery_rate;
    let signed_notional = T::from_f64(if cds.buy_protection {
        cds.notional
    } else {
        -cds.notional
    });
    let mut total = T::zero();

    for (j, (&t_j, &tau_j)) in cds.payment_times.iter().zip(&cds.accruals).enumerate() {
        let s_j = if j == 0 {
            cds.start_time
        } else {
            cds.payment_times[j - 1]
        };
        let m_j = 0.5 * (s_j + t_j);
        let h_sj = cr_comp.h(s_j);
        let h_tj = cr_comp.h(t_j);

        // Cox-projected default settlement (protection minus accrued-on-default) at midpoint m_j.
        if time_in_interval(m_j, t_lo, t_hi)
            && let Some(pk_mid) = nearest_time_index(sim_grid, m_j)
        {
            let st_mid = &states[pk_mid * state_stride..pk_mid * state_stride + dim];
            let (z_s, y_s) = if let Some(rk) = nearest_time_index(sim_grid, s_j) {
                let st_s = &states[rk * state_stride..rk * state_stride + dim];
                (st_s[z_cr_idx], st_s[y_cr_idx])
            } else {
                (st_mid[z_cr_idx], st_mid[y_cr_idx])
            };
            let q_start = s0_start[j] * (-h_sj * z_s + y_s + dv_s_at_start[j]).exp();
            let q_end_mid = s0_pay[j]
                * (-h_tj * st_mid[z_cr_idx] + st_mid[y_cr_idx] + dv_t_mid_at_mid[j]).exp();
            let net_def_coeff = T::from_f64(lgd - 0.5 * cds.spread * tau_j);
            let cf_dom = signed_notional
                * net_def_coeff
                * (q_start - q_end_mid)
                * fx_spot_for_ccy(cam, st_mid, ccy);
            if m_j < t_hi - time_tol(t_hi) {
                total += cf_dom * (n0_hi / numeraires[pk_mid * num_stride]);
            } else {
                total += cf_dom;
            }
        }

        // Surviving coupon at payment date T_j.
        if time_in_interval(t_j, t_lo, t_hi)
            && let Some(pk_pay) = nearest_time_index(sim_grid, t_j)
        {
            let st_pay = &states[pk_pay * state_stride..pk_pay * state_stride + dim];
            let q_pay = s0_pay[j]
                * (-h_tj * st_pay[z_cr_idx] + st_pay[y_cr_idx] + dv_t_pay_at_pay[j]).exp();
            let cf_dom = -signed_notional
                * T::from_f64(cds.spread * tau_j)
                * q_pay
                * fx_spot_for_ccy(cam, st_pay, ccy);
            if t_j < t_hi - time_tol(t_hi) {
                total += cf_dom * (n0_hi / numeraires[pk_pay * num_stride]);
            } else {
                total += cf_dom;
            }
        }
    }
    total
}

// ---------------------------------------------------------------------------
// Scalar Tape Input Registration & Extended Gradient Extraction
// ---------------------------------------------------------------------------

pub(crate) struct ExtendedTapeInputHandles {
    pub(crate) base: crate::cg_xva_sensi::TapeInputHandles,
    pub(crate) ir_lgm_alphas: Vec<Vec<TapeVar<f64>>>,
    pub(crate) inf_zero_rates: Vec<Vec<TapeVar<f64>>>,
    pub(crate) inf_vols: Vec<TapeVar<f64>>,
    pub(crate) cr_hazard_rates: Vec<Vec<TapeVar<f64>>>,
    pub(crate) cr_vols: Vec<TapeVar<f64>>,
}

impl ExtendedTapeInputHandles {
    pub(crate) fn flat_vol_vars(&self) -> Vec<TapeVar<f64>> {
        let mut out = Vec::new();
        for (c, alphas) in self.ir_lgm_alphas.iter().enumerate() {
            if alphas.is_empty() {
                out.push(self.base.ir_vols[c]);
            } else {
                out.extend_from_slice(alphas);
            }
        }
        out.extend_from_slice(&self.base.fx_vols);
        out.extend_from_slice(&self.inf_vols);
        out.extend_from_slice(&self.cr_vols);
        out
    }

    pub(crate) fn flat_vol_deltas(&self, layout: &VolParamLayout) -> Vec<TapeVar<f64>> {
        self.flat_vol_vars()
            .into_iter()
            .zip(&layout.primal_values)
            .map(|(v, &p)| v - TapeVar::from_f64(p))
            .collect()
    }
}

pub(crate) fn register_extended_tape_inputs(
    market: &CgXvaMarketInputs<f64>,
    extensions: &CgXvaMarketExtensions<f64>,
) -> ExtendedTapeInputHandles {
    TapeScope::with_active(|tape| {
        let zero_rates: Vec<Vec<TapeVar<f64>>> = market
            .zero_curves
            .iter()
            .map(|c| c.zero_rates.iter().map(|&r| tape.input(r)).collect())
            .collect();
        let fx_spots: Vec<TapeVar<f64>> = market.fx_spots.iter().map(|&s| tape.input(s)).collect();
        let mut ir_vols = Vec::with_capacity(market.ir_vols.len());
        let mut ir_lgm_alphas = Vec::with_capacity(market.zero_curves.len());
        for (c, &v) in market.ir_vols.iter().enumerate() {
            if let Some(grid) = extensions.ir_lgm_grid(c) {
                ir_vols.push(TapeVar::from_f64(v));
                ir_lgm_alphas.push(grid.alphas.iter().map(|&a| tape.input(a)).collect());
            } else {
                ir_vols.push(tape.input(v));
                ir_lgm_alphas.push(Vec::new());
            }
        }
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

        let inf_zero_rates: Vec<Vec<TapeVar<f64>>> = extensions
            .inflation_factors
            .iter()
            .map(|inf| {
                inf.zero_curve
                    .zero_rates
                    .iter()
                    .map(|&r| tape.input(r))
                    .collect()
            })
            .collect();
        let inf_vols: Vec<TapeVar<f64>> = extensions
            .inflation_factors
            .iter()
            .map(|inf| tape.input(inf.vol))
            .collect();
        let cr_hazard_rates: Vec<Vec<TapeVar<f64>>> = extensions
            .credit_factors
            .iter()
            .map(|cr| {
                cr.hazard_curve
                    .hazard_rates
                    .iter()
                    .map(|&h| tape.input(h))
                    .collect()
            })
            .collect();
        let cr_vols: Vec<TapeVar<f64>> = extensions
            .credit_factors
            .iter()
            .map(|cr| tape.input(cr.vol))
            .collect();

        ExtendedTapeInputHandles {
            base: crate::cg_xva_sensi::TapeInputHandles {
                zero_rates,
                fx_spots,
                ir_vols,
                fx_vols,
                cpty_hazard_rates,
                own_hazard_rates,
                funding_borrow_spread,
                funding_lend_spread,
                im_funding_spread,
            },
            ir_lgm_alphas,
            inf_zero_rates,
            inf_vols,
            cr_hazard_rates,
            cr_vols,
        }
    })
}

pub(crate) fn build_tv_extensions(
    extensions: &CgXvaMarketExtensions<f64>,
    handles: &ExtendedTapeInputHandles,
) -> CgXvaMarketExtensions<TapeVar<f64>> {
    let inflation_factors = extensions
        .inflation_factors
        .iter()
        .zip(&handles.inf_zero_rates)
        .map(|(inf, vars)| CgXvaInflationFactorSpec {
            ccy_idx: inf.ccy_idx,
            base_cpi: inf.base_cpi,
            reversion: inf.reversion,
            vol: inf.vol,
            zero_curve: CgXvaZeroCurveSpec {
                ccy: inf.zero_curve.ccy.clone(),
                pillar_times: inf.zero_curve.pillar_times.clone(),
                zero_rates: vars.clone(),
            },
        })
        .collect();
    let credit_factors = extensions
        .credit_factors
        .iter()
        .zip(&handles.cr_hazard_rates)
        .map(|(cr, vars)| CgXvaCreditFactorSpec {
            ccy_idx: cr.ccy_idx,
            reversion: cr.reversion,
            vol: cr.vol,
            hazard_curve: CgXvaHazardCurveSpec {
                pillar_times: cr.hazard_curve.pillar_times.clone(),
                hazard_rates: vars.clone(),
            },
        })
        .collect();
    CgXvaMarketExtensions {
        ir_lgm_grids: extensions.ir_lgm_grids.clone(),
        inflation_factors,
        credit_factors,
        full_correlation: extensions.full_correlation.clone(),
        swaption_vega_par_specs: extensions.swaption_vega_par_specs.clone(),
    }
}

pub(crate) fn extract_extended_gradient_bundle_from_adjoints(
    adjoints: &[f64],
    handles: &ExtendedTapeInputHandles,
) -> Result<CgXvaExtendedGradientBundle, CamAmcCubeError> {
    let grad = |v: TapeVar<f64>| -> f64 {
        if v.idx == CONST_IDX {
            0.0
        } else {
            adjoints.get(v.idx as usize).copied().unwrap_or(0.0)
        }
    };
    let mut base =
        crate::cg_xva_sensi::extract_gradient_bundle_from_adjoints(adjoints, &handles.base)?;
    let mut d_ir_lgm_alphas = Vec::with_capacity(handles.ir_lgm_alphas.len());
    for (c, alphas) in handles.ir_lgm_alphas.iter().enumerate() {
        if alphas.is_empty() {
            d_ir_lgm_alphas.push(Vec::new());
        } else {
            let row: Vec<f64> = alphas.iter().map(|&v| grad(v)).collect();
            base.d_ir_vols[c] = row.iter().sum();
            d_ir_lgm_alphas.push(row);
        }
    }
    let d_inf_zero_rates: Vec<Vec<f64>> = handles
        .inf_zero_rates
        .iter()
        .map(|row| row.iter().map(|&v| grad(v)).collect())
        .collect();
    let d_inf_vols: Vec<f64> = handles.inf_vols.iter().map(|&v| grad(v)).collect();
    let d_cr_hazard_rates: Vec<Vec<f64>> = handles
        .cr_hazard_rates
        .iter()
        .map(|row| row.iter().map(|&v| grad(v)).collect())
        .collect();
    let d_cr_vols: Vec<f64> = handles.cr_vols.iter().map(|&v| grad(v)).collect();

    let all_finite = base.d_ir_vols.iter().all(|x| x.is_finite())
        && d_ir_lgm_alphas.iter().flatten().all(|x| x.is_finite())
        && d_inf_zero_rates.iter().flatten().all(|x| x.is_finite())
        && d_inf_vols.iter().all(|x| x.is_finite())
        && d_cr_hazard_rates.iter().flatten().all(|x| x.is_finite())
        && d_cr_vols.iter().all(|x| x.is_finite());
    if !all_finite {
        return Err(CamAmcCubeError::NonFiniteValue(
            "non-finite extended AAD gradient in CG XVA sensitivity sweep".into(),
        ));
    }

    Ok(CgXvaExtendedGradientBundle {
        base,
        d_ir_lgm_alphas,
        d_inf_zero_rates,
        d_inf_vols,
        d_cr_hazard_rates,
        d_cr_vols,
    })
}
