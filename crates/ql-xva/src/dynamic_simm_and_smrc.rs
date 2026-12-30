//! Pathwise Dynamic ISDA SIMM (`v2.6`/`v2.7`/`v2.8`) Initial Margin, SIMM-MVA
//! integration, and deterministic SA-CCR / SA-CVA CRIF generation.
//!
//! All numerical routines are generic over `T: Real` for seamless forward (`Dual`)
//! and reverse (`TapeVar` / `ArenaTape`) automatic differentiation, and every
//! fallible entry point wraps execution in `ql_ad::TapeScope::rollback_on_err`.

use crate::crif_simm::{
    CrifRecord, CrifRiskType, CrifSimmError, CrifSimmSideReport, SimmProductClass, SimmSide,
    SimmVersion, canonical_bucket, canonical_tenor, checked_fx_map, iso_code, normalized_simm_code,
    parse_fx_pair, try_evaluate_crif_simm_side,
};
use crate::sa_cva::{
    SaCvaComponent, SaCvaFactor, SaCvaQuality, SaCvaRiskClass, SaCvaRiskType, SaCvaSpec,
    SaCvaTenor, SaCvaUnit,
};
use crate::simm::margin_cash_product;
use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use ql_math::sample_moments::OrderedRiskSum;
use std::borrow::Cow;
use std::collections::BTreeMap;
use thiserror::Error;

/// Errors returned by pathwise Dynamic SIMM and SA-CCR / SA-CVA CRIF generation.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum DynamicSimmCrifError {
    #[error(transparent)]
    CrifSimm(#[from] CrifSimmError),
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("invalid currency code: '{0}'")]
    InvalidCurrency(String),
    #[error("missing FX conversion rate to '{calc_ccy}' for '{ccy}'")]
    MissingFxRate { ccy: String, calc_ccy: String },
    #[error("invalid FX rate for '{ccy}': must be finite and strictly positive")]
    InvalidFxRate { ccy: String },
    #[error("non-finite value in {0}")]
    NonFiniteInput(String),
    #[error("invalid sensitivity sign or magnitude in {0}")]
    InvalidSign(String),
}

type Res<T> = Result<T, DynamicSimmCrifError>;

const SA_CVA_LIQUID_IR_CCYS: [&str; 7] = ["USD", "EUR", "GBP", "AUD", "CAD", "SEK", "JPY"];

fn validate_iso_ccy(ccy: &str) -> Res<String> {
    iso_code(ccy).ok_or_else(|| DynamicSimmCrifError::InvalidCurrency(ccy.into()))
}

fn normalize_simm_ccy(ccy: &str) -> Res<String> {
    normalized_simm_code(ccy).ok_or_else(|| DynamicSimmCrifError::InvalidCurrency(ccy.into()))
}

fn parse_and_normalize_fx_pair(pair: &str) -> Res<(String, String)> {
    parse_fx_pair(pair).map_err(|e| DynamicSimmCrifError::InvalidInput(e.to_string()))
}

fn validate_fx_map<T: Real>(fx_map: &BTreeMap<String, T>) -> Res<Cow<'_, BTreeMap<String, T>>> {
    checked_fx_map(
        fx_map,
        DynamicSimmCrifError::InvalidCurrency,
        |ccy| DynamicSimmCrifError::InvalidFxRate { ccy },
        DynamicSimmCrifError::InvalidInput,
    )
}

fn lookup_fx<T: Real>(ccy: &str, calc_ccy: &str, fx_map: &BTreeMap<String, T>) -> Res<T> {
    let code = validate_iso_ccy(ccy)?;
    if code == calc_ccy {
        return Ok(T::one());
    }
    if let Some(&rate) = fx_map.get(&code) {
        return Ok(rate);
    }
    let norm = normalize_simm_ccy(&code)?;
    if norm == calc_ccy {
        return Ok(T::one());
    }
    fx_map
        .get(&norm)
        .copied()
        .ok_or_else(|| DynamicSimmCrifError::MissingFxRate {
            ccy: code,
            calc_ccy: calc_ccy.to_string(),
        })
}

fn validate_tenor(rt: CrifRiskType, raw: &str) -> Res<String> {
    canonical_tenor(rt, raw).map_err(|e| DynamicSimmCrifError::InvalidInput(e.to_string()))
}

fn validate_bucket(rt: CrifRiskType, raw: &str) -> Res<String> {
    canonical_bucket(rt, raw).map_err(|e| DynamicSimmCrifError::InvalidInput(e.to_string()))
}

// A path average can fit even when its sum or a sum of active slopes
// does not. Retain the normal reduction for ordinary charges.
fn path_mean<T: Real>(row: &[T]) -> T {
    if row.len() == 1 {
        return row[0];
    }
    let n = row.len() as f64;
    let limit = f64::MAX / n;
    if row.iter().all(|x| x.val().abs() < limit) {
        let mut sum = OrderedRiskSum::default();
        for &x in row {
            sum.add(x);
        }
        let mean = sum.value() * (1. / n);
        if mean.all_lanes_finite() {
            return mean;
        }
    }
    let weight = ScaledJetCoeff::from_f64(1.) / n;
    let terms: Vec<_> = row.iter().map(|&x| (weight, [x])).collect();
    T::sum_products(&terms)
}

fn empirical_quantile_real<T: Real>(vals: &[T], alpha: f64, ord: &mut [usize]) -> T {
    let n = vals.len();
    if n == 1 {
        return vals[0];
    }
    let pos = (alpha * (n - 1) as f64).clamp(0.0, (n - 1) as f64);
    let lo = pos.floor() as usize;
    let w = pos - lo as f64;
    // Break ties by path index so equal primal IMs retain their original AD lanes.
    let cmp = |&a: &usize, &b: &usize| vals[a].val().total_cmp(&vals[b].val()).then(a.cmp(&b));
    let (_, &mut left, upper) = ord.select_nth_unstable_by(lo, cmp);
    let right = upper.iter().copied().min_by(cmp).unwrap_or(left);
    vals[left] * T::from_f64(1.0 - w) + vals[right] * T::from_f64(w)
}

fn max_slice_real<T: Real>(vals: &[T]) -> T {
    let mut best_idx = 0usize;
    for i in 1..vals.len() {
        if vals[i].val() > vals[best_idx].val() {
            best_idx = i;
        }
    }
    vals[best_idx]
}

// ===========================================================================
// 1. Pathwise Dynamic ISDA SIMM & SIMM-MVA Calculator
// ===========================================================================

/// Quadrature scheme for the SIMM-MVA time integral.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SimmMvaQuadrature {
    /// Trapezoidal rule: $\sum_k \frac{1}{2}(I_{k-1} + I_k)\Delta t_k$.
    #[default]
    Trapezoidal,
    /// Left-endpoint piecewise-constant rule: $\sum_k I_{k-1}\Delta t_k$.
    LeftEndpoint,
    /// Right-endpoint piecewise-constant rule: $\sum_k I_k\Delta t_k$.
    RightEndpoint,
}

/// Netted IR curve delta sensitivity entry on a simulation node `(t_k, omega)`.
#[derive(Clone, Debug, PartialEq)]
pub struct PathwiseIrDelta<T: Real = f64> {
    pub currency: String,
    pub tenor: String,
    pub sub_curve: String,
    pub bucket: String,
    pub amount_ccy: String,
    pub amount: T,
}

impl<T: Real> PathwiseIrDelta<T> {
    pub fn new(
        currency: impl Into<String>,
        tenor: impl Into<String>,
        sub_curve: impl Into<String>,
        amount_ccy: impl Into<String>,
        amount: T,
    ) -> Self {
        Self {
            currency: currency.into(),
            tenor: tenor.into(),
            sub_curve: sub_curve.into(),
            bucket: String::new(),
            amount_ccy: amount_ccy.into(),
            amount,
        }
    }
}

/// Netted IR vega sensitivity entry on a simulation node `(t_k, omega)`.
#[derive(Clone, Debug, PartialEq)]
pub struct PathwiseIrVega<T: Real = f64> {
    pub currency: String,
    pub tenor: String,
    pub amount_ccy: String,
    pub amount: T,
}

impl<T: Real> PathwiseIrVega<T> {
    pub fn new(
        currency: impl Into<String>,
        tenor: impl Into<String>,
        amount_ccy: impl Into<String>,
        amount: T,
    ) -> Self {
        Self {
            currency: currency.into(),
            tenor: tenor.into(),
            amount_ccy: amount_ccy.into(),
            amount,
        }
    }
}

/// Netted FX delta sensitivity entry on a simulation node `(t_k, omega)`.
#[derive(Clone, Debug, PartialEq)]
pub struct PathwiseFxDelta<T: Real = f64> {
    pub currency: String,
    pub amount_ccy: String,
    pub amount: T,
}

impl<T: Real> PathwiseFxDelta<T> {
    pub fn new(currency: impl Into<String>, amount_ccy: impl Into<String>, amount: T) -> Self {
        Self {
            currency: currency.into(),
            amount_ccy: amount_ccy.into(),
            amount,
        }
    }
}

/// Netted FX vega sensitivity entry on a simulation node `(t_k, omega)`.
#[derive(Clone, Debug, PartialEq)]
pub struct PathwiseFxVega<T: Real = f64> {
    pub currency_pair: String,
    pub tenor: String,
    pub amount_ccy: String,
    pub amount: T,
}

impl<T: Real> PathwiseFxVega<T> {
    pub fn new(
        currency_pair: impl Into<String>,
        tenor: impl Into<String>,
        amount_ccy: impl Into<String>,
        amount: T,
    ) -> Self {
        Self {
            currency_pair: currency_pair.into(),
            tenor: tenor.into(),
            amount_ccy: amount_ccy.into(),
            amount,
        }
    }
}

/// Netted Equity delta sensitivity entry on a simulation node `(t_k, omega)`.
#[derive(Clone, Debug, PartialEq)]
pub struct PathwiseEquityDelta<T: Real = f64> {
    pub qualifier: String,
    pub bucket: String,
    pub amount_ccy: String,
    pub amount: T,
}

impl<T: Real> PathwiseEquityDelta<T> {
    pub fn new(
        qualifier: impl Into<String>,
        bucket: impl Into<String>,
        amount_ccy: impl Into<String>,
        amount: T,
    ) -> Self {
        Self {
            qualifier: qualifier.into(),
            bucket: bucket.into(),
            amount_ccy: amount_ccy.into(),
            amount,
        }
    }
}

/// Netted Equity vega sensitivity entry on a simulation node `(t_k, omega)`.
#[derive(Clone, Debug, PartialEq)]
pub struct PathwiseEquityVega<T: Real = f64> {
    pub qualifier: String,
    pub bucket: String,
    pub tenor: String,
    pub amount_ccy: String,
    pub amount: T,
}

impl<T: Real> PathwiseEquityVega<T> {
    pub fn new(
        qualifier: impl Into<String>,
        bucket: impl Into<String>,
        tenor: impl Into<String>,
        amount_ccy: impl Into<String>,
        amount: T,
    ) -> Self {
        Self {
            qualifier: qualifier.into(),
            bucket: bucket.into(),
            tenor: tenor.into(),
            amount_ccy: amount_ccy.into(),
            amount,
        }
    }
}

/// Netted Credit Qualifying (CreditQ) delta sensitivity entry on a simulation node `(t_k, omega)`.
#[derive(Clone, Debug, PartialEq)]
pub struct PathwiseCreditQDelta<T: Real = f64> {
    pub qualifier: String,
    pub bucket: String,
    pub tenor: String,
    pub sub_curve: String,
    pub amount_ccy: String,
    pub amount: T,
}

impl<T: Real> PathwiseCreditQDelta<T> {
    pub fn new(
        qualifier: impl Into<String>,
        bucket: impl Into<String>,
        tenor: impl Into<String>,
        sub_curve: impl Into<String>,
        amount_ccy: impl Into<String>,
        amount: T,
    ) -> Self {
        Self {
            qualifier: qualifier.into(),
            bucket: bucket.into(),
            tenor: tenor.into(),
            sub_curve: sub_curve.into(),
            amount_ccy: amount_ccy.into(),
            amount,
        }
    }
}

/// Pathwise netted sensitivities at one simulation horizon `t_k` and Monte Carlo path `omega`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PathwiseSensitivitySlice<T: Real = f64> {
    pub ir_deltas: Vec<PathwiseIrDelta<T>>,
    pub ir_vegas: Vec<PathwiseIrVega<T>>,
    pub fx_deltas: Vec<PathwiseFxDelta<T>>,
    pub fx_vegas: Vec<PathwiseFxVega<T>>,
    pub equity_deltas: Vec<PathwiseEquityDelta<T>>,
    pub equity_vegas: Vec<PathwiseEquityVega<T>>,
    pub credit_q_deltas: Vec<PathwiseCreditQDelta<T>>,
    /// Optional additional CRIF rows (e.g. Commodity, CreditNonQ, BaseCorr, or SIMM Add-Ons).
    pub extra_crif_records: Vec<CrifRecord<T>>,
    /// Optional pathwise FX overrides (`ccy -> calc_ccy`). When empty, uses the calculator's base FX map.
    pub fx_to_calc_ccy: BTreeMap<String, T>,
}

impl<T: Real> PathwiseSensitivitySlice<T> {
    /// Converts this netted sensitivity slice into deterministic [`CrifRecord`] rows.
    pub fn to_crif_records(&self, trade_id: &str) -> Vec<CrifRecord<T>> {
        let cap = self.ir_deltas.len()
            + self.ir_vegas.len()
            + self.fx_deltas.len()
            + self.fx_vegas.len()
            + self.equity_deltas.len()
            + self.equity_vegas.len()
            + self.credit_q_deltas.len()
            + self.extra_crif_records.len();
        let mut out = Vec::with_capacity(cap);

        for e in &self.ir_deltas {
            out.push(CrifRecord::new(
                trade_id,
                SimmProductClass::RatesFx,
                CrifRiskType::IRCurve,
                &e.currency,
                &e.bucket,
                &e.tenor,
                &e.sub_curve,
                &e.amount_ccy,
                e.amount,
            ));
        }
        for e in &self.ir_vegas {
            out.push(CrifRecord::new(
                trade_id,
                SimmProductClass::RatesFx,
                CrifRiskType::IRVol,
                &e.currency,
                "",
                &e.tenor,
                "",
                &e.amount_ccy,
                e.amount,
            ));
        }
        for e in &self.fx_deltas {
            out.push(CrifRecord::new(
                trade_id,
                SimmProductClass::RatesFx,
                CrifRiskType::FX,
                &e.currency,
                "",
                "",
                "",
                &e.amount_ccy,
                e.amount,
            ));
        }
        for e in &self.fx_vegas {
            out.push(CrifRecord::new(
                trade_id,
                SimmProductClass::RatesFx,
                CrifRiskType::FXVol,
                &e.currency_pair,
                "",
                &e.tenor,
                "",
                &e.amount_ccy,
                e.amount,
            ));
        }
        for e in &self.equity_deltas {
            out.push(CrifRecord::new(
                trade_id,
                SimmProductClass::Equity,
                CrifRiskType::Equity,
                &e.qualifier,
                &e.bucket,
                "",
                "",
                &e.amount_ccy,
                e.amount,
            ));
        }
        for e in &self.equity_vegas {
            out.push(CrifRecord::new(
                trade_id,
                SimmProductClass::Equity,
                CrifRiskType::EquityVol,
                &e.qualifier,
                &e.bucket,
                &e.tenor,
                "",
                &e.amount_ccy,
                e.amount,
            ));
        }
        for e in &self.credit_q_deltas {
            out.push(CrifRecord::new(
                trade_id,
                SimmProductClass::Credit,
                CrifRiskType::CreditQ,
                &e.qualifier,
                &e.bucket,
                &e.tenor,
                &e.sub_curve,
                &e.amount_ccy,
                e.amount,
            ));
        }
        out.extend(self.extra_crif_records.iter().cloned());
        out
    }
}

/// Configuration for [`PathwiseDynamicSimmCalculator`].
#[derive(Clone, Debug, PartialEq)]
pub struct PathwiseDynamicSimmConfig<T: Real = f64> {
    /// Historical 10-day calibration. Defaults to 2.8+2512.
    pub version: SimmVersion,
    pub side: SimmSide,
    pub calc_ccy: String,
    /// Empirical quantile for peak IM profile (default `0.99`).
    pub quantile: f64,
    /// Quadrature rule for SIMM-MVA integration (default `Trapezoidal`).
    pub quadrature: SimmMvaQuadrature,
    /// Optional actual $t_0$ IM anchor $IM_{0,\text{actual}}$ for multiplicative DIM scaling.
    pub anchor_im_t0: Option<T>,
    /// Positive smooth denominator guard $\epsilon > 0$ when $IM_{0,\text{model}} \approx 0$ (default `1e-12`).
    pub anchor_zero_guard: f64,
    /// When `true`, raw CRIF records passed to `try_evaluate_from_crif_paths` already carry
    /// the configured `side` sign convention (e.g. `Post`-negated records from
    /// [`SaCcrSaCvaCrifGenerator`]), so curvature is evaluated without flipping sign a second time.
    pub crif_already_side_signed: bool,
}

impl<T: Real> Default for PathwiseDynamicSimmConfig<T> {
    fn default() -> Self {
        Self {
            version: SimmVersion::V2_8,
            side: SimmSide::Call,
            calc_ccy: "USD".to_string(),
            quantile: 0.99,
            quadrature: SimmMvaQuadrature::Trapezoidal,
            anchor_im_t0: None,
            anchor_zero_guard: 1e-12,
            crif_already_side_signed: false,
        }
    }
}

/// Output report from [`PathwiseDynamicSimmCalculator`].
#[derive(Clone, Debug, PartialEq)]
pub struct PathwiseDynamicSimmReport<T: Real = f64> {
    pub version: SimmVersion,
    pub side: SimmSide,
    pub calc_ccy: String,
    pub times: Vec<f64>,
    pub n_paths: usize,
    /// Scaled pathwise initial margin matrix `im_paths[time_idx][path_idx]`.
    pub im_paths: Vec<Vec<T>>,
    /// Unscaled $t_0$ model initial margin $\overline{IM}_{\text{raw}}(t_0)$.
    pub unscaled_im_t0: T,
    /// Applied $t_0$ anchor scaling factor (`1` when unanchored or guarded at zero $t_0$ model IM).
    pub anchor_scale: T,
    /// Expected DIM profile $\overline{IM}(t_k) = \frac{1}{P}\sum_\omega IM_{\text{scaled}}(t_k, \omega)$.
    pub expected_im: Vec<T>,
    /// Empirical quantile IM profile (e.g. 99% peak IM at each $t_k$).
    pub quantile_im: Vec<T>,
    /// Maximum expected DIM across all horizons.
    pub peak_expected_im: T,
    /// Maximum quantile IM across all horizons.
    pub peak_quantile_im: T,
    /// MVA integrand $I_k = s_f(t_k) P(0, t_k) Q_B(t_k) \overline{IM}(t_k)$ at each horizon.
    pub mva_integrand: Vec<T>,
    /// Per-interval MVA contributions (length `times.len() - 1`).
    pub mva_step_contributions: Vec<T>,
    /// Integrated Margin Valuation Adjustment (MVA).
    pub mva: T,
    /// Full single-date `crif_simm` breakdown for the unscaled `(t_0, path 0)` slice.
    pub t0_unscaled_simm_report: CrifSimmSideReport<T>,
}

/// Pathwise ISDA SIMM (`v2.6`/`v2.7`/`v2.8`) Dynamic Initial Margin & MVA engine.
#[derive(Clone, Debug)]
pub struct PathwiseDynamicSimmCalculator<T: Real = f64> {
    config: PathwiseDynamicSimmConfig<T>,
    base_fx_to_calc_ccy: BTreeMap<String, T>,
}

impl<T: Real> PathwiseDynamicSimmCalculator<T> {
    /// Constructs and validates a pathwise dynamic SIMM calculator.
    pub fn try_new(
        mut config: PathwiseDynamicSimmConfig<T>,
        base_fx_to_calc_ccy: BTreeMap<String, T>,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            config.calc_ccy = normalize_simm_ccy(&config.calc_ccy)?;
            if !config.quantile.is_finite() || !(0.0 < config.quantile && config.quantile < 1.0) {
                return Err(DynamicSimmCrifError::InvalidConfig(
                    "quantile must be finite and lie strictly in (0, 1)".to_string(),
                ));
            }
            if !config.anchor_zero_guard.is_finite() || config.anchor_zero_guard <= 0.0 {
                return Err(DynamicSimmCrifError::InvalidConfig(
                    "anchor_zero_guard must be finite and strictly positive".to_string(),
                ));
            }
            if let Some(im0) = config.anchor_im_t0 {
                if !im0.all_lanes_finite() {
                    return Err(DynamicSimmCrifError::NonFiniteInput(
                        "anchor_im_t0".to_string(),
                    ));
                }
                if im0.val() < 0.0 {
                    return Err(DynamicSimmCrifError::InvalidConfig(
                        "anchor_im_t0 must be non-negative".to_string(),
                    ));
                }
            }
            let normalized_fx = match validate_fx_map(&base_fx_to_calc_ccy)? {
                Cow::Borrowed(_) => base_fx_to_calc_ccy,
                Cow::Owned(rates) => rates,
            };
            Ok(Self {
                config,
                base_fx_to_calc_ccy: normalized_fx,
            })
        })
    }

    pub fn config(&self) -> &PathwiseDynamicSimmConfig<T> {
        &self.config
    }

    pub fn base_fx_to_calc_ccy(&self) -> &BTreeMap<String, T> {
        &self.base_fx_to_calc_ccy
    }

    /// Evaluates single-date ISDA SIMM directly through `crif_simm` for one sensitivity slice.
    pub fn try_evaluate_single_date(
        &self,
        slice: &PathwiseSensitivitySlice<T>,
    ) -> Res<CrifSimmSideReport<T>> {
        TapeScope::rollback_on_err(|| {
            let records = slice.to_crif_records("NETTING_SET");
            self.eval_crif_with_fx(&records, &slice.fx_to_calc_ccy, self.config.side)
        })
    }

    fn eval_crif_with_fx(
        &self,
        records: &[CrifRecord<T>],
        fx_override: &BTreeMap<String, T>,
        eval_side: SimmSide,
    ) -> Res<CrifSimmSideReport<T>> {
        let fx_owned;
        let fx_map = if fx_override.is_empty() {
            &self.base_fx_to_calc_ccy
        } else {
            fx_owned = self.merged_fx(fx_override)?;
            &fx_owned
        };
        let mut rep = try_evaluate_crif_simm_side(
            records,
            self.config.version,
            eval_side,
            &self.config.calc_ccy,
            fx_map,
        )?;
        rep.side = self.config.side;
        Ok(rep)
    }

    /// Evaluates pathwise ISDA SIMM across simulation horizons `times` and Monte Carlo paths
    /// from structured [`PathwiseSensitivitySlice`] grids.
    pub fn try_evaluate(
        &self,
        times: &[f64],
        sensitivity_paths: &[Vec<PathwiseSensitivitySlice<T>>],
        funding_spreads: &[T],
        discount_factors: &[T],
        survival_probabilities: &[T],
    ) -> Res<PathwiseDynamicSimmReport<T>> {
        self.evaluate_paths(
            times,
            sensitivity_paths,
            None,
            [funding_spreads, discount_factors, survival_probabilities],
            |slice, _| {
                let records = slice.to_crif_records("NETTING_SET");
                self.eval_crif_with_fx(&records, &slice.fx_to_calc_ccy, self.config.side)
            },
        )
    }

    /// Evaluates one legal netting set from pre-built pathwise `CrifRecord<T>` slices.
    /// Use [`Self::try_evaluate_from_generated_crif_paths`] to retain multiple netting sets.
    ///
    /// When `self.config.crif_already_side_signed` is `true`, records are assumed to already
    /// incorporate `self.config.side`'s sign convention (e.g. `Post`-negated CRIF tables), so
    /// curvature is evaluated without applying a second sign flip while reporting `self.config.side`.
    pub fn try_evaluate_from_crif_paths(
        &self,
        times: &[f64],
        crif_paths: &[Vec<Vec<CrifRecord<T>>>],
        path_fx_overrides: Option<&[Vec<BTreeMap<String, T>>]>,
        funding_spreads: &[T],
        discount_factors: &[T],
        survival_probabilities: &[T],
    ) -> Res<PathwiseDynamicSimmReport<T>> {
        let eval_side = if self.config.crif_already_side_signed {
            SimmSide::Call
        } else {
            self.config.side
        };
        self.evaluate_paths(
            times,
            crif_paths,
            path_fx_overrides,
            [funding_spreads, discount_factors, survival_probabilities],
            |records, fx| self.eval_crif_with_fx(records, fx, eval_side),
        )
    }

    /// Evaluates pathwise ISDA SIMM directly from [`GeneratedRegulatoryCrif`] grids emitted by
    /// [`SaCcrSaCvaCrifGenerator`]. Every slice must match the configured [`SimmSide`].
    /// The generator has already applied that sign, including for `Post` curvature.
    /// A mismatch returns [`DynamicSimmCrifError::InvalidInput`] and restores the caller's tape.
    /// Each agreement is margined independently. Reported components are sums of the
    /// individual charges. Anchoring and quantiles apply to the combined path totals.
    pub fn try_evaluate_from_generated_crif_paths(
        &self,
        times: &[f64],
        generated_crif_paths: &[Vec<GeneratedRegulatoryCrif<T>>],
        path_fx_overrides: Option<&[Vec<BTreeMap<String, T>>]>,
        funding_spreads: &[T],
        discount_factors: &[T],
        survival_probabilities: &[T],
    ) -> Res<PathwiseDynamicSimmReport<T>> {
        self.evaluate_paths(
            times,
            generated_crif_paths,
            path_fx_overrides,
            [funding_spreads, discount_factors, survival_probabilities],
            |generated, fx| {
                if generated.side != self.config.side {
                    return Err(DynamicSimmCrifError::InvalidInput(format!(
                        "generated CRIF side {:?} differs from requested {:?}",
                        generated.side, self.config.side
                    )));
                }
                let sets = &generated.netting_set_crif;
                let currency = normalize_simm_ccy(&generated.calc_ccy)?;
                // Record equality checks scalar values only. A mirrored amount
                // must carry the same forward seeds or point to the same tape node.
                let mut flat = generated.crif_records.iter();
                let matches = sets.values().flatten().all(|row| {
                    (row.risk_type.is_dimensionless_factor() || row.amount_ccy == currency)
                        && flat.next().is_some_and(|copy| {
                            copy == row && copy.amount.same_value_and_risk(&row.amount)
                        })
                });
                if !matches || flat.next().is_some() || sets.keys().any(|id| id.trim().is_empty()) {
                    return Err(DynamicSimmCrifError::InvalidInput(
                        "generated CRIF rows and legal netting sets disagree".into(),
                    ));
                }
                if sets.len() <= 1 {
                    let rows = sets.values().next().map_or(&[][..], Vec::as_slice);
                    return self.eval_crif_with_fx(rows, fx, SimmSide::Call);
                }
                let reports = sets
                    .values()
                    .map(|rows| self.eval_crif_with_fx(rows, fx, SimmSide::Call))
                    .collect::<Res<Vec<_>>>()?;
                Ok(CrifSimmSideReport::aggregate_sets(
                    &reports,
                    self.config.side,
                )?)
            },
        )
    }

    fn evaluate_paths<P>(
        &self,
        times: &[f64],
        paths: &[Vec<P>],
        path_fx_overrides: Option<&[Vec<BTreeMap<String, T>>]>,
        [funding_spreads, discount_factors, survival_probabilities]: [&[T]; 3],
        evaluate: impl Fn(&P, &BTreeMap<String, T>) -> Res<CrifSimmSideReport<T>>,
    ) -> Res<PathwiseDynamicSimmReport<T>> {
        TapeScope::rollback_on_err(|| {
            let (n_times, n_paths) = Self::validate_grid_and_curves(
                times,
                paths.len(),
                paths.first().map_or(0, Vec::len),
                funding_spreads,
                discount_factors,
                survival_probabilities,
            )?;
            if let Some(fx_grid) = path_fx_overrides
                && (fx_grid.len() != n_times || fx_grid.iter().any(|row| row.len() != n_paths))
            {
                return Err(DynamicSimmCrifError::InvalidInput(
                    "path_fx_overrides dimensions must match the path grid".to_string(),
                ));
            }

            let empty_fx = BTreeMap::new();
            let mut raw_paths = Vec::with_capacity(n_times);
            let mut t0_report = None;
            for (k, path_row) in paths.iter().enumerate() {
                if path_row.len() != n_paths {
                    return Err(DynamicSimmCrifError::InvalidInput(format!(
                        "path count mismatch at time index {k}: expected {n_paths}, got {}",
                        path_row.len()
                    )));
                }
                let mut row = Vec::with_capacity(n_paths);
                for (p, path) in path_row.iter().enumerate() {
                    let fx = path_fx_overrides.map_or(&empty_fx, |g| &g[k][p]);
                    let report = evaluate(path, fx)?;
                    row.push(report.total_im);
                    if k == 0 && p == 0 {
                        t0_report = Some(report);
                    }
                }
                raw_paths.push(row);
            }
            self.finalize_report(
                times,
                raw_paths,
                t0_report.expect("validated non-empty grid"),
                funding_spreads,
                discount_factors,
                survival_probabilities,
            )
        })
    }

    fn merged_fx(&self, override_fx: &BTreeMap<String, T>) -> Res<BTreeMap<String, T>> {
        let mut merged = self.base_fx_to_calc_ccy.clone();
        merged.extend(validate_fx_map(override_fx)?.into_owned());
        Ok(merged)
    }

    fn validate_grid_and_curves(
        times: &[f64],
        grid_n_times: usize,
        n_paths: usize,
        funding_spreads: &[T],
        discount_factors: &[T],
        survival_probabilities: &[T],
    ) -> Res<(usize, usize)> {
        if times.is_empty()
            || !times.iter().all(|t| t.is_finite() && *t >= 0.0)
            || !times.windows(2).all(|w| w[1] > w[0])
        {
            return Err(DynamicSimmCrifError::InvalidInput(
                "times must be non-empty, finite, non-negative, and strictly increasing"
                    .to_string(),
            ));
        }
        let n_times = times.len();
        if grid_n_times != n_times {
            return Err(DynamicSimmCrifError::InvalidInput(format!(
                "sensitivity time length {grid_n_times} != times length {n_times}"
            )));
        }
        if n_paths == 0 {
            return Err(DynamicSimmCrifError::InvalidInput(
                "Monte Carlo path count must be strictly positive".to_string(),
            ));
        }
        if funding_spreads.len() != n_times
            || discount_factors.len() != n_times
            || survival_probabilities.len() != n_times
        {
            return Err(DynamicSimmCrifError::InvalidInput(
                "funding_spreads, discount_factors, and survival_probabilities must match times.len()"
                    .to_string(),
            ));
        }
        if !funding_spreads.iter().all(Real::all_lanes_finite) {
            return Err(DynamicSimmCrifError::NonFiniteInput(
                "funding_spreads".to_string(),
            ));
        }
        for (k, &df) in discount_factors.iter().enumerate() {
            if !df.all_lanes_finite() {
                return Err(DynamicSimmCrifError::NonFiniteInput(format!(
                    "discount_factors[{k}]"
                )));
            }
            if df.val() <= 0.0 {
                return Err(DynamicSimmCrifError::InvalidInput(format!(
                    "discount_factors[{k}] must be strictly positive"
                )));
            }
        }
        for (k, &q) in survival_probabilities.iter().enumerate() {
            if !q.all_lanes_finite() {
                return Err(DynamicSimmCrifError::NonFiniteInput(format!(
                    "survival_probabilities[{k}]"
                )));
            }
            if !(0.0..=1.0).contains(&q.val())
                || (k > 0 && q.val() > survival_probabilities[k - 1].val())
            {
                return Err(DynamicSimmCrifError::InvalidInput(format!(
                    "survival_probabilities must be non-increasing in [0, 1] at index {k}"
                )));
            }
        }
        Ok((n_times, n_paths))
    }

    fn compute_anchor_scale(&self, im0_model: T) -> T {
        match self.config.anchor_im_t0 {
            None => T::one(),
            Some(im0_actual) => {
                // Scale-normalized cubic blend g(x) = (x^2 * A + s^3) / (x^3 + s^3) with
                // s = eps * max(1, A), evaluated via u = x / s as (u^2 * (A / s) + 1) / (u^3 + 1).
                // Avoids eps^2/s^3 underflow and satisfies g(0) = 1, g'(0) = 0, and g(x) -> A / x.
                let eps = self.config.anchor_zero_guard;
                let s_val = eps * im0_actual.val().max(1.0);
                if im0_model.val() > 1e6 * s_val {
                    im0_actual / im0_model
                } else {
                    let (s, a_over_s) = if im0_actual.val() > 1.0 {
                        (im0_actual * T::from_f64(eps), T::from_f64(1.0 / eps))
                    } else {
                        (T::from_f64(eps), im0_actual / T::from_f64(eps))
                    };
                    let u = im0_model / s;
                    let u2 = u * u;
                    (u2 * a_over_s + T::one()) / (u2 * u + T::one())
                }
            }
        }
    }

    fn finalize_report(
        &self,
        times: &[f64],
        raw_paths: Vec<Vec<T>>,
        t0_unscaled_simm_report: CrifSimmSideReport<T>,
        funding_spreads: &[T],
        discount_factors: &[T],
        survival_probabilities: &[T],
    ) -> Res<PathwiseDynamicSimmReport<T>> {
        let n_times = times.len();
        let n_paths = raw_paths[0].len();
        let unscaled_im_t0 = path_mean(&raw_paths[0]);
        let anchor_scale = self.compute_anchor_scale(unscaled_im_t0);

        let mut im_paths = raw_paths;
        let mut order: Vec<_> = (0..n_paths).collect();
        let mut expected_im = Vec::with_capacity(n_times);
        let mut quantile_im = Vec::with_capacity(n_times);

        for row in &mut im_paths {
            for im in row.iter_mut() {
                *im *= anchor_scale;
            }
            expected_im.push(path_mean(row));
            quantile_im.push(empirical_quantile_real(
                row,
                self.config.quantile,
                &mut order,
            ));
        }

        let peak_expected_im = max_slice_real(&expected_im);
        let peak_quantile_im = max_slice_real(&quantile_im);

        let mut mva_integrand = Vec::with_capacity(n_times);
        for k in 0..n_times {
            let integrand = margin_cash_product([
                funding_spreads[k],
                discount_factors[k],
                survival_probabilities[k],
                expected_im[k],
            ]);
            mva_integrand.push(integrand);
        }

        let mut mva_step_contributions = Vec::with_capacity(n_times.saturating_sub(1));
        let mut mva = OrderedRiskSum::default();
        for k in 1..n_times {
            let dt = T::from_f64(times[k] - times[k - 1]);
            let step = match self.config.quadrature {
                SimmMvaQuadrature::Trapezoidal => {
                    path_mean(&[mva_integrand[k - 1], mva_integrand[k]]) * dt
                }
                SimmMvaQuadrature::LeftEndpoint => mva_integrand[k - 1] * dt,
                SimmMvaQuadrature::RightEndpoint => mva_integrand[k] * dt,
            };
            mva.add(step);
            mva_step_contributions.push(step);
        }
        let mva = mva.value();
        if !mva.all_lanes_finite()
            || !unscaled_im_t0.all_lanes_finite()
            || !mva_integrand.iter().all(Real::all_lanes_finite)
            || !anchor_scale.all_lanes_finite()
            || !expected_im.iter().all(Real::all_lanes_finite)
            || !quantile_im.iter().all(Real::all_lanes_finite)
        {
            return Err(DynamicSimmCrifError::NonFiniteInput(
                "dynamic SIMM/MVA output".to_string(),
            ));
        }

        Ok(PathwiseDynamicSimmReport {
            version: self.config.version,
            side: self.config.side,
            calc_ccy: self.config.calc_ccy.clone(),
            times: times.to_vec(),
            n_paths,
            im_paths,
            unscaled_im_t0,
            anchor_scale,
            expected_im,
            quantile_im,
            peak_expected_im,
            peak_quantile_im,
            mva_integrand,
            mva_step_contributions,
            mva,
            t0_unscaled_simm_report,
        })
    }
}

// ===========================================================================
// 2. SA-CCR / SA-CVA / SIMM CRIF Generator
// ===========================================================================

/// Single structured sensitivity entry attached to a [`TradeSensitivitySnapshot`].
#[derive(Clone, Debug, PartialEq)]
pub struct TradeRiskSensitivity<T: Real = f64> {
    pub risk_type: CrifRiskType,
    /// Risk factor qualifier (ISO currency for IR/FX, 6-letter pair for FXVol, issuer/ticker for Credit/Equity/Commodity).
    pub qualifier: String,
    /// SIMM bucket (`"1"`..`"12"`, `"Residual"`, `"1"`..`"17"`, or `""` where not applicable).
    pub bucket: String,
    /// Tenor pillar (`"2w"`..`"30y"` for IR/Vol, `"1y"`..`"10y"` for Credit, or `""` for spot deltas).
    pub tenor: String,
    /// Sub-curve / label2 (e.g. `"OIS"`, `"Libor3m"`, or `""`).
    pub sub_curve: String,
    /// Currency in which `amount` is denominated.
    pub currency: String,
    /// Signed amount in the target measure's native shock units. Supply trade PV
    /// sensitivities for SIMM or contributions to aggregate CVA sensitivity for
    /// SA-CVA. Use nonnegative magnitudes for notionals and add-ons. See
    /// [`SaCcrSaCvaCrifGenerator::try_generate`] for the two conventions.
    pub amount: T,
}

impl<T: Real> TradeRiskSensitivity<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        risk_type: CrifRiskType,
        qualifier: impl Into<String>,
        bucket: impl Into<String>,
        tenor: impl Into<String>,
        sub_curve: impl Into<String>,
        currency: impl Into<String>,
        amount: T,
    ) -> Self {
        Self {
            risk_type,
            qualifier: qualifier.into(),
            bucket: bucket.into(),
            tenor: tenor.into(),
            sub_curve: sub_curve.into(),
            currency: currency.into(),
            amount,
        }
    }
}

/// Structured trade-level sensitivity snapshot for [`SaCcrSaCvaCrifGenerator`].
#[derive(Clone, Debug, PartialEq)]
pub struct TradeSensitivitySnapshot<T: Real = f64> {
    pub trade_id: String,
    pub netting_set_id: String,
    pub product_class: SimmProductClass,
    /// Optional unsigned trade notional (validated finite and `>= 0`).
    pub notional: Option<T>,
    pub notional_ccy: Option<String>,
    /// Optional signed present value (validated finite).
    pub present_value: Option<T>,
    pub pv_ccy: Option<String>,
    pub sensitivities: Vec<TradeRiskSensitivity<T>>,
}

/// Aggregated SA-CVA risk-factor bucketed sensitivity in `calc_ccy`.
#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaBucketedSensitivity<T: Real = f64> {
    pub factor: SaCvaFactor,
    pub sensitivity_calc_ccy: T,
}

/// Output of [`SaCcrSaCvaCrifGenerator`]: deterministic sorted CRIF rows and
/// Basel MAR50 SA-CVA bucketed risk-factor inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct GeneratedRegulatoryCrif<T: Real = f64> {
    pub calc_ccy: String,
    pub side: SimmSide,
    /// Deterministic, sorted CRIF records converted to `calc_ccy` with `side` sign applied
    /// (`+1` for `Call`, `-1` for `Post` on directional risk sensitivities and PV; unsigned for
    /// `Notional` / add-on factors).
    pub crif_records: Vec<CrifRecord<T>>,
    /// Per-netting-set deterministic sorted CRIF records.
    pub netting_set_crif: BTreeMap<String, Vec<CrifRecord<T>>>,
    /// Sorted bank-side SA-CVA inputs in `calc_ccy`. These retain the supplied
    /// shock units and require CVA sensitivities for use in capital calculations.
    pub sa_cva_bucketed_inputs: Vec<SaCvaBucketedSensitivity<T>>,
    /// Ready-to-prepare Basel MAR50 [`SaCvaSpec`] matching `sa_cva_bucketed_inputs`.
    pub sa_cva_spec: SaCvaSpec,
    /// Bank-side amounts in factor order. Trade PV01 rows alone cannot
    /// determine these CVA sensitivities. See [`SaCcrSaCvaCrifGenerator::try_generate`].
    pub sa_cva_cva_sensitivities: Vec<T>,
    /// Per-netting-set SA-CVA amounts in the same units as `sa_cva_bucketed_inputs`.
    pub netting_set_sa_cva: BTreeMap<String, Vec<SaCvaBucketedSensitivity<T>>>,
}

/// Deterministic CRIF & SA-CVA risk-factor generator from structured trade snapshots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaCcrSaCvaCrifGenerator {
    calc_ccy: String,
    side: SimmSide,
    include_pv_and_notional: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SaCvaBucketAggKey {
    risk_class: SaCvaRiskClass,
    risk_type: SaCvaRiskType,
    component: u8,
    currency: Option<String>,
    bucket: u16,
    tenor: u8,
}

fn component_ord(c: SaCvaComponent) -> u8 {
    match c {
        SaCvaComponent::Yield => 0,
        SaCvaComponent::Inflation => 1,
        SaCvaComponent::Spot => 2,
        SaCvaComponent::Spread => 3,
        SaCvaComponent::Volatility => 4,
        SaCvaComponent::InflationVolatility => 5,
    }
}

fn tenor_ord(t: SaCvaTenor) -> u8 {
    match t {
        SaCvaTenor::None => 0,
        SaCvaTenor::Parallel => 1,
        SaCvaTenor::M6 => 2,
        SaCvaTenor::Y1 => 3,
        SaCvaTenor::Y2 => 4,
        SaCvaTenor::Y3 => 5,
        SaCvaTenor::Y5 => 6,
        SaCvaTenor::Y10 => 7,
        SaCvaTenor::Y30 => 8,
    }
}

fn map_ir_tenor_to_sa_cva(tenor: &str, liquid: bool) -> SaCvaTenor {
    if !liquid {
        return SaCvaTenor::Parallel;
    }
    match tenor {
        "2w" | "1m" | "3m" | "6m" | "1y" => SaCvaTenor::Y1,
        "2y" | "3y" => SaCvaTenor::Y2,
        "5y" => SaCvaTenor::Y5,
        "10y" | "15y" => SaCvaTenor::Y10,
        "20y" | "30y" => SaCvaTenor::Y30,
        _ => SaCvaTenor::Y5,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_sa_cva_entry(
    factor_id: String,
    risk_class: SaCvaRiskClass,
    risk_type: SaCvaRiskType,
    unit: SaCvaUnit,
    component: SaCvaComponent,
    currency: Option<String>,
    bucket: u16,
    sector: Option<u8>,
    quality: Option<SaCvaQuality>,
    tenor: SaCvaTenor,
    qualified_index: bool,
) -> (SaCvaBucketAggKey, SaCvaFactor) {
    let key = SaCvaBucketAggKey {
        risk_class,
        risk_type,
        component: component_ord(component),
        currency: currency.clone(),
        bucket,
        tenor: tenor_ord(tenor),
    };
    let factor = SaCvaFactor {
        factor_id,
        risk_class,
        risk_type,
        unit,
        component,
        currency,
        bucket,
        sector,
        quality,
        tenor,
        name_id: None,
        legal_group_id: None,
        index_series: None,
        qualified_index,
    };
    (key, factor)
}

fn map_sensitivity_to_sa_cva_factors(
    rt: CrifRiskType,
    qualifier: &str,
    bucket: &str,
    tenor: &str,
    calc_ccy: &str,
) -> Vec<(SaCvaBucketAggKey, SaCvaFactor, f64)> {
    use SaCvaComponent as Comp;
    use SaCvaRiskClass as Rc;
    use SaCvaRiskType as Rt;
    use SaCvaUnit as Unit;

    let single = |(k, f)| vec![(k, f, 1.0)];
    let fx_vega = |foreign: &str| {
        build_sa_cva_entry(
            format!("FX_VEGA_{foreign}"),
            Rc::ForeignExchange,
            Rt::Vega,
            Unit::CashPerRelativeMove,
            Comp::Volatility,
            Some(foreign.to_string()),
            0,
            None,
            None,
            SaCvaTenor::None,
            false,
        )
    };

    match rt {
        CrifRiskType::IRCurve => {
            let liquid = qualifier == calc_ccy || SA_CVA_LIQUID_IR_CCYS.contains(&qualifier);
            let sa_tenor = map_ir_tenor_to_sa_cva(tenor, liquid);
            single(build_sa_cva_entry(
                format!("IR_DELTA_{qualifier}_{sa_tenor:?}"),
                Rc::InterestRate,
                Rt::Delta,
                Unit::CashPerAbsoluteMove,
                Comp::Yield,
                Some(qualifier.to_string()),
                0,
                None,
                None,
                sa_tenor,
                false,
            ))
        }
        CrifRiskType::Inflation => single(build_sa_cva_entry(
            format!("IR_INF_DELTA_{qualifier}"),
            Rc::InterestRate,
            Rt::Delta,
            Unit::CashPerAbsoluteMove,
            Comp::Inflation,
            Some(qualifier.to_string()),
            0,
            None,
            None,
            SaCvaTenor::Parallel,
            false,
        )),
        CrifRiskType::IRVol | CrifRiskType::InflationVol => {
            let comp = if rt == CrifRiskType::IRVol {
                Comp::Volatility
            } else {
                Comp::InflationVolatility
            };
            single(build_sa_cva_entry(
                format!("IR_VEGA_{comp:?}_{qualifier}"),
                Rc::InterestRate,
                Rt::Vega,
                Unit::CashPerRelativeMove,
                comp,
                Some(qualifier.to_string()),
                0,
                None,
                None,
                SaCvaTenor::Parallel,
                false,
            ))
        }
        CrifRiskType::FX => {
            if qualifier == calc_ccy {
                Vec::new()
            } else {
                single(build_sa_cva_entry(
                    format!("FX_DELTA_{qualifier}"),
                    Rc::ForeignExchange,
                    Rt::Delta,
                    Unit::CashPerRelativeMove,
                    Comp::Spot,
                    Some(qualifier.to_string()),
                    0,
                    None,
                    None,
                    SaCvaTenor::None,
                    false,
                ))
            }
        }
        CrifRiskType::FXVol => {
            let (c1, c2) = (&qualifier[..3], &qualifier[3..6]);
            if c1 == calc_ccy {
                single(fx_vega(c2))
            } else if c2 == calc_ccy {
                single(fx_vega(c1))
            } else {
                // Cross-currency FX vega triangulates equally (0.5 each) across both foreign legs.
                let (k1, f1) = fx_vega(c1);
                let (k2, f2) = fx_vega(c2);
                vec![(k1, f1, 0.5), (k2, f2, 0.5)]
            }
        }
        CrifRiskType::Equity | CrifRiskType::EquityVol => {
            let is_vega = rt == CrifRiskType::EquityVol;
            let sa_bucket: u16 = if bucket == "Residual" {
                11
            } else {
                match bucket.parse::<u16>().unwrap_or(11) {
                    b @ 1..=10 => b,
                    11 => 12,
                    12 => 13,
                    _ => 11,
                }
            };
            let sector = (sa_bucket <= 8).then(|| ((sa_bucket - 1) % 4 + 1) as u8);
            let (risk_type, comp) = if is_vega {
                (Rt::Vega, Comp::Volatility)
            } else {
                (Rt::Delta, Comp::Spot)
            };
            single(build_sa_cva_entry(
                format!("EQ_{risk_type:?}_B{sa_bucket}"),
                Rc::Equity,
                risk_type,
                Unit::CashPerRelativeMove,
                comp,
                None,
                sa_bucket,
                sector,
                None,
                SaCvaTenor::None,
                sa_bucket >= 12,
            ))
        }
        CrifRiskType::CreditQ
        | CrifRiskType::CreditVol
        | CrifRiskType::CreditNonQ
        | CrifRiskType::CreditVolNonQ => {
            let is_vega = matches!(rt, CrifRiskType::CreditVol | CrifRiskType::CreditVolNonQ);
            let is_non_q = matches!(rt, CrifRiskType::CreditNonQ | CrifRiskType::CreditVolNonQ);
            let (sa_bucket, sector, quality) = if is_non_q || bucket == "Residual" {
                (15, Some(8), None)
            } else {
                match bucket.parse::<u16>().unwrap_or(15) {
                    b @ 1..=6 => (b, Some(b as u8), Some(SaCvaQuality::InvestmentGrade)),
                    b @ 7..=12 => (
                        b + 1,
                        Some((b - 6) as u8),
                        Some(SaCvaQuality::HighYieldOrUnrated),
                    ),
                    _ => (15, Some(8), None),
                }
            };
            let (risk_type, comp, unit, sa_tenor) = if is_vega {
                (
                    Rt::Vega,
                    Comp::Volatility,
                    Unit::CashPerRelativeMove,
                    SaCvaTenor::None,
                )
            } else {
                (
                    Rt::Delta,
                    Comp::Spread,
                    Unit::CashPerAbsoluteMove,
                    SaCvaTenor::Parallel,
                )
            };
            single(build_sa_cva_entry(
                format!("REFCR_{risk_type:?}_B{sa_bucket}"),
                Rc::ReferenceCredit,
                risk_type,
                unit,
                comp,
                None,
                sa_bucket,
                sector,
                quality,
                sa_tenor,
                false,
            ))
        }
        CrifRiskType::Commodity | CrifRiskType::CommodityVol => {
            let is_vega = rt == CrifRiskType::CommodityVol;
            let sa_bucket: u16 = match bucket.parse::<u16>().unwrap_or(11) {
                1 => 1,
                2 => 2,
                3..=5 => 4,
                6..=7 => 3,
                8..=9 => 6,
                10 => 8,
                11..=12 => 9,
                13..=15 => 10,
                _ => 11,
            };
            let (risk_type, comp) = if is_vega {
                (Rt::Vega, Comp::Volatility)
            } else {
                (Rt::Delta, Comp::Spot)
            };
            single(build_sa_cva_entry(
                format!("COM_{risk_type:?}_B{sa_bucket}"),
                Rc::Commodity,
                risk_type,
                Unit::CashPerRelativeMove,
                comp,
                None,
                sa_bucket,
                None,
                None,
                SaCvaTenor::None,
                false,
            ))
        }
        _ => Vec::new(),
    }
}

fn crif_sort_key<T: Real>(rec: &CrifRecord<T>) -> impl Ord + '_ {
    (
        &rec.trade_id,
        rec.product_class,
        rec.risk_type,
        &rec.qualifier,
        &rec.bucket,
        &rec.label1,
        &rec.label2,
        &rec.amount_ccy,
    )
}

impl SaCcrSaCvaCrifGenerator {
    /// Creates a validated CRIF / SA-CVA generator for `calc_ccy` and `side` (`Call` or `Post`).
    pub fn try_new(calc_ccy: impl Into<String>, side: SimmSide) -> Res<Self> {
        let calc_ccy = normalize_simm_ccy(&calc_ccy.into())?;
        Ok(Self {
            calc_ccy,
            side,
            include_pv_and_notional: true,
        })
    }

    /// Controls whether optional trade `PV` and `Notional` rows are emitted into the CRIF table.
    pub fn with_include_pv_and_notional(mut self, include: bool) -> Self {
        self.include_pv_and_notional = include;
        self
    }

    pub fn calc_ccy(&self) -> &str {
        &self.calc_ccy
    }

    pub fn side(&self) -> SimmSide {
        self.side
    }

    /// Generates deterministic, sorted CRIF records and Basel MAR50 SA-CVA risk-factor
    /// bucketed inputs from trade sensitivity snapshots and FX spot rates into `calc_ccy`.
    ///
    /// Currency conversion and side handling preserve the caller's shock units.
    /// The generator does no repricing or shock-size conversion. When using
    /// both outputs, run separate passes with the appropriate inputs.
    ///
    /// - [ISDA SIMM 2.8+2512 C.22, C.28](https://www.isda.org/a/hhkiE/ISDA-SIMM_v2.82512_PUBLIC.pdf#page=11)
    ///   uses a trade's PV change for a 1 bp rate shock or 1% relative FX shock.
    /// - [Basel MAR50.56–62](https://www.bis.org/committees/bcbs/basel-framework/81334/chapter-no-footnotes.pdf#page=17)
    ///   uses the change in aggregate CVA divided by 0.0001 for rates or
    ///   0.01 for FX. Supply bank-side contributions in those units. For a
    ///   cross pair the equal FX vega split is a proxy. Supply separately
    ///   measured reporting-currency legs for the prescribed sensitivities.
    pub fn try_generate<T: Real>(
        &self,
        trades: &[TradeSensitivitySnapshot<T>],
        fx_to_calc_ccy: &BTreeMap<String, T>,
    ) -> Res<GeneratedRegulatoryCrif<T>> {
        TapeScope::rollback_on_err(|| {
            let fx_norm = validate_fx_map(fx_to_calc_ccy)?;
            let side_sign = match self.side {
                SimmSide::Call => T::one(),
                SimmSide::Post => -T::one(),
            };

            let mut rows: BTreeMap<&str, Vec<CrifRecord<T>>> = BTreeMap::new();
            type SaTotals<T> = BTreeMap<SaCvaBucketAggKey, (SaCvaFactor, OrderedRiskSum<T>)>;
            let mut global_sa_cva = SaTotals::<T>::new();
            let mut ns_sa_cva = BTreeMap::<&str, SaTotals<T>>::new();

            for tr in trades {
                let trade_id = tr.trade_id.trim();
                let ns_id = tr.netting_set_id.trim();
                if trade_id.is_empty() {
                    return Err(DynamicSimmCrifError::InvalidInput(
                        "trade_id must be non-empty".to_string(),
                    ));
                }
                if ns_id.is_empty() {
                    return Err(DynamicSimmCrifError::InvalidInput(format!(
                        "trade '{trade_id}' netting_set_id must be non-empty"
                    )));
                }

                if self.include_pv_and_notional {
                    if let Some(notional) = tr.notional {
                        if !notional.all_lanes_finite() {
                            return Err(DynamicSimmCrifError::NonFiniteInput(format!(
                                "trade '{trade_id}' notional"
                            )));
                        }
                        if notional.val() < 0.0 {
                            return Err(DynamicSimmCrifError::InvalidSign(format!(
                                "trade '{trade_id}' notional must be non-negative"
                            )));
                        }
                        let n_ccy_raw = tr.notional_ccy.as_deref().ok_or_else(|| {
                            DynamicSimmCrifError::InvalidCurrency(format!(
                                "missing notional_ccy for trade '{trade_id}'"
                            ))
                        })?;
                        let fx = lookup_fx(n_ccy_raw, &self.calc_ccy, &fx_norm)?;
                        let rec = CrifRecord::new(
                            trade_id,
                            tr.product_class,
                            CrifRiskType::Notional,
                            trade_id,
                            "",
                            "",
                            "",
                            &self.calc_ccy,
                            notional * fx,
                        );
                        rows.entry(ns_id).or_default().push(rec);
                    }

                    if let Some(pv) = tr.present_value {
                        if !pv.all_lanes_finite() {
                            return Err(DynamicSimmCrifError::NonFiniteInput(format!(
                                "trade '{trade_id}' present_value"
                            )));
                        }
                        let pv_ccy_raw = tr.pv_ccy.as_deref().ok_or_else(|| {
                            DynamicSimmCrifError::InvalidCurrency(format!(
                                "missing pv_ccy for trade '{trade_id}'"
                            ))
                        })?;
                        let fx = lookup_fx(pv_ccy_raw, &self.calc_ccy, &fx_norm)?;
                        let rec = CrifRecord::new(
                            trade_id,
                            tr.product_class,
                            CrifRiskType::PV,
                            trade_id,
                            "",
                            "",
                            "",
                            &self.calc_ccy,
                            pv * fx * side_sign,
                        );
                        rows.entry(ns_id).or_default().push(rec);
                    }
                }

                for s in &tr.sensitivities {
                    if !s.amount.all_lanes_finite() {
                        return Err(DynamicSimmCrifError::NonFiniteInput(format!(
                            "trade '{trade_id}' sensitivity ({:?})",
                            s.risk_type
                        )));
                    }
                    let unsigned_type = matches!(
                        s.risk_type,
                        CrifRiskType::Notional
                            | CrifRiskType::AddOnFixedAmount
                            | CrifRiskType::AddOnNotionalFactor
                            | CrifRiskType::ProductClassMultiplier
                    );
                    if unsigned_type && s.amount.val() < 0.0 {
                        return Err(DynamicSimmCrifError::InvalidSign(format!(
                            "trade '{trade_id}' {:?} must be non-negative",
                            s.risk_type
                        )));
                    }

                    let qualifier = match s.risk_type {
                        rt if rt.has_currency_qualifier() => normalize_simm_ccy(&s.qualifier)?,
                        CrifRiskType::FXVol => {
                            let (c1, c2) = parse_and_normalize_fx_pair(&s.qualifier)?;
                            format!("{c1}{c2}")
                        }
                        CrifRiskType::ProductClassMultiplier => s.qualifier.trim().to_string(),
                        _ => {
                            let q = s.qualifier.trim();
                            if q.is_empty() {
                                return Err(DynamicSimmCrifError::InvalidInput(format!(
                                    "trade '{trade_id}' {:?} qualifier must be non-empty",
                                    s.risk_type
                                )));
                            }
                            q.to_string()
                        }
                    };

                    let bucket = validate_bucket(s.risk_type, &s.bucket)?;
                    let tenor = validate_tenor(s.risk_type, &s.tenor)?;
                    let sub_curve = s.sub_curve.trim().to_string();

                    let (amount_ccy, amount_converted, bank_amount_converted) =
                        if s.risk_type.is_dimensionless_factor() {
                            (String::new(), s.amount, s.amount)
                        } else {
                            let fx = lookup_fx(&s.currency, &self.calc_ccy, &fx_norm)?;
                            let bank_amt = s.amount * fx;
                            let signed = if unsigned_type {
                                bank_amt
                            } else {
                                bank_amt * side_sign
                            };
                            (self.calc_ccy.clone(), signed, bank_amt)
                        };

                    let rec = CrifRecord::new(
                        trade_id,
                        tr.product_class,
                        s.risk_type,
                        &qualifier,
                        &bucket,
                        &tenor,
                        &sub_curve,
                        &amount_ccy,
                        amount_converted,
                    );
                    rows.entry(ns_id).or_default().push(rec);

                    // Basel MAR50 SA-CVA is strictly bank-perspective (never side-flipped on Post).
                    for (sa_key, sa_factor, weight) in map_sensitivity_to_sa_cva_factors(
                        s.risk_type,
                        &qualifier,
                        &bucket,
                        &tenor,
                        &self.calc_ccy,
                    ) {
                        let cva_contrib = if weight == 1.0 {
                            bank_amount_converted
                        } else {
                            bank_amount_converted * T::from_f64(weight)
                        };
                        global_sa_cva
                            .entry(sa_key.clone())
                            .or_insert_with(|| (sa_factor.clone(), OrderedRiskSum::default()))
                            .1
                            .add(cva_contrib);
                        ns_sa_cva
                            .entry(ns_id)
                            .or_default()
                            .entry(sa_key)
                            .or_insert_with(|| (sa_factor, OrderedRiskSum::default()))
                            .1
                            .add(cva_contrib);
                    }
                }
            }

            // Netting sets already iterate in key order. Preserve input order for equal rows.
            let mut crif_records = Vec::with_capacity(rows.values().map(Vec::len).sum());
            let mut netting_set_crif = BTreeMap::new();
            for (ns_id, mut records) in rows {
                if records.iter().any(|r| !r.amount.all_lanes_finite()) {
                    return Err(DynamicSimmCrifError::NonFiniteInput(format!(
                        "converted CRIF amount for {ns_id}"
                    )));
                }
                records.sort_by(|a, b| crif_sort_key(a).cmp(&crif_sort_key(b)));
                crif_records.extend_from_slice(&records);
                netting_set_crif.insert(ns_id.to_string(), records);
            }

            let mut sa_cva_bucketed_inputs = Vec::with_capacity(global_sa_cva.len());
            let mut sa_cva_factors = Vec::with_capacity(global_sa_cva.len());
            let mut sa_cva_cva_sensitivities = Vec::with_capacity(global_sa_cva.len());
            for (factor, net) in global_sa_cva.into_values() {
                let sens = net.value();
                if !sens.all_lanes_finite() {
                    return Err(DynamicSimmCrifError::NonFiniteInput(format!(
                        "SA-CVA sensitivity for {}",
                        factor.factor_id
                    )));
                }
                sa_cva_factors.push(factor.clone());
                sa_cva_cva_sensitivities.push(sens);
                sa_cva_bucketed_inputs.push(SaCvaBucketedSensitivity {
                    factor,
                    sensitivity_calc_ccy: sens,
                });
            }

            let mut netting_set_sa_cva = BTreeMap::new();
            for (ns, map) in ns_sa_cva {
                let mut buckets = Vec::with_capacity(map.len());
                for (factor, net) in map.into_values() {
                    let sensitivity_calc_ccy = net.value();
                    if !sensitivity_calc_ccy.all_lanes_finite() {
                        return Err(DynamicSimmCrifError::NonFiniteInput(format!(
                            "SA-CVA sensitivity for {ns} / {}",
                            factor.factor_id
                        )));
                    }
                    buckets.push(SaCvaBucketedSensitivity {
                        factor,
                        sensitivity_calc_ccy,
                    });
                }
                netting_set_sa_cva.insert(ns.to_string(), buckets);
            }

            let sa_cva_spec = SaCvaSpec::new(&self.calc_ccy, sa_cva_factors, Vec::new());

            Ok(GeneratedRegulatoryCrif {
                calc_ccy: self.calc_ccy.clone(),
                side: self.side,
                crif_records,
                netting_set_crif,
                sa_cva_bucketed_inputs,
                sa_cva_spec,
                sa_cva_cva_sensitivities,
                netting_set_sa_cva,
            })
        })
    }
}
