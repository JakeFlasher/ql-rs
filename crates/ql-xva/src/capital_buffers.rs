//! Basel III risk-based capital and buffer calculator.
//!
//! The engine combines minimum CET1/Tier 1/total-capital and leverage ratios
//! with the capital conservation, countercyclical, systemic and Pillar 2
//! buffers.  Buffer rates are supplied as decimal ratios so jurisdictional
//! settings remain explicit.  It implements the five conservation ranges in
//! RBC30.4 and the G-SIB leverage buffer in LEV40.2.

use ql_ad::Real;
use thiserror::Error;

const CET1_MINIMUM: f64 = 0.045;
const TIER1_MINIMUM: f64 = 0.06;
const TOTAL_MINIMUM: f64 = 0.08;
const LEVERAGE_MINIMUM: f64 = 0.03;
const CCOB: f64 = 0.025;

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum CapitalBufferError {
    #[error("capital input must be finite and non-negative: {0}")]
    InvalidInput(&'static str),
    #[error("buffer rate must lie in [0, 1]: {0}")]
    InvalidBuffer(&'static str),
    #[error("capital denominator must be positive: {0}")]
    ZeroDenominator(&'static str),
    #[error("capital-buffer result is non-finite")]
    NonFiniteResult,
}

/// Basel risk-based capital and leverage inputs.  Rates are decimal fractions.
#[derive(Clone, Debug, PartialEq)]
pub struct CapitalBufferSpec<T: Real = f64> {
    pub cet1_capital: T,
    pub tier1_capital: T,
    pub total_capital: T,
    pub risk_weighted_assets: T,
    pub leverage_exposure: T,
    /// Bank-specific countercyclical buffer (RBC30), in decimal form.
    pub countercyclical_buffer: T,
    /// G-SIB higher-loss-absorbency buffer (RBC40), in decimal form.
    pub gsib_buffer: T,
    /// Domestic systemically important bank buffer, in decimal form.
    pub dsib_buffer: T,
    /// Optional jurisdictional Pillar 2 add-on, included in the aggregate
    /// only when the caller treats it as distribution-binding.
    pub pillar2_buffer: T,
    /// Distributable earnings before restricted distributions.
    pub distributable_earnings: T,
    /// Allows a jurisdictional CCoB override; defaults to Basel's 2.5%.
    pub capital_conservation_buffer: T,
}

impl<T: Real> Default for CapitalBufferSpec<T> {
    fn default() -> Self {
        Self {
            cet1_capital: T::zero(),
            tier1_capital: T::zero(),
            total_capital: T::zero(),
            risk_weighted_assets: T::zero(),
            leverage_exposure: T::zero(),
            countercyclical_buffer: T::zero(),
            gsib_buffer: T::zero(),
            dsib_buffer: T::zero(),
            pillar2_buffer: T::zero(),
            distributable_earnings: T::zero(),
            capital_conservation_buffer: T::from_f64(CCOB),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapitalBufferReport<T: Real = f64> {
    pub cet1_ratio: T,
    pub tier1_ratio: T,
    pub total_capital_ratio: T,
    pub leverage_ratio: T,
    pub bank_specific_buffer: T,
    pub cet1_buffer_requirement: T,
    pub leverage_buffer_requirement: T,
    pub cet1_shortfall: T,
    pub tier1_shortfall: T,
    pub total_capital_shortfall: T,
    pub leverage_shortfall: T,
    /// Required earnings conservation: 1.0, 0.8, 0.6, 0.4 or 0.0.
    pub conservation_ratio: T,
    pub maximum_distribution_ratio: T,
    pub maximum_distribution: T,
    pub cet1_buffer_breached: bool,
    pub leverage_buffer_breached: bool,
    pub minimum_capital_breached: bool,
}

fn validate_amount<T: Real>(value: T, name: &'static str) -> Result<(), CapitalBufferError> {
    if !value.all_lanes_finite() || value.val() < 0.0 {
        Err(CapitalBufferError::InvalidInput(name))
    } else {
        Ok(())
    }
}

fn validate_buffer<T: Real>(value: T, name: &'static str) -> Result<(), CapitalBufferError> {
    if !value.all_lanes_finite() || !(0.0..=1.0).contains(&value.val()) {
        Err(CapitalBufferError::InvalidBuffer(name))
    } else {
        Ok(())
    }
}

fn finite<T: Real>(values: &[T]) -> bool {
    values.iter().all(|x| x.all_lanes_finite())
}

/// Evaluate capital ratios, buffer headroom and the RBC30 conservation range.
pub fn try_evaluate_capital_buffers<T: Real>(
    spec: &CapitalBufferSpec<T>,
) -> Result<CapitalBufferReport<T>, CapitalBufferError> {
    ql_ad::TapeScope::rollback_on_err(|| try_evaluate_capital_buffers_inner(spec))
}

fn try_evaluate_capital_buffers_inner<T: Real>(
    spec: &CapitalBufferSpec<T>,
) -> Result<CapitalBufferReport<T>, CapitalBufferError> {
    for (value, name) in [
        (spec.cet1_capital, "cet1_capital"),
        (spec.tier1_capital, "tier1_capital"),
        (spec.total_capital, "total_capital"),
        (spec.risk_weighted_assets, "risk_weighted_assets"),
        (spec.leverage_exposure, "leverage_exposure"),
        (spec.distributable_earnings, "distributable_earnings"),
    ] {
        validate_amount(value, name)?;
    }
    if spec.cet1_capital > spec.tier1_capital || spec.tier1_capital > spec.total_capital {
        return Err(CapitalBufferError::InvalidInput("capital hierarchy"));
    }
    for (value, name) in [
        (spec.countercyclical_buffer, "countercyclical_buffer"),
        (spec.gsib_buffer, "gsib_buffer"),
        (spec.dsib_buffer, "dsib_buffer"),
        (spec.pillar2_buffer, "pillar2_buffer"),
        (
            spec.capital_conservation_buffer,
            "capital_conservation_buffer",
        ),
    ] {
        validate_buffer(value, name)?;
    }
    if spec.risk_weighted_assets.val() <= 0.0 {
        return Err(CapitalBufferError::ZeroDenominator("risk_weighted_assets"));
    }
    if spec.leverage_exposure.val() <= 0.0 {
        return Err(CapitalBufferError::ZeroDenominator("leverage_exposure"));
    }

    let rwa = spec.risk_weighted_assets;
    let exposure = spec.leverage_exposure;
    let cet1_ratio = spec.cet1_capital / rwa;
    let tier1_ratio = spec.tier1_capital / rwa;
    let total_capital_ratio = spec.total_capital / rwa;
    let leverage_ratio = spec.tier1_capital / exposure;
    let bank_specific_buffer = spec.capital_conservation_buffer
        + spec.countercyclical_buffer
        + spec.gsib_buffer
        + spec.dsib_buffer
        + spec.pillar2_buffer;
    let cet1_requirement = T::from_f64(CET1_MINIMUM) + bank_specific_buffer;
    // LEV40.2: the G-SIB leverage buffer is 50% of the risk-based surcharge.
    let leverage_requirement = T::from_f64(LEVERAGE_MINIMUM) + spec.gsib_buffer * 0.5;

    let cet1_shortfall = (cet1_requirement - cet1_ratio).max_val(T::zero());
    let tier1_shortfall = (T::from_f64(TIER1_MINIMUM) - tier1_ratio).max_val(T::zero());
    let total_shortfall = (T::from_f64(TOTAL_MINIMUM) - total_capital_ratio).max_val(T::zero());
    let leverage_shortfall = (leverage_requirement - leverage_ratio).max_val(T::zero());

    // RBC30.4 divides the bank-specific buffer above the 4.5% minimum into
    // four equal ranges.  Below the minimum is conservatively treated as the
    // first range; above the top of the buffer permits full distribution.
    let buffer_width = bank_specific_buffer;
    let excess = (cet1_ratio - T::from_f64(CET1_MINIMUM)).max_val(T::zero());
    // Keep the upper boundary stable under decimal-to-binary rounding (for
    // example, 7% - 4.5% can be a few ulps above the 2.5% buffer).
    let top_tolerance = 1e-12 * buffer_width.val().abs().max(1.0);
    let conservation_ratio =
        if buffer_width.val() <= 0.0 || excess.val() - buffer_width.val() > top_tolerance {
            T::zero()
        } else {
            let quartile = buffer_width / 4.0;
            if excess <= quartile {
                T::one()
            } else if excess <= quartile * 2.0 {
                T::from_f64(0.8)
            } else if excess <= quartile * 3.0 {
                T::from_f64(0.6)
            } else {
                T::from_f64(0.4)
            }
        };
    let maximum_distribution_ratio = T::one() - conservation_ratio;
    let maximum_distribution = spec.distributable_earnings * maximum_distribution_ratio;
    let report = CapitalBufferReport {
        cet1_ratio,
        tier1_ratio,
        total_capital_ratio,
        leverage_ratio,
        bank_specific_buffer,
        cet1_buffer_requirement: cet1_requirement,
        leverage_buffer_requirement: leverage_requirement,
        cet1_shortfall,
        tier1_shortfall,
        total_capital_shortfall: total_shortfall,
        leverage_shortfall,
        conservation_ratio,
        maximum_distribution_ratio,
        maximum_distribution,
        cet1_buffer_breached: cet1_ratio < cet1_requirement,
        leverage_buffer_breached: leverage_ratio < leverage_requirement,
        minimum_capital_breached: cet1_ratio < T::from_f64(CET1_MINIMUM)
            || tier1_ratio < T::from_f64(TIER1_MINIMUM)
            || total_capital_ratio < T::from_f64(TOTAL_MINIMUM)
            || leverage_ratio < T::from_f64(LEVERAGE_MINIMUM),
    };
    let outputs = [
        report.cet1_ratio,
        report.tier1_ratio,
        report.total_capital_ratio,
        report.leverage_ratio,
        report.bank_specific_buffer,
        report.cet1_buffer_requirement,
        report.leverage_buffer_requirement,
        report.cet1_shortfall,
        report.tier1_shortfall,
        report.total_capital_shortfall,
        report.leverage_shortfall,
        report.conservation_ratio,
        report.maximum_distribution_ratio,
        report.maximum_distribution,
    ];
    if finite(&outputs) {
        Ok(report)
    } else {
        Err(CapitalBufferError::NonFiniteResult)
    }
}
