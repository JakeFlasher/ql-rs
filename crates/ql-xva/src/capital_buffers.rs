//! Basel III risk-based capital and buffer calculator.
//!
//! The engine combines minimum CET1/Tier 1/total-capital and leverage ratios
//! with the capital conservation, countercyclical, systemic and Pillar 2
//! buffers.  Buffer rates are supplied as decimal ratios so jurisdictional
//! settings remain explicit.  It implements the five conservation ranges in
//! RBC30.4 and the G-SIB leverage limits in LEV40.2–40.5. TLAC allocations
//! are outside the inputs of this calculator.

use ql_ad::{Real, ScaledJetCoeff};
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

/// Basel risk-based capital and leverage inputs for one reporting group.
/// Rates are decimal fractions.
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
    /// D-SIB surcharge for the same group. RBC40.18–40.19 apply the higher
    /// of the G-SIB and D-SIB rates to the risk-based requirement.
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
    /// Nominal 4.5% CET1 minimum plus the bank-specific buffer.
    pub cet1_buffer_requirement: T,
    pub leverage_buffer_requirement: T,
    /// Additional CET1 as a share of RWA needed to fill the buffer after
    /// meeting the CET1, Tier 1 and total capital minima.
    pub cet1_shortfall: T,
    pub tier1_shortfall: T,
    pub total_capital_shortfall: T,
    pub leverage_shortfall: T,
    /// Required earnings conservation under the applicable buffer schedules.
    /// A zero-width buffer adds no distribution constraint. Minimum breaches
    /// are still reported separately and may require supervisory action.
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

// Bank-specific weights can produce fractional basis points (RBC30.13).
// With four rates up to 100%, 10^14 keeps all quarter units exactly within
// binary64's 53-bit significand. Never snap a rate that fails to round-trip.
const RATE_SCALE: f64 = 1e14;

fn quoted_units(rate: f64) -> Option<f64> {
    let units = (rate * RATE_SCALE).round();
    (units / RATE_SCALE == rate).then_some(units)
}

// Preserve the low product bits for strict comparisons of nearby tranche
// endpoints. Quoted decimal rates are exact only on a successful round trip.
pub(crate) fn rate_units(rate: f64) -> ScaledJetCoeff {
    if let Some(units) = quoted_units(rate) {
        ScaledJetCoeff::from_f64(units)
    } else {
        ScaledJetCoeff::from_f64(rate) * RATE_SCALE
    }
}

#[derive(Clone, Copy)]
enum BufferUnits {
    Quoted(f64),
    Weighted(ScaledJetCoeff),
}

impl BufferUnits {
    fn new<T: Real>(rates: &[T], scale: f64) -> Self {
        let quoted = rates
            .iter()
            .try_fold(0., |s, x| Some(s + quoted_units(x.val())?));
        match quoted {
            Some(total) => Self::Quoted(total * scale),
            None => Self::Weighted(
                rates
                    .iter()
                    .fold(ScaledJetCoeff::ZERO, |s, x| s + rate_units(x.val()))
                    * scale,
            ),
        }
    }

    // All four quoted rates fit exactly even in quarter units. Keep the
    // low parts of exposure-weighted fractions through the final rounding.
    fn endpoint(self, minimum: f64, share: f64) -> f64 {
        match self {
            Self::Quoted(units) => (minimum * RATE_SCALE + units * share) / RATE_SCALE,
            Self::Weighted(units) => ((rate_units(minimum) + units * share) / RATE_SCALE).to_f64(),
        }
    }
}

struct ConservationBuffer<T> {
    rate: T,
    units: BufferUnits,
}

impl<T: Real> ConservationBuffer<T> {
    fn risk(rates: [T; 4]) -> Self {
        let units = BufferUnits::new(&rates, 1.);
        let mut rate = T::from_f64(units.endpoint(0., 1.));
        if T::derivative_order() > 0 {
            // At most two active terms already sum with one rounding.
            let sum = if rates
                .iter()
                .filter(|x| x.has_nonzero_derivative_lanes())
                .nth(2)
                .is_some()
            {
                T::sum_products(&rates.map(|x| (ScaledJetCoeff::from_f64(1.), [x])))
            } else {
                rates.into_iter().fold(T::zero(), |a, b| a + b)
            };
            rate += sum - sum.val();
        }
        Self { rate, units }
    }

    fn leverage(gsib: T) -> Self {
        Self {
            rate: gsib * 0.5,
            units: BufferUnits::new(&[gsib], 0.5),
        }
    }

    fn limit(&self, ratio: T, minimum: f64) -> (T, T, f64) {
        let threshold = |quartile: f64| self.units.endpoint(minimum, 0.25 * quartile);
        let top = threshold(4.);
        let conservation = if self.rate.val() == 0. || ratio.val() > top {
            0.
        } else if ratio.val() <= threshold(1.) {
            1.
        } else if ratio.val() <= threshold(2.) {
            0.8
        } else if ratio.val() <= threshold(3.) {
            0.6
        } else {
            0.4
        };
        // Retain the width's tangent without scaling derivative lanes.
        let requirement = T::from_f64(top) + (self.rate - T::from_f64(self.rate.val()));
        (
            requirement,
            (requirement - ratio).max_val(T::zero()),
            conservation,
        )
    }
}

/// Evaluate capital ratios, buffer headroom and RBC30/LEV40 distribution limits.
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
    let risk = ConservationBuffer::risk([
        spec.capital_conservation_buffer,
        spec.countercyclical_buffer,
        spec.gsib_buffer.max_val(spec.dsib_buffer),
        spec.pillar2_buffer,
    ]);
    // RBC30.4 excludes CET1 already needed to satisfy either broader minimum.
    // A unit of fresh CET1 increases all three ratios by the same amount.
    let (cet1_requirement, cet1_gap, cet1_limit) = risk.limit(cet1_ratio, CET1_MINIMUM);
    let (_, tier1_gap, tier1_limit) = risk.limit(tier1_ratio, TIER1_MINIMUM);
    let (_, total_gap, total_limit) = risk.limit(total_capital_ratio, TOTAL_MINIMUM);
    let cet1_shortfall = cet1_gap.max_val(tier1_gap).max_val(total_gap);
    let tier1_shortfall = (T::from_f64(TIER1_MINIMUM) - tier1_ratio).max_val(T::zero());
    let total_shortfall = (T::from_f64(TOTAL_MINIMUM) - total_capital_ratio).max_val(T::zero());

    // LEV40.2–40.4 apply the stricter risk-based or G-SIB leverage constraint.
    let (leverage_requirement, leverage_shortfall, leverage_limit) =
        ConservationBuffer::leverage(spec.gsib_buffer).limit(leverage_ratio, LEVERAGE_MINIMUM);
    let conservation_ratio = T::from_f64(
        cet1_limit
            .max(tier1_limit)
            .max(total_limit)
            .max(leverage_limit),
    );
    let maximum_distribution_ratio = T::one() - conservation_ratio;
    let maximum_distribution = spec.distributable_earnings * maximum_distribution_ratio;
    let report = CapitalBufferReport {
        cet1_ratio,
        tier1_ratio,
        total_capital_ratio,
        leverage_ratio,
        bank_specific_buffer: risk.rate,
        cet1_buffer_requirement: cet1_requirement,
        leverage_buffer_requirement: leverage_requirement,
        cet1_shortfall,
        tier1_shortfall,
        total_capital_shortfall: total_shortfall,
        leverage_shortfall,
        conservation_ratio,
        maximum_distribution_ratio,
        maximum_distribution,
        cet1_buffer_breached: cet1_shortfall.val() > 0.,
        leverage_buffer_breached: leverage_shortfall.val() > 0.,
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
