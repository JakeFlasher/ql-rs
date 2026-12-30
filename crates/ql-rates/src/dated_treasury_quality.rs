//! Single-notice, single-delivery quality selection in a common one-factor Gaussian rate model.
use crate::dated_treasury_physical::forward_points;
use crate::{DatedGsrError, DatedGsrModel};
use ql_ad::ScaledJetCoeff as Wide;
use ql_curves::{CashflowDiscount, DatedCashflowError, YieldTermStructure};
use ql_instruments::{DatedFixedBondError, DatedTreasuryFuture};
use ql_math::gaussian_envelope::{
    GaussianEnvelopeError, GaussianEnvelopeOptions, GaussianEnvelopeResult,
    GaussianExponentialProfile,
};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreasuryQualityMeasure {
    /// Money-market measure: ideal continuously margined futures reference quote.
    CashAccount,
    /// Delivery-bond measure: forward on the CTD index, not the physical
    /// fixed-quote contract when the deliverables have unequal conversion factors.
    DeliveryForward,
}

#[derive(Debug, Error)]
pub enum TreasuryQualityError {
    #[error("notice must be on or after valuation and no later than delivery")]
    InvalidDates,
    #[error("no declared issue is eligible on this delivery date")]
    NoEligibleIssues,
    #[error("delivered nominal cash must be nonnegative and not identically zero")]
    InvalidCash,
    #[error("inconsistent model and discount clocks or unrepresentable price profile")]
    Numerical,
    #[error(transparent)]
    Bond(#[from] DatedFixedBondError),
    #[error(transparent)]
    Model(#[from] DatedGsrError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Envelope(#[from] GaussianEnvelopeError),
}

#[derive(Debug)]
pub struct TreasuryQualityPrice {
    pub measure: TreasuryQualityMeasure,
    /// Stable eligible IDs, in the same order as the individual profile means.
    pub bond_ids: Vec<u32>,
    /// All amounts are adjusted clean price points per 100; the selection
    /// discount compares to the cheapest single-issue mean under this measure.
    /// Bounds include cash conversion and integration for the supplied market
    /// discounts, accrued interest and computed model loadings and convexities.
    pub envelope: GaussianEnvelopeResult,
}

// Preserve each nominal mean through face conversion and discounting.
// Public profiles keep their original one-term-per-payment layout.
#[derive(Debug, Default)]
pub(crate) struct NominalCash {
    pub(crate) means: Vec<Wide>,
    pub(crate) radius: Wide,
}

/// Adjusted clean issue prices in one shared standard-normal state at notice.
/// Coefficients and loadings price the cash to which the delivery buyer is entitled;
/// no stochastic issue basis, alternative delivery date or exchange rounding is assumed.
#[derive(Debug)]
pub struct PreparedTreasuryQuality {
    measure: TreasuryQualityMeasure,
    notice: Date,
    delivery: Date,
    delivery_discount: f64,
    contract_face: f64,
    ids: Vec<u32>,
    conversion_factors: Vec<f64>,
    profiles: Vec<GaussianExponentialProfile>,
    nominal_profiles: Vec<GaussianExponentialProfile>,
    pub(crate) cash: Vec<NominalCash>,
}

impl PreparedTreasuryQuality {
    /// Uses the model reference date as valuation and the supplied discount
    /// clock for all market discount ratios. Only explicitly eligible issues
    /// are included; the model's configured standardizing numeraire is not
    /// the pricing measure of a margined futures quote.
    pub fn new<C: YieldTermStructure<f64> + ?Sized>(
        contract: &DatedTreasuryFuture,
        model: &DatedGsrModel,
        common_curve: &C,
        curve_clock: &DayCounter,
        notice: Date,
        delivery: Date,
        measure: TreasuryQualityMeasure,
    ) -> Result<Self, TreasuryQualityError> {
        let as_of = model.reference_date();
        if notice < as_of || delivery < notice {
            return Err(TreasuryQualityError::InvalidDates);
        }
        let eligible = || {
            contract
                .deliverables()
                .iter()
                .filter(|b| b.delivery_dates.binary_search(&delivery).is_ok())
        };
        if eligible().next().is_none() {
            return Err(TreasuryQualityError::NoEligibleIssues);
        }
        let th = model.time_from_reference(notice)?;
        let d = model.time_from_reference(delivery)?;
        let dfs = CashflowDiscount::new(common_curve, curve_clock, as_of)?;
        let p_d = dfs.at(delivery)?;
        if d < th || (d == th && delivery != notice && p_d != dfs.at(notice)?) {
            return Err(TreasuryQualityError::Numerical);
        }
        let (sd, shift) = notice_moments(model, th, d, measure)?;
        let decay = if sd.is_zero() {
            0.
        } else {
            model.mean_reversion_decay(th, d)
        };
        let mut book = Self {
            measure,
            notice,
            delivery,
            delivery_discount: p_d,
            contract_face: contract.contract_face(),
            ids: vec![],
            conversion_factors: vec![],
            profiles: vec![],
            nominal_profiles: vec![],
            cash: vec![],
        };
        for issue in eligible() {
            let face = issue.bond.outstanding_face(delivery)?;
            let cf = issue.conversion_factor;
            let nominal_constant = -issue.bond.accrued_per_100(delivery)?;
            let constant = nominal_constant / cf;
            if !constant.is_finite() {
                return Err(TreasuryQualityError::Numerical);
            }
            let mut terms = Vec::new();
            let mut nominal_terms = Vec::new();
            let mut precise = NominalCash::default();
            for cash in issue.bond.entitled_cashflows(delivery)? {
                if cash.amount < 0. {
                    return Err(TreasuryQualityError::InvalidCash);
                }
                if cash.amount == 0. {
                    continue;
                }
                let t = model.time_from_reference(cash.payment_date)?;
                let p = dfs.at(cash.payment_date)?;
                if t < d || (t == d && p != p_d) {
                    return Err(TreasuryQualityError::Numerical);
                }
                // G(θ,t)−G(θ,D) = A(θ,D)G(D,t); subtraction can erase a short last interval.
                let h = if sd.is_zero() || t == d {
                    Wide::ZERO
                } else {
                    let after = model.g_factor(d, t);
                    if !after.is_finite() || after <= 0. || !decay.is_finite() || decay <= 0. {
                        return Err(TreasuryQualityError::Numerical);
                    }
                    Wide::from_f64(decay) * after
                };
                let loading = (h * sd).to_f64();
                let exponent = -(h * shift).to_f64();
                let (nominal, loss) = forward_points(cash.amount, face, p, p_d, exponent);
                precise.means.push(nominal);
                precise.radius = precise.radius + loss;
                let mean = (nominal / cf).to_f64();
                let nominal_mean = nominal.to_f64();
                if !loading.is_finite()
                    || loading < 0.
                    || !nominal_mean.is_finite()
                    || nominal_mean <= 0.
                    || !mean.is_finite()
                    || mean <= 0.
                    || (loading == 0. && !(h * sd).is_zero())
                {
                    return Err(TreasuryQualityError::Numerical);
                }
                terms.push((mean, loading));
                nominal_terms.push((nominal_mean, loading));
            }
            if terms.is_empty() {
                return Err(TreasuryQualityError::InvalidCash);
            }
            book.nominal_profiles.push(GaussianExponentialProfile {
                constant: nominal_constant,
                terms: nominal_terms,
            });
            book.cash.push(precise);
            book.ids.push(issue.bond_id);
            book.conversion_factors.push(cf);
            book.profiles
                .push(GaussianExponentialProfile { constant, terms });
        }
        Ok(book)
    }

    pub fn measure(&self) -> TreasuryQualityMeasure {
        self.measure
    }
    pub fn notice(&self) -> Date {
        self.notice
    }
    pub fn delivery(&self) -> Date {
        self.delivery
    }
    /// P(valuation, delivery), not a reporting-date or issue-specific repo discount.
    pub fn delivery_discount(&self) -> f64 {
        self.delivery_discount
    }
    pub fn contract_face(&self) -> f64 {
        self.contract_face
    }
    pub fn bond_ids(&self) -> &[u32] {
        &self.ids
    }
    pub fn conversion_factors(&self) -> &[f64] {
        &self.conversion_factors
    }
    /// Nominal clean state prices per 100 delivered face, before conversion-factor
    /// division. Use these for invoice cash; undoing a rounded adjusted price is lossy.
    pub fn nominal_profiles(&self) -> &[GaussianExponentialProfile] {
        &self.nominal_profiles
    }
    /// Adjusted clean states with terms mean·exp(−loading·z−loading²/2).
    pub fn profiles(&self) -> &[GaussianExponentialProfile] {
        &self.profiles
    }

    /// Price the minimum *inside* the chosen expectation. No derivative of a tied
    /// extremum, discrete variation margin, timing or wildcard optionality is implied.
    pub fn price(
        &self,
        options: GaussianEnvelopeOptions,
    ) -> Result<TreasuryQualityPrice, TreasuryQualityError> {
        Ok(TreasuryQualityPrice {
            measure: self.measure,
            bond_ids: self.ids.clone(),
            envelope: self.adjusted_envelope(options)?,
        })
    }
}

// A common multiplier cancels from the standardized state. Restrict it
// to the active segments so a later volatility cannot erase an early shock.
fn scaled_interval(
    model: &DatedGsrModel,
    from: f64,
    to: f64,
) -> Result<Option<(DatedGsrModel, f64)>, TreasuryQualityError> {
    let steps = model.step_times().partition_point(|&t| t <= from)
        ..=model.step_times().partition_point(|&t| t < to);
    let mut sigmas = model.volatilities().to_vec();
    let scale = sigmas[steps.clone()].iter().copied().fold(0., f64::max);
    if scale == 0. {
        return Ok(None);
    }
    for (i, s) in sigmas.iter_mut().enumerate() {
        *s = if steps.contains(&i) { *s / scale } else { 0. };
    }
    Ok(Some((model.with_volatilities(sigmas)?, scale)))
}

pub(crate) fn interval_width(
    model: &DatedGsrModel,
    from: f64,
    to: f64,
) -> Result<Wide, TreasuryQualityError> {
    if to <= from {
        return Ok(Wide::ZERO);
    }
    let sd = model.deviation(from, to);
    if sd.is_normal() {
        return Ok(Wide::from_f64(sd));
    }
    // Even the unsquared deviation can round to zero before a large
    // G-factor restores a representable loading.
    let Some((unit, scale)) = scaled_interval(model, from, to)? else {
        return Ok(Wide::ZERO);
    };
    let sd = unit.deviation(from, to);
    if !sd.is_normal() {
        return Err(TreasuryQualityError::Numerical);
    }
    Ok(Wide::from_f64(sd) * scale)
}

// For h=G(θ,t)−G(θ,D), loading=h√V and the cash-measure mean has
// convexity multiplier exp[−h(μ_RN+G(θ,D)V)]. Under Q^D that multiplier is one.
fn notice_moments(
    model: &DatedGsrModel,
    th: f64,
    d: f64,
    measure: TreasuryQualityMeasure,
) -> Result<(Wide, Wide), TreasuryQualityError> {
    if th <= 0. || measure == TreasuryQualityMeasure::DeliveryForward {
        return Ok((interval_width(model, 0., th)?, Wide::ZERO));
    }
    let mut v = model.state_variance(th);
    let mut drift = model.expectation_rn(0., 0., th);
    let mut scale = 1.;
    if !v.is_normal() || !drift.is_finite() {
        let Some((unit, s)) = scaled_interval(model, 0., th)? else {
            return Ok((Wide::ZERO, Wide::ZERO));
        };
        v = unit.state_variance(th);
        drift = unit.expectation_rn(0., 0., th);
        scale = s;
    }
    if v <= 0. || !v.is_finite() || drift < 0. || !drift.is_finite() {
        return Err(TreasuryQualityError::Numerical);
    }
    let shift = (Wide::from_f64(drift) + Wide::from_f64(v) * model.g_factor(th, d)) * scale * scale;
    Ok((Wide::from_f64(v.sqrt()) * scale, shift))
}
