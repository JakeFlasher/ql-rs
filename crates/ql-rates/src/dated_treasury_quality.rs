//! Single-notice, single-delivery quality selection in a common one-factor Gaussian rate model.
use crate::{DatedGsrError, DatedGsrModel};
use ql_ad::ScaledJetCoeff as Wide;
use ql_curves::{CashflowDiscount, DatedCashflowError, YieldTermStructure};
use ql_instruments::{DatedFixedBondError, DatedTreasuryFuture};
use ql_math::gaussian_envelope::{
    GaussianEnvelopeError, GaussianEnvelopeOptions, GaussianEnvelopeResult,
    GaussianExponentialProfile, gaussian_lower_envelope,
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
    pub envelope: GaussianEnvelopeResult,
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
                let nominal = Wide::from_f64(cash.amount) / face * 100. * p / p_d
                    * Wide::from_log_product(1., exponent);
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
            envelope: gaussian_lower_envelope(&self.profiles, options)?,
        })
    }
}

// For h=G(θ,t)−G(θ,D), loading=h√V and the cash-measure mean has
// convexity multiplier exp[−h(μ_RN+G(θ,D)V)]. Under Q^D that multiplier is one.
fn notice_moments(
    model: &DatedGsrModel,
    th: f64,
    d: f64,
    measure: TreasuryQualityMeasure,
) -> Result<(Wide, Wide), TreasuryQualityError> {
    let starts = std::iter::once(0.).chain(model.step_times().iter().copied());
    let max_sigma = starts
        .clone()
        .zip(model.volatilities())
        .take_while(|(t, _)| *t < th)
        .map(|(_, x)| *x)
        .fold(0., f64::max);
    if max_sigma == 0. {
        return Ok((Wide::ZERO, Wide::ZERO));
    }
    let mut v = model.state_variance(th);
    let cash = measure == TreasuryQualityMeasure::CashAccount;
    let mu = |m: &DatedGsrModel| {
        if cash {
            m.expectation_rn(0., 0., th)
        } else {
            0.
        }
    };
    let mut drift = mu(model);
    let mut scale = 1.;
    if !v.is_normal() || !drift.is_finite() {
        // V can underflow even when its standard deviation is representable.
        // Reuse the model integrals at unit volatility, not a second rate model.
        scale = max_sigma;
        let sigmas = starts
            .zip(model.volatilities())
            .map(|(start, s)| if start < th { s / scale } else { 0. })
            .collect();
        let m = model.with_volatilities(sigmas)?;
        v = m.state_variance(th);
        drift = mu(&m);
    }
    if v <= 0. || !v.is_finite() || drift < 0. || !drift.is_finite() {
        return Err(TreasuryQualityError::Numerical);
    }
    let shift = if cash {
        (Wide::from_f64(drift) + Wide::from_f64(v) * model.g_factor(th, d)) * scale * scale
    } else {
        Wide::ZERO
    };
    Ok((Wide::from_f64(v.sqrt()) * scale, shift))
}
