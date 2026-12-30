use crate::calendar::ChinaExchangeCalendar;
use crate::cashflows::rate_at;
use crate::contract::{Currency, Venue};
use crate::errors::CbMarketError;
use ql_credit::SurvivalProbabilityCurve;
use ql_curves::{DiscountCurve, YieldTermStructure};
use ql_instruments::DividendSchedule;
use ql_math::{brent_solve, norm_cdf};
use ql_time::Date;
use ql_vol::{AdEssviSurface, AdSabrSmile, AdSviSmile};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum EquityVolSmileSource {
    Flat(f64),
    Svi(#[serde(with = "svi_serde")] AdSviSmile<f64>),
    Sabr(#[serde(with = "sabr_serde")] AdSabrSmile<f64>),
    Essvi {
        #[serde(with = "essvi_serde")]
        surface: AdEssviSurface<f64>,
        expiry: f64,
    },
}

impl EquityVolSmileSource {
    fn validate(&self) -> Result<(), CbMarketError> {
        let valid = match self {
            Self::Flat(v) => v.is_finite() && *v >= 0.0,
            Self::Svi(s) => {
                AdSviSmile::try_new(s.forward, s.expiry, s.a, s.b, s.rho, s.m, s.sigma).is_ok()
            }
            Self::Sabr(s) => {
                AdSabrSmile::try_new(s.forward, s.expiry, s.alpha, s.beta, s.rho, s.nu).is_ok()
            }
            Self::Essvi { surface, expiry } => {
                expiry.is_finite()
                    && *expiry > 0.0
                    && !surface.slices.is_empty()
                    && surface.slices.iter().all(|s| {
                        s.forward.is_finite()
                            && s.forward > 0.0
                            && s.expiry.is_finite()
                            && s.expiry > 0.0
                            && s.theta.is_finite()
                            && s.theta >= 0.0
                            && s.psi.is_finite()
                            && s.psi >= 0.0
                            && s.rho.is_finite()
                            && s.rho.abs() < 1.0
                    })
                    && surface.slices.windows(2).all(|w| w[0].expiry < w[1].expiry)
            }
        };
        if !valid {
            return Err(CbMarketError::InvalidMarketInput(
                "equity smile parameters are outside their finite domain".into(),
            ));
        }
        Ok(())
    }

    /// Single SVI slices extend with constant annual variance; SABR uses the
    /// requested tenor and eSSVI interpolates tenors with flat-vol end tails.
    pub fn implied_vol_at(&self, time: f64, strike: f64) -> Result<f64, CbMarketError> {
        self.validate()?;
        if !strike.is_finite() || strike <= 0.0 {
            return Err(CbMarketError::InvalidMarketInput(
                "invalid volatility strike".into(),
            ));
        }
        if !time.is_finite() || time < 0.0 {
            return Err(CbMarketError::InvalidMarketInput(
                "volatility query time must be finite and non-negative".into(),
            ));
        }
        self.vol_at_validated_strike(strike, Some(time))
    }

    pub fn implied_vol_at_strike(&self, strike: f64) -> Result<f64, CbMarketError> {
        self.validate()?;
        if !strike.is_finite() || strike <= 0.0 {
            return Err(CbMarketError::InvalidMarketInput(
                "volatility strike must be finite and positive".into(),
            ));
        }
        self.vol_at_validated_strike(strike, None)
    }

    fn vol_at_validated_strike(
        &self,
        strike: f64,
        time: Option<f64>,
    ) -> Result<f64, CbMarketError> {
        let volatility = match self {
            Self::Flat(volatility) => *volatility,
            Self::Svi(smile) => smile.vol(strike),
            Self::Sabr(smile) => {
                let mut smile = *smile;
                // Hagan's time correction has a genuine t=0 limit.
                smile.expiry = time.unwrap_or(smile.expiry);
                smile.vol(strike)
            }
            Self::Essvi { surface, expiry } => {
                let expiry = time.map_or(*expiry, |t| {
                    t.clamp(
                        surface.slices[0].expiry,
                        surface.slices[surface.slices.len() - 1].expiry,
                    )
                });
                surface.implied_vol(expiry, strike)
            }
        };
        if !volatility.is_finite() || volatility < 0.0 {
            let reason = if time.is_some() && matches!(self, Self::Sabr(_)) {
                "invalid SABR query"
            } else {
                "implied volatility must be finite and non-negative"
            };
            return Err(CbMarketError::InvalidMarketInput(reason.into()));
        }
        Ok(volatility)
    }

    pub fn to_jdcev_skew_params(
        &self,
        spot: f64,
        conversion_price: f64,
        hazard_equity_elasticity: f64,
    ) -> Result<(f64, JdcevParams), CbMarketError> {
        if !spot.is_finite() || spot <= 0.0 || !hazard_equity_elasticity.is_finite() {
            return Err(CbMarketError::InvalidMarketInput(
                "spot and hazard/equity elasticity must be finite and in domain".into(),
            ));
        }
        if conversion_price.is_nan() {
            return Err(CbMarketError::InvalidMarketInput(
                "conversion price must not be NaN".into(),
            ));
        }
        let base_strike = if conversion_price > 0.0 {
            conversion_price
        } else {
            spot
        };
        let base_vol = self.implied_vol_at_strike(base_strike)?;
        let lower_strike = spot * 0.99;
        let upper_strike = spot * 1.01;
        let lower_vol = self.implied_vol_at_strike(lower_strike)?;
        let upper_vol = self.implied_vol_at_strike(upper_strike)?;
        let beta = if lower_vol > 0.0 && upper_vol > 0.0 {
            ((upper_vol.ln() - lower_vol.ln()) / (upper_strike.ln() - lower_strike.ln()))
                .clamp(-2.0, 1.0)
        } else {
            0.0
        };
        let params = JdcevParams {
            cev_exponent: beta,
            hazard_equity_elasticity,
            reference_spot: spot,
            ..JdcevParams::default()
        };
        params.validate()?;
        Ok((base_vol, params))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CurveSnapshot {
    pub times: Vec<f64>,
    pub values: Vec<f64>,
    pub extrapolation: CurveExtrapolation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CurveExtrapolation {
    FlatForward,
    Reject,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiscountCurveSnapshot {
    pub reference_date: Date,
    pub times: Vec<f64>,
    pub discounts: Vec<f64>,
    pub extrapolation: CurveExtrapolation,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CreditCurveSnapshot {
    pub reference_date: Date,
    pub pillar_times: Vec<f64>,
    pub hazard_rates: Vec<f64>,
    pub recovery_rate: f64,
    pub extrapolation: CurveExtrapolation,
}

/// Input data for a structural (Merton/Black--Cox) credit calibration.  The
/// equity value is inferred from the stock price and common-share count, while
/// the debt face value supplies the structural default barrier.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StructuralCreditBridgeSpec {
    pub reference_date: Date,
    pub spot: f64,
    pub common_shares_outstanding: f64,
    pub equity_volatility: f64,
    pub debt_face_value: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub recovery_rate: f64,
    pub tenor_grid: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StructuralCreditBridgeReport {
    pub market_equity_value: f64,
    pub implied_asset_value: f64,
    pub implied_asset_volatility: f64,
    pub merton_distance_to_default: f64,
    pub merton_default_probability: f64,
    /// One when the initial asset value has already reached the barrier.
    pub black_cox_first_passage_default_probability: f64,
    /// Annualized cumulative hazard with a minimum survival of 1e-12.
    pub implied_hazard_rate: f64,
    pub implied_credit_spread: f64,
    pub implied_jdcev_credit_elasticity: f64,
    pub credit_curve: CreditCurveSnapshot,
    pub jdcev_params: JdcevParams,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EquityVolSnapshot {
    pub valuation_date: Date,
    pub spot: f64,
    pub flat_volatility: f64,
    pub min_time: f64,
    pub max_time: f64,
}

/// Cross-currency conversion and quanto adjustments for equity-linked bonds.
///
/// Rates are expressed in the bond (domestic) currency unless explicitly
/// labelled as foreign.  The fixed and spot FX quotations are bond-currency
/// units per unit of equity currency.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossCurrencyTerms {
    /// Contractual exchange rate in bond-currency units per equity-currency unit.
    pub fixed_fx_rate: f64,
    /// Current spot exchange rate in bond-currency units per equity-currency unit.
    pub spot_fx_rate: f64,
    /// Annualized FX volatility.
    pub fx_volatility: f64,
    /// Equity/FX return correlation.
    pub fx_equity_correlation: f64,
    /// Foreign (equity-currency) continuously compounded risk-free rate.
    pub foreign_interest_rate: f64,
    /// Whether conversion parity floats with spot FX.
    pub floating_fx_parity: bool,
}

impl CrossCurrencyTerms {
    pub fn validate(&self) -> Result<(), CbMarketError> {
        if !self.fixed_fx_rate.is_finite()
            || self.fixed_fx_rate <= 0.0
            || !self.spot_fx_rate.is_finite()
            || self.spot_fx_rate <= 0.0
            || !self.fx_volatility.is_finite()
            || self.fx_volatility < 0.0
            || !self.fx_equity_correlation.is_finite()
            || !(-1.0..=1.0).contains(&self.fx_equity_correlation)
            || !self.foreign_interest_rate.is_finite()
        {
            return Err(CbMarketError::InvalidMarketInput(
                "cross-currency terms are outside their finite domain".into(),
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn parity_fx_multiplier(&self) -> f64 {
        if self.floating_fx_parity {
            self.spot_fx_rate / self.fixed_fx_rate
        } else {
            1.0
        }
    }

    #[inline]
    pub fn effective_volatility(&self, equity_vol: f64) -> f64 {
        self.parity_volatility(equity_vol)
    }

    pub(crate) fn parity_volatility<T: ql_ad::Real>(&self, equity_vol: T) -> T {
        if !self.floating_fx_parity {
            return equity_vol.max_val(T::zero());
        }
        let rho = self.fx_equity_correlation;
        let fx = self.fx_volatility;
        if rho == -1. && equity_vol.val() != fx {
            return (equity_vol - fx).abs();
        }
        // Normalize only where squaring risks range loss. For negative
        // correlation use (x−y)² + 2(1+ρ)xy to retain a nearly exact hedge.
        let size = equity_vol.val().abs().max(fx);
        let scale = if size > 0. && !(1e-150..=1e150).contains(&size) {
            size
        } else {
            1.
        };
        let x = equity_vol / scale;
        let y = fx / scale;
        let variance = if rho < 0. {
            let diff = x - y;
            diff * diff + x * (2. * (1. + rho)) * y
        } else {
            x * x + y * y + x * (2. * rho) * y
        };
        variance.max_val(T::zero()).sqrt() * scale
    }

    #[inline]
    pub fn effective_carry_adjustment(&self, domestic_rate: f64, equity_vol: f64) -> f64 {
        self.quanto_carry(domestic_rate, equity_vol)
    }

    pub(crate) fn quanto_carry<T: ql_ad::Real>(&self, domestic_rate: T, equity_vol: T) -> T {
        if self.floating_fx_parity {
            T::zero()
        } else {
            (domestic_rate - self.foreign_interest_rate)
                + equity_vol * self.fx_equity_correlation * self.fx_volatility
        }
    }
}

/// Ayache-Forsyth-Vetzal (2003) / Andersen-Buffum (2004) JDCEV local volatility
/// and equity-linked default intensity parameters:
/// - Local volatility: `sigma(t, S) = sigma_0 * (S / S_0)^cev_exponent`
/// - Local hazard rate: `lambda(t, S) = lambda_0(t) * (S / S_0)^hazard_equity_elasticity`
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct JdcevParams {
    pub cev_exponent: f64,
    pub hazard_equity_elasticity: f64,
    pub reference_spot: f64,
    pub max_local_volatility: f64,
    pub max_local_hazard: f64,
    pub compensate_default_drift: bool,
}

impl Default for JdcevParams {
    fn default() -> Self {
        Self {
            cev_exponent: 0.0,
            hazard_equity_elasticity: 0.0,
            reference_spot: 100.0,
            max_local_volatility: 5.0,
            max_local_hazard: 50.0,
            compensate_default_drift: true,
        }
    }
}

impl JdcevParams {
    pub fn validate(&self) -> Result<(), CbMarketError> {
        if !self.cev_exponent.is_finite()
            || !self.hazard_equity_elasticity.is_finite()
            || !self.reference_spot.is_finite()
            || self.reference_spot <= 0.0
            || !self.max_local_volatility.is_finite()
            || self.max_local_volatility <= 0.0
            || !self.max_local_hazard.is_finite()
            || self.max_local_hazard <= 0.0
        {
            return Err(CbMarketError::InvalidMarketInput(
                "JDCEV parameters must be finite and within domain".into(),
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn local_volatility(&self, spot: f64, base_sigma: f64) -> f64 {
        self.local_power(
            spot,
            base_sigma,
            self.cev_exponent,
            self.max_local_volatility,
        )
    }

    #[inline]
    pub fn local_hazard(&self, spot: f64, base_hazard: f64) -> f64 {
        self.local_power(
            spot,
            base_hazard,
            self.hazard_equity_elasticity,
            self.max_local_hazard,
        )
    }

    pub(crate) fn local_power<T: ql_ad::Real>(
        &self,
        spot: T,
        base: T,
        exponent: f64,
        cap: f64,
    ) -> T {
        use ql_ad::{Jet2Term, ScaledJetCoeff};
        if !cap.is_finite() || cap <= 0.0 || !exponent.is_finite() {
            return T::from_f64(f64::NAN);
        }
        let base = base.max_val(T::zero());
        let limit = T::from_f64(cap);
        if exponent == 0.0 {
            return base.min_val(limit);
        }
        let ratio = (spot.max_val(T::from_f64(1e-12)) / self.reference_spot.max(1e-12))
            .max_val(T::from_f64(1e-4))
            .min_val(T::from_f64(1e4));
        let factor = ratio.powf(exponent);
        if factor.val().is_normal() {
            return (base * factor).min_val(limit);
        }
        // Keep the sensitivity to the base at zero. The power can overflow
        // or underflow before either the price or a seeded derivative does.
        let log = exponent * ratio.val().ln();
        let value = ScaledJetCoeff::from_log_product(base.val(), log);
        if value.to_f64() > cap {
            return limit;
        }
        let slope = ScaledJetCoeff::from_log_product(1.0, log);
        let cross = slope * exponent / ratio.val();
        let delta = value * exponent / ratio.val();
        T::lift_jet2(
            &[base, ratio],
            value.to_f64(),
            &Jet2Term {
                grad: [slope, delta],
                hess: [
                    [ScaledJetCoeff::ZERO, cross],
                    [cross, delta * (exponent - 1.0) / ratio.val()],
                ],
            },
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiscreteDividend {
    pub date: Date,
    pub amount: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LiquiditySnapshot {
    pub bid: Option<f64>,
    pub ask: Option<f64>,
    pub turnover: Option<f64>,
    pub quality_status: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConvertibleMarketSnapshot {
    pub valuation_date: Date,
    pub venue: Venue,
    pub currency: Currency,
    #[serde(with = "discount_curve_serde")]
    pub discount_curve: DiscountCurve<f64>,
    #[serde(with = "credit_curve_serde")]
    pub credit_curve: Option<SurvivalProbabilityCurve<f64>>,
    pub credit_recovery: Option<f64>,
    pub equity_surface: Option<EquityVolSnapshot>,
    /// Optional strike-dependent equity volatility source.  The legacy
    /// `equity_surface.flat_volatility` remains the default ATM/backbone
    /// volatility so callers that do not opt in retain bit-for-bit behavior.
    pub equity_smile: Option<EquityVolSmileSource>,
    pub spot: f64,
    pub dividends: Vec<DiscreteDividend>,
    pub borrow_curve: Option<CurveSnapshot>,
    pub liquidity: Option<LiquiditySnapshot>,
    pub cross_currency: Option<CrossCurrencyTerms>,
}

fn valid_nodes(times: &[f64], values: &[f64]) -> bool {
    !times.is_empty()
        && times.len() == values.len()
        && times.iter().all(|t| t.is_finite() && *t >= 0.0)
        && times.windows(2).all(|pair| pair[0] < pair[1])
        && values.iter().all(|v| v.is_finite())
}

fn valid_discount_nodes(times: &[f64], discounts: &[f64]) -> bool {
    valid_nodes(times, discounts) && times[0] > 0.0 && discounts.iter().all(|d| *d > 0.0)
}

fn valid_credit_nodes(times: &[f64], rates: &[f64]) -> bool {
    valid_nodes(times, rates) && times[0] > 0.0 && rates.iter().all(|h| *h >= 0.0)
}

impl CurveSnapshot {
    pub(crate) fn validate_nodes(&self) -> Result<(), CbMarketError> {
        if !valid_nodes(&self.times, &self.values) {
            return Err(CbMarketError::InvalidMarketInput(
                "borrow curve nodes must be finite and ordered".into(),
            ));
        }
        Ok(())
    }

    fn check_domain(&self, start: f64, end: f64) -> Result<(), CbMarketError> {
        self.validate_nodes()?;
        if self.extrapolation == CurveExtrapolation::Reject
            && (start < self.times[0] - 1e-12 || end > self.times[self.times.len() - 1] + 1e-12)
        {
            return Err(CbMarketError::InvalidMarketInput(
                "borrow curve extrapolation rejected".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn average_borrow_rate(&self, t_left: f64, t_right: f64) -> f64 {
        if !t_left.is_finite() || !t_right.is_finite() || t_left < 0.0 || t_right < t_left {
            return f64::NAN;
        }
        if self.check_domain(t_left, t_right).is_err() {
            return f64::NAN;
        }
        let query = |time| rate_at(&self.times, &self.values, time);
        if t_right == t_left {
            return query(t_left);
        }
        let midpoint_rate = |left: f64, right: f64| {
            let mid = 0.5 * (left + right);
            if mid > left && mid < right {
                query(mid)
            } else {
                query(left).midpoint(query(right))
            }
        };
        let mut left = t_left;
        let mut integral = 0.0;
        for right in interval_ends(&self.times, t_left, t_right) {
            integral += (right - left) * midpoint_rate(left, right);
            left = right;
        }
        interval_average(
            t_left,
            t_right,
            integral,
            &self.times,
            &self.values,
            midpoint_rate,
        )
    }
}

fn interval_ends(times: &[f64], start: f64, end: f64) -> impl Iterator<Item = f64> {
    times
        .iter()
        .copied()
        .filter(move |t| *t > start && *t < end)
        .chain(std::iter::once(end))
}

// The mean can fit even when its unnormalized integral does not.
fn interval_average(
    start: f64,
    end: f64,
    integral: f64,
    times: &[f64],
    rates: &[f64],
    mean: impl Fn(f64, f64) -> f64,
) -> f64 {
    let span = end - start;
    if integral.is_normal() || (integral == 0.0 && (span >= 1.0 || rates.iter().all(|r| *r == 0.0)))
    {
        return integral / span;
    }
    let wide = ql_ad::ScaledJetCoeff::from_f64;
    let mut total = wide(0.0);
    let mut left = start;
    for right in interval_ends(times, start, end) {
        total = total + wide(mean(left, right)) * (right - left);
        left = right;
    }
    (total / span).to_f64()
}

/// Immutable, zero-copy view over a discount curve.  The view owns only the
/// query policy; curve nodes remain borrowed from the market snapshot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiscountCurveView<'a> {
    pub reference_date: Date,
    pub min_time: f64,
    pub max_time: f64,
    pub extrapolation: CurveExtrapolation,
    curve: &'a DiscountCurve<f64>,
}

impl DiscountCurveView<'_> {
    fn validate_time(&self, time: f64) -> Result<(), CbMarketError> {
        if !valid_discount_nodes(&self.curve.times, &self.curve.discounts) {
            return Err(CbMarketError::InvalidMarketInput(
                "invalid discount nodes".into(),
            ));
        }
        if !time.is_finite() || time < 0.0 {
            return Err(CbMarketError::InvalidMarketInput(
                "discount query time must be finite and non-negative".into(),
            ));
        }
        if self.extrapolation == CurveExtrapolation::Reject
            && (time < self.min_time - 1e-12 || time > self.max_time + 1e-12)
        {
            return Err(CbMarketError::InvalidMarketInput(
                "discount curve extrapolation rejected".into(),
            ));
        }
        Ok(())
    }

    pub fn discount_factor(&self, time: f64) -> Result<f64, CbMarketError> {
        self.validate_time(time)?;
        let value = self.curve.discount_factor(time);
        if !value.is_finite() || value <= 0.0 {
            return Err(CbMarketError::InvalidMarketInput(
                "discount factor is not finite and positive".into(),
            ));
        }
        Ok(value)
    }

    pub fn zero_rate(&self, time: f64) -> Result<f64, CbMarketError> {
        self.validate_time(time)?;
        self.average_log_slope(0.0, time)
    }

    // Integrate node log-slopes directly: forming DF first loses short-tenor rates.
    // Equal endpoints use the outgoing slab, including at the first knot.
    fn average_log_slope(&self, left: f64, right: f64) -> Result<f64, CbMarketError> {
        let times = &self.curve.times;
        let discounts = &self.curve.discounts;
        let slope = |t| {
            let k = times.partition_point(|x| *x <= t);
            if k == 0 || times.len() == 1 {
                -discounts[0].ln() / times[0]
            } else {
                let k = k.min(times.len() - 1);
                ql_math::scaled_math::log_ratio(discounts[k - 1], discounts[k])
                    / (times[k] - times[k - 1])
            }
        };
        let rate = if right == left {
            slope(left)
        } else {
            let mut start = left;
            let mut average = 0.0;
            for end in times
                .iter()
                .copied()
                .filter(|t| *t > left && *t < right)
                .chain(std::iter::once(right))
            {
                average += ((end - start) / (right - left)) * slope(start);
                start = end;
            }
            average
        };
        if !rate.is_finite() {
            return Err(CbMarketError::InvalidMarketInput(
                "nonfinite discount slope".into(),
            ));
        }
        Ok(rate)
    }
}

/// Forward-rate view derived from a typed discount view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForwardCurveView<'a> {
    pub discount_view: DiscountCurveView<'a>,
}

impl ForwardCurveView<'_> {
    pub fn instantaneous_forward(
        &self,
        left_time: f64,
        right_time: f64,
    ) -> Result<f64, CbMarketError> {
        if !left_time.is_finite()
            || !right_time.is_finite()
            || left_time < 0.0
            || right_time < left_time
        {
            return Err(CbMarketError::InvalidMarketInput(
                "forward query times must be finite with 0 <= left <= right".into(),
            ));
        }
        self.discount_view.validate_time(left_time)?;
        self.discount_view.validate_time(right_time)?;
        self.discount_view.average_log_slope(left_time, right_time)
    }
}

/// Immutable credit/survival view.  A missing curve is an explicit risk-free
/// (zero-hazard, unit-survival) policy rather than an absent value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CreditCurveView<'a> {
    pub reference_date: Date,
    pub min_time: f64,
    pub max_time: f64,
    pub extrapolation: CurveExtrapolation,
    pub recovery_rate: f64,
    curve: Option<&'a SurvivalProbabilityCurve<f64>>,
}

impl CreditCurveView<'_> {
    fn validate_time(&self, time: f64) -> Result<(), CbMarketError> {
        if self
            .curve
            .is_some_and(|curve| !valid_credit_nodes(&curve.pillar_times, &curve.hazard_rates))
        {
            return Err(CbMarketError::InvalidMarketInput(
                "invalid credit nodes".into(),
            ));
        }
        if !time.is_finite() || time < 0.0 {
            return Err(CbMarketError::InvalidMarketInput(
                "credit query time must be finite and non-negative".into(),
            ));
        }
        if self.curve.is_some()
            && self.extrapolation == CurveExtrapolation::Reject
            && (time < self.min_time - 1e-12 || time > self.max_time + 1e-12)
        {
            return Err(CbMarketError::InvalidMarketInput(
                "credit curve extrapolation rejected".into(),
            ));
        }
        Ok(())
    }

    pub fn hazard_rate(&self, time: f64) -> Result<f64, CbMarketError> {
        self.validate_time(time)?;
        let hazard = self.curve.map_or(0.0, |curve| curve.hazard_rate(time));
        if !hazard.is_finite() || hazard < 0.0 {
            return Err(CbMarketError::InvalidMarketInput(
                "hazard rate must be finite and non-negative".into(),
            ));
        }
        Ok(hazard)
    }

    pub fn survival_probability(&self, time: f64) -> Result<f64, CbMarketError> {
        self.validate_time(time)?;
        let survival = self
            .curve
            .map_or(1.0, |curve| curve.survival_probability(time));
        if !survival.is_finite() || !(0.0..=1.0).contains(&survival) {
            return Err(CbMarketError::InvalidMarketInput(
                "survival probability must be finite and bounded".into(),
            ));
        }
        Ok(survival)
    }

    pub fn recovery_rate(&self) -> f64 {
        self.recovery_rate
    }
}

/// Strike-aware equity volatility view with optional quanto adjustment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EquityVolView<'a> {
    pub reference_date: Date,
    pub spot: f64,
    pub min_time: f64,
    pub max_time: f64,
    pub flat_volatility: f64,
    pub extrapolation: CurveExtrapolation,
    smile: Option<&'a EquityVolSmileSource>,
    cross_currency: Option<CrossCurrencyTerms>,
}

impl EquityVolView<'_> {
    pub fn implied_volatility(&self, time: f64, strike: f64) -> Result<f64, CbMarketError> {
        if !time.is_finite() || time < 0.0 {
            return Err(CbMarketError::InvalidMarketInput(
                "volatility query time must be finite and non-negative".into(),
            ));
        }
        if !strike.is_finite() || strike <= 0.0 {
            return Err(CbMarketError::InvalidMarketInput(
                "volatility strike must be finite and positive".into(),
            ));
        }
        if self.extrapolation == CurveExtrapolation::Reject
            && (time < self.min_time - 1e-12 || time > self.max_time + 1e-12)
        {
            return Err(CbMarketError::InvalidMarketInput(
                "equity volatility extrapolation rejected".into(),
            ));
        }
        let sigma = self.smile.map_or(Ok(self.flat_volatility), |smile| {
            smile.implied_vol_at(time, strike)
        })?;
        let sigma = self
            .cross_currency
            .map_or(sigma, |terms| terms.effective_volatility(sigma));
        if !sigma.is_finite() || sigma < 0.0 {
            return Err(CbMarketError::InvalidMarketInput(
                "implied volatility must be finite and non-negative".into(),
            ));
        }
        Ok(sigma)
    }
}

/// Borrow/carry view retaining the market snapshot as its only storage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BorrowCurveView<'a> {
    pub reference_date: Date,
    pub market: &'a ConvertibleMarketSnapshot,
}

impl BorrowCurveView<'_> {
    pub fn borrow_rate(&self, time: f64) -> Result<f64, CbMarketError> {
        self.market.borrow_rate(time)
    }

    pub fn effective_carry_drain(
        &self,
        time: f64,
        domestic_rate: f64,
        base_vol: f64,
    ) -> Result<f64, CbMarketError> {
        let carry = self.borrow_rate(time)?;
        if !domestic_rate.is_finite() || !base_vol.is_finite() || base_vol < 0.0 {
            return Err(CbMarketError::InvalidMarketInput(
                "carry inputs must be finite with non-negative volatility".into(),
            ));
        }
        if let Some(terms) = self.market.cross_currency {
            terms.validate()?;
        }
        let drain = carry
            + self.market.cross_currency.map_or(0.0, |terms| {
                terms.effective_carry_adjustment(domestic_rate, base_vol)
            });
        if !drain.is_finite() {
            return Err(CbMarketError::InvalidMarketInput(
                "nonfinite effective carry".into(),
            ));
        }
        Ok(drain)
    }
}

/// Borrowed dividend schedule view used by cashflow and carry consumers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DividendScheduleView<'a> {
    pub reference_date: Date,
    pub dividends: &'a [DiscreteDividend],
}

impl DividendScheduleView<'_> {
    fn validate(&self) -> Result<(), CbMarketError> {
        if self
            .dividends
            .iter()
            .any(|d| !d.amount.is_finite() || d.amount < 0.0 || d.date <= self.reference_date)
        {
            return Err(CbMarketError::InvalidMarketInput(
                "dividends must be future-dated, finite and non-negative".into(),
            ));
        }
        Ok(())
    }

    pub fn dividends_in_window(
        &self,
        start_date: Date,
        end_date: Date,
    ) -> Result<Vec<DiscreteDividend>, CbMarketError> {
        if end_date < start_date {
            return Err(CbMarketError::InvalidMarketInput(
                "dividend window end precedes start".into(),
            ));
        }
        self.validate()?;
        Ok(self
            .dividends
            .iter()
            .copied()
            .filter(|dividend| dividend.date >= start_date && dividend.date <= end_date)
            .collect())
    }

    pub fn present_value(
        &self,
        discount_view: &DiscountCurveView<'_>,
    ) -> Result<f64, CbMarketError> {
        if discount_view.reference_date != self.reference_date {
            return Err(CbMarketError::InvalidMarketInput(
                "dividend and discount reference dates must match".into(),
            ));
        }
        self.validate()?;
        let mut value = 0.0;
        for dividend in self.dividends {
            let days = i64::from(dividend.date.days()) - i64::from(self.reference_date.days());
            value += dividend.amount * discount_view.discount_factor(days as f64 / 365.0)?;
        }
        if !value.is_finite() {
            return Err(CbMarketError::InvalidMarketInput(
                "nonfinite dividend value".into(),
            ));
        }
        Ok(value)
    }
}

/// Immutable trading-calendar view with typed range errors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TradingCalendarView<'a> {
    pub reference_date: Date,
    pub calendar: &'a ChinaExchangeCalendar,
}

impl TradingCalendarView<'_> {
    pub fn is_trading_day(&self, date: Date) -> Result<bool, CbMarketError> {
        self.calendar
            .is_business_day(date)
            .map_err(|error| CbMarketError::InvalidMarketInput(error.to_string()))
    }

    pub fn trading_days_between(
        &self,
        start_date: Date,
        end_date: Date,
    ) -> Result<usize, CbMarketError> {
        if end_date < start_date {
            return Err(CbMarketError::InvalidMarketInput(
                "trading-day range end precedes start".into(),
            ));
        }
        self.calendar
            .business_days_between(start_date, end_date)
            .map_err(|error| CbMarketError::InvalidMarketInput(error.to_string()))
    }
}

/// China exchange daily limit and stock-loan policy view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StockLoanPriceLimitView {
    pub reference_date: Date,
    pub venue: Venue,
    pub daily_stock_price_limit_pct: f64,
    pub daily_suspension_probability: f64,
    pub max_borrow_rate: f64,
}

impl StockLoanPriceLimitView {
    pub fn try_new(
        reference_date: Date,
        venue: Venue,
        daily_stock_price_limit_pct: f64,
        daily_suspension_probability: f64,
        max_borrow_rate: f64,
    ) -> Result<Self, CbMarketError> {
        let view = Self {
            reference_date,
            venue,
            daily_stock_price_limit_pct,
            daily_suspension_probability,
            max_borrow_rate,
        };
        view.validate()?;
        Ok(view)
    }

    fn validate(&self) -> Result<(), CbMarketError> {
        if !(self.daily_stock_price_limit_pct > 0.0 && self.daily_stock_price_limit_pct <= 1.0)
            || !(0.0..=1.0).contains(&self.daily_suspension_probability)
            || !self.max_borrow_rate.is_finite()
            || self.max_borrow_rate < 0.0
        {
            return Err(CbMarketError::InvalidMarketInput(
                "stock-loan and price-limit parameters are outside their domain".into(),
            ));
        }
        Ok(())
    }

    pub fn clamp_daily_close(
        &self,
        reference_close: f64,
        candidate_close: f64,
    ) -> Result<f64, CbMarketError> {
        self.validate()?;
        if !reference_close.is_finite()
            || reference_close <= 0.0
            || !candidate_close.is_finite()
            || candidate_close <= 0.0
        {
            return Err(CbMarketError::InvalidMarketInput(
                "daily close values must be finite and positive".into(),
            ));
        }
        let lower = reference_close * (1.0 - self.daily_stock_price_limit_pct);
        let upper = reference_close * (1.0 + self.daily_stock_price_limit_pct);
        Ok(candidate_close.clamp(lower, upper))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CbKernelMarketView<'a> {
    pub discount_times: &'a [f64],
    pub discount_factors: &'a [f64],
    pub hazard_times: &'a [f64],
    pub hazard_rates: &'a [f64],
    pub spot: f64,
    pub flat_volatility: f64,
}

impl DiscountCurveSnapshot {
    pub fn validate(&self) -> Result<DiscountCurve<f64>, CbMarketError> {
        if !valid_discount_nodes(&self.times, &self.discounts) {
            return Err(CbMarketError::InvalidMarketInput(
                "discount curve nodes must be finite, ordered, and positive".into(),
            ));
        }
        DiscountCurve::try_new(
            self.reference_date,
            self.times.clone(),
            self.discounts.clone(),
        )
        .map_err(|error| CbMarketError::InvalidMarketInput(error.to_string()))
    }
}

impl CreditCurveSnapshot {
    pub fn validate(&self) -> Result<SurvivalProbabilityCurve<f64>, CbMarketError> {
        if !valid_credit_nodes(&self.pillar_times, &self.hazard_rates)
            || !(0.0..=1.0).contains(&self.recovery_rate)
        {
            return Err(CbMarketError::InvalidMarketInput(
                "credit curve nodes must be finite, ordered, non-negative, and bounded".into(),
            ));
        }
        SurvivalProbabilityCurve::try_new(
            self.reference_date,
            self.pillar_times.clone(),
            self.hazard_rates.clone(),
        )
        .map_err(|error| CbMarketError::InvalidMarketInput(error.to_string()))
    }
}

struct MertonBalanceSheet {
    asset_value: f64,
    asset_volatility: f64,
    log_moneyness: f64,
}

impl MertonBalanceSheet {
    /// First-passage probability and the capped cumulative hazard.
    fn first_passage(&self, time: f64) -> (f64, f64) {
        const MIN_SURVIVAL: f64 = 1e-12;
        if self.log_moneyness <= 0. {
            return (1., -MIN_SURVIVAL.ln());
        }
        let width = self.asset_volatility * time.sqrt();
        let distance = self.log_moneyness / width;
        let d2 = distance - 0.5 * width;
        let d1 = distance + 0.5 * width;
        let density = ql_math::norm_pdf(d2);
        // The reflection term exp(x) Φ(-d1) equals φ(d2) Φ(-d1) / φ(d1).
        let hit = norm_cdf(-d2) + density * ql_math::normal_mills_ratio(d1);
        if hit <= 0.5 {
            return (hit, -(-hit).ln_1p());
        }
        // Compute small survival directly from the difference of Mills
        // ratios at |d2| and d1. Their spacing is known before rounding.
        let (base, gap) = if d2 > 0. {
            (ql_math::erf(d2 * std::f64::consts::FRAC_1_SQRT_2), width)
        } else {
            (0., 2. * distance)
        };
        let diff = ql_math::scaled_normal_mills_drop(d2.abs(), gap);
        let survival = base + (diff * density).to_f64();
        (1. - survival, -survival.max(MIN_SURVIVAL).ln())
    }
}

fn merton_root(
    residual: impl Fn(f64) -> f64,
    lower: f64,
    upper: f64,
    tolerance: f64,
) -> Option<f64> {
    // At a theoretical bound a rounded premium can put the root just outside.
    let f = |x| {
        let y = residual(x);
        if y.is_finite() && ((x == lower && y > 0.) || (x == upper && y < 0.)) {
            0.
        } else {
            y
        }
    };
    brent_solve(f, lower, upper, tolerance, 300).ok()
}

fn solve_merton_balance_sheet(
    equity: f64,
    discounted_debt: f64,
    equity_volatility: f64,
    maturity: f64,
) -> Result<MertonBalanceSheet, CbMarketError> {
    use ql_ad::Dual;
    use ql_vol::black76_with_difference;

    // Normalize E and discounted debt K. The larger value is now one.
    let scale = equity.max(discounted_debt);
    let e = equity / scale;
    let k = discounted_debt / scale;
    if !(e > 0. && k > 0.) {
        return Err(CbMarketError::InvalidMarketInput(
            "Merton market values must be finite and positive".into(),
        ));
    }
    let log_e = e.ln();
    let log_k = k.ln();
    let log_sum = e.min(k).ln_1p();

    // E <= A <= E + K. Solve in x = log(A/K) so very small equity
    // remains identifiable even if A and K round to the same value.
    let levels = |x: f64| {
        if x.abs() < 0.5 {
            let gap = k * x.exp_m1();
            (k + gap, gap)
        } else {
            let asset = (log_k + x).exp();
            (asset, asset - k)
        }
    };
    let log_moneyness = |vol: f64| {
        // When A <= K, E/K <= Φ(d1). The Gaussian tail bound tightens
        // the lower endpoint at high leverage and small volatility.
        let width = vol * maturity.sqrt();
        let lower = (log_e - log_k).max(-width * ((-2. * log_e).sqrt() + 0.5 * width));
        let residual = |x| {
            let (asset, gap) = levels(x);
            black76_with_difference(asset, k, gap, vol, maturity, true) - e
        };
        merton_root(residual, lower, log_sum - log_k, f64::EPSILON * e)
    };
    // A delta = E + K Φ(d2), hence E/(E + K) <= sigma_A/sigma_E <= 1.
    let vol_residual = |log_ratio: f64| {
        let ratio = log_ratio.exp();
        let vol = ratio * equity_volatility;
        let Some(x) = log_moneyness(vol) else {
            return f64::NAN;
        };
        let (asset, gap) = levels(x);
        let price = black76_with_difference(
            Dual::<1>::variable(asset, 0),
            Dual::from_value(k),
            Dual::variable(gap, 0),
            Dual::from_value(vol),
            Dual::from_value(maturity),
            true,
        );
        ratio * asset * price.d[0] - e
    };
    let log_ratio =
        merton_root(vol_residual, log_e - log_sum, 0., f64::EPSILON).ok_or_else(|| {
            CbMarketError::InvalidMarketInput("Merton asset-volatility solve failed".into())
        })?;
    let asset_volatility = log_ratio.exp() * equity_volatility;
    let x = log_moneyness(asset_volatility).ok_or_else(|| {
        CbMarketError::InvalidMarketInput("Merton asset-value solve failed".into())
    })?;
    let asset_value = levels(x).0 * scale;
    if !asset_value.is_finite() || asset_value <= 0. || asset_volatility <= 0. {
        return Err(CbMarketError::InvalidMarketInput(
            "Merton balance sheet is outside the representable range".into(),
        ));
    }
    Ok(MertonBalanceSheet {
        asset_value,
        asset_volatility,
        log_moneyness: x,
    })
}

/// Calibrate a structural Merton balance sheet, map its Black--Cox
/// first-passage probability to a reduced-form hazard curve, and expose the
/// resulting JDCEV credit elasticity for use by the convertible engines.
pub fn calibrate_structural_credit_bridge(
    spec: &StructuralCreditBridgeSpec,
) -> Result<StructuralCreditBridgeReport, CbMarketError> {
    if !spec.spot.is_finite()
        || spec.spot <= 0.0
        || !spec.common_shares_outstanding.is_finite()
        || spec.common_shares_outstanding <= 0.0
        || !spec.equity_volatility.is_finite()
        || spec.equity_volatility <= 0.0
        || !spec.debt_face_value.is_finite()
        || spec.debt_face_value <= 0.0
        || !spec.maturity_years.is_finite()
        || spec.maturity_years <= 0.0
        || !spec.risk_free_rate.is_finite()
        || !spec.recovery_rate.is_finite()
        || !(0.0..1.0).contains(&spec.recovery_rate)
        || spec.tenor_grid.is_empty()
        || spec
            .tenor_grid
            .iter()
            .any(|tenor| !tenor.is_finite() || *tenor <= 0.0)
        || spec
            .tenor_grid
            .windows(2)
            .any(|window| window[1] <= window[0])
    {
        return Err(CbMarketError::InvalidMarketInput(
            "structural credit bridge inputs are outside their domain".into(),
        ));
    }

    let market_equity_value = spec.spot * spec.common_shares_outstanding;
    let discounted_debt = spec.debt_face_value * (-spec.risk_free_rate * spec.maturity_years).exp();
    let calibrate = |equity| {
        solve_merton_balance_sheet(
            equity,
            discounted_debt,
            spec.equity_volatility,
            spec.maturity_years,
        )
    };
    let sheet = calibrate(market_equity_value)?;
    let width = sheet.asset_volatility * spec.maturity_years.sqrt();
    let merton_distance_to_default = sheet.log_moneyness / width - 0.5 * width;
    if !merton_distance_to_default.is_finite() {
        return Err(CbMarketError::InvalidMarketInput(
            "Merton distance to default is outside the representable range".into(),
        ));
    }
    let merton_default_probability = norm_cdf(-merton_distance_to_default).clamp(0., 1.);
    let (black_cox_first_passage_default_probability, cumulative_hazard) =
        sheet.first_passage(spec.maturity_years);
    let implied_hazard_rate = cumulative_hazard / spec.maturity_years;
    if !implied_hazard_rate.is_finite() {
        return Err(CbMarketError::InvalidMarketInput(
            "annualized structural hazard is outside the representable range".into(),
        ));
    }
    let implied_credit_spread = (1.0 - spec.recovery_rate) * implied_hazard_rate;

    let mut hazard_rates = Vec::with_capacity(spec.tenor_grid.len());
    let mut previous_time = 0.0;
    let mut previous_hazard = 0.0;
    for &tenor in &spec.tenor_grid {
        let (_, hazard) = sheet.first_passage(tenor);
        hazard_rates.push(((hazard - previous_hazard) / (tenor - previous_time)).max(0.));
        previous_time = tenor;
        previous_hazard = hazard;
    }
    let credit_curve = CreditCurveSnapshot {
        reference_date: spec.reference_date,
        pillar_times: spec.tenor_grid.clone(),
        hazard_rates,
        recovery_rate: spec.recovery_rate,
        extrapolation: CurveExtrapolation::FlatForward,
    };
    credit_curve.validate()?;

    // The common annualization cancels in the ratio. Express the annual
    // floor on the same log-cumulative scale to avoid overflow on a bump.
    let log_floor = 1e-300_f64.ln() + spec.maturity_years.ln();
    let log_cumulative = |factor| -> Result<f64, CbMarketError> {
        let bumped = calibrate(market_equity_value * factor)?;
        let (_, cumulative) = bumped.first_passage(spec.maturity_years);
        Ok(cumulative.ln().max(log_floor))
    };
    let implied_jdcev_credit_elasticity =
        (log_cumulative(1.01)? - log_cumulative(0.99)?) / (1.01_f64.ln() - 0.99_f64.ln());
    let jdcev_params = JdcevParams {
        cev_exponent: 0.0,
        hazard_equity_elasticity: implied_jdcev_credit_elasticity.clamp(-8.0, 0.0),
        reference_spot: spec.spot,
        // The bridge uses conservative caps for downstream PDE/lattice calls.
        max_local_volatility: 3.0,
        max_local_hazard: 5.0,
        compensate_default_drift: true,
    };
    jdcev_params.validate()?;
    Ok(StructuralCreditBridgeReport {
        market_equity_value,
        implied_asset_value: sheet.asset_value,
        implied_asset_volatility: sheet.asset_volatility,
        merton_distance_to_default,
        merton_default_probability,
        black_cox_first_passage_default_probability,
        implied_hazard_rate,
        implied_credit_spread,
        implied_jdcev_credit_elasticity,
        credit_curve,
        jdcev_params,
    })
}

impl EquityVolSnapshot {
    pub fn validate(&self) -> Result<(), CbMarketError> {
        if !self.spot.is_finite()
            || self.spot <= 0.0
            || !self.flat_volatility.is_finite()
            || self.flat_volatility < 0.0
            || !self.min_time.is_finite()
            || !self.max_time.is_finite()
            || self.min_time < 0.0
            || self.max_time < self.min_time
        {
            return Err(CbMarketError::InvalidMarketInput(
                "equity volatility snapshot is outside its declared domain".into(),
            ));
        }
        Ok(())
    }
}

/// Flat reduced-form spread approximation. At full recovery, only a zero
/// spread can be represented and the bridge uses the risk-free curve.
pub(crate) fn hazard_from_spread(spread: f64, recovery: f64) -> Result<f64, CbMarketError> {
    if !spread.is_finite() || spread < 0. {
        return Err(CbMarketError::InvalidMarketInput(
            "credit spread must be finite and non-negative".into(),
        ));
    }
    if spread == 0. {
        return Ok(0.);
    }
    if !(0.0..1.0).contains(&recovery) {
        return Err(CbMarketError::InvalidMarketInput(
            "positive spread requires recovery in [0, 1)".into(),
        ));
    }
    let hazard = spread / (1. - recovery);
    if !hazard.is_finite() {
        return Err(CbMarketError::InvalidMarketInput(
            "nonfinite implied hazard".into(),
        ));
    }
    Ok(hazard)
}

impl ConvertibleMarketSnapshot {
    /// Bridge typed discount nodes and equity observables without resampling.
    /// Dividend yield and stock borrow both reduce equity carry. An explicit
    /// survival curve takes precedence over the context's flat credit spread.
    #[allow(clippy::too_many_arguments)]
    pub fn from_market_context(
        ctx: &ql_curves::MarketContext<f64>,
        venue: Venue,
        currency: Currency,
        asset_name: &str,
        discount_curve_id: ql_curves::DiscountCurveId,
        credit_curve: Option<&SurvivalProbabilityCurve<f64>>,
        recovery_rate: f64,
        dividends: &[DiscreteDividend],
    ) -> Result<Self, CbMarketError> {
        let spot = ctx
            .spot(asset_name)
            .ok_or_else(|| CbMarketError::MissingMarketInput(format!("spot for {asset_name}")))?;
        let vol = ctx.vol(asset_name).ok_or_else(|| {
            CbMarketError::MissingMarketInput(format!("volatility for {asset_name}"))
        })?;
        let discount_curve = ctx.discount_curve(discount_curve_id).ok_or_else(|| {
            CbMarketError::MissingMarketInput(format!("discount curve {discount_curve_id:?}"))
        })?;
        let credit = if let Some(curve) = credit_curve {
            Some(CreditCurveSnapshot {
                reference_date: curve.reference_date,
                pillar_times: curve.pillar_times.clone(),
                hazard_rates: curve.hazard_rates.clone(),
                recovery_rate,
                extrapolation: CurveExtrapolation::FlatForward,
            })
        } else if let Some(spread) = ctx.credit_spread(asset_name) {
            let hazard = hazard_from_spread(spread, recovery_rate)?;
            (hazard > 0.).then(|| CreditCurveSnapshot {
                reference_date: ctx.reference_date,
                pillar_times: vec![1.0, 30.0],
                hazard_rates: vec![hazard; 2],
                recovery_rate,
                extrapolation: CurveExtrapolation::FlatForward,
            })
        } else {
            None
        };
        let carry = ctx.dividend_yield(asset_name).unwrap_or(0.0)
            + ctx.borrow_rate(asset_name).unwrap_or(0.0);
        Self::try_new(
            ctx.reference_date,
            venue,
            currency,
            DiscountCurveSnapshot {
                reference_date: discount_curve.reference_date,
                times: discount_curve.times.clone(),
                discounts: discount_curve.discounts.clone(),
                extrapolation: CurveExtrapolation::FlatForward,
            },
            credit,
            Some(EquityVolSnapshot {
                valuation_date: ctx.reference_date,
                spot,
                flat_volatility: vol,
                min_time: 0.0,
                max_time: 30.0,
            }),
            spot,
            dividends.to_vec(),
            Some(CurveSnapshot {
                times: vec![1.0, 30.0],
                values: vec![carry; 2],
                extrapolation: CurveExtrapolation::FlatForward,
            }),
            None,
        )
    }

    /// Continuously compounded risk-free rate implied by two discount factors.
    /// Keeping this on the immutable market snapshot avoids subtly diverging
    /// copies in the numerical engines.
    pub(crate) fn instantaneous_rate(&self, left: f64, right: f64) -> f64 {
        if right <= left {
            return 0.;
        }
        let p0 = self.discount_factor(left.max(0.0));
        let p1 = self.discount_factor(right.max(left));
        let ratio = p1 / p0;
        if p0.is_normal() && p1.is_normal() && ratio.is_normal() {
            -ratio.ln() / (right - left)
        } else {
            // Extrapolated discounts can underflow while the log slope remains finite.
            self.forward_view(CurveExtrapolation::FlatForward)
                .instantaneous_forward(left, right)
                .unwrap_or(f64::NAN)
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        valuation_date: Date,
        venue: Venue,
        currency: Currency,
        discount: DiscountCurveSnapshot,
        credit: Option<CreditCurveSnapshot>,
        equity: Option<EquityVolSnapshot>,
        spot: f64,
        dividends: Vec<DiscreteDividend>,
        borrow_curve: Option<CurveSnapshot>,
        liquidity: Option<LiquiditySnapshot>,
    ) -> Result<Self, CbMarketError> {
        let discount_curve = discount.validate()?;
        let credit_curve = credit
            .as_ref()
            .map(CreditCurveSnapshot::validate)
            .transpose()?;
        let credit_recovery = credit.as_ref().map(|snapshot| snapshot.recovery_rate);
        let equity_surface = Some(
            equity.ok_or_else(|| CbMarketError::MissingMarketInput("equity volatility".into()))?,
        );
        let snapshot = Self {
            valuation_date,
            venue,
            currency,
            discount_curve,
            credit_curve,
            credit_recovery,
            equity_surface,
            equity_smile: None,
            spot,
            dividends,
            borrow_curve,
            liquidity,
            cross_currency: None,
        };
        snapshot.validate()?;
        Ok(snapshot)
    }

    /// Revalidate public/deserialized fields, including curve node domains.
    pub fn validate(&self) -> Result<(), CbMarketError> {
        self.validate_inputs(true)
    }

    /// Pricing consumes relative curve times, not their reference-date metadata.
    pub(crate) fn validate_for_pricing(&self) -> Result<(), CbMarketError> {
        self.validate_inputs(false)
    }

    fn validate_inputs(&self, check_reference_dates: bool) -> Result<(), CbMarketError> {
        let invalid = |message: &str| CbMarketError::InvalidMarketInput(message.into());
        if !self.spot.is_finite() || self.spot <= 0.0 {
            return Err(invalid("spot must be finite and positive"));
        }
        let discount = &self.discount_curve;
        if (check_reference_dates && discount.reference_date != self.valuation_date)
            || !valid_discount_nodes(&discount.times, &discount.discounts)
        {
            return Err(invalid(
                "discount curve dates/nodes must be consistent, ordered and positive",
            ));
        }
        if let Some(curve) = &self.credit_curve
            && ((check_reference_dates && curve.reference_date != self.valuation_date)
                || !valid_credit_nodes(&curve.pillar_times, &curve.hazard_rates))
        {
            return Err(invalid(
                "credit curve dates/nodes must be consistent, ordered and non-negative",
            ));
        }
        if self
            .credit_recovery
            .is_some_and(|r| !r.is_finite() || !(0.0..=1.0).contains(&r))
        {
            return Err(invalid("credit recovery must be finite and in [0, 1]"));
        }
        if let Some(surface) = &self.equity_surface {
            surface.validate()?;
            if surface.valuation_date != self.valuation_date {
                return Err(invalid(
                    "equity volatility valuation date must equal market valuation date",
                ));
            }
        }
        if let Some(smile) = &self.equity_smile {
            smile.implied_vol_at_strike(self.spot)?;
        }
        if let Some(curve) = &self.borrow_curve {
            curve.validate_nodes()?;
        }
        self.dividend_view().validate()?;
        if let Some(liquidity) = &self.liquidity
            && (liquidity
                .bid
                .zip(liquidity.ask)
                .is_some_and(|(bid, ask)| bid > ask)
                || [liquidity.bid, liquidity.ask, liquidity.turnover]
                    .into_iter()
                    .flatten()
                    .any(|v| !v.is_finite() || v < 0.0))
        {
            return Err(invalid(
                "liquidity inputs must be finite, non-negative and ordered",
            ));
        }
        if let Some(terms) = self.cross_currency {
            terms.validate()?;
        }
        Ok(())
    }

    /// Shift the flat backbone and active smile together. SVI shifts total
    /// variance vertically, SABR scales alpha, and eSSVI shifts each ATM tenor.
    pub fn with_parallel_vol_shift(&self, shift: f64) -> Result<Self, CbMarketError> {
        if !shift.is_finite() {
            return Err(CbMarketError::InvalidMarketInput(
                "volatility shift must be finite".into(),
            ));
        }
        let mut bumped = self.clone();
        let surface = bumped
            .equity_surface
            .as_mut()
            .ok_or_else(|| CbMarketError::MissingMarketInput("equity volatility".into()))?;
        surface.validate()?;
        let shift = shift.max(-surface.flat_volatility);
        surface.flat_volatility = (surface.flat_volatility + shift).max(0.0);
        surface.validate()?;
        if let Some(smile) = &mut bumped.equity_smile {
            smile.validate()?;
            if shift == 0.0 {
                return Ok(bumped);
            }
            match smile {
                EquityVolSmileSource::Flat(v) => *v = (*v + shift).max(0.0),
                EquityVolSmileSource::Svi(s) => {
                    let sigma = s.vol(s.forward);
                    let minimum_a = -s.b * s.sigma * (1.0 - s.rho * s.rho).sqrt();
                    s.a = (s.a + ((sigma + shift).max(0.0).powi(2) - sigma * sigma) * s.expiry)
                        .max(minimum_a);
                }
                EquityVolSmileSource::Sabr(s) => {
                    let sigma = s.vol(s.forward);
                    s.alpha *= (sigma + shift).max(1e-8) / sigma.max(1e-8);
                }
                EquityVolSmileSource::Essvi { surface, .. } => {
                    for slice in &mut surface.slices {
                        let sigma = (slice.theta / slice.expiry).sqrt();
                        slice.theta = (sigma + shift).max(0.0).powi(2) * slice.expiry;
                    }
                }
            }
            smile.validate()?;
        }
        Ok(bumped)
    }

    pub fn with_cross_currency(mut self, terms: CrossCurrencyTerms) -> Self {
        self.cross_currency = Some(terms);
        self
    }

    /// Attach a strike-dependent volatility source without changing the
    /// legacy flat-volatility field used by default by pricing engines.
    pub fn with_volatility_smile(mut self, smile: EquityVolSmileSource) -> Self {
        self.equity_smile = Some(smile);
        self
    }

    /// Return the local implied volatility at a spot/strike query.  Invalid or
    /// unavailable smile queries deliberately fall back to the supplied flat
    /// volatility.  Quanto/cross-currency adjustments are applied only after
    /// the local smile has been evaluated.
    pub fn local_smile_volatility(&self, spot_or_strike: f64, fallback_flat_sigma: f64) -> f64 {
        let sigma = self
            .equity_smile
            .as_ref()
            .and_then(|smile| smile.implied_vol_at_strike(spot_or_strike.max(1e-8)).ok())
            .unwrap_or(fallback_flat_sigma);
        if self.cross_currency.is_some() {
            self.effective_volatility(sigma)
        } else {
            sigma
        }
    }

    #[inline]
    pub fn effective_spot(&self) -> f64 {
        self.spot
            * self
                .cross_currency
                .map_or(1.0, |terms| terms.parity_fx_multiplier())
    }

    #[inline]
    pub fn effective_volatility(&self, base_vol: f64) -> f64 {
        self.cross_currency
            .map_or(base_vol, |terms| terms.effective_volatility(base_vol))
    }

    /// Effective equity carry drain.  The existing borrow curve stores the
    /// legacy dividend-plus-borrow carry, so its value is preserved exactly
    /// when cross-currency terms are absent.
    pub fn effective_carry_drain(&self, domestic_rate: f64, base_vol: f64) -> f64 {
        let base_carry = self.borrow_rate(0.0).unwrap_or(0.0);
        base_carry
            + self.cross_currency.map_or(0.0, |terms| {
                terms.effective_carry_adjustment(domestic_rate, base_vol)
            })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_ql_components(
        valuation_date: Date,
        venue: Venue,
        currency: Currency,
        discount_curve: DiscountCurve<f64>,
        credit_curve: Option<(SurvivalProbabilityCurve<f64>, f64)>,
        vol_source: &EquityVolSmileSource,
        strike_for_vol: f64,
        spot: f64,
        dividend_schedule: Option<&DividendSchedule<f64>>,
        borrow_curve: Option<CurveSnapshot>,
        liquidity: Option<LiquiditySnapshot>,
    ) -> Result<Self, CbMarketError> {
        if discount_curve.reference_date != valuation_date {
            return Err(CbMarketError::InvalidMarketInput(
                "discount curve reference date must equal market valuation date".into(),
            ));
        }
        if !spot.is_finite() || spot <= 0.0 {
            return Err(CbMarketError::InvalidMarketInput(
                "spot must be finite and positive".into(),
            ));
        }
        let credit_snapshot = credit_curve
            .as_ref()
            .map(|(curve, recovery_rate)| {
                if curve.reference_date != valuation_date {
                    return Err(CbMarketError::InvalidMarketInput(
                        "credit curve reference date must equal market valuation date".into(),
                    ));
                }
                if !recovery_rate.is_finite() || !(0.0..=1.0).contains(recovery_rate) {
                    return Err(CbMarketError::InvalidMarketInput(
                        "credit recovery rate must be finite and bounded".into(),
                    ));
                }
                Ok(CreditCurveSnapshot {
                    reference_date: curve.reference_date,
                    pillar_times: curve.pillar_times.clone(),
                    hazard_rates: curve.hazard_rates.clone(),
                    recovery_rate: *recovery_rate,
                    extrapolation: CurveExtrapolation::FlatForward,
                })
            })
            .transpose()?;
        let flat_volatility = vol_source.implied_vol_at_strike(strike_for_vol)?;
        let equity = EquityVolSnapshot {
            valuation_date,
            spot,
            flat_volatility,
            min_time: 0.0,
            max_time: 30.0,
        };
        let dividends = dividend_schedule
            .map(|schedule| {
                schedule
                    .events
                    .iter()
                    .filter_map(|event| {
                        if !event.ex_time.is_finite() {
                            return Some(Err(CbMarketError::InvalidMarketInput(
                                "dividend ex-time must be finite".into(),
                            )));
                        }
                        let days = event.ex_time * 365.0;
                        if !days.is_finite()
                            || days < f64::from(i32::MIN)
                            || days > f64::from(i32::MAX)
                        {
                            return Some(Err(CbMarketError::InvalidMarketInput(
                                "dividend ex-time is outside the supported date range".into(),
                            )));
                        }
                        let Some(day) = valuation_date.days().checked_add(days.round() as i32)
                        else {
                            return Some(Err(CbMarketError::InvalidMarketInput(
                                "dividend ex-time is outside the supported date range".into(),
                            )));
                        };
                        let date = Date::from_days(day);
                        if date <= valuation_date {
                            return None;
                        }
                        let amount = event.cash_amount + spot * event.proportional_yield;
                        Some(if amount.is_finite() && amount >= 0.0 {
                            Ok(DiscreteDividend { date, amount })
                        } else {
                            Err(CbMarketError::InvalidMarketInput(
                                "dividend amount must be finite and non-negative".into(),
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default();
        let mut dividends = dividends;
        dividends.sort_by_key(|dividend| dividend.date);
        Self::try_new(
            valuation_date,
            venue,
            currency,
            DiscountCurveSnapshot {
                reference_date: discount_curve.reference_date,
                times: discount_curve.times,
                discounts: discount_curve.discounts,
                extrapolation: CurveExtrapolation::FlatForward,
            },
            credit_snapshot,
            Some(equity),
            spot,
            dividends,
            borrow_curve,
            liquidity,
        )
        .map(|mut snapshot| {
            snapshot.equity_smile = Some(vol_source.clone());
            snapshot
        })
    }

    pub fn kernel_view(&self) -> CbKernelMarketView<'_> {
        let (hazard_times, hazard_rates) = self
            .credit_curve
            .as_ref()
            .map(|curve| (curve.pillar_times.as_slice(), curve.hazard_rates.as_slice()))
            .unwrap_or((&[], &[]));
        CbKernelMarketView {
            discount_times: &self.discount_curve.times,
            discount_factors: &self.discount_curve.discounts,
            hazard_times,
            hazard_rates,
            spot: self.spot,
            flat_volatility: self
                .equity_surface
                .as_ref()
                .map_or(0.0, |surface| surface.flat_volatility),
        }
    }

    pub fn discount_factor(&self, time: f64) -> f64 {
        ql_curves::YieldTermStructure::discount_factor(&self.discount_curve, time)
    }

    pub fn hazard_rate(&self, time: f64) -> f64 {
        self.credit_curve
            .as_ref()
            .map_or(0.0, |curve| curve.hazard_rate(time))
    }

    /// Exact right-pillar hazard overlap, including the flat tail.
    pub fn average_hazard_rate(&self, t_left: f64, t_right: f64) -> f64 {
        if !t_left.is_finite() || !t_right.is_finite() || t_left < 0.0 || t_right < t_left {
            return f64::NAN;
        }
        let Some(curve) = &self.credit_curve else {
            return 0.0;
        };
        if !valid_credit_nodes(&curve.pillar_times, &curve.hazard_rates) {
            return f64::NAN;
        }
        if t_right == t_left {
            return curve.hazard_rate(t_left);
        }
        let integral = curve.integrated_hazard(t_left, t_right);
        interval_average(
            t_left,
            t_right,
            integral,
            &curve.pillar_times,
            &curve.hazard_rates,
            |_, end| curve.hazard_rate(end),
        )
    }

    /// Exact piecewise-linear borrow integral. Invalid/extrapolated queries
    /// remain nonfinite rather than silently substituting zero carry.
    pub fn average_borrow_rate(&self, t_left: f64, t_right: f64) -> f64 {
        match &self.borrow_curve {
            Some(curve) => curve.average_borrow_rate(t_left, t_right),
            None if t_left >= 0. && t_right >= t_left && t_right.is_finite() => 0.,
            None => f64::NAN,
        }
    }

    /// Scalar carry drain reproducing the forward across all borrow-curve knots.
    pub(crate) fn average_carry_drain<T: ql_ad::Real>(
        &self,
        maturity: f64,
        rate: T,
        sigma: T,
    ) -> Result<T, CbMarketError> {
        let carry = T::from_f64(self.average_borrow_rate(0.0, maturity))
            + self
                .cross_currency
                .map_or(T::zero(), |fx| fx.quanto_carry(rate, sigma));
        if !carry.all_lanes_finite() {
            return Err(CbMarketError::InvalidMarketInput(
                "invalid interval borrow carry".into(),
            ));
        }
        Ok(carry)
    }

    /// Numerical coefficient knots, never additional legal/session dates.
    pub fn curve_knot_times(&self, maturity: f64) -> Vec<f64> {
        let mut times = self.discount_curve.times.clone();
        if let Some(curve) = &self.credit_curve {
            times.extend(curve.pillar_times.iter().copied());
        }
        if let Some(curve) = &self.borrow_curve {
            times.extend(curve.times.iter().copied());
        }
        times.retain(|t| t.is_finite() && *t > 0.0 && *t < maturity);
        times.sort_by(f64::total_cmp);
        times.dedup();
        times
    }

    /// Borrow carry for equity drift.  A missing borrow curve is explicitly
    /// equivalent to zero carry so legacy pricing fixtures remain unchanged.
    pub fn borrow_rate(&self, time: f64) -> Result<f64, CbMarketError> {
        if !time.is_finite() || time < 0.0 {
            return Err(CbMarketError::InvalidMarketInput(
                "borrow query time must be finite and non-negative".into(),
            ));
        }
        let Some(curve) = &self.borrow_curve else {
            return Ok(0.0);
        };
        curve.check_domain(time, time)?;
        Ok(rate_at(&curve.times, &curve.values, time))
    }

    pub fn survival_probability(&self, time: f64) -> f64 {
        self.credit_curve
            .as_ref()
            .map_or(1.0, |curve| curve.survival_probability(time))
    }

    /// Borrow the discount curve with an explicit extrapolation policy.
    pub fn discount_view(&self, extrapolation: CurveExtrapolation) -> DiscountCurveView<'_> {
        DiscountCurveView {
            reference_date: self.discount_curve.reference_date,
            min_time: 0.0,
            max_time: self.discount_curve.times.last().copied().unwrap_or(0.0),
            extrapolation,
            curve: &self.discount_curve,
        }
    }

    /// Borrow the discount curve as a forward-rate view.
    pub fn forward_view(&self, extrapolation: CurveExtrapolation) -> ForwardCurveView<'_> {
        ForwardCurveView {
            discount_view: self.discount_view(extrapolation),
        }
    }

    /// Borrow the optional credit curve, falling back to the requested
    /// recovery when the market snapshot does not carry one.
    pub fn credit_view(
        &self,
        extrapolation: CurveExtrapolation,
        default_recovery: f64,
    ) -> CreditCurveView<'_> {
        let recovery_rate = self
            .credit_recovery
            .unwrap_or(default_recovery)
            .clamp(0.0, 1.0);
        CreditCurveView {
            reference_date: self.valuation_date,
            min_time: 0.0,
            max_time: self
                .credit_curve
                .as_ref()
                .and_then(|curve| curve.pillar_times.last().copied())
                .unwrap_or(f64::INFINITY),
            extrapolation,
            recovery_rate,
            curve: self.credit_curve.as_ref(),
        }
    }

    /// Build a strike-aware equity volatility view.
    pub fn equity_vol_view(
        &self,
        extrapolation: CurveExtrapolation,
    ) -> Result<EquityVolView<'_>, CbMarketError> {
        let surface = self
            .equity_surface
            .as_ref()
            .ok_or_else(|| CbMarketError::MissingMarketInput("equity volatility".into()))?;
        surface.validate()?;
        if let Some(terms) = self.cross_currency {
            terms.validate()?;
        }
        Ok(EquityVolView {
            reference_date: self.valuation_date,
            spot: self.spot,
            min_time: surface.min_time,
            max_time: surface.max_time,
            flat_volatility: surface.flat_volatility,
            extrapolation,
            smile: self.equity_smile.as_ref(),
            cross_currency: self.cross_currency,
        })
    }

    pub fn borrow_view(&self) -> BorrowCurveView<'_> {
        BorrowCurveView {
            reference_date: self.valuation_date,
            market: self,
        }
    }

    pub fn dividend_view(&self) -> DividendScheduleView<'_> {
        DividendScheduleView {
            reference_date: self.valuation_date,
            dividends: &self.dividends,
        }
    }
}

mod discount_curve_serde {
    use super::*;
    pub fn serialize<S: serde::Serializer>(
        curve: &DiscountCurve<f64>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        (&curve.reference_date, &curve.times, &curve.discounts).serialize(serializer)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<DiscountCurve<f64>, D::Error> {
        let (date, times, discounts) = Deserialize::deserialize(deserializer)?;
        DiscountCurve::try_new(date, times, discounts).map_err(serde::de::Error::custom)
    }
}

mod credit_curve_serde {
    use super::*;
    pub fn serialize<S: serde::Serializer>(
        curve: &Option<SurvivalProbabilityCurve<f64>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        curve
            .as_ref()
            .map(|c| (&c.reference_date, &c.pillar_times, &c.hazard_rates))
            .serialize(serializer)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<SurvivalProbabilityCurve<f64>>, D::Error> {
        let nodes: Option<(Date, Vec<f64>, Vec<f64>)> = Deserialize::deserialize(deserializer)?;
        nodes
            .map(|(date, times, hazards)| {
                SurvivalProbabilityCurve::try_new(date, times, hazards)
                    .map_err(serde::de::Error::custom)
            })
            .transpose()
    }
}

mod svi_serde {
    use super::*;
    pub fn serialize<S: serde::Serializer>(
        smile: &AdSviSmile<f64>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        [
            smile.forward,
            smile.expiry,
            smile.a,
            smile.b,
            smile.rho,
            smile.m,
            smile.sigma,
        ]
        .serialize(serializer)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<AdSviSmile<f64>, D::Error> {
        let [forward, expiry, a, b, rho, m, sigma] = Deserialize::deserialize(deserializer)?;
        AdSviSmile::try_new(forward, expiry, a, b, rho, m, sigma).map_err(serde::de::Error::custom)
    }
}

mod sabr_serde {
    use super::*;
    pub fn serialize<S: serde::Serializer>(
        smile: &AdSabrSmile<f64>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        [
            smile.forward,
            smile.expiry,
            smile.alpha,
            smile.beta,
            smile.rho,
            smile.nu,
        ]
        .serialize(serializer)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<AdSabrSmile<f64>, D::Error> {
        let [forward, expiry, alpha, beta, rho, nu] = Deserialize::deserialize(deserializer)?;
        AdSabrSmile::try_new(forward, expiry, alpha, beta, rho, nu)
            .map_err(serde::de::Error::custom)
    }
}

mod essvi_serde {
    use super::*;
    pub fn serialize<S: serde::Serializer>(
        surface: &AdEssviSurface<f64>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        surface
            .slices
            .iter()
            .map(|s| [s.forward, s.expiry, s.theta, s.rho, s.psi])
            .collect::<Vec<_>>()
            .serialize(serializer)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<AdEssviSurface<f64>, D::Error> {
        let slices: Vec<[f64; 5]> = Deserialize::deserialize(deserializer)?;
        AdEssviSurface::try_new(
            slices
                .into_iter()
                .map(|[forward, expiry, theta, rho, psi]| ql_vol::AdEssviSlice {
                    forward,
                    expiry,
                    theta,
                    rho,
                    psi,
                })
                .collect(),
        )
        .map_err(serde::de::Error::custom)
    }
}
