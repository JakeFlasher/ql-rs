use crate::calendar::ChinaExchangeCalendar;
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
                    && s.a + s.b * s.sigma * (1.0 - s.rho * s.rho).sqrt() >= 0.0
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
        match self {
            Self::Sabr(smile) => {
                let mut smile = *smile;
                smile.expiry = time;
                // Hagan's time correction has a genuine t=0 limit.
                let vol = smile.vol(strike);
                if vol.is_finite() && vol >= 0.0 {
                    Ok(vol)
                } else {
                    Err(CbMarketError::InvalidMarketInput(
                        "invalid SABR query".into(),
                    ))
                }
            }
            Self::Essvi { surface, .. } => {
                self.validate()?;
                let expiry = time.clamp(
                    surface.slices[0].expiry,
                    surface.slices[surface.slices.len() - 1].expiry,
                );
                if !strike.is_finite() || strike <= 0.0 {
                    return Err(CbMarketError::InvalidMarketInput(
                        "volatility strike must be finite and positive".into(),
                    ));
                }
                let vol = surface.implied_vol(expiry, strike);
                if !vol.is_finite() || vol < 0.0 {
                    return Err(CbMarketError::InvalidMarketInput(
                        "implied volatility must be finite and non-negative".into(),
                    ));
                }
                Ok(vol)
            }
            _ => self.implied_vol_at_strike(strike),
        }
    }

    pub fn implied_vol_at_strike(&self, strike: f64) -> Result<f64, CbMarketError> {
        self.validate()?;
        if !strike.is_finite() || strike <= 0.0 {
            return Err(CbMarketError::InvalidMarketInput(
                "volatility strike must be finite and positive".into(),
            ));
        }
        let volatility = match self {
            Self::Flat(volatility) => *volatility,
            Self::Svi(smile) => smile.vol(strike),
            Self::Sabr(smile) => smile.vol(strike),
            Self::Essvi { surface, expiry } => surface.implied_vol(*expiry, strike),
        };
        if !volatility.is_finite() || volatility < 0.0 {
            return Err(CbMarketError::InvalidMarketInput(
                "implied volatility must be finite and non-negative".into(),
            ));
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
    pub black_cox_first_passage_default_probability: f64,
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
        if self.floating_fx_parity {
            (equity_vol * equity_vol
                + self.fx_volatility * self.fx_volatility
                + 2.0 * self.fx_equity_correlation * equity_vol * self.fx_volatility)
                .max(0.0)
                .sqrt()
        } else {
            equity_vol.max(0.0)
        }
    }

    #[inline]
    pub fn effective_carry_adjustment(&self, domestic_rate: f64, equity_vol: f64) -> f64 {
        if self.floating_fx_parity {
            0.0
        } else {
            (domestic_rate - self.foreign_interest_rate)
                + self.fx_equity_correlation * equity_vol * self.fx_volatility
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
        let s0 = self.reference_spot.max(1e-12);
        let ratio = (spot.max(1e-12) / s0).clamp(1e-4, 1e4);
        (base_sigma.max(0.0) * ratio.powf(self.cev_exponent)).clamp(0.0, self.max_local_volatility)
    }

    #[inline]
    pub fn local_hazard(&self, spot: f64, base_hazard: f64) -> f64 {
        let s0 = self.reference_spot.max(1e-12);
        let ratio = (spot.max(1e-12) / s0).clamp(1e-4, 1e4);
        (base_hazard.max(0.0) * ratio.powf(self.hazard_equity_elasticity))
            .clamp(0.0, self.max_local_hazard)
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
        if times.is_empty()
            || times.len() != discounts.len()
            || times.iter().any(|t| !t.is_finite() || *t <= 0.0)
            || times.windows(2).any(|w| w[0] >= w[1])
            || discounts.iter().any(|d| !d.is_finite() || *d <= 0.0)
        {
            return Err(CbMarketError::InvalidMarketInput(
                "invalid discount nodes".into(),
            ));
        }
        let slope = |t| {
            let k = times.partition_point(|x| *x <= t);
            if k == 0 || times.len() == 1 {
                -discounts[0].ln() / times[0]
            } else {
                let k = k.min(times.len() - 1);
                (discounts[k - 1].ln() - discounts[k].ln()) / (times[k] - times[k - 1])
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
        if !time.is_finite() || time < 0.0 {
            return Err(CbMarketError::InvalidMarketInput(
                "borrow query time must be finite and non-negative".into(),
            ));
        }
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
        Ok(carry
            + self.market.cross_currency.map_or(0.0, |terms| {
                terms.effective_carry_adjustment(domestic_rate, base_vol)
            }))
    }
}

/// Borrowed dividend schedule view used by cashflow and carry consumers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DividendScheduleView<'a> {
    pub reference_date: Date,
    pub dividends: &'a [DiscreteDividend],
}

impl DividendScheduleView<'_> {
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
        let mut value = 0.0;
        for dividend in self.dividends {
            let time = (dividend.date - discount_view.reference_date) as f64 / 365.0;
            value += dividend.amount * discount_view.discount_factor(time)?;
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
        let _ = self.is_trading_day(start_date)?;
        let _ = self.is_trading_day(end_date)?;
        let mut count = 0usize;
        let mut date = start_date;
        while date < end_date {
            if self.is_trading_day(date)? {
                count += 1;
            }
            date = date.add_days(1);
        }
        Ok(count)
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
        if !daily_stock_price_limit_pct.is_finite()
            || daily_stock_price_limit_pct <= 0.0
            || daily_stock_price_limit_pct > 1.0
            || !daily_suspension_probability.is_finite()
            || !(0.0..=1.0).contains(&daily_suspension_probability)
            || !max_borrow_rate.is_finite()
            || max_borrow_rate < 0.0
        {
            return Err(CbMarketError::InvalidMarketInput(
                "stock-loan and price-limit parameters are outside their domain".into(),
            ));
        }
        Ok(Self {
            reference_date,
            venue,
            daily_stock_price_limit_pct,
            daily_suspension_probability,
            max_borrow_rate,
        })
    }

    pub fn clamp_daily_close(
        &self,
        reference_close: f64,
        candidate_close: f64,
    ) -> Result<f64, CbMarketError> {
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
        Ok(candidate_close.clamp(lower.max(1e-12), upper))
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
        if self.times.len() != self.discounts.len()
            || self.times.is_empty()
            || self
                .times
                .iter()
                .any(|time| !time.is_finite() || *time <= 0.0)
            || self.times.windows(2).any(|window| window[1] <= window[0])
            || self
                .discounts
                .iter()
                .any(|discount| !discount.is_finite() || *discount <= 0.0)
        {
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
        if self.pillar_times.len() != self.hazard_rates.len()
            || self.pillar_times.is_empty()
            || self
                .pillar_times
                .iter()
                .any(|time| !time.is_finite() || *time <= 0.0)
            || self
                .pillar_times
                .windows(2)
                .any(|window| window[1] <= window[0])
            || self
                .hazard_rates
                .iter()
                .any(|rate| !rate.is_finite() || *rate < 0.0)
            || !self.recovery_rate.is_finite()
            || !(0.0..=1.0).contains(&self.recovery_rate)
        {
            return Err(CbMarketError::InvalidMarketInput(
                "credit curve nodes must be finite, ordered, non-negative, and bounded".into(),
            ));
        }
        Ok(SurvivalProbabilityCurve::new(
            self.reference_date,
            self.pillar_times.clone(),
            self.hazard_rates.clone(),
        ))
    }
}

fn merton_asset_value_for_sigma(
    equity_value: f64,
    debt_face_value: f64,
    maturity: f64,
    risk_free_rate: f64,
    sigma_v: f64,
) -> Option<f64> {
    if !sigma_v.is_finite() || sigma_v <= 0.0 {
        return None;
    }
    let discounted_debt = debt_face_value * (-risk_free_rate * maturity).exp();
    let lower = (equity_value * (1.0 + 1e-12)).max(1e-12);
    let upper =
        equity_value + debt_face_value * (risk_free_rate.abs() * maturity).exp() + debt_face_value;
    if !discounted_debt.is_finite() || !upper.is_finite() || upper <= lower {
        return None;
    }
    let residual = |asset_value: f64| {
        if !asset_value.is_finite() || asset_value <= 0.0 {
            return f64::NAN;
        }
        let root_t = maturity.sqrt();
        let d1 = ((asset_value / debt_face_value).ln()
            + (risk_free_rate + 0.5 * sigma_v * sigma_v) * maturity)
            / (sigma_v * root_t);
        let d2 = d1 - sigma_v * root_t;
        asset_value * norm_cdf(d1) - discounted_debt * norm_cdf(d2) - equity_value
    };
    let mut hi = upper;
    let lo = lower;
    let f_lo = residual(lo);
    let mut f_hi = residual(hi);
    if !f_lo.is_finite() || !f_hi.is_finite() {
        return None;
    }
    if f_lo * f_hi > 0.0 {
        // Expand only when an extreme negative rate makes the prescribed
        // upper bound too close to the equity root.
        for _ in 0..8 {
            hi *= 2.0;
            f_hi = residual(hi);
            if f_hi.is_finite() && f_lo * f_hi <= 0.0 {
                break;
            }
        }
    }
    if !f_hi.is_finite() || f_lo * f_hi > 0.0 {
        return None;
    }
    brent_solve(residual, lo, hi, 1e-13, 300).ok()
}

fn solve_merton_balance_sheet(
    spot: f64,
    common_shares_outstanding: f64,
    equity_volatility: f64,
    debt_face_value: f64,
    maturity: f64,
    risk_free_rate: f64,
) -> Result<(f64, f64), CbMarketError> {
    let equity_value = spot * common_shares_outstanding;
    let equity_vol_target = equity_volatility * equity_value;
    if !equity_value.is_finite() || !equity_vol_target.is_finite() {
        return Err(CbMarketError::InvalidMarketInput(
            "Merton market equity inputs must be finite".into(),
        ));
    }
    let asset_value = |sigma_v: f64| {
        merton_asset_value_for_sigma(
            equity_value,
            debt_face_value,
            maturity,
            risk_free_rate,
            sigma_v,
        )
    };
    let residual = |sigma_v: f64| {
        let Some(v0) = asset_value(sigma_v) else {
            return f64::NAN;
        };
        let d1 = ((v0 / debt_face_value).ln()
            + (risk_free_rate + 0.5 * sigma_v * sigma_v) * maturity)
            / (sigma_v * maturity.sqrt());
        sigma_v * v0 * norm_cdf(d1) - equity_vol_target
    };
    let lower = (1e-6 * equity_volatility).max(f64::MIN_POSITIVE);
    let upper = 2.0 * equity_volatility;
    if !upper.is_finite() || upper <= lower {
        return Err(CbMarketError::InvalidMarketInput(
            "Merton asset-volatility bracket is outside its domain".into(),
        ));
    }
    let mut bracket = (lower, upper);
    let mut f_low = residual(bracket.0);
    let mut f_high = residual(bracket.1);
    if !f_low.is_finite() || !f_high.is_finite() || f_low * f_high > 0.0 {
        // A coarse logarithmic scan makes the bridge deterministic even for
        // unusually high leverage where the nominal 2x bracket is narrow.
        let log_lo = lower.ln();
        let log_hi = upper.ln();
        let mut previous_sigma = lower;
        let mut previous = f_low;
        for index in 1..=128 {
            let weight = index as f64 / 128.0;
            let sigma = (log_lo + weight * (log_hi - log_lo)).exp();
            let value = residual(sigma);
            if previous.is_finite() && value.is_finite() && previous * value <= 0.0 {
                bracket = (previous_sigma, sigma);
                f_low = previous;
                f_high = value;
                break;
            }
            previous_sigma = sigma;
            previous = value;
        }
    }
    if !f_low.is_finite() || !f_high.is_finite() || f_low * f_high > 0.0 {
        let mut expanded_high = bracket.1.max(upper);
        let mut expanded_value = f_high;
        for _ in 0..8 {
            expanded_high *= 2.0;
            expanded_value = residual(expanded_high);
            if expanded_value.is_finite() && f_low.is_finite() && f_low * expanded_value <= 0.0 {
                bracket.1 = expanded_high;
                f_high = expanded_value;
                break;
            }
        }
        if !f_high.is_finite() && expanded_value.is_finite() {
            f_high = expanded_value;
        }
    }
    if !f_low.is_finite() || !f_high.is_finite() || f_low * f_high > 0.0 {
        return Err(CbMarketError::InvalidMarketInput(
            "Merton asset-volatility equations are not bracketed".into(),
        ));
    }
    let sigma_v = brent_solve(residual, bracket.0, bracket.1, 1e-13, 300).map_err(|_| {
        CbMarketError::InvalidMarketInput("Merton asset-volatility solve failed".into())
    })?;
    let v0 = asset_value(sigma_v).ok_or_else(|| {
        CbMarketError::InvalidMarketInput("Merton asset-value solve failed".into())
    })?;
    Ok((v0, sigma_v))
}

fn black_cox_default_probability(time: f64, initial_log_distance: f64, sigma_v: f64) -> f64 {
    if !time.is_finite() || time <= 0.0 || !sigma_v.is_finite() || sigma_v <= 0.0 {
        return 0.0;
    }
    let drift = -0.5 * sigma_v * sigma_v;
    let denominator = sigma_v * time.sqrt();
    let first = (-initial_log_distance - drift * time) / denominator;
    let second = (-initial_log_distance + drift * time) / denominator;
    let reflection = (-2.0 * drift * initial_log_distance / (sigma_v * sigma_v)).exp();
    (norm_cdf(first) + reflection * norm_cdf(second)).clamp(0.0, 1.0 - 1e-12)
}

fn structural_hazard_at_maturity(
    v0: f64,
    sigma_v: f64,
    debt: f64,
    maturity: f64,
    rate: f64,
) -> f64 {
    let barrier = debt * (-rate * maturity).exp();
    let x0 = (v0 / barrier).ln().max(1e-12);
    let probability = black_cox_default_probability(maturity, x0, sigma_v);
    let survival = (1.0 - probability).clamp(1e-12, 1.0);
    (-survival.ln() / maturity).max(0.0)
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
    if !market_equity_value.is_finite() || market_equity_value <= 0.0 {
        return Err(CbMarketError::InvalidMarketInput(
            "market equity value must be finite and positive".into(),
        ));
    }
    let (implied_asset_value, implied_asset_volatility) = solve_merton_balance_sheet(
        spec.spot,
        spec.common_shares_outstanding,
        spec.equity_volatility,
        spec.debt_face_value,
        spec.maturity_years,
        spec.risk_free_rate,
    )?;
    let sqrt_t = spec.maturity_years.sqrt();
    let d1 = ((implied_asset_value / spec.debt_face_value).ln()
        + (spec.risk_free_rate + 0.5 * implied_asset_volatility.powi(2)) * spec.maturity_years)
        / (implied_asset_volatility * sqrt_t);
    let merton_distance_to_default = d1 - implied_asset_volatility * sqrt_t;
    let merton_default_probability = norm_cdf(-merton_distance_to_default).clamp(0.0, 1.0);
    let barrier = spec.debt_face_value * (-spec.risk_free_rate * spec.maturity_years).exp();
    let initial_log_distance = (implied_asset_value / barrier).ln().max(1e-12);
    let black_cox_first_passage_default_probability = black_cox_default_probability(
        spec.maturity_years,
        initial_log_distance,
        implied_asset_volatility,
    );
    let maturity_survival = (1.0 - black_cox_first_passage_default_probability).clamp(1e-12, 1.0);
    let implied_hazard_rate = (-maturity_survival.ln() / spec.maturity_years).max(0.0);
    let implied_credit_spread = (1.0 - spec.recovery_rate) * implied_hazard_rate;

    let mut hazard_rates = Vec::with_capacity(spec.tenor_grid.len());
    let mut previous_time = 0.0;
    let mut previous_survival = 1.0;
    for &tenor in &spec.tenor_grid {
        let probability =
            black_cox_default_probability(tenor, initial_log_distance, implied_asset_volatility);
        let survival = (1.0 - probability).clamp(1e-12, 1.0);
        let dt = tenor - previous_time;
        let forward_hazard = (-(survival / previous_survival).ln() / dt).max(0.0);
        hazard_rates.push(forward_hazard);
        previous_time = tenor;
        previous_survival = survival;
    }
    let credit_curve = CreditCurveSnapshot {
        reference_date: spec.reference_date,
        pillar_times: spec.tenor_grid.clone(),
        hazard_rates,
        recovery_rate: spec.recovery_rate,
        extrapolation: CurveExtrapolation::FlatForward,
    };
    credit_curve.validate()?;

    let calibrate_lambda = |spot: f64| -> Result<f64, CbMarketError> {
        let (asset, sigma) = solve_merton_balance_sheet(
            spot,
            spec.common_shares_outstanding,
            spec.equity_volatility,
            spec.debt_face_value,
            spec.maturity_years,
            spec.risk_free_rate,
        )?;
        Ok(structural_hazard_at_maturity(
            asset,
            sigma,
            spec.debt_face_value,
            spec.maturity_years,
            spec.risk_free_rate,
        ))
    };
    let spot_down = spec.spot * 0.99;
    let spot_up = spec.spot * 1.01;
    let lambda_down = calibrate_lambda(spot_down)?.max(1e-300);
    let lambda_up = calibrate_lambda(spot_up)?.max(1e-300);
    let implied_jdcev_credit_elasticity =
        (lambda_up.ln() - lambda_down.ln()) / (spot_up.ln() - spot_down.ln());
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
        implied_asset_value,
        implied_asset_volatility,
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
            if !spread.is_finite() {
                return Err(CbMarketError::InvalidMarketInput(
                    "credit spread must be finite".into(),
                ));
            }
            if spread > 0.0 {
                let hazard = spread / (1.0 - recovery_rate.clamp(0.0, 0.99)).max(1e-6);
                Some(CreditCurveSnapshot {
                    reference_date: ctx.reference_date,
                    pillar_times: vec![1.0, 30.0],
                    hazard_rates: vec![hazard; 2],
                    recovery_rate,
                    extrapolation: CurveExtrapolation::FlatForward,
                })
            } else {
                None
            }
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
        let p0 = self.discount_factor(left.max(0.0));
        let p1 = self.discount_factor(right.max(left));
        if p0 > 0.0 && p1 > 0.0 && right > left {
            -(p1 / p0).ln() / (right - left)
        } else {
            0.0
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
        let valid_nodes = |times: &[f64], values: &[f64]| {
            !times.is_empty()
                && times.len() == values.len()
                && times.iter().all(|t| t.is_finite() && *t >= 0.0)
                && times.windows(2).all(|w| w[0] < w[1])
                && values.iter().all(|v| v.is_finite())
        };
        let discount = &self.discount_curve;
        if (check_reference_dates && discount.reference_date != self.valuation_date)
            || !valid_nodes(&discount.times, &discount.discounts)
            || discount.times.first().is_some_and(|t| *t <= 0.0)
            || discount.discounts.iter().any(|v| *v <= 0.0)
        {
            return Err(invalid(
                "discount curve dates/nodes must be consistent, ordered and positive",
            ));
        }
        if let Some(curve) = &self.credit_curve
            && ((check_reference_dates && curve.reference_date != self.valuation_date)
                || !valid_nodes(&curve.pillar_times, &curve.hazard_rates)
                || curve.pillar_times.first().is_some_and(|t| *t <= 0.0)
                || curve.hazard_rates.iter().any(|v| *v < 0.0))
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
            smile.validate()?;
            smile.implied_vol_at_strike(self.spot)?;
        }
        if let Some(curve) = &self.borrow_curve
            && !valid_nodes(&curve.times, &curve.values)
        {
            return Err(invalid("borrow curve nodes must be finite and ordered"));
        }
        if self
            .dividends
            .iter()
            .any(|d| !d.amount.is_finite() || d.amount < 0.0 || d.date <= self.valuation_date)
        {
            return Err(invalid(
                "dividends must be future-dated, finite and non-negative",
            ));
        }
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
                        let date = valuation_date.add_days(days.round() as i32);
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
        if !t_left.is_finite() || !t_right.is_finite() {
            return f64::NAN;
        }
        if t_right <= t_left + 1e-12 {
            return self.hazard_rate(0.5 * (t_left + t_right));
        }
        let Some(curve) = &self.credit_curve else {
            return 0.0;
        };
        let mut left = t_left;
        let mut integral = 0.0;
        for (&right, &hazard) in curve.pillar_times.iter().zip(&curve.hazard_rates) {
            let end = right.min(t_right);
            if end > left {
                integral += (end - left) * hazard;
                left = end;
            }
            if left >= t_right {
                break;
            }
        }
        integral += (t_right - left) * curve.hazard_rates.last().copied().unwrap_or(0.0);
        integral / (t_right - t_left)
    }

    /// Exact piecewise-linear borrow integral. Invalid/extrapolated queries
    /// remain nonfinite rather than silently substituting zero carry.
    pub fn average_borrow_rate(&self, t_left: f64, t_right: f64) -> f64 {
        if !t_left.is_finite() || !t_right.is_finite() {
            return f64::NAN;
        }
        if t_right <= t_left + 1e-12 {
            return self
                .borrow_rate(0.5 * (t_left + t_right))
                .unwrap_or(f64::NAN);
        }
        let Some(curve) = &self.borrow_curve else {
            return 0.0;
        };
        let mut left = t_left;
        let mut integral = 0.0;
        for right in curve
            .times
            .iter()
            .copied()
            .filter(|&t| t > t_left && t < t_right)
            .chain(std::iter::once(t_right))
        {
            integral += (right - left) * self.borrow_rate(0.5 * (left + right)).unwrap_or(f64::NAN);
            left = right;
        }
        integral / (t_right - t_left)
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
        let Some(curve) = &self.borrow_curve else {
            return Ok(0.0);
        };
        if curve.times.is_empty()
            || curve.times.len() != curve.values.len()
            || curve.times.windows(2).any(|window| window[1] <= window[0])
            || curve
                .times
                .iter()
                .chain(curve.values.iter())
                .any(|value| !value.is_finite())
        {
            return Err(CbMarketError::InvalidMarketInput(
                "borrow curve nodes must be finite and ordered".into(),
            ));
        }
        if !time.is_finite() {
            return Err(CbMarketError::InvalidMarketInput(
                "borrow query time must be finite".into(),
            ));
        }
        let first = curve.times[0];
        let last = *curve.times.last().unwrap_or(&first);
        match curve.extrapolation {
            CurveExtrapolation::FlatForward => {
                if time <= first {
                    return Ok(curve.values[0]);
                }
                if time >= last {
                    return Ok(*curve.values.last().unwrap_or(&curve.values[0]));
                }
            }
            CurveExtrapolation::Reject => {
                if time < first - 1e-12 || time > last + 1e-12 {
                    return Err(CbMarketError::InvalidMarketInput(
                        "borrow curve extrapolation rejected".into(),
                    ));
                }
                if time <= first + 1e-12 {
                    return Ok(curve.values[0]);
                }
                if time >= last - 1e-12 {
                    return Ok(*curve.values.last().unwrap_or(&curve.values[0]));
                }
            }
        }
        let upper = curve.times.partition_point(|node| *node < time);
        if upper == 0 {
            return Ok(curve.values[0]);
        }
        if upper >= curve.times.len() {
            return Ok(*curve.values.last().unwrap_or(&curve.values[0]));
        }
        let lower = upper - 1;
        let span = curve.times[upper] - curve.times[lower];
        let weight = if span > 0.0 {
            (time - curve.times[lower]) / span
        } else {
            0.0
        };
        Ok(curve.values[lower] + weight * (curve.values[upper] - curve.values[lower]))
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
