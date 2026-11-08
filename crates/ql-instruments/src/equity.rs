//! Foundational equity, dividend, dilution, and corporate-action primitives.
//!
//! The types in this module deliberately stay small and composable.  They are
//! useful both for equity forwards and as building blocks for warrants and
//! convertible-bond models.

use crate::bond::InstrumentError;
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// A cash dividend or a proportional (stock-yield) dividend.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CashOrProportionalDividend<T: Real = f64> {
    pub ex_time: f64,
    pub cash_amount: T,
    pub proportional_yield: T,
}

impl<T: Real> CashOrProportionalDividend<T> {
    pub fn cash(ex_time: f64, cash_amount: T) -> Self {
        Self {
            ex_time,
            cash_amount,
            proportional_yield: T::zero(),
        }
    }

    pub fn proportional(ex_time: f64, proportional_yield: T) -> Self {
        Self {
            ex_time,
            cash_amount: T::zero(),
            proportional_yield,
        }
    }
}

/// Sorted discrete dividend schedule.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct DividendSchedule<T: Real = f64> {
    pub events: Vec<CashOrProportionalDividend<T>>,
}

impl<T: Real> DividendSchedule<T> {
    pub fn new(mut events: Vec<CashOrProportionalDividend<T>>) -> Self {
        events.sort_by(|a, b| a.ex_time.total_cmp(&b.ex_time));
        Self { events }
    }

    pub fn escrowed_pv(
        &self,
        valuation_time: f64,
        horizon_time: f64,
        discount_curve: &impl YieldTermStructure<T>,
    ) -> T {
        let df0 = discount_curve.discount_factor(valuation_time);
        self.events
            .iter()
            .filter(|ev| ev.ex_time > valuation_time && ev.ex_time <= horizon_time)
            .fold(T::zero(), |acc, ev| {
                acc + ev.cash_amount * discount_curve.discount_factor(ev.ex_time) / df0
            })
    }

    pub fn cumulative_proportional_factor(&self, valuation_time: f64, horizon_time: f64) -> T {
        self.events
            .iter()
            .filter(|ev| ev.ex_time > valuation_time && ev.ex_time <= horizon_time)
            .fold(T::one(), |acc, ev| acc * (T::one() - ev.proportional_yield))
    }

    pub fn prepaid_forward_spot(
        &self,
        spot: T,
        valuation_time: f64,
        horizon_time: f64,
        discount_curve: &impl YieldTermStructure<T>,
    ) -> T {
        (spot * self.cumulative_proportional_factor(valuation_time, horizon_time)
            - self.escrowed_pv(valuation_time, horizon_time, discount_curve))
        .max_val(T::zero())
    }
}

/// Spot plus continuous and discrete carry assumptions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EquitySpec<T: Real = f64> {
    pub spot: T,
    pub continuous_dividend_yield: T,
    pub borrow_rate: T,
    pub dividends: DividendSchedule<T>,
}

impl<T: Real> EquitySpec<T> {
    pub fn new(spot: T, continuous_dividend_yield: T, borrow_rate: T) -> Self {
        Self {
            spot,
            continuous_dividend_yield,
            borrow_rate,
            dividends: DividendSchedule::default(),
        }
    }

    pub fn with_dividends(mut self, dividends: DividendSchedule<T>) -> Self {
        self.dividends = dividends;
        self
    }

    pub fn cost_of_carry(&self, risk_free_rate: T) -> T {
        risk_free_rate - self.continuous_dividend_yield - self.borrow_rate
    }

    pub fn forward_price(
        &self,
        valuation_time: f64,
        maturity_time: f64,
        discount_curve: &impl YieldTermStructure<T>,
    ) -> T {
        let dt = (maturity_time - valuation_time).max(0.0);
        let prepaid = self.dividends.prepaid_forward_spot(
            self.spot,
            valuation_time,
            maturity_time,
            discount_curve,
        );
        let df_ratio = discount_curve.discount_factor(maturity_time)
            / discount_curve.discount_factor(valuation_time);
        prepaid / df_ratio * (-(self.continuous_dividend_yield + self.borrow_rate) * dt).exp()
    }
}

/// Warrant dilution factor N0/(N0 + M*gamma).
pub fn warrant_dilution_factor<T: Real>(
    existing_shares: T,
    new_shares_issued: T,
    exercise_fraction: T,
) -> T {
    existing_shares / (existing_shares + new_shares_issued * exercise_fraction)
}

/// Equity spot immediately after a conversion and debt extinguishment.
pub fn post_conversion_equity_spot<T: Real>(
    pre_conversion_spot: T,
    existing_shares: T,
    bonds_converted: T,
    conversion_ratio: T,
    cash_exercise_paid_per_bond: T,
    debt_liability_extinguished_per_bond: T,
) -> T {
    let n_conv = bonds_converted * conversion_ratio;
    (existing_shares * pre_conversion_spot
        + bonds_converted * (cash_exercise_paid_per_bond + debt_liability_extinguished_per_bond))
        / (existing_shares + n_conv)
}

#[allow(clippy::too_many_arguments)]
pub fn diluted_black_scholes_warrant_price<T: Real>(
    spot: T,
    strike: T,
    vol: T,
    expiry: T,
    rate: T,
    div_yield: T,
    existing_shares: T,
    warrants_outstanding: T,
    conversion_ratio: T,
    is_call: bool,
) -> T {
    warrant_dilution_factor(
        existing_shares,
        warrants_outstanding * conversion_ratio,
        T::one(),
    ) * conversion_ratio
        * ql_vol::black_scholes_price(spot, strike, vol, expiry, rate, div_yield, is_call)
}

/// Inputs for the stock-borrow/short-sale recall risk adjustment used by
/// equity-linked instruments.  All scalar fields except maturity remain in
/// the AD domain so callers can obtain spot, recall-intensity, and replacement
/// spread sensitivities in one pass.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StockBorrowRecallSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub volatility: T,
    pub maturity_years: f64,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub base_borrow_fee: T,
    pub recall_intensity: T,
    pub recall_replacement_spread: T,
}

/// Borrow-adjusted forward, option values, and recall-risk diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StockBorrowRecallReport<T: Real = f64> {
    pub effective_borrow_rate: T,
    pub survival_of_borrow_facility: T,
    pub expected_recall_surcharge_pv: T,
    pub borrow_adjusted_forward: T,
    pub borrow_adjusted_call_price: T,
    pub borrow_adjusted_put_price: T,
    pub short_squeeze_call_drag: T,
}

/// Evaluate a continuous-borrow fee with an exponentially distributed recall
/// time and price the resulting call/put carry adjustment with Black--Scholes.
pub fn evaluate_stock_borrow_and_recall_risk<T: Real>(
    spec: &StockBorrowRecallSpec<T>,
) -> Result<StockBorrowRecallReport<T>, String> {
    if !spec.maturity_years.is_finite() || spec.maturity_years <= 0.0 {
        return Err("maturity_years must be finite and positive".into());
    }
    if !spec.spot.val().is_finite() || spec.spot.val() <= 0.0 {
        return Err("spot must be finite and positive".into());
    }
    if !spec.strike.val().is_finite() || spec.strike.val() <= 0.0 {
        return Err("strike must be finite and positive".into());
    }
    if !spec.volatility.val().is_finite() || spec.volatility.val() < 0.0 {
        return Err("volatility must be finite and non-negative".into());
    }
    if !spec.recall_intensity.val().is_finite() || spec.recall_intensity.val() < 0.0 {
        return Err("recall_intensity must be finite and non-negative".into());
    }
    if !spec.recall_replacement_spread.val().is_finite()
        || spec.recall_replacement_spread.val() < 0.0
    {
        return Err("recall_replacement_spread must be finite and non-negative".into());
    }
    for (name, value) in [
        ("risk_free_rate", spec.risk_free_rate.val()),
        ("dividend_yield", spec.dividend_yield.val()),
        ("base_borrow_fee", spec.base_borrow_fee.val()),
    ] {
        if !value.is_finite() {
            return Err(format!("{name} must be finite"));
        }
    }

    let maturity = spec.maturity_years;
    let lambda_t = spec.recall_intensity * maturity;
    let survival_of_borrow_facility = (-lambda_t).exp();
    let w_recall = if (lambda_t.val()).abs() < 1e-6 {
        let x = lambda_t;
        T::from_f64(0.5) * x - T::from_f64(1.0 / 6.0) * x * x + T::from_f64(1.0 / 24.0) * x * x * x
    } else {
        T::one() - (T::one() - (-lambda_t).exp()) / lambda_t
    };
    let effective_borrow_rate = spec.base_borrow_fee + spec.recall_replacement_spread * w_recall;
    let expected_recall_surcharge_pv = spec.spot
        * (effective_borrow_rate - spec.base_borrow_fee)
        * maturity
        * (-(spec.risk_free_rate * maturity)).exp();
    let borrow_adjusted_forward = spec.spot
        * ((spec.risk_free_rate - spec.dividend_yield - effective_borrow_rate) * maturity).exp();
    let adjusted_dividend = spec.dividend_yield + effective_borrow_rate;
    let base_dividend = spec.dividend_yield + spec.base_borrow_fee;
    let expiry = T::from_f64(maturity);
    let borrow_adjusted_call_price = ql_vol::black_scholes_price(
        spec.spot,
        spec.strike,
        spec.volatility,
        expiry,
        spec.risk_free_rate,
        adjusted_dividend,
        true,
    );
    let borrow_adjusted_put_price = ql_vol::black_scholes_price(
        spec.spot,
        spec.strike,
        spec.volatility,
        expiry,
        spec.risk_free_rate,
        adjusted_dividend,
        false,
    );
    let base_call = ql_vol::black_scholes_price(
        spec.spot,
        spec.strike,
        spec.volatility,
        expiry,
        spec.risk_free_rate,
        base_dividend,
        true,
    );
    let short_squeeze_call_drag = base_call - borrow_adjusted_call_price;
    let report = StockBorrowRecallReport {
        effective_borrow_rate,
        survival_of_borrow_facility,
        expected_recall_surcharge_pv,
        borrow_adjusted_forward,
        borrow_adjusted_call_price,
        borrow_adjusted_put_price,
        short_squeeze_call_drag,
    };
    let finite = [
        report.effective_borrow_rate.val(),
        report.survival_of_borrow_facility.val(),
        report.expected_recall_surcharge_pv.val(),
        report.borrow_adjusted_forward.val(),
        report.borrow_adjusted_call_price.val(),
        report.borrow_adjusted_put_price.val(),
        report.short_squeeze_call_drag.val(),
    ]
    .into_iter()
    .all(f64::is_finite);
    if !finite {
        return Err("stock borrow/recall evaluation produced a non-finite result".into());
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DividendAdjustmentPolicy {
    CashSubtract,
    ProportionalSpot,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum EquityCorporateAction {
    CashDividend {
        cash_dividend_per_share: f64,
        cum_dividend_spot: Option<f64>,
        policy: DividendAdjustmentPolicy,
    },
    BonusOrSplit {
        bonus_or_split_ratio: f64,
    },
    NewShareOrRightsIssue {
        issue_ratio: f64,
        issue_price: f64,
    },
    CombinedDistribution {
        bonus_share_ratio: f64,
        transfer_share_ratio: f64,
        new_issue_ratio: f64,
        new_issue_price: f64,
        cash_dividend_per_share: f64,
    },
    DownwardReset {
        proposed_price: f64,
        avg_20d_spot: f64,
        prev_1d_spot: f64,
        audited_bps: f64,
        par_floor: f64,
        minimum_conversion_price: f64,
    },
}

/// Decimal half-up rounding.  Conversion prices are normally positive, but
/// signed handling keeps this helper unsurprising for standalone callers.
pub fn round_half_up_decimals(value: f64, decimals: u32) -> f64 {
    let scale = 10_f64.powi(decimals as i32);
    if value >= 0.0 {
        ((value * scale) + 0.5).floor() / scale
    } else {
        ((value * scale) - 0.5).ceil() / scale
    }
}

pub fn apply_corporate_action_conversion_price(
    current_price: f64,
    action: EquityCorporateAction,
    rounding_decimals: Option<u32>,
) -> f64 {
    let raw = match action {
        EquityCorporateAction::CashDividend {
            cash_dividend_per_share,
            cum_dividend_spot,
            policy,
        } => match (policy, cum_dividend_spot) {
            (DividendAdjustmentPolicy::ProportionalSpot, Some(s)) if s.abs() > 1e-14 => {
                current_price * ((s - cash_dividend_per_share) / s).max(0.0)
            }
            _ => (current_price - cash_dividend_per_share).max(0.0),
        },
        EquityCorporateAction::BonusOrSplit {
            bonus_or_split_ratio,
        } => current_price / (1.0 + bonus_or_split_ratio),
        EquityCorporateAction::NewShareOrRightsIssue {
            issue_ratio,
            issue_price,
        } => {
            let denominator = 1.0 + issue_ratio;
            if denominator > 0.0 {
                (current_price + issue_price * issue_ratio) / denominator
            } else {
                current_price
            }
        }
        EquityCorporateAction::CombinedDistribution {
            bonus_share_ratio,
            transfer_share_ratio,
            new_issue_ratio,
            new_issue_price,
            cash_dividend_per_share,
        } => {
            let denominator = 1.0 + bonus_share_ratio + transfer_share_ratio + new_issue_ratio;
            if denominator > 0.0 {
                (current_price - cash_dividend_per_share + new_issue_price * new_issue_ratio)
                    .max(0.0)
                    / denominator
            } else {
                current_price
            }
        }
        EquityCorporateAction::DownwardReset {
            proposed_price,
            avg_20d_spot,
            prev_1d_spot,
            audited_bps,
            par_floor,
            minimum_conversion_price,
        } => proposed_price
            .max(avg_20d_spot)
            .max(prev_1d_spot)
            .max(audited_bps)
            .max(par_floor)
            .max(minimum_conversion_price),
    };
    let positive = raw.max(1e-6);
    rounding_decimals
        .map(|decimals| round_half_up_decimals(positive, decimals))
        .unwrap_or(positive)
}

pub fn apply_corporate_action_sequence(
    initial_price: f64,
    actions: &[EquityCorporateAction],
    rounding_decimals: Option<u32>,
) -> f64 {
    actions
        .iter()
        .copied()
        .fold(initial_price, |price, action| {
            apply_corporate_action_conversion_price(price, action, rounding_decimals)
        })
}

/// European call/put quote used to infer an equity forward and stock-borrow
/// carry at one expiry pillar.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EquityForwardParityQuote<T: Real = f64> {
    pub expiry: f64,
    pub strike: T,
    pub call_price: T,
    pub put_price: T,
}

/// Discrete-dividend prepaid forwards and a piecewise-constant implied borrow
/// curve recovered from put--call parity quotes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BootstrappedEquityCarryCurve<T: Real = f64> {
    pub expiries: Vec<f64>,
    pub escrowed_dividend_pvs: Vec<T>,
    pub prepaid_forward_spots: Vec<T>,
    pub implied_forwards: Vec<T>,
    pub zero_borrow_rates: Vec<T>,
    pub forward_borrow_rates: Vec<T>,
}

impl<T: Real> BootstrappedEquityCarryCurve<T> {
    /// Return the continuously compounded zero borrow rate at an arbitrary
    /// horizon, interpolating by the bootstrapped piecewise-constant forwards
    /// and extrapolating the final forward rate beyond the last pillar.
    pub fn implied_zero_borrow_rate(&self, horizon: f64) -> T {
        let Some(&first_expiry) = self.expiries.first() else {
            return T::zero();
        };
        if horizon <= first_expiry {
            return self.zero_borrow_rates[0];
        }
        let Some(&last_expiry) = self.expiries.last() else {
            return T::zero();
        };
        if horizon >= last_expiry {
            let last_zero = *self.zero_borrow_rates.last().unwrap_or(&T::zero());
            let last_forward = *self.forward_borrow_rates.last().unwrap_or(&last_zero);
            return (last_zero * last_expiry + last_forward * (horizon - last_expiry)) / horizon;
        }
        let upper = self
            .expiries
            .iter()
            .position(|expiry| horizon <= *expiry)
            .unwrap_or(self.expiries.len().saturating_sub(1));
        if upper == 0 {
            return self.zero_borrow_rates[0];
        }
        let previous_expiry = self.expiries[upper - 1];
        let previous_zero = self.zero_borrow_rates[upper - 1];
        let forward = self.forward_borrow_rates[upper];
        (previous_zero * previous_expiry + forward * (horizon - previous_expiry)) / horizon
    }
}

/// Bootstrap discrete-dividend prepaid forwards and implied stock-borrow
/// rates from European put--call parity quotes.
pub fn bootstrap_equity_dividend_and_borrow_curve<T: Real>(
    spot: T,
    continuous_dividend_yield: T,
    dividends: &DividendSchedule<T>,
    discount_curve: &impl YieldTermStructure<T>,
    quotes: &[EquityForwardParityQuote<T>],
) -> Result<BootstrappedEquityCarryCurve<T>, String> {
    if !spot.val().is_finite() || spot.val() <= 0.0 {
        return Err("spot must be finite and positive".into());
    }
    if !continuous_dividend_yield.val().is_finite() {
        return Err("continuous dividend yield must be finite".into());
    }
    if quotes.is_empty() {
        return Err("at least one parity quote is required".into());
    }
    for (index, quote) in quotes.iter().enumerate() {
        if !quote.expiry.is_finite() || quote.expiry <= 0.0 {
            return Err(format!("quote {index} expiry must be finite and positive"));
        }
        if index > 0 && quote.expiry <= quotes[index - 1].expiry {
            return Err("quote expiries must be strictly increasing".into());
        }
        if !quote.strike.val().is_finite() || quote.strike.val() <= 0.0 {
            return Err(format!("quote {index} strike must be finite and positive"));
        }
        if !quote.call_price.val().is_finite() || quote.call_price.val() < 0.0 {
            return Err(format!(
                "quote {index} call price must be finite and non-negative"
            ));
        }
        if !quote.put_price.val().is_finite() || quote.put_price.val() < 0.0 {
            return Err(format!(
                "quote {index} put price must be finite and non-negative"
            ));
        }
    }

    let mut expiries = Vec::with_capacity(quotes.len());
    let mut escrowed_dividend_pvs = Vec::with_capacity(quotes.len());
    let mut prepaid_forward_spots = Vec::with_capacity(quotes.len());
    let mut implied_forwards = Vec::with_capacity(quotes.len());
    let mut zero_borrow_rates = Vec::with_capacity(quotes.len());
    let mut forward_borrow_rates = Vec::with_capacity(quotes.len());

    for quote in quotes {
        let expiry = quote.expiry;
        let discount = discount_curve.discount_factor(expiry);
        if !discount.val().is_finite() || discount.val() <= 0.0 {
            return Err(format!(
                "discount factor at expiry {expiry} must be finite and positive"
            ));
        }
        let escrowed_pv = dividends.escrowed_pv(0.0, expiry, discount_curve);
        if !escrowed_pv.val().is_finite() {
            return Err(format!(
                "escrowed dividend PV at expiry {expiry} is non-finite"
            ));
        }
        let prepaid_spot = dividends.prepaid_forward_spot(spot, 0.0, expiry, discount_curve);
        if !prepaid_spot.val().is_finite() || prepaid_spot.val() <= 0.0 {
            return Err(format!(
                "prepaid forward spot at expiry {expiry} must be finite and positive"
            ));
        }
        let implied_forward = quote.strike + (quote.call_price - quote.put_price) / discount;
        if !implied_forward.val().is_finite() || implied_forward.val() <= 0.0 {
            return Err(format!(
                "implied forward at expiry {expiry} must be finite and positive"
            ));
        }
        let ratio = implied_forward * discount / prepaid_spot;
        if !ratio.val().is_finite() || ratio.val() <= 0.0 {
            return Err(format!(
                "forward/prepaid ratio at expiry {expiry} must be finite and positive"
            ));
        }
        let zero_borrow = -(ratio.ln() / T::from_f64(expiry)) - continuous_dividend_yield;
        if !zero_borrow.val().is_finite() {
            return Err(format!(
                "implied zero borrow at expiry {expiry} is non-finite"
            ));
        }
        expiries.push(expiry);
        escrowed_dividend_pvs.push(escrowed_pv);
        prepaid_forward_spots.push(prepaid_spot);
        implied_forwards.push(implied_forward);
        zero_borrow_rates.push(zero_borrow);
    }

    forward_borrow_rates.push(zero_borrow_rates[0]);
    for index in 1..expiries.len() {
        let delta_t = expiries[index] - expiries[index - 1];
        let forward = (zero_borrow_rates[index] * expiries[index]
            - zero_borrow_rates[index - 1] * expiries[index - 1])
            / delta_t;
        if !forward.val().is_finite() {
            return Err(format!(
                "forward borrow rate over pillar interval {index} is non-finite"
            ));
        }
        forward_borrow_rates.push(forward);
    }

    Ok(BootstrappedEquityCarryCurve {
        expiries,
        escrowed_dividend_pvs,
        prepaid_forward_spots,
        implied_forwards,
        zero_borrow_rates,
        forward_borrow_rates,
    })
}

/// Errors raised while validating or evaluating a dilutive equity-linked
/// instrument.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum EquityBootstrapError {
    #[error("invalid equity input: {0}")]
    InvalidInput(String),
    #[error("dilutive equity valuation is non-finite")]
    NonFiniteResult,
}

/// Specification for Galai--Schneller dilution-adjusted warrant and
/// shareholder rights-issue valuation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DilutiveWarrantSpec<T: Real> {
    /// Current pre-dilution stock price (`> 0`).
    pub spot: T,
    /// Warrant exercise strike price (`> 0`).
    pub strike: T,
    /// Number of existing common shares (`> 0`).
    pub existing_shares: T,
    /// Number of warrants issued (`> 0`).
    pub warrants_issued: T,
    /// Conversion ratio (new shares issued per warrant exercised, `> 0`).
    pub shares_per_warrant: T,
    /// Rights-issue subscription price (`> 0`).
    pub rights_subscription_price: T,
    /// Rights-issue subscription ratio (new shares per existing share, `> 0`).
    pub rights_ratio_per_share: T,
    /// Continuous risk-free rate (finite).
    pub risk_free_rate: T,
    /// Continuous dividend yield (`>= 0`).
    pub dividend_yield: T,
    /// Annualized equity volatility (`> 0`).
    pub volatility: T,
    /// Time to warrant/rights expiry in years (`> 0`).
    pub expiry: f64,
}

/// Valuation report for dilution-adjusted warrants and shareholder rights issues.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DilutiveWarrantValuationReport<T: Real> {
    /// Galai--Schneller share dilution factor `N / (N + M * gamma)`.
    pub share_dilution_factor: T,
    /// Undiluted Black--Scholes call value per warrant.
    pub undiluted_warrant_value: T,
    /// Dilution-adjusted fair value per warrant.
    pub diluted_warrant_value: T,
    /// Dilution value drag per warrant.
    pub dilution_value_drag_per_warrant: T,
    /// Total value of the warrant issue.
    pub total_warrant_issue_value: T,
    /// Theoretical Ex-Rights Price (TERP).
    pub theoretical_ex_rights_price: T,
    /// Intrinsic value of one pre-emptive right attached to one existing share.
    pub intrinsic_right_value_per_share: T,
    /// Option-adjusted value of one pre-emptive right over the expiry.
    pub option_adjusted_right_value_per_share: T,
}

fn norm_cdf_real<T: Real>(x: T) -> T {
    let x0 = x.to_f64();
    let pdf = (-0.5 * x0 * x0).exp() / (2.0 * std::f64::consts::PI).sqrt();
    T::from_f64(ql_math::norm_cdf(x0)) + (x - T::from_f64(x0)) * T::from_f64(pdf)
}

fn black_scholes_call_generic<T: Real>(
    spot: T,
    strike: T,
    rate: T,
    div_yield: T,
    vol: T,
    expiry: f64,
) -> T {
    let expiry_t = T::from_f64(expiry);
    let sqrt_expiry = expiry_t.sqrt();
    let vol_sqrt_expiry = vol * sqrt_expiry;
    let d1 = ((spot / strike).ln() + (rate - div_yield + T::from_f64(0.5) * vol * vol) * expiry_t)
        / vol_sqrt_expiry;
    let d2 = d1 - vol_sqrt_expiry;
    spot * (-(div_yield * expiry_t)).exp() * norm_cdf_real(d1)
        - strike * (-(rate * expiry_t)).exp() * norm_cdf_real(d2)
}

/// Price a Galai--Schneller dilution-adjusted warrant and a shareholder
/// rights issue.  All generic arithmetic remains in `T`, so `Dual<N>` inputs
/// propagate exact first-order sensitivities.
pub fn price_dilutive_warrant_and_rights_issue<T: Real>(
    spec: &DilutiveWarrantSpec<T>,
) -> Result<DilutiveWarrantValuationReport<T>, EquityBootstrapError> {
    let scalar_values = [
        ("spot", spec.spot.to_f64()),
        ("strike", spec.strike.to_f64()),
        ("existing_shares", spec.existing_shares.to_f64()),
        ("warrants_issued", spec.warrants_issued.to_f64()),
        ("shares_per_warrant", spec.shares_per_warrant.to_f64()),
        (
            "rights_subscription_price",
            spec.rights_subscription_price.to_f64(),
        ),
        (
            "rights_ratio_per_share",
            spec.rights_ratio_per_share.to_f64(),
        ),
        ("risk_free_rate", spec.risk_free_rate.to_f64()),
        ("dividend_yield", spec.dividend_yield.to_f64()),
        ("volatility", spec.volatility.to_f64()),
    ];
    if !spec.expiry.is_finite() || scalar_values.iter().any(|(_, value)| !value.is_finite()) {
        return Err(EquityBootstrapError::InvalidInput(
            "all dilutive-warrant inputs must be finite".into(),
        ));
    }
    if spec.spot.to_f64() <= 0.0
        || spec.strike.to_f64() <= 0.0
        || spec.existing_shares.to_f64() <= 0.0
        || spec.warrants_issued.to_f64() <= 0.0
        || spec.shares_per_warrant.to_f64() <= 0.0
        || spec.rights_subscription_price.to_f64() <= 0.0
        || spec.rights_ratio_per_share.to_f64() <= 0.0
        || spec.dividend_yield.to_f64() < 0.0
        || spec.volatility.to_f64() <= 0.0
        || spec.expiry <= 0.0
    {
        return Err(EquityBootstrapError::InvalidInput(
            "dilutive-warrant inputs are outside their domain".into(),
        ));
    }

    let new_warrant_shares = spec.warrants_issued * spec.shares_per_warrant;
    let share_count_after_warrants = spec.existing_shares + new_warrant_shares;
    if !new_warrant_shares.to_f64().is_finite()
        || !share_count_after_warrants.to_f64().is_finite()
        || share_count_after_warrants.to_f64() <= 0.0
    {
        return Err(EquityBootstrapError::NonFiniteResult);
    }
    let share_dilution_factor = spec.existing_shares / share_count_after_warrants;
    if !share_dilution_factor.to_f64().is_finite()
        || share_dilution_factor.to_f64() <= 0.0
        || share_dilution_factor.to_f64() >= 1.0
    {
        return Err(EquityBootstrapError::NonFiniteResult);
    }
    let call_warrant = black_scholes_call_generic(
        spec.spot,
        spec.strike,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.volatility,
        spec.expiry,
    );
    let undiluted_warrant_value = spec.shares_per_warrant * call_warrant;
    let diluted_warrant_value = share_dilution_factor * undiluted_warrant_value;
    let dilution_value_drag_per_warrant = undiluted_warrant_value - diluted_warrant_value;
    let total_warrant_issue_value = spec.warrants_issued * diluted_warrant_value;
    let one = T::from_f64(1.0);
    let theoretical_ex_rights_price = (spec.spot
        + spec.rights_ratio_per_share * spec.rights_subscription_price)
        / (one + spec.rights_ratio_per_share);
    let intrinsic_right_value_per_share = spec.spot - theoretical_ex_rights_price;
    let call_rights = black_scholes_call_generic(
        spec.spot,
        spec.rights_subscription_price,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.volatility,
        spec.expiry,
    );
    let option_adjusted_right_value_per_share =
        (spec.rights_ratio_per_share / (one + spec.rights_ratio_per_share)) * call_rights;
    let report = DilutiveWarrantValuationReport {
        share_dilution_factor,
        undiluted_warrant_value,
        diluted_warrant_value,
        dilution_value_drag_per_warrant,
        total_warrant_issue_value,
        theoretical_ex_rights_price,
        intrinsic_right_value_per_share,
        option_adjusted_right_value_per_share,
    };
    if [
        report.share_dilution_factor.to_f64(),
        report.undiluted_warrant_value.to_f64(),
        report.diluted_warrant_value.to_f64(),
        report.dilution_value_drag_per_warrant.to_f64(),
        report.total_warrant_issue_value.to_f64(),
        report.theoretical_ex_rights_price.to_f64(),
        report.intrinsic_right_value_per_share.to_f64(),
        report.option_adjusted_right_value_per_share.to_f64(),
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(EquityBootstrapError::NonFiniteResult);
    }
    Ok(report)
}

/// Single strike quote in an out-of-the-money option strip for variance swap replication.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VarianceSwapStrikeQuote<T: Real> {
    /// Option strike `K_i` (`> 0`, strictly increasing across strip).
    pub strike: T,
    /// European put price at `K_i` (`>= 0`).
    pub put_price: T,
    /// European call price at `K_i` (`>= 0`).
    pub call_price: T,
}

/// Replicated fair variance swap and convexity-adjusted volatility swap report.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReplicatedVarianceSwapReport<T: Real> {
    /// Reference cut-off strike `S_*` (highest strike in strip `<= forward_price`, or first strike if all `> forward_price`).
    pub cutoff_strike: T,
    /// Log-contract forward boundary adjustment `-(2 / T) * ((F_0 / S_*) - 1 - ln(F_0 / S_*))`.
    pub forward_boundary_adjustment: T,
    /// Replicated option-strip integral `(2 * exp(r * T) / T) * sum_i (dK_i / K_i^2) * Q(K_i)`.
    pub option_strip_variance_contribution: T,
    /// Fair variance strike `K_var^2` (annualized variance units).
    pub fair_variance_strike: T,
    /// Fair variance swap volatility strike `K_var = sqrt(K_var^2)`.
    pub fair_variance_swap_vol: T,
    /// Brockhaus-Long / Gatheral vol-of-vol convexity adjustment `Var(sigma^2) / (8 * K_var^3)`.
    pub volatility_swap_convexity_adjustment: T,
    /// Fair volatility swap strike `K_vol = K_var - convexity_adjustment`.
    pub fair_volatility_swap_strike: T,
}

/// Replicate model-free variance and convexity-adjusted volatility swap strikes from an option strip.
pub fn replicate_variance_and_volatility_swap_strikes<T: Real>(
    forward_price: T,
    risk_free_rate: T,
    expiry: f64,
    variance_of_variance: T,
    strip: &[VarianceSwapStrikeQuote<T>],
) -> Result<ReplicatedVarianceSwapReport<T>, EquityBootstrapError> {
    if !expiry.is_finite() || expiry <= 0.0 {
        return Err(EquityBootstrapError::InvalidInput(
            "expiry must be finite and positive".into(),
        ));
    }
    if !forward_price.to_f64().is_finite() || forward_price.to_f64() <= 0.0 {
        return Err(EquityBootstrapError::InvalidInput(
            "forward_price must be finite and positive".into(),
        ));
    }
    if !risk_free_rate.to_f64().is_finite() {
        return Err(EquityBootstrapError::InvalidInput(
            "risk_free_rate must be finite".into(),
        ));
    }
    if !variance_of_variance.to_f64().is_finite() || variance_of_variance.to_f64() < 0.0 {
        return Err(EquityBootstrapError::InvalidInput(
            "variance_of_variance must be finite and non-negative".into(),
        ));
    }
    if strip.len() < 3 {
        return Err(EquityBootstrapError::InvalidInput(
            "variance strip requires at least three strikes".into(),
        ));
    }
    for (index, quote) in strip.iter().enumerate() {
        let strike = quote.strike.to_f64();
        let put = quote.put_price.to_f64();
        let call = quote.call_price.to_f64();
        if !strike.is_finite()
            || !put.is_finite()
            || !call.is_finite()
            || strike <= 0.0
            || put < 0.0
            || call < 0.0
            || (index > 0 && strike <= strip[index - 1].strike.to_f64())
        {
            return Err(EquityBootstrapError::InvalidInput(
                "variance strip strikes and option prices are outside their domain".into(),
            ));
        }
    }

    let forward = forward_price.to_f64();
    let mut star_idx = 0usize;
    for (index, quote) in strip.iter().enumerate() {
        if quote.strike.to_f64() <= forward {
            star_idx = index;
        }
    }
    let cutoff_strike = strip[star_idx].strike;
    let mut strip_sum = T::zero();
    for index in 0..strip.len() {
        let d_k = if index == 0 {
            strip[1].strike - strip[0].strike
        } else if index == strip.len() - 1 {
            strip[index].strike - strip[index - 1].strike
        } else {
            T::from_f64(0.5) * (strip[index + 1].strike - strip[index - 1].strike)
        };
        let q_i = if index < star_idx {
            strip[index].put_price
        } else if index > star_idx {
            strip[index].call_price
        } else {
            T::from_f64(0.5) * (strip[index].put_price + strip[index].call_price)
        };
        strip_sum += (d_k / (strip[index].strike * strip[index].strike)) * q_i;
    }
    let expiry_t = T::from_f64(expiry);
    let two_over_t = T::from_f64(2.0 / expiry);
    let one = T::from_f64(1.0);
    let ratio = forward_price / cutoff_strike;
    let forward_boundary_adjustment = -(two_over_t * (ratio - one - ratio.ln()));
    let option_strip_variance_contribution =
        two_over_t * (risk_free_rate * expiry_t).exp() * strip_sum;
    let fair_variance_strike = forward_boundary_adjustment + option_strip_variance_contribution;
    if !fair_variance_strike.to_f64().is_finite() || fair_variance_strike.to_f64() <= 0.0 {
        return Err(EquityBootstrapError::NonFiniteResult);
    }
    let fair_variance_swap_vol = fair_variance_strike.sqrt();
    let volatility_swap_convexity_adjustment =
        variance_of_variance / (T::from_f64(8.0) * fair_variance_strike * fair_variance_swap_vol);
    let fair_volatility_swap_strike = fair_variance_swap_vol - volatility_swap_convexity_adjustment;
    let report = ReplicatedVarianceSwapReport {
        cutoff_strike,
        forward_boundary_adjustment,
        option_strip_variance_contribution,
        fair_variance_strike,
        fair_variance_swap_vol,
        volatility_swap_convexity_adjustment,
        fair_volatility_swap_strike,
    };
    if [
        report.cutoff_strike.to_f64(),
        report.forward_boundary_adjustment.to_f64(),
        report.option_strip_variance_contribution.to_f64(),
        report.fair_variance_strike.to_f64(),
        report.fair_variance_swap_vol.to_f64(),
        report.volatility_swap_convexity_adjustment.to_f64(),
        report.fair_volatility_swap_strike.to_f64(),
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(EquityBootstrapError::NonFiniteResult);
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PutCallParityBoxStrikeQuote {
    pub strike: f64,
    pub call_bid: f64,
    pub call_ask: f64,
    pub put_bid: f64,
    pub put_ask: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StrikeParityArbitrageDiagnostic {
    pub strike: f64,
    pub synthetic_forward_bid: f64,
    pub synthetic_forward_ask: f64,
    pub synthetic_forward_mid: f64,
    pub implied_repo_rate_mid: f64,
    pub conversion_arbitrage_net_profit: f64,
    pub reversal_arbitrage_net_profit: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SyntheticForwardBoxArbitrageSpec {
    pub spot_price: f64,
    pub maturity_years: f64,
    pub risk_free_discount_factor: f64,
    pub dividend_present_value: f64,
    pub option_fee_per_leg: f64,
    pub strikes: Vec<PutCallParityBoxStrikeQuote>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SyntheticForwardBoxArbitrageReport {
    pub strike_diagnostics: Vec<StrikeParityArbitrageDiagnostic>,
    pub consensus_synthetic_forward_mid: f64,
    pub consensus_implied_repo_rate: f64,
    pub max_conversion_arbitrage_profit: f64,
    pub max_reversal_arbitrage_profit: f64,
    pub max_box_spread_arbitrage_profit: f64,
    pub best_box_implied_zero_rate: f64,
}

pub fn evaluate_put_call_parity_box_and_implied_repo_arbitrage(
    spec: &SyntheticForwardBoxArbitrageSpec,
) -> Result<SyntheticForwardBoxArbitrageReport, InstrumentError> {
    if !spec.spot_price.is_finite() || spec.spot_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "spot_price must be finite and positive".into(),
        ));
    }
    if !spec.maturity_years.is_finite() || spec.maturity_years <= 0.0 || spec.maturity_years > 30.0
    {
        return Err(InstrumentError::InvalidRequest(
            "maturity_years must be finite and in (0, 30]".into(),
        ));
    }
    if !spec.risk_free_discount_factor.is_finite()
        || spec.risk_free_discount_factor <= 0.0
        || spec.risk_free_discount_factor > 1.2
    {
        return Err(InstrumentError::InvalidRequest(
            "risk_free_discount_factor must be finite and in (0, 1.2]".into(),
        ));
    }
    if !spec.dividend_present_value.is_finite()
        || spec.dividend_present_value < 0.0
        || spec.dividend_present_value >= spec.spot_price
    {
        return Err(InstrumentError::InvalidRequest(
            "dividend_present_value must be finite, non-negative, and below spot_price".into(),
        ));
    }
    if !spec.option_fee_per_leg.is_finite() || spec.option_fee_per_leg < 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "option_fee_per_leg must be finite and non-negative".into(),
        ));
    }
    if spec.strikes.len() < 2 {
        return Err(InstrumentError::InvalidRequest(
            "at least two strike quotes are required".into(),
        ));
    }
    for (index, quote) in spec.strikes.iter().enumerate() {
        if !quote.strike.is_finite()
            || quote.strike <= 0.0
            || !quote.call_bid.is_finite()
            || !quote.call_ask.is_finite()
            || quote.call_bid < 0.0
            || quote.call_ask < quote.call_bid
            || !quote.put_bid.is_finite()
            || !quote.put_ask.is_finite()
            || quote.put_bid < 0.0
            || quote.put_ask < quote.put_bid
            || (index > 0 && quote.strike <= spec.strikes[index - 1].strike)
        {
            return Err(InstrumentError::InvalidRequest(
                "strike quotes must be finite, ordered, and bid-ask valid".into(),
            ));
        }
    }

    let df = spec.risk_free_discount_factor;
    let t = spec.maturity_years;
    let r_rf = -df.ln() / t;
    let prepaid_forward_spot = spec.spot_price - spec.dividend_present_value;
    if !r_rf.is_finite() || !prepaid_forward_spot.is_finite() || prepaid_forward_spot <= 0.0 {
        return Err(InstrumentError::Valuation(
            "risk-free rate or prepaid forward spot is non-finite".into(),
        ));
    }

    let mut strike_diagnostics = Vec::with_capacity(spec.strikes.len());
    let mut synthetic_forward_sum = 0.0_f64;
    let mut implied_repo_sum = 0.0_f64;
    let mut max_conversion_arbitrage_profit = 0.0_f64;
    let mut max_reversal_arbitrage_profit = 0.0_f64;
    for quote in &spec.strikes {
        let call_mid = 0.5 * (quote.call_bid + quote.call_ask);
        let put_mid = 0.5 * (quote.put_bid + quote.put_ask);
        let synthetic_forward_ask = quote.strike + (quote.call_ask - quote.put_bid) / df;
        let synthetic_forward_bid = quote.strike + (quote.call_bid - quote.put_ask) / df;
        let synthetic_forward_mid = quote.strike + (call_mid - put_mid) / df;
        if !synthetic_forward_bid.is_finite()
            || !synthetic_forward_ask.is_finite()
            || !synthetic_forward_mid.is_finite()
            || synthetic_forward_mid <= 0.0
        {
            return Err(InstrumentError::Valuation(
                "synthetic forward midpoint must be finite and positive".into(),
            ));
        }
        let implied_repo_rate_mid = r_rf - (synthetic_forward_mid / prepaid_forward_spot).ln() / t;
        if !implied_repo_rate_mid.is_finite() {
            return Err(InstrumentError::Valuation(
                "implied repo rate is non-finite".into(),
            ));
        }
        let conversion_arbitrage_net_profit =
            (quote.call_bid - quote.put_ask - 2.0 * spec.option_fee_per_leg + quote.strike * df
                - prepaid_forward_spot)
                .max(0.0);
        let reversal_arbitrage_net_profit = (prepaid_forward_spot
            - quote.strike * df
            - (quote.call_ask - quote.put_bid + 2.0 * spec.option_fee_per_leg))
            .max(0.0);
        if !conversion_arbitrage_net_profit.is_finite()
            || !reversal_arbitrage_net_profit.is_finite()
        {
            return Err(InstrumentError::Valuation(
                "conversion or reversal arbitrage result is non-finite".into(),
            ));
        }
        synthetic_forward_sum += synthetic_forward_mid;
        implied_repo_sum += implied_repo_rate_mid;
        max_conversion_arbitrage_profit =
            max_conversion_arbitrage_profit.max(conversion_arbitrage_net_profit);
        max_reversal_arbitrage_profit =
            max_reversal_arbitrage_profit.max(reversal_arbitrage_net_profit);
        strike_diagnostics.push(StrikeParityArbitrageDiagnostic {
            strike: quote.strike,
            synthetic_forward_bid,
            synthetic_forward_ask,
            synthetic_forward_mid,
            implied_repo_rate_mid,
            conversion_arbitrage_net_profit,
            reversal_arbitrage_net_profit,
        });
    }

    let strike_count = spec.strikes.len() as f64;
    let consensus_synthetic_forward_mid = synthetic_forward_sum / strike_count;
    let consensus_implied_repo_rate = implied_repo_sum / strike_count;
    if !consensus_synthetic_forward_mid.is_finite() || !consensus_implied_repo_rate.is_finite() {
        return Err(InstrumentError::Valuation(
            "consensus parity result is non-finite".into(),
        ));
    }

    let widest_pair = (0, spec.strikes.len() - 1);
    let mut widest_pair_zero_rate = 0.0_f64;
    let mut max_box_spread_arbitrage_profit = 0.0_f64;
    let mut max_box_pair_zero_rate = 0.0_f64;
    let mut max_box_pair_seen = false;
    for i in 0..spec.strikes.len() {
        for j in (i + 1)..spec.strikes.len() {
            let k_low = spec.strikes[i];
            let k_high = spec.strikes[j];
            let dk = k_high.strike - k_low.strike;
            if !dk.is_finite() || dk <= 0.0 {
                return Err(InstrumentError::InvalidRequest(
                    "strike pair width must be finite and positive".into(),
                ));
            }
            let box_pv = dk * df;
            let box_ask = (k_low.call_ask - k_low.put_bid) - (k_high.call_bid - k_high.put_ask)
                + 4.0 * spec.option_fee_per_leg;
            let box_bid = (k_low.call_bid - k_low.put_ask)
                - (k_high.call_ask - k_high.put_bid)
                - 4.0 * spec.option_fee_per_leg;
            let box_mid = 0.5
                * ((k_low.call_bid + k_low.call_ask) - (k_low.put_bid + k_low.put_ask))
                - 0.5 * ((k_high.call_bid + k_high.call_ask) - (k_high.put_bid + k_high.put_ask));
            if !box_pv.is_finite()
                || !box_ask.is_finite()
                || !box_bid.is_finite()
                || !box_mid.is_finite()
                || box_mid <= 0.0
            {
                return Err(InstrumentError::Valuation(
                    "box midpoint must be finite and positive".into(),
                ));
            }
            let pair_box_arb = (box_pv - box_ask).max(box_bid - box_pv).max(0.0);
            let pair_box_zero_rate = -(box_mid / dk).ln() / t;
            if !pair_box_arb.is_finite() || !pair_box_zero_rate.is_finite() {
                return Err(InstrumentError::Valuation(
                    "box arbitrage result is non-finite".into(),
                ));
            }
            if (i, j) == widest_pair {
                widest_pair_zero_rate = pair_box_zero_rate;
            }
            if !max_box_pair_seen || pair_box_arb > max_box_spread_arbitrage_profit {
                max_box_spread_arbitrage_profit = pair_box_arb;
                max_box_pair_zero_rate = pair_box_zero_rate;
                max_box_pair_seen = true;
            }
        }
    }
    let best_box_implied_zero_rate = if max_box_spread_arbitrage_profit > 0.0 {
        max_box_pair_zero_rate
    } else {
        widest_pair_zero_rate
    };
    if !best_box_implied_zero_rate.is_finite() {
        return Err(InstrumentError::Valuation(
            "best box implied zero rate is non-finite".into(),
        ));
    }

    Ok(SyntheticForwardBoxArbitrageReport {
        strike_diagnostics,
        consensus_synthetic_forward_mid,
        consensus_implied_repo_rate,
        max_conversion_arbitrage_profit,
        max_reversal_arbitrage_profit,
        max_box_spread_arbitrage_profit,
        best_box_implied_zero_rate,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DiscreteCashDividendEvent {
    pub ex_dividend_time_years: f64,
    pub cash_dividend_amount: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DividendAdjustedOptionValuationSpec {
    pub spot_price: f64,
    pub strike_price: f64,
    pub expiry_time_years: f64,
    pub risk_free_rate: f64,
    pub borrow_cost_rate: f64,
    pub volatility: f64,
    pub dividends: Vec<DiscreteCashDividendEvent>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DividendAdjustedOptionValuationReport {
    pub total_present_value_of_dividends: f64,
    pub escrowed_spot_price: f64,
    pub escrowed_european_call_price: f64,
    pub escrowed_european_put_price: f64,
    pub bos_vandermark_near_dividend_pv: f64,
    pub bos_vandermark_far_dividend_pv: f64,
    pub bos_vandermark_adjusted_spot: f64,
    pub bos_vandermark_adjusted_strike: f64,
    pub bos_vandermark_european_call_price: f64,
    pub bos_vandermark_european_put_price: f64,
    pub black_pseudo_american_call_price: f64,
    pub last_ex_dividend_early_exercise_advantage: f64,
    pub is_early_call_exercise_optimal_before_last_dividend: bool,
}

fn bs_call_put(s: f64, k: f64, t: f64, r: f64, b: f64, sigma: f64) -> (f64, f64) {
    let df = (-r * t).exp();
    let fwd = s * ((r - b) * t).exp();
    let vol_sqrt_t = sigma * t.sqrt();
    let d1 = ((fwd / k).ln() + 0.5 * sigma * sigma * t) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    let call = df
        * (fwd * ql_math::distributions::norm_cdf(d1) - k * ql_math::distributions::norm_cdf(d2));
    let put = df
        * (k * ql_math::distributions::norm_cdf(-d2) - fwd * ql_math::distributions::norm_cdf(-d1));
    (call, put)
}

pub fn evaluate_discrete_dividend_escrowed_vs_bos_vandermark_and_early_call_boundary(
    spec: &DividendAdjustedOptionValuationSpec,
) -> Result<DividendAdjustedOptionValuationReport, InstrumentError> {
    if !spec.spot_price.is_finite() || spec.spot_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "spot price must be finite and positive".into(),
        ));
    }
    if !spec.strike_price.is_finite() || spec.strike_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "strike price must be finite and positive".into(),
        ));
    }
    if !spec.expiry_time_years.is_finite()
        || spec.expiry_time_years <= 0.0
        || spec.expiry_time_years > 30.0
    {
        return Err(InstrumentError::InvalidRequest(
            "expiry must be finite, positive, and no greater than 30 years".into(),
        ));
    }
    if !spec.risk_free_rate.is_finite() || !(-0.05..=0.25).contains(&spec.risk_free_rate) {
        return Err(InstrumentError::InvalidRequest(
            "risk-free rate must be finite and in [-0.05, 0.25]".into(),
        ));
    }
    if !spec.borrow_cost_rate.is_finite() || !(-0.10..=0.50).contains(&spec.borrow_cost_rate) {
        return Err(InstrumentError::InvalidRequest(
            "borrow cost rate must be finite and in [-0.10, 0.50]".into(),
        ));
    }
    if !spec.volatility.is_finite() || spec.volatility <= 0.0 || spec.volatility > 3.0 {
        return Err(InstrumentError::InvalidRequest(
            "volatility must be finite, positive, and no greater than 3.0".into(),
        ));
    }
    if spec.dividends.iter().any(|div| {
        !div.ex_dividend_time_years.is_finite()
            || div.ex_dividend_time_years <= 0.0
            || div.ex_dividend_time_years >= spec.expiry_time_years
            || !div.cash_dividend_amount.is_finite()
            || div.cash_dividend_amount < 0.0
    }) {
        return Err(InstrumentError::InvalidRequest(
            "dividend times must be inside expiry and amounts non-negative".into(),
        ));
    }
    if !spec
        .dividends
        .windows(2)
        .all(|window| window[1].ex_dividend_time_years > window[0].ex_dividend_time_years)
    {
        return Err(InstrumentError::InvalidRequest(
            "dividend events must be strictly ordered by ex-dividend time".into(),
        ));
    }

    let total_present_value_of_dividends = spec
        .dividends
        .iter()
        .map(|div| {
            div.cash_dividend_amount * (-spec.risk_free_rate * div.ex_dividend_time_years).exp()
        })
        .sum::<f64>();
    if !total_present_value_of_dividends.is_finite()
        || total_present_value_of_dividends >= spec.spot_price
    {
        return Err(InstrumentError::InvalidRequest(
            "dividend PV exceeds spot price".into(),
        ));
    }
    let escrowed_spot_price = spec.spot_price - total_present_value_of_dividends;
    let (escrowed_european_call_price, escrowed_european_put_price) = bs_call_put(
        escrowed_spot_price,
        spec.strike_price,
        spec.expiry_time_years,
        spec.risk_free_rate,
        spec.borrow_cost_rate,
        spec.volatility,
    );
    let bos_vandermark_near_dividend_pv = spec
        .dividends
        .iter()
        .map(|div| {
            ((spec.expiry_time_years - div.ex_dividend_time_years) / spec.expiry_time_years)
                * div.cash_dividend_amount
                * (-spec.risk_free_rate * div.ex_dividend_time_years).exp()
        })
        .sum::<f64>();
    let bos_vandermark_far_dividend_pv = spec
        .dividends
        .iter()
        .map(|div| {
            (div.ex_dividend_time_years / spec.expiry_time_years)
                * div.cash_dividend_amount
                * (-spec.risk_free_rate * div.ex_dividend_time_years).exp()
        })
        .sum::<f64>();
    let bos_vandermark_adjusted_spot = spec.spot_price - bos_vandermark_near_dividend_pv;
    if !bos_vandermark_adjusted_spot.is_finite() || bos_vandermark_adjusted_spot <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "Bos-Vandermark adjusted spot must be finite and positive".into(),
        ));
    }
    let bos_vandermark_adjusted_strike = spec.strike_price
        + bos_vandermark_far_dividend_pv
            * ((spec.risk_free_rate - spec.borrow_cost_rate) * spec.expiry_time_years).exp();
    if !bos_vandermark_adjusted_strike.is_finite() || bos_vandermark_adjusted_strike <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "Bos-Vandermark adjusted strike must be finite and positive".into(),
        ));
    }
    let (bos_vandermark_european_call_price, bos_vandermark_european_put_price) = bs_call_put(
        bos_vandermark_adjusted_spot,
        bos_vandermark_adjusted_strike,
        spec.expiry_time_years,
        spec.risk_free_rate,
        spec.borrow_cost_rate,
        spec.volatility,
    );

    let (
        black_pseudo_american_call_price,
        last_ex_dividend_early_exercise_advantage,
        is_early_call_exercise_optimal_before_last_dividend,
    ) = if spec.dividends.is_empty() {
        (escrowed_european_call_price, 0.0, false)
    } else {
        let last_idx = spec.dividends.len() - 1;
        let last_div = spec.dividends[last_idx];
        let pv_divs_before_last = spec.dividends[..last_idx]
            .iter()
            .map(|div| {
                div.cash_dividend_amount * (-spec.risk_free_rate * div.ex_dividend_time_years).exp()
            })
            .sum::<f64>();
        let spot_before_last_div = spec.spot_price - pv_divs_before_last;
        let (early_call_to_last_div, _) = bs_call_put(
            spot_before_last_div,
            spec.strike_price,
            last_div.ex_dividend_time_years,
            spec.risk_free_rate,
            spec.borrow_cost_rate,
            spec.volatility,
        );
        (
            escrowed_european_call_price.max(early_call_to_last_div),
            (early_call_to_last_div - escrowed_european_call_price).max(0.0),
            early_call_to_last_div > escrowed_european_call_price + 1e-12,
        )
    };

    let report = DividendAdjustedOptionValuationReport {
        total_present_value_of_dividends,
        escrowed_spot_price,
        escrowed_european_call_price,
        escrowed_european_put_price,
        bos_vandermark_near_dividend_pv,
        bos_vandermark_far_dividend_pv,
        bos_vandermark_adjusted_spot,
        bos_vandermark_adjusted_strike,
        bos_vandermark_european_call_price,
        bos_vandermark_european_put_price,
        black_pseudo_american_call_price,
        last_ex_dividend_early_exercise_advantage,
        is_early_call_exercise_optimal_before_last_dividend,
    };
    if [
        report.total_present_value_of_dividends,
        report.escrowed_spot_price,
        report.escrowed_european_call_price,
        report.escrowed_european_put_price,
        report.bos_vandermark_near_dividend_pv,
        report.bos_vandermark_far_dividend_pv,
        report.bos_vandermark_adjusted_spot,
        report.bos_vandermark_adjusted_strike,
        report.bos_vandermark_european_call_price,
        report.bos_vandermark_european_put_price,
        report.black_pseudo_american_call_price,
        report.last_ex_dividend_early_exercise_advantage,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "dividend-adjusted option result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OptionGreekPnlAttributionSpec {
    pub initial_spot_price: f64,
    pub terminal_spot_price: f64,
    pub initial_implied_volatility: f64,
    pub terminal_implied_volatility: f64,
    pub initial_short_rate: f64,
    pub terminal_short_rate: f64,
    pub elapsed_time_years: f64,
    pub actual_option_value_change: f64,
    pub delta: f64,
    pub gamma: f64,
    pub vega_per_unit_vol: f64,
    pub theta_per_year: f64,
    pub rho_per_unit_rate: f64,
    pub vanna_d_delta_d_vol: f64,
    pub volga_d_vega_d_vol: f64,
    pub rehedge_intervals_per_elapsed_period: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OptionGreekPnlAttributionReport {
    pub delta_pnl: f64,
    pub gamma_pnl: f64,
    pub theta_pnl: f64,
    pub vega_pnl: f64,
    pub rho_pnl: f64,
    pub vanna_cross_pnl: f64,
    pub volga_convexity_pnl: f64,
    pub realized_vs_implied_gamma_theta_carry_pnl: f64,
    pub total_explained_taylor_pnl: f64,
    pub unexplained_higher_order_residual_pnl: f64,
    pub delta_hedged_net_option_pnl: f64,
    pub boyle_emanuel_discrete_hedge_tracking_error_std: f64,
}

pub fn evaluate_option_greek_pnl_attribution_and_discrete_hedge_error(
    spec: &OptionGreekPnlAttributionSpec,
) -> Result<OptionGreekPnlAttributionReport, InstrumentError> {
    if !spec.initial_spot_price.is_finite() || spec.initial_spot_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "initial spot price must be finite and positive".into(),
        ));
    }
    if !spec.terminal_spot_price.is_finite() || spec.terminal_spot_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "terminal spot price must be finite and positive".into(),
        ));
    }
    if !spec.initial_implied_volatility.is_finite()
        || spec.initial_implied_volatility <= 0.0
        || spec.initial_implied_volatility > 3.0
    {
        return Err(InstrumentError::InvalidRequest(
            "initial implied volatility must be finite, positive, and no greater than 3".into(),
        ));
    }
    if !spec.terminal_implied_volatility.is_finite()
        || spec.terminal_implied_volatility <= 0.0
        || spec.terminal_implied_volatility > 3.0
    {
        return Err(InstrumentError::InvalidRequest(
            "terminal implied volatility must be finite, positive, and no greater than 3".into(),
        ));
    }
    if !spec.initial_short_rate.is_finite() || !(-0.05..=0.25).contains(&spec.initial_short_rate) {
        return Err(InstrumentError::InvalidRequest(
            "initial short rate must be finite and in [-0.05, 0.25]".into(),
        ));
    }
    if !spec.terminal_short_rate.is_finite() || !(-0.05..=0.25).contains(&spec.terminal_short_rate)
    {
        return Err(InstrumentError::InvalidRequest(
            "terminal short rate must be finite and in [-0.05, 0.25]".into(),
        ));
    }
    if !spec.elapsed_time_years.is_finite()
        || spec.elapsed_time_years <= 0.0
        || spec.elapsed_time_years > 1.0
    {
        return Err(InstrumentError::InvalidRequest(
            "elapsed time must be finite, positive, and no greater than one year".into(),
        ));
    }
    if [
        spec.actual_option_value_change,
        spec.delta,
        spec.gamma,
        spec.vega_per_unit_vol,
        spec.theta_per_year,
        spec.rho_per_unit_rate,
        spec.vanna_d_delta_d_vol,
        spec.volga_d_vega_d_vol,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "option value change and Greek inputs must be finite".into(),
        ));
    }
    if !(1..=10_000).contains(&spec.rehedge_intervals_per_elapsed_period) {
        return Err(InstrumentError::InvalidRequest(
            "rehedge intervals must be in [1, 10000]".into(),
        ));
    }

    let delta_s = spec.terminal_spot_price - spec.initial_spot_price;
    let delta_vol = spec.terminal_implied_volatility - spec.initial_implied_volatility;
    let delta_r = spec.terminal_short_rate - spec.initial_short_rate;
    let delta_t = spec.elapsed_time_years;
    let delta_pnl = spec.delta * delta_s;
    let gamma_pnl = 0.5 * spec.gamma * delta_s * delta_s;
    let theta_pnl = spec.theta_per_year * delta_t;
    let vega_pnl = spec.vega_per_unit_vol * delta_vol;
    let rho_pnl = spec.rho_per_unit_rate * delta_r;
    let vanna_cross_pnl = spec.vanna_d_delta_d_vol * delta_s * delta_vol;
    let volga_convexity_pnl = 0.5 * spec.volga_d_vega_d_vol * delta_vol * delta_vol;
    let realized_vs_implied_gamma_theta_carry_pnl = gamma_pnl + theta_pnl;
    let total_explained_taylor_pnl = delta_pnl
        + gamma_pnl
        + theta_pnl
        + vega_pnl
        + rho_pnl
        + vanna_cross_pnl
        + volga_convexity_pnl;
    let unexplained_higher_order_residual_pnl =
        spec.actual_option_value_change - total_explained_taylor_pnl;
    let delta_hedged_net_option_pnl = spec.actual_option_value_change - delta_pnl;
    let boyle_emanuel_discrete_hedge_tracking_error_std =
        (0.5 / (spec.rehedge_intervals_per_elapsed_period as f64)).sqrt()
            * spec.gamma.abs()
            * spec.initial_spot_price
            * spec.initial_spot_price
            * spec.initial_implied_volatility
            * spec.initial_implied_volatility
            * delta_t;

    let report = OptionGreekPnlAttributionReport {
        delta_pnl,
        gamma_pnl,
        theta_pnl,
        vega_pnl,
        rho_pnl,
        vanna_cross_pnl,
        volga_convexity_pnl,
        realized_vs_implied_gamma_theta_carry_pnl,
        total_explained_taylor_pnl,
        unexplained_higher_order_residual_pnl,
        delta_hedged_net_option_pnl,
        boyle_emanuel_discrete_hedge_tracking_error_std,
    };
    if [
        report.delta_pnl,
        report.gamma_pnl,
        report.theta_pnl,
        report.vega_pnl,
        report.rho_pnl,
        report.vanna_cross_pnl,
        report.volga_convexity_pnl,
        report.realized_vs_implied_gamma_theta_carry_pnl,
        report.total_explained_taylor_pnl,
        report.unexplained_higher_order_residual_pnl,
        report.delta_hedged_net_option_pnl,
        report.boyle_emanuel_discrete_hedge_tracking_error_std,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "option Greek attribution result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SingleBarrierOptionSpec {
    pub spot_price: f64,
    pub strike_price: f64,
    pub barrier_level: f64,
    pub expiry_time_years: f64,
    pub risk_free_rate: f64,
    pub dividend_or_borrow_yield: f64,
    pub volatility: f64,
    pub cash_rebate_at_expiry: f64,
    pub is_call: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SingleBarrierOptionReport {
    pub is_down_barrier: bool,
    pub risk_neutral_barrier_touch_probability: f64,
    pub no_touch_survival_probability: f64,
    pub discounted_expiry_rebate_on_touch: f64,
    pub vanilla_european_option_price: f64,
    pub knock_in_option_price: f64,
    pub knock_out_option_price: f64,
    pub knock_out_with_rebate_price: f64,
    pub in_out_parity_residual: f64,
}

pub fn evaluate_rubinstein_reiner_barrier_option_and_hitting_probability(
    spec: &SingleBarrierOptionSpec,
) -> Result<SingleBarrierOptionReport, InstrumentError> {
    if !spec.spot_price.is_finite() || spec.spot_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "spot price must be finite and positive".into(),
        ));
    }
    if !spec.strike_price.is_finite() || spec.strike_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "strike price must be finite and positive".into(),
        ));
    }
    if !spec.barrier_level.is_finite()
        || spec.barrier_level <= 0.0
        || (spec.barrier_level - spec.spot_price).abs() <= 1e-9
    {
        return Err(InstrumentError::InvalidRequest(
            "barrier level must be finite, positive, and distinct from spot".into(),
        ));
    }
    if !spec.expiry_time_years.is_finite()
        || spec.expiry_time_years <= 0.0
        || spec.expiry_time_years > 30.0
    {
        return Err(InstrumentError::InvalidRequest(
            "expiry must be finite, positive, and no greater than 30 years".into(),
        ));
    }
    if !spec.risk_free_rate.is_finite() || !(-0.05..=0.25).contains(&spec.risk_free_rate) {
        return Err(InstrumentError::InvalidRequest(
            "risk-free rate must be finite and in [-0.05, 0.25]".into(),
        ));
    }
    if !spec.dividend_or_borrow_yield.is_finite()
        || !(-0.10..=0.50).contains(&spec.dividend_or_borrow_yield)
    {
        return Err(InstrumentError::InvalidRequest(
            "dividend or borrow yield must be finite and in [-0.10, 0.50]".into(),
        ));
    }
    if !spec.volatility.is_finite() || spec.volatility <= 0.0 || spec.volatility > 3.0 {
        return Err(InstrumentError::InvalidRequest(
            "volatility must be finite and in (0, 3]".into(),
        ));
    }
    if !spec.cash_rebate_at_expiry.is_finite()
        || !(0.0..=1000.0).contains(&spec.cash_rebate_at_expiry)
    {
        return Err(InstrumentError::InvalidRequest(
            "cash rebate must be finite and in [0, 1000]".into(),
        ));
    }

    let s = spec.spot_price;
    let k = spec.strike_price;
    let h = spec.barrier_level;
    let t = spec.expiry_time_years;
    let r = spec.risk_free_rate;
    let q = spec.dividend_or_borrow_yield;
    let b = r - q;
    let sigma = spec.volatility;
    let vol_sqrt_t = sigma * t.sqrt();
    let is_down_barrier = s > h;
    let x = (h / s).ln().abs();
    let dir = if h > s { 1.0 } else { -1.0 };
    let nu = b - 0.5 * sigma * sigma;
    let nu_dir = dir * nu;
    let z1 = (-x + nu_dir * t) / vol_sqrt_t;
    let z2 = (-x - nu_dir * t) / vol_sqrt_t;
    let exponent = (2.0 * nu_dir * x / (sigma * sigma)).clamp(-500.0, 500.0);
    let risk_neutral_barrier_touch_probability = (ql_math::distributions::norm_cdf(z1)
        + exponent.exp() * ql_math::distributions::norm_cdf(z2))
    .clamp(0.0, 1.0);
    let no_touch_survival_probability = 1.0 - risk_neutral_barrier_touch_probability;
    let discounted_expiry_rebate_on_touch =
        (-r * t).exp() * spec.cash_rebate_at_expiry * risk_neutral_barrier_touch_probability;

    let (call_vanilla, put_vanilla) = bs_call_put(s, k, t, r, q, sigma);
    let vanilla_european_option_price = if spec.is_call {
        call_vanilla
    } else {
        put_vanilla
    };

    let phi = if spec.is_call { 1.0 } else { -1.0 };
    let eta = if is_down_barrier { 1.0 } else { -1.0 };
    let mu = (b - 0.5 * sigma * sigma) / (sigma * sigma);
    let lambda = 1.0 + mu;
    let x1 = (s / k).ln() / vol_sqrt_t + lambda * vol_sqrt_t;
    let x2 = (s / h).ln() / vol_sqrt_t + lambda * vol_sqrt_t;
    let y1 = ((h * h) / (s * k)).ln() / vol_sqrt_t + lambda * vol_sqrt_t;
    let y2 = (h / s).ln() / vol_sqrt_t + lambda * vol_sqrt_t;
    let df_q = (-q * t).exp();
    let df_r = (-r * t).exp();
    let hs_ratio = h / s;
    let pow_2lambda = hs_ratio.powf(2.0 * lambda);
    let pow_2lambda_minus_2 = hs_ratio.powf(2.0 * lambda - 2.0);
    let term_a = phi * s * df_q * ql_math::distributions::norm_cdf(phi * x1)
        - phi * k * df_r * ql_math::distributions::norm_cdf(phi * (x1 - vol_sqrt_t));
    let term_b = phi * s * df_q * ql_math::distributions::norm_cdf(phi * x2)
        - phi * k * df_r * ql_math::distributions::norm_cdf(phi * (x2 - vol_sqrt_t));
    let term_c = phi * s * df_q * pow_2lambda * ql_math::distributions::norm_cdf(eta * y1)
        - phi
            * k
            * df_r
            * pow_2lambda_minus_2
            * ql_math::distributions::norm_cdf(eta * (y1 - vol_sqrt_t));
    let term_d = phi * s * df_q * pow_2lambda * ql_math::distributions::norm_cdf(eta * y2)
        - phi
            * k
            * df_r
            * pow_2lambda_minus_2
            * ql_math::distributions::norm_cdf(eta * (y2 - vol_sqrt_t));
    let raw_ki = match (spec.is_call, is_down_barrier) {
        (true, true) => {
            if k >= h {
                term_c
            } else {
                term_a - term_b + term_d
            }
        }
        (true, false) => {
            if k >= h {
                term_a
            } else {
                term_b - term_c + term_d
            }
        }
        (false, true) => {
            if k >= h {
                term_b - term_c + term_d
            } else {
                term_a
            }
        }
        (false, false) => {
            if k >= h {
                term_a - term_b + term_d
            } else {
                term_c
            }
        }
    };
    let knock_in_option_price = raw_ki.clamp(0.0, vanilla_european_option_price);
    let knock_out_option_price = (vanilla_european_option_price - knock_in_option_price).max(0.0);
    let knock_out_with_rebate_price = knock_out_option_price + discounted_expiry_rebate_on_touch;
    let in_out_parity_residual =
        (knock_in_option_price + knock_out_option_price - vanilla_european_option_price).abs();

    let report = SingleBarrierOptionReport {
        is_down_barrier,
        risk_neutral_barrier_touch_probability,
        no_touch_survival_probability,
        discounted_expiry_rebate_on_touch,
        vanilla_european_option_price,
        knock_in_option_price,
        knock_out_option_price,
        knock_out_with_rebate_price,
        in_out_parity_residual,
    };
    if [
        report.risk_neutral_barrier_touch_probability,
        report.no_touch_survival_probability,
        report.discounted_expiry_rebate_on_touch,
        report.vanilla_european_option_price,
        report.knock_in_option_price,
        report.knock_out_option_price,
        report.knock_out_with_rebate_price,
        report.in_out_parity_residual,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "barrier option result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TwoAssetExchangeRainbowOptionSpec {
    pub asset_1_spot: f64,
    pub asset_2_spot: f64,
    pub exchange_quantity_1: f64,
    pub exchange_quantity_2: f64,
    pub asset_1_dividend_yield: f64,
    pub asset_2_dividend_yield: f64,
    pub asset_1_volatility: f64,
    pub asset_2_volatility: f64,
    pub correlation_rho: f64,
    pub expiry_time_years: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TwoAssetExchangeRainbowOptionReport {
    pub composite_margrabe_volatility: f64,
    pub discounted_asset_1_forward_pv: f64,
    pub discounted_asset_2_forward_pv: f64,
    pub margrabe_exchange_2_for_1_price: f64,
    pub margrabe_exchange_1_for_2_price: f64,
    pub stulz_max_of_two_assets_pv: f64,
    pub stulz_min_of_two_assets_pv: f64,
    pub min_max_additivity_residual: f64,
    pub margrabe_correlation_cega_d_price_d_rho: f64,
}

pub fn evaluate_margrabe_exchange_and_stulz_min_max_rainbow_option(
    spec: &TwoAssetExchangeRainbowOptionSpec,
) -> Result<TwoAssetExchangeRainbowOptionReport, InstrumentError> {
    if !spec.asset_1_spot.is_finite() || spec.asset_1_spot <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "asset_1_spot must be finite and positive".into(),
        ));
    }
    if !spec.asset_2_spot.is_finite() || spec.asset_2_spot <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "asset_2_spot must be finite and positive".into(),
        ));
    }
    if !spec.exchange_quantity_1.is_finite() || spec.exchange_quantity_1 <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "exchange_quantity_1 must be finite and positive".into(),
        ));
    }
    if !spec.exchange_quantity_2.is_finite() || spec.exchange_quantity_2 <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "exchange_quantity_2 must be finite and positive".into(),
        ));
    }
    if !spec.asset_1_dividend_yield.is_finite()
        || !(-0.10..=0.50).contains(&spec.asset_1_dividend_yield)
    {
        return Err(InstrumentError::InvalidRequest(
            "asset_1_dividend_yield must be finite and in [-0.10, 0.50]".into(),
        ));
    }
    if !spec.asset_2_dividend_yield.is_finite()
        || !(-0.10..=0.50).contains(&spec.asset_2_dividend_yield)
    {
        return Err(InstrumentError::InvalidRequest(
            "asset_2_dividend_yield must be finite and in [-0.10, 0.50]".into(),
        ));
    }
    if !spec.asset_1_volatility.is_finite()
        || spec.asset_1_volatility <= 0.0
        || spec.asset_1_volatility > 3.0
    {
        return Err(InstrumentError::InvalidRequest(
            "asset_1_volatility must be finite and in (0, 3]".into(),
        ));
    }
    if !spec.asset_2_volatility.is_finite()
        || spec.asset_2_volatility <= 0.0
        || spec.asset_2_volatility > 3.0
    {
        return Err(InstrumentError::InvalidRequest(
            "asset_2_volatility must be finite and in (0, 3]".into(),
        ));
    }
    if !spec.correlation_rho.is_finite()
        || spec.correlation_rho <= -0.999
        || spec.correlation_rho >= 0.999
    {
        return Err(InstrumentError::InvalidRequest(
            "correlation_rho must be finite and strictly between -0.999 and 0.999".into(),
        ));
    }
    if !spec.expiry_time_years.is_finite()
        || spec.expiry_time_years <= 0.0
        || spec.expiry_time_years > 30.0
    {
        return Err(InstrumentError::InvalidRequest(
            "expiry_time_years must be finite and in (0, 30]".into(),
        ));
    }

    let v1 = spec.exchange_quantity_1 * spec.asset_1_spot;
    let v2 = spec.exchange_quantity_2 * spec.asset_2_spot;
    let q1 = spec.asset_1_dividend_yield;
    let q2 = spec.asset_2_dividend_yield;
    let s1 = spec.asset_1_volatility;
    let s2 = spec.asset_2_volatility;
    let rho = spec.correlation_rho;
    let t = spec.expiry_time_years;
    let var_m = (s1 * s1 + s2 * s2 - 2.0 * rho * s1 * s2).max(0.0);
    let composite_margrabe_volatility = var_m.sqrt();
    if !composite_margrabe_volatility.is_finite() || composite_margrabe_volatility <= 1e-9 {
        return Err(InstrumentError::InvalidRequest(
            "composite Margrabe volatility is degenerate".into(),
        ));
    }
    let vol_sqrt_t = composite_margrabe_volatility * t.sqrt();
    let d1 = ((v1 / v2).ln() + (q2 - q1 + 0.5 * var_m) * t) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    let discounted_asset_1_forward_pv = v1 * (-q1 * t).exp();
    let discounted_asset_2_forward_pv = v2 * (-q2 * t).exp();
    let margrabe_exchange_2_for_1_price = (discounted_asset_1_forward_pv
        * ql_math::distributions::norm_cdf(d1)
        - discounted_asset_2_forward_pv * ql_math::distributions::norm_cdf(d2))
    .max(0.0);
    let margrabe_exchange_1_for_2_price = (discounted_asset_2_forward_pv
        * ql_math::distributions::norm_cdf(-d2)
        - discounted_asset_1_forward_pv * ql_math::distributions::norm_cdf(-d1))
    .max(0.0);
    let stulz_max_of_two_assets_pv =
        discounted_asset_2_forward_pv + margrabe_exchange_2_for_1_price;
    let stulz_min_of_two_assets_pv =
        (discounted_asset_1_forward_pv - margrabe_exchange_2_for_1_price).max(0.0);
    let min_max_additivity_residual = (stulz_max_of_two_assets_pv + stulz_min_of_two_assets_pv
        - (discounted_asset_1_forward_pv + discounted_asset_2_forward_pv))
        .abs();
    let margrabe_correlation_cega_d_price_d_rho = -discounted_asset_1_forward_pv
        * t.sqrt()
        * ql_math::distributions::norm_pdf(d1)
        * (s1 * s2 / composite_margrabe_volatility);

    let report = TwoAssetExchangeRainbowOptionReport {
        composite_margrabe_volatility,
        discounted_asset_1_forward_pv,
        discounted_asset_2_forward_pv,
        margrabe_exchange_2_for_1_price,
        margrabe_exchange_1_for_2_price,
        stulz_max_of_two_assets_pv,
        stulz_min_of_two_assets_pv,
        min_max_additivity_residual,
        margrabe_correlation_cega_d_price_d_rho,
    };
    if [
        report.composite_margrabe_volatility,
        report.discounted_asset_1_forward_pv,
        report.discounted_asset_2_forward_pv,
        report.margrabe_exchange_2_for_1_price,
        report.margrabe_exchange_1_for_2_price,
        report.stulz_max_of_two_assets_pv,
        report.stulz_min_of_two_assets_pv,
        report.min_max_additivity_residual,
        report.margrabe_correlation_cega_d_price_d_rho,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "Margrabe and Stulz valuation result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for a Geske (1979) compound option with an underlying European
/// call.  The compound option may be interpreted as either a call on that
/// call or its put-on-call parity counterpart.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CompoundOptionValuationSpec {
    pub spot: f64,
    pub underlying_call_strike_k2: f64,
    pub compound_strike_k1: f64,
    pub compound_expiry_t1_years: f64,
    pub underlying_expiry_t2_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
}

/// Geske compound-option prices and the critical underlying spot diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CompoundOptionValuationReport {
    pub critical_underlying_spot_at_t1: f64,
    pub underlying_call_at_critical_spot_residual: f64,
    pub geske_time_correlation_rho: f64,
    pub underlying_european_call_price_t2: f64,
    pub call_on_call_price: f64,
    pub put_on_call_price: f64,
    pub compound_put_call_parity_rhs: f64,
    pub compound_put_call_parity_residual: f64,
    pub risk_neutral_compound_call_exercise_probability: f64,
}

fn compound_option_log_price_ratio(numerator: f64, denominator: f64) -> f64 {
    let ratio = numerator / denominator;
    if ratio.is_finite() && ratio > 0.0 {
        ratio.ln()
    } else {
        numerator.ln() - denominator.ln()
    }
}

fn compound_option_bs_call(
    spot: f64,
    strike: f64,
    maturity: f64,
    risk_free_rate: f64,
    dividend_yield: f64,
    volatility: f64,
) -> f64 {
    if spot <= 0.0 {
        return 0.0;
    }
    let vol_sqrt_t = volatility * maturity.sqrt();
    let d1 = (compound_option_log_price_ratio(spot, strike)
        + (risk_free_rate - dividend_yield + 0.5 * volatility * volatility) * maturity)
        / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    spot * (-dividend_yield * maturity).exp() * ql_math::distributions::norm_cdf(d1)
        - strike * (-risk_free_rate * maturity).exp() * ql_math::distributions::norm_cdf(d2)
}

fn bivariate_standard_normal_cdf_gauss_legendre(x: f64, y: f64, correlation: f64) -> f64 {
    ql_math::bivariate_normal_cdf(x, y, correlation).clamp(0.0, 1.0)
}

/// Value a Geske compound option and solve the two-stage exercise boundary at
/// the first expiry using a deterministic bracketed Newton--bisection search.
pub fn evaluate_geske_compound_option_and_critical_underlying_boundary(
    spec: &CompoundOptionValuationSpec,
) -> Result<CompoundOptionValuationReport, InstrumentError> {
    if !spec.spot.is_finite()
        || spec.spot <= 0.0
        || !spec.underlying_call_strike_k2.is_finite()
        || spec.underlying_call_strike_k2 <= 0.0
        || !spec.compound_strike_k1.is_finite()
        || spec.compound_strike_k1 <= 0.0
        || !spec.compound_expiry_t1_years.is_finite()
        || !(0.0..=30.0).contains(&spec.compound_expiry_t1_years)
        || spec.compound_expiry_t1_years <= 0.0
        || !spec.underlying_expiry_t2_years.is_finite()
        || spec.underlying_expiry_t2_years <= spec.compound_expiry_t1_years
        || spec.underlying_expiry_t2_years > 30.0
        || !spec.risk_free_rate.is_finite()
        || !(-0.05..=0.50).contains(&spec.risk_free_rate)
        || !spec.dividend_yield.is_finite()
        || !(0.0..=0.50).contains(&spec.dividend_yield)
        || !spec.volatility.is_finite()
        || !(0.0..=3.0).contains(&spec.volatility)
        || spec.volatility <= 0.0
    {
        return Err(InstrumentError::InvalidRequest(
            "compound-option inputs are outside their finite domains".into(),
        ));
    }
    let t1 = spec.compound_expiry_t1_years;
    let t2 = spec.underlying_expiry_t2_years;
    let tau = t2 - t1;
    let k2 = spec.underlying_call_strike_k2;
    let k1 = spec.compound_strike_k1;
    let mut lo = 1e-8 * k2;
    let mut hi = (k2 + k1 * (spec.dividend_yield * tau).exp()) * 4.0;
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return Err(InstrumentError::InvalidRequest(
            "compound-option critical-spot bracket is non-finite".into(),
        ));
    }
    let mut hi_value = compound_option_bs_call(
        hi,
        k2,
        tau,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.volatility,
    );
    let mut expansions = 0;
    while hi_value < k1 && expansions < 32 {
        hi *= 2.0;
        if !hi.is_finite() {
            break;
        }
        hi_value = compound_option_bs_call(
            hi,
            k2,
            tau,
            spec.risk_free_rate,
            spec.dividend_yield,
            spec.volatility,
        );
        expansions += 1;
    }
    if !hi_value.is_finite() || hi_value < k1 {
        return Err(InstrumentError::InvalidRequest(
            "unable to bracket the compound critical underlying spot".into(),
        ));
    }
    let mut lo_value = compound_option_bs_call(
        lo,
        k2,
        tau,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.volatility,
    );
    if lo_value >= k1 {
        lo = 0.0;
        lo_value = 0.0;
    }
    if lo_value >= k1 {
        return Err(InstrumentError::InvalidRequest(
            "critical underlying spot lower bracket is invalid".into(),
        ));
    }
    let discount_dividend = (-spec.dividend_yield * tau).exp();
    let mut best_spot = 0.5 * (lo + hi);
    let mut best_residual = f64::INFINITY;
    for _ in 0..96 {
        let midpoint = 0.5 * (lo + hi);
        let midpoint_value = compound_option_bs_call(
            midpoint,
            k2,
            tau,
            spec.risk_free_rate,
            spec.dividend_yield,
            spec.volatility,
        );
        let midpoint_error = midpoint_value - k1;
        if midpoint_error.abs() < best_residual {
            best_spot = midpoint;
            best_residual = midpoint_error.abs();
        }
        let vol_sqrt_tau = spec.volatility * tau.sqrt();
        let d1 = (compound_option_log_price_ratio(midpoint, k2)
            + (spec.risk_free_rate - spec.dividend_yield
                + 0.5 * spec.volatility * spec.volatility)
                * tau)
            / vol_sqrt_tau;
        let delta = discount_dividend * ql_math::distributions::norm_cdf(d1);
        let newton = if delta.is_finite() && delta > 1e-14 {
            midpoint - midpoint_error / delta
        } else {
            midpoint
        };
        let trial = if newton > lo && newton < hi && newton.is_finite() {
            newton
        } else {
            midpoint
        };
        let trial_value = compound_option_bs_call(
            trial,
            k2,
            tau,
            spec.risk_free_rate,
            spec.dividend_yield,
            spec.volatility,
        );
        let trial_error = trial_value - k1;
        if trial_error.abs() < best_residual {
            best_spot = trial;
            best_residual = trial_error.abs();
        }
        if trial_error >= 0.0 {
            hi = trial;
        } else {
            lo = trial;
        }
    }
    let critical_underlying_spot_at_t1 = best_spot;
    let underlying_call_at_critical_spot_residual = best_residual;
    if !critical_underlying_spot_at_t1.is_finite()
        || !underlying_call_at_critical_spot_residual.is_finite()
        || underlying_call_at_critical_spot_residual > 1e-12
    {
        return Err(InstrumentError::InvalidRequest(
            "critical underlying spot solver did not reach the requested residual".into(),
        ));
    }

    let rho = (t1 / t2).sqrt();
    let sigma = spec.volatility;
    let a1 = (compound_option_log_price_ratio(spec.spot, critical_underlying_spot_at_t1)
        + (spec.risk_free_rate - spec.dividend_yield + 0.5 * sigma * sigma) * t1)
        / (sigma * t1.sqrt());
    let a2 = a1 - sigma * t1.sqrt();
    let b1 = (compound_option_log_price_ratio(spec.spot, k2)
        + (spec.risk_free_rate - spec.dividend_yield + 0.5 * sigma * sigma) * t2)
        / (sigma * t2.sqrt());
    let b2 = b1 - sigma * t2.sqrt();
    let call_on_call_price = (spec.spot
        * (-spec.dividend_yield * t2).exp()
        * bivariate_standard_normal_cdf_gauss_legendre(a1, b1, rho)
        - k2 * (-spec.risk_free_rate * t2).exp()
            * bivariate_standard_normal_cdf_gauss_legendre(a2, b2, rho)
        - k1 * (-spec.risk_free_rate * t1).exp() * ql_math::distributions::norm_cdf(a2))
    .max(0.0);
    let put_on_call_price = (k2
        * (-spec.risk_free_rate * t2).exp()
        * bivariate_standard_normal_cdf_gauss_legendre(-a2, b2, -rho)
        - spec.spot
            * (-spec.dividend_yield * t2).exp()
            * bivariate_standard_normal_cdf_gauss_legendre(-a1, b1, -rho)
        + k1 * (-spec.risk_free_rate * t1).exp() * ql_math::distributions::norm_cdf(-a2))
    .max(0.0);
    let underlying_european_call_price_t2 =
        spec.spot * (-spec.dividend_yield * t2).exp() * ql_math::distributions::norm_cdf(b1)
            - k2 * (-spec.risk_free_rate * t2).exp() * ql_math::distributions::norm_cdf(b2);
    let compound_put_call_parity_rhs =
        underlying_european_call_price_t2 - k1 * (-spec.risk_free_rate * t1).exp();
    let compound_put_call_parity_residual =
        ((call_on_call_price - put_on_call_price) - compound_put_call_parity_rhs).abs();
    let risk_neutral_compound_call_exercise_probability = ql_math::distributions::norm_cdf(a2);
    let report = CompoundOptionValuationReport {
        critical_underlying_spot_at_t1,
        underlying_call_at_critical_spot_residual,
        geske_time_correlation_rho: rho,
        underlying_european_call_price_t2,
        call_on_call_price,
        put_on_call_price,
        compound_put_call_parity_rhs,
        compound_put_call_parity_residual,
        risk_neutral_compound_call_exercise_probability,
    };
    if [
        report.critical_underlying_spot_at_t1,
        report.underlying_call_at_critical_spot_residual,
        report.geske_time_correlation_rho,
        report.underlying_european_call_price_t2,
        report.call_on_call_price,
        report.put_on_call_price,
        report.compound_put_call_parity_rhs,
        report.compound_put_call_parity_residual,
        report.risk_neutral_compound_call_exercise_probability,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.critical_underlying_spot_at_t1 < f64::MIN_POSITIVE
        || report.geske_time_correlation_rho < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::InvalidRequest(
            "compound-option valuation result is non-finite or underflowed".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LookbackOptionValuationSpec {
    pub spot: f64,
    pub realized_running_min_spot: f64,
    pub realized_running_max_spot: f64,
    pub fixed_strike: f64,
    pub expiry_time_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LookbackOptionValuationReport {
    pub floating_strike_lookback_call_price: f64,
    pub floating_strike_lookback_put_price: f64,
    pub fixed_strike_lookback_call_price: f64,
    pub fixed_strike_lookback_put_price: f64,
    pub vanilla_european_call_at_running_min_price: f64,
    pub vanilla_european_put_at_running_max_price: f64,
    pub lookback_min_strike_bonus_over_vanilla_call: f64,
    pub lookback_max_strike_bonus_over_vanilla_put: f64,
    pub expected_discounted_running_max_pv: f64,
    pub expected_discounted_running_min_pv: f64,
    pub lookback_synthesis_identity_residual: f64,
}

pub fn evaluate_lookback_floating_and_fixed_strike_option(
    spec: &LookbackOptionValuationSpec,
) -> Result<LookbackOptionValuationReport, InstrumentError> {
    if !spec.spot.is_finite()
        || spec.spot <= 0.0
        || !spec.realized_running_min_spot.is_finite()
        || spec.realized_running_min_spot <= 0.0
        || spec.realized_running_min_spot > spec.spot
        || !spec.realized_running_max_spot.is_finite()
        || spec.realized_running_max_spot < spec.spot
        || !spec.fixed_strike.is_finite()
        || spec.fixed_strike <= 0.0
        || !spec.expiry_time_years.is_finite()
        || !(0.0..=30.0).contains(&spec.expiry_time_years)
        || spec.expiry_time_years <= 0.0
        || !spec.risk_free_rate.is_finite()
        || !(0.0001..=0.50).contains(&spec.risk_free_rate)
        || !spec.dividend_yield.is_finite()
        || !(0.0..=0.50).contains(&spec.dividend_yield)
        || (spec.risk_free_rate - spec.dividend_yield).abs() < 1e-6
        || !spec.volatility.is_finite()
        || !(0.0..=3.0).contains(&spec.volatility)
        || spec.volatility <= 0.0
    {
        return Err(InstrumentError::InvalidRequest(
            "lookback-option inputs are outside their finite domains".into(),
        ));
    }

    let s = spec.spot;
    let m = spec.realized_running_min_spot;
    let max_spot = spec.realized_running_max_spot;
    let x = spec.fixed_strike;
    let t = spec.expiry_time_years;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let b = r - q;
    let sigma = spec.volatility;
    let v = sigma * t.sqrt();
    let gamma = sigma * sigma / (2.0 * b);
    let discount_q = (-q * t).exp();
    let discount_r = (-r * t).exp();
    let carry_growth = (b * t).exp();

    let a1 = ((s / m).ln() + (b + 0.5 * sigma * sigma) * t) / v;
    let a2 = a1 - v;
    let a3 = a1 - 2.0 * b * t.sqrt() / sigma;
    let floating_strike_lookback_call_price = s * discount_q * ql_math::distributions::norm_cdf(a1)
        - m * discount_r * ql_math::distributions::norm_cdf(a2)
        + s * discount_r
            * gamma
            * ((s / m).powf(-1.0 / gamma) * ql_math::distributions::norm_cdf(-a3)
                - carry_growth * ql_math::distributions::norm_cdf(-a1));

    let b1 = ((s / max_spot).ln() + (b + 0.5 * sigma * sigma) * t) / v;
    let b2 = b1 - v;
    let b3 = b1 - 2.0 * b * t.sqrt() / sigma;
    let floating_strike_lookback_put_price =
        max_spot * discount_r * ql_math::distributions::norm_cdf(-b2)
            - s * discount_q * ql_math::distributions::norm_cdf(-b1)
            + s * discount_r
                * gamma
                * (-(s / max_spot).powf(-1.0 / gamma) * ql_math::distributions::norm_cdf(b3)
                    + carry_growth * ql_math::distributions::norm_cdf(b1));

    let max_strike = max_spot.max(x);
    let e1 = ((s / max_strike).ln() + (b + 0.5 * sigma * sigma) * t) / v;
    let e2 = e1 - v;
    let e3 = e1 - 2.0 * b * t.sqrt() / sigma;
    let fixed_strike_lookback_call_price = (max_spot - x).max(0.0) * discount_r
        + s * discount_q * ql_math::distributions::norm_cdf(e1)
        - max_strike * discount_r * ql_math::distributions::norm_cdf(e2)
        + s * discount_r
            * gamma
            * (-(s / max_strike).powf(-1.0 / gamma) * ql_math::distributions::norm_cdf(e3)
                + carry_growth * ql_math::distributions::norm_cdf(e1));

    let min_strike = m.min(x);
    let f1 = ((s / min_strike).ln() + (b + 0.5 * sigma * sigma) * t) / v;
    let f2 = f1 - v;
    let f3 = f1 - 2.0 * b * t.sqrt() / sigma;
    let fixed_strike_lookback_put_price = (x - m).max(0.0) * discount_r
        + min_strike * discount_r * ql_math::distributions::norm_cdf(-f2)
        - s * discount_q * ql_math::distributions::norm_cdf(-f1)
        + s * discount_r
            * gamma
            * ((s / min_strike).powf(-1.0 / gamma) * ql_math::distributions::norm_cdf(-f3)
                - carry_growth * ql_math::distributions::norm_cdf(-f1));

    let vanilla_european_call_at_running_min_price =
        s * discount_q * ql_math::distributions::norm_cdf(a1)
            - m * discount_r * ql_math::distributions::norm_cdf(a2);
    let vanilla_european_put_at_running_max_price =
        max_spot * discount_r * ql_math::distributions::norm_cdf(-b2)
            - s * discount_q * ql_math::distributions::norm_cdf(-b1);
    let lookback_min_strike_bonus_over_vanilla_call =
        floating_strike_lookback_call_price - vanilla_european_call_at_running_min_price;
    let lookback_max_strike_bonus_over_vanilla_put =
        floating_strike_lookback_put_price - vanilla_european_put_at_running_max_price;
    let expected_discounted_running_max_pv = floating_strike_lookback_put_price + s * discount_q;
    let expected_discounted_running_min_pv = s * discount_q - floating_strike_lookback_call_price;
    let fixed_call_at_m = s * discount_q * ql_math::distributions::norm_cdf(b1)
        - max_spot * discount_r * ql_math::distributions::norm_cdf(b2)
        + s * discount_r
            * gamma
            * (-(s / max_spot).powf(-1.0 / gamma) * ql_math::distributions::norm_cdf(b3)
                + carry_growth * ql_math::distributions::norm_cdf(b1));
    let lookback_synthesis_identity_residual =
        ((fixed_call_at_m + max_spot * discount_r) - expected_discounted_running_max_pv).abs();

    let report = LookbackOptionValuationReport {
        floating_strike_lookback_call_price,
        floating_strike_lookback_put_price,
        fixed_strike_lookback_call_price,
        fixed_strike_lookback_put_price,
        vanilla_european_call_at_running_min_price,
        vanilla_european_put_at_running_max_price,
        lookback_min_strike_bonus_over_vanilla_call,
        lookback_max_strike_bonus_over_vanilla_put,
        expected_discounted_running_max_pv,
        expected_discounted_running_min_pv,
        lookback_synthesis_identity_residual,
    };
    if [
        report.floating_strike_lookback_call_price,
        report.floating_strike_lookback_put_price,
        report.fixed_strike_lookback_call_price,
        report.fixed_strike_lookback_put_price,
        report.vanilla_european_call_at_running_min_price,
        report.vanilla_european_put_at_running_max_price,
        report.lookback_min_strike_bonus_over_vanilla_call,
        report.lookback_max_strike_bonus_over_vanilla_put,
        report.expected_discounted_running_max_pv,
        report.expected_discounted_running_min_pv,
        report.lookback_synthesis_identity_residual,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "lookback-option valuation result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AsianOptionValuationSpec {
    pub spot: f64,
    pub strike: f64,
    pub expiry_time_years: f64,
    pub averaging_observations_count: usize,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AsianOptionValuationReport {
    pub effective_geometric_volatility: f64,
    pub effective_geometric_carry_rate: f64,
    pub kemna_vorst_geometric_call_price: f64,
    pub kemna_vorst_geometric_put_price: f64,
    pub arithmetic_average_first_moment_ratio: f64,
    pub arithmetic_average_second_moment_ratio: f64,
    pub turnbull_wakeman_effective_volatility: f64,
    pub turnbull_wakeman_arithmetic_call_price: f64,
    pub turnbull_wakeman_arithmetic_put_price: f64,
    pub arithmetic_over_geometric_call_spread: f64,
    pub vanilla_european_call_price: f64,
    pub arithmetic_asian_put_call_parity_residual: f64,
}

pub fn evaluate_kemna_vorst_geometric_and_turnbull_wakeman_arithmetic_asian_option(
    spec: &AsianOptionValuationSpec,
) -> Result<AsianOptionValuationReport, InstrumentError> {
    if !spec.spot.is_finite()
        || spec.spot <= 0.0
        || !spec.strike.is_finite()
        || spec.strike <= 0.0
        || !spec.expiry_time_years.is_finite()
        || !(0.0..=30.0).contains(&spec.expiry_time_years)
        || spec.expiry_time_years <= 0.0
        || !(2..=2520).contains(&spec.averaging_observations_count)
        || !spec.risk_free_rate.is_finite()
        || !(-0.05..=0.50).contains(&spec.risk_free_rate)
        || !spec.dividend_yield.is_finite()
        || !(0.0..=0.50).contains(&spec.dividend_yield)
        || !spec.volatility.is_finite()
        || !(0.0..=3.0).contains(&spec.volatility)
        || spec.volatility <= 0.0
    {
        return Err(InstrumentError::InvalidRequest(
            "Asian-option inputs are outside their finite domains".into(),
        ));
    }

    let s = spec.spot;
    let k = spec.strike;
    let t = spec.expiry_time_years;
    let n = spec.averaging_observations_count;
    let n_f = n as f64;
    let delta_t = t / n_f;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let b = r - q;
    let sigma = spec.volatility;

    let effective_geometric_volatility =
        sigma * (((n_f + 1.0) * (2.0 * n_f + 1.0)) / (6.0 * n_f * n_f)).sqrt();
    let effective_geometric_carry_rate = (n_f + 1.0) / (2.0 * n_f) * (b - 0.5 * sigma * sigma)
        + 0.5 * effective_geometric_volatility * effective_geometric_volatility;
    let v_g = effective_geometric_volatility * t.sqrt();
    let d1_g = ((s / k).ln()
        + (effective_geometric_carry_rate
            + 0.5 * effective_geometric_volatility * effective_geometric_volatility)
            * t)
        / v_g;
    let d2_g = d1_g - v_g;
    let kemna_vorst_geometric_call_price = (s
        * ((effective_geometric_carry_rate - r) * t).exp()
        * ql_math::distributions::norm_cdf(d1_g)
        - k * (-r * t).exp() * ql_math::distributions::norm_cdf(d2_g))
    .max(0.0);
    let kemna_vorst_geometric_put_price =
        (k * (-r * t).exp() * ql_math::distributions::norm_cdf(-d2_g)
            - s * ((effective_geometric_carry_rate - r) * t).exp()
                * ql_math::distributions::norm_cdf(-d1_g))
        .max(0.0);

    let mut diag_sum = 0.0;
    let mut off_diag_sum = 0.0;
    let mut suffix_exp_b = 0.0;
    for i in (1..=n).rev() {
        let i_f = i as f64;
        let exp_b_i = (b * i_f * delta_t).exp();
        diag_sum += ((2.0 * b + sigma * sigma) * i_f * delta_t).exp();
        off_diag_sum += 2.0 * ((b + sigma * sigma) * i_f * delta_t).exp() * suffix_exp_b;
        suffix_exp_b += exp_b_i;
    }
    let arithmetic_average_first_moment_ratio = suffix_exp_b / n_f;
    let arithmetic_average_second_moment_ratio = (diag_sum + off_diag_sum) / (n_f * n_f);
    let b_a = arithmetic_average_first_moment_ratio.ln() / t;
    let var_a = ((arithmetic_average_second_moment_ratio
        / (arithmetic_average_first_moment_ratio * arithmetic_average_first_moment_ratio))
        .max(1.0 + 1e-15))
    .ln()
        / t;
    let turnbull_wakeman_effective_volatility = var_a.sqrt();
    let v_a = turnbull_wakeman_effective_volatility * t.sqrt();
    let d1_a = ((s / k).ln() + (b_a + 0.5 * var_a) * t) / v_a;
    let d2_a = d1_a - v_a;
    let turnbull_wakeman_arithmetic_call_price =
        (s * ((b_a - r) * t).exp() * ql_math::distributions::norm_cdf(d1_a)
            - k * (-r * t).exp() * ql_math::distributions::norm_cdf(d2_a))
        .max(0.0);
    let turnbull_wakeman_arithmetic_put_price =
        (k * (-r * t).exp() * ql_math::distributions::norm_cdf(-d2_a)
            - s * ((b_a - r) * t).exp() * ql_math::distributions::norm_cdf(-d1_a))
        .max(0.0);
    let arithmetic_over_geometric_call_spread =
        turnbull_wakeman_arithmetic_call_price - kemna_vorst_geometric_call_price;
    let vanilla_european_call_price = compound_option_bs_call(s, k, t, r, q, sigma);
    let arithmetic_asian_put_call_parity_residual = ((turnbull_wakeman_arithmetic_call_price
        - turnbull_wakeman_arithmetic_put_price)
        - (-r * t).exp() * (s * arithmetic_average_first_moment_ratio - k))
        .abs();

    let report = AsianOptionValuationReport {
        effective_geometric_volatility,
        effective_geometric_carry_rate,
        kemna_vorst_geometric_call_price,
        kemna_vorst_geometric_put_price,
        arithmetic_average_first_moment_ratio,
        arithmetic_average_second_moment_ratio,
        turnbull_wakeman_effective_volatility,
        turnbull_wakeman_arithmetic_call_price,
        turnbull_wakeman_arithmetic_put_price,
        arithmetic_over_geometric_call_spread,
        vanilla_european_call_price,
        arithmetic_asian_put_call_parity_residual,
    };
    if [
        report.effective_geometric_volatility,
        report.effective_geometric_carry_rate,
        report.kemna_vorst_geometric_call_price,
        report.kemna_vorst_geometric_put_price,
        report.arithmetic_average_first_moment_ratio,
        report.arithmetic_average_second_moment_ratio,
        report.turnbull_wakeman_effective_volatility,
        report.turnbull_wakeman_arithmetic_call_price,
        report.turnbull_wakeman_arithmetic_put_price,
        report.arithmetic_over_geometric_call_spread,
        report.vanilla_european_call_price,
        report.arithmetic_asian_put_call_parity_residual,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "Asian-option valuation result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StaticPayoffReplicationSpec {
    pub spot: f64,
    pub expiry_time_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
    pub power_exponent_p: f64,
    pub strike_grid_points_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StaticPayoffReplicationReport {
    pub forward_split_strike_kappa: f64,
    pub exact_power_claim_pv: f64,
    pub static_bond_and_forward_leg_pv: f64,
    pub otm_put_strip_pv: f64,
    pub otm_call_strip_pv: f64,
    pub carr_madan_replicated_power_claim_pv: f64,
    pub replication_relative_error: f64,
    pub breeden_litzenberger_integrated_density_mass: f64,
}

pub fn evaluate_carr_madan_static_option_replication_and_power_option(
    spec: &StaticPayoffReplicationSpec,
) -> Result<StaticPayoffReplicationReport, InstrumentError> {
    if !spec.spot.is_finite()
        || spec.spot <= 0.0
        || !spec.expiry_time_years.is_finite()
        || !(0.0..=10.0).contains(&spec.expiry_time_years)
        || spec.expiry_time_years <= 0.0
        || !spec.risk_free_rate.is_finite()
        || !(-0.05..=0.30).contains(&spec.risk_free_rate)
        || !spec.dividend_yield.is_finite()
        || !(0.0..=0.30).contains(&spec.dividend_yield)
        || !spec.volatility.is_finite()
        || !(0.01..=1.50).contains(&spec.volatility)
        || spec.volatility <= 0.01
        || !spec.power_exponent_p.is_finite()
        || !(0.5..=4.0).contains(&spec.power_exponent_p)
        || spec.power_exponent_p <= 0.5
        || !(32..=1024).contains(&spec.strike_grid_points_count)
    {
        return Err(InstrumentError::InvalidRequest(
            "static payoff replication fields are outside their finite domains".into(),
        ));
    }

    let s = spec.spot;
    let t = spec.expiry_time_years;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let sigma = spec.volatility;
    let p = spec.power_exponent_p;
    let m = spec.strike_grid_points_count;
    let sqrt_t = t.sqrt();
    let sigma_sqrt_t = sigma * sqrt_t;
    let kappa = s * ((r - q) * t).exp();
    let discount_factor = (-r * t).exp();
    let exact_power_claim_pv = discount_factor * (0.5 * p * (p - 1.0) * sigma * sigma * t).exp();
    let static_bond_and_forward_leg_pv = discount_factor;
    let log_moneyness_half_width = 6.0 * sigma_sqrt_t;
    let strikes = (0..m)
        .map(|j| {
            let y = -log_moneyness_half_width
                + 2.0 * log_moneyness_half_width * (j as f64) / ((m - 1) as f64);
            kappa * y.exp()
        })
        .collect::<Vec<_>>();

    let mut otm_put_strip_pv = 0.0;
    let mut otm_call_strip_pv = 0.0;
    let mut breeden_litzenberger_integrated_density_mass = 0.0;
    for (j, &strike) in strikes.iter().enumerate() {
        let delta_k = if j == 0 {
            0.5 * (strikes[1] - strikes[0])
        } else if j + 1 == m {
            0.5 * (strikes[m - 1] - strikes[m - 2])
        } else {
            0.5 * (strikes[j + 1] - strikes[j - 1])
        };
        let y = (strike / kappa).ln();
        let d1 = (-y + 0.5 * sigma * sigma * t) / sigma_sqrt_t;
        let d2 = d1 - sigma_sqrt_t;
        let f_second_derivative = p * (p - 1.0) / (kappa * kappa) * (strike / kappa).powf(p - 2.0);
        if strike < kappa {
            let put_price = strike * discount_factor * ql_math::distributions::norm_cdf(-d2)
                - s * (-q * t).exp() * ql_math::distributions::norm_cdf(-d1);
            otm_put_strip_pv += delta_k * f_second_derivative * put_price;
        } else {
            let call_price = s * (-q * t).exp() * ql_math::distributions::norm_cdf(d1)
                - strike * discount_factor * ql_math::distributions::norm_cdf(d2);
            otm_call_strip_pv += delta_k * f_second_derivative * call_price;
        }
        let density = ql_math::distributions::norm_pdf(d2) / (strike * sigma_sqrt_t);
        breeden_litzenberger_integrated_density_mass += delta_k * density;
    }

    let carr_madan_replicated_power_claim_pv =
        static_bond_and_forward_leg_pv + otm_put_strip_pv + otm_call_strip_pv;
    let replication_relative_error =
        ((carr_madan_replicated_power_claim_pv - exact_power_claim_pv) / exact_power_claim_pv)
            .abs();
    let report = StaticPayoffReplicationReport {
        forward_split_strike_kappa: kappa,
        exact_power_claim_pv,
        static_bond_and_forward_leg_pv,
        otm_put_strip_pv,
        otm_call_strip_pv,
        carr_madan_replicated_power_claim_pv,
        replication_relative_error,
        breeden_litzenberger_integrated_density_mass,
    };
    if [
        report.forward_split_strike_kappa,
        report.exact_power_claim_pv,
        report.static_bond_and_forward_leg_pv,
        report.otm_put_strip_pv,
        report.otm_call_strip_pv,
        report.carr_madan_replicated_power_claim_pv,
        report.replication_relative_error,
        report.breeden_litzenberger_integrated_density_mass,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "static payoff replication result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DupireLocalVolatilityPointSpec {
    pub spot: f64,
    pub strike: f64,
    pub expiry_time_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub svi_a: f64,
    pub svi_b: f64,
    pub svi_rho: f64,
    pub svi_m: f64,
    pub svi_sigma: f64,
    pub total_variance_time_derivative_dw_dt: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DupireLocalVolatilityPointReport {
    pub forward_price: f64,
    pub log_moneyness_k: f64,
    pub total_implied_variance_w: f64,
    pub implied_black_volatility: f64,
    pub dw_dk_first_derivative: f64,
    pub d2w_dk2_second_derivative: f64,
    pub gatheral_durrleman_butterfly_factor_g: f64,
    pub dupire_local_variance: f64,
    pub dupire_local_volatility: f64,
    pub strike_space_dupire_local_volatility: f64,
    pub log_moneyness_vs_strike_dupire_residual: f64,
    pub is_butterfly_and_calendar_arbitrage_free: bool,
}

pub fn evaluate_dupire_local_volatility_from_svi_and_no_arbitrage(
    spec: &DupireLocalVolatilityPointSpec,
) -> Result<DupireLocalVolatilityPointReport, InstrumentError> {
    if !spec.spot.is_finite()
        || spec.spot <= 0.0
        || !spec.strike.is_finite()
        || spec.strike <= 0.0
        || !spec.expiry_time_years.is_finite()
        || !(0.0..=20.0).contains(&spec.expiry_time_years)
        || spec.expiry_time_years <= 0.0
        || !spec.risk_free_rate.is_finite()
        || !(-0.05..=0.30).contains(&spec.risk_free_rate)
        || !spec.dividend_yield.is_finite()
        || !(0.0..=0.30).contains(&spec.dividend_yield)
        || !spec.svi_a.is_finite()
        || !(-1.0..=2.0).contains(&spec.svi_a)
        || spec.svi_a <= -1.0
        || !spec.svi_b.is_finite()
        || !(0.0..=2.0).contains(&spec.svi_b)
        || spec.svi_b <= 0.0
        || !spec.svi_rho.is_finite()
        || !(-0.999..0.999).contains(&spec.svi_rho)
        || !spec.svi_m.is_finite()
        || !(-2.0..=2.0).contains(&spec.svi_m)
        || !spec.svi_sigma.is_finite()
        || !(0.001..=2.0).contains(&spec.svi_sigma)
        || spec.svi_sigma <= 0.001
        || !spec.total_variance_time_derivative_dw_dt.is_finite()
        || !(0.0..=2.0).contains(&spec.total_variance_time_derivative_dw_dt)
        || spec.total_variance_time_derivative_dw_dt <= 0.0
    {
        return Err(InstrumentError::InvalidRequest(
            "Dupire/SVI fields are outside their finite domains".into(),
        ));
    }

    let forward_price =
        spec.spot * ((spec.risk_free_rate - spec.dividend_yield) * spec.expiry_time_years).exp();
    if !forward_price.is_finite() || forward_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "Dupire/SVI forward price is non-finite".into(),
        ));
    }
    let log_moneyness_k = (spec.strike / forward_price).ln();
    let shifted = log_moneyness_k - spec.svi_m;
    let rad = (shifted * shifted + spec.svi_sigma * spec.svi_sigma).sqrt();
    if !log_moneyness_k.is_finite() || !shifted.is_finite() || !rad.is_finite() || rad <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "Dupire/SVI moneyness transform is non-finite".into(),
        ));
    }
    let total_implied_variance_w = spec.svi_a + spec.svi_b * (spec.svi_rho * shifted + rad);
    if !total_implied_variance_w.is_finite() || total_implied_variance_w <= 1e-10 {
        return Err(InstrumentError::InvalidRequest(
            "SVI total implied variance must exceed 1e-10".into(),
        ));
    }
    let sqrt_w = total_implied_variance_w.sqrt();
    let implied_black_volatility = (total_implied_variance_w / spec.expiry_time_years).sqrt();
    let dw_dk_first_derivative = spec.svi_b * (spec.svi_rho + shifted / rad);
    let d2w_dk2_second_derivative =
        spec.svi_b * spec.svi_sigma * spec.svi_sigma / (rad * rad * rad);
    let term1 = 1.0 - (log_moneyness_k * dw_dk_first_derivative) / (2.0 * total_implied_variance_w);
    let term2 = 0.25
        * dw_dk_first_derivative
        * dw_dk_first_derivative
        * (1.0 / total_implied_variance_w + 0.25);
    let gatheral_durrleman_butterfly_factor_g =
        term1 * term1 - term2 + 0.5 * d2w_dk2_second_derivative;
    if !implied_black_volatility.is_finite()
        || !dw_dk_first_derivative.is_finite()
        || !d2w_dk2_second_derivative.is_finite()
        || !gatheral_durrleman_butterfly_factor_g.is_finite()
        || gatheral_durrleman_butterfly_factor_g <= 1e-10
    {
        return Err(InstrumentError::InvalidRequest(
            "SVI variance surface fails positivity or Durrleman conditions".into(),
        ));
    }
    let dupire_local_variance =
        spec.total_variance_time_derivative_dw_dt / gatheral_durrleman_butterfly_factor_g;
    let dupire_local_volatility = dupire_local_variance.sqrt();

    let d1 = -log_moneyness_k / sqrt_w + 0.5 * sqrt_w;
    let d2 = d1 - sqrt_w;
    if !d1.is_finite() || !d2.is_finite() {
        return Err(InstrumentError::InvalidRequest(
            "Dupire Black-Scholes d1/d2 are non-finite".into(),
        ));
    }
    let phi_d1 = ql_math::distributions::norm_pdf(d1);
    let discount_factor = (-spec.risk_free_rate * spec.expiry_time_years).exp();
    let num = discount_factor * forward_price * phi_d1 * spec.total_variance_time_derivative_dw_dt
        / (2.0 * sqrt_w);
    let strike_second_derivative = discount_factor * forward_price * phi_d1
        / (spec.strike * spec.strike * sqrt_w)
        * gatheral_durrleman_butterfly_factor_g;
    let den = 0.5 * spec.strike * spec.strike * strike_second_derivative;
    if !dupire_local_variance.is_finite()
        || dupire_local_variance <= 0.0
        || !dupire_local_volatility.is_finite()
        || !num.is_finite()
        || !den.is_finite()
        || num <= 0.0
        || den <= 0.0
    {
        return Err(InstrumentError::InvalidRequest(
            "Dupire strike-space numerator or denominator is non-finite".into(),
        ));
    }
    let strike_space_dupire_local_volatility = (num / den).sqrt();
    let log_moneyness_vs_strike_dupire_residual =
        (dupire_local_volatility - strike_space_dupire_local_volatility).abs();
    let is_butterfly_and_calendar_arbitrage_free = gatheral_durrleman_butterfly_factor_g > 0.0
        && spec.total_variance_time_derivative_dw_dt > 0.0
        && spec.svi_b * (1.0 + spec.svi_rho.abs()) <= 4.0;
    let report = DupireLocalVolatilityPointReport {
        forward_price,
        log_moneyness_k,
        total_implied_variance_w,
        implied_black_volatility,
        dw_dk_first_derivative,
        d2w_dk2_second_derivative,
        gatheral_durrleman_butterfly_factor_g,
        dupire_local_variance,
        dupire_local_volatility,
        strike_space_dupire_local_volatility,
        log_moneyness_vs_strike_dupire_residual,
        is_butterfly_and_calendar_arbitrage_free,
    };
    if [
        report.forward_price,
        report.log_moneyness_k,
        report.total_implied_variance_w,
        report.implied_black_volatility,
        report.dw_dk_first_derivative,
        report.d2w_dk2_second_derivative,
        report.gatheral_durrleman_butterfly_factor_g,
        report.dupire_local_variance,
        report.dupire_local_volatility,
        report.strike_space_dupire_local_volatility,
        report.log_moneyness_vs_strike_dupire_residual,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "Dupire/SVI result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CorradoSuGramCharlierOptionSpec {
    pub spot_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub base_volatility: f64,
    pub return_skewness_gamma1: f64,
    pub return_excess_kurtosis_gamma2: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CorradoSuGramCharlierOptionReport {
    pub bsm_call_price: f64,
    pub bsm_put_price: f64,
    pub bsm_vega: f64,
    pub skewness_basis_q3: f64,
    pub kurtosis_basis_q4: f64,
    pub gram_charlier_call_price: f64,
    pub gram_charlier_put_price: f64,
    pub skewness_and_kurtosis_price_adjustment: f64,
    pub approximate_implied_volatility: f64,
    pub put_call_parity_residual: f64,
}

pub fn evaluate_corrado_su_gram_charlier_skew_kurtosis_option(
    spec: &CorradoSuGramCharlierOptionSpec,
) -> Result<CorradoSuGramCharlierOptionReport, InstrumentError> {
    let valid = spec.spot_price.is_finite()
        && spec.spot_price > 0.0
        && spec.strike_price.is_finite()
        && spec.strike_price > 0.0
        && spec.expiry_years.is_finite()
        && spec.expiry_years > 0.0
        && spec.expiry_years <= 10.0
        && spec.risk_free_rate.is_finite()
        && (-0.05..=0.30).contains(&spec.risk_free_rate)
        && spec.dividend_yield.is_finite()
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && spec.base_volatility.is_finite()
        && (0.02..=2.0).contains(&spec.base_volatility)
        && spec.return_skewness_gamma1.is_finite()
        && (-2.5..=2.5).contains(&spec.return_skewness_gamma1)
        && spec.return_excess_kurtosis_gamma2.is_finite()
        && (-1.0..=6.0).contains(&spec.return_excess_kurtosis_gamma2);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Corrado-Su Gram-Charlier fields are outside their finite domains".into(),
        ));
    }

    let sqrt_t = spec.expiry_years.sqrt();
    let v = spec.base_volatility * sqrt_t;
    let df_q = (-spec.dividend_yield * spec.expiry_years).exp();
    let df_r = (-spec.risk_free_rate * spec.expiry_years).exp();
    let d1 = ((spec.spot_price / spec.strike_price).ln()
        + (spec.risk_free_rate - spec.dividend_yield + 0.5 * spec.base_volatility.powi(2))
            * spec.expiry_years)
        / v;
    let d2 = d1 - v;
    let phi_d1 = (-0.5 * d1.powi(2)).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let n_d1 = ql_math::norm_cdf(d1);
    let n_d2 = ql_math::norm_cdf(d2);
    let bsm_call_price = (spec.spot_price * df_q * n_d1 - spec.strike_price * df_r * n_d2).max(0.0);
    let forward_intrinsic = spec.spot_price * df_q - spec.strike_price * df_r;
    let bsm_put_price = (bsm_call_price - forward_intrinsic).max(0.0);
    let bsm_vega = spec.spot_price * df_q * sqrt_t * phi_d1;
    let skewness_basis_q3 =
        (spec.spot_price * df_q * v / 6.0) * ((2.0 * v - d1) * phi_d1 + v.powi(2) * n_d1);
    let kurtosis_basis_q4 = (spec.spot_price * df_q * v / 24.0)
        * ((d1.powi(2) - 1.0 - 3.0 * v * (d1 - v)) * phi_d1 + v.powi(3) * n_d1);
    let raw_adjustment = spec.return_skewness_gamma1 * skewness_basis_q3
        + spec.return_excess_kurtosis_gamma2 * kurtosis_basis_q4;
    let intrinsic_call = forward_intrinsic.max(0.0);
    let gram_charlier_call_price = (bsm_call_price + raw_adjustment).max(intrinsic_call);
    let gram_charlier_put_price = (gram_charlier_call_price - forward_intrinsic).max(0.0);
    let skewness_and_kurtosis_price_adjustment = gram_charlier_call_price - bsm_call_price;
    let approximate_implied_volatility = (spec.base_volatility
        + skewness_and_kurtosis_price_adjustment / bsm_vega.max(1e-8))
    .max(1e-4);
    let put_call_parity_residual =
        ((gram_charlier_call_price - gram_charlier_put_price) - forward_intrinsic).abs();
    let report = CorradoSuGramCharlierOptionReport {
        bsm_call_price,
        bsm_put_price,
        bsm_vega,
        skewness_basis_q3,
        kurtosis_basis_q4,
        gram_charlier_call_price,
        gram_charlier_put_price,
        skewness_and_kurtosis_price_adjustment,
        approximate_implied_volatility,
        put_call_parity_residual,
    };
    if [
        report.bsm_call_price,
        report.bsm_put_price,
        report.bsm_vega,
        report.skewness_basis_q3,
        report.kurtosis_basis_q4,
        report.gram_charlier_call_price,
        report.gram_charlier_put_price,
        report.skewness_and_kurtosis_price_adjustment,
        report.approximate_implied_volatility,
        report.put_call_parity_residual,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "Corrado-Su Gram-Charlier result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeskeJohnsonAmericanPutExtrapolationSpec {
    pub spot_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
    pub quadrature_nodes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeskeJohnsonAmericanPutExtrapolationReport {
    pub european_put_p1: f64,
    pub two_date_bermudan_put_p2: f64,
    pub three_date_bermudan_put_p3: f64,
    pub richardson_extrapolated_american_put: f64,
    pub early_exercise_premium: f64,
    pub half_life_critical_exercise_spot_s2: f64,
}

pub fn evaluate_geske_johnson_richardson_extrapolated_american_put(
    spec: &GeskeJohnsonAmericanPutExtrapolationSpec,
) -> Result<GeskeJohnsonAmericanPutExtrapolationReport, InstrumentError> {
    let valid = spec.spot_price > 0.0
        && spec.spot_price.is_finite()
        && spec.strike_price > 0.0
        && spec.strike_price.is_finite()
        && spec.expiry_years > 0.0
        && spec.expiry_years <= 10.0
        && spec.expiry_years.is_finite()
        && (0.001..=0.30).contains(&spec.risk_free_rate)
        && spec.risk_free_rate.is_finite()
        && (0.0..=0.20).contains(&spec.dividend_yield)
        && spec.dividend_yield.is_finite()
        && (0.05..=1.50).contains(&spec.volatility)
        && spec.volatility.is_finite()
        && (31..=201).contains(&spec.quadrature_nodes);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Geske-Johnson American put fields are outside their finite domains".into(),
        ));
    }

    let bsm_put = |s: f64, tau: f64| -> f64 {
        let v = spec.volatility * tau.sqrt();
        let d1 = ((s / spec.strike_price).ln()
            + (spec.risk_free_rate - spec.dividend_yield + 0.5 * spec.volatility.powi(2)) * tau)
            / v;
        let d2 = d1 - v;
        (spec.strike_price * (-spec.risk_free_rate * tau).exp() * ql_math::norm_cdf(-d2)
            - s * (-spec.dividend_yield * tau).exp() * ql_math::norm_cdf(-d1))
        .max(0.0)
    };

    let european_put_p1 = bsm_put(spec.spot_price, spec.expiry_years);

    let dt2 = spec.expiry_years / 2.0;
    let dz2 = 12.0 / spec.quadrature_nodes as f64;
    let normalizer = (2.0 * std::f64::consts::PI).sqrt();
    let mut p2_expectation = 0.0;
    for i in 0..spec.quadrature_nodes {
        let z_i = -6.0 + (i as f64 + 0.5) * dz2;
        let w_i = (-0.5 * z_i.powi(2)).exp() / normalizer * dz2;
        let s_half = spec.spot_price
            * ((spec.risk_free_rate - spec.dividend_yield - 0.5 * spec.volatility.powi(2)) * dt2
                + spec.volatility * dt2.sqrt() * z_i)
                .exp();
        let v_half = (spec.strike_price - s_half)
            .max(0.0)
            .max(bsm_put(s_half, dt2));
        p2_expectation += w_i * v_half;
    }
    let cont_p2 = (-spec.risk_free_rate * dt2).exp() * p2_expectation;
    let two_date_bermudan_put_p2 = cont_p2
        .max((spec.strike_price - spec.spot_price).max(0.0))
        .max(european_put_p1);

    let mut low = 1e-4 * spec.strike_price;
    let mut high = spec.strike_price;
    for _ in 0..50 {
        let mid = 0.5 * (low + high);
        let exercise_value = spec.strike_price - mid;
        let residual = exercise_value - bsm_put(mid, dt2);
        if residual > 0.0 {
            low = mid;
        } else {
            high = mid;
        }
    }
    let half_life_critical_exercise_spot_s2 = 0.5 * (low + high);

    let dt3 = spec.expiry_years / 3.0;
    let dz3 = 12.0 / spec.quadrature_nodes as f64;
    let discount_dt3 = (-spec.risk_free_rate * dt3).exp();
    let mut outer_expectation = 0.0;
    for i in 0..spec.quadrature_nodes {
        let z_1 = -6.0 + (i as f64 + 0.5) * dz3;
        let w_1 = (-0.5 * z_1.powi(2)).exp() / normalizer * dz3;
        let s_1 = spec.spot_price
            * ((spec.risk_free_rate - spec.dividend_yield - 0.5 * spec.volatility.powi(2)) * dt3
                + spec.volatility * dt3.sqrt() * z_1)
                .exp();
        let mut inner_expectation = 0.0;
        for j in 0..spec.quadrature_nodes {
            let z_2 = -6.0 + (j as f64 + 0.5) * dz3;
            let w_2 = (-0.5 * z_2.powi(2)).exp() / normalizer * dz3;
            let s_2 = s_1
                * ((spec.risk_free_rate - spec.dividend_yield - 0.5 * spec.volatility.powi(2))
                    * dt3
                    + spec.volatility * dt3.sqrt() * z_2)
                    .exp();
            let value_at_two_thirds = (spec.strike_price - s_2).max(0.0).max(bsm_put(s_2, dt3));
            inner_expectation += w_2 * value_at_two_thirds;
        }
        let continuation_at_one_third = discount_dt3 * inner_expectation;
        let exercise_at_one_third = (spec.strike_price - s_1).max(0.0);
        let value_at_one_third = continuation_at_one_third.max(exercise_at_one_third);
        outer_expectation += w_1 * value_at_one_third;
    }
    let raw_p3 = discount_dt3 * outer_expectation;
    let three_date_bermudan_put_p3 = raw_p3.max(two_date_bermudan_put_p2);

    let raw_gj =
        4.5 * three_date_bermudan_put_p3 - 4.0 * two_date_bermudan_put_p2 + 0.5 * european_put_p1;
    let richardson_extrapolated_american_put = raw_gj.max(three_date_bermudan_put_p3);
    let early_exercise_premium = (richardson_extrapolated_american_put - european_put_p1).max(0.0);
    let report = GeskeJohnsonAmericanPutExtrapolationReport {
        european_put_p1,
        two_date_bermudan_put_p2,
        three_date_bermudan_put_p3,
        richardson_extrapolated_american_put,
        early_exercise_premium,
        half_life_critical_exercise_spot_s2,
    };
    if [
        report.european_put_p1,
        report.two_date_bermudan_put_p2,
        report.three_date_bermudan_put_p3,
        report.richardson_extrapolated_american_put,
        report.early_exercise_premium,
        report.half_life_critical_exercise_spot_s2,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "Geske-Johnson American put result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BroadieGlassermanKouDiscreteBarrierSpec {
    pub spot_price: f64,
    pub strike_price: f64,
    pub barrier_level: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
    pub discrete_monitoring_dates: usize,
    pub is_call: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BroadieGlassermanKouDiscreteBarrierReport {
    pub bgk_beta_constant: f64,
    pub continuous_barrier_level: f64,
    pub bgk_shifted_effective_barrier_level: f64,
    pub vanilla_european_option_price: f64,
    pub continuous_knock_out_price: f64,
    pub discrete_bgk_knock_out_price: f64,
    pub discrete_bgk_knock_in_price: f64,
    pub discrete_monitoring_knock_out_uplift: f64,
    pub in_out_parity_residual: f64,
}

pub fn evaluate_broadie_glasserman_kou_discrete_barrier_continuity_correction(
    spec: &BroadieGlassermanKouDiscreteBarrierSpec,
) -> Result<BroadieGlassermanKouDiscreteBarrierReport, InstrumentError> {
    if !spec.spot_price.is_finite() || spec.spot_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "spot price must be finite and positive".into(),
        ));
    }
    if !spec.strike_price.is_finite() || spec.strike_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "strike price must be finite and positive".into(),
        ));
    }
    if !spec.barrier_level.is_finite()
        || spec.barrier_level <= 0.0
        || (spec.barrier_level - spec.spot_price).abs() <= 1e-4 * spec.spot_price
    {
        return Err(InstrumentError::InvalidRequest(
            "barrier level must be finite, positive, and separated from spot".into(),
        ));
    }
    if !spec.expiry_years.is_finite() || spec.expiry_years <= 0.0 || spec.expiry_years > 10.0 {
        return Err(InstrumentError::InvalidRequest(
            "expiry must be finite, positive, and no greater than 10 years".into(),
        ));
    }
    if !spec.risk_free_rate.is_finite() || !(-0.05..=0.30).contains(&spec.risk_free_rate) {
        return Err(InstrumentError::InvalidRequest(
            "risk-free rate must be finite and in [-0.05, 0.30]".into(),
        ));
    }
    if !spec.dividend_yield.is_finite() || !(0.0..=0.25).contains(&spec.dividend_yield) {
        return Err(InstrumentError::InvalidRequest(
            "dividend yield must be finite and in [0, 0.25]".into(),
        ));
    }
    if !spec.volatility.is_finite() || spec.volatility <= 0.02 || spec.volatility > 2.0 {
        return Err(InstrumentError::InvalidRequest(
            "volatility must be finite and in [0.02, 2]".into(),
        ));
    }
    if !(1..=2_520).contains(&spec.discrete_monitoring_dates) {
        return Err(InstrumentError::InvalidRequest(
            "discrete monitoring dates must be in [1, 2520]".into(),
        ));
    }

    const BGK_BETA: f64 = 0.582_597_157_939_010_7;
    let dt = spec.expiry_years / spec.discrete_monitoring_dates as f64;
    let is_up_barrier = spec.barrier_level > spec.spot_price;
    let shift_sign = if is_up_barrier { 1.0 } else { -1.0 };
    let bgk_shifted_effective_barrier_level =
        spec.barrier_level * (shift_sign * BGK_BETA * spec.volatility * dt.sqrt()).exp();
    if !bgk_shifted_effective_barrier_level.is_finite() {
        return Err(InstrumentError::InvalidRequest(
            "BGK shifted barrier level is non-finite".into(),
        ));
    }

    let continuous_spec = SingleBarrierOptionSpec {
        spot_price: spec.spot_price,
        strike_price: spec.strike_price,
        barrier_level: spec.barrier_level,
        expiry_time_years: spec.expiry_years,
        risk_free_rate: spec.risk_free_rate,
        dividend_or_borrow_yield: spec.dividend_yield,
        volatility: spec.volatility,
        cash_rebate_at_expiry: 0.0,
        is_call: spec.is_call,
    };
    let cont_rep =
        evaluate_rubinstein_reiner_barrier_option_and_hitting_probability(&continuous_spec)?;
    let shifted_spec = SingleBarrierOptionSpec {
        barrier_level: bgk_shifted_effective_barrier_level,
        ..continuous_spec
    };
    let disc_rep =
        evaluate_rubinstein_reiner_barrier_option_and_hitting_probability(&shifted_spec)?;

    let vanilla_european_option_price = cont_rep.vanilla_european_option_price;
    let continuous_knock_out_price = cont_rep.knock_out_option_price;
    let discrete_bgk_knock_out_price = disc_rep.knock_out_option_price;
    let discrete_bgk_knock_in_price = disc_rep.knock_in_option_price;
    let discrete_monitoring_knock_out_uplift =
        (discrete_bgk_knock_out_price - continuous_knock_out_price).max(0.0);
    let in_out_parity_residual = ((discrete_bgk_knock_in_price + discrete_bgk_knock_out_price)
        - vanilla_european_option_price)
        .abs();

    let report = BroadieGlassermanKouDiscreteBarrierReport {
        bgk_beta_constant: BGK_BETA,
        continuous_barrier_level: spec.barrier_level,
        bgk_shifted_effective_barrier_level,
        vanilla_european_option_price,
        continuous_knock_out_price,
        discrete_bgk_knock_out_price,
        discrete_bgk_knock_in_price,
        discrete_monitoring_knock_out_uplift,
        in_out_parity_residual,
    };
    if [
        report.bgk_beta_constant,
        report.continuous_barrier_level,
        report.bgk_shifted_effective_barrier_level,
        report.vanilla_european_option_price,
        report.continuous_knock_out_price,
        report.discrete_bgk_knock_out_price,
        report.discrete_bgk_knock_in_price,
        report.discrete_monitoring_knock_out_uplift,
        report.in_out_parity_residual,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "BGK discrete barrier result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SabrSmileAndBartlettDeltaSpec {
    pub forward_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub alpha: f64,
    pub beta: f64,
    pub rho: f64,
    pub nu: f64,
    pub is_call: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SabrSmileAndBartlettDeltaReport {
    pub sabr_implied_volatility: f64,
    pub sabr_atm_implied_volatility: f64,
    pub analytical_atm_log_moneyness_skew: f64,
    pub black_option_price: f64,
    pub black_forward_delta: f64,
    pub black_vega: f64,
    pub d_sigma_d_forward: f64,
    pub d_sigma_d_alpha: f64,
    pub bartlett_backbone_and_vanna_delta_adjustment: f64,
    pub bartlett_minimum_variance_forward_delta: f64,
}

pub fn evaluate_hagan_sabr_implied_volatility_and_bartlett_minimum_variance_delta(
    spec: &SabrSmileAndBartlettDeltaSpec,
) -> Result<SabrSmileAndBartlettDeltaReport, InstrumentError> {
    let finite_domain = spec.forward_price.is_finite()
        && spec.strike_price.is_finite()
        && spec.expiry_years.is_finite()
        && spec.risk_free_rate.is_finite()
        && spec.alpha.is_finite()
        && spec.beta.is_finite()
        && spec.rho.is_finite()
        && spec.nu.is_finite()
        && spec.forward_price > 0.0
        && spec.strike_price > 0.0
        && spec.expiry_years > 0.0
        && spec.expiry_years <= 10.0
        && (-0.05..=0.30).contains(&spec.risk_free_rate)
        && spec.alpha > 1e-4
        && spec.alpha <= 5.0
        && (0.0..=1.0).contains(&spec.beta)
        && (-0.95..=0.95).contains(&spec.rho)
        && spec.nu > 1e-4
        && spec.nu <= 3.0;
    if !finite_domain {
        return Err(InstrumentError::InvalidRequest(
            "SABR smile and Bartlett delta input is invalid".into(),
        ));
    }

    let hagan_vol = |f: f64, k: f64, a: f64| -> f64 {
        let one_minus_b = 1.0 - spec.beta;
        let fk_mid = (f * k).powf(0.5 * one_minus_b);
        let log_fk = (f / k).ln();
        let denom_expansion = fk_mid
            * (1.0
                + (one_minus_b.powi(2) / 24.0) * log_fk.powi(2)
                + (one_minus_b.powi(4) / 1920.0) * log_fk.powi(4));
        let z_over_xz = if log_fk.abs() < 1e-7 {
            1.0
        } else {
            let z = (spec.nu / a) * fk_mid * log_fk;
            let xz = ((((1.0 - 2.0 * spec.rho * z + z.powi(2)).max(1e-12)).sqrt() + z - spec.rho)
                / (1.0 - spec.rho))
                .ln();
            z / xz
        };
        let term1 = (one_minus_b.powi(2) / 24.0) * (a.powi(2) / (f * k).powf(one_minus_b));
        let term2 = 0.25 * (spec.rho * spec.beta * spec.nu * a) / fk_mid;
        let term3 = ((2.0 - 3.0 * spec.rho.powi(2)) / 24.0) * spec.nu.powi(2);
        (a / denom_expansion) * z_over_xz * (1.0 + (term1 + term2 + term3) * spec.expiry_years)
    };

    let sabr_implied_volatility = hagan_vol(spec.forward_price, spec.strike_price, spec.alpha);
    let sabr_atm_implied_volatility = hagan_vol(spec.forward_price, spec.forward_price, spec.alpha);
    let one_minus_b = 1.0 - spec.beta;
    let analytical_atm_log_moneyness_skew = 0.5
        * (spec.rho * spec.nu / spec.forward_price.powf(one_minus_b)
            - one_minus_b * spec.alpha / spec.forward_price.powf(2.0 * one_minus_b));
    let eps_f = 1e-4 * spec.forward_price;
    let eps_a = 1e-4 * spec.alpha;
    let d_sigma_d_forward = (hagan_vol(spec.forward_price + eps_f, spec.strike_price, spec.alpha)
        - hagan_vol(spec.forward_price - eps_f, spec.strike_price, spec.alpha))
        / (2.0 * eps_f);
    let d_sigma_d_alpha = (hagan_vol(spec.forward_price, spec.strike_price, spec.alpha + eps_a)
        - hagan_vol(spec.forward_price, spec.strike_price, spec.alpha - eps_a))
        / (2.0 * eps_a);
    let df = (-spec.risk_free_rate * spec.expiry_years).exp();
    let sqrt_t = spec.expiry_years.sqrt();
    let v = sabr_implied_volatility * sqrt_t;
    let d1 = ((spec.forward_price / spec.strike_price).ln() + 0.5 * v.powi(2)) / v;
    let d2 = d1 - v;
    let phi_d1 = (-0.5 * d1.powi(2)).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let black_option_price = if spec.is_call {
        df * (spec.forward_price * ql_math::norm_cdf(d1)
            - spec.strike_price * ql_math::norm_cdf(d2))
        .max(0.0)
    } else {
        df * (spec.strike_price * ql_math::norm_cdf(-d2)
            - spec.forward_price * ql_math::norm_cdf(-d1))
        .max(0.0)
    };
    let black_forward_delta = if spec.is_call {
        df * ql_math::norm_cdf(d1)
    } else {
        -df * ql_math::norm_cdf(-d1)
    };
    let black_vega = df * spec.forward_price * sqrt_t * phi_d1;
    let bartlett_backbone_and_vanna_delta_adjustment = black_vega
        * (d_sigma_d_forward
            + (spec.rho * spec.nu / (spec.alpha * spec.forward_price.powf(one_minus_b)))
                * d_sigma_d_alpha);
    let bartlett_minimum_variance_forward_delta =
        black_forward_delta + bartlett_backbone_and_vanna_delta_adjustment;
    let report = SabrSmileAndBartlettDeltaReport {
        sabr_implied_volatility,
        sabr_atm_implied_volatility,
        analytical_atm_log_moneyness_skew,
        black_option_price,
        black_forward_delta,
        black_vega,
        d_sigma_d_forward,
        d_sigma_d_alpha,
        bartlett_backbone_and_vanna_delta_adjustment,
        bartlett_minimum_variance_forward_delta,
    };
    let numeric_fields = [
        report.sabr_implied_volatility,
        report.sabr_atm_implied_volatility,
        report.analytical_atm_log_moneyness_skew,
        report.black_option_price,
        report.black_forward_delta,
        report.black_vega,
        report.d_sigma_d_forward,
        report.d_sigma_d_alpha,
        report.bartlett_backbone_and_vanna_delta_adjustment,
        report.bartlett_minimum_variance_forward_delta,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::InvalidRequest(
            "SABR smile and Bartlett delta result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BaroneAdesiWhaleyAmericanOptionSpec {
    pub spot: f64,
    pub strike: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
    pub is_call: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BaroneAdesiWhaleyAmericanOptionReport {
    pub european_bsm_price: f64,
    pub intrinsic_value: f64,
    pub critical_spot_boundary_s_star: f64,
    pub quadratic_exponent_q: f64,
    pub early_exercise_premium: f64,
    pub american_option_price: f64,
    pub is_immediate_exercise_optimal: bool,
}

fn baw_european_price_and_d1(
    spot: f64,
    strike: f64,
    maturity_years: f64,
    risk_free_rate: f64,
    dividend_yield: f64,
    volatility: f64,
    is_call: bool,
) -> (f64, f64) {
    let b = risk_free_rate - dividend_yield;
    let sqrt_t = maturity_years.sqrt();
    let volatility_sqrt_t = volatility * sqrt_t;
    let d1 = ((spot / strike).ln() + (b + 0.5 * volatility * volatility) * maturity_years)
        / volatility_sqrt_t;
    let d2 = d1 - volatility_sqrt_t;
    let discount_r = (-risk_free_rate * maturity_years).exp();
    let discount_q = (-dividend_yield * maturity_years).exp();
    let price = if is_call {
        (spot * discount_q * ql_math::norm_cdf(d1) - strike * discount_r * ql_math::norm_cdf(d2))
            .max(0.0)
    } else {
        (strike * discount_r * ql_math::norm_cdf(-d2) - spot * discount_q * ql_math::norm_cdf(-d1))
            .max(0.0)
    };
    (price, d1)
}

/// Evaluate the Barone-Adesi and Whaley quadratic American option
/// approximation for an equity with a continuous dividend yield.
pub fn evaluate_barone_adesi_whaley_american_option(
    spec: &BaroneAdesiWhaleyAmericanOptionSpec,
) -> Result<BaroneAdesiWhaleyAmericanOptionReport, InstrumentError> {
    let finite_fields = [
        spec.spot,
        spec.strike,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.volatility,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && spec.spot > 0.0
        && spec.strike > 0.0
        && spec.maturity_years > 0.0
        && spec.maturity_years <= 30.0
        && spec.risk_free_rate > 0.0
        && spec.risk_free_rate <= 0.50
        && spec.dividend_yield >= 0.0
        && spec.dividend_yield <= 0.50
        && spec.volatility > 0.0
        && spec.volatility <= 3.0;
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Barone-Adesi-Whaley American option input is invalid".into(),
        ));
    }

    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let sigma = spec.volatility;
    let t = spec.maturity_years;
    let sqrt_t = t.sqrt();
    let sigma_sqrt_t = sigma * sqrt_t;
    let discount_q = (-q * t).exp();
    let b = r - q;
    let (european_bsm_price, _) =
        baw_european_price_and_d1(spec.spot, spec.strike, t, r, q, sigma, spec.is_call);
    let intrinsic_value = if spec.is_call {
        (spec.spot - spec.strike).max(0.0)
    } else {
        (spec.strike - spec.spot).max(0.0)
    };

    if spec.is_call && q <= 1e-12 {
        let american_option_price = european_bsm_price.max(intrinsic_value);
        let report = BaroneAdesiWhaleyAmericanOptionReport {
            european_bsm_price,
            intrinsic_value,
            critical_spot_boundary_s_star: 1e12,
            quadratic_exponent_q: 0.0,
            early_exercise_premium: 0.0,
            american_option_price,
            is_immediate_exercise_optimal: false,
        };
        let outputs = [
            report.european_bsm_price,
            report.intrinsic_value,
            report.critical_spot_boundary_s_star,
            report.quadratic_exponent_q,
            report.early_exercise_premium,
            report.american_option_price,
        ];
        if outputs.iter().any(|value| !value.is_finite()) {
            return Err(InstrumentError::Valuation(
                "Barone-Adesi-Whaley American option result is non-finite".into(),
            ));
        }
        return Ok(report);
    }

    let m = 2.0 * r / (sigma * sigma);
    let n = 2.0 * b / (sigma * sigma);
    let rt = r * t;
    let h = -(-rt).exp_m1();
    let k_h = if rt < 1e-6 {
        (2.0 / (sigma * sigma * t)) * (1.0 + 0.5 * rt + rt * rt / 12.0)
    } else {
        m / h
    };
    let discriminant = (n - 1.0).powi(2) + 4.0 * k_h;
    if !discriminant.is_finite() || discriminant < 0.0 {
        return Err(InstrumentError::Valuation(
            "Barone-Adesi-Whaley quadratic discriminant is invalid".into(),
        ));
    }
    let root = discriminant.sqrt();

    let (
        quadratic_exponent_q,
        critical_spot_boundary_s_star,
        early_exercise_premium,
        american_option_price,
        is_immediate_exercise_optimal,
    ) = if spec.is_call {
        let quadratic_exponent_q = (-(n - 1.0) + root) / 2.0;
        if !quadratic_exponent_q.is_finite() || quadratic_exponent_q <= 1.0 {
            return Err(InstrumentError::Valuation(
                "call quadratic exponent is outside its domain".into(),
            ));
        }
        let s_infinity = spec.strike / (1.0 - 1.0 / quadratic_exponent_q);
        let h_2 = -(b * t + 2.0 * sigma * sqrt_t) * spec.strike / (s_infinity - spec.strike);
        let initial = spec.strike + (s_infinity - spec.strike) * (1.0 - h_2.exp());
        let lower = spec.strike * 1.0001;
        let upper = s_infinity.max(spec.strike * 50.0);
        let mut s_star = if initial.is_finite() {
            initial.clamp(lower, upper)
        } else {
            (spec.strike * 1.35).clamp(lower, upper)
        };
        let residual = |s: f64| -> f64 {
            let (c_value, d1) = baw_european_price_and_d1(s, spec.strike, t, r, q, sigma, true);
            let cdf = ql_math::norm_cdf(d1);
            (s - spec.strike) - c_value - s / quadratic_exponent_q * (1.0 - discount_q * cdf)
        };
        for _ in 0..60 {
            let (c_value, d1) =
                baw_european_price_and_d1(s_star, spec.strike, t, r, q, sigma, true);
            let cdf = ql_math::norm_cdf(d1);
            let pdf = ql_math::norm_pdf(d1);
            let growth_term = 1.0 - discount_q * cdf;
            let f_value =
                (s_star - spec.strike) - c_value - s_star / quadratic_exponent_q * growth_term;
            if !f_value.is_finite() || f_value.abs() <= 1e-12 * spec.strike.max(1.0) {
                break;
            }
            let derivative = (1.0 - 1.0 / quadratic_exponent_q) * growth_term
                + discount_q * pdf / (quadratic_exponent_q * sigma_sqrt_t);
            if !derivative.is_finite() || derivative.abs() <= 1e-14 {
                break;
            }
            let current_abs = f_value.abs();
            let mut damping = 1.0;
            let mut candidate = (s_star - f_value / derivative).clamp(lower, upper);
            while damping > 1.0 / 64.0 {
                let candidate_residual = residual(candidate);
                if candidate_residual.is_finite() && candidate_residual.abs() <= current_abs {
                    break;
                }
                damping *= 0.5;
                candidate = (s_star - damping * f_value / derivative).clamp(lower, upper);
            }
            if !candidate.is_finite() {
                break;
            }
            if (candidate - s_star).abs() <= 1e-12 * s_star.max(1.0) {
                s_star = candidate;
                break;
            }
            s_star = candidate;
        }
        let (_, d1_star) = baw_european_price_and_d1(s_star, spec.strike, t, r, q, sigma, true);
        let a_2 = s_star / quadratic_exponent_q * (1.0 - discount_q * ql_math::norm_cdf(d1_star));
        if spec.spot >= s_star {
            let premium = (spec.spot - spec.strike - european_bsm_price).max(0.0);
            (
                quadratic_exponent_q,
                s_star,
                premium,
                (spec.spot - spec.strike).max(european_bsm_price),
                true,
            )
        } else {
            let premium = (a_2 * (spec.spot / s_star).powf(quadratic_exponent_q)).max(0.0);
            let price = (european_bsm_price + premium).max(intrinsic_value);
            (quadratic_exponent_q, s_star, premium, price, false)
        }
    } else {
        let quadratic_exponent_q = (-(n - 1.0) - root) / 2.0;
        if !quadratic_exponent_q.is_finite() || quadratic_exponent_q >= 0.0 {
            return Err(InstrumentError::Valuation(
                "put quadratic exponent is outside its domain".into(),
            ));
        }
        let lower = spec.strike * 1e-4;
        let upper = spec.strike * 0.9999;
        let mut s_star = (0.80 * spec.strike).clamp(lower, upper);
        let residual = |s: f64| -> f64 {
            let (p_value, d1) = baw_european_price_and_d1(s, spec.strike, t, r, q, sigma, false);
            let cdf = ql_math::norm_cdf(-d1);
            (spec.strike - s) - p_value + s / quadratic_exponent_q * (1.0 - discount_q * cdf)
        };
        for _ in 0..60 {
            let (p_value, d1) =
                baw_european_price_and_d1(s_star, spec.strike, t, r, q, sigma, false);
            let cdf = ql_math::norm_cdf(-d1);
            let pdf = ql_math::norm_pdf(d1);
            let growth_term = 1.0 - discount_q * cdf;
            let f_value =
                (spec.strike - s_star) - p_value + s_star / quadratic_exponent_q * growth_term;
            if !f_value.is_finite() || f_value.abs() <= 1e-12 * spec.strike.max(1.0) {
                break;
            }
            let derivative = -(1.0 - 1.0 / quadratic_exponent_q) * growth_term
                + discount_q * pdf / (quadratic_exponent_q * sigma_sqrt_t);
            if !derivative.is_finite() || derivative.abs() <= 1e-14 {
                break;
            }
            let current_abs = f_value.abs();
            let mut damping = 1.0;
            let mut candidate = (s_star - f_value / derivative).clamp(lower, upper);
            while damping > 1.0 / 64.0 {
                let candidate_residual = residual(candidate);
                if candidate_residual.is_finite() && candidate_residual.abs() <= current_abs {
                    break;
                }
                damping *= 0.5;
                candidate = (s_star - damping * f_value / derivative).clamp(lower, upper);
            }
            if !candidate.is_finite() {
                break;
            }
            if (candidate - s_star).abs() <= 1e-12 * s_star.max(1.0) {
                s_star = candidate;
                break;
            }
            s_star = candidate;
        }
        let (_, d1_star) = baw_european_price_and_d1(s_star, spec.strike, t, r, q, sigma, false);
        let a_1 = -s_star / quadratic_exponent_q * (1.0 - discount_q * ql_math::norm_cdf(-d1_star));
        if spec.spot <= s_star {
            let premium = (spec.strike - spec.spot - european_bsm_price).max(0.0);
            (
                quadratic_exponent_q,
                s_star,
                premium,
                (spec.strike - spec.spot).max(european_bsm_price),
                true,
            )
        } else {
            let premium = (a_1 * (spec.spot / s_star).powf(quadratic_exponent_q)).max(0.0);
            let price = (european_bsm_price + premium).max(intrinsic_value);
            (quadratic_exponent_q, s_star, premium, price, false)
        }
    };

    let report = BaroneAdesiWhaleyAmericanOptionReport {
        european_bsm_price,
        intrinsic_value,
        critical_spot_boundary_s_star,
        quadratic_exponent_q,
        early_exercise_premium,
        american_option_price,
        is_immediate_exercise_optimal,
    };
    let outputs = [
        report.european_bsm_price,
        report.intrinsic_value,
        report.critical_spot_boundary_s_star,
        report.quadratic_exponent_q,
        report.early_exercise_premium,
        report.american_option_price,
    ];
    if outputs.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Barone-Adesi-Whaley American option result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Compatibility entry point retaining the earlier descriptive function name.
pub fn evaluate_barone_adesi_whaley_quadratic_american_option(
    spec: &BaroneAdesiWhaleyAmericanOptionSpec,
) -> Result<BaroneAdesiWhaleyAmericanOptionReport, InstrumentError> {
    evaluate_barone_adesi_whaley_american_option(spec)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RollGeskeWhaleyAmericanCallSpec {
    pub spot_price: f64,
    pub strike_price: f64,
    pub ex_dividend_time_years: f64,
    pub expiry_years: f64,
    pub discrete_cash_dividend: f64,
    pub risk_free_rate: f64,
    pub volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RollGeskeWhaleyAmericanCallReport {
    pub present_value_of_dividend: f64,
    pub escrowed_spot_price_sx: f64,
    pub minimum_dividend_for_early_exercise: f64,
    pub is_early_exercise_ever_optimal: bool,
    pub critical_ex_dividend_stock_price_s_star: f64,
    pub european_escrowed_bsm_call_price: f64,
    pub roll_geske_whaley_american_call_price: f64,
    pub early_exercise_dividend_capture_premium: f64,
}

pub fn evaluate_roll_geske_whaley_discrete_dividend_american_call(
    spec: &RollGeskeWhaleyAmericanCallSpec,
) -> Result<RollGeskeWhaleyAmericanCallReport, InstrumentError> {
    let finite_domain = spec.spot_price.is_finite()
        && spec.strike_price.is_finite()
        && spec.ex_dividend_time_years.is_finite()
        && spec.expiry_years.is_finite()
        && spec.discrete_cash_dividend.is_finite()
        && spec.risk_free_rate.is_finite()
        && spec.volatility.is_finite()
        && spec.spot_price > 1.0
        && spec.spot_price <= 100_000.0
        && spec.strike_price > 1.0
        && spec.strike_price <= 100_000.0
        && (0.02..=5.0).contains(&spec.ex_dividend_time_years)
        && spec.expiry_years > spec.ex_dividend_time_years + 0.02
        && spec.expiry_years <= 10.0
        && spec.discrete_cash_dividend > 0.0
        && (0.001..=0.25).contains(&spec.risk_free_rate)
        && (0.05..=1.50).contains(&spec.volatility);
    if !finite_domain {
        return Err(InstrumentError::InvalidRequest(
            "Roll-Geske-Whaley discrete-dividend American call input is invalid".into(),
        ));
    }

    let df_div = (-spec.risk_free_rate * spec.ex_dividend_time_years).exp();
    let present_value_of_dividend = spec.discrete_cash_dividend * df_div;
    let escrowed_spot_price_sx = spec.spot_price - present_value_of_dividend;
    if !present_value_of_dividend.is_finite()
        || !escrowed_spot_price_sx.is_finite()
        || escrowed_spot_price_sx <= 0.20 * spec.spot_price
    {
        return Err(InstrumentError::InvalidRequest(
            "Roll-Geske-Whaley discrete-dividend American call input is invalid".into(),
        ));
    }

    let tau_post = spec.expiry_years - spec.ex_dividend_time_years;
    let df_post = (-spec.risk_free_rate * tau_post).exp();
    let df_full = (-spec.risk_free_rate * spec.expiry_years).exp();
    let minimum_dividend_for_early_exercise = spec.strike_price * (1.0 - df_post);
    let is_early_exercise_ever_optimal =
        spec.discrete_cash_dividend > minimum_dividend_for_early_exercise + 1e-12;

    let v_full = spec.volatility * spec.expiry_years.sqrt();
    let a1 = ((escrowed_spot_price_sx / spec.strike_price).ln()
        + (spec.risk_free_rate + 0.5 * spec.volatility.powi(2)) * spec.expiry_years)
        / v_full;
    let a2 = a1 - v_full;
    let european_escrowed_bsm_call_price = (escrowed_spot_price_sx * ql_math::norm_cdf(a1)
        - spec.strike_price * df_full * ql_math::norm_cdf(a2))
    .max(0.0);

    let (
        critical_ex_dividend_stock_price_s_star,
        roll_geske_whaley_american_call_price,
        early_exercise_dividend_capture_premium,
    ) = if !is_early_exercise_ever_optimal {
        (
            spec.strike_price * 10.0,
            european_escrowed_bsm_call_price,
            0.0,
        )
    } else {
        let k = spec.strike_price;
        let r = spec.risk_free_rate;
        let d = spec.discrete_cash_dividend;
        let v_post = spec.volatility * tau_post.sqrt();
        let f = |s: f64| {
            let d1 = ((s / k).ln() + (r + 0.5 * spec.volatility.powi(2)) * tau_post) / v_post;
            let d2 = d1 - v_post;
            let c_post = s * ql_math::norm_cdf(d1) - k * df_post * ql_math::norm_cdf(d2);
            (s + d - k) - c_post
        };
        let mut lo = k * 0.20;
        let mut hi = k * 20.0;
        while hi < 1e7 * k {
            let bsm_hi =
                ql_vol::black_scholes_price(hi, k, spec.volatility, tau_post, r, 0.0, true);
            if (hi + d - k) - bsm_hi >= 0.0 {
                break;
            }
            hi *= 2.0;
        }
        let f_lo = f(lo);
        let f_hi = f(hi);
        if f_lo.is_finite() && f_hi.is_finite() {
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                let f_mid = f(mid);
                if f_mid > 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
        }
        let s_star = 0.5 * (lo + hi);
        let v_div = spec.volatility * spec.ex_dividend_time_years.sqrt();
        let b1 = ((escrowed_spot_price_sx / s_star).ln()
            + (spec.risk_free_rate + 0.5 * spec.volatility.powi(2)) * spec.ex_dividend_time_years)
            / v_div;
        let b2 = b1 - v_div;
        let rho_neg = -(spec.ex_dividend_time_years / spec.expiry_years).sqrt();
        let rgw_raw = escrowed_spot_price_sx
            * (ql_math::norm_cdf(b1)
                + bivariate_standard_normal_cdf_gauss_legendre(a1, -b1, rho_neg))
            - spec.strike_price
                * df_full
                * (ql_math::norm_cdf(b2) * (spec.risk_free_rate * tau_post).exp()
                    + bivariate_standard_normal_cdf_gauss_legendre(a2, -b2, rho_neg))
            + present_value_of_dividend * ql_math::norm_cdf(b2);
        let american_price = rgw_raw.max(european_escrowed_bsm_call_price);
        (
            s_star,
            american_price,
            (american_price - european_escrowed_bsm_call_price).max(0.0),
        )
    };

    let report = RollGeskeWhaleyAmericanCallReport {
        present_value_of_dividend,
        escrowed_spot_price_sx,
        minimum_dividend_for_early_exercise,
        is_early_exercise_ever_optimal,
        critical_ex_dividend_stock_price_s_star,
        european_escrowed_bsm_call_price,
        roll_geske_whaley_american_call_price,
        early_exercise_dividend_capture_premium,
    };
    let numeric_fields = [
        report.present_value_of_dividend,
        report.escrowed_spot_price_sx,
        report.minimum_dividend_for_early_exercise,
        report.critical_ex_dividend_stock_price_s_star,
        report.european_escrowed_bsm_call_price,
        report.roll_geske_whaley_american_call_price,
        report.early_exercise_dividend_capture_premium,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::InvalidRequest(
            "Roll-Geske-Whaley discrete-dividend American call result is non-finite".into(),
        ));
    }
    Ok(report)
}

pub fn evaluate_roll_geske_whaley_american_call_with_discrete_dividend(
    spec: &RollGeskeWhaleyAmericanCallSpec,
) -> Result<RollGeskeWhaleyAmericanCallReport, InstrumentError> {
    evaluate_roll_geske_whaley_discrete_dividend_american_call(spec)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CarrMadanHestonFourierOptionSpec {
    pub spot_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub initial_variance_v0: f64,
    pub mean_reversion_kappa: f64,
    pub long_run_variance_theta: f64,
    pub vol_of_vol_sigma: f64,
    pub spot_vol_correlation_rho: f64,
    pub damping_alpha: f64,
    pub integration_upper_bound_u: f64,
    pub quadrature_steps: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CarrMadanHestonFourierOptionReport {
    pub feller_variance_ratio: f64,
    pub expected_integrated_variance_per_year: f64,
    pub constant_vol_bsm_call_benchmark: f64,
    pub carr_madan_heston_call_price: f64,
    pub carr_madan_heston_put_price: f64,
    pub heston_minus_bsm_call_price_spread: f64,
    pub heston_equivalent_bsm_implied_vol: f64,
}

fn carr_madan_c_mul((a, b): (f64, f64), (c, d): (f64, f64)) -> (f64, f64) {
    (a * c - b * d, a * d + b * c)
}

fn carr_madan_c_div((a, b): (f64, f64), (c, d): (f64, f64)) -> (f64, f64) {
    let den = c * c + d * d;
    ((a * c + b * d) / den, (b * c - a * d) / den)
}

fn carr_madan_c_exp((a, b): (f64, f64)) -> (f64, f64) {
    let ea = a.exp();
    (ea * b.cos(), ea * b.sin())
}

fn carr_madan_c_ln((a, b): (f64, f64)) -> (f64, f64) {
    (0.5 * (a * a + b * b).ln(), b.atan2(a))
}

fn carr_madan_c_sqrt((a, b): (f64, f64)) -> (f64, f64) {
    let r = (a * a + b * b).sqrt();
    let re = (0.5 * (r + a)).max(0.0).sqrt();
    let im = (0.5 * (r - a)).max(0.0).sqrt().copysign(b);
    (re, im)
}

pub fn evaluate_carr_madan_heston_stochastic_vol_fourier_option(
    spec: &CarrMadanHestonFourierOptionSpec,
) -> Result<CarrMadanHestonFourierOptionReport, InstrumentError> {
    let valid = [
        spec.spot_price,
        spec.strike_price,
        spec.expiry_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.initial_variance_v0,
        spec.mean_reversion_kappa,
        spec.long_run_variance_theta,
        spec.vol_of_vol_sigma,
        spec.spot_vol_correlation_rho,
        spec.damping_alpha,
        spec.integration_upper_bound_u,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.spot_price > 0.0
        && spec.spot_price <= 100_000.0
        && spec.strike_price > 0.0
        && spec.strike_price <= 100_000.0
        && (0.05..=10.0).contains(&spec.expiry_years)
        && (-0.02..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.20).contains(&spec.dividend_yield)
        && (0.0004..=1.0).contains(&spec.initial_variance_v0)
        && (0.05..=10.0).contains(&spec.mean_reversion_kappa)
        && (0.0004..=1.0).contains(&spec.long_run_variance_theta)
        && (0.01..=2.0).contains(&spec.vol_of_vol_sigma)
        && (-0.98..=0.98).contains(&spec.spot_vol_correlation_rho)
        && (0.5..=5.0).contains(&spec.damping_alpha)
        && (20.0..=300.0).contains(&spec.integration_upper_bound_u)
        && (128..=4096).contains(&spec.quadrature_steps);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Carr-Madan Heston Fourier option input is invalid".into(),
        ));
    }

    let kappa = spec.mean_reversion_kappa;
    let theta = spec.long_run_variance_theta;
    let sigma = spec.vol_of_vol_sigma;
    let rho = spec.spot_vol_correlation_rho;
    let v0 = spec.initial_variance_v0;
    let t = spec.expiry_years;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let feller_variance_ratio = 2.0 * kappa * theta / (sigma * sigma);
    let expected_integrated_variance_per_year =
        theta + (v0 - theta) * (1.0 - (-kappa * t).exp()) / (kappa * t);
    let vol_bar = expected_integrated_variance_per_year.sqrt();
    let bsm_call = |vol: f64| -> f64 {
        let vt = vol * t.sqrt();
        let d1 = ((spec.spot_price / spec.strike_price).ln() + (r - q + 0.5 * vol * vol) * t) / vt;
        let d2 = d1 - vt;
        (spec.spot_price * (-q * t).exp() * ql_math::norm_cdf(d1)
            - spec.strike_price * (-r * t).exp() * ql_math::norm_cdf(d2))
        .max(0.0)
    };
    let constant_vol_bsm_call_benchmark = bsm_call(vol_bar);

    let heston_char_fn = |z_re: f64, z_im: f64| -> (f64, f64) {
        let iz = (-z_im, z_re);
        let xi = (kappa - rho * sigma * iz.0, -rho * sigma * iz.1);
        let z2_plus_iz = (z_re * z_re - z_im * z_im - z_im, 2.0 * z_re * z_im + z_re);
        let d_arg = (
            xi.0 * xi.0 - xi.1 * xi.1 + sigma * sigma * z2_plus_iz.0,
            2.0 * xi.0 * xi.1 + sigma * sigma * z2_plus_iz.1,
        );
        let d = carr_madan_c_sqrt(d_arg);
        let g = carr_madan_c_div((xi.0 - d.0, xi.1 - d.1), (xi.0 + d.0, xi.1 + d.1));
        let exp_neg_dt = carr_madan_c_exp((-d.0 * t, -d.1 * t));
        let g_exp = carr_madan_c_mul(g, exp_neg_dt);
        let ln_ratio = carr_madan_c_ln(carr_madan_c_div(
            (1.0 - g_exp.0, -g_exp.1),
            (1.0 - g.0, -g.1),
        ));
        let xi_minus_d = (xi.0 - d.0, xi.1 - d.1);
        let c_term_base = carr_madan_c_mul(((r - q) * t, 0.0), iz);
        let c_term_variation = (
            xi_minus_d.0 * t - 2.0 * ln_ratio.0,
            xi_minus_d.1 * t - 2.0 * ln_ratio.1,
        );
        let c_term = (
            c_term_base.0 + (kappa * theta / (sigma * sigma)) * c_term_variation.0,
            c_term_base.1 + (kappa * theta / (sigma * sigma)) * c_term_variation.1,
        );
        let d_term = carr_madan_c_mul(
            (v0 / (sigma * sigma), 0.0),
            carr_madan_c_mul(
                xi_minus_d,
                carr_madan_c_div(
                    (1.0 - exp_neg_dt.0, -exp_neg_dt.1),
                    (1.0 - g_exp.0, -g_exp.1),
                ),
            ),
        );
        let x0 = spec.spot_price.ln();
        let exponent = (
            c_term.0 + d_term.0 + x0 * iz.0,
            c_term.1 + d_term.1 + x0 * iz.1,
        );
        carr_madan_c_exp(exponent)
    };

    let du = spec.integration_upper_bound_u / spec.quadrature_steps as f64;
    let alpha = spec.damping_alpha;
    let k_log = spec.strike_price.ln();
    let df_r = (-r * t).exp();
    let mut sum = 0.0_f64;
    for idx in 0..spec.quadrature_steps {
        let v = (idx as f64 + 0.5) * du;
        let phi = heston_char_fn(v, -(alpha + 1.0));
        let denom = (alpha * alpha + alpha - v * v, (2.0 * alpha + 1.0) * v);
        let psi = carr_madan_c_div((df_r * phi.0, df_r * phi.1), denom);
        let phase = ((v * k_log).cos(), -(v * k_log).sin());
        let integrand_re = phase.0 * psi.0 - phase.1 * psi.1;
        sum += integrand_re * du;
    }
    let forward_intrinsic = spec.spot_price * (-q * t).exp() - spec.strike_price * df_r;
    let carr_madan_heston_call_price =
        (((-alpha * k_log).exp() / std::f64::consts::PI) * sum).max(forward_intrinsic.max(0.0));
    let carr_madan_heston_put_price = (carr_madan_heston_call_price - forward_intrinsic).max(0.0);
    let heston_minus_bsm_call_price_spread =
        carr_madan_heston_call_price - constant_vol_bsm_call_benchmark;

    let mut implied_vol_lo = 0.005;
    let mut implied_vol_hi = 3.0;
    for _ in 0..50 {
        let implied_vol_mid = 0.5 * (implied_vol_lo + implied_vol_hi);
        if bsm_call(implied_vol_mid) < carr_madan_heston_call_price {
            implied_vol_lo = implied_vol_mid;
        } else {
            implied_vol_hi = implied_vol_mid;
        }
    }
    let heston_equivalent_bsm_implied_vol = 0.5 * (implied_vol_lo + implied_vol_hi);
    let report = CarrMadanHestonFourierOptionReport {
        feller_variance_ratio,
        expected_integrated_variance_per_year,
        constant_vol_bsm_call_benchmark,
        carr_madan_heston_call_price,
        carr_madan_heston_put_price,
        heston_minus_bsm_call_price_spread,
        heston_equivalent_bsm_implied_vol,
    };
    let numeric_fields = [
        report.feller_variance_ratio,
        report.expected_integrated_variance_per_year,
        report.constant_vol_bsm_call_benchmark,
        report.carr_madan_heston_call_price,
        report.carr_madan_heston_put_price,
        report.heston_minus_bsm_call_price_spread,
        report.heston_equivalent_bsm_implied_vol,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::InvalidRequest(
            "Carr-Madan Heston Fourier option result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BjerksundStenslandAmericanOptionSpec {
    pub is_call: bool,
    pub spot_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BjerksundStenslandAmericanOptionReport {
    pub european_bsm_price: f64,
    pub intrinsic_value: f64,
    pub power_exponent_beta: f64,
    pub closed_form_trigger_boundary_i: f64,
    pub bjerksund_stensland_american_price: f64,
    pub early_exercise_premium: f64,
    pub is_immediate_exercise_optimal: bool,
}

fn bs93_call_core(
    s: f64,
    x: f64,
    t: f64,
    r_eff: f64,
    b_eff: f64,
    sigma: f64,
) -> (f64, f64, f64, bool) {
    let sigma2 = sigma * sigma;
    let beta =
        (0.5 - b_eff / sigma2) + ((b_eff / sigma2 - 0.5).powi(2) + 2.0 * r_eff / sigma2).sqrt();
    let b_inf = (beta / (beta - 1.0)) * x;
    let b_zero = x.max((r_eff / (r_eff - b_eff)) * x);
    let h_t = -(b_eff * t + 2.0 * sigma * t.sqrt()) * (b_zero / (b_inf - b_zero));
    let i_trigger = b_zero + (b_inf - b_zero) * (1.0 - h_t.exp());
    if s >= i_trigger {
        return (beta, i_trigger, s - x, true);
    }

    let alpha = (i_trigger - x) * i_trigger.powf(-beta);
    let phi = |s_val: f64, gamma: f64, h_val: f64| -> f64 {
        let lambda = (-r_eff + gamma * b_eff + 0.5 * gamma * (gamma - 1.0) * sigma2) * t;
        let vt = sigma * t.sqrt();
        let d1 = -((s_val / h_val).ln() + (b_eff + (gamma - 0.5) * sigma2) * t) / vt;
        let d2 = d1 - 2.0 * (i_trigger / s_val).ln() / vt;
        let kappa = 2.0 * b_eff / sigma2 + (2.0 * gamma - 1.0);
        lambda.exp()
            * s_val.powf(gamma)
            * (ql_math::norm_cdf(d1) - (i_trigger / s_val).powf(kappa) * ql_math::norm_cdf(d2))
    };
    let val = alpha * s.powf(beta) - alpha * phi(s, beta, i_trigger) + phi(s, 1.0, i_trigger)
        - phi(s, 1.0, x)
        - x * phi(s, 0.0, i_trigger)
        + x * phi(s, 0.0, x);
    (beta, i_trigger, val, false)
}

pub fn evaluate_bjerksund_stensland_closed_form_american_option(
    spec: &BjerksundStenslandAmericanOptionSpec,
) -> Result<BjerksundStenslandAmericanOptionReport, InstrumentError> {
    let valid = [
        spec.spot_price,
        spec.strike_price,
        spec.expiry_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.volatility,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.spot_price > 0.0
        && spec.spot_price <= 100_000.0
        && spec.strike_price > 0.0
        && spec.strike_price <= 100_000.0
        && (0.01..=10.0).contains(&spec.expiry_years)
        && (0.001..=0.30).contains(&spec.risk_free_rate)
        && (0.0..=0.30).contains(&spec.dividend_yield)
        && (!spec.is_call || spec.dividend_yield >= 0.001)
        && (0.02..=1.50).contains(&spec.volatility);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Bjerksund-Stensland American option input is invalid".into(),
        ));
    }

    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let b = r - q;
    let sigma = spec.volatility;
    let t = spec.expiry_years;
    let vt = sigma * t.sqrt();
    let d1_eu = ((spec.spot_price / spec.strike_price).ln() + (b + 0.5 * sigma * sigma) * t) / vt;
    let d2_eu = d1_eu - vt;
    let european_bsm_price = if spec.is_call {
        (spec.spot_price * (-q * t).exp() * ql_math::norm_cdf(d1_eu)
            - spec.strike_price * (-r * t).exp() * ql_math::norm_cdf(d2_eu))
        .max(0.0)
    } else {
        (spec.strike_price * (-r * t).exp() * ql_math::norm_cdf(-d2_eu)
            - spec.spot_price * (-q * t).exp() * ql_math::norm_cdf(-d1_eu))
        .max(0.0)
    };
    let intrinsic_value = if spec.is_call {
        (spec.spot_price - spec.strike_price).max(0.0)
    } else {
        (spec.strike_price - spec.spot_price).max(0.0)
    };

    let (
        power_exponent_beta,
        closed_form_trigger_boundary_i,
        raw_price,
        is_immediate_exercise_optimal,
    ) = if spec.is_call {
        bs93_call_core(spec.spot_price, spec.strike_price, t, r, b, sigma)
    } else {
        let r_dual = q.max(1e-6);
        let b_dual = -b;
        let (beta, dual_i, raw_price, immediate) =
            bs93_call_core(spec.strike_price, spec.spot_price, t, r_dual, b_dual, sigma);
        (
            beta,
            spec.spot_price * spec.strike_price / dual_i,
            raw_price,
            immediate,
        )
    };
    let bjerksund_stensland_american_price = raw_price.max(european_bsm_price).max(intrinsic_value);
    let early_exercise_premium = (bjerksund_stensland_american_price - european_bsm_price).max(0.0);
    let report = BjerksundStenslandAmericanOptionReport {
        european_bsm_price,
        intrinsic_value,
        power_exponent_beta,
        closed_form_trigger_boundary_i,
        bjerksund_stensland_american_price,
        early_exercise_premium,
        is_immediate_exercise_optimal,
    };
    let numeric_fields = [
        report.european_bsm_price,
        report.intrinsic_value,
        report.power_exponent_beta,
        report.closed_form_trigger_boundary_i,
        report.bjerksund_stensland_american_price,
        report.early_exercise_premium,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::InvalidRequest(
            "Bjerksund-Stensland American option result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GatheralJacquierSsviSurfaceSpec {
    pub log_moneyness_k: f64,
    pub near_expiry_years: f64,
    pub far_expiry_years: f64,
    pub near_atm_total_variance_theta: f64,
    pub far_atm_total_variance_theta: f64,
    pub correlation_rho: f64,
    pub curvature_eta: f64,
    pub power_law_gamma: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GatheralJacquierSsviSurfaceReport {
    pub near_phi_curvature: f64,
    pub far_phi_curvature: f64,
    pub near_total_implied_variance: f64,
    pub far_total_implied_variance: f64,
    pub near_implied_volatility: f64,
    pub far_implied_volatility: f64,
    pub near_atm_implied_vol_skew: f64,
    pub near_butterfly_condition_lhs_1: f64,
    pub near_butterfly_condition_lhs_2: f64,
    pub is_butterfly_and_calendar_arbitrage_free: bool,
}

pub fn evaluate_gatheral_jacquier_ssvi_surface_and_arbitrage_bounds(
    spec: &GatheralJacquierSsviSurfaceSpec,
) -> Result<GatheralJacquierSsviSurfaceReport, InstrumentError> {
    let valid = [
        spec.log_moneyness_k,
        spec.near_expiry_years,
        spec.far_expiry_years,
        spec.near_atm_total_variance_theta,
        spec.far_atm_total_variance_theta,
        spec.correlation_rho,
        spec.curvature_eta,
        spec.power_law_gamma,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (-1.5..=1.5).contains(&spec.log_moneyness_k)
        && (0.02..=10.0).contains(&spec.near_expiry_years)
        && spec.near_expiry_years < spec.far_expiry_years
        && spec.far_expiry_years <= 10.0
        && (0.0005..=2.5).contains(&spec.near_atm_total_variance_theta)
        && spec.near_atm_total_variance_theta <= spec.far_atm_total_variance_theta
        && spec.far_atm_total_variance_theta <= 2.5
        && (-0.99..=0.99).contains(&spec.correlation_rho)
        && spec.correlation_rho > -0.99
        && spec.correlation_rho < 0.99
        && (0.05..=5.0).contains(&spec.curvature_eta)
        && spec.power_law_gamma > 0.0
        && spec.power_law_gamma <= 0.50;
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Gatheral-Jacquier SSVI surface input is invalid".into(),
        ));
    }

    let phi_fn = |theta: f64| -> f64 {
        spec.curvature_eta
            / (theta.powf(spec.power_law_gamma) * (1.0 + theta).powf(1.0 - spec.power_law_gamma))
    };
    let w_fn = |k: f64, theta: f64, phi: f64| -> f64 {
        0.5 * theta
            * (1.0
                + spec.correlation_rho * phi * k
                + ((phi * k + spec.correlation_rho).powi(2) + (1.0 - spec.correlation_rho.powi(2)))
                    .sqrt())
    };
    let near_phi_curvature = phi_fn(spec.near_atm_total_variance_theta);
    let far_phi_curvature = phi_fn(spec.far_atm_total_variance_theta);
    let near_total_implied_variance = w_fn(
        spec.log_moneyness_k,
        spec.near_atm_total_variance_theta,
        near_phi_curvature,
    );
    let far_total_implied_variance = w_fn(
        spec.log_moneyness_k,
        spec.far_atm_total_variance_theta,
        far_phi_curvature,
    );
    let near_implied_volatility = (near_total_implied_variance / spec.near_expiry_years).sqrt();
    let far_implied_volatility = (far_total_implied_variance / spec.far_expiry_years).sqrt();
    let near_atm_implied_vol_skew = 0.5
        * spec.correlation_rho
        * near_phi_curvature
        * (spec.near_atm_total_variance_theta / spec.near_expiry_years).sqrt();
    let near_butterfly_condition_lhs_1 = spec.near_atm_total_variance_theta
        * near_phi_curvature
        * (1.0 + spec.correlation_rho.abs());
    let near_butterfly_condition_lhs_2 = spec.near_atm_total_variance_theta
        * near_phi_curvature.powi(2)
        * (1.0 + spec.correlation_rho.abs());
    let far_butterfly_condition_lhs_1 =
        spec.far_atm_total_variance_theta * far_phi_curvature * (1.0 + spec.correlation_rho.abs());
    let far_butterfly_condition_lhs_2 = spec.far_atm_total_variance_theta
        * far_phi_curvature.powi(2)
        * (1.0 + spec.correlation_rho.abs());
    let is_butterfly_and_calendar_arbitrage_free = near_butterfly_condition_lhs_1 < 4.0
        && near_butterfly_condition_lhs_2 <= 4.0
        && far_butterfly_condition_lhs_1 < 4.0
        && far_butterfly_condition_lhs_2 <= 4.0
        && far_total_implied_variance >= near_total_implied_variance;
    let report = GatheralJacquierSsviSurfaceReport {
        near_phi_curvature,
        far_phi_curvature,
        near_total_implied_variance,
        far_total_implied_variance,
        near_implied_volatility,
        far_implied_volatility,
        near_atm_implied_vol_skew,
        near_butterfly_condition_lhs_1,
        near_butterfly_condition_lhs_2,
        is_butterfly_and_calendar_arbitrage_free,
    };
    let numeric_fields = [
        report.near_phi_curvature,
        report.far_phi_curvature,
        report.near_total_implied_variance,
        report.far_total_implied_variance,
        report.near_implied_volatility,
        report.far_implied_volatility,
        report.near_atm_implied_vol_skew,
        report.near_butterfly_condition_lhs_1,
        report.near_butterfly_condition_lhs_2,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::InvalidRequest(
            "Gatheral-Jacquier SSVI surface result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MertonPoissonJumpDiffusionOptionSpec {
    pub is_call: bool,
    pub spot_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub diffusion_volatility: f64,
    pub jump_intensity_lambda: f64,
    pub log_jump_mean_mu_j: f64,
    pub log_jump_volatility_delta_j: f64,
    pub max_poisson_terms: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MertonPoissonJumpDiffusionOptionReport {
    pub expected_relative_jump_size_k: f64,
    pub risk_neutral_modified_intensity_lambda_prime: f64,
    pub no_jump_bsm_baseline_price: f64,
    pub merton_jump_diffusion_option_price: f64,
    pub jump_tail_value_contribution: f64,
    pub total_return_annualized_variance: f64,
    pub truncation_poisson_probability_mass_captured: f64,
}

pub fn evaluate_merton_poisson_jump_diffusion_option(
    spec: &MertonPoissonJumpDiffusionOptionSpec,
) -> Result<MertonPoissonJumpDiffusionOptionReport, InstrumentError> {
    let finite_domain = [
        spec.spot_price,
        spec.strike_price,
        spec.expiry_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.diffusion_volatility,
        spec.jump_intensity_lambda,
        spec.log_jump_mean_mu_j,
        spec.log_jump_volatility_delta_j,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (0.50..=100_000.0).contains(&spec.spot_price)
        && (0.50..=100_000.0).contains(&spec.strike_price)
        && (0.02..=10.0).contains(&spec.expiry_years)
        && (0.0..=0.30).contains(&spec.risk_free_rate)
        && (0.0..=0.30).contains(&spec.dividend_yield)
        && (0.02..=1.20).contains(&spec.diffusion_volatility)
        && (0.01..=10.0).contains(&spec.jump_intensity_lambda)
        && (-0.80..=0.80).contains(&spec.log_jump_mean_mu_j)
        && (0.01..=0.80).contains(&spec.log_jump_volatility_delta_j)
        && (10..=80).contains(&spec.max_poisson_terms);
    if !finite_domain {
        return Err(InstrumentError::InvalidRequest(
            "Merton Poisson jump-diffusion option input is invalid".into(),
        ));
    }

    let bsm_price = |r_eff: f64, sigma_eff: f64| -> f64 {
        let vt = sigma_eff * spec.expiry_years.sqrt();
        let d1 = ((spec.spot_price / spec.strike_price).ln()
            + (r_eff - spec.dividend_yield + 0.5 * sigma_eff.powi(2)) * spec.expiry_years)
            / vt;
        let d2 = d1 - vt;
        if spec.is_call {
            (spec.spot_price
                * (-spec.dividend_yield * spec.expiry_years).exp()
                * ql_math::norm_cdf(d1)
                - spec.strike_price * (-r_eff * spec.expiry_years).exp() * ql_math::norm_cdf(d2))
            .max(0.0)
        } else {
            (spec.strike_price * (-r_eff * spec.expiry_years).exp() * ql_math::norm_cdf(-d2)
                - spec.spot_price
                    * (-spec.dividend_yield * spec.expiry_years).exp()
                    * ql_math::norm_cdf(-d1))
            .max(0.0)
        }
    };

    let expected_relative_jump_size_k =
        (spec.log_jump_mean_mu_j + 0.5 * spec.log_jump_volatility_delta_j.powi(2)).exp() - 1.0;
    let risk_neutral_modified_intensity_lambda_prime =
        spec.jump_intensity_lambda * (1.0 + expected_relative_jump_size_k);
    let no_jump_bsm_baseline_price = bsm_price(spec.risk_free_rate, spec.diffusion_volatility);
    let mut merton_jump_diffusion_option_price = 0.0;
    let mut truncation_poisson_probability_mass_captured = 0.0;
    let mut weight_n = 0.0;
    for n in 0..=spec.max_poisson_terms {
        if n == 0 {
            weight_n = (-risk_neutral_modified_intensity_lambda_prime * spec.expiry_years).exp();
        } else {
            weight_n *=
                (risk_neutral_modified_intensity_lambda_prime * spec.expiry_years) / (n as f64);
        }
        let r_n = spec.risk_free_rate - spec.jump_intensity_lambda * expected_relative_jump_size_k
            + ((n as f64) * (1.0 + expected_relative_jump_size_k).ln()) / spec.expiry_years;
        let sigma_n = (spec.diffusion_volatility.powi(2)
            + ((n as f64) * spec.log_jump_volatility_delta_j.powi(2)) / spec.expiry_years)
            .sqrt();
        merton_jump_diffusion_option_price += weight_n * bsm_price(r_n, sigma_n);
        truncation_poisson_probability_mass_captured += weight_n;
    }
    let jump_tail_value_contribution =
        merton_jump_diffusion_option_price - no_jump_bsm_baseline_price;
    let total_return_annualized_variance = spec.diffusion_volatility.powi(2)
        + spec.jump_intensity_lambda
            * (spec.log_jump_mean_mu_j.powi(2) + spec.log_jump_volatility_delta_j.powi(2));
    let report = MertonPoissonJumpDiffusionOptionReport {
        expected_relative_jump_size_k,
        risk_neutral_modified_intensity_lambda_prime,
        no_jump_bsm_baseline_price,
        merton_jump_diffusion_option_price,
        jump_tail_value_contribution,
        total_return_annualized_variance,
        truncation_poisson_probability_mass_captured,
    };
    let numeric_fields = [
        report.expected_relative_jump_size_k,
        report.risk_neutral_modified_intensity_lambda_prime,
        report.no_jump_bsm_baseline_price,
        report.merton_jump_diffusion_option_price,
        report.jump_tail_value_contribution,
        report.total_return_annualized_variance,
        report.truncation_poisson_probability_mass_captured,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::InvalidRequest(
            "Merton Poisson jump-diffusion option result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BatesStochasticVolJumpOptionSpec {
    pub is_call: bool,
    pub spot_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub initial_variance_v0: f64,
    pub long_run_variance_theta: f64,
    pub mean_reversion_kappa: f64,
    pub vol_of_vol_xi: f64,
    pub correlation_rho: f64,
    pub jump_intensity_lambda: f64,
    pub log_jump_mean_mu_j: f64,
    pub log_jump_volatility_delta_j: f64,
    pub quadrature_steps: usize,
    pub integration_upper_bound: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BatesStochasticVolJumpOptionReport {
    pub expected_relative_jump_size_k: f64,
    pub pure_heston_option_price: f64,
    pub bates_svj_option_price: f64,
    pub jump_component_price_increment: f64,
    pub bates_char_fn_real_at_unit_freq: f64,
    pub bates_char_fn_imag_at_unit_freq: f64,
}

pub fn evaluate_bates_stochastic_vol_jump_diffusion_option(
    spec: &BatesStochasticVolJumpOptionSpec,
) -> Result<BatesStochasticVolJumpOptionReport, InstrumentError> {
    let finite_domain = [
        spec.spot_price,
        spec.strike_price,
        spec.expiry_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.initial_variance_v0,
        spec.long_run_variance_theta,
        spec.mean_reversion_kappa,
        spec.vol_of_vol_xi,
        spec.correlation_rho,
        spec.jump_intensity_lambda,
        spec.log_jump_mean_mu_j,
        spec.log_jump_volatility_delta_j,
        spec.integration_upper_bound,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (1.0..=100_000.0).contains(&spec.spot_price)
        && (1.0..=100_000.0).contains(&spec.strike_price)
        && (0.02..=10.0).contains(&spec.expiry_years)
        && (0.0..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && (0.0005..=1.0).contains(&spec.initial_variance_v0)
        && (0.0005..=1.0).contains(&spec.long_run_variance_theta)
        && (0.10..=15.0).contains(&spec.mean_reversion_kappa)
        && (0.02..=2.0).contains(&spec.vol_of_vol_xi)
        && (-0.95..=0.95).contains(&spec.correlation_rho)
        && (0.01..=5.0).contains(&spec.jump_intensity_lambda)
        && (-0.60..=0.60).contains(&spec.log_jump_mean_mu_j)
        && (0.01..=0.60).contains(&spec.log_jump_volatility_delta_j)
        && (32..=512).contains(&spec.quadrature_steps)
        && (20.0..=200.0).contains(&spec.integration_upper_bound);
    if !finite_domain {
        return Err(InstrumentError::InvalidRequest(
            "Bates stochastic-vol jump-diffusion option input is invalid".into(),
        ));
    }

    let expected_relative_jump_size_k =
        (spec.log_jump_mean_mu_j + 0.5 * spec.log_jump_volatility_delta_j.powi(2)).exp() - 1.0;
    let kappa = spec.mean_reversion_kappa;
    let theta = spec.long_run_variance_theta;
    let xi = spec.vol_of_vol_xi;
    let rho = spec.correlation_rho;
    let v0 = spec.initial_variance_v0;
    let t = spec.expiry_years;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let alpha = 1.5;
    let k_log = spec.strike_price.ln();
    let df_r = (-r * t).exp();
    let forward_intrinsic = spec.spot_price * (-q * t).exp() - spec.strike_price * df_r;

    // The existing Heston evaluator supplies the pure-SV baseline whenever
    // its broader historical input domain accepts the Bates request.  The
    // local fallback below keeps the Bates domain intentionally narrower in
    // some dimensions (for example, shorter expiries and 32-point rules)
    // without changing that public evaluator's validation contract.
    let heston_spec = CarrMadanHestonFourierOptionSpec {
        spot_price: spec.spot_price,
        strike_price: spec.strike_price,
        expiry_years: spec.expiry_years,
        risk_free_rate: spec.risk_free_rate,
        dividend_yield: spec.dividend_yield,
        initial_variance_v0: spec.initial_variance_v0,
        mean_reversion_kappa: spec.mean_reversion_kappa,
        long_run_variance_theta: spec.long_run_variance_theta,
        vol_of_vol_sigma: spec.vol_of_vol_xi,
        spot_vol_correlation_rho: spec.correlation_rho,
        damping_alpha: alpha,
        integration_upper_bound_u: spec.integration_upper_bound,
        quadrature_steps: spec.quadrature_steps,
    };
    let public_heston_report =
        evaluate_carr_madan_heston_stochastic_vol_fourier_option(&heston_spec).ok();

    let heston_char_fn = |z_re: f64, z_im: f64| -> (f64, f64) {
        let iz = (-z_im, z_re);
        let xi_complex = (kappa - rho * xi * iz.0, -rho * xi * iz.1);
        let z2_plus_iz = (z_re * z_re - z_im * z_im - z_im, 2.0 * z_re * z_im + z_re);
        let d_arg = (
            xi_complex.0 * xi_complex.0 - xi_complex.1 * xi_complex.1 + xi * xi * z2_plus_iz.0,
            2.0 * xi_complex.0 * xi_complex.1 + xi * xi * z2_plus_iz.1,
        );
        let d = carr_madan_c_sqrt(d_arg);
        let g = carr_madan_c_div(
            (xi_complex.0 - d.0, xi_complex.1 - d.1),
            (xi_complex.0 + d.0, xi_complex.1 + d.1),
        );
        let exp_neg_dt = carr_madan_c_exp((-d.0 * t, -d.1 * t));
        let g_exp = carr_madan_c_mul(g, exp_neg_dt);
        let ln_ratio = carr_madan_c_ln(carr_madan_c_div(
            (1.0 - g_exp.0, -g_exp.1),
            (1.0 - g.0, -g.1),
        ));
        let xi_minus_d = (xi_complex.0 - d.0, xi_complex.1 - d.1);
        let c_term_base = carr_madan_c_mul(((r - q) * t, 0.0), iz);
        let c_term_variation = (
            xi_minus_d.0 * t - 2.0 * ln_ratio.0,
            xi_minus_d.1 * t - 2.0 * ln_ratio.1,
        );
        let c_term = (
            c_term_base.0 + (kappa * theta / (xi * xi)) * c_term_variation.0,
            c_term_base.1 + (kappa * theta / (xi * xi)) * c_term_variation.1,
        );
        let d_term = carr_madan_c_mul(
            (v0 / (xi * xi), 0.0),
            carr_madan_c_mul(
                xi_minus_d,
                carr_madan_c_div(
                    (1.0 - exp_neg_dt.0, -exp_neg_dt.1),
                    (1.0 - g_exp.0, -g_exp.1),
                ),
            ),
        );
        let x0 = spec.spot_price.ln();
        let exponent = (
            c_term.0 + d_term.0 + x0 * iz.0,
            c_term.1 + d_term.1 + x0 * iz.1,
        );
        carr_madan_c_exp(exponent)
    };

    let bates_char_fn = |z_re: f64, z_im: f64, jump_lambda: f64| -> (f64, f64) {
        let heston_phi = heston_char_fn(z_re, z_im);
        let iz = (-z_im, z_re);
        let z_squared = (z_re * z_re - z_im * z_im, 2.0 * z_re * z_im);
        let jump_normal_exponent = (
            spec.log_jump_mean_mu_j * iz.0
                - 0.5 * spec.log_jump_volatility_delta_j.powi(2) * z_squared.0,
            spec.log_jump_mean_mu_j * iz.1
                - 0.5 * spec.log_jump_volatility_delta_j.powi(2) * z_squared.1,
        );
        let jump_normal_cf = carr_madan_c_exp(jump_normal_exponent);
        let compensated_jump_exponent = (
            jump_lambda * t * (jump_normal_cf.0 - 1.0 - expected_relative_jump_size_k * iz.0),
            jump_lambda * t * (jump_normal_cf.1 - expected_relative_jump_size_k * iz.1),
        );
        carr_madan_c_mul(heston_phi, carr_madan_c_exp(compensated_jump_exponent))
    };

    let call_price_for_lambda = |jump_lambda: f64| -> f64 {
        let du = spec.integration_upper_bound / spec.quadrature_steps as f64;
        let mut sum = 0.0_f64;
        for idx in 0..spec.quadrature_steps {
            let v = (idx as f64 + 0.5) * du;
            let phi = bates_char_fn(v, -(alpha + 1.0), jump_lambda);
            let denom = (alpha * alpha + alpha - v * v, (2.0 * alpha + 1.0) * v);
            let psi = carr_madan_c_div((df_r * phi.0, df_r * phi.1), denom);
            let phase = ((v * k_log).cos(), -(v * k_log).sin());
            let integrand_re = phase.0 * psi.0 - phase.1 * psi.1;
            sum += integrand_re * du;
        }
        (((-alpha * k_log).exp() / std::f64::consts::PI) * sum).max(forward_intrinsic.max(0.0))
    };

    let pure_heston_call_price = public_heston_report
        .map(|report| report.carr_madan_heston_call_price)
        .unwrap_or_else(|| call_price_for_lambda(0.0));
    let bates_call_price = call_price_for_lambda(spec.jump_intensity_lambda);
    let option_from_call = |call_price: f64| -> f64 {
        if spec.is_call {
            call_price
        } else {
            (call_price - forward_intrinsic).max(0.0)
        }
    };
    let pure_heston_option_price = option_from_call(pure_heston_call_price);
    let bates_svj_option_price = option_from_call(bates_call_price);
    let jump_component_price_increment = bates_svj_option_price - pure_heston_option_price;
    let bates_char_at_unit = bates_char_fn(1.0, 0.0, spec.jump_intensity_lambda);
    let report = BatesStochasticVolJumpOptionReport {
        expected_relative_jump_size_k,
        pure_heston_option_price,
        bates_svj_option_price,
        jump_component_price_increment,
        bates_char_fn_real_at_unit_freq: bates_char_at_unit.0,
        bates_char_fn_imag_at_unit_freq: bates_char_at_unit.1,
    };
    let numeric_fields = [
        report.expected_relative_jump_size_k,
        report.pure_heston_option_price,
        report.bates_svj_option_price,
        report.jump_component_price_increment,
        report.bates_char_fn_real_at_unit_freq,
        report.bates_char_fn_imag_at_unit_freq,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Bates stochastic-vol jump-diffusion option result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KirkTwoAssetSpreadOptionSpec {
    pub is_call: bool,
    pub spot_asset_1: f64,
    pub spot_asset_2: f64,
    pub strike_spread_k: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield_1: f64,
    pub dividend_yield_2: f64,
    pub volatility_1: f64,
    pub volatility_2: f64,
    pub correlation_rho: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KirkTwoAssetSpreadOptionReport {
    pub forward_asset_1: f64,
    pub forward_asset_2: f64,
    pub expected_forward_spread: f64,
    pub kirk_effective_volatility: f64,
    pub kirk_spread_option_price: f64,
    pub bachelier_normal_spread_option_benchmark: f64,
    pub correlation_sensitivity_cega: f64,
}

pub fn evaluate_kirk_two_asset_spread_option(
    spec: &KirkTwoAssetSpreadOptionSpec,
) -> Result<KirkTwoAssetSpreadOptionReport, InstrumentError> {
    let finite_domain = [
        spec.spot_asset_1,
        spec.spot_asset_2,
        spec.strike_spread_k,
        spec.expiry_years,
        spec.risk_free_rate,
        spec.dividend_yield_1,
        spec.dividend_yield_2,
        spec.volatility_1,
        spec.volatility_2,
        spec.correlation_rho,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (1.0..=100_000.0).contains(&spec.spot_asset_1)
        && (1.0..=100_000.0).contains(&spec.spot_asset_2)
        && (0.0..=50_000.0).contains(&spec.strike_spread_k)
        && (0.02..=10.0).contains(&spec.expiry_years)
        && (0.0..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.25).contains(&spec.dividend_yield_1)
        && (0.0..=0.25).contains(&spec.dividend_yield_2)
        && (0.02..=1.20).contains(&spec.volatility_1)
        && (0.02..=1.20).contains(&spec.volatility_2)
        && (-0.98..=0.98).contains(&spec.correlation_rho);
    if !finite_domain {
        return Err(InstrumentError::InvalidRequest(
            "Kirk two-asset spread option input is invalid".into(),
        ));
    }

    let t = spec.expiry_years;
    let df = (-spec.risk_free_rate * t).exp();
    let forward_asset_1 =
        spec.spot_asset_1 * ((spec.risk_free_rate - spec.dividend_yield_1) * t).exp();
    let forward_asset_2 =
        spec.spot_asset_2 * ((spec.risk_free_rate - spec.dividend_yield_2) * t).exp();
    let expected_forward_spread = forward_asset_1 - forward_asset_2;
    let kirk_price_for_rho = |rho_val: f64| -> (f64, f64) {
        let denom = forward_asset_2 + spec.strike_spread_k;
        let w = forward_asset_2 / denom;
        let sigma_k = (spec.volatility_1.powi(2)
            - 2.0 * rho_val * w * spec.volatility_1 * spec.volatility_2
            + (w * spec.volatility_2).powi(2))
        .max(1e-12)
        .sqrt();
        let vt = sigma_k * t.sqrt();
        let d1 = ((forward_asset_1 / denom).ln() + 0.5 * sigma_k.powi(2) * t) / vt;
        let d2 = d1 - vt;
        let price = if spec.is_call {
            df * (forward_asset_1 * ql_math::norm_cdf(d1) - denom * ql_math::norm_cdf(d2)).max(0.0)
        } else {
            df * (denom * ql_math::norm_cdf(-d2) - forward_asset_1 * ql_math::norm_cdf(-d1))
                .max(0.0)
        };
        (sigma_k, price)
    };
    let (kirk_effective_volatility, kirk_spread_option_price) =
        kirk_price_for_rho(spec.correlation_rho);
    let rho_plus = (spec.correlation_rho + 1e-4).min(0.995);
    let rho_minus = (spec.correlation_rho - 1e-4).max(-0.995);
    let correlation_sensitivity_cega =
        (kirk_price_for_rho(rho_plus).1 - kirk_price_for_rho(rho_minus).1) / (rho_plus - rho_minus);
    let sigma_norm = (forward_asset_1 * spec.volatility_1).powi(2)
        - 2.0
            * spec.correlation_rho
            * forward_asset_1
            * forward_asset_2
            * spec.volatility_1
            * spec.volatility_2
        + (forward_asset_2 * spec.volatility_2).powi(2);
    let sigma_norm = sigma_norm.max(1e-12).sqrt();
    let std_norm = sigma_norm * t.sqrt();
    let d_n = (expected_forward_spread - spec.strike_spread_k) / std_norm;
    let pdf_dn = (-0.5 * d_n.powi(2)).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let bachelier_normal_spread_option_benchmark = if spec.is_call {
        df * ((expected_forward_spread - spec.strike_spread_k) * ql_math::norm_cdf(d_n)
            + std_norm * pdf_dn)
    } else {
        df * ((spec.strike_spread_k - expected_forward_spread) * ql_math::norm_cdf(-d_n)
            + std_norm * pdf_dn)
    };

    let report = KirkTwoAssetSpreadOptionReport {
        forward_asset_1,
        forward_asset_2,
        expected_forward_spread,
        kirk_effective_volatility,
        kirk_spread_option_price,
        bachelier_normal_spread_option_benchmark,
        correlation_sensitivity_cega,
    };
    let numeric_fields = [
        report.forward_asset_1,
        report.forward_asset_2,
        report.expected_forward_spread,
        report.kirk_effective_volatility,
        report.kirk_spread_option_price,
        report.bachelier_normal_spread_option_benchmark,
        report.correlation_sensitivity_cega,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Kirk two-asset spread option result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BasketOptionMomentMatchedValuationSpec {
    pub is_call: bool,
    pub weights: [f64; 3],
    pub spot_prices: [f64; 3],
    pub dividend_yields: [f64; 3],
    pub volatilities: [f64; 3],
    pub corr_12: f64,
    pub corr_13: f64,
    pub corr_23: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BasketOptionMomentMatchedValuationReport {
    pub basket_forward_first_moment_m1: f64,
    pub basket_forward_second_moment_m2: f64,
    pub levy_effective_basket_volatility: f64,
    pub levy_moment_matched_option_price: f64,
    pub gentle_geometric_lower_bound_price: f64,
    pub moment_matching_over_geometric_spread: f64,
}

pub fn evaluate_basket_option_levy_moment_matching_and_lower_bound(
    spec: &BasketOptionMomentMatchedValuationSpec,
) -> Result<BasketOptionMomentMatchedValuationReport, InstrumentError> {
    let finite_fields = [
        spec.weights[0],
        spec.weights[1],
        spec.weights[2],
        spec.spot_prices[0],
        spec.spot_prices[1],
        spec.spot_prices[2],
        spec.dividend_yields[0],
        spec.dividend_yields[1],
        spec.dividend_yields[2],
        spec.volatilities[0],
        spec.volatilities[1],
        spec.volatilities[2],
        spec.corr_12,
        spec.corr_13,
        spec.corr_23,
        spec.strike_price,
        spec.expiry_years,
        spec.risk_free_rate,
    ];
    let determinant = 1.0 - spec.corr_12.powi(2) - spec.corr_13.powi(2) - spec.corr_23.powi(2)
        + 2.0 * spec.corr_12 * spec.corr_13 * spec.corr_23;
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && spec
            .weights
            .iter()
            .all(|weight| (0.05..=0.90).contains(weight))
        && (spec.weights.iter().sum::<f64>() - 1.0).abs() <= 1e-6
        && spec
            .spot_prices
            .iter()
            .all(|spot| (1.0..=100_000.0).contains(spot))
        && spec
            .dividend_yields
            .iter()
            .all(|yield_rate| (0.0..=0.25).contains(yield_rate))
        && spec
            .volatilities
            .iter()
            .all(|volatility| (0.02..=1.20).contains(volatility))
        && (-0.45..=0.98).contains(&spec.corr_12)
        && (-0.45..=0.98).contains(&spec.corr_13)
        && (-0.45..=0.98).contains(&spec.corr_23)
        && determinant > 1e-4
        && (1.0..=100_000.0).contains(&spec.strike_price)
        && (0.02..=10.0).contains(&spec.expiry_years)
        && (0.0..=0.25).contains(&spec.risk_free_rate);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Basket option moment-matched valuation input is invalid".into(),
        ));
    }

    let t = spec.expiry_years;
    let df = (-spec.risk_free_rate * t).exp();
    let forwards = [
        spec.spot_prices[0] * ((spec.risk_free_rate - spec.dividend_yields[0]) * t).exp(),
        spec.spot_prices[1] * ((spec.risk_free_rate - spec.dividend_yields[1]) * t).exp(),
        spec.spot_prices[2] * ((spec.risk_free_rate - spec.dividend_yields[2]) * t).exp(),
    ];
    let basket_forward_first_moment_m1 = (0..3)
        .map(|index| spec.weights[index] * forwards[index])
        .sum::<f64>();
    let corr_mat = [
        [1.0, spec.corr_12, spec.corr_13],
        [spec.corr_12, 1.0, spec.corr_23],
        [spec.corr_13, spec.corr_23, 1.0],
    ];
    let mut basket_forward_second_moment_m2 = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            basket_forward_second_moment_m2 += spec.weights[i]
                * spec.weights[j]
                * forwards[i]
                * forwards[j]
                * (corr_mat[i][j] * spec.volatilities[i] * spec.volatilities[j] * t).exp();
        }
    }
    let levy_effective_basket_volatility = (f64::max(
        basket_forward_second_moment_m2 / basket_forward_first_moment_m1.powi(2),
        1.0 + 1e-12,
    )
    .ln()
        / t)
        .sqrt();
    let levy_moment_matched_option_price = ql_vol::black76_price(
        basket_forward_first_moment_m1,
        spec.strike_price,
        levy_effective_basket_volatility,
        t,
        df,
        spec.is_call,
    );

    let normalized_forward_weights = [
        (spec.weights[0] * forwards[0]) / basket_forward_first_moment_m1,
        (spec.weights[1] * forwards[1]) / basket_forward_first_moment_m1,
        (spec.weights[2] * forwards[2]) / basket_forward_first_moment_m1,
    ];
    let mut geometric_variance = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            geometric_variance += normalized_forward_weights[i]
                * normalized_forward_weights[j]
                * corr_mat[i][j]
                * spec.volatilities[i]
                * spec.volatilities[j];
        }
    }
    let geometric_variance = geometric_variance.max(1e-12);
    let geometric_volatility = geometric_variance.sqrt();
    let weighted_individual_variance = (0..3)
        .map(|index| normalized_forward_weights[index] * spec.volatilities[index].powi(2))
        .sum::<f64>();
    let geometric_forward = basket_forward_first_moment_m1
        * (-0.5 * (weighted_individual_variance - geometric_variance) * t).exp();
    let effective_shifted_strike =
        spec.strike_price - (basket_forward_first_moment_m1 - geometric_forward);
    let gentle_geometric_lower_bound_price = ql_vol::black76_price(
        geometric_forward,
        effective_shifted_strike.max(1e-6),
        geometric_volatility,
        t,
        df,
        spec.is_call,
    );
    let moment_matching_over_geometric_spread =
        levy_moment_matched_option_price - gentle_geometric_lower_bound_price;
    let report = BasketOptionMomentMatchedValuationReport {
        basket_forward_first_moment_m1,
        basket_forward_second_moment_m2,
        levy_effective_basket_volatility,
        levy_moment_matched_option_price,
        gentle_geometric_lower_bound_price,
        moment_matching_over_geometric_spread,
    };
    let numeric_fields = [
        report.basket_forward_first_moment_m1,
        report.basket_forward_second_moment_m2,
        report.levy_effective_basket_volatility,
        report.levy_moment_matched_option_price,
        report.gentle_geometric_lower_bound_price,
        report.moment_matching_over_geometric_spread,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Basket option moment-matched valuation result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KouDoubleExponentialJumpOptionSpec {
    pub is_call: bool,
    pub spot_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub diffusion_volatility: f64,
    pub jump_intensity_lambda: f64,
    pub upward_jump_probability_p: f64,
    pub upward_jump_rate_eta1: f64,
    pub downward_jump_rate_eta2: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KouDoubleExponentialJumpOptionReport {
    pub mean_relative_jump_size_zeta: f64,
    pub risk_neutral_drift_rate: f64,
    pub total_return_variance: f64,
    pub log_return_skewness: f64,
    pub log_return_excess_kurtosis: f64,
    pub kou_option_price: f64,
    pub pure_diffusion_bsm_price: f64,
    pub jump_tail_value_adjustment: f64,
}

pub fn evaluate_kou_double_exponential_jump_diffusion_option(
    spec: &KouDoubleExponentialJumpOptionSpec,
) -> Result<KouDoubleExponentialJumpOptionReport, InstrumentError> {
    let finite_fields = [
        spec.spot_price,
        spec.strike_price,
        spec.expiry_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.diffusion_volatility,
        spec.jump_intensity_lambda,
        spec.upward_jump_probability_p,
        spec.upward_jump_rate_eta1,
        spec.downward_jump_rate_eta2,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && (1.0..=100_000.0).contains(&spec.spot_price)
        && (1.0..=100_000.0).contains(&spec.strike_price)
        && (0.02..=10.0).contains(&spec.expiry_years)
        && (0.0..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && (0.02..=1.20).contains(&spec.diffusion_volatility)
        && (0.0..=10.0).contains(&spec.jump_intensity_lambda)
        && (0.0..=1.0).contains(&spec.upward_jump_probability_p)
        && (2.0..=100.0).contains(&spec.upward_jump_rate_eta1)
        && (1.0..=100.0).contains(&spec.downward_jump_rate_eta2);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Kou double-exponential jump option input is invalid".into(),
        ));
    }

    let p = spec.upward_jump_probability_p;
    let q = 1.0 - p;
    let eta1 = spec.upward_jump_rate_eta1;
    let eta2 = spec.downward_jump_rate_eta2;
    let lambda = spec.jump_intensity_lambda;
    let sigma = spec.diffusion_volatility;
    let t = spec.expiry_years;
    let r = spec.risk_free_rate;
    let d = spec.dividend_yield;
    let mean_relative_jump_size_zeta = (p * eta1) / (eta1 - 1.0) + (q * eta2) / (eta2 + 1.0) - 1.0;
    let risk_neutral_drift_rate =
        r - d - 0.5 * sigma * sigma - lambda * mean_relative_jump_size_zeta;

    let c2 = (sigma * sigma + 2.0 * lambda * (p / (eta1 * eta1) + q / (eta2 * eta2))) * t;
    let c3 = 6.0 * lambda * (p / eta1.powi(3) - q / eta2.powi(3)) * t;
    let c4 = 24.0 * lambda * (p / eta1.powi(4) + q / eta2.powi(4)) * t;
    let total_return_variance = c2;
    let log_return_skewness = c3 / c2.powf(1.5);
    let log_return_excess_kurtosis = c4 / (c2 * c2);

    let phi_real_imag = |u: f64| {
        let u_squared = u * u;
        let real_exponent = -0.5 * sigma * sigma * u_squared * t
            + lambda
                * t
                * (p * eta1 * eta1 / (eta1 * eta1 + u_squared)
                    + q * eta2 * eta2 / (eta2 * eta2 + u_squared)
                    - 1.0);
        let imaginary_exponent = u * risk_neutral_drift_rate * t
            + lambda
                * t
                * u
                * (p * eta1 / (eta1 * eta1 + u_squared) - q * eta2 / (eta2 * eta2 + u_squared));
        (
            real_exponent.exp() * imaginary_exponent.cos(),
            real_exponent.exp() * imaginary_exponent.sin(),
        )
    };
    let psi_one_real_imag = |u: f64| {
        let u_squared = u * u;
        let eta1_shifted = eta1 - 1.0;
        let eta2_shifted = eta2 + 1.0;
        let real_exponent = (risk_neutral_drift_rate + 0.5 * sigma * sigma * (1.0 - u_squared)) * t
            + lambda
                * t
                * (p * eta1 * eta1_shifted / (eta1_shifted * eta1_shifted + u_squared)
                    + q * eta2 * eta2_shifted / (eta2_shifted * eta2_shifted + u_squared)
                    - 1.0)
            - (r - d) * t;
        let imaginary_exponent = u * (risk_neutral_drift_rate + sigma * sigma) * t
            + lambda
                * t
                * u
                * (p * eta1 / (eta1_shifted * eta1_shifted + u_squared)
                    - q * eta2 / (eta2_shifted * eta2_shifted + u_squared));
        (
            real_exponent.exp() * imaginary_exponent.cos(),
            real_exponent.exp() * imaginary_exponent.sin(),
        )
    };

    let log_moneyness = (spec.strike_price / spec.spot_price).ln();
    let forward_price = spec.spot_price * ((r - d) * t).exp();
    let discount_factor = (-r * t).exp();
    let integration_upper_bound = (8.0 / (sigma * t.sqrt())).clamp(160.0, 2400.0);
    let node_count_usize = ((integration_upper_bound * (3.0 + 1.5 * log_moneyness.abs())).ceil()
        as usize)
        .clamp(512, 2048);
    let step = integration_upper_bound / (node_count_usize as f64);
    let mut p_one_integral = 0.0;
    let mut p_two_integral = 0.0;
    for node in 0..node_count_usize {
        let u = (node as f64 + 0.5) * step;
        let phase_cos = (u * log_moneyness).cos();
        let phase_sin = (u * log_moneyness).sin();
        let (phi_one_real, phi_one_imag) = psi_one_real_imag(u);
        let (phi_two_real, phi_two_imag) = phi_real_imag(u);
        let rotated_one_imag = phi_one_imag * phase_cos - phi_one_real * phase_sin;
        let rotated_two_imag = phi_two_imag * phase_cos - phi_two_real * phase_sin;
        p_one_integral += rotated_one_imag / u;
        p_two_integral += rotated_two_imag / u;
    }
    let p_one = (0.5 + p_one_integral * step / std::f64::consts::PI).clamp(0.0, 1.0);
    let p_two = (0.5 + p_two_integral * step / std::f64::consts::PI).clamp(0.0, 1.0);
    let call_price =
        (discount_factor * (forward_price * p_one - spec.strike_price * p_two)).max(0.0);
    let put_price = (call_price - discount_factor * (forward_price - spec.strike_price)).max(0.0);
    let pure_diffusion_bsm_price = ql_vol::black76_price(
        forward_price,
        spec.strike_price,
        sigma,
        t,
        discount_factor,
        spec.is_call,
    );
    let kou_option_price = if spec.is_call { call_price } else { put_price };
    let jump_tail_value_adjustment = kou_option_price - pure_diffusion_bsm_price;
    let report = KouDoubleExponentialJumpOptionReport {
        mean_relative_jump_size_zeta,
        risk_neutral_drift_rate,
        total_return_variance,
        log_return_skewness,
        log_return_excess_kurtosis,
        kou_option_price,
        pure_diffusion_bsm_price,
        jump_tail_value_adjustment,
    };
    let numeric_fields = [
        report.mean_relative_jump_size_zeta,
        report.risk_neutral_drift_rate,
        report.total_return_variance,
        report.log_return_skewness,
        report.log_return_excess_kurtosis,
        report.kou_option_price,
        report.pure_diffusion_bsm_price,
        report.jump_tail_value_adjustment,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Kou double-exponential jump option result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FangOosterleeCosOptionPricingSpec {
    pub is_call: bool,
    pub spot_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
    pub truncation_cumulant_multiple_l: f64,
    pub cosine_series_terms_n: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FangOosterleeCosOptionPricingReport {
    pub truncation_lower_bound_a: f64,
    pub truncation_upper_bound_b: f64,
    pub cos_series_option_price: f64,
    pub exact_black_scholes_price: f64,
    pub absolute_pricing_error: f64,
    pub put_call_parity_residual: f64,
}

pub fn evaluate_fang_oosterlee_cos_fourier_cosine_option(
    spec: &FangOosterleeCosOptionPricingSpec,
) -> Result<FangOosterleeCosOptionPricingReport, InstrumentError> {
    let finite_fields = [
        spec.spot_price,
        spec.strike_price,
        spec.expiry_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.volatility,
        spec.truncation_cumulant_multiple_l,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && (1.0..=100_000.0).contains(&spec.spot_price)
        && (1.0..=100_000.0).contains(&spec.strike_price)
        && (0.02..=10.0).contains(&spec.expiry_years)
        && (0.0..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && (0.02..=1.20).contains(&spec.volatility)
        && (6.0..=16.0).contains(&spec.truncation_cumulant_multiple_l)
        && (16..=512).contains(&spec.cosine_series_terms_n);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Fang-Oosterlee COS option pricing input is invalid".into(),
        ));
    }

    let x = (spec.spot_price / spec.strike_price).ln();
    let t = spec.expiry_years;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let sigma = spec.volatility;
    let k = spec.strike_price;
    let df = (-r * t).exp();
    let c1 = x + (r - q - 0.5 * sigma * sigma) * t;
    let c2 = sigma * sigma * t;
    let truncation_lower_bound_a = c1 - spec.truncation_cumulant_multiple_l * c2.sqrt();
    let truncation_upper_bound_b = c1 + spec.truncation_cumulant_multiple_l * c2.sqrt();
    let a = truncation_lower_bound_a.min(-0.5);
    let b = truncation_upper_bound_b.max(0.5);
    let width = b - a;

    let chi = |index: usize, c: f64, d: f64| -> f64 {
        let omega = index as f64 * std::f64::consts::PI / width;
        let omega_squared = omega * omega;
        ((omega * (d - a)).cos() * d.exp() - (omega * (c - a)).cos() * c.exp()
            + omega * (omega * (d - a)).sin() * d.exp()
            - omega * (omega * (c - a)).sin() * c.exp())
            / (1.0 + omega_squared)
    };
    let psi = |index: usize, c: f64, d: f64| -> f64 {
        let omega = index as f64 * std::f64::consts::PI / width;
        if index == 0 {
            d - c
        } else {
            ((omega * (d - a)).sin() - (omega * (c - a)).sin()) / omega
        }
    };

    let mut call_sum = 0.0;
    let mut put_sum = 0.0;
    for index in 0..spec.cosine_series_terms_n {
        let omega = index as f64 * std::f64::consts::PI / width;
        let f_k = (-0.5 * sigma * sigma * omega * omega * t).exp() * (omega * (c1 - a)).cos();
        let weight = if index == 0 { 0.5 } else { 1.0 };
        let v_k_call = 2.0 / width * k * (chi(index, 0.0, b) - psi(index, 0.0, b));
        let v_k_put = 2.0 / width * k * (-chi(index, a, 0.0) + psi(index, a, 0.0));
        call_sum += weight * f_k * v_k_call;
        put_sum += weight * f_k * v_k_put;
    }
    let cos_call = (df * call_sum).max(0.0);
    let cos_put = (df * put_sum).max(0.0);
    let cos_series_option_price = if spec.is_call { cos_call } else { cos_put };
    let forward_price = spec.spot_price * ((r - q) * t).exp();
    let exact_black_scholes_price =
        ql_vol::black76_price(forward_price, k, sigma, t, df, spec.is_call);
    let absolute_pricing_error = (cos_series_option_price - exact_black_scholes_price).abs();
    let put_call_parity_residual = ((cos_call - cos_put) - df * (forward_price - k)).abs();
    let report = FangOosterleeCosOptionPricingReport {
        truncation_lower_bound_a: a,
        truncation_upper_bound_b: b,
        cos_series_option_price,
        exact_black_scholes_price,
        absolute_pricing_error,
        put_call_parity_residual,
    };
    let numeric_fields = [
        report.truncation_lower_bound_a,
        report.truncation_upper_bound_b,
        report.cos_series_option_price,
        report.exact_black_scholes_price,
        report.absolute_pricing_error,
        report.put_call_parity_residual,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Fang-Oosterlee COS option pricing result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for one Andersen (2008) quadratic-exponential variance step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AndersenQuadraticExponentialStepSpec {
    pub current_variance_v: f64,
    pub mean_reversion_kappa: f64,
    pub long_run_variance_theta: f64,
    pub vol_of_vol_xi: f64,
    pub step_years_dt: f64,
    pub critical_psi_threshold: f64,
    pub standard_normal_draw_z_v: f64,
    pub spot_variance_correlation_rho: f64,
}

/// Moment-matched variance transition and martingale-corrected drift for one
/// quadratic-exponential Heston step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AndersenQuadraticExponentialStepReport {
    pub conditional_mean_m: f64,
    pub conditional_variance_s2: f64,
    pub relative_dispersion_psi: f64,
    pub uses_quadratic_gaussian_branch: bool,
    pub next_variance_v_dt: f64,
    pub martingale_corrected_drift_k0_star: f64,
}

/// Evaluate the Andersen (2008) QE moment-matched stochastic-variance step.
pub fn evaluate_andersen_qe_stochastic_variance_step(
    spec: &AndersenQuadraticExponentialStepSpec,
) -> Result<AndersenQuadraticExponentialStepReport, InstrumentError> {
    let finite_fields = [
        spec.current_variance_v,
        spec.mean_reversion_kappa,
        spec.long_run_variance_theta,
        spec.vol_of_vol_xi,
        spec.step_years_dt,
        spec.critical_psi_threshold,
        spec.standard_normal_draw_z_v,
        spec.spot_variance_correlation_rho,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && (0.0001..=2.0).contains(&spec.current_variance_v)
        && (0.05..=10.0).contains(&spec.mean_reversion_kappa)
        && (0.0004..=2.0).contains(&spec.long_run_variance_theta)
        && (0.01..=3.0).contains(&spec.vol_of_vol_xi)
        && (0.001..=1.0).contains(&spec.step_years_dt)
        && (1.0..=2.0).contains(&spec.critical_psi_threshold)
        && (-5.0..=5.0).contains(&spec.standard_normal_draw_z_v)
        && (-0.98..=0.98).contains(&spec.spot_variance_correlation_rho);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Andersen QE stochastic-variance input is invalid".into(),
        ));
    }

    let v = spec.current_variance_v;
    let kappa = spec.mean_reversion_kappa;
    let theta = spec.long_run_variance_theta;
    let xi = spec.vol_of_vol_xi;
    let dt = spec.step_years_dt;
    let rho = spec.spot_variance_correlation_rho;
    let e_kappa = (-kappa * dt).exp();
    let one_minus_e_kappa = -(-kappa * dt).exp_m1();
    let conditional_mean_m = theta + (v - theta) * e_kappa;
    let conditional_variance_s2 = v * xi * xi * e_kappa / kappa * one_minus_e_kappa
        + theta * xi * xi / (2.0 * kappa) * one_minus_e_kappa.powi(2);
    let relative_dispersion_psi =
        conditional_variance_s2 / (conditional_mean_m * conditional_mean_m);
    let uses_quadratic_gaussian_branch = relative_dispersion_psi <= spec.critical_psi_threshold;

    // With gamma_1 = gamma_2 = 0.5, these are the exact coefficients used by
    // Andersen's martingale correction.  The safety caps keep the logarithm
    // and denominators away from their moment bounds for adversarial inputs.
    let k1 = 0.5 * dt * (kappa * rho / xi - 0.5) - rho / xi;
    let k2 = 0.5 * dt * (kappa * rho / xi - 0.5) + rho / xi;
    let drift_variance_term = k1 + 0.5 * dt * (1.0 - rho * rho);

    let (next_variance_v_dt, martingale_corrected_drift_k0_star) = if uses_quadratic_gaussian_branch
    {
        let inv_psi = 1.0 / relative_dispersion_psi;
        let b2 = 2.0 * inv_psi - 1.0 + (2.0 * inv_psi * (2.0 * inv_psi - 1.0)).sqrt();
        let a = conditional_mean_m / (1.0 + b2);
        let b = b2.sqrt();
        let next_variance = a * (b + spec.standard_normal_draw_z_v).powi(2);
        let a_safe = if k2 > 1e-12 { a.min(0.45 / k2) } else { a };
        let denominator = 1.0 - 2.0 * k2 * a_safe;
        let drift =
            -(k2 * b2 * a_safe) / denominator + 0.5 * denominator.ln() - drift_variance_term * v;
        (next_variance, drift)
    } else {
        let p_atom = (relative_dispersion_psi - 1.0) / (relative_dispersion_psi + 1.0);
        let beta = (1.0 - p_atom) / conditional_mean_m;
        let u = ql_math::norm_cdf(spec.standard_normal_draw_z_v).clamp(1e-12, 1.0 - 1e-12);
        let next_variance = if u <= p_atom {
            0.0
        } else {
            ((1.0 - p_atom) / (1.0 - u)).ln() / beta
        };
        let beta_safe = if k2 > 0.0 {
            beta.max(2.0 * k2 + 1e-6)
        } else {
            beta
        };
        let log_argument = p_atom + (beta_safe * (1.0 - p_atom)) / (beta_safe - k2);
        let drift = -log_argument.ln() - drift_variance_term * v;
        (next_variance, drift)
    };

    let report = AndersenQuadraticExponentialStepReport {
        conditional_mean_m,
        conditional_variance_s2,
        relative_dispersion_psi,
        uses_quadratic_gaussian_branch,
        next_variance_v_dt,
        martingale_corrected_drift_k0_star,
    };
    let numeric_fields = [
        report.conditional_mean_m,
        report.conditional_variance_s2,
        report.relative_dispersion_psi,
        report.next_variance_v_dt,
        report.martingale_corrected_drift_k0_star,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Andersen QE stochastic-variance result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VarianceGammaLevyOptionSpec {
    pub is_call: bool,
    pub spot_price: f64,
    pub strike_price: f64,
    pub expiry_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub vg_volatility_sigma: f64,
    pub vg_skew_drift_theta: f64,
    pub vg_kurtosis_rate_nu: f64,
    pub cosine_series_terms_n: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VarianceGammaLevyOptionReport {
    pub martingale_convexity_correction_omega: f64,
    pub log_return_variance: f64,
    pub log_return_skewness: f64,
    pub log_return_excess_kurtosis: f64,
    pub vg_cos_option_price: f64,
    pub opposite_parity_option_price: f64,
    pub put_call_parity_residual: f64,
}

/// Price a European option under the pure-jump Variance-Gamma process with
/// the Fang--Oosterlee Fourier-cosine expansion.
pub fn evaluate_variance_gamma_levy_cos_option(
    spec: &VarianceGammaLevyOptionSpec,
) -> Result<VarianceGammaLevyOptionReport, InstrumentError> {
    let finite_fields = [
        spec.spot_price,
        spec.strike_price,
        spec.expiry_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.vg_volatility_sigma,
        spec.vg_skew_drift_theta,
        spec.vg_kurtosis_rate_nu,
    ];
    let sigma = spec.vg_volatility_sigma;
    let theta = spec.vg_skew_drift_theta;
    let nu = spec.vg_kurtosis_rate_nu;
    let martingale_argument = 1.0 - theta * nu - 0.5 * sigma * sigma * nu;
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && (1.0..=100_000.0).contains(&spec.spot_price)
        && (1.0..=100_000.0).contains(&spec.strike_price)
        && (0.05..=10.0).contains(&spec.expiry_years)
        && (0.0..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && (0.05..=1.00).contains(&sigma)
        && (-0.60..=0.60).contains(&theta)
        && (0.01..=1.50).contains(&nu)
        && (32..=512).contains(&spec.cosine_series_terms_n)
        && martingale_argument.is_finite()
        && martingale_argument > 0.05;
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Variance-Gamma COS option input is invalid".into(),
        ));
    }

    let t = spec.expiry_years;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let x0 = (spec.spot_price / spec.strike_price).ln();
    let omega = martingale_argument.ln() / nu;
    let c1 = x0 + (r - q + omega + theta) * t;
    let c2 = (sigma * sigma + nu * theta * theta) * t;
    let c3 = (2.0 * theta.powi(3) * nu * nu + 3.0 * sigma * sigma * theta * nu) * t;
    let c4 = (3.0 * sigma.powi(4) * nu
        + 12.0 * sigma * sigma * theta * theta * nu * nu
        + 6.0 * theta.powi(4) * nu.powi(3))
        * t;
    let log_return_skewness = c3 / c2.powf(1.5);
    let log_return_excess_kurtosis = c4 / (c2 * c2);

    let spread = 12.0 * (c2 + c4.sqrt()).sqrt();
    let a = (c1 - spread).min(-0.8);
    let b = (c1 + spread).max(0.8);
    let width = b - a;
    let strike = spec.strike_price;
    let chi = |index: usize, c: f64, d: f64| -> f64 {
        let u = index as f64 * std::f64::consts::PI / width;
        let u2 = u * u;
        ((u * (d - a)).cos() * d.exp() - (u * (c - a)).cos() * c.exp()
            + u * (u * (d - a)).sin() * d.exp()
            - u * (u * (c - a)).sin() * c.exp())
            / (1.0 + u2)
    };
    let psi = |index: usize, c: f64, d: f64| -> f64 {
        let u = index as f64 * std::f64::consts::PI / width;
        if index == 0 {
            d - c
        } else {
            ((u * (d - a)).sin() - (u * (c - a)).sin()) / u
        }
    };

    let mut call_sum = 0.0;
    let mut put_sum = 0.0;
    for index in 0..spec.cosine_series_terms_n {
        let u = index as f64 * std::f64::consts::PI / width;
        let alpha_u = 1.0 + 0.5 * sigma * sigma * nu * u * u;
        let beta_u = -u * theta * nu;
        let radius = (alpha_u * alpha_u + beta_u * beta_u).sqrt();
        let phase = u * (x0 + (r - q + omega) * t - a) - (t / nu) * beta_u.atan2(alpha_u);
        let f_k = radius.powf(-t / nu) * phase.cos();
        let weight = if index == 0 { 0.5 } else { 1.0 };
        let v_k_put = 2.0 / width * strike * (-chi(index, a, 0.0) + psi(index, a, 0.0));
        put_sum += weight * f_k * v_k_put;
        if b <= 8.0 {
            let v_k_call = 2.0 / width * strike * (chi(index, 0.0, b) - psi(index, 0.0, b));
            call_sum += weight * f_k * v_k_call;
        }
    }
    let df = (-r * t).exp();
    let vg_put = (df * put_sum).max(0.0);
    let forward_price = spec.spot_price * ((r - q) * t).exp();
    let vg_call = if b > 8.0 {
        (vg_put + df * (forward_price - strike)).max(0.0)
    } else {
        (df * call_sum).max(0.0)
    };
    let parity_residual = ((vg_call - vg_put) - df * (forward_price - strike)).abs();
    let (vg_cos_option_price, opposite_parity_option_price) = if spec.is_call {
        (vg_call, vg_put)
    } else {
        (vg_put, vg_call)
    };
    let report = VarianceGammaLevyOptionReport {
        martingale_convexity_correction_omega: omega,
        log_return_variance: c2,
        log_return_skewness,
        log_return_excess_kurtosis,
        vg_cos_option_price,
        opposite_parity_option_price,
        put_call_parity_residual: parity_residual,
    };
    let numeric_fields = [
        report.martingale_convexity_correction_omega,
        report.log_return_variance,
        report.log_return_skewness,
        report.log_return_excess_kurtosis,
        report.vg_cos_option_price,
        report.opposite_parity_option_price,
        report.put_call_parity_residual,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Variance-Gamma COS option result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Raw SVI slice inputs and the log-moneyness point at which diagnostics are
/// evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GatheralJacquierSviSliceSpec {
    pub raw_a: f64,
    pub raw_b: f64,
    pub raw_rho: f64,
    pub raw_m: f64,
    pub raw_sigma: f64,
    pub maturity_years_t: f64,
    pub evaluation_log_moneyness_k: f64,
}

/// Raw-SVI derivatives, butterfly density, Lee wing checks, and SVI-JW
/// coordinates for one maturity slice.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GatheralJacquierSviSliceReport {
    pub total_variance_w_k: f64,
    pub implied_volatility_k: f64,
    pub first_derivative_w_prime_k: f64,
    pub second_derivative_w_double_prime_k: f64,
    pub durrleman_butterfly_function_g_k: f64,
    pub minimum_total_variance_w_min: f64,
    pub roger_lee_right_wing_slope: f64,
    pub roger_lee_left_wing_slope: f64,
    pub is_slice_butterfly_and_lee_valid_at_k: bool,
    pub jw_atm_variance_v_t: f64,
    pub jw_atm_skew_psi_t: f64,
    pub jw_put_wing_slope_p_t: f64,
    pub jw_call_wing_slope_c_t: f64,
    pub jw_minimum_variance_v_tilde_t: f64,
}

/// Evaluate the raw SVI slice, Durrleman density condition, and exact SVI-JW
/// transformation.
pub fn evaluate_gatheral_jacquier_svi_slice_and_jw(
    spec: &GatheralJacquierSviSliceSpec,
) -> Result<GatheralJacquierSviSliceReport, InstrumentError> {
    let finite_fields = [
        spec.raw_a,
        spec.raw_b,
        spec.raw_rho,
        spec.raw_m,
        spec.raw_sigma,
        spec.maturity_years_t,
        spec.evaluation_log_moneyness_k,
    ];
    let finite = finite_fields.iter().all(|value| value.is_finite());
    let one_minus_rho2 = (1.0 - spec.raw_rho) * (1.0 + spec.raw_rho);
    let minimum_total_variance_w_min =
        spec.raw_a + spec.raw_b * spec.raw_sigma * one_minus_rho2.sqrt();
    if !finite
        || spec.raw_b <= 0.0
        || spec.raw_rho <= -1.0
        || spec.raw_rho >= 1.0
        || spec.raw_sigma <= 0.0
        || spec.maturity_years_t <= 0.0
        || !minimum_total_variance_w_min.is_finite()
        || minimum_total_variance_w_min <= 0.0
    {
        return Err(InstrumentError::InvalidRequest(
            "invalid raw SVI slice input".into(),
        ));
    }

    let d = spec.evaluation_log_moneyness_k - spec.raw_m;
    let r = d.hypot(spec.raw_sigma);
    let rho_d_plus_r = if spec.raw_rho * d < 0.0 {
        if d.abs().max(spec.raw_sigma) <= 1e154 {
            (one_minus_rho2 * d * d + spec.raw_sigma * spec.raw_sigma) / (r - spec.raw_rho * d)
        } else {
            let scale = d.abs().max(spec.raw_sigma);
            let d_scaled = d / scale;
            let sigma_scaled = spec.raw_sigma / scale;
            scale * (one_minus_rho2 * d_scaled * d_scaled + sigma_scaled * sigma_scaled)
                / (d_scaled.hypot(sigma_scaled) - spec.raw_rho * d_scaled)
        }
    } else {
        spec.raw_rho * d + r
    };
    let total_variance_w_k = spec.raw_a + spec.raw_b * rho_d_plus_r;
    let first_derivative_w_prime_k = spec.raw_b * (spec.raw_rho + d / r);
    let second_derivative_w_double_prime_k = if r <= 1e102 {
        spec.raw_b * spec.raw_sigma * spec.raw_sigma / r.powi(3)
    } else {
        let sigma_over_r = spec.raw_sigma / r;
        spec.raw_b * sigma_over_r * sigma_over_r / r
    };

    let r_0 = spec.raw_m.hypot(spec.raw_sigma);
    let neg_rho_m_plus_r0 = if -spec.raw_rho * spec.raw_m < 0.0 {
        if spec.raw_m.abs().max(spec.raw_sigma) <= 1e154 {
            (one_minus_rho2 * spec.raw_m * spec.raw_m + spec.raw_sigma * spec.raw_sigma)
                / (r_0 + spec.raw_rho * spec.raw_m)
        } else {
            let scale = spec.raw_m.abs().max(spec.raw_sigma);
            let m_scaled = spec.raw_m / scale;
            let sigma_scaled = spec.raw_sigma / scale;
            scale * (one_minus_rho2 * m_scaled * m_scaled + sigma_scaled * sigma_scaled)
                / (m_scaled.hypot(sigma_scaled) + spec.raw_rho * m_scaled)
        }
    } else {
        -spec.raw_rho * spec.raw_m + r_0
    };
    let w_0 = spec.raw_a + spec.raw_b * neg_rho_m_plus_r0;
    if !w_0.is_finite() || w_0 <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "raw SVI ATM total variance must be positive".into(),
        ));
    }

    let implied_volatility_k = (total_variance_w_k / spec.maturity_years_t).sqrt();
    let durrleman_butterfly_function_g_k = (1.0
        - spec.evaluation_log_moneyness_k * first_derivative_w_prime_k
            / (2.0 * total_variance_w_k))
        .powi(2)
        - first_derivative_w_prime_k.powi(2) / 4.0 * (1.0 / total_variance_w_k + 0.25)
        + 0.5 * second_derivative_w_double_prime_k;
    let roger_lee_right_wing_slope = spec.raw_b * (1.0 + spec.raw_rho);
    let roger_lee_left_wing_slope = spec.raw_b * (1.0 - spec.raw_rho);
    let is_slice_butterfly_and_lee_valid_at_k = durrleman_butterfly_function_g_k >= -1e-12
        && roger_lee_right_wing_slope <= 2.0 + 1e-12
        && roger_lee_left_wing_slope <= 2.0 + 1e-12;
    let sqrt_w_0 = w_0.sqrt();
    let jw_atm_variance_v_t = w_0 / spec.maturity_years_t;
    let jw_atm_skew_psi_t = (spec.raw_b / (2.0 * sqrt_w_0)) * (-spec.raw_m / r_0 + spec.raw_rho);
    let jw_put_wing_slope_p_t = (spec.raw_b / sqrt_w_0) * (1.0 - spec.raw_rho);
    let jw_call_wing_slope_c_t = (spec.raw_b / sqrt_w_0) * (1.0 + spec.raw_rho);
    let jw_minimum_variance_v_tilde_t = minimum_total_variance_w_min / spec.maturity_years_t;
    let report = GatheralJacquierSviSliceReport {
        total_variance_w_k,
        implied_volatility_k,
        first_derivative_w_prime_k,
        second_derivative_w_double_prime_k,
        durrleman_butterfly_function_g_k,
        minimum_total_variance_w_min,
        roger_lee_right_wing_slope,
        roger_lee_left_wing_slope,
        is_slice_butterfly_and_lee_valid_at_k,
        jw_atm_variance_v_t,
        jw_atm_skew_psi_t,
        jw_put_wing_slope_p_t,
        jw_call_wing_slope_c_t,
        jw_minimum_variance_v_tilde_t,
    };
    let outputs = [
        report.total_variance_w_k,
        report.implied_volatility_k,
        report.first_derivative_w_prime_k,
        report.second_derivative_w_double_prime_k,
        report.durrleman_butterfly_function_g_k,
        report.minimum_total_variance_w_min,
        report.roger_lee_right_wing_slope,
        report.roger_lee_left_wing_slope,
        report.jw_atm_variance_v_t,
        report.jw_atm_skew_psi_t,
        report.jw_put_wing_slope_p_t,
        report.jw_call_wing_slope_c_t,
        report.jw_minimum_variance_v_tilde_t,
    ];
    if outputs.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "raw SVI slice result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for a Demeterfi--Derman--Kamal--Zou model-free variance strip.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DemeterfiDermanVarianceSwapSpec {
    pub forward_price_f0: f64,
    pub maturity_years_t: f64,
    pub risk_free_rate_r: f64,
    pub atm_implied_vol_sigma0: f64,
    pub linear_skew_slope_per_moneyness: f64,
    pub smile_curvature_convexity: f64,
    pub realized_variance_to_date: f64,
    pub elapsed_time_fraction: f64,
    pub contract_strike_vol: f64,
    pub vega_notional: f64,
}

/// Fair variance, seasoned mark-to-market, and volatility-swap convexity
/// outputs from the model-free variance replication decomposition.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DemeterfiDermanVarianceSwapReport {
    pub base_atm_variance: f64,
    pub skew_variance_contribution: f64,
    pub curvature_variance_contribution: f64,
    pub remaining_fair_variance_strike: f64,
    pub remaining_fair_volatility_strike: f64,
    pub blended_full_period_expected_variance: f64,
    pub variance_notional: f64,
    pub variance_swap_mark_to_market_pv: f64,
    pub volatility_swap_convexity_adjustment_vol_pts: f64,
}

/// Evaluate a static log-contract variance strip and seasoned variance-swap PV.
pub fn evaluate_demeterfi_derman_variance_swap_replication(
    spec: &DemeterfiDermanVarianceSwapSpec,
) -> Result<DemeterfiDermanVarianceSwapReport, InstrumentError> {
    let finite_fields = [
        spec.forward_price_f0,
        spec.maturity_years_t,
        spec.risk_free_rate_r,
        spec.atm_implied_vol_sigma0,
        spec.linear_skew_slope_per_moneyness,
        spec.smile_curvature_convexity,
        spec.realized_variance_to_date,
        spec.elapsed_time_fraction,
        spec.contract_strike_vol,
        spec.vega_notional,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && spec.forward_price_f0 > 0.0
        && spec.maturity_years_t > 0.02
        && spec.maturity_years_t <= 10.0
        && (0.0..=0.30).contains(&spec.risk_free_rate_r)
        && spec.atm_implied_vol_sigma0 > 0.02
        && spec.atm_implied_vol_sigma0 <= 2.0
        && (-1.50..=1.50).contains(&spec.linear_skew_slope_per_moneyness)
        && (0.0..=3.0).contains(&spec.smile_curvature_convexity)
        && (0.0..=4.0).contains(&spec.realized_variance_to_date)
        && (0.0..=1.0).contains(&spec.elapsed_time_fraction)
        && spec.contract_strike_vol > 0.02
        && spec.contract_strike_vol <= 2.0
        && spec.vega_notional > 0.0;
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Demeterfi-Derman variance-swap input is invalid".into(),
        ));
    }

    let sigma0 = spec.atm_implied_vol_sigma0;
    let t = spec.maturity_years_t;
    let remaining_t = ((1.0 - spec.elapsed_time_fraction) * t).max(0.0);
    let s = spec.linear_skew_slope_per_moneyness;
    let c = spec.smile_curvature_convexity;
    let base_atm_variance = sigma0 * sigma0;
    let skew_variance_contribution = 3.0 * sigma0 * sigma0 * remaining_t * (-sigma0 * s + s * s);
    let curvature_variance_contribution = sigma0.powi(3) * remaining_t * c;
    let remaining_fair_variance_strike =
        (base_atm_variance + skew_variance_contribution + curvature_variance_contribution)
            .max(1e-6);
    let remaining_fair_volatility_strike = remaining_fair_variance_strike.sqrt();
    let alpha = spec.elapsed_time_fraction;
    let blended_full_period_expected_variance =
        alpha * spec.realized_variance_to_date + (1.0 - alpha) * remaining_fair_variance_strike;
    let variance_notional = spec.vega_notional / (2.0 * spec.contract_strike_vol);
    let df = (-spec.risk_free_rate_r * (1.0 - alpha) * t).exp();
    let variance_swap_mark_to_market_pv = df
        * variance_notional
        * 100.0
        * (blended_full_period_expected_variance - spec.contract_strike_vol.powi(2));
    let volatility_swap_convexity_adjustment_vol_pts =
        (remaining_fair_volatility_strike - sigma0).max(0.0);
    let report = DemeterfiDermanVarianceSwapReport {
        base_atm_variance,
        skew_variance_contribution,
        curvature_variance_contribution,
        remaining_fair_variance_strike,
        remaining_fair_volatility_strike,
        blended_full_period_expected_variance,
        variance_notional,
        variance_swap_mark_to_market_pv,
        volatility_swap_convexity_adjustment_vol_pts,
    };
    let outputs = [
        report.base_atm_variance,
        report.skew_variance_contribution,
        report.curvature_variance_contribution,
        report.remaining_fair_variance_strike,
        report.remaining_fair_volatility_strike,
        report.blended_full_period_expected_variance,
        report.variance_notional,
        report.variance_swap_mark_to_market_pv,
        report.volatility_swap_convexity_adjustment_vol_pts,
    ];
    if outputs.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Demeterfi-Derman variance-swap result is non-finite".into(),
        ));
    }
    Ok(report)
}
