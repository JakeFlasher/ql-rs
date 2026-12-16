//! Foundational equity schedules, dividends, dilution, borrow/recall risk,
//! corporate-action adjustments, carry bootstrapping, and put-call parity boxes.

use super::bs_call_put;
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
    ql_ad::TapeScope::rollback_on_err(|| {
        if !spec.maturity_years.is_finite() || spec.maturity_years <= 0.0 {
            return Err("maturity_years must be finite and positive".into());
        }
        if !spec.spot.all_lanes_finite() || spec.spot.val() <= 0.0 {
            return Err("spot must be finite and positive".into());
        }
        if !spec.strike.all_lanes_finite() || spec.strike.val() <= 0.0 {
            return Err("strike must be finite and positive".into());
        }
        if !spec.volatility.all_lanes_finite() || spec.volatility.val() < 0.0 {
            return Err("volatility must be finite and non-negative".into());
        }
        if !spec.recall_intensity.all_lanes_finite() || spec.recall_intensity.val() < 0.0 {
            return Err("recall_intensity must be finite and non-negative".into());
        }
        if !spec.recall_replacement_spread.all_lanes_finite()
            || spec.recall_replacement_spread.val() < 0.0
        {
            return Err("recall_replacement_spread must be finite and non-negative".into());
        }
        for (name, value) in [
            ("risk_free_rate", spec.risk_free_rate),
            ("dividend_yield", spec.dividend_yield),
            ("base_borrow_fee", spec.base_borrow_fee),
        ] {
            if !value.all_lanes_finite() {
                return Err(format!("{name} must be finite"));
            }
        }

        let maturity = spec.maturity_years;
        let lambda_t = spec.recall_intensity * maturity;
        let survival_of_borrow_facility = (-lambda_t).exp();
        let w_recall = if (lambda_t.val()).abs() < 1e-6 {
            let x = lambda_t;
            T::from_f64(0.5) * x - T::from_f64(1.0 / 6.0) * x * x
                + T::from_f64(1.0 / 24.0) * x * x * x
        } else {
            T::one() - (T::one() - (-lambda_t).exp()) / lambda_t
        };
        let effective_borrow_rate =
            spec.base_borrow_fee + spec.recall_replacement_spread * w_recall;
        let expected_recall_surcharge_pv = spec.spot
            * (effective_borrow_rate - spec.base_borrow_fee)
            * maturity
            * (-(spec.risk_free_rate * maturity)).exp();
        let borrow_adjusted_forward = spec.spot
            * ((spec.risk_free_rate - spec.dividend_yield - effective_borrow_rate) * maturity)
                .exp();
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
            report.effective_borrow_rate,
            report.survival_of_borrow_facility,
            report.expected_recall_surcharge_pv,
            report.borrow_adjusted_forward,
            report.borrow_adjusted_call_price,
            report.borrow_adjusted_put_price,
            report.short_squeeze_call_drag,
        ]
        .iter()
        .all(|v| v.all_lanes_finite());
        if !finite {
            return Err("stock borrow/recall evaluation produced a non-finite result".into());
        }
        Ok(report)
    })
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
    ql_ad::TapeScope::rollback_on_err(|| {
        if !spot.all_lanes_finite() || spot.val() <= 0.0 {
            return Err("spot must be finite and positive".into());
        }
        if !continuous_dividend_yield.all_lanes_finite() {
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
            if !quote.strike.all_lanes_finite() || quote.strike.val() <= 0.0 {
                return Err(format!("quote {index} strike must be finite and positive"));
            }
            if !quote.call_price.all_lanes_finite() || quote.call_price.val() < 0.0 {
                return Err(format!(
                    "quote {index} call price must be finite and non-negative"
                ));
            }
            if !quote.put_price.all_lanes_finite() || quote.put_price.val() < 0.0 {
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
            if !discount.all_lanes_finite() || discount.val() <= 0.0 {
                return Err(format!(
                    "discount factor at expiry {expiry} must be finite and positive"
                ));
            }
            let escrowed_pv = dividends.escrowed_pv(0.0, expiry, discount_curve);
            if !escrowed_pv.all_lanes_finite() {
                return Err(format!(
                    "escrowed dividend PV at expiry {expiry} is non-finite"
                ));
            }
            let prepaid_spot = dividends.prepaid_forward_spot(spot, 0.0, expiry, discount_curve);
            if !prepaid_spot.all_lanes_finite() || prepaid_spot.val() <= 0.0 {
                return Err(format!(
                    "prepaid forward spot at expiry {expiry} must be finite and positive"
                ));
            }
            let implied_forward = quote.strike + (quote.call_price - quote.put_price) / discount;
            if !implied_forward.all_lanes_finite() || implied_forward.val() <= 0.0 {
                return Err(format!(
                    "implied forward at expiry {expiry} must be finite and positive"
                ));
            }
            let ratio = implied_forward * discount / prepaid_spot;
            if !ratio.all_lanes_finite() || ratio.val() <= 0.0 {
                return Err(format!(
                    "forward/prepaid ratio at expiry {expiry} must be finite and positive"
                ));
            }
            let zero_borrow = -(ratio.ln() / T::from_f64(expiry)) - continuous_dividend_yield;
            if !zero_borrow.all_lanes_finite() {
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
            if !forward.all_lanes_finite() {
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

/// Price a Galai--Schneller dilution-adjusted warrant and a shareholder
/// rights issue.  All generic arithmetic remains in `T`, so `Dual<N>` inputs
/// propagate exact first-order sensitivities.
pub fn price_dilutive_warrant_and_rights_issue<T: Real>(
    spec: &DilutiveWarrantSpec<T>,
) -> Result<DilutiveWarrantValuationReport<T>, EquityBootstrapError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let inputs = [
            spec.spot,
            spec.strike,
            spec.existing_shares,
            spec.warrants_issued,
            spec.shares_per_warrant,
            spec.rights_subscription_price,
            spec.rights_ratio_per_share,
            spec.risk_free_rate,
            spec.dividend_yield,
            spec.volatility,
        ];
        if !spec.expiry.is_finite() || inputs.iter().any(|value| !value.all_lanes_finite()) {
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
        if !new_warrant_shares.all_lanes_finite()
            || !share_count_after_warrants.all_lanes_finite()
            || share_count_after_warrants.to_f64() <= 0.0
        {
            return Err(EquityBootstrapError::NonFiniteResult);
        }
        let share_dilution_factor = spec.existing_shares / share_count_after_warrants;
        if !share_dilution_factor.all_lanes_finite()
            || share_dilution_factor.to_f64() <= 0.0
            || share_dilution_factor.to_f64() >= 1.0
        {
            return Err(EquityBootstrapError::NonFiniteResult);
        }
        let call_warrant = ql_vol::black_scholes_price(
            spec.spot,
            spec.strike,
            spec.volatility,
            T::from_f64(spec.expiry),
            spec.risk_free_rate,
            spec.dividend_yield,
            true,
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
        let call_rights = ql_vol::black_scholes_price(
            spec.spot,
            spec.rights_subscription_price,
            spec.volatility,
            T::from_f64(spec.expiry),
            spec.risk_free_rate,
            spec.dividend_yield,
            true,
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
        if ![
            report.share_dilution_factor,
            report.undiluted_warrant_value,
            report.diluted_warrant_value,
            report.dilution_value_drag_per_warrant,
            report.total_warrant_issue_value,
            report.theoretical_ex_rights_price,
            report.intrinsic_right_value_per_share,
            report.option_adjusted_right_value_per_share,
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
        {
            return Err(EquityBootstrapError::NonFiniteResult);
        }
        Ok(report)
    })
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

    crate::checked_instrument_report!(
        DividendAdjustedOptionValuationReport {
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
            is_early_call_exercise_optimal_before_last_dividend => raw,
        },
        err: InstrumentError::InvalidRequest(
            "dividend-adjusted option result is non-finite".into(),
        ),
    )
}
