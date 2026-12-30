//! Foundational equity schedules, dividends, dilution, borrow/recall risk,
//! corporate-action adjustments, carry bootstrapping, and put-call parity boxes.

use super::bs_call_put;
use crate::bond::InstrumentError;
use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_curves::{YieldTermStructure, log_discount_ratio};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// A cash dividend or a proportional (stock-yield) dividend.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CashOrProportionalDividend<T: Real = f64> {
    pub ex_time: f64,
    pub cash_amount: T,
    pub proportional_yield: T,
}

fn apply_carry<T: Real>(value: T, growth: T) -> T {
    if growth.val().abs() < 700. {
        value * growth.exp()
    } else {
        let w = Wide::from_log_product(1., growth.val());
        T::sum_products(&[(w, [value, (growth - growth.val()).exp()])])
    }
}

impl<T: Real> CashOrProportionalDividend<T> {
    fn ex_spot(&self, cum: T, cash: T) -> T {
        let p = self.proportional_yield;
        if p.val() == 0. || cash.val() == 0. {
            return cum * (T::one() - p) - cash;
        }
        // A combined distribution can leave less than a tick of equity.
        let w = Wide::from_f64(1.);
        T::sum_products(&[(w, [cum, T::one()]), (-w, [cum, p]), (-w, [cash, T::one()])])
    }

    fn discounted(&self, valuation_time: f64, df0: T, curve: &impl YieldTermStructure<T>) -> T {
        if self.cash_amount.val() == 0. && !self.cash_amount.has_nonzero_derivative_lanes() {
            return T::zero();
        }
        let df = curve.discount_factor(self.ex_time);
        if df.val().is_normal() && df0.val().is_normal() {
            ql_math::scaled_math::mul_ratio(self.cash_amount, df, df0)
        } else {
            apply_carry(
                self.cash_amount,
                log_discount_ratio(curve, self.ex_time, df, valuation_time, df0),
            )
        }
    }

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
                acc + ev.discounted(valuation_time, df0, discount_curve)
            })
    }

    pub fn cumulative_proportional_factor(&self, valuation_time: f64, horizon_time: f64) -> T {
        self.events
            .iter()
            .filter(|ev| ev.ex_time > valuation_time && ev.ex_time <= horizon_time)
            .fold(T::one(), |acc, ev| acc * (T::one() - ev.proportional_yield))
    }

    /// Apply each event in ex-date order. A combined event pays its
    /// percentage of the cum value followed by cash. Ties keep input order.
    pub fn prepaid_forward_spot(
        &self,
        spot: T,
        valuation_time: f64,
        horizon_time: f64,
        discount_curve: &impl YieldTermStructure<T>,
    ) -> T {
        let df0 = discount_curve.discount_factor(valuation_time);
        self.events
            .iter()
            .filter(|ev| ev.ex_time > valuation_time && ev.ex_time <= horizon_time)
            .fold(spot, |cum, ev| {
                let cash = ev.discounted(valuation_time, df0, discount_curve);
                ev.ex_spot(cum, cash)
            })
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

    /// Escrowed model. Continuous dividends and borrow apply to the net
    /// prepaid equity after accounting for the ordered discrete events.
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
        let growth = log_discount_ratio(
            discount_curve,
            valuation_time,
            discount_curve.discount_factor(valuation_time),
            maturity_time,
            discount_curve.discount_factor(maturity_time),
        ) - (self.continuous_dividend_yield + self.borrow_rate) * dt;
        apply_carry(prepaid, growth)
    }
}

#[derive(Clone, Copy)]
struct ShareIssue<T> {
    old: T,
    units: T,
    ratio: T,
}

impl<T: Real> ShareIssue<T> {
    fn new(old: T, units: T, ratio: T) -> Self {
        Self { old, units, ratio }
    }

    fn terms(self) -> [T; 3] {
        [self.old, self.units, self.ratio]
    }

    fn inverse_shares(self) -> Wide {
        Wide::from_f64(1.)
            / (Wide::from_f64(self.old.val()) + Wide::from_f64(self.units.val()) * self.ratio.val())
    }

    // (N S + N g C + M (B + K)) / (N + M g). Keep contributions in
    // share units until the final division, including the option multiplier.
    #[cold]
    fn per_share(self, stock: T, call: T, cash: T, debt: T) -> T {
        let [n, m, g] = self.terms();
        let [n0, m0, g0, s0, c0, b0, k0] =
            [n, m, g, stock, call, cash, debt].map(|x| Wide::from_f64(x.val()));
        let w = self.inverse_shares();
        let base = ((n0 * s0 + n0 * g0 * c0 + m0 * b0 + m0 * k0) * w).to_f64();
        if T::derivative_order() == 0 {
            return T::from_f64(base);
        }
        let [dn, dm, dg, ds, dc, db, dk] = [n, m, g, stock, call, cash, debt].map(|x| x - x.val());
        let one = T::one();
        // Subtract the base quote symbolically. A rounded retention of
        // one must still have a live sensitivity to existing shares.
        let z = w * w;
        let transfer = z * (g0 * s0 - b0 - k0);
        let option = z * g0 * c0;
        let rhs = T::sum_products(&[
            (w, [n, one, ds]),
            (w, [n, g, dc]),
            (w, [m, one, db]),
            (w, [m, one, dk]),
            (transfer * m0, [dn, one, one]),
            (-transfer * n0, [dm, one, one]),
            (option * m0, [dn, g, one]),
            (-option * n0, [dm, g, one]),
            (z * n0 * c0, [dg, n, one]),
            (-z * (n0 * s0 + m0 * (b0 + k0)), [dg, m, one]),
        ]);
        self.project_change(base, w, rhs)
    }

    // Multiply the change by D₀/D, where D = N + M g. Each correction
    // restores one derivative order without forming the reciprocal as T.
    fn project_change(self, base: f64, w: Wide, rhs: T) -> T {
        let [n, m, g] = self.terms();
        let [dn, dm, dg] = [n, m, g].map(|x| x - x.val());
        let one = T::one();
        let m0 = m.val();
        let mut delta = rhs;
        for _ in 1..T::derivative_order() {
            delta = rhs
                - T::sum_products(&[
                    (w, [delta, dn, one]),
                    (w, [delta, dm, g]),
                    (w * m0, [delta, dg, one]),
                ]);
        }
        T::from_f64(base) + delta
    }

    fn issue_value(self, call: T) -> T {
        let [n, m, g] = self.terms();
        let [n0, m0, g0, c0] = [n, m, g, call].map(|x| Wide::from_f64(x.val()));
        let w = self.inverse_shares();
        let base = (w * n0 * m0 * g0 * c0).to_f64();
        // D times the change in N M g C / D, with the two share counts
        // entering symmetrically as N and U = M g.
        let z = w * w * c0;
        let [dn, dm, dg, dc] = [n, m, g, call].map(|x| x - x.val());
        let rhs = T::sum_products(&[
            (w, [n, m, g, dc]),
            (z * m0 * g0, [m, g, dn, T::one()]),
            (z * n0, [n, m, dg, T::one()]),
            (z * n0 * g0, [n, dm, T::one(), T::one()]),
        ]);
        self.project_change(base, w, rhs)
    }

    // Keep headroom for products of up to five factors and their variations.
    fn regular(self) -> bool {
        !T::has_nested_derivatives()
            && self
                .terms()
                .into_iter()
                .all(|x| (1e-60..=1e60).contains(&x.val()))
    }

    // Subtract the complementary weight near saturation, where rounding
    // the total share count first can hide a representable dilution.
    fn weights(self) -> Option<(T, T)> {
        if !self.regular() {
            return None;
        }
        let issued = self.units * self.ratio;
        let total = self.old + issued;
        if !total.all_lanes_finite() {
            return None;
        }
        // Limit cancellation in either weight to a few binary digits.
        Some(if self.old.val() > 8. * issued.val() {
            let lost = issued / total;
            (T::one() - lost, lost)
        } else {
            let retained = self.old / total;
            (retained, T::one() - retained)
        })
    }

    #[inline]
    fn fraction(self) -> T {
        let issued = self.units.val() * self.ratio.val();
        if (self.old.val() + issued).is_normal()
            && self.old.val() <= 8. * issued
            && !T::has_nested_derivatives()
        {
            let total = self.old + self.units * self.ratio;
            if total.all_lanes_finite() {
                return self.old / total;
            }
        } else if let Some((retained, _)) = self.weights() {
            return retained;
        }
        self.per_share(T::one(), T::zero(), T::zero(), T::zero())
    }

    fn warrant(self, call: T) -> T {
        if self.regular() && call.val().abs() <= 1e60 {
            let price = call / (T::one() / self.ratio + self.units / self.old);
            if price.all_lanes_finite() {
                return price;
            }
        }
        self.per_share(T::zero(), call, T::zero(), T::zero())
    }

    fn warrant_values(self, call: T, undiluted: T) -> (T, T, T, T) {
        let [n, m, g] = self.terms();
        if (1e-60..=1e60).contains(&call.val())
            && let Some((retained, lost)) = self.weights()
        {
            let (price, total) = if retained.val() > 0.5 {
                let price = retained * undiluted;
                (price, price * m)
            } else {
                (self.warrant(call), lost * n * call)
            };
            return (retained, price, lost * undiluted, total);
        }
        let retained = self.fraction();
        let price = self.warrant(call);
        let drag = if retained.val() > 0.5 {
            let w = self.inverse_shares();
            T::sum_products(&[(w, [m, g, g, call])])
                / T::sum_products(&[(w, [n, T::one()]), (w, [m, g])])
        } else {
            undiluted - price
        };
        (retained, price, drag, self.issue_value(call))
    }
}

/// Warrant dilution factor N0/(N0 + M*gamma).
pub fn warrant_dilution_factor<T: Real>(
    existing_shares: T,
    new_shares_issued: T,
    exercise_fraction: T,
) -> T {
    ShareIssue::new(existing_shares, new_shares_issued, exercise_fraction).fraction()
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
    let issue = ShareIssue::new(existing_shares, bonds_converted, conversion_ratio);
    let (s, c, b) = (
        pre_conversion_spot,
        cash_exercise_paid_per_bond,
        debt_liability_extinguished_per_bond,
    );
    if issue.regular()
        && [s, c, b]
            .into_iter()
            .all(|x| x.val() == 0. || (1e-60..=1e60).contains(&x.val()))
    {
        let value = if existing_shares.val() > bonds_converted.val() * conversion_ratio.val() {
            let newly = bonds_converted / (existing_shares + bonds_converted * conversion_ratio);
            s + newly * (c + b - s * conversion_ratio)
        } else {
            let strike = (c + b) / conversion_ratio;
            strike + issue.fraction() * (s - strike)
        };
        if value.all_lanes_finite() {
            return value;
        }
    }
    issue.per_share(s, T::zero(), c, b)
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
    ShareIssue::new(existing_shares, warrants_outstanding, conversion_ratio).warrant(
        ql_vol::black_scholes_price(spot, strike, vol, expiry, rate, div_yield, is_call),
    )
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
        let (_, w_recall) = ql_math::ou_moments::mean_reverting_weights(lambda_t);
        let surcharge = spec.recall_replacement_spread * w_recall;
        let effective_borrow_rate = spec.base_borrow_fee + surcharge;
        let expected_recall_surcharge_pv = T::sum_products(&[(
            Wide::from_f64(maturity),
            [
                spec.spot,
                surcharge,
                (-spec.risk_free_rate * maturity).exp(),
            ],
        )]);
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
        let increment = surcharge * maturity;
        let width = spec.volatility.val() * maturity.sqrt();
        let short_squeeze_call_drag = if width == 0. {
            (-spec.spot * (-base_dividend * maturity).exp() * (-increment).exp_m1())
                .min_val(base_call)
        } else if increment.val().abs() <= 1e-5 * width.min(1.) {
            // Integrate −dC/dq = T S Δ over a small change in borrow.
            let delta = ql_vol::black_scholes_delta(
                spec.spot,
                spec.strike,
                spec.volatility,
                expiry,
                spec.risk_free_rate,
                base_dividend + surcharge * 0.5,
                true,
            );
            spec.spot * increment * delta
        } else {
            base_call - borrow_adjusted_call_price
        };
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

/// Round the shortest decimal representation, with half-ticks away from zero.
pub fn round_half_up_decimals(value: f64, decimals: u32) -> f64 {
    round_price(value, decimals, PriceRounding::Nearest)
}

enum PriceRounding {
    Nearest,
    Up,
    Down,
}

fn round_price(value: f64, decimals: u32, mode: PriceRounding) -> f64 {
    if !value.is_finite() || value == 0. {
        return value;
    }
    let text = value.abs().to_string();
    let (mantissa, exponent) = text.split_once('e').map_or((text.as_str(), 0), |(m, e)| {
        (m, e.parse::<i64>().expect("float decimal exponent"))
    });
    let places = mantissa.split_once('.').map_or(0, |(_, f)| f.len() as i64);
    let mut digits = mantissa.replace('.', "").into_bytes();
    let keep = digits.len() as i64 - places + exponent + i64::from(decimals);
    if keep >= digits.len() as i64 {
        return value;
    }
    let up = match mode {
        PriceRounding::Nearest => keep >= 0 && digits[keep as usize] >= b'5',
        PriceRounding::Up => digits[keep.max(0) as usize..].iter().any(|&d| d != b'0'),
        PriceRounding::Down => false,
    };
    digits.truncate(keep.max(0) as usize);
    if up {
        let mut carry = true;
        for digit in digits.iter_mut().rev() {
            if *digit < b'9' {
                *digit += 1;
                carry = false;
                break;
            }
            *digit = b'0';
        }
        if carry {
            digits.insert(0, b'1');
        }
    }
    if digits.is_empty() {
        return 0.0f64.copysign(value);
    }
    let rounded = format!(
        "{}e-{decimals}",
        String::from_utf8(digits).expect("decimal digits")
    )
    .parse::<f64>()
    .expect("rounded decimal float");
    rounded.copysign(value)
}

pub fn apply_corporate_action_conversion_price(
    current_price: f64,
    action: EquityCorporateAction,
    rounding_decimals: Option<u32>,
) -> f64 {
    let distribution = |bonus: f64, transfer: f64, issue: f64, price: f64, cash: f64| {
        let shares = 1. + bonus + transfer + issue;
        let proceeds = current_price - cash + price * issue;
        if shares <= 0. {
            return current_price;
        }
        if shares.is_finite() && proceeds.is_finite() {
            return proceeds / shares;
        }
        let w = Wide::from_f64;
        ((w(current_price) - w(cash) + w(price) * issue)
            / (w(1.) + w(bonus) + w(transfer) + w(issue)))
        .to_f64()
    };
    let raw = match action {
        EquityCorporateAction::CashDividend {
            cash_dividend_per_share,
            cum_dividend_spot,
            policy,
        } => match (policy, cum_dividend_spot) {
            (DividendAdjustmentPolicy::ProportionalSpot, Some(s)) if s.is_finite() && s > 0. => {
                let factor = if cash_dividend_per_share <= 0.5 * s {
                    1. - cash_dividend_per_share / s
                } else {
                    (s - cash_dividend_per_share) / s
                };
                current_price * factor.max(0.)
            }
            _ => (current_price - cash_dividend_per_share).max(0.0),
        },
        EquityCorporateAction::BonusOrSplit {
            bonus_or_split_ratio,
        } => current_price / (1.0 + bonus_or_split_ratio),
        EquityCorporateAction::NewShareOrRightsIssue {
            issue_ratio,
            issue_price,
        } => distribution(0., 0., issue_ratio, issue_price, 0.),
        EquityCorporateAction::CombinedDistribution {
            bonus_share_ratio,
            transfer_share_ratio,
            new_issue_ratio,
            new_issue_price,
            cash_dividend_per_share,
        } => distribution(
            bonus_share_ratio,
            transfer_share_ratio,
            new_issue_ratio,
            new_issue_price,
            cash_dividend_per_share,
        ),
        EquityCorporateAction::DownwardReset {
            proposed_price,
            avg_20d_spot,
            prev_1d_spot,
            audited_bps,
            par_floor,
            minimum_conversion_price,
        } => {
            let floor = avg_20d_spot
                .max(prev_1d_spot)
                .max(audited_bps)
                .max(par_floor)
                .max(minimum_conversion_price)
                .max(1e-6);
            let mut candidate = proposed_price.max(floor);
            if let Some(d) = rounding_decimals {
                candidate = round_half_up_decimals(candidate, d);
                if candidate < floor {
                    candidate = round_price(floor, d, PriceRounding::Up);
                } else if candidate > current_price {
                    candidate = round_price(current_price, d, PriceRounding::Down);
                }
            }
            // Retain the prevailing price if no lower tick satisfies the contractual floors.
            return if candidate >= floor && candidate < current_price {
                candidate
            } else {
                current_price
            };
        }
    };
    let positive = raw.max(1e-6);
    rounding_decimals
        .map(|decimals| {
            let minimum = 10_f64.powi(-(decimals.min(6) as i32));
            round_half_up_decimals(positive, decimals).max(minimum)
        })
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
        if self.expiries.is_empty() {
            return T::zero();
        }
        let index = self.expiries.partition_point(|&expiry| expiry < horizon);
        if index == 0 || self.expiries.get(index) == Some(&horizon) {
            return self.zero_borrow_rates[index];
        }
        let previous_expiry = self.expiries[index - 1];
        let previous_zero = self.zero_borrow_rates[index - 1];
        let forward = self
            .forward_borrow_rates
            .get(index.min(self.expiries.len() - 1))
            .copied()
            .unwrap_or(previous_zero);
        let w = Wide::from_f64(1.) / horizon;
        T::sum_products(&[
            (w * previous_expiry, [previous_zero]),
            (w * (horizon - previous_expiry), [forward]),
        ])
    }
}

/// Bootstrap prepaid forwards and implied stock-borrow rates from European parity quotes.
/// Ex-times must be finite and ordered. Cash is nonnegative and each yield lies in
/// `[0, 1)`. The ex-date interval is `(0, expiry]`, with ties in input order.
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

        for (index, ev) in dividends.events.iter().enumerate() {
            if !ev.ex_time.is_finite()
                || index > 0 && ev.ex_time < dividends.events[index - 1].ex_time
                || !ev.cash_amount.all_lanes_finite()
                || ev.cash_amount.val() < 0.
                || !ev.proportional_yield.all_lanes_finite()
                || !(0.0..1.0).contains(&ev.proportional_yield.val())
            {
                return Err(format!(
                    "invalid dividend or ex-time order at event {index}"
                ));
            }
        }

        let mut expiries = Vec::with_capacity(quotes.len());
        let mut escrowed_dividend_pvs = Vec::with_capacity(quotes.len());
        let mut prepaid_forward_spots = Vec::with_capacity(quotes.len());
        let mut implied_forwards = Vec::with_capacity(quotes.len());
        let mut zero_borrow_rates = Vec::with_capacity(quotes.len());
        let mut forward_borrow_rates = Vec::with_capacity(quotes.len());

        let df0 = discount_curve.discount_factor(0.);
        if !df0.all_lanes_finite() || df0.val() <= 0. {
            return Err("invalid discount factor at the reference time".into());
        }
        let mut future = dividends
            .events
            .iter()
            .filter(|ev| ev.ex_time > 0.)
            .peekable();
        let (mut escrowed_pv, mut prepaid_spot) = (T::zero(), spot);
        let (mut previous_time, mut previous_drain) = (0., T::zero());
        for quote in quotes {
            let expiry = quote.expiry;
            let discount = discount_curve.discount_factor(expiry);
            if !discount.all_lanes_finite() || discount.val() <= 0.0 {
                return Err(format!(
                    "discount factor at expiry {expiry} must be finite and positive"
                ));
            }
            while let Some(ev) = future.next_if(|ev| ev.ex_time <= expiry) {
                let cash = ev.discounted(0., df0, discount_curve);
                if !cash.all_lanes_finite() || cash.val() < 0. {
                    return Err(format!(
                        "invalid discounted dividend at ex-time {}",
                        ev.ex_time
                    ));
                }
                escrowed_pv += cash;
                prepaid_spot = ev.ex_spot(prepaid_spot, cash);
            }
            if !escrowed_pv.all_lanes_finite() {
                return Err(format!(
                    "escrowed dividend PV at expiry {expiry} is non-finite"
                ));
            }
            if !prepaid_spot.all_lanes_finite() || prepaid_spot.val() <= 0.0 {
                return Err(format!(
                    "prepaid forward spot at expiry {expiry} must be finite and positive"
                ));
            }
            let change = if (discount.val() - 1.).abs() < 1e-8 {
                log_discount_ratio(discount_curve, expiry, discount, 0., T::one()).exp_m1()
            } else {
                discount - T::one()
            };
            let (prepaid, drain) = crate::options::parity_prepaid(
                prepaid_spot,
                quote.strike,
                quote.call_price,
                quote.put_price,
                discount,
                change,
            );
            let implied_forward = prepaid / discount;
            if !implied_forward.all_lanes_finite() || implied_forward.val() <= 0.0 {
                return Err(format!(
                    "implied forward at expiry {expiry} must be finite and positive"
                ));
            }
            let zero_borrow = drain / expiry - continuous_dividend_yield;
            if !zero_borrow.all_lanes_finite() {
                return Err(format!(
                    "implied zero borrow at expiry {expiry} is non-finite"
                ));
            }
            // Difference the cumulative log carry before annualizing it.
            let forward =
                (drain - previous_drain) / (expiry - previous_time) - continuous_dividend_yield;
            if !forward.all_lanes_finite() {
                return Err(format!(
                    "forward borrow rate ending at expiry {expiry} is non-finite"
                ));
            }
            previous_time = expiry;
            previous_drain = drain;
            forward_borrow_rates.push(forward);
            expiries.push(expiry);
            escrowed_dividend_pvs.push(escrowed_pv);
            prepaid_forward_spots.push(prepaid_spot);
            implied_forwards.push(implied_forward);
            zero_borrow_rates.push(zero_borrow);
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
    /// Warrant strike per delivered share (`> 0`).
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
    /// May round to an endpoint for extreme share counts. The dilution
    /// cost and issue total still use the full inputs.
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

        let issue = ShareIssue::new(
            spec.existing_shares,
            spec.warrants_issued,
            spec.shares_per_warrant,
        );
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
        let (
            share_dilution_factor,
            diluted_warrant_value,
            dilution_value_drag_per_warrant,
            total_warrant_issue_value,
        ) = issue.warrant_values(call_warrant, undiluted_warrant_value);
        let call_rights = ql_vol::black_scholes_price(
            spec.spot,
            spec.rights_subscription_price,
            spec.volatility,
            T::from_f64(spec.expiry),
            spec.risk_free_rate,
            spec.dividend_yield,
            true,
        );
        let one = T::one();
        let ratio = spec.rights_ratio_per_share;
        let rights = ShareIssue::new(one, ratio, one);
        let spread = spec.spot - spec.rights_subscription_price;
        let (theoretical_ex_rights_price, ex_discount, option_adjusted_right_value_per_share) =
            if let Some((retained, lost)) = rights.weights() {
                let discount = spread * lost;
                let terp = if ratio.val() <= 1. {
                    spec.spot - discount
                } else {
                    spec.rights_subscription_price + retained * spread
                };
                (terp, discount, call_rights * lost)
            } else {
                let value = |spot, cash| rights.per_share(spot, T::zero(), cash, T::zero());
                (
                    value(spec.spot, spec.rights_subscription_price),
                    value(T::zero(), spread),
                    value(T::zero(), call_rights),
                )
            };
        let intrinsic_right_value_per_share = ex_discount.max_val(T::zero());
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
    let prepaid_forward_spot =
        Wide::from_f64(spec.spot_price) - Wide::from_f64(spec.dividend_present_value);
    if !r_rf.is_finite() {
        return Err(InstrumentError::Valuation(
            "risk-free rate is non-finite".into(),
        ));
    }
    // Preserve the difference from par before rounding each cash leg.
    let rate = |par: Wide, cash: Wide| {
        let deviation = ((cash - par) / par).to_f64();
        if deviation.abs() < 0.5 {
            -deviation.ln_1p() / t
        } else {
            ql_math::scaled_math::log_ratio(par.to_f64(), cash.to_f64()) / t
        }
    };
    let legs = |q: PutCallParityBoxStrikeQuote| {
        let bid = Wide::from_f64(q.call_bid) - Wide::from_f64(q.put_ask);
        let ask = Wide::from_f64(q.call_ask) - Wide::from_f64(q.put_bid);
        (bid, ask, (bid + ask) * 0.5)
    };
    let fee = Wide::from_f64(spec.option_fee_per_leg);

    let mut strike_diagnostics = Vec::with_capacity(spec.strikes.len());
    let mut synthetic_forward_sum = Wide::ZERO;
    let mut implied_repo_sum = Wide::ZERO;
    let mut max_conversion_arbitrage_profit = 0.0_f64;
    let mut max_reversal_arbitrage_profit = 0.0_f64;
    for quote in &spec.strikes {
        let (bid, ask, mid) = legs(*quote);
        let strike_pv = Wide::from_f64(quote.strike) * df;
        let bid_cash = strike_pv + bid;
        let ask_cash = strike_pv + ask;
        let mid_cash = strike_pv + mid;
        let synthetic_forward_ask = (ask_cash / df).to_f64();
        let synthetic_forward_bid = (bid_cash / df).to_f64();
        let synthetic_forward_mid = (mid_cash / df).to_f64();
        if !synthetic_forward_bid.is_finite()
            || !synthetic_forward_ask.is_finite()
            || !synthetic_forward_mid.is_finite()
            || synthetic_forward_mid <= 0.0
        {
            return Err(InstrumentError::Valuation(
                "synthetic forward midpoint must be finite and positive".into(),
            ));
        }
        let implied_repo_rate_mid = rate(prepaid_forward_spot, mid_cash);
        if !implied_repo_rate_mid.is_finite() {
            return Err(InstrumentError::Valuation(
                "implied repo rate is non-finite".into(),
            ));
        }
        let conversion_arbitrage_net_profit = (bid_cash - prepaid_forward_spot - fee * 2.)
            .to_f64()
            .max(0.);
        let reversal_arbitrage_net_profit = (prepaid_forward_spot - ask_cash - fee * 2.)
            .to_f64()
            .max(0.);
        if !conversion_arbitrage_net_profit.is_finite()
            || !reversal_arbitrage_net_profit.is_finite()
        {
            return Err(InstrumentError::Valuation(
                "conversion or reversal arbitrage result is non-finite".into(),
            ));
        }
        synthetic_forward_sum = synthetic_forward_sum + Wide::from_f64(synthetic_forward_mid);
        implied_repo_sum = implied_repo_sum + Wide::from_f64(implied_repo_rate_mid);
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
    let consensus_synthetic_forward_mid = (synthetic_forward_sum / strike_count).to_f64();
    let consensus_implied_repo_rate = (implied_repo_sum / strike_count).to_f64();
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
            let dk = Wide::from_f64(k_high.strike) - Wide::from_f64(k_low.strike);
            let (low_bid, low_ask, low_mid) = legs(k_low);
            let (high_bid, high_ask, high_mid) = legs(k_high);
            let box_pv = dk * df;
            let box_ask = low_ask - high_bid + fee * 4.;
            let box_bid = low_bid - high_ask - fee * 4.;
            let box_mid = low_mid - high_mid;
            if !box_pv.to_f64().is_finite()
                || !box_ask.to_f64().is_finite()
                || !box_bid.to_f64().is_finite()
                || !box_mid.to_f64().is_finite()
                || box_mid.to_f64() <= 0.0
            {
                return Err(InstrumentError::Valuation(
                    "box midpoint must be finite and positive".into(),
                ));
            }
            let pair_box_arb = (box_pv - box_ask)
                .to_f64()
                .max((box_bid - box_pv).to_f64())
                .max(0.);
            let pair_box_zero_rate = rate(dk, box_mid);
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
    /// Near component of risk-free dividend PV, before financing adjustments.
    pub bos_vandermark_near_dividend_pv: f64,
    /// Far component of risk-free dividend PV, before financing adjustments.
    pub bos_vandermark_far_dividend_pv: f64,
    pub bos_vandermark_adjusted_spot: f64,
    pub bos_vandermark_adjusted_strike: f64,
    pub bos_vandermark_european_call_price: f64,
    pub bos_vandermark_european_put_price: f64,
    pub black_pseudo_american_call_price: f64,
    pub last_ex_dividend_early_exercise_advantage: f64,
    pub is_early_call_exercise_optimal_before_last_dividend: bool,
}

/// The escrowed control charges borrow on net prepaid equity. Bos–Vandermark
/// carries each payment from its own ex-date (Le Floc’h, 2021, equations 40–42).
/// The Black approximation compares expiry and the last positive distribution.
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

    let mut total_present_value_of_dividends = 0.;
    let mut pv_divs_before_last = 0.;
    let mut bos_vandermark_near_dividend_pv = 0.;
    let mut bos_vandermark_far_dividend_pv = 0.;
    let carry = spec.risk_free_rate - spec.borrow_cost_rate;
    let mut near_spot = 0.;
    let mut far_strike = 0.;
    let mut last_time = None;
    for div in spec
        .dividends
        .iter()
        .filter(|div| div.cash_dividend_amount > 0.)
    {
        let t = div.ex_dividend_time_years;
        let remaining = spec.expiry_time_years - t;
        let near = remaining / spec.expiry_time_years;
        let far = t / spec.expiry_time_years;
        let pv = div.cash_dividend_amount * (-spec.risk_free_rate * t).exp();
        pv_divs_before_last = total_present_value_of_dividends;
        total_present_value_of_dividends += pv;
        bos_vandermark_near_dividend_pv += near * pv;
        bos_vandermark_far_dividend_pv += far * pv;
        // The shifted option must replicate cash carried from each ex-date.
        near_spot += near * div.cash_dividend_amount * (-carry * t).exp();
        far_strike += far * div.cash_dividend_amount * (carry * remaining).exp();
        last_time = Some(t);
    }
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
    let bos_vandermark_adjusted_spot = spec.spot_price - near_spot;
    if !bos_vandermark_adjusted_spot.is_finite() || bos_vandermark_adjusted_spot <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "Bos-Vandermark adjusted spot must be finite and positive".into(),
        ));
    }
    let bos_vandermark_adjusted_strike = spec.strike_price + far_strike;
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
    ) = if let Some(t) = last_time {
        let spot_before_last_div = spec.spot_price - pv_divs_before_last;
        let (early_call_to_last_div, _) = bs_call_put(
            spot_before_last_div,
            spec.strike_price,
            t,
            spec.risk_free_rate,
            spec.borrow_cost_rate,
            spec.volatility,
        );
        (
            escrowed_european_call_price.max(early_call_to_last_div),
            (early_call_to_last_div - escrowed_european_call_price).max(0.0),
            early_call_to_last_div > escrowed_european_call_price,
        )
    } else {
        (escrowed_european_call_price, 0.0, false)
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
