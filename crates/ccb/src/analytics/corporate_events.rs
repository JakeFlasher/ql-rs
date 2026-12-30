//! M&A restructuring, follow-on offerings, buybacks, equity incentives, make-whole changes, escrow burn, dividend anti-dilution, and accounting analytics.
//!
//! Context constructors that supply an issuer balance from per-unit principal
//! use its numeric value as a scenario in millions of yuan. Actual issue size
//! and the number of units outstanding require separate issuer data.

use super::common::cash_products;
use crate::governance::{ExactRatio, inst_decimal};

mod accounting_and_dilution;
mod anti_dilution_dividends;
mod buybacks_and_placements;
mod issuance_escrow_and_puts;
mod ma_restructuring;

pub use accounting_and_dilution::*;
pub use anti_dilution_dividends::*;
pub use buybacks_and_placements::*;
pub use issuance_escrow_and_puts::*;
pub use ma_restructuring::*;

// Keep decimal quotes through the last division. Rounding the binary result
// of (P - D + A k) / (1 + n + k) can put even an exact half-fen on the wrong side.
fn action_price(
    price: f64,
    dividends: &[f64],
    bonus: f64,
    shares: f64,
    outstanding: f64,
    subscription: f64,
) -> (f64, f64) {
    let exact = || {
        let adjust = if shares < 0.0 {
            ExactRatio::minus
        } else {
            ExactRatio::plus
        };
        let base = inst_decimal(outstanding)?;
        let change = inst_decimal(shares.abs())?;
        let mut post_cash = inst_decimal(price)?;
        let mut residual = 0.0;
        for &dividend in dividends {
            match inst_decimal(dividend) {
                Ok(d) => post_cash = post_cash.minus(&d)?,
                // A tiny distribution may need more decimal places than u128
                // can hold. It still moves an exact half-fen below the tick.
                Err(_) if dividend < 1.0 => residual += dividend,
                Err(err) => return Err(err),
            }
        }
        let numerator = adjust(
            &post_cash.times(&base)?,
            &change.times(&inst_decimal(subscription)?)?,
        )?;
        let denominator = adjust(
            &base.times(&ExactRatio::integer(1).plus(&inst_decimal(bonus)?)?)?,
            &change,
        )?;
        let quote = numerator.times(&ExactRatio::new(
            denominator.denominator,
            denominator.numerator,
        )?)?;
        Ok((quote, residual))
    };
    if let Ok((q, residual)) = exact()
        && let Some(n) = q.numerator.checked_mul(100)
    {
        let d = q.denominator;
        let r = n % d;
        let expansion = 1.0 + bonus + shares / outstanding;
        let up = r >= d - r && (r - (d - r)) as f64 * expansion >= 200.0 * residual * d as f64;
        let cents = n / d + u128::from(up);
        return (
            q.numerator as f64 / d as f64 - residual / expansion,
            cents as f64 / 100.0,
        );
    }
    // The scenario API also accepts amounts outside the exact ledger range.
    let raw = crate::resolve::ex_rights_level(
        price - dividends.iter().sum::<f64>(),
        bonus,
        shares / outstanding,
        subscription,
        0.0,
    );
    (raw, crate::state::round_adjusted_conversion_price(raw, 2))
}

fn share_change_price(price: f64, shares: f64, outstanding: f64, subscription: f64) -> (f64, f64) {
    action_price(price, &[], 0.0, shares, outstanding, subscription)
}

fn cash_sum<const N: usize>(legs: [f64; N]) -> f64 {
    cash_products(legs.map(|x| [x]))
}

fn price_difference(left: f64, right: f64) -> f64 {
    cash_sum([left, -right])
}

fn decimal_product(left: f64, right: f64) -> f64 {
    cash_products([[left, right]])
}
