//! Conditional call, put-protection, multi-stage downward-reset, commitment-window, and maturity/forfeiture clause analytics.

mod conditional_call_and_notice;
mod downward_reset_governance;
mod maturity_and_forfeiture;
mod put_avoidance_reset_defense;
mod put_protection_and_liquidity;

pub use conditional_call_and_notice::*;
pub use downward_reset_governance::*;
pub use maturity_and_forfeiture::*;
pub use put_avoidance_reset_defense::*;
pub use put_protection_and_liquidity::*;

// Both reset scenarios constrain floor <= proposed <= current.
fn reset_depth(current: f64, proposed: f64, floor: f64) -> f64 {
    if current == floor {
        1.
    } else {
        (current - proposed) / (current - floor)
    }
}

// A small cut can leave the two reported share counts or ownership
// fractions equal after rounding. Keep the increments independently.
fn reset_increments(
    existing: f64,
    before: f64,
    after: f64,
    current: f64,
    proposed: f64,
) -> (f64, f64) {
    let reduction = current - proposed;
    let added = if reduction < current * 1e-4 {
        ql_math::scaled_math::mul_ratio(after, reduction, current)
    } else {
        after - before
    };
    let w = ql_ad::ScaledJetCoeff::from_f64;
    let shares = w(existing);
    let dilution = shares * added / (shares + w(before)) / (shares + w(after));
    (added, dilution.to_f64())
}
