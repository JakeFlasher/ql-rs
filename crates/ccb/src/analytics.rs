//! Convertible-bond domain analytics, relative-value signals, portfolio rotation,
//! corporate-event adjustments, cross-market parity, structured pledge/credit
//! waterfalls, and market-microstructure governance metrics.
//!
//! Each domain submodule is re-exported at `ccb::analytics::*` and `ccb::*` so
//! all public types, struct fields, signatures, and numerical outputs remain
//! identical while keeping domain responsibilities cleanly separated.

mod common;

/// Conditional call, put-protection, multi-stage downward-reset, commitment-window,
/// and maturity/forfeiture clause analytics.
pub mod clause_redemption_reset;

/// M&A restructuring, follow-on offerings, share buybacks, equity incentives,
/// make-whole fundamental changes, escrow burn, and bifurcation accounting.
pub mod corporate_events;

/// A-H dual-listed parity, cross-border QFII/TRS/SBLC, BSE/NEEQ transfer and
/// custodial tiers, ETF/futures basis, and primary listing lifecycle analytics.
pub mod cross_market_listing;

/// Market-maker quote obligations, DMA price-cage latency, intraday order-book
/// execution, margin/lending rules, bondholder governance, Campisi Greeks, and odd-lot conversion.
pub mod microstructure_governance;

/// Exchangeable-bond pledge coverage and trust maintenance, NAFMII CRMW, SPT CBO
/// waterfalls, split ratings, PBOC SFISF, repo haircuts, and credit recovery analytics.
pub mod pledge_credit_structured;

/// Lifecycle quadrant rotation, index attribution, multifactor alpha,
/// core-satellite/barbell/CPPI, and institutional mandate allocation analytics.
pub mod portfolio_rotation;

/// Parity, clean/dirty accrual, yield/three-line safety, double-low ranking,
/// GARCH volatility, and unified contract bridge analytics.
pub mod relative_value;

pub use clause_redemption_reset::*;
pub use corporate_events::*;
pub use cross_market_listing::*;
pub use microstructure_governance::*;
pub use pledge_credit_structured::*;
pub use portfolio_rotation::*;
pub use relative_value::*;
