//! A-H dual-listed parity, cross-border QFII/TRS/SBLC, BSE/NEEQ transfer and custodial tiers, ETF/futures basis, and primary listing lifecycle analytics.

use super::common::validated_bridge as listing_bridge;

mod ah_cross_border;
mod delisting_and_transfer_boards;
mod etf_futures_and_derivatives_basis;
mod listing_unlock_and_allotment_arb;
mod primary_placement_and_underwriting;

pub use ah_cross_border::*;
pub use delisting_and_transfer_boards::*;
pub use etf_futures_and_derivatives_basis::*;
pub use listing_unlock_and_allotment_arb::*;
pub use primary_placement_and_underwriting::*;

// Keep small signed cash or carry differences when larger legs offset.
fn signed_sum<const N: usize>(terms: [f64; N]) -> f64 {
    let one = ql_ad::ScaledJetCoeff::from_f64(1.);
    <f64 as ql_ad::Real>::sum_products(&terms.map(|x| (one, [x])))
}
