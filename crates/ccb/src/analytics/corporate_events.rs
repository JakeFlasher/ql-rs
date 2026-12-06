//! M&A restructuring, follow-on offerings, buybacks, equity incentives, make-whole changes, escrow burn, dividend anti-dilution, and accounting analytics.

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
