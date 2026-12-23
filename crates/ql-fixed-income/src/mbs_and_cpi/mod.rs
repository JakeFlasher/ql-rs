//! Agency MBS, CMO waterfalls, structural mortgage prepayment/OAS models,
//! CPI/TIPS inflation bonds, Treasury futures, and fixed-income spread analytics.

mod cpi;
mod mbs;
mod mbs_structural;

pub use cpi::*;
pub use mbs::*;
pub use mbs_structural::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixedIncomeError {
    InvalidInput,
    SolverFailed,
}
