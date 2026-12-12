//! Single-barrier pricing engines, wide-precision AD Greeks, static replication,
//! discrete/curved monitoring corrections, and Levy/PDE barrier approximations.

pub use ql_instruments::{BarrierType, OptionType};

mod discrete_and_curved;
mod levy_and_pde_barriers;
mod replication_and_lookback;
mod wide_jet_core;

pub use discrete_and_curved::*;
pub use levy_and_pde_barriers::*;
pub use replication_and_lookback::*;
pub use wide_jet_core::*;
