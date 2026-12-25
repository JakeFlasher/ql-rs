#![feature(portable_simd)]
pub mod asian;
pub mod autocallable;
pub mod barrier;
pub mod basket_rainbow;
pub mod choi_basket;
pub mod cliquet_extensible;
pub mod compound;
pub mod double_barrier;
pub mod lookback;
pub mod quanto_chooser;
pub mod variance_swap;
pub use asian::*;
pub use autocallable::*;
pub use barrier::*;
pub use basket_rainbow::*;
pub use choi_basket::*;
pub use cliquet_extensible::*;
pub use compound::*;
pub use double_barrier::*;
pub use lookback::*;
pub use quanto_chooser::*;
pub use variance_swap::*;

pub mod parisian;
pub use parisian::*;
pub mod ctmc_parisian;
pub use ctmc_parisian::*;
pub mod discrete_div_timer;
pub use discrete_div_timer::*;

pub mod cash_dividend_european;
pub use cash_dividend_european::*;
pub mod dated_equity_decision;
pub use dated_equity_decision::*;
pub mod dated_heston_forward_start;
pub use dated_heston_forward_start::*;
pub mod dated_heston_cliquet;
pub use dated_heston_cliquet::*;
pub mod dated_heston_asian;
pub use dated_heston_asian::*;
pub mod dated_heston_arithmetic_asian;
pub use dated_heston_arithmetic_asian::*;
pub mod equity_decision_law;
pub use equity_decision_law::*;

pub mod qd_american;
pub use qd_american::*;
pub mod digital_american;
pub use digital_american::*;
pub mod analytic_barriers_ext;
pub use analytic_barriers_ext::*;
pub mod partial_lookback_margrabe;
pub use partial_lookback_margrabe::*;

pub mod dated_mountain;
pub use dated_mountain::*;
pub mod dated_mountain_value;
pub use dated_mountain_value::*;

pub mod dated_variance_swap;
pub use dated_variance_swap::*;
pub mod dated_quanto;
pub use dated_quanto::*;

pub mod dated_barrier_ext;
pub use dated_barrier_ext::*;
pub mod dated_lookback;
pub use dated_lookback::*;
pub mod spread_engines;
pub use spread_engines::*;

pub mod holder_extensible;
pub use holder_extensible::*;

pub mod dated_forward_quanto_vanilla;
pub use dated_forward_quanto_vanilla::*;

pub mod pairwise_var_and_outperformance;
pub use pairwise_var_and_outperformance::*;

pub mod accumulator_and_tarf;
pub use accumulator_and_tarf::*;

pub mod worstof_resettable_fva_and_autohedge;
pub use worstof_resettable_fva_and_autohedge::*;

pub mod lsc_dispersion_and_autocall;
pub use lsc_dispersion_and_autocall::*;
