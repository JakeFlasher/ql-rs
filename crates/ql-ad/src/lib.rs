#![feature(min_specialization, portable_simd)]
pub mod dual;
pub mod ift;
pub mod jet;
pub mod scalar;
pub mod tape;
pub mod transport;
pub use dual::*;
pub use ift::*;
pub use jet::Jet1;
pub use scalar::*;
pub use tape::*;
pub use transport::*;

pub mod checkpointing;
pub use checkpointing::*;

mod products;
pub use products::sum_products;
