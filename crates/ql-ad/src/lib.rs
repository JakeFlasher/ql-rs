#![feature(portable_simd)]
pub mod dual;
pub mod ift;
pub mod scalar;
pub mod tape;
pub use dual::*;
pub use ift::*;
pub use scalar::*;
pub use tape::*;

pub mod checkpointing;
pub use checkpointing::*;

mod products;
pub use products::sum_products;
