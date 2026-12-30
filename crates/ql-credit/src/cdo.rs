//! Structured-credit loss models.
//!
//! The implementations in this module deliberately keep the quadrature nodes
//! in `f64` (the integration measure is deterministic) while evaluating all
//! model parameters and loss amounts in `T`.  This makes the routines useful
//! for both ordinary pricing and forward/reverse automatic differentiation.

mod affine_and_hawkes;
mod basket_and_copula;
mod lhp_and_base_corr;
mod macro_and_structural_cdo;
mod nig;

pub use affine_and_hawkes::*;
pub use basket_and_copula::*;
pub(crate) use lhp_and_base_corr::vasicek_lhp_closed_form_base_tranche_loss_with_lgd;
pub use lhp_and_base_corr::*;
pub use macro_and_structural_cdo::*;
pub use nig::*;
