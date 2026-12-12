//! Convertible bond lattice, PDE/PIDE, dilution/reset, and credit-split valuation models.

mod credit_and_oas_models;
mod dilution_and_resettable;
mod jump_diffusion_pide;
mod tf_and_afv_pde;

pub use credit_and_oas_models::*;
pub use dilution_and_resettable::*;
pub use jump_diffusion_pide::*;
pub use tf_and_afv_pde::*;

pub(crate) use tf_and_afv_pde::{
    TridiagonalFactors, annuity, assert_finite, assert_nonnegative, assert_positive,
    check_coupon_times, coupon_step_table, diffusion_stencil, ex_coupon_accrued_interest,
    tf_step_discounts, validate_coupon_times, validated_crr_step,
};
