//! Portfolio allocation, covariance shrinkage, Bayesian views, factor alpha, and strategic asset choice.

mod alpha_factors_and_characteristics;
mod bayesian_and_views;
mod dynamic_and_strategic_allocation;
mod hierarchical_and_covariance_shrinkage;
mod markowitz_and_risk_budgeting;

pub use alpha_factors_and_characteristics::*;
pub use bayesian_and_views::*;
pub use dynamic_and_strategic_allocation::*;
pub use hierarchical_and_covariance_shrinkage::*;
pub use markowitz_and_risk_budgeting::*;

pub(crate) use hierarchical_and_covariance_shrinkage::{
    correlation_profile_distances, ledoit_wolf_intensity, single_link_order,
};
pub(crate) use markowitz_and_risk_budgeting::{
    CovarianceFactors, checked_dense_solve, hedge_factors, smooth_cvar_threshold, smooth_hinge,
    validate_covariance,
};
