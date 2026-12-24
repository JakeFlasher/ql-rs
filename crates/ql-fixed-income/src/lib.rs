pub mod callable_bond;
pub mod cat_bond;
pub mod coco_bond;
pub mod cococat;
pub mod convertible_bond;
pub mod mbs_and_cpi;
pub mod nss;
pub use callable_bond::*;
pub use cat_bond::*;
pub use coco_bond::*;
pub use cococat::*;
pub use convertible_bond::*;
pub use mbs_and_cpi::*;
pub use nss::*;
pub mod mbs_cmo_path_oas;
pub use mbs_cmo_path_oas::*;
pub mod mbs_cmo_stochastic;
pub use mbs_cmo_stochastic::{
    StochasticCmoReport, StochasticCmoTrancheKind, StochasticCmoTrancheReport,
    StochasticCmoTrancheSpec, StochasticMbsCmoError, StochasticMbsCmoSpec,
    solve_stochastic_cmo_tranche_oas, try_price_stochastic_cmo_waterfall,
};

pub mod dated_cpi_bond;
pub use dated_cpi_bond::*;

pub mod linker_real_yield;
pub use linker_real_yield::*;

pub mod dated_convertible;
pub use dated_convertible::*;

pub mod dated_cat;
pub use dated_cat::*;

pub mod fitted_bond_curve;
pub use fitted_bond_curve::*;

pub mod dated_cms_bond;
pub use dated_cms_bond::*;

#[inline]
pub(crate) fn smooth_pos<T: ql_ad::Real>(x: T, eps2: T) -> T {
    (x + (x * x + eps2).sqrt()) * 0.5
}

#[inline]
pub(crate) fn smooth_max<T: ql_ad::Real>(a: T, b: T, eps2: T) -> T {
    let d = a - b;
    (a + b + (d * d + eps2).sqrt()) * 0.5
}

#[inline]
pub(crate) fn smooth_min<T: ql_ad::Real>(a: T, b: T, eps2: T) -> T {
    let d = a - b;
    (a + b - (d * d + eps2).sqrt()) * 0.5
}

pub mod dated_cpi_swap;
pub use dated_cpi_swap::*;

pub mod dated_cpi_bond_helper;
pub use dated_cpi_bond_helper::*;

pub mod dated_bond_option;
pub use dated_bond_option::*;

pub mod dated_bond_trs_and_repo;
pub use dated_bond_trs_and_repo::*;

pub mod lgm_callable_and_bond_basket;
pub use lgm_callable_and_bond_basket::*;

pub mod stochastic_credit_callable_bond;
pub use stochastic_credit_callable_bond::*;
