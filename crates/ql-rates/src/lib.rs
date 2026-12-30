#![feature(portable_simd)]
pub mod capfloor;
pub mod cheyette;
pub mod cheyette_smile_and_rfr;
pub mod cms;
pub mod cms_spread;
pub mod g2;
pub mod lmm;
pub mod market_model;
use ql_math::quadrature;
pub mod rfr;
pub mod swaption;
pub use capfloor::*;
pub use cheyette::*;
pub use cheyette_smile_and_rfr::*;
pub use cms::*;
pub use cms_spread::*;
pub use g2::*;
pub use lmm::*;
pub use market_model::*;
pub use rfr::*;
pub use swaption::*;
pub mod g2_cheyette_fft_and_hybrid;
pub use g2_cheyette_fft_and_hybrid::*;

pub use ql_vol::{OptionletError, OptionletModel};

pub mod dated_capfloor;
pub use dated_capfloor::*;

pub mod dated_optionlet_strip;
pub use dated_optionlet_strip::*;

pub mod optionlet_surface;
pub use optionlet_surface::*;
pub mod market_cap_strip;
pub use market_cap_strip::*;

pub mod dated_overnight_option;
pub use dated_overnight_option::*;
pub mod local_rfr_midpoint;
pub use local_rfr_midpoint::*;
pub mod local_rfr_joint;
pub use local_rfr_joint::*;
pub mod dated_joint_overnight;
pub use dated_joint_overnight::*;

pub mod overnight_cap_strip;
pub use overnight_cap_strip::*;

pub mod dated_swaption;
pub use dated_swaption::*;
pub mod dated_swaption_surface;
pub use dated_swaption_surface::*;

mod gaussian_spline;
mod swaption_grid;

pub mod dated_swap_index;
pub use dated_swap_index::*;

pub mod dated_swaption_cube;
pub use dated_swaption_cube::*;

pub mod dated_hw_swaption;
pub use dated_hw_swaption::*;

pub mod dated_g2_swaption;
pub use dated_g2_swaption::*;
pub mod dated_sabr_swaption;
pub use dated_sabr_swaption::*;

pub mod dated_hw_calibration;
pub use dated_hw_calibration::*;

pub mod dated_cms;
pub use dated_cms::*;

pub mod dated_hagan_cms;
pub use dated_hagan_cms::*;
pub mod hagan_shift;
pub use hagan_shift::*;

pub mod dated_callable_bond;
pub use dated_callable_bond::*;
pub mod cms_spread_law;
pub use cms_spread_law::*;
pub mod dated_cms_spread;
pub use dated_cms_spread::*;
pub mod dated_callable_oas;
pub use dated_callable_oas::*;
mod conditional_callable;
pub mod dated_asset_swap;
pub use dated_asset_swap::*;

mod callable_cells;

pub mod dated_tenor_vol;
pub use dated_tenor_vol::*;

pub mod dated_optionlet_stripper2;
pub use dated_optionlet_stripper2::*;

pub mod dated_cms_market;
pub use dated_cms_market::*;

pub mod dated_gsr;
pub use dated_gsr::*;

pub mod dated_nonstandard_swaption;
pub use dated_nonstandard_swaption::*;

pub mod dated_structured_coupons;
pub use dated_structured_coupons::*;

pub(crate) fn positive_period_months(p: ql_time::Period) -> Option<i32> {
    let m = match p {
        ql_time::Period::Months(n) => Some(n),
        ql_time::Period::Years(n) => n.checked_mul(12),
        ql_time::Period::Frequency(n, f) => {
            let fm = f.months();
            (fm > 0).then(|| n.checked_mul(fm)).flatten()
        }
        _ => None,
    };
    m.filter(|&n| n >= 1)
}

// A coupon fixing is required before today, optional today and
// unavailable after today, independently of the model time convention.
pub(crate) fn observed_fixing<T, E>(
    fixing_date: ql_time::Date,
    as_of: ql_time::Date,
    fixing: Option<T>,
    missing: E,
) -> Result<Option<T>, E> {
    match fixing_date.cmp(&as_of) {
        std::cmp::Ordering::Less => fixing.map(Some).ok_or(missing),
        std::cmp::Ordering::Equal => Ok(fixing),
        std::cmp::Ordering::Greater => Ok(None),
    }
}

#[inline]
pub(crate) fn checked_discount_factor<T: ql_ad::Real, E>(
    curve: &(impl ql_curves::YieldTermStructure<T> + ?Sized),
    t: f64,
    label: &'static str,
    on_date: fn(&'static str) -> E,
    on_num: fn(&'static str) -> E,
) -> Result<T, E> {
    if !t.is_finite() || t < 0.0 {
        return Err(on_date(label));
    }
    let df = curve.discount_factor(t);
    if !df.all_lanes_finite() || df.val() <= 0.0 {
        return Err(on_num(label));
    }
    Ok(df)
}

pub mod dated_treasury_quality;
pub use dated_treasury_quality::*;

pub mod dated_treasury_physical;
pub use dated_treasury_physical::*;

pub mod dated_markov_functional;
pub use dated_markov_functional::*;

pub mod gaussian1d_capfloor;
pub use gaussian1d_capfloor::*;

pub mod dated_callable_engines;
pub use dated_callable_engines::*;

pub mod fd_swaption_engines;
pub use fd_swaption_engines::*;

pub mod stripped_and_sticky_ratchet;
pub use stripped_and_sticky_ratchet::*;

pub mod sub_periods_coupon;
pub use sub_periods_coupon::*;

pub mod flexi_and_bgs;
pub use flexi_and_bgs::*;

pub mod dsf_cdi_and_cms_tsr;
pub use dsf_cdi_and_cms_tsr::*;

pub mod multileg_lgm_solvers;
pub use multileg_lgm_solvers::*;

pub mod average_ois_and_bma;
pub use average_ois_and_bma::*;

pub mod knockout_swap_and_rate_digital;
pub use knockout_swap_and_rate_digital::*;

mod smile_calibration;
mod sv_cheyette;
pub mod sv_cheyette_swaption_cms;
pub use sv_cheyette_swaption_cms::*;

pub mod rfr_spike_hike;
pub use rfr_spike_hike::*;

pub mod fmm_rfr_sv;
pub use fmm_rfr_sv::*;

pub mod qg2f_sv_cms_bermudan;
pub use qg2f_sv_cms_bermudan::*;
