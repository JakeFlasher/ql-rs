#![feature(portable_simd)]
pub mod american;
pub mod bond;
pub mod equity;
pub mod legs;
pub mod options;
pub mod pde1d;
pub mod swap;
pub use american::*;
pub use bond::*;
pub use equity::*;
pub use legs::*;
pub use options::*;
pub use pde1d::*;
pub use swap::*;

pub mod overnight_coupon;
pub use overnight_coupon::*;

pub mod dated_ois;
pub use dated_ois::*;

pub mod overnight_future;
pub use overnight_future::*;

mod dated_swap_helper;
pub use overnight_coupon::OvernightMarket as IndexMarket;
pub use ql_curves::{CashflowDiscount, DatedCashflowError, SwapPayment, SwapValuationDates};
pub mod ibor_coupon;
pub use ibor_coupon::*;
pub mod dated_fra;
pub use dated_fra::*;
pub mod dated_ibor_swap;
pub use dated_ibor_swap::*;
pub mod ibor_stub;
pub use ibor_stub::*;

pub mod dated_equity_market;
pub use dated_equity_market::*;

pub mod cashflow_analytics;
pub use cashflow_analytics::*;
pub mod dated_bond_forward;
pub use dated_bond_forward::*;
pub mod dated_floating_bond;
pub use dated_floating_bond::*;
pub mod dated_swap_variants;
pub use dated_swap_variants::*;
pub mod dated_basis_swap;
pub use dated_basis_swap::*;
pub mod dated_equity_trs;
pub use dated_equity_trs::*;

#[inline]
pub(crate) fn all_finite(xs: &[f64]) -> bool {
    xs.iter().all(|value| value.is_finite())
}

#[inline]
pub(crate) fn all_normal_positive(xs: &[f64]) -> bool {
    xs.iter()
        .all(|value| value.is_finite() && *value >= f64::MIN_POSITIVE)
}

macro_rules! __check_report_field {
    ($valid:ident, $val:expr) => {
        if !$val.is_finite() {
            $valid = false;
        }
    };
    ($valid:ident, $val:expr, pos) => {
        if !$val.is_finite() || $val < f64::MIN_POSITIVE {
            $valid = false;
        }
    };
    ($valid:ident, $val:expr, gt0) => {
        if !$val.is_finite() || $val <= 0.0 {
            $valid = false;
        }
    };
    ($valid:ident, $val:expr, ge0) => {
        if !$val.is_finite() || $val < 0.0 {
            $valid = false;
        }
    };
    ($valid:ident, $val:expr, raw) => {};
}

macro_rules! checked_instrument_report {
    (
        $report_ty:ident {
            $( $field:ident $(: $value:expr)? $(=> $check:ident)? ),* $(,)?
        }
        $(, reject_if: |$r:pat_param| $reject:expr )?
        , err: $err:expr $(,)?
    ) => {{
        let report = $report_ty {
            $( $field $(: $value)?, )*
        };
        let mut valid = true;
        $(
            $crate::__check_report_field!(valid, report.$field $(, $check)?);
        )*
        $(
            let $r = &report;
            if $reject {
                valid = false;
            }
        )?
        if valid {
            Ok(report)
        } else {
            Err($err)
        }
    }};
}

pub(crate) use {__check_report_field, checked_instrument_report};

pub mod bond_income;
pub use bond_income::*;

pub mod futures_variation;
pub use futures_variation::*;

pub mod dated_treasury_future;
pub use dated_treasury_future::*;

pub mod cdi_benchmark;
pub use cdi_benchmark::*;

pub mod overnight_future_helper;
pub use overnight_future_helper::*;

pub mod time_basket;
pub use time_basket::*;
