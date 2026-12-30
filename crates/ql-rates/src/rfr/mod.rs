//! Backward-looking risk-free-rate (RFR) caplets, Willems effective SABR,
//! Turfus sinh-OU caplets, and Fontana CIR++ SOFR futures.
pub mod cirpp_futures;
pub mod sinh_ou_turfus;
pub mod willems_and_fmm;

pub use cirpp_futures::*;
pub use sinh_ou_turfus::*;
pub use willems_and_fmm::*;

/// Keep all three factors when either intermediate product leaves the normal range.
pub(crate) fn overnight_amount<T: ql_ad::Real>(rate: T, accrual: f64, notional: f64) -> T {
    let scale = accrual * notional;
    if scale.is_normal() {
        rate * scale
    } else {
        ql_ad::sum_products(&[(ql_ad::ScaledJetCoeff::from_f64(accrual) * notional, [rate])])
    }
}
