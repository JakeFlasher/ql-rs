//! Dated forward and repo contracts on [`DatedFixedBond`] (`ql/instruments/bondforward.cpp`,
//! `ql/instruments/forward.cpp`).
//!
//! Currency values (`spot_value`, `spot_income`, `forward_value`, `npv`) are in notional currency
//! units, while `dirty_forward_price` and `clean_forward_price` are quoted per 100 remaining face
//! at `underlying_settlement_date`. When bond notional is 100 and spot settles at the curve
//! reference date, currency and per-100 values coincide with `QuantLib::BondForward`.

use crate::{DatedBondPrice, DatedFixedBond, DatedFixedBondError, FraSide, YieldCashflow};
use ql_ad::Real;
use ql_curves::{Compounding, DatedCashflowError, InterestRateError, YieldTermStructure};
use ql_time::{Date, DayCounter};
use thiserror::Error;

mod projected;
pub use projected::{
    BondForwardQuote, ProjectedBondForward, ProjectedBondForwardError, ProjectedBondForwardValue,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BondForwardSide {
    Long,
    Short,
}

impl From<FraSide> for BondForwardSide {
    fn from(side: FraSide) -> Self {
        match side {
            FraSide::Long => Self::Long,
            FraSide::Short => Self::Short,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Error)]
pub enum DatedBondForwardError {
    #[error("invalid forward value, delivery, or underlying settlement dates")]
    InvalidDates,
    #[error("non-finite forward price, strike, discount factor, or cash amount")]
    NonFinite,
    #[error(
        "implied repo inversion requires positive spot/forward dirty prices and positive tenor"
    )]
    InvalidRepoTarget,
    #[error("no finite unique implied repo rate or requested accuracy not attained")]
    NoImpliedRepoRate,
    #[error(transparent)]
    Bond(#[from] DatedFixedBondError),
    #[error(transparent)]
    Rate(#[from] InterestRateError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DatedBondForwardValuation<T: Real = f64> {
    /// PV at `npv_date` of the spot bond settled on `value_date` (currency units).
    pub spot_value: T,
    /// Retained coupons/principal valued at spot settlement on the income
    /// curve, then expressed at `npv_date` using the same repo units as spot.
    pub spot_income: T,
    /// Spot less retained income carried from value date to maturity, in currency units.
    pub forward_value: T,
    /// Dirty forward price per 100 remaining face at `underlying_settlement_date`.
    pub dirty_forward_price: T,
    /// Clean forward price per 100 remaining face at `underlying_settlement_date`.
    pub clean_forward_price: T,
    /// Forward contract NPV at `npv_date` in currency units against the supplied strike.
    pub npv: T,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DatedBondForward {
    bond: DatedFixedBond,
    contract: ProjectedBondForward,
    spot_face: f64,
    delivery_face: f64,
    delivery_accrued_per_100: f64,
}

use crate::bond_income::{entitled_on_bond, owned_on};

macro_rules! bond_forward_getters {
    ($($name:ident),+ $(,)?) => {
        $(
            pub fn $name<
                T: Real,
                B: YieldTermStructure<T> + ?Sized,
                R: YieldTermStructure<T> + ?Sized,
                I: YieldTermStructure<T> + ?Sized,
            >(
                &self,
                bond_discount: &B,
                bond_clock: &DayCounter,
                repo_discount: &R,
                repo_clock: &DayCounter,
                income_discount: &I,
                income_clock: &DayCounter,
            ) -> Result<T, DatedBondForwardError> {
                Ok(self
                    .forward_valuation(
                        bond_discount,
                        bond_clock,
                        repo_discount,
                        repo_clock,
                        income_discount,
                        income_clock,
                    )?
                    .$name)
            }
        )+
    };
}

impl DatedBondForward {
    /// Construct a bond forward settling spot on `value_date` and delivering on `maturity_date`.
    /// If `underlying_settlement_date` is `None`, the delivered bond settles on `maturity_date`.
    pub fn try_new(
        bond: DatedFixedBond,
        value_date: Date,
        maturity_date: Date,
        underlying_settlement_date: Option<Date>,
    ) -> Result<Self, DatedBondForwardError> {
        let contract =
            ProjectedBondForward::try_new(value_date, maturity_date, underlying_settlement_date)?;
        let underlying_settlement_date = contract.underlying_settlement_date();
        let spot_face = bond.outstanding_face(value_date)?;
        let delivery_face = bond.outstanding_face(underlying_settlement_date)?;
        let delivery_accrued_per_100 = bond.accrued_per_100(underlying_settlement_date)?;
        Ok(Self {
            bond,
            contract,
            spot_face,
            delivery_face,
            delivery_accrued_per_100,
        })
    }

    pub fn bond(&self) -> &DatedFixedBond {
        &self.bond
    }
    pub fn value_date(&self) -> Date {
        self.contract.value_date()
    }
    pub fn maturity_date(&self) -> Date {
        self.contract.maturity_date()
    }
    pub fn underlying_settlement_date(&self) -> Date {
        self.contract.underlying_settlement_date()
    }
    pub fn spot_outstanding_face(&self) -> f64 {
        self.spot_face
    }
    pub fn delivery_outstanding_face(&self) -> f64 {
        self.delivery_face
    }
    pub fn delivery_accrued_per_100(&self) -> f64 {
        self.delivery_accrued_per_100
    }

    /// Intermediate bond cashflows entitled at `value_date` that detach or pay on or before
    /// `underlying_settlement_date`.
    pub fn intermediate_income_flows(&self) -> impl Iterator<Item = &YieldCashflow<f64>> {
        let v = self.value_date();
        let u = self.underlying_settlement_date();
        self.bond
            .cashflows()
            .iter()
            .filter(move |f| entitled_on_bond(f, v) && !entitled_on_bond(f, u))
    }

    fn legacy_value<T: Real>(
        &self,
        v: ProjectedBondForwardValue<T>,
    ) -> Result<DatedBondForwardValuation<T>, DatedBondForwardError> {
        let clean_forward_price = v.dirty_forward_price - self.delivery_accrued_per_100;
        if !clean_forward_price.all_lanes_finite() {
            return Err(DatedBondForwardError::NonFinite);
        }
        Ok(DatedBondForwardValuation {
            spot_value: v.spot_value,
            spot_income: v.spot_income,
            forward_value: v.forward_value,
            dirty_forward_price: v.dirty_forward_price,
            clean_forward_price,
            npv: v.npv,
        })
    }

    /// Price the bond forward from an explicit spot bond clean/dirty quote on `value_date`,
    /// a forward/repo discount curve, and an income discount curve, discounted to `npv_date`.
    #[allow(clippy::too_many_arguments)]
    pub fn price_from_spot_quote<
        T: Real,
        R: YieldTermStructure<T> + ?Sized,
        I: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        side: impl Into<BondForwardSide>,
        strike: DatedBondPrice<T>,
        spot_quote: DatedBondPrice<T>,
        repo_discount: &R,
        repo_clock: &DayCounter,
        income_discount: &I,
        income_clock: &DayCounter,
        npv_date: Option<Date>,
    ) -> Result<DatedBondForwardValuation<T>, DatedBondForwardError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let v = self
                .contract
                .price_from_spot_quote(
                    &mut &self.bond,
                    side.into(),
                    BondForwardQuote::Nominal(strike),
                    BondForwardQuote::Nominal(spot_quote),
                    repo_discount,
                    repo_clock,
                    income_discount,
                    income_clock,
                    npv_date,
                )
                .map_err(fixed_error)?;
            self.legacy_value(v)
        })
    }

    /// Price the bond forward when the underlying spot bond is valued on `bond_discount`,
    /// intermediate coupons on `income_discount`, and the forward payoff on `repo_discount`.
    #[allow(clippy::too_many_arguments)]
    pub fn price_multi_curve<
        T: Real,
        B: YieldTermStructure<T> + ?Sized,
        R: YieldTermStructure<T> + ?Sized,
        I: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        side: impl Into<BondForwardSide>,
        strike: DatedBondPrice<T>,
        bond_discount: &B,
        bond_clock: &DayCounter,
        repo_discount: &R,
        repo_clock: &DayCounter,
        income_discount: &I,
        income_clock: &DayCounter,
        npv_date: Option<Date>,
    ) -> Result<DatedBondForwardValuation<T>, DatedBondForwardError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let v = self
                .contract
                .price_multi_curve(
                    &mut &self.bond,
                    side.into(),
                    BondForwardQuote::Nominal(strike),
                    bond_discount,
                    bond_clock,
                    repo_discount,
                    repo_clock,
                    income_discount,
                    income_clock,
                    npv_date,
                )
                .map_err(fixed_error)?;
            self.legacy_value(v)
        })
    }

    /// Single-curve valuation (`bond_discount == repo_discount == income_discount`) at
    /// `discount.reference_date()`.
    pub fn price<T: Real, D: YieldTermStructure<T> + ?Sized>(
        &self,
        side: impl Into<BondForwardSide>,
        strike: DatedBondPrice<T>,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<DatedBondForwardValuation<T>, DatedBondForwardError> {
        self.price_multi_curve(
            side,
            strike,
            discount,
            discount_clock,
            discount,
            discount_clock,
            discount,
            discount_clock,
            None,
        )
    }

    pub fn spot_value<
        T: Real,
        B: YieldTermStructure<T> + ?Sized,
        R: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        bond_discount: &B,
        bond_clock: &DayCounter,
        repo_discount: &R,
        repo_clock: &DayCounter,
        npv_date: Option<Date>,
    ) -> Result<T, DatedBondForwardError> {
        Ok(self
            .price_multi_curve(
                BondForwardSide::Long,
                DatedBondPrice::Dirty(T::zero()),
                bond_discount,
                bond_clock,
                repo_discount,
                repo_clock,
                repo_discount,
                repo_clock,
                npv_date,
            )?
            .spot_value)
    }

    fn forward_valuation<
        T: Real,
        B: YieldTermStructure<T> + ?Sized,
        R: YieldTermStructure<T> + ?Sized,
        I: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        bond_discount: &B,
        bond_clock: &DayCounter,
        repo_discount: &R,
        repo_clock: &DayCounter,
        income_discount: &I,
        income_clock: &DayCounter,
    ) -> Result<DatedBondForwardValuation<T>, DatedBondForwardError> {
        self.price_multi_curve(
            BondForwardSide::Long,
            DatedBondPrice::Dirty(T::zero()),
            bond_discount,
            bond_clock,
            repo_discount,
            repo_clock,
            income_discount,
            income_clock,
            None,
        )
    }

    bond_forward_getters!(forward_value, dirty_forward_price, clean_forward_price);

    #[allow(clippy::too_many_arguments)]
    pub fn npv<
        T: Real,
        B: YieldTermStructure<T> + ?Sized,
        R: YieldTermStructure<T> + ?Sized,
        I: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        side: impl Into<BondForwardSide>,
        strike: DatedBondPrice<T>,
        bond_discount: &B,
        bond_clock: &DayCounter,
        repo_discount: &R,
        repo_clock: &DayCounter,
        income_discount: &I,
        income_clock: &DayCounter,
        npv_date: Option<Date>,
    ) -> Result<T, DatedBondForwardError> {
        Ok(self
            .price_multi_curve(
                side,
                strike,
                bond_discount,
                bond_clock,
                repo_discount,
                repo_clock,
                income_discount,
                income_clock,
                npv_date,
            )?
            .npv)
    }

    /// Solve for the flat repo rate `r` (under `day_counter` and `compounding`) from `value_date`
    /// to `maturity_date` such that discounting both the target forward delivery proceeds and all
    /// intermediate bond coupons at `r` reproduces `spot_price` on `value_date`.
    ///
    /// Uses pole-aware bracketing + Brent + safeguarded Newton polish and lifts exact `Dual`/`Dual2`
    /// quote sensitivities via the implicit function theorem.
    pub fn implied_repo_rate<T: Real>(
        &self,
        spot_price: DatedBondPrice<T>,
        forward_price: DatedBondPrice<T>,
        day_counter: DayCounter,
        compounding: Compounding,
    ) -> Result<T, DatedBondForwardError> {
        self.contract
            .implied_repo_rate(
                &mut &self.bond,
                BondForwardQuote::Nominal(spot_price),
                BondForwardQuote::Nominal(forward_price),
                day_counter,
                compounding,
            )
            .map_err(fixed_error)
    }

    /// Closed-form implied yield when intermediate income PV at `value_date` is held fixed
    /// on a supplied `income_discount` curve, matching `QuantLib::Forward::impliedYield`.
    pub fn implied_yield_with_income<T: Real, I: YieldTermStructure<T> + ?Sized>(
        &self,
        spot_price: DatedBondPrice<T>,
        forward_price: DatedBondPrice<T>,
        income_discount: &I,
        income_clock: &DayCounter,
        day_counter: DayCounter,
        compounding: Compounding,
    ) -> Result<T, DatedBondForwardError> {
        self.contract
            .implied_yield_with_income(
                &mut &self.bond,
                BondForwardQuote::Nominal(spot_price),
                BondForwardQuote::Nominal(forward_price),
                income_discount,
                income_clock,
                day_counter,
                compounding,
            )
            .map_err(fixed_error)
    }
}

fn fixed_error(e: ProjectedBondForwardError<DatedFixedBondError>) -> DatedBondForwardError {
    match e {
        ProjectedBondForwardError::Source(e) => e.into(),
        ProjectedBondForwardError::Forward(e) => e,
        ProjectedBondForwardError::InvalidScale => DatedBondForwardError::NonFinite,
        ProjectedBondForwardError::UnsupportedRealQuote
        | ProjectedBondForwardError::UnbookedSpot => DatedBondForwardError::InvalidDates,
    }
}
