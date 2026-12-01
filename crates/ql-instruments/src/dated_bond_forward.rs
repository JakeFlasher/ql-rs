//! Dated forward and repo contracts on [`DatedFixedBond`] (`ql/instruments/bondforward.cpp`,
//! `ql/instruments/forward.cpp`).
//!
//! Currency values (`spot_value`, `spot_income`, `forward_value`, `npv`) are in notional currency
//! units, while `dirty_forward_price` and `clean_forward_price` are quoted per 100 remaining face
//! at `underlying_settlement_date`. When bond notional is 100 and spot settles at the curve
//! reference date, currency and per-100 values coincide with `QuantLib::BondForward`.

use crate::{DatedBondPrice, DatedFixedBond, DatedFixedBondError, FraSide, YieldCashflow};
use ql_ad::{Dual2, Real, try_ift_lift_1d};
use ql_curves::{
    CashflowDiscount, Compounding, DatedCashflowError, InterestRate, InterestRateError,
    YieldTermStructure,
};
use ql_math::{brent_solve, newton_solve};
use ql_time::{Date, DayCounter};
use thiserror::Error;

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
    /// PV at `npv_date` of entitled intermediate bond cashflows before delivery (currency units).
    pub spot_income: T,
    /// Forward contract value at `maturity_date` in currency units: `(spot_value - spot_income) / D(maturity)`.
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
    value_date: Date,
    maturity_date: Date,
    underlying_settlement_date: Date,
    spot_face: f64,
    delivery_face: f64,
    delivery_accrued_per_100: f64,
}

#[inline]
fn entitled_on_bond(flow: &YieldCashflow<f64>, settlement: Date) -> bool {
    flow.payment_date > settlement
        && flow
            .coupon
            .and_then(|c| c.ex_coupon_date)
            .is_none_or(|ex| ex > settlement)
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
        let underlying_settlement_date = underlying_settlement_date.unwrap_or(maturity_date);
        if maturity_date < value_date || underlying_settlement_date < maturity_date {
            return Err(DatedBondForwardError::InvalidDates);
        }
        let spot_face = bond.outstanding_face(value_date)?;
        let delivery_face = bond.outstanding_face(underlying_settlement_date)?;
        let delivery_accrued_per_100 = bond.accrued_per_100(underlying_settlement_date)?;
        Ok(Self {
            bond,
            value_date,
            maturity_date,
            underlying_settlement_date,
            spot_face,
            delivery_face,
            delivery_accrued_per_100,
        })
    }

    pub fn bond(&self) -> &DatedFixedBond {
        &self.bond
    }
    pub fn value_date(&self) -> Date {
        self.value_date
    }
    pub fn maturity_date(&self) -> Date {
        self.maturity_date
    }
    pub fn underlying_settlement_date(&self) -> Date {
        self.underlying_settlement_date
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
        let v = self.value_date;
        let u = self.underlying_settlement_date;
        self.bond
            .cashflows()
            .iter()
            .filter(move |f| entitled_on_bond(f, v) && !entitled_on_bond(f, u))
    }

    fn spot_settlement_value_from_curve<T: Real, B: YieldTermStructure<T> + ?Sized>(
        &self,
        bond_discount: &B,
        bond_clock: &DayCounter,
    ) -> Result<T, DatedBondForwardError> {
        if self.value_date < bond_discount.reference_date() {
            return Err(DatedBondForwardError::InvalidDates);
        }
        let disc = CashflowDiscount::new(bond_discount, bond_clock, self.value_date)?;
        let mut pv = T::zero();
        for flow in self.bond.cashflows() {
            if entitled_on_bond(flow, self.value_date) {
                pv += disc.at(flow.payment_date)? * flow.amount;
            }
        }
        pv.all_lanes_finite()
            .then_some(pv)
            .ok_or(DatedBondForwardError::NonFinite)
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
        let spot_dirty = match spot_quote {
            DatedBondPrice::Clean(p) => p + self.bond.accrued_per_100(self.value_date)?,
            DatedBondPrice::Dirty(p) => p,
        };
        if !spot_dirty.all_lanes_finite() {
            return Err(DatedBondForwardError::NonFinite);
        }
        let spot_settlement_val = spot_dirty * (self.spot_face / 100.0);
        self.price_from_settlement_value(
            side.into(),
            strike,
            spot_settlement_val,
            repo_discount,
            repo_clock,
            income_discount,
            income_clock,
            npv_date,
        )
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
        let spot_settlement_val =
            self.spot_settlement_value_from_curve(bond_discount, bond_clock)?;
        self.price_from_settlement_value(
            side.into(),
            strike,
            spot_settlement_val,
            repo_discount,
            repo_clock,
            income_discount,
            income_clock,
            npv_date,
        )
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

    pub fn forward_value<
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
            .price_multi_curve(
                BondForwardSide::Long,
                DatedBondPrice::Dirty(T::zero()),
                bond_discount,
                bond_clock,
                repo_discount,
                repo_clock,
                income_discount,
                income_clock,
                None,
            )?
            .forward_value)
    }

    pub fn dirty_forward_price<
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
            .price_multi_curve(
                BondForwardSide::Long,
                DatedBondPrice::Dirty(T::zero()),
                bond_discount,
                bond_clock,
                repo_discount,
                repo_clock,
                income_discount,
                income_clock,
                None,
            )?
            .dirty_forward_price)
    }

    pub fn clean_forward_price<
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
            .price_multi_curve(
                BondForwardSide::Long,
                DatedBondPrice::Dirty(T::zero()),
                bond_discount,
                bond_clock,
                repo_discount,
                repo_clock,
                income_discount,
                income_clock,
                None,
            )?
            .clean_forward_price)
    }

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

    #[allow(clippy::too_many_arguments)]
    fn price_from_settlement_value<
        T: Real,
        R: YieldTermStructure<T> + ?Sized,
        I: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        side: BondForwardSide,
        strike: DatedBondPrice<T>,
        spot_settlement_val: T,
        repo_discount: &R,
        repo_clock: &DayCounter,
        income_discount: &I,
        income_clock: &DayCounter,
        npv_date: Option<Date>,
    ) -> Result<DatedBondForwardValuation<T>, DatedBondForwardError> {
        let npv_date = npv_date.unwrap_or_else(|| repo_discount.reference_date());
        if self.value_date < repo_discount.reference_date()
            || self.value_date < income_discount.reference_date()
            || npv_date < repo_discount.reference_date()
            || npv_date < income_discount.reference_date()
        {
            return Err(DatedBondForwardError::InvalidDates);
        }
        let dirty_strike_per_100 = match strike {
            DatedBondPrice::Clean(k) => k + self.delivery_accrued_per_100,
            DatedBondPrice::Dirty(k) => k,
        };
        if !spot_settlement_val.all_lanes_finite() || !dirty_strike_per_100.all_lanes_finite() {
            return Err(DatedBondForwardError::NonFinite);
        }

        let repo_disc = CashflowDiscount::new(repo_discount, repo_clock, npv_date)?;
        let inc_disc = CashflowDiscount::new(income_discount, income_clock, npv_date)?;
        let df_value = repo_disc.at(self.value_date)?;
        let df_maturity = repo_disc.at(self.maturity_date)?;

        let spot_value = spot_settlement_val * df_value;
        let mut spot_income = T::zero();
        for flow in self.intermediate_income_flows() {
            spot_income += inc_disc.at(flow.payment_date)? * flow.amount;
        }
        let forward_value = (spot_value - spot_income) / df_maturity;
        let dirty_forward_price = forward_value * (100.0 / self.delivery_face);
        let clean_forward_price = dirty_forward_price - self.delivery_accrued_per_100;

        let strike_currency = dirty_strike_per_100 * (self.delivery_face / 100.0);
        let sign = match side {
            BondForwardSide::Long => 1.0,
            BondForwardSide::Short => -1.0,
        };
        let npv = ((forward_value - strike_currency) * df_maturity) * sign;

        if ![
            spot_value,
            spot_income,
            forward_value,
            dirty_forward_price,
            clean_forward_price,
            npv,
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
        {
            return Err(DatedBondForwardError::NonFinite);
        }

        Ok(DatedBondForwardValuation {
            spot_value,
            spot_income,
            forward_value,
            dirty_forward_price,
            clean_forward_price,
            npv,
        })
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
        use DatedBondForwardError::{InvalidRepoTarget, NoImpliedRepoRate, NonFinite};
        let spot_dirty = match spot_price {
            DatedBondPrice::Clean(p) => p + self.bond.accrued_per_100(self.value_date)?,
            DatedBondPrice::Dirty(p) => p,
        };
        let fwd_dirty = match forward_price {
            DatedBondPrice::Clean(f) => f + self.delivery_accrued_per_100,
            DatedBondPrice::Dirty(f) => f,
        };
        if !spot_dirty.all_lanes_finite() || !fwd_dirty.all_lanes_finite() {
            return Err(NonFinite);
        }
        if spot_dirty.val() <= 0.0 || fwd_dirty.val() <= 0.0 {
            return Err(InvalidRepoTarget);
        }
        let t_mat = day_counter.year_fraction(self.value_date, self.maturity_date, None, None);
        if !t_mat.is_finite() || t_mat <= 0.0 {
            return Err(InvalidRepoTarget);
        }
        // Validate compounding convention up front.
        let _ = InterestRate::try_new(0.0, day_counter.clone(), compounding)?;

        let mut income_terms: Vec<(f64, f64)> = Vec::new();
        for flow in self.intermediate_income_flows() {
            if flow.amount < 0.0 {
                return Err(InvalidRepoTarget);
            }
            if flow.amount == 0.0 {
                continue;
            }
            let t_i = day_counter.year_fraction(self.value_date, flow.payment_date, None, None);
            if !t_i.is_finite() || t_i < 0.0 {
                return Err(DatedBondForwardError::InvalidDates);
            }
            income_terms.push((t_i, flow.amount));
        }

        let v_spot = spot_dirty * (self.spot_face / 100.0);
        let v_fwd = fwd_dirty * (self.delivery_face / 100.0);
        let v_spot_0 = v_spot.val();
        let v_fwd_0 = v_fwd.val();

        let residual_scalar = |r: f64| -> Result<f64, DatedBondForwardError> {
            let ir = InterestRate::try_new(r, day_counter.clone(), compounding)?;
            let mut pv = v_fwd_0 * ir.discount_factor(t_mat)?;
            for &(t_i, amt) in &income_terms {
                pv += amt * ir.discount_factor(t_i)?;
            }
            let diff = pv - v_spot_0;
            diff.is_finite().then_some(diff).ok_or(NonFinite)
        };

        let jet_at = |r: f64| -> Result<Dual2<1>, DatedBondForwardError> {
            let ir = InterestRate::try_new(
                Dual2::<1>::variable(r, 0),
                day_counter.clone(),
                compounding,
            )?;
            let mut pv = ir.discount_factor(Dual2::from_value(t_mat))? * v_fwd_0;
            for &(t_i, amt) in &income_terms {
                pv += ir.discount_factor(Dual2::from_value(t_i))? * amt;
            }
            Ok(pv - v_spot_0)
        };

        let at_zero = residual_scalar(0.0)?;
        let root = if at_zero == 0.0 {
            0.0
        } else {
            let mut good = 0.0;
            let mut trial = 0.0625_f64.copysign(at_zero);
            let mut invalid = None;
            let mut bracket = None;
            for _ in 0..1150 {
                if !trial.is_finite() || trial == good {
                    break;
                }
                match residual_scalar(trial) {
                    Ok(v) if v == 0.0 || v.is_sign_positive() != at_zero.is_sign_positive() => {
                        bracket = Some((good.min(trial), good.max(trial)));
                        break;
                    }
                    Ok(_) => good = trial,
                    Err(_) => invalid = Some(trial),
                }
                trial = invalid.map_or(2.0 * trial, |bad| good + 0.5 * (bad - good));
            }
            let (a, b) = bracket.ok_or(NoImpliedRepoRate)?;
            let brent_root =
                brent_solve(|x| residual_scalar(x).unwrap_or(f64::NAN), a, b, 0.0, 160)
                    .map_err(|_| NoImpliedRepoRate)?;
            // Optional safeguarded Newton polish inside the verified bracket.
            newton_solve(
                |x| {
                    jet_at(x)
                        .map(|j| (j.val, j.d1[0]))
                        .unwrap_or((f64::NAN, f64::NAN))
                },
                brent_root,
                1e-15,
                8,
            )
            .ok()
            .filter(|&x| x >= a && x <= b)
            .unwrap_or(brent_root)
        };

        let mat_jet = {
            let ir = InterestRate::try_new(
                Dual2::<1>::variable(root, 0),
                day_counter.clone(),
                compounding,
            )?;
            ir.discount_factor(Dual2::from_value(t_mat))?
        };
        let mut inc_val = 0.0;
        let mut inc_d1 = 0.0;
        let mut inc_d2 = 0.0;
        if !income_terms.is_empty() {
            let ir =
                InterestRate::try_new(Dual2::<1>::variable(root, 0), day_counter, compounding)?;
            for &(t_i, amt) in &income_terms {
                let d_jet = ir.discount_factor(Dual2::from_value(t_i))?;
                inc_val += amt * d_jet.val;
                inc_d1 += amt * d_jet.d1[0];
                inc_d2 += amt * d_jet.d2[0][0];
            }
        }
        // Single extra Newton correction if within machine roundoff.
        let f0 = v_fwd_0 * mat_jet.val + inc_val - v_spot_0;
        let f1_0 = v_fwd_0 * mat_jet.d1[0] + inc_d1;
        let f2_0 = v_fwd_0 * mat_jet.d2[0][0] + inc_d2;
        if !(f1_0 < 0.0 && f1_0.is_finite() && f2_0.is_finite())
            || f0.abs() > 1e-10 * v_spot_0.max(1.0)
        {
            return Err(NoImpliedRepoRate);
        }
        let fx = v_fwd * mat_jet.d1[0] + inc_d1;
        let res_t = v_fwd * mat_jet.val + inc_val - v_spot;
        let scale = f1_0.abs();
        let inv = 1.0 / scale;
        try_ift_lift_1d(root, |_| res_t * inv, fx * inv, f2_0 * inv).map_err(|_| NoImpliedRepoRate)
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
        if self.value_date < income_discount.reference_date() {
            return Err(DatedBondForwardError::InvalidDates);
        }
        let spot_dirty = match spot_price {
            DatedBondPrice::Clean(p) => p + self.bond.accrued_per_100(self.value_date)?,
            DatedBondPrice::Dirty(p) => p,
        };
        let fwd_dirty = match forward_price {
            DatedBondPrice::Clean(f) => f + self.delivery_accrued_per_100,
            DatedBondPrice::Dirty(f) => f,
        };
        if !spot_dirty.all_lanes_finite() || !fwd_dirty.all_lanes_finite() {
            return Err(DatedBondForwardError::NonFinite);
        }
        let v_spot = spot_dirty * (self.spot_face / 100.0);
        let v_fwd = fwd_dirty * (self.delivery_face / 100.0);
        let inc_disc = CashflowDiscount::new(income_discount, income_clock, self.value_date)?;
        let mut inc_pv = T::zero();
        for flow in self.intermediate_income_flows() {
            inc_pv += inc_disc.at(flow.payment_date)? * flow.amount;
        }
        let net_spot = v_spot - inc_pv;
        if net_spot.val() <= 0.0 || v_fwd.val() <= 0.0 {
            return Err(DatedBondForwardError::InvalidRepoTarget);
        }
        let compound = v_fwd / net_spot;
        Ok(InterestRate::implied_rate_between(
            compound,
            day_counter,
            compounding,
            self.value_date,
            self.maturity_date,
            None,
        )?
        .rate())
    }
}
