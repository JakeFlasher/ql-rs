//! One-factor Gaussian (`Gaussian1dModel`) cap/floor and Jamshidian swaption engines
//! (`Gaussian1dCapFloorEngine`, `Gaussian1dJamshidianSwaptionEngine`, `bracket_r_star`)
//! supporting both [`DatedGsrModel`] and [`DatedMarkovFunctional`].

use crate::dated_markov_functional::{
    DatedMarkovFunctional, MarkovFunctionalError, MfPayoffExtrapolation, MfStateProcess,
    QlMonotonicCubicSpline,
};
use crate::{
    DatedCapFloor, DatedCapFloorStrike, DatedCapFloorValue, DatedCapFloorletValue, DatedGsrError,
    DatedGsrModel,
};
use ql_ad::{Real, try_ift_lift_1d};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, RateIndex, SwapValuationDates, YieldTermStructure,
};
use ql_instruments::{DatedIborSwap, IborCouponError, IndexMarket, SwapType};
use ql_math::{MathError, brent_solve, probabilist_gauss_hermite};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum Gaussian1dCapFloorError {
    #[error("invalid cap/floor, swaption, or Gaussian1d engine configuration")]
    InvalidTerms,
    #[error("invalid valuation, fixing, or payment dates relative to model reference")]
    InvalidDates,
    #[error("no critical Jamshidian state found in [{min_state}, {max_state}]")]
    NoCriticalState { min_state: f64, max_state: f64 },
    #[error("non-finite optionlet or swaption value")]
    Numerical,
    #[error(transparent)]
    Coupon(#[from] IborCouponError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Gsr(#[from] DatedGsrError),
    #[error(transparent)]
    Markov(#[from] MarkovFunctionalError),
    #[error(transparent)]
    Math(#[from] MathError),
}

/// Unified 1-factor Gaussian short-rate / numeraire model interface (`QuantLib::Gaussian1dModel`),
/// implemented by both [`DatedGsrModel`] and [`DatedMarkovFunctional`].
pub trait Gaussian1dRateModel<T: Real> {
    fn reference_date(&self) -> Date;
    fn model_clock(&self) -> &DayCounter;

    fn time_from_reference(&self, date: Date) -> Result<f64, Gaussian1dCapFloorError>;

    /// Zero-coupon bond $P(\text{obs}, \text{maturity}; z)$ on the model's initial curve.
    fn zerobond_model(
        &self,
        obs_date: Date,
        maturity_date: Date,
        z: T,
    ) -> Result<T, Gaussian1dCapFloorError>;

    /// Zero-coupon bond $P(\text{obs}, \text{maturity}; z)$ adjusted to `curve`.
    fn zerobond_on_curve<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        curve_clock: &DayCounter,
        obs_date: Date,
        maturity_date: Date,
        z: T,
    ) -> Result<T, Gaussian1dCapFloorError>;

    /// Zero-coupon bond value, 1st derivative in `T`, and 2nd derivative in `f64`
    /// with respect to the standardized state `z` at scalar `z_val`.
    fn zerobond_on_curve_jet_z<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        curve_clock: &DayCounter,
        obs_date: Date,
        maturity_date: Date,
        z_val: f64,
    ) -> Result<(T, T, f64), Gaussian1dCapFloorError> {
        let h = 1e-4;
        let z0 = self.zerobond_on_curve(
            curve,
            curve_clock,
            obs_date,
            maturity_date,
            T::from_f64(z_val),
        )?;
        let zp = self.zerobond_on_curve(
            curve,
            curve_clock,
            obs_date,
            maturity_date,
            T::from_f64(z_val + h),
        )?;
        let zm = self.zerobond_on_curve(
            curve,
            curve_clock,
            obs_date,
            maturity_date,
            T::from_f64(z_val - h),
        )?;
        let d1 = (zp - zm) / (2.0 * h);
        let d2 = (zp.val() - 2.0 * z0.val() + zm.val()) / (h * h);
        Ok((z0, d1, d2))
    }

    /// $T^*$-forward numeraire $N(\text{obs}; z)$ adjusted to `curve`.
    fn numeraire_on_curve<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        curve_clock: &DayCounter,
        obs_date: Date,
        z: T,
    ) -> Result<T, Gaussian1dCapFloorError>;

    /// Conditional IBOR forward rate at `obs_date` for `fixing_date` and standardized state `z`.
    fn ibor_forward_rate<F: YieldTermStructure<T> + ?Sized>(
        &self,
        index: &RateIndex,
        market: &IndexMarket<'_, F>,
        fixing_date: Date,
        obs_date: Date,
        z: T,
    ) -> Result<T, Gaussian1dCapFloorError>;

    /// Zero-coupon bond option $V_0 = \mathbb{E}_0[(P(T_e, T_m) / P(T_e, T_v) - K)^+ P(T_e, T_v)]$
    /// (if `is_call`) or $(K - P(T_e, T_m)/P(T_e, T_v))^+ P(T_e, T_v)$ on `discount_curve`.
    #[allow(clippy::too_many_arguments)]
    fn zerobond_option_on_curve<C: YieldTermStructure<T> + ?Sized>(
        &self,
        discount_curve: &C,
        discount_clock: &DayCounter,
        expiry: Date,
        value_date: Date,
        maturity_date: Date,
        strike: T,
        is_call: bool,
        integration_points: usize,
        std_devs: f64,
    ) -> Result<T, Gaussian1dCapFloorError>;
}

impl<T: Real> Gaussian1dRateModel<T> for DatedGsrModel<T> {
    fn reference_date(&self) -> Date {
        DatedGsrModel::reference_date(self)
    }

    fn model_clock(&self) -> &DayCounter {
        DatedGsrModel::model_clock(self)
    }

    fn time_from_reference(&self, date: Date) -> Result<f64, Gaussian1dCapFloorError> {
        ql_ad::TapeScope::rollback_on_err(|| Ok(DatedGsrModel::time_from_reference(self, date)?))
    }

    fn zerobond_model(
        &self,
        obs_date: Date,
        maturity_date: Date,
        z: T,
    ) -> Result<T, Gaussian1dCapFloorError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let t = DatedGsrModel::time_from_reference(self, obs_date)?;
            let big_t = DatedGsrModel::time_from_reference(self, maturity_date)?;
            if big_t < t {
                return Err(Gaussian1dCapFloorError::InvalidDates);
            }
            // Ratio P(0, T)/P(0, t) cancels out in Jamshidian ratios unless evaluated on a curve;
            // on `DatedGsrModel`, callers with curves use `zerobond_on_curve`.
            Ok(self.zerobond_standardized(T::one(), T::one(), t, big_t, z))
        })
    }

    fn zerobond_on_curve<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        curve_clock: &DayCounter,
        obs_date: Date,
        maturity_date: Date,
        z: T,
    ) -> Result<T, Gaussian1dCapFloorError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            Ok(self.zerobond_at_dates(curve, curve_clock, obs_date, maturity_date, z)?)
        })
    }

    fn zerobond_on_curve_jet_z<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        curve_clock: &DayCounter,
        obs_date: Date,
        maturity_date: Date,
        z_val: f64,
    ) -> Result<(T, T, f64), Gaussian1dCapFloorError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            Ok(self.zerobond_at_dates_jet_z(curve, curve_clock, obs_date, maturity_date, z_val)?)
        })
    }

    fn numeraire_on_curve<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        curve_clock: &DayCounter,
        obs_date: Date,
        z: T,
    ) -> Result<T, Gaussian1dCapFloorError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let disc = CashflowDiscount::new(curve, curve_clock, self.reference_date())?;
            let t = DatedGsrModel::time_from_reference(self, obs_date)?;
            let p0_t = disc.at(obs_date)?;
            let p0_t_star = curve.discount_factor(self.forward_measure_time());
            if t <= 0.0 {
                return Ok(p0_t_star);
            }
            Ok(self.numeraire(p0_t, p0_t_star, t, z))
        })
    }

    fn ibor_forward_rate<F: YieldTermStructure<T> + ?Sized>(
        &self,
        index: &RateIndex,
        market: &IndexMarket<'_, F>,
        fixing_date: Date,
        obs_date: Date,
        z: T,
    ) -> Result<T, Gaussian1dCapFloorError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            Ok(DatedGsrModel::ibor_forward_rate(
                self,
                index,
                market,
                fixing_date,
                obs_date,
                z,
            )?)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn zerobond_option_on_curve<C: YieldTermStructure<T> + ?Sized>(
        &self,
        discount_curve: &C,
        discount_clock: &DayCounter,
        expiry: Date,
        value_date: Date,
        maturity_date: Date,
        strike: T,
        is_call: bool,
        integration_points: usize,
        std_devs: f64,
    ) -> Result<T, Gaussian1dCapFloorError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if integration_points < 2 || !std_devs.is_finite() || std_devs <= 0.0 {
                return Err(Gaussian1dCapFloorError::InvalidTerms);
            }
            let disc =
                CashflowDiscount::new(discount_curve, discount_clock, self.reference_date())?;
            let te = DatedGsrModel::time_from_reference(self, expiry)?;
            let tv = DatedGsrModel::time_from_reference(self, value_date)?;
            let tm = DatedGsrModel::time_from_reference(self, maturity_date)?;
            let flow = ql_models::HwBondCashflow {
                payment_time: tm,
                discount: disc.at(maturity_date)?,
                amount: T::one(),
            };
            self.forward_coupon_bond_option(te, tv, disc.at(value_date)?, &[flow], strike, is_call)
                .map_err(DatedGsrError::from)
                .map_err(Gaussian1dCapFloorError::from)
        })
    }
}

impl<T: Real> Gaussian1dRateModel<T> for DatedMarkovFunctional<T> {
    fn reference_date(&self) -> Date {
        DatedMarkovFunctional::reference_date(self)
    }

    fn model_clock(&self) -> &DayCounter {
        DatedMarkovFunctional::model_clock(self)
    }

    fn time_from_reference(&self, date: Date) -> Result<f64, Gaussian1dCapFloorError> {
        Ok(DatedMarkovFunctional::time_from_reference(self, date)?)
    }

    fn zerobond_model(
        &self,
        obs_date: Date,
        maturity_date: Date,
        z: T,
    ) -> Result<T, Gaussian1dCapFloorError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let t = DatedMarkovFunctional::time_from_reference(self, obs_date)?;
            let big_t = DatedMarkovFunctional::time_from_reference(self, maturity_date)?;
            Ok(self.zerobond(t, big_t, z)?)
        })
    }

    fn zerobond_on_curve<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        curve_clock: &DayCounter,
        obs_date: Date,
        maturity_date: Date,
        z: T,
    ) -> Result<T, Gaussian1dCapFloorError> {
        Ok(self.zerobond_at_dates(curve, curve_clock, obs_date, maturity_date, z)?)
    }

    fn zerobond_on_curve_jet_z<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        curve_clock: &DayCounter,
        obs_date: Date,
        maturity_date: Date,
        z_val: f64,
    ) -> Result<(T, T, f64), Gaussian1dCapFloorError> {
        Ok(self.zerobond_at_dates_jet_z(curve, curve_clock, obs_date, maturity_date, z_val)?)
    }

    fn numeraire_on_curve<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        curve_clock: &DayCounter,
        obs_date: Date,
        z: T,
    ) -> Result<T, Gaussian1dCapFloorError> {
        Ok(self.numeraire_at_date(curve, curve_clock, obs_date, z)?)
    }

    fn ibor_forward_rate<F: YieldTermStructure<T> + ?Sized>(
        &self,
        index: &RateIndex,
        market: &IndexMarket<'_, F>,
        fixing_date: Date,
        obs_date: Date,
        z: T,
    ) -> Result<T, Gaussian1dCapFloorError> {
        Ok(DatedMarkovFunctional::ibor_forward_rate(
            self,
            index,
            market,
            fixing_date,
            obs_date,
            z,
        )?)
    }

    #[allow(clippy::too_many_arguments)]
    fn zerobond_option_on_curve<C: YieldTermStructure<T> + ?Sized>(
        &self,
        discount_curve: &C,
        discount_clock: &DayCounter,
        expiry: Date,
        value_date: Date,
        maturity_date: Date,
        strike: T,
        is_call: bool,
        integration_points: usize,
        std_devs: f64,
    ) -> Result<T, Gaussian1dCapFloorError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if integration_points < 2 || !std_devs.is_finite() || std_devs <= 0.0 {
                return Err(Gaussian1dCapFloorError::InvalidTerms);
            }
            Ok(self.zerobond_option_with_grid(
                expiry,
                value_date,
                maturity_date,
                strike,
                is_call,
                Some((discount_curve, discount_clock)),
                integration_points,
                std_devs,
            )?)
        })
    }
}

/// Quadrature discretization rule for [`Gaussian1dCapFloorEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gaussian1dIntegrationRule {
    /// Equispaced standardized grid `[-std_devs, +std_devs]` (`2 * integration_points + 1` nodes)
    /// with Hyman-monotonic Lagrange cubic spline + analytical Gaussian moments,
    /// matching `QuantLib::Gaussian1dCapFloorEngine`.
    CubicSplineGrid {
        integration_points: usize,
        std_devs: f64,
        extrapolation: MfPayoffExtrapolation,
    },
    /// Direct 1D probabilists' Gauss–Hermite quadrature of order `order`.
    GaussHermite { order: usize },
}

impl Default for Gaussian1dIntegrationRule {
    fn default() -> Self {
        Self::CubicSplineGrid {
            integration_points: 64,
            std_devs: 7.0,
            extrapolation: MfPayoffExtrapolation::Cubic,
        }
    }
}

/// One-factor Gaussian cap/floor pricing engine (`QuantLib::Gaussian1dCapFloorEngine`),
/// pricing [`DatedCapFloor`] under both [`DatedGsrModel`] and [`DatedMarkovFunctional`].
///
/// Handles multi-curve IBOR projection and collateral discounting, negatively-geared
/// coupons (`#3055`), collars, and discounted already-fixed caplets (`1da5678af`).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Gaussian1dCapFloorEngine {
    pub rule: Gaussian1dIntegrationRule,
}

impl Gaussian1dCapFloorEngine {
    pub fn new(
        integration_points: usize,
        std_devs: f64,
        extrapolation: MfPayoffExtrapolation,
    ) -> Self {
        Self {
            rule: Gaussian1dIntegrationRule::CubicSplineGrid {
                integration_points,
                std_devs,
                extrapolation,
            },
        }
    }

    pub fn gauss_hermite(order: usize) -> Self {
        Self {
            rule: Gaussian1dIntegrationRule::GaussHermite { order },
        }
    }

    pub fn price<
        T: Real,
        M: Gaussian1dRateModel<T> + ?Sized,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        cap_floor: &DatedCapFloor<T>,
        model: &M,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<DatedCapFloorValue<T>, Gaussian1dCapFloorError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let origin = model.reference_date();
            if discount.reference_date() != origin || !dates.valid(market.as_of, origin) {
                return Err(Gaussian1dCapFloorError::InvalidDates);
            }
            match self.rule {
                Gaussian1dIntegrationRule::CubicSplineGrid {
                    integration_points,
                    std_devs,
                    ..
                } => {
                    if integration_points < 2 || !std_devs.is_finite() || std_devs <= 0.0 {
                        return Err(Gaussian1dCapFloorError::InvalidTerms);
                    }
                }
                Gaussian1dIntegrationRule::GaussHermite { order } => {
                    if order < 2 {
                        return Err(Gaussian1dCapFloorError::InvalidTerms);
                    }
                }
            }

            let disc_npv = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let disc_origin = CashflowDiscount::new(discount, discount_clock, origin)?;
            let npv_scale = T::one() / disc_origin.at(dates.npv_date)?;
            let num0 = model.numeraire_on_curve(discount, discount_clock, origin, T::zero())?;

            let gh_opt = match self.rule {
                Gaussian1dIntegrationRule::GaussHermite { order } => {
                    Some(probabilist_gauss_hermite(order)?)
                }
                Gaussian1dIntegrationRule::CubicSplineGrid { .. } => None,
            };
            let z_grid = match self.rule {
                Gaussian1dIntegrationRule::CubicSplineGrid {
                    integration_points,
                    std_devs,
                    ..
                } => MfStateProcess::<T>::standard_y_grid(std_devs, integration_points),
                Gaussian1dIntegrationRule::GaussHermite { .. } => Vec::new(),
            };

            let mut optionlets = Vec::with_capacity(cap_floor.optionlets().len());
            let mut total_npv = T::zero();

            for row in cap_floor.optionlets() {
                let c = &row.coupon;
                if !dates.entitled(c.payment_date())
                    || c.ex_coupon_date().is_some_and(|ex| ex <= dates.settlement)
                {
                    optionlets.push(DatedCapFloorletValue {
                        forward: None,
                        npv: T::zero(),
                    });
                    continue;
                }

                let fixing = c.fixing_date();
                let payment = c.payment_date();
                let accrual = c.accrual_fraction();
                let fwd0 = c
                    .value_with_timing(market, 1.0, T::one(), T::zero(), row.timing)?
                    .adjusted_fixing;

                // With negative gearing, a cap on the coupon rate (gearing * L + spread)
                // is a put on the index L (omega = -1) and a floor is a call on L (omega = +1).
                let sign = if row.gearing.val() >= 0.0 { 1.0 } else { -1.0 };
                let scale = row.gearing.abs() * row.notional;

                let price_leg = |rate_strike: T,
                                 omega: f64|
                 -> Result<T, Gaussian1dCapFloorError> {
                    let eff_k = (rate_strike - row.spread) / row.gearing;
                    if !eff_k.all_lanes_finite() {
                        return Err(Gaussian1dCapFloorError::InvalidTerms);
                    }
                    // Already-fixed caplet/floorlet (1da5678af): deterministic realized payoff
                    // discounted from payment_date to dates.npv_date!
                    if fixing <= market.as_of || fixing <= origin {
                        let unit_payoff = ((fwd0 - eff_k) * omega).max_val(T::zero());
                        let df_pay = disc_npv.at(payment)?;
                        return Ok(unit_payoff * accrual * df_pay);
                    }

                    let pv_origin = match self.rule {
                        Gaussian1dIntegrationRule::CubicSplineGrid { extrapolation, .. } => {
                            let mut p = Vec::with_capacity(z_grid.len());
                            for &zj in &z_grid {
                                let zt = T::from_f64(zj);
                                let fwd_z = model.ibor_forward_rate(
                                    c.index(),
                                    market,
                                    fixing,
                                    fixing,
                                    zt,
                                )?;
                                let df_pay = model.zerobond_on_curve(
                                    discount,
                                    discount_clock,
                                    fixing,
                                    payment,
                                    zt,
                                )?;
                                let num_z = model.numeraire_on_curve(
                                    discount,
                                    discount_clock,
                                    fixing,
                                    zt,
                                )?;
                                let float_npv = fwd_z * accrual * df_pay;
                                let fixed_npv = eff_k * accrual * df_pay;
                                p.push(
                                    ((float_npv - fixed_npv) * omega).max_val(T::zero()) / num_z,
                                );
                            }
                            let spline = QlMonotonicCubicSpline::new(&z_grid, &p, true);
                            spline.integrate_gaussian(extrapolation, Some(omega > 0.0)) * num0
                        }
                        Gaussian1dIntegrationRule::GaussHermite { .. } => {
                            let gh = gh_opt.as_ref().unwrap();
                            let mut sum = T::zero();
                            for (&xh, &wh) in gh.nodes().iter().zip(gh.weights()) {
                                let zt = T::from_f64(xh);
                                let fwd_z = model.ibor_forward_rate(
                                    c.index(),
                                    market,
                                    fixing,
                                    fixing,
                                    zt,
                                )?;
                                let df_pay = model.zerobond_on_curve(
                                    discount,
                                    discount_clock,
                                    fixing,
                                    payment,
                                    zt,
                                )?;
                                let num_z = model.numeraire_on_curve(
                                    discount,
                                    discount_clock,
                                    fixing,
                                    zt,
                                )?;
                                let payoff =
                                    ((fwd_z - eff_k) * omega).max_val(T::zero()) * accrual * df_pay;
                                sum += (payoff / num_z) * wh;
                            }
                            sum * num0
                        }
                    };
                    Ok(pv_origin * npv_scale)
                };

                let unit = match row.strikes {
                    DatedCapFloorStrike::Cap(k) => price_leg(k, sign)?,
                    DatedCapFloorStrike::Floor(k) => price_leg(k, -sign)?,
                    DatedCapFloorStrike::Collar { cap, floor } => {
                        price_leg(cap, sign)? - price_leg(floor, -sign)?
                    }
                };
                let pv = unit * scale;
                total_npv += pv;
                if !pv.all_lanes_finite() || !total_npv.all_lanes_finite() {
                    return Err(Gaussian1dCapFloorError::Numerical);
                }
                optionlets.push(DatedCapFloorletValue {
                    forward: Some(fwd0),
                    npv: pv,
                });
            }

            Ok(DatedCapFloorValue {
                npv: total_npv,
                optionlets,
            })
        })
    }
}

/// Adaptive non-overflowing critical-state bracketing (`#3072` `e8e23873d`
/// `Gaussian1dJamshidianSwaptionEngine::bracketRStar`).
///
/// Widens `min_state` and `max_state` independently by factors of `2.0` (up to 20 doublings)
/// until `finder(min_state) * finder(max_state) <= 0.0`, freezing either side independently
/// if `finder(candidate)` overflows to `±inf` or `NaN`.
pub fn bracket_r_star(
    mut finder: impl FnMut(f64) -> f64,
    mut min_state: f64,
    mut max_state: f64,
) -> Result<(f64, f64), Gaussian1dCapFloorError> {
    if !min_state.is_finite() || !max_state.is_finite() || min_state >= max_state {
        return Err(Gaussian1dCapFloorError::InvalidTerms);
    }
    let mut f_lower = finder(min_state);
    let mut f_upper = finder(max_state);
    // If initial default bounds already overflowed, shrink inward toward `0.5 * (min_state + max_state)`
    // (preserving `min_state < max_state` even on same-sign bounds).
    let mut shrink = 0;
    while (!f_lower.is_finite() || !f_upper.is_finite()) && shrink < 16 {
        let mid = 0.5 * (min_state + max_state);
        if !f_lower.is_finite() && !f_upper.is_finite() {
            min_state = 0.5 * (min_state + mid);
            max_state = 0.5 * (max_state + mid);
            f_lower = finder(min_state);
            f_upper = finder(max_state);
        } else if !f_lower.is_finite() {
            min_state = mid;
            f_lower = finder(min_state);
        } else {
            max_state = mid;
            f_upper = finder(max_state);
        }
        shrink += 1;
    }
    if !f_lower.is_finite() || !f_upper.is_finite() {
        return Err(Gaussian1dCapFloorError::NoCriticalState {
            min_state,
            max_state,
        });
    }

    let mut lower_stuck = false;
    let mut upper_stuck = false;
    let mut attempt = 0;
    while f_lower * f_upper > 0.0 && attempt < 20 && !(lower_stuck && upper_stuck) {
        if !lower_stuck {
            let candidate = if min_state < 0.0 {
                min_state * 2.0
            } else if min_state == 0.0 {
                -1.0
            } else {
                min_state - (max_state - min_state).max(1.0)
            };
            let new_f_lower = finder(candidate);
            if new_f_lower.is_finite() {
                min_state = candidate;
                f_lower = new_f_lower;
            } else {
                // Bisect 16 steps between finite `min_state` and overflowing `candidate`
                let mut fin = min_state;
                let mut f_fin = f_lower;
                let mut ovf = candidate;
                for _ in 0..16 {
                    let mid = 0.5 * (fin + ovf);
                    let f_mid = finder(mid);
                    if f_mid.is_finite() {
                        fin = mid;
                        f_fin = f_mid;
                        if f_fin * f_upper <= 0.0 {
                            break;
                        }
                    } else {
                        ovf = mid;
                    }
                }
                min_state = fin;
                f_lower = f_fin;
                lower_stuck = true;
            }
        }
        if f_lower * f_upper > 0.0 && !upper_stuck {
            let candidate = if max_state > 0.0 {
                max_state * 2.0
            } else if max_state == 0.0 {
                1.0
            } else {
                max_state + (max_state - min_state).max(1.0)
            };
            let new_f_upper = finder(candidate);
            if new_f_upper.is_finite() {
                max_state = candidate;
                f_upper = new_f_upper;
            } else {
                // Bisect 16 steps between finite `max_state` and overflowing `candidate`
                let mut fin = max_state;
                let mut f_fin = f_upper;
                let mut ovf = candidate;
                for _ in 0..16 {
                    let mid = 0.5 * (fin + ovf);
                    let f_mid = finder(mid);
                    if f_mid.is_finite() {
                        fin = mid;
                        f_fin = f_mid;
                        if f_lower * f_fin <= 0.0 {
                            break;
                        }
                    } else {
                        ovf = mid;
                    }
                }
                max_state = fin;
                f_upper = f_fin;
                upper_stuck = true;
            }
        }
        attempt += 1;
    }

    if f_lower.is_finite() && f_upper.is_finite() && f_lower * f_upper <= 0.0 {
        Ok((min_state, max_state))
    } else {
        Err(Gaussian1dCapFloorError::NoCriticalState {
            min_state,
            max_state,
        })
    }
}

/// Jamshidian decomposition engine for single-curve European swaptions under any
/// [`Gaussian1dRateModel`] (`DatedGsrModel` or `DatedMarkovFunctional`), matching
/// `QuantLib::Gaussian1dJamshidianSwaptionEngine` including `#3072` `bracketRStar`
/// deep-wing bracketing and SOFR/IBOR payment-lag notional adjustment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gaussian1dJamshidianSwaptionEngine {
    pub integration_points: usize,
    pub std_devs: f64,
}

impl Default for Gaussian1dJamshidianSwaptionEngine {
    fn default() -> Self {
        Self {
            integration_points: 64,
            std_devs: 7.0,
        }
    }
}

impl Gaussian1dJamshidianSwaptionEngine {
    pub fn new(integration_points: usize, std_devs: f64) -> Self {
        Self {
            integration_points,
            std_devs,
        }
    }

    pub fn price<T: Real, M: Gaussian1dRateModel<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        swap: &DatedIborSwap,
        exercise: Date,
        fixed_rate: T,
        model: &M,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<T, Gaussian1dCapFloorError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if self.integration_points < 2 || !self.std_devs.is_finite() || self.std_devs <= 0.0 {
                return Err(Gaussian1dCapFloorError::InvalidTerms);
            }
            let origin = model.reference_date();
            if discount.reference_date() != origin
                || exercise <= origin
                || !fixed_rate.all_lanes_finite()
            {
                return Err(Gaussian1dCapFloorError::InvalidDates);
            }
            let fixed = swap.fixed_leg();
            let floating = swap.floating_leg();
            if fixed.is_empty() || floating.is_empty() {
                return Err(Gaussian1dCapFloorError::InvalidTerms);
            }
            let start_idx = fixed.partition_point(|f| f.accrual_start < exercise);
            let float_start_idx = floating.partition_point(|c| c.accrual_start() < exercise);
            if start_idx >= fixed.len() && float_start_idx >= floating.len() {
                return Ok(T::zero());
            }
            if start_idx >= fixed.len() || float_start_idx >= floating.len() {
                return Err(Gaussian1dCapFloorError::InvalidTerms);
            }
            let active_fixed = &fixed[start_idx..];
            let active_floating = &floating[float_start_idx..];
            if active_floating
                .windows(2)
                .any(|w| w[0].accrual_end() != w[1].accrual_start())
            {
                return Err(Gaussian1dCapFloorError::InvalidTerms);
            }
            // Start the telescoping floating leg at its first active coupon on or after `exercise`
            // so floating stubs starting in `[exercise, active_fixed[0].accrual_start)` are included.
            let value_date = active_floating[0].accrual_start();
            let float_accrual_end = active_floating.last().unwrap().accrual_end();
            if active_fixed.last().unwrap().accrual_end != float_accrual_end
                || active_fixed.iter().any(|f| f.payment_date < value_date)
            {
                return Err(Gaussian1dCapFloorError::InvalidTerms);
            }
            let notional = swap.notional();
            let mut amounts: Vec<T> = active_fixed
                .iter()
                .map(|f| fixed_rate * (notional * f.fraction))
                .collect();
            let mut pay_dates: Vec<Date> = active_fixed.iter().map(|f| f.payment_date).collect();
            amounts.push(T::from_f64(notional));
            pay_dates.push(float_accrual_end);

            // Payment-lag par-nominal adjustment matching gaussian1djamshidianswaptionengine.cpp:142-179.
            let disc = CashflowDiscount::new(discount, discount_clock, origin)?;
            let df_val = disc.at(value_date)?;
            let mut par_nominal = T::from_f64(notional);
            for c in active_floating {
                let acc_end = c.accrual_end();
                let pay_d = c.payment_date();
                if pay_d > acc_end {
                    let df_s = disc.at(c.accrual_start())?;
                    let df_e = disc.at(acc_end)?;
                    let df_p = disc.at(pay_d)?;
                    par_nominal -= (df_s - df_e) * (T::one() - df_p / df_e) / df_val * notional;
                }
            }

            let eval_residual = |y: T| -> Result<T, Gaussian1dCapFloorError> {
                let zb_val =
                    model.zerobond_on_curve(discount, discount_clock, exercise, value_date, y)?;
                let mut val = par_nominal;
                for (pd, &amt) in pay_dates.iter().zip(&amounts) {
                    let zb_i =
                        model.zerobond_on_curve(discount, discount_clock, exercise, *pd, y)?;
                    val -= amt * (zb_i / zb_val);
                }
                Ok(val)
            };

            let scalar_finder = |yv: f64| -> f64 {
                eval_residual(T::from_f64(yv))
                    .map(|v| v.val())
                    .unwrap_or(f64::NAN)
            };

            let (min_state, max_state) = bracket_r_star(scalar_finder, -8.0, 8.0)?;
            let root = brent_solve(scalar_finder, min_state, max_state, 1e-10, 1000)?;

            // Lift r_star to `T: Real` via exact 2nd-order 1D IFT (`fx` in `T`, `fxx` in `f64`).
            let (zb_val, zb_val_y, zb_val_yy) = model.zerobond_on_curve_jet_z(
                discount,
                discount_clock,
                exercise,
                value_date,
                root,
            )?;
            let mut fx = T::zero();
            let mut fxx = 0.0;
            let z0_v = zb_val.val();
            let z0_y_v = zb_val_y.val();
            for (&pd, &amt) in pay_dates.iter().zip(&amounts) {
                let (zi, zi_y, zi_yy) =
                    model.zerobond_on_curve_jet_z(discount, discount_clock, exercise, pd, root)?;
                let qi = zi / zb_val;
                let qi_y = (zi_y - qi * zb_val_y) / zb_val;
                let qi_yy = (zi_yy - 2.0 * qi_y.val() * z0_y_v - qi.val() * zb_val_yy) / z0_v;
                fx -= amt * qi_y;
                fxx -= amt.val() * qi_yy;
            }
            let r_star = if fx.val().abs() > 1e-14 && fx.all_lanes_finite() && fxx.is_finite() {
                try_ift_lift_1d(
                    root,
                    |y| eval_residual(y).unwrap_or_else(|_| T::zero()),
                    fx,
                    fxx,
                )
                .unwrap_or_else(|_| T::from_f64(root))
            } else {
                T::from_f64(root)
            };

            let is_zcb_call = swap.side() != SwapType::Payer;
            let zb_val_star =
                model.zerobond_on_curve(discount, discount_clock, exercise, value_date, r_star)?;
            let mut total = T::zero();
            for (&pd, &amt) in pay_dates.iter().zip(&amounts) {
                let zb_i_star =
                    model.zerobond_on_curve(discount, discount_clock, exercise, pd, r_star)?;
                let strike_i = zb_i_star / zb_val_star;
                let dbo = model.zerobond_option_on_curve(
                    discount,
                    discount_clock,
                    exercise,
                    value_date,
                    pd,
                    strike_i,
                    is_zcb_call,
                    self.integration_points,
                    self.std_devs,
                )?;
                total += amt * dbo;
            }
            total
                .all_lanes_finite()
                .then_some(total)
                .ok_or(Gaussian1dCapFloorError::Numerical)
        })
    }
}
