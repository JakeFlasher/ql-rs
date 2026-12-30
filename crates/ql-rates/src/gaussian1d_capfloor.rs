//! One-factor Gaussian (`Gaussian1dModel`) cap/floor and Jamshidian swaption engines
//! (`Gaussian1dCapFloorEngine`, `Gaussian1dJamshidianSwaptionEngine`, `bracket_r_star`)
//! supporting both [`DatedGsrModel`] and [`DatedMarkovFunctional`].

use crate::dated_capfloor::coupon_gap;
use crate::dated_gsr::checked_bond;
use crate::dated_markov_functional::{
    DatedMarkovFunctional, MarkovFunctionalError, MfPayoffExtrapolation, MfStateProcess,
};
use crate::{
    DatedCapFloor, DatedCapFloorStrike, DatedCapFloorValue, DatedCapFloorletValue, DatedGsrError,
    DatedGsrModel,
};
use ql_ad::{Real, try_ift_lift_1d_fallible};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, RateIndex, SwapValuationDates, YieldTermStructure,
};
use ql_instruments::{DatedIborSwap, IborCoupon, IborCouponError, IndexMarket, SwapType};
use ql_math::{GaussianQuadratureRule, MathError, probabilist_gauss_hermite, try_brent_solve};
use ql_time::{Date, DayCounter};
use ql_vol::gaussian_exposure::{GaussianTerm, gaussian_exposure_pair};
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
    /// Optional affine model for exact coupon-bond exposure and forward projections.
    #[doc(hidden)]
    fn as_gsr(&self) -> Option<&DatedGsrModel<T>> {
        None
    }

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
    fn as_gsr(&self) -> Option<&DatedGsrModel<T>> {
        Some(self)
    }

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
            Ok(checked_bond(self.zerobond_standardized(
                T::one(),
                T::one(),
                t,
                big_t,
                z,
            ))?)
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
            let p0_t_star = checked_bond(curve.discount_factor(self.forward_measure_time()))?;
            Ok(checked_bond(self.numeraire(p0_t, p0_t_star, t, z))?)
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

// Signed loading of the bond ratio P(t,a) / P(t,b). Compute G(t,b)
// minus G(t,a) as one integral, also when a and b are close together.
pub(super) fn bond_loading<T: Real>(m: &DatedGsrModel<T>, t: f64, dev: T, a: f64, b: f64) -> T {
    let left = a.min(b).max(t);
    let width = m.mean_reversion_decay(t, left) * m.g_factor(left, a.max(b)) * dev;
    if a > b { -width } else { width }
}

// Under the payment measure a deposit's growth is tilted by
// exp(−loading(start,end) loading(end,pay)). Return the adjustment
// separately so a small payment lag is still visible in the coupon gap.
pub(super) fn payment_shift<T: Real>(
    m: &DatedGsrModel<T>,
    c: &IborCoupon,
    f: T,
) -> Result<T, Gaussian1dCapFloorError> {
    let start = c.fixing_value_date();
    let end = c.fixing_end_date();
    if end == c.payment_date() {
        return Ok(T::zero());
    }
    let tau = c
        .index()
        .day_counter()
        .year_fraction(start, end, None, None);
    let t = m.time_from_reference(c.fixing_date())?;
    let dev = m.deviation(0., t);
    let ts = m.time_from_reference(start)?;
    let te = m.time_from_reference(end)?;
    let tp = m.time_from_reference(c.payment_date())?;
    if tp < t {
        return Err(Gaussian1dCapFloorError::InvalidDates);
    }
    let lag = -bond_loading(m, t, dev, ts, te) * bond_loading(m, t, dev, te, tp);
    let shift = f.mul_add(T::from_f64(tau), T::one()) * lag.exp_m1() / tau;
    shift
        .all_lanes_finite()
        .then_some(shift)
        .ok_or(Gaussian1dCapFloorError::Numerical)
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

pub(crate) enum GaussianCouponGrid {
    Spline(Vec<f64>, MfPayoffExtrapolation),
    Hermite(GaussianQuadratureRule),
}

impl Gaussian1dIntegrationRule {
    pub(crate) fn prepare<T: Real>(self) -> Result<GaussianCouponGrid, Gaussian1dCapFloorError> {
        match self {
            Self::CubicSplineGrid {
                integration_points,
                std_devs,
                extrapolation,
            } if MfStateProcess::<T>::valid_grid(std_devs, integration_points) => {
                Ok(GaussianCouponGrid::Spline(
                    MfStateProcess::<T>::standard_y_grid(std_devs, integration_points),
                    extrapolation,
                ))
            }
            Self::GaussHermite { order } if order >= 2 => Ok(GaussianCouponGrid::Hermite(
                probabilist_gauss_hermite(order)?,
            )),
            _ => Err(Gaussian1dCapFloorError::InvalidTerms),
        }
    }
}

impl GaussianCouponGrid {
    // Use identical states and numeraire weights for naked coupons and embedded options.
    pub(crate) fn integrate<
        T: Real,
        M: Gaussian1dRateModel<T> + ?Sized,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        model: &M,
        market: &IndexMarket<'_, F>,
        (discount, clock): (&D, &DayCounter),
        coupon: &IborCoupon,
        payer: Option<bool>,
        cash: impl Fn(T, T) -> T,
    ) -> Result<T, Gaussian1dCapFloorError> {
        let fixing = coupon.fixing_date();
        let value = coupon.fixing_value_date();
        let end = coupon.fixing_end_date();
        let index = coupon.index();
        // An at-par stub projects the resolved deposit, which need not run
        // for the full index tenor. The same dates enter naked and option PVs.
        let stub =
            end != coupon.fixing_maturity_date() || index.value_date(fixing).ok() != Some(value);
        let at = |z: f64| -> Result<T, Gaussian1dCapFloorError> {
            let z = T::from_f64(z);
            let fwd = if !stub {
                model.ibor_forward_rate(index, market, fixing, fixing, z)?
            } else if let Some(gsr) = model.as_gsr() {
                gsr.projected_ibor_rate(index, market, value, end, fixing, z)?
            } else {
                let bond =
                    |d| model.zerobond_on_curve(market.forward, market.curve_clock, fixing, d, z);
                let tau = index.day_counter().year_fraction(value, end, None, None);
                ql_math::scaled_math::log_ratio(bond(value)?, bond(end)?).exp_m1() / tau
            };
            let df = model.zerobond_on_curve(discount, clock, fixing, coupon.payment_date(), z)?;
            let num = model.numeraire_on_curve(discount, clock, fixing, z)?;
            Ok(cash(fwd, df) / num)
        };
        Ok(match self {
            Self::Spline(nodes, extrapolation) => {
                let values = nodes
                    .iter()
                    .copied()
                    .map(at)
                    .collect::<Result<Vec<_>, _>>()?;
                crate::gaussian_spline::GaussianSpline::new(nodes, &values, true)
                    .integrate_gaussian(*extrapolation, payer)
            }
            Self::Hermite(rule) => {
                let mut sum = T::zero();
                for (&z, &w) in rule.nodes().iter().zip(rule.weights()) {
                    sum += at(z)? * w;
                }
                sum
            }
        })
    }
}

/// One-factor Gaussian cap/floor pricing engine (`QuantLib::Gaussian1dCapFloorEngine`),
/// pricing [`DatedCapFloor`] under both [`DatedGsrModel`] and [`DatedMarkovFunctional`].
///
/// Handles multi-curve IBOR projection and collateral discounting, negatively-geared
/// coupons (`#3055`), collars, and discounted already-fixed caplets (`1da5678af`).
/// For GSR, coincident strikes use the exact payment-measure expectation
/// of the resolved deposit. The reported forward remains the index quote.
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
            let grid = self.rule.prepare::<T>()?;
            let disc_npv = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let disc_origin = CashflowDiscount::new(discount, discount_clock, origin)?;
            let npv_scale = T::one() / disc_origin.at(dates.npv_date)?;
            let num0 = model.numeraire_on_curve(discount, discount_clock, origin, T::zero())?;

            let mut optionlets = Vec::with_capacity(cap_floor.optionlets().len());
            let mut total_npv = ql_math::sample_moments::OrderedRiskSum::default();

            for row in cap_floor.optionlets() {
                let c = &row.coupon;
                if !dates.entitled_coupon(c.payment_date(), c.ex_coupon_date()) {
                    optionlets.push(DatedCapFloorletValue {
                        forward: None,
                        npv: T::zero(),
                    });
                    continue;
                }

                let fixing = c.fixing_date();
                let payment = c.payment_date();
                let accrual = c.accrual_fraction();
                let resolved = c.value_with_timing(market, 1., T::one(), T::zero(), row.timing)?;
                let fwd0 = resolved.adjusted_fixing;
                let fixed = if fixing <= market.as_of || fixing <= origin {
                    Some(fwd0)
                } else if let Some(gsr) = model.as_gsr()
                    && gsr.is_deterministic()
                    && !gsr.has_zero_vol_with_nonzero_derivatives()
                {
                    Some(resolved.fixing)
                } else {
                    None
                };

                // Strike and payoff are in coupon-rate units. A tiny gearing
                // can make an index-equivalent strike unrepresentable.
                let price_leg =
                    |rate_strike: T, omega: f64| -> Result<T, Gaussian1dCapFloorError> {
                        let payoff = |fwd| {
                            (coupon_gap(row.gearing, fwd, row.spread, rate_strike) * omega)
                                .max_val(T::zero())
                        };
                        // Negative gearing interchanges the extrapolated call and put tails.
                        let call = (omega > 0.) == (row.gearing.val() > 0.);
                        let pv_origin = grid.integrate(
                            model,
                            market,
                            (discount, discount_clock),
                            c,
                            Some(call),
                            |fwd, df| {
                                let strike = rate_strike - row.spread;
                                let floating = row.gearing * fwd;
                                // Keep QuantLib's discounted spline legs away from
                                // cancellation. Near a crossing combine the gap first.
                                if (floating.val() - strike.val()).abs()
                                    <= 1e-6 * floating.val().abs().max(row.spread.val().abs())
                                {
                                    payoff(fwd) * accrual * df
                                } else if matches!(grid, GaussianCouponGrid::Spline(..)) {
                                    ((floating * accrual * df - strike * accrual * df) * omega)
                                        .max_val(T::zero())
                                } else {
                                    ((floating - strike) * omega).max_val(T::zero()) * accrual * df
                                }
                            },
                        )? * num0;
                        Ok(pv_origin * npv_scale)
                    };
                let pv = match (fixed, row.strikes) {
                    (Some(fwd), _) => {
                        let df = disc_npv.at(payment)?;
                        row.fixed_price(fwd, df)
                    }
                    (_, DatedCapFloorStrike::Cap(k)) => price_leg(k, 1.)? * row.notional,
                    (_, DatedCapFloorStrike::Floor(k)) => price_leg(k, -1.)? * row.notional,
                    (_, DatedCapFloorStrike::Collar { cap, floor }) => {
                        if cap.val() == floor.val()
                            && let Some(gsr) = model.as_gsr()
                        {
                            // Coincident strikes reduce to a signed coupon.
                            // Independent strike lanes still need the same-side spread.
                            let shift = payment_shift(gsr, c, resolved.fixing)?;
                            let diff = if cap.same_value_and_risk(&floor) {
                                T::zero()
                            } else {
                                price_leg(cap, 1.)? - price_leg(floor, 1.)?
                            };
                            diff * row.notional
                                + row.discounted_gap(
                                    resolved.fixing,
                                    shift,
                                    floor,
                                    disc_npv.at(payment)?,
                                )
                        } else {
                            (price_leg(cap, 1.)? - price_leg(floor, -1.)?) * row.notional
                        }
                    }
                };
                total_npv.add(pv);
                if !pv.all_lanes_finite() {
                    return Err(Gaussian1dCapFloorError::Numerical);
                }
                optionlets.push(DatedCapFloorletValue {
                    forward: Some(fwd0),
                    npv: pv,
                });
            }

            let npv = total_npv.value();
            if !npv.all_lanes_finite() {
                return Err(Gaussian1dCapFloorError::Numerical);
            }
            Ok(DatedCapFloorValue { npv, optionlets })
        })
    }
}

/// Adaptive non-overflowing critical-state bracketing (`#3072` `e8e23873d`
/// `Gaussian1dJamshidianSwaptionEngine::bracketRStar`).
///
/// Widens each side up to twenty times, stopping at finite model values.
/// A sign comparison keeps tiny same-sign residuals from underflowing to zero.
pub fn bracket_r_star(
    mut finder: impl FnMut(f64) -> f64,
    mut min_state: f64,
    mut max_state: f64,
) -> Result<(f64, f64), Gaussian1dCapFloorError> {
    if !min_state.is_finite() || !max_state.is_finite() || min_state >= max_state {
        return Err(Gaussian1dCapFloorError::InvalidTerms);
    }
    let mut at = |x| ql_ad::TapeScope::probe(|| finder(x));
    let mut f_lower = at(min_state);
    let mut f_upper = at(max_state);
    for _ in 0..16 {
        let mid = min_state.midpoint(max_state);
        match (f_lower.is_finite(), f_upper.is_finite()) {
            (true, true) => break,
            (false, false) => {
                min_state = min_state.midpoint(mid);
                max_state = max_state.midpoint(mid);
                f_lower = at(min_state);
                f_upper = at(max_state);
            }
            (false, true) => {
                min_state = mid;
                f_lower = at(min_state);
            }
            (true, false) => {
                max_state = mid;
                f_upper = at(max_state);
            }
        }
    }
    if !f_lower.is_finite() || !f_upper.is_finite() || min_state >= max_state {
        return Err(Gaussian1dCapFloorError::NoCriticalState {
            min_state,
            max_state,
        });
    }
    let bracketed =
        |x: f64, y: f64| x == 0. || y == 0. || x.is_sign_positive() != y.is_sign_positive();
    let mut extend = |x: &mut f64, fx: &mut f64, other: f64, fy: f64, direction: f64| {
        let candidate = if *x * direction > 0. {
            *x * 2.
        } else if *x == 0. {
            direction
        } else {
            *x + direction * (*x - other).abs().max(1.)
        }
        .clamp(f64::MIN, f64::MAX);
        if candidate == *x {
            return true;
        }
        let f = at(candidate);
        if f.is_finite() {
            *x = candidate;
            *fx = f;
            return false;
        }
        // Keep the finite side of the frontier if an expansion overflowed.
        let mut bad = candidate;
        for _ in 0..16 {
            let mid = x.midpoint(bad);
            let f = at(mid);
            if f.is_finite() {
                *x = mid;
                *fx = f;
                if bracketed(f, fy) {
                    break;
                }
            } else {
                bad = mid;
            }
        }
        true
    };
    let (mut lower_stuck, mut upper_stuck) = (false, false);
    for _ in 0..20 {
        if bracketed(f_lower, f_upper) || (lower_stuck && upper_stuck) {
            break;
        }
        if !lower_stuck {
            lower_stuck = extend(&mut min_state, &mut f_lower, max_state, f_upper, -1.);
        }
        if !upper_stuck && !bracketed(f_lower, f_upper) {
            upper_stuck = extend(&mut max_state, &mut f_upper, min_state, f_lower, 1.);
        }
    }
    if bracketed(f_lower, f_upper) {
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
/// Affine GSR models integrate the signed bond portfolio directly under
/// the value-date measure, including deterministic and multi-root cases.
/// A single positive payment reduces to a bond option even when its
/// strike lies outside the model's attainable range of bond prices.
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
            // Work per unit nominal. Neither the exercise boundary nor
            // its implicit derivatives depend on the position size.
            let flows = active_fixed
                .iter()
                .map(|f| (f.payment_date, fixed_rate * f.fraction))
                .chain(std::iter::once((float_accrual_end, T::one())))
                .collect::<Vec<_>>();

            // Payment-lag par-nominal adjustment matching gaussian1djamshidianswaptionengine.cpp:142-179.
            let disc = CashflowDiscount::new(discount, discount_clock, origin)?;
            let df_val = disc.at(value_date)?;
            let mut par_nominal = T::one();
            for c in active_floating {
                let acc_end = c.accrual_end();
                let pay_d = c.payment_date();
                if pay_d > acc_end {
                    let df_s = disc.at(c.accrual_start())?;
                    let df_e = disc.at(acc_end)?;
                    let df_p = disc.at(pay_d)?;
                    par_nominal -= (df_s - df_e) * (T::one() - df_p / df_e) / df_val;
                }
            }

            let is_zcb_call = swap.side() != SwapType::Payer;
            let position = |unit: T| {
                let pv = unit * notional;
                pv.all_lanes_finite()
                    .then_some(pv)
                    .ok_or(Gaussian1dCapFloorError::Numerical)
            };
            if let Some(gsr) = model.as_gsr() {
                let expiry = gsr.time_from_reference(exercise)?;
                let start = gsr.time_from_reference(value_date)?;
                let cash = flows
                    .iter()
                    .map(|&(date, amount)| {
                        Ok(ql_models::HwBondCashflow {
                            payment_time: gsr.time_from_reference(date)?,
                            discount: disc.at(date)?,
                            amount,
                        })
                    })
                    .collect::<Result<Vec<_>, Gaussian1dCapFloorError>>()?;
                if fixed_rate.val() >= 0. {
                    return position(
                        gsr.forward_coupon_bond_option(
                            expiry,
                            start,
                            df_val,
                            &cash,
                            par_nominal,
                            is_zcb_call,
                        )
                        .map_err(DatedGsrError::from)?,
                    );
                }
                let scale = gsr.bond_volatility_scale(expiry, start);
                let mut terms = Vec::with_capacity(cash.len() + 1);
                terms.push(GaussianTerm {
                    pv: par_nominal * df_val,
                    vol: T::zero(),
                });
                terms.extend(cash.iter().map(|f| GaussianTerm {
                    pv: -f.amount * f.discount,
                    vol: scale * gsr.g_factor(start, f.payment_time),
                }));
                let (payer, receiver) =
                    gaussian_exposure_pair(&terms).map_err(DatedGsrError::from)?;
                return position(if is_zcb_call { receiver } else { payer });
            }

            let option = |date, strike| {
                model.zerobond_option_on_curve(
                    discount,
                    discount_clock,
                    exercise,
                    value_date,
                    date,
                    strike,
                    is_zcb_call,
                    self.integration_points,
                    self.std_devs,
                )
            };
            if flows.len() == 2 && flows[0].0 == float_accrual_end {
                let amount = T::one() + flows[0].1;
                if amount.val() > 0. && par_nominal.val() > 0. {
                    return position(amount * option(float_accrual_end, par_nominal / amount)?);
                }
            }

            let eval_residual = |y: T| -> Result<T, Gaussian1dCapFloorError> {
                let zb_val =
                    model.zerobond_on_curve(discount, discount_clock, exercise, value_date, y)?;
                let mut val = par_nominal;
                for &(pd, amt) in &flows {
                    let zb_i =
                        model.zerobond_on_curve(discount, discount_clock, exercise, pd, y)?;
                    val -= amt * (zb_i / zb_val);
                }
                Ok(val)
            };

            let scalar = |z| eval_residual(T::from_f64(z)).map(T::val);
            // A tail can lie outside the model domain. Preserve the first
            // callback error if the entire bracket search fails to price.
            let mut priced = false;
            let mut failure = None;
            let trial = |z| match scalar(z) {
                Ok(v) => {
                    priced |= v.is_finite();
                    v
                }
                Err(e) => {
                    failure.get_or_insert(e);
                    f64::NAN
                }
            };
            let (lo, hi) = bracket_r_star(trial, -8., 8.)
                .map_err(|e| if priced { e } else { failure.unwrap_or(e) })?;
            let root = try_brent_solve(scalar, lo, hi, 1e-10, 1000, Gaussian1dCapFloorError::Math)?;

            let slope = ql_ad::TapeScope::probe(|| {
                let bond = |date| {
                    model
                        .zerobond_on_curve_jet_z(discount, discount_clock, exercise, date, root)
                        .map(|(price, dy, _)| (price.val(), dy.val()))
                };
                let (base, base_y) = bond(value_date)?;
                let mut slope = 0.;
                for &(pd, amt) in &flows {
                    let (p, p_y) = bond(pd)?;
                    let ratio_y = (p_y - (p / base) * base_y) / base;
                    slope -= amt.val() * ratio_y;
                }
                Ok::<_, Gaussian1dCapFloorError>(slope)
            })?;
            let r_star = try_ift_lift_1d_fallible(root, slope, eval_residual, |_| {
                Gaussian1dCapFloorError::Numerical
            })?;

            let zb_val_star =
                model.zerobond_on_curve(discount, discount_clock, exercise, value_date, r_star)?;
            let mut total = T::zero();
            let mut remaining = par_nominal;
            for (i, &(pd, amt)) in flows.iter().enumerate() {
                let zb_i_star =
                    model.zerobond_on_curve(discount, discount_clock, exercise, pd, r_star)?;
                let ratio = zb_i_star / zb_val_star;
                // Keep the solved price and enforce Σ amount × strike = par
                // in the derivatives of the final unit redemption.
                let strike = if i == active_fixed.len() {
                    T::from_f64(ratio.val()) + (remaining - remaining.val())
                } else {
                    remaining -= amt * ratio;
                    ratio
                };
                total += amt * option(pd, strike)?;
            }
            position(total)
        })
    }
}
