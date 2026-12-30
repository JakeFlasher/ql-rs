//! Holder-extensible European options (`QuantLib::HolderExtensibleOption`,
//! `QuantLib::AnalyticHolderExtensibleOptionEngine`, Longstaff 1990 *"Pricing Options with
//! Extendible Maturities: Analysis and Applications"*), with complete critical-boundary
//! regime classification and implicit differentiation of the decision boundaries
//! across `f64`, `Dual`, `Dual2`, and `TapeVar`, and dated term-structure lifecycle support.

use crate::{DecisionVanilla, EquityDecisionError};
use ql_ad::{Real, TapeScope};
use ql_instruments::{
    CashflowDiscount, DatedCashflowError, DatedEquityMarket, DatedEquityMarketError, OptionType,
};
use ql_models::ql_curves::{YieldTermStructure, curve_time};
use ql_time::{Date, DayCounter};
use ql_vol::black76_price;
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Error)]
pub enum HolderExtensibleError {
    #[error("invalid holder-extensible option parameters or dates: {0}")]
    InvalidInput(&'static str),
    #[error("missing historical election or spot observation on {0}")]
    MissingObservation(Date),
    #[error("critical exercise boundary root failed to converge or lift")]
    BoundaryFailure,
    #[error("non-finite holder-extensible option valuation")]
    Numerical,
    #[error(transparent)]
    EquityMarket(#[from] DatedEquityMarketError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
}

/// Scalar specification for a Longstaff (1990) / QuantLib [`HolderExtensibleOptionSpec`].
///
/// At initial expiry $T_1$, the holder chooses the maximum of:
/// - immediate exercise $\bigl(\phi(S_{T_1} - K_1)\bigr)^+$,
/// - paying extension fee $A \ge 0$ at $T_1$ to extend into a European option with strike $K_2$
///   and expiry $T_2 > T_1$: $V_{\text{BS}}(S_{T_1}, K_2, T_2 - T_1) - A$,
/// - lapsing for $0$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HolderExtensibleOptionSpec<T: Real = f64> {
    pub spot: T,
    pub first_strike: T,
    pub second_strike: T,
    pub extension_fee: T,
    pub first_expiry: T,
    pub second_expiry: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
    pub is_call: bool,
}

/// Detailed valuation report for [`AnalyticHolderExtensibleOptionEngine`].
#[derive(Clone, Debug, PartialEq)]
pub struct HolderExtensibleValuation<T: Real = f64> {
    pub npv: T,
    pub european_t1_npv: T,
    pub extension_value: T,
    /// Primal spot intervals $(I_{\text{lo}}, I_{\text{hi}}) \subseteq (0, \infty)$ at $T_1$ on
    /// which extending strictly dominates both immediate exercise and lapse.
    pub extension_intervals: Vec<(f64, f64)>,
}

/// Terminal piecewise-linear fallback when residual variance $v_2 = \sigma \sqrt{T_2 - T_1}$ vanishes:
/// $H(S) = \max\bigl(D_{\text{pay1}}(\phi(S - K_1))^+, (\phi(\alpha_S S - \beta_K))^+ - A, 0\bigr)$.
#[allow(clippy::too_many_arguments)]
fn price_zero_residual_vol<T: Real>(
    f1: T,
    df_r1: T,
    v1: T,
    df_pay1: T,
    k1: T,
    alpha_s: T,
    beta_k: T,
    fee: T,
    is_call: bool,
) -> HolderExtensibleValuation<T> {
    let bs1 = |strike: T| {
        if v1.val() == 0. {
            let intrinsic = if is_call { f1 - strike } else { strike - f1 };
            df_r1 * intrinsic.max_val(T::zero())
        } else {
            black76_price(f1, strike, v1, T::one(), df_r1, is_call)
        }
    };
    let euro_t1 = df_pay1 * bs1(k1);
    // At T1 both alternatives are scaled intrinsic values. The one entering
    // the money first wins until the steeper line, if any, overtakes it.
    let k_ext = (if is_call { beta_k + fee } else { beta_k - fee }) / alpha_s;
    let extend_first = if k_ext.val() == k1.val() {
        alpha_s.val() > df_pay1.val()
            || (alpha_s.val() == df_pay1.val()
                && (alpha_s - df_pay1).has_nonzero_derivative_lanes())
    } else {
        (k_ext.val() < k1.val()) == is_call
    };
    let (near, a, far, b) = if extend_first {
        (k_ext, alpha_s, k1, df_pay1)
    } else {
        (k1, df_pay1, k_ext, alpha_s)
    };
    let mut npv = if extend_first { a * bs1(near) } else { euro_t1 };
    let edge = if is_call { f64::INFINITY } else { 0. };
    let cross = if b.val() > a.val() {
        let strike = far + a * (far - near) / (b - a);
        if strike.val() > 0. {
            npv += (b - a) * bs1(strike);
            strike.val()
        } else {
            edge
        }
    } else {
        edge
    };
    let (start, end) = if extend_first {
        (near.val(), cross)
    } else {
        (cross, edge)
    };
    let (lo, hi) = if is_call { (start, end) } else { (end, start) };
    HolderExtensibleValuation {
        npv,
        european_t1_npv: euro_t1,
        extension_value: npv - euro_t1,
        extension_intervals: if lo < hi { vec![(lo, hi)] } else { Vec::new() },
    }
}

struct HolderPeriod<T> {
    funding: T,
    carry: T,
    payment: T,
    std_dev: T,
}

impl<T: Real> HolderExtensibleValuation<T> {
    fn checked(self) -> Result<Self, HolderExtensibleError> {
        if [self.npv, self.european_t1_npv, self.extension_value]
            .iter()
            .all(Real::all_lanes_finite)
        {
            Ok(self)
        } else {
            Err(HolderExtensibleError::Numerical)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn price_holder_extensible_from_factors<T: Real>(
    spot: T,
    k1: T,
    k2: T,
    fee_t1: T,
    is_call: bool,
    first: HolderPeriod<T>,
    second: HolderPeriod<T>,
    residual_logs: Option<(T, T)>,
) -> Result<HolderExtensibleValuation<T>, HolderExtensibleError> {
    let HolderPeriod {
        funding: df_r1,
        carry: df_q1,
        payment: df_pay1,
        std_dev: v1,
    } = first;
    let HolderPeriod {
        funding: df_r12,
        carry: df_q12,
        payment: df_pay2,
        std_dev: v2,
    } = second;
    let f1 = spot * (df_q1 / df_r1);
    let alpha_s = df_pay2 * df_q12;
    let beta_k = df_pay2 * df_r12 * k2;
    if [f1, alpha_s, beta_k, df_pay1, df_r1]
        .iter()
        .any(|x| !x.all_lanes_finite() || x.val() <= 0.)
        || ![v1, v2, fee_t1].iter().all(Real::all_lanes_finite)
    {
        return Err(HolderExtensibleError::Numerical);
    }

    if v2.val() == 0. {
        if v2.has_nonzero_derivative_lanes() {
            return Err(HolderExtensibleError::BoundaryFailure);
        }
        return Ok(price_zero_residual_vol(
            f1, df_r1, v1, df_pay1, k1, alpha_s, beta_k, fee_t1, is_call,
        ));
    }

    if v1.val() == 0. {
        if v1.has_nonzero_derivative_lanes() {
            return Err(HolderExtensibleError::BoundaryFailure);
        }
        let intr1 = if is_call {
            df_pay1 * (f1 - k1).max_val(T::zero())
        } else {
            df_pay1 * (k1 - f1).max_val(T::zero())
        };
        let euro_t1 = df_r1 * intr1;
        let ext_val_t1 =
            black76_price(alpha_s * f1, beta_k, v2, T::one(), T::one(), is_call) - fee_t1;
        let best_t1 = intr1.max_val(ext_val_t1).max_val(T::zero());
        let npv = df_r1 * best_t1;
        let ext = npv - euro_t1;
        let intervals = if ext_val_t1.val() > intr1.val() {
            vec![(f1.val(), f1.val())]
        } else {
            Vec::new()
        };
        return Ok(HolderExtensibleValuation {
            npv,
            european_t1_npv: euro_t1,
            extension_value: ext,
            extension_intervals: intervals,
        });
    }

    let euro_t1 = df_pay1 * black76_price(f1, k1, v1, T::one(), df_r1, is_call);
    let f2 = f1 * (df_q12 / df_r12);
    let v_tot = crate::volatility_jet(&[v1, v2], &[1., 1.], 1., v1.val().hypot(v2.val()));
    // A free extension dominating immediate exercise for every spot is
    // exactly the later European. Avoid subtracting nearly equal CDFs.
    let dominates = if is_call {
        alpha_s.val() >= df_pay1.val() && beta_k.val() <= alpha_s.val() * k1.val()
    } else {
        beta_k.val() >= alpha_s.val().max(df_pay1.val()) * k1.val()
    };
    if fee_t1.val() == 0. && dominates {
        let npv =
            df_r1 * (df_pay2 * black76_price(f2, k2, v_tot, T::one(), df_r12, is_call) - fee_t1);
        let mut extension_value = npv - euro_t1;
        // For adjacent expiries integrate the Black derivatives at the
        // midpoint. The residual variance and both prepaid increments can
        // survive even when the two vanilla marks have rounded identically.
        let small = f64::EPSILON.sqrt();
        if v2.val() <= small.sqrt() * v1.val() {
            let (dr, dq) = match residual_logs {
                Some((r, q)) => (r.exp_m1(), q.exp_m1()),
                None => (df_r12 - 1., df_q12 - 1.),
            };
            let dp = df_pay2 - df_pay1;
            let share_change = (dp + df_pay2 * dq) / df_pay1;
            let strike_change = ((k2 - k1) + k2 * ((dp + df_pay2 * dr) / df_pay1)) / k1;
            if share_change.val().abs().max(strike_change.val().abs()) <= small * v1.val().min(1.) {
                let dv = v2 * (v2 / (v_tot + v1));
                let sd = v1 + dv * 0.5;
                let log = ql_math::scaled_math::log_ratio(f1, k1) + (share_change * 0.5).ln_1p()
                    - (strike_change * 0.5).ln_1p();
                let d1 = log / sd + sd * 0.5;
                let sign = if is_call { 1. } else { -1. };
                let delta = f1 * share_change * (d1 * sign).norm_cdf()
                    - k1 * strike_change * ((d1 - sd) * sign).norm_cdf();
                let vega = f1 * (T::one() + share_change * 0.5) * d1.norm_pdf();
                extension_value = df_r1 * (df_pay1 * (delta * sign + vega * dv) - fee_t1);
            }
        }
        return Ok(HolderExtensibleValuation {
            npv,
            european_t1_npv: euro_t1,
            extension_value,
            extension_intervals: vec![(0., f64::INFINITY)],
        });
    }
    let initial = DecisionVanilla {
        is_call,
        forward: f1,
        strike: k1,
        discount: df_pay1,
        stddev: T::zero(),
    };
    let extended = DecisionVanilla {
        is_call,
        forward: f2,
        strike: k2,
        discount: df_r12 * df_pay2,
        stddev: v2,
    };
    let mut extension_intervals = Vec::new();
    let premium = initial
        .holder_increment(extended, fee_t1, v1, &mut extension_intervals)
        .map_err(|e| match e {
            EquityDecisionError::Boundary => HolderExtensibleError::BoundaryFailure,
            _ => HolderExtensibleError::Numerical,
        })?;
    let extension_value = df_r1 * premium;
    Ok(HolderExtensibleValuation {
        npv: euro_t1 + extension_value,
        european_t1_npv: euro_t1,
        extension_value,
        extension_intervals,
    })
}

/// Longstaff (1990) decision-date valuation of [`HolderExtensibleOptionSpec`].
pub struct AnalyticHolderExtensibleOptionEngine;

impl AnalyticHolderExtensibleOptionEngine {
    pub fn price_details<T: Real>(
        spec: &HolderExtensibleOptionSpec<T>,
    ) -> Result<HolderExtensibleValuation<T>, HolderExtensibleError> {
        TapeScope::rollback_on_err(|| {
            if ![
                spec.spot,
                spec.first_strike,
                spec.second_strike,
                spec.extension_fee,
                spec.first_expiry,
                spec.second_expiry,
                spec.rate,
                spec.div_yield,
                spec.vol,
            ]
            .iter()
            .all(Real::all_lanes_finite)
                || spec.spot.val() <= 0.0
                || spec.first_strike.val() <= 0.0
                || spec.second_strike.val() <= 0.0
                || spec.extension_fee.val() < 0.0
                || spec.first_expiry.val() < 0.0
                || spec.second_expiry.val() <= spec.first_expiry.val()
                || spec.vol.val() <= 0.0
            {
                return Err(HolderExtensibleError::InvalidInput(
                    "invalid HolderExtensibleOptionSpec parameters",
                ));
            }
            let t1 = spec.first_expiry;
            let tau = spec.second_expiry - t1;
            let df_r1 = (-spec.rate * t1).exp();
            let df_q1 = (-spec.div_yield * t1).exp();
            let df_r12 = (-spec.rate * tau).exp();
            let df_q12 = (-spec.div_yield * tau).exp();
            let v1 = if t1.val() == 0.0 {
                // Check before sqrt can erase the active time derivative.
                if t1.has_nonzero_derivative_lanes() {
                    return Err(HolderExtensibleError::BoundaryFailure);
                }
                T::zero()
            } else {
                spec.vol * t1.sqrt()
            };
            let v2 = spec.vol * tau.sqrt();

            price_holder_extensible_from_factors(
                spec.spot,
                spec.first_strike,
                spec.second_strike,
                spec.extension_fee,
                spec.is_call,
                HolderPeriod {
                    funding: df_r1,
                    carry: df_q1,
                    payment: T::one(),
                    std_dev: v1,
                },
                HolderPeriod {
                    funding: df_r12,
                    carry: df_q12,
                    payment: T::one(),
                    std_dev: v2,
                },
                Some((-spec.rate * tau, -spec.div_yield * tau)),
            )?
            .checked()
        })
    }

    pub fn price<T: Real>(
        spec: &HolderExtensibleOptionSpec<T>,
    ) -> Result<T, HolderExtensibleError> {
        Ok(Self::price_details(spec)?.npv)
    }
}

pub fn try_price_holder_extensible_option<T: Real>(
    spec: &HolderExtensibleOptionSpec<T>,
) -> Result<T, HolderExtensibleError> {
    AnalyticHolderExtensibleOptionEngine::price(spec)
}

/// Recorded holder action once `as_of > first_expiry` on [`DatedHolderExtensibleOption`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HolderExtensibleStatus {
    Extended,
    ExercisedFirst,
    Lapsed,
}

/// Dated wrapper for [`HolderExtensibleOptionSpec`] supporting pre-decision (`as_of <= first_expiry`)
/// and post-decision (`first_expiry < as_of <= second_expiry`) valuation over [`DatedEquityMarket`]
/// or explicit [`YieldTermStructure`] curves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedHolderExtensibleOption<T: Real = f64> {
    pub option_type: OptionType,
    pub first_strike: T,
    pub second_strike: T,
    pub extension_fee: T,
    pub first_expiry: Date,
    pub second_expiry: Date,
    pub first_payment: Date,
    pub second_payment: Date,
    pub fee_payment: Date,
    pub notional: T,
}

impl<T: Real> DatedHolderExtensibleOption<T> {
    pub fn new(
        option_type: OptionType,
        first_strike: T,
        second_strike: T,
        extension_fee: T,
        first_expiry: Date,
        second_expiry: Date,
        notional: T,
    ) -> Result<Self, HolderExtensibleError> {
        TapeScope::rollback_on_err(|| {
            let option = Self {
                option_type,
                first_strike,
                second_strike,
                extension_fee,
                first_expiry,
                second_expiry,
                first_payment: first_expiry,
                second_payment: second_expiry,
                fee_payment: first_expiry,
                notional,
            };
            option.validate()?;
            Ok(option)
        })
    }

    fn validate(&self) -> Result<(), HolderExtensibleError> {
        if ![
            self.first_strike,
            self.second_strike,
            self.extension_fee,
            self.notional,
        ]
        .iter()
        .all(Real::all_lanes_finite)
            || self.first_strike.val() <= 0.
            || self.second_strike.val() <= 0.
            || self.extension_fee.val() < 0.
            || self.notional.val() <= 0.
            || self.second_expiry <= self.first_expiry
        {
            return Err(HolderExtensibleError::InvalidInput(
                "invalid DatedHolderExtensibleOption strikes, fee, notional, or dates",
            ));
        }
        if self.first_payment < self.first_expiry
            || self.second_payment < self.second_expiry
            || self.fee_payment < self.first_expiry
        {
            return Err(HolderExtensibleError::InvalidInput(
                "payment dates cannot precede their corresponding exercise/decision dates",
            ));
        }
        Ok(())
    }

    pub fn with_payment_dates(
        mut self,
        first_payment: Date,
        second_payment: Date,
        fee_payment: Date,
    ) -> Result<Self, HolderExtensibleError> {
        self.first_payment = first_payment;
        self.second_payment = second_payment;
        self.fee_payment = fee_payment;
        self.validate()?;
        Ok(self)
    }

    fn value(
        &self,
        spot: T,
        df_fee: T,
        first: HolderPeriod<T>,
        second: HolderPeriod<T>,
    ) -> Result<HolderExtensibleValuation<T>, HolderExtensibleError> {
        let mut v = price_holder_extensible_from_factors(
            spot,
            self.first_strike,
            self.second_strike,
            self.extension_fee * df_fee,
            self.option_type.is_call(),
            first,
            second,
            None,
        )?;
        v.npv *= self.notional;
        v.european_t1_npv *= self.notional;
        v.extension_value *= self.notional;
        v.checked()
    }

    fn std_dev(variance: T) -> Result<T, HolderExtensibleError> {
        if variance.val() > 0. {
            Ok(variance.sqrt())
        } else if variance.has_nonzero_derivative_lanes() {
            Err(HolderExtensibleError::BoundaryFailure)
        } else {
            Ok(T::zero())
        }
    }

    /// Price on or before `first_expiry` against a [`DatedEquityMarket`].
    pub fn price(
        &self,
        as_of: Date,
        spot: T,
        market: &DatedEquityMarket<T>,
    ) -> Result<HolderExtensibleValuation<T>, HolderExtensibleError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if as_of > self.first_expiry {
                return Err(HolderExtensibleError::MissingObservation(self.first_expiry));
            }
            if !spot.all_lanes_finite() || spot.val() <= 0.0 {
                return Err(HolderExtensibleError::InvalidInput("spot must be positive"));
            }
            let df_r1 = market
                .risk_free
                .relative_discount(as_of, self.first_expiry)?;
            let df_q1 = market.carry.relative_discount(as_of, self.first_expiry)?;
            let df_pay1 = market
                .risk_free
                .relative_discount(self.first_expiry, self.first_payment)?;
            let df_r12 = market
                .risk_free
                .relative_discount(self.first_expiry, self.second_expiry)?;
            let df_q12 = market
                .carry
                .relative_discount(self.first_expiry, self.second_expiry)?;
            let df_pay2 = market
                .risk_free
                .relative_discount(self.second_expiry, self.second_payment)?;
            let df_fee = market
                .risk_free
                .relative_discount(self.first_expiry, self.fee_payment)?;

            let var1 = market
                .variance
                .variance_increment(as_of, self.first_expiry)?;
            let var2 = market
                .variance
                .variance_increment(self.first_expiry, self.second_expiry)?;
            let v1 = Self::std_dev(var1)?;
            let v2 = Self::std_dev(var2)?;
            self.value(
                spot,
                df_fee,
                HolderPeriod {
                    funding: df_r1,
                    carry: df_q1,
                    payment: df_pay1,
                    std_dev: v1,
                },
                HolderPeriod {
                    funding: df_r12,
                    carry: df_q12,
                    payment: df_pay2,
                    std_dev: v2,
                },
            )
        })
    }

    /// Price on or before `first_expiry` against [`YieldTermStructure`] risk-free and dividend curves
    /// and constant annualized volatility `vol`.
    #[allow(clippy::too_many_arguments)]
    pub fn price_with_curves<
        R: YieldTermStructure<T> + ?Sized,
        Q: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        as_of: Date,
        spot: T,
        risk_free: &R,
        dividend: &Q,
        clock: &DayCounter,
        vol: T,
    ) -> Result<HolderExtensibleValuation<T>, HolderExtensibleError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if as_of > self.first_expiry {
                return Err(HolderExtensibleError::MissingObservation(self.first_expiry));
            }
            if !spot.all_lanes_finite()
                || spot.val() <= 0.0
                || !vol.all_lanes_finite()
                || vol.val() <= 0.0
            {
                return Err(HolderExtensibleError::InvalidInput(
                    "spot and vol must be strictly positive",
                ));
            }
            let disc_r = CashflowDiscount::new(risk_free, clock, as_of)?;
            let disc_q = CashflowDiscount::new(dividend, clock, as_of)?;

            let df_r1 = disc_r.at(self.first_expiry)?;
            let df_q1 = disc_q.at(self.first_expiry)?;
            let df_pay1 = disc_r.at(self.first_payment)? / df_r1;
            let df_r2 = disc_r.at(self.second_expiry)?;
            let df_r12 = df_r2 / df_r1;
            let df_q12 = disc_q.at(self.second_expiry)? / df_q1;
            let df_pay2 = disc_r.at(self.second_payment)? / df_r2;
            let df_fee = disc_r.at(self.fee_payment)? / df_r1;

            let t1 = curve_time(clock, as_of, self.first_expiry);
            let tau = curve_time(clock, as_of, self.second_expiry) - t1;
            if !t1.is_finite() || t1 < 0.0 || !tau.is_finite() || tau < 0.0 {
                return Err(HolderExtensibleError::InvalidInput("invalid year fraction"));
            }
            let v1 = if t1 == 0.0 {
                T::zero()
            } else {
                vol * t1.sqrt()
            };
            let v2 = vol * tau.sqrt();

            self.value(
                spot,
                df_fee,
                HolderPeriod {
                    funding: df_r1,
                    carry: df_q1,
                    payment: df_pay1,
                    std_dev: v1,
                },
                HolderPeriod {
                    funding: df_r12,
                    carry: df_q12,
                    payment: df_pay2,
                    std_dev: v2,
                },
            )
        })
    }

    /// Seasoned valuation after `first_expiry` given the recorded `status` (and optional past
    /// exercise fixing if awaiting delayed settlement).
    pub fn price_seasoned(
        &self,
        as_of: Date,
        spot: T,
        market: &DatedEquityMarket<T>,
        status: HolderExtensibleStatus,
        past_fixing: Option<T>,
    ) -> Result<T, HolderExtensibleError> {
        TapeScope::rollback_on_err(|| {
            if as_of <= self.first_expiry {
                return Err(HolderExtensibleError::InvalidInput(
                    "use `price` on or before first_expiry",
                ));
            }
            self.validate()?;
            let is_call = self.option_type.is_call();
            let exercise = |date: Date, strike: T| {
                let fixing = past_fixing
                    .or_else(|| (date == as_of).then_some(spot))
                    .ok_or(HolderExtensibleError::MissingObservation(date))?;
                if !fixing.all_lanes_finite() || fixing.val() <= 0. {
                    return Err(HolderExtensibleError::InvalidInput(
                        "exercise fixing must be finite and positive",
                    ));
                }
                Ok((if is_call {
                    fixing - strike
                } else {
                    strike - fixing
                })
                .max_val(T::zero()))
            };
            let discount = |date| market.risk_free.relative_discount(as_of, date);
            let value = match status {
                HolderExtensibleStatus::Lapsed => T::zero(),
                HolderExtensibleStatus::ExercisedFirst if as_of > self.first_payment => T::zero(),
                HolderExtensibleStatus::ExercisedFirst => {
                    let intr = exercise(self.first_expiry, self.first_strike)?;
                    self.notional * discount(self.first_payment)? * intr
                }
                HolderExtensibleStatus::Extended => {
                    let fee = if as_of <= self.fee_payment {
                        self.extension_fee * discount(self.fee_payment)?
                    } else {
                        T::zero()
                    };
                    let option = if as_of > self.second_payment {
                        T::zero()
                    } else if as_of >= self.second_expiry {
                        discount(self.second_payment)?
                            * exercise(self.second_expiry, self.second_strike)?
                    } else {
                        if !spot.all_lanes_finite() || spot.val() <= 0.0 {
                            return Err(HolderExtensibleError::InvalidInput(
                                "spot must be positive",
                            ));
                        }
                        let df_pay2 = discount(self.second_payment)?;
                        let df_r2 = discount(self.second_expiry)?;
                        let df_q2 = market.carry.relative_discount(as_of, self.second_expiry)?;
                        let var2 = market
                            .variance
                            .variance_increment(as_of, self.second_expiry)?;
                        let fwd = spot * (df_q2 / df_r2);
                        if !fwd.all_lanes_finite() || fwd.val() <= 0. {
                            return Err(HolderExtensibleError::Numerical);
                        }
                        black76_price(
                            fwd,
                            self.second_strike,
                            Self::std_dev(var2)?,
                            T::one(),
                            df_pay2,
                            is_call,
                        )
                    };
                    self.notional * (option - fee)
                }
            };
            value
                .all_lanes_finite()
                .then_some(value)
                .ok_or(HolderExtensibleError::Numerical)
        })
    }
}
