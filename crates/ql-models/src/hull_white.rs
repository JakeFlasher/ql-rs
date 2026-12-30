#[doc(hidden)]
pub mod forward_bond_option;
pub use forward_bond_option::{HwBondCashflow, HwBondOptionError};

use crate::short_rate::decay_integral_ratio;
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_math::MathError;

pub(crate) fn zcb_option_from_factors<T: Real>(
    pe: T,
    pm: T,
    strike: T,
    sigma_p: T,
    is_call: bool,
) -> T {
    if sigma_p.val() <= 0.0 {
        let intrinsic = if is_call {
            pm - strike * pe
        } else {
            strike * pe - pm
        };
        if intrinsic.val() != 0.0 {
            return intrinsic.max_val(T::zero());
        }
        // 1^NaN = 1: zero primal correction, NaN only on moving moneyness
        // jets. Real equality compares primals, not derivative lanes.
        let kink = (T::one() + intrinsic).powf(f64::NAN) - T::one();
        if sigma_p.val() == 0.0 {
            // Fixed-ATM right-volatility jet, including mixed factor risk.
            return pm * (sigma_p - sigma_p * sigma_p * sigma_p / 24.0)
                / std::f64::consts::TAU.sqrt()
                + kink;
        }
        return kink;
    }
    if pe.val() <= 0.0 || pm.val() <= 0.0 || strike.val() < 0.0 {
        return T::from_f64(f64::NAN);
    }
    // Both legs are already discounted and sigma_p is the total deviation.
    ql_vol::black76_undiscounted(pm, strike * pe, sigma_p, T::one(), is_call)
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HullWhite1F<T: Real> {
    pub a: T,
    pub sigma: T,
}
impl<T: Real> HullWhite1F<T> {
    pub fn b_factor(&self, t: f64, big_t: f64) -> T {
        let dt = big_t - t;
        decay_integral_ratio(self.a * dt) * dt
    }
    fn short_rate_variance(&self, t: f64) -> T {
        // Unit-sigma variance factor; callers supply sigma squared.
        decay_integral_ratio(self.a * (2.0 * t)) * t
    }
    pub fn zcb_affine_coeffs(
        &self,
        curve: &impl YieldTermStructure<T>,
        t: f64,
        big_t: f64,
    ) -> (T, T) {
        let b = self.b_factor(t, big_t);
        let p0t = curve.discount_factor(t);
        let p0_t = curve.discount_factor(big_t);
        let f = curve.instantaneous_forward(t);
        let var_r = self.short_rate_variance(t);
        let a = (p0_t / p0t)
            * (f * b - T::from_f64(0.5) * self.sigma * self.sigma * b * b * var_r).exp();
        (a, b)
    }
    pub fn zcb_price(&self, curve: &impl YieldTermStructure<T>, t: f64, big_t: f64, r_t: T) -> T {
        let (a, b) = self.zcb_affine_coeffs(curve, t, big_t);
        a * (-b * r_t).exp()
    }
    pub fn zcb_call_put(
        &self,
        curve: &impl YieldTermStructure<T>,
        expiry: f64,
        maturity: f64,
        strike: T,
        is_call: bool,
    ) -> T {
        let pe = curve.discount_factor(expiry);
        let pm = curve.discount_factor(maturity);
        let b = self.b_factor(expiry, maturity);
        let var_r = self.short_rate_variance(expiry);
        let sigma_p = self.sigma * b * var_r.sqrt();
        zcb_option_from_factors(pe, pm, strike, sigma_p, is_call)
    }
    /// Payer or receiver with strictly increasing payments after expiry.
    /// Missing accruals default to one year. Negative strikes and finite negative
    /// mean reversion are supported.
    pub fn swaption_jamshidian(
        &self,
        curve: &impl YieldTermStructure<T>,
        expiry: f64,
        payment_times: &[f64],
        accrual: &[f64],
        fixed: T,
        payer: bool,
    ) -> Result<T, MathError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if payment_times.is_empty() {
                return Ok(T::zero());
            }
            validate_swaption_schedule(expiry, payment_times, accrual)?;
            if ![self.a, self.sigma, fixed]
                .iter()
                .all(Real::all_lanes_finite)
            {
                return Err(MathError::NonFiniteEvaluation);
            }
            if self.sigma.val() < 0. {
                return Err(MathError::NotBracketed);
            }
            let sd = self.sigma * self.short_rate_variance(expiry).sqrt();
            price_fixed_swaption(
                curve,
                expiry,
                payment_times,
                accrual,
                fixed,
                payer,
                |start, end| sd * (-self.a * (start - expiry)).exp() * self.b_factor(start, end),
            )
            .map_err(|e| match e {
                HwBondOptionError::UndefinedRisk => MathError::Singular,
                HwBondOptionError::InvalidTerms | HwBondOptionError::Numerical => {
                    MathError::NonFiniteEvaluation
                }
            })
        })
    }
}

// Keep the discounted schedule in the original curve's time coordinates.
// Calibration trials only change the scale of the Gaussian loadings.
pub(crate) struct FixedSwaptionLeg<T: Real> {
    start: f64,
    start_discount: T,
    end: f64,
    payments: Vec<(f64, T, f64)>,
    pub floating: T,
}

pub(crate) struct FixedSwaptionBasket<T: Real> {
    pub terms: Vec<forward_bond_option::GaussianTerm<T>>,
    pub strike: T,
    pub diff: T,
    pub is_call: bool,
}

impl<T: Real> FixedSwaptionLeg<T> {
    pub fn sample(
        curve: &impl YieldTermStructure<T>,
        start: f64,
        payments: &[f64],
        accruals: &[f64],
    ) -> Result<Self, HwBondOptionError> {
        validate_swaption_schedule(start, payments, accruals)
            .map_err(|_| HwBondOptionError::InvalidTerms)?;
        let discount = |t| {
            let p = curve.discount_factor(t);
            (p.all_lanes_finite() && p.val() > 0.)
                .then_some(p)
                .ok_or(HwBondOptionError::InvalidTerms)
        };
        let ds = discount(start)?;
        let mut flows = Vec::with_capacity(payments.len());
        for (i, &time) in payments.iter().enumerate() {
            flows.push((
                time,
                discount(time)?,
                accruals.get(i).copied().unwrap_or(1.),
            ));
        }
        let &(end, df, _) = flows.last().ok_or(HwBondOptionError::InvalidTerms)?;
        let floating = if (ds.val() - df.val()).abs() <= f64::EPSILON.sqrt() * df.val() {
            ql_curves::discount_growth(curve, start, ds, end, df) * df
        } else {
            ds - df
        };
        Ok(Self {
            start,
            start_discount: ds,
            end,
            payments: flows,
            floating,
        })
    }

    pub fn annuity(&self) -> T {
        self.payments
            .iter()
            .fold(T::zero(), |a, &(_, df, tau)| a + df * tau)
    }

    pub fn basket(
        &self,
        fixed: T,
        payer: bool,
        relative_vol: impl Fn(f64, f64) -> T,
    ) -> Result<FixedSwaptionBasket<T>, HwBondOptionError> {
        use ql_vol::gaussian_exposure::{CashSum, GaussianTerm};
        let reverse = fixed.val() < 0.;
        let numeraire = if reverse { self.end } else { self.start };
        let mut strike = self.start_discount;
        let mut net = CashSum::new(T::zero());
        let mut terms = Vec::with_capacity(self.payments.len() + 1);
        for &(time, df, accrual) in &self.payments {
            let coupon = fixed * accrual;
            if !coupon.all_lanes_finite() {
                return Err(HwBondOptionError::InvalidTerms);
            }
            // The final coupon can be much smaller than a tick of principal.
            // Accumulate it separately before applying the floating-leg PV.
            let fee = coupon * df;
            net.add(fee);
            let (time, pv) = if time == self.end {
                net.add(-self.floating);
                let redemption = coupon.mul_add(df, df);
                if reverse {
                    strike = redemption;
                    (self.start, self.start_discount)
                } else {
                    (self.end, redemption)
                }
            } else {
                (time, if reverse { -fee } else { fee })
            };
            if pv.val() != 0. || pv.has_nonzero_derivative_lanes() {
                let vol = relative_vol(time.min(numeraire), time.max(numeraire));
                if !pv.all_lanes_finite() || !vol.all_lanes_finite() {
                    return Err(HwBondOptionError::Numerical);
                }
                terms.push(GaussianTerm { pv, vol });
            }
        }
        let diff = if reverse { -net.value() } else { net.value() };
        Ok(FixedSwaptionBasket {
            terms,
            strike,
            diff,
            is_call: payer == reverse,
        })
    }
}

/// Choose the start or terminal bond as numeraire so every other cash
/// flow has nonnegative weight. Reflect the shock when using the terminal bond.
/// Supply the total standard deviation of each bond ratio in chronological
/// order. Missing trailing accruals are one year, as in HullWhite1F.
#[doc(hidden)]
pub fn price_fixed_swaption<T: Real>(
    curve: &impl YieldTermStructure<T>,
    start: f64,
    payments: &[f64],
    accruals: &[f64],
    fixed: T,
    payer: bool,
    relative_vol: impl Fn(f64, f64) -> T,
) -> Result<T, HwBondOptionError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !fixed.all_lanes_finite() {
            return Err(HwBondOptionError::InvalidTerms);
        }
        let leg = FixedSwaptionLeg::sample(curve, start, payments, accruals)?;
        let b = leg.basket(fixed, payer, relative_vol)?;
        ql_vol::gaussian_exposure::positive_basket_option(b.terms, b.strike, b.diff, b.is_call)
    })
}

pub(crate) fn validate_swaption_schedule(
    expiry: f64,
    payment_times: &[f64],
    accruals: &[f64],
) -> Result<(), MathError> {
    if !expiry.is_finite() || payment_times.iter().chain(accruals).any(|x| !x.is_finite()) {
        return Err(MathError::NonFiniteEvaluation);
    }
    if expiry < 0.
        || payment_times.first().is_none_or(|&t| t <= expiry)
        || payment_times.windows(2).any(|w| w[0] >= w[1])
        || accruals.iter().any(|&a| a <= 0.)
        || accruals.len() > payment_times.len()
    {
        return Err(MathError::NotBracketed);
    }
    Ok(())
}
