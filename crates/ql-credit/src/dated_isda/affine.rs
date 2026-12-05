//! An issued CDS conditional on life at the valuation date. Discount is
//! deterministic, not a proxy for correlated rates and credit.
use super::{CdsLegs, DatedCds, DatedCdsValue, IsdaDiscount, days};
use crate::{
    AffineCondition, AffineSurvivalError, CreditError, DatedAffineSurvival, ProtectionSide,
    affine_default_cash::{
        AffineDefaultCash, CashError, affine_default_cash_segment, affine_discount_segment,
    },
    dated_affine_survival::weighted_cash,
};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope, sum_products};
use ql_time::{Date, DayCounter};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CdsDefaultPayment {
    AtDefault,
    AtCouponPayment,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CdsDefaultPremium {
    None,
    /// Elapsed fraction of the full contractual coupon, zero before accrual starts.
    ProRata,
    FullCoupon,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CdsPremiumEntitlement {
    /// A coupon earned through its accrual end survives a later default.
    AccrualEnd,
    PaymentDate,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AffineCdsConvention {
    /// Original ISDA cash dates, prior-day premium survival and half-day accrued bias.
    /// The smooth affine default law is integrated, not replaced by flat forwards.
    IsdaHalfDay,
    /// Protection on (start, maturity], no prior-day/half-day shift. Coupon
    /// entitlement, the amount owed at default and its payment time are separate.
    Contract {
        premium_entitlement: CdsPremiumEntitlement,
        default_premium: CdsDefaultPremium,
        default_payment: CdsDefaultPayment,
    },
}
#[derive(Debug, thiserror::Error)]
pub enum AffineCdsError {
    #[error("invalid CDS terms, conditioning state or valuation clock")]
    Input,
    #[error("default or earned coupon cash would be payable before it is determined")]
    EarlyPayment,
    #[error("unrepresentable conditional CDS cash or fair quote")]
    Numerical,
    #[error(transparent)]
    Survival(#[from] AffineSurvivalError),
    #[error("conditional default-cash quadrature did not converge")]
    Integration,
}
impl From<CashError> for AffineCdsError {
    fn from(e: CashError) -> Self {
        match e {
            CashError::Input => Self::Input,
            CashError::Integration => Self::Integration,
            CashError::Numerical => Self::Numerical,
            CashError::Survival(e) => Self::Survival(e),
        }
    }
}
impl From<CreditError> for AffineCdsError {
    fn from(_: CreditError) -> Self {
        Self::Input
    }
}
type Result<T> = std::result::Result<T, AffineCdsError>;

struct Cash<'a, T: Real> {
    discount: &'a IsdaDiscount<T>,
    law: &'a DatedAffineSurvival<T>,
    condition: AffineCondition<T>,
    anchor: f64,
    anchor_days: f64,
    knots: &'a [(f64, f64)],
    scale: Wide,
}
// When a knot is a calendar date, change origins in integer days before
// dividing by 365. Adding two rounded year fractions can leave a closed horizon.
fn rebase(t: f64, offset_days: f64) -> f64 {
    let day = (365. * t).round();
    if day.abs() <= u32::MAX as f64 && day / 365. == t {
        (day + offset_days) / 365.
    } else {
        t + offset_days / 365.
    }
}
impl<T: Real> Cash<'_, T> {
    fn model_time(&self, t: f64) -> f64 {
        if let Ok(i) = self.knots.binary_search_by(|p| p.0.total_cmp(&t)) {
            self.knots[i].1
        } else {
            rebase(t, self.anchor_days)
        }
    }

    fn scheduled(&self, pay: f64, life: f64, fraction: f64) -> Result<T> {
        let l = if life <= 0. {
            T::zero()
        } else {
            self.law
                .log_survival_span(self.anchor, self.model_time(life), life, self.condition)?
        };
        let (df, _) = affine_discount_segment(self.discount, pay)?;
        Ok(weighted_cash(l, None, df, T::one(), self.scale * fraction)?)
    }
    // Linear payout across [lo, hi]; fixed is the payment time if default
    // settlement is deferred. Split where either log funding or hazard changes.
    fn event(&self, lo: f64, hi: f64, left: f64, right: f64, fixed: Option<f64>) -> Result<T> {
        if hi <= lo {
            return Ok(T::zero());
        }
        let at = |u| {
            if u == lo {
                left
            } else if u == hi {
                right
            } else {
                (right - left).mul_add((u - lo) / (hi - lo), left)
            }
        };
        let mut a = lo;
        let mut values = Vec::new();
        let k = &self.knots
            [self.knots.partition_point(|p| p.0 <= lo)..self.knots.partition_point(|p| p.0 < hi)];
        let deferred = fixed
            .map(|t| affine_discount_segment(self.discount, t).map(|p| p.0))
            .transpose()?;
        for b in k.iter().map(|p| p.0).chain([hi]) {
            let (l, v) = match deferred {
                Some(x) => (x, T::zero()),
                None => {
                    let (x, slope) = affine_discount_segment(self.discount, a)?;
                    (x, slope * (b - a))
                }
            };
            let x = affine_default_cash_segment(
                self.law,
                self.condition,
                self.anchor,
                self.model_time(a),
                self.model_time(b),
                AffineDefaultCash {
                    log_discount_start: l,
                    log_discount_increment: v,
                    payout_start: T::from_f64(at(a)),
                    payout_end: T::from_f64(at(b)),
                    scale: self.scale,
                },
            )?;
            values.push((Wide::from_f64(1.), [x]));
            a = b;
        }
        Ok(sum_products(&values))
    }
    fn contract(
        &self,
        cds: &DatedCds,
        eval: Date,
        include_today: bool,
        entitlement: CdsPremiumEntitlement,
        accrual: CdsDefaultPremium,
        payment: CdsDefaultPayment,
    ) -> Result<CdsLegs<T>> {
        let t = |d| days(eval, d) / 365.;
        let outstanding = |d, cutoff| d > cutoff || include_today && d == cutoff;
        let (mut mass, mut premium, mut aod) = (T::zero(), T::zero(), T::zero());
        for (i, p) in cds.periods.iter().enumerate() {
            if p.pay < p.end {
                return Err(AffineCdsError::EarlyPayment);
            }
            let earned = match entitlement {
                CdsPremiumEntitlement::AccrualEnd => p.end,
                CdsPremiumEntitlement::PaymentDate => p.pay,
            };
            // A rolled payment can fall after protection starts even when its
            // accrual already ended. This never creates pre-start protection.
            if outstanding(p.pay, eval) && outstanding(earned, cds.start) {
                premium += self.scheduled(t(p.pay), t(earned), p.fraction)?;
            }
            let start = if i == 0 {
                cds.start
            } else {
                cds.start.max(p.start)
            }
            .max(eval);
            if start >= p.end {
                continue;
            }
            let fix = (payment == CdsDefaultPayment::AtCouponPayment).then(|| t(p.pay));
            let (lo, hi) = (t(start), t(p.end));
            let m = self.event(lo, hi, 1., 1., fix)?;
            mass += m;
            match accrual {
                CdsDefaultPremium::None => (),
                CdsDefaultPremium::FullCoupon => aod += m * p.fraction,
                CdsDefaultPremium::ProRata => {
                    let a = start.max(p.start);
                    let accrued = p.fraction * days(p.start, a) / days(p.start, p.end);
                    aod += self.event(t(a), hi, accrued, p.fraction, fix)?;
                }
            }
        }
        let cash_df = outstanding(cds.cash, eval)
            .then(|| self.scheduled(t(cds.cash), 0., 1.))
            .transpose()?;
        Ok(CdsLegs {
            mass,
            premium,
            aod,
            cash_df,
        })
    }
}

/// Values both sides' original coupon, loss-of-face, rebate and upfront flows
/// in valuation-date currency (not a time-zero price assigned to an observed
/// later state). The deterministic ACT/365F discount curve is anchored at this
/// date; the affine law may have an earlier calibration origin. For ISDA the
/// inclusion flag also controls payments exactly on the step-in date. For a
/// contractual forward start it controls coupons whose entitlement falls
/// exactly on protection start, independently of when default can pay.
#[allow(clippy::too_many_arguments)]
pub fn price_dated_affine_cds<T: Real>(
    cds: &DatedCds,
    side: ProtectionSide,
    notional: f64,
    spread: T,
    upfront: T,
    recovery: T,
    discount: &IsdaDiscount<T>,
    law: &DatedAffineSurvival<T>,
    condition: AffineCondition<T>,
    convention: AffineCdsConvention,
    include_settlement_flows: bool,
) -> Result<DatedCdsValue<T>> {
    TapeScope::rollback_on_err(|| {
        let eval = discount.reference_date();
        if eval < cds.trade
            || eval < law.reference_date()
            || !discount.valid()
            || law.day_counter() != &DayCounter::Act365Fixed
            || matches!(condition,AffineCondition::State(x) if !x.all_lanes_finite() || x.val()<0.)
            || !notional.is_finite()
            || notional <= 0.
            || !spread.all_lanes_finite()
            || spread.val() < 0.
            || !upfront.all_lanes_finite()
            || !recovery.all_lanes_finite()
            || !(0. ..=1.).contains(&recovery.val())
        {
            return Err(AffineCdsError::Input);
        }
        let anchor_days = days(law.reference_date(), eval);
        let anchor = anchor_days / 365.;
        // On a floating market knot preserve the supplied time itself.
        let mut knots: Vec<_> = law
            .knot_times()
            .iter()
            .map(|&k| (rebase(k, -anchor_days), k))
            .chain(
                discount
                    .knots()
                    .iter()
                    .map(|&k| (k, rebase(k, anchor_days))),
            )
            .filter(|p| p.0 > 0.)
            .collect();
        knots.sort_by(|a, b| a.0.total_cmp(&b.0));
        knots.dedup_by(|a, b| a.0 == b.0);
        let w = Wide::from_f64(1.);
        let mark = |scale: Wide| -> Result<_> {
            TapeScope::rollback_on_err(|| {
                let cash = Cash {
                    discount,
                    law,
                    condition,
                    anchor,
                    anchor_days,
                    knots: &knots,
                    scale,
                };
                let legs = match convention {
                    AffineCdsConvention::IsdaHalfDay => cds.isda_legs(
                        eval,
                        include_settlement_flows,
                        include_settlement_flows,
                        |p, l, f| cash.scheduled(p, l, f),
                        |a, b, o| match o {
                            Some(z) => cash.event(a, b, a - z, b - z, None),
                            None => cash.event(a, b, 1., 1., None),
                        },
                        |t| cash.scheduled(t, 0., 1.),
                    )?,
                    AffineCdsConvention::Contract {
                        premium_entitlement,
                        default_premium,
                        default_payment,
                    } => cash.contract(
                        cds,
                        eval,
                        include_settlement_flows,
                        premium_entitlement,
                        default_premium,
                        default_payment,
                    )?,
                };
                legs.settle(
                    side,
                    notional,
                    spread,
                    upfront,
                    recovery,
                    cds.rebate_fraction,
                    w / scale,
                )
                .map_err(|_| AffineCdsError::Numerical)
            })
        };
        // A unit probability can underflow even though the notional loss and its
        // risk are representable. Work in a common cash scale before contracting
        // the signed position; use unit scale if larger intermediate cash overflows.
        let scale = w.scale_exp2((Wide::from_f64(notional).exp2 - 1).max(0));
        match mark(scale) {
            Err(
                AffineCdsError::Numerical
                | AffineCdsError::Survival(AffineSurvivalError::Numerical),
            ) if scale.exp2 != w.exp2 => mark(w),
            value => value,
        }
    })
}
