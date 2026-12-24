//! Mark an actual FRP bond at the observation/ownership date. Recovery is an
//! immediate fraction of the remaining face; the mark is not a time-zero PV
//! assigned to one future realized CIR state.
use crate::{
    AffineCondition, AffineSurvivalError, DatedAffineSurvival, IsdaDiscount,
    affine_default_cash::{
        AffineDefaultCash, CashError, affine_default_cash_segment, affine_discount_segment, finite,
        passive_zero,
    },
    dated_affine_survival::weighted_cash,
    dated_risky_bond::delivery_events,
};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope, sum_products};
use ql_instruments::{DatedFixedBond, DatedFixedBondError};
use ql_time::{Date, DayCounter};

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ConditionalFrpError {
    #[error("invalid FRP terms or discount/reference/ACT/365F clock")]
    Input,
    #[error("conditional default-cash quadrature did not converge")]
    Integration,
    #[error("conditional cash or risk is not representable")]
    Numerical,
    #[error(transparent)]
    Survival(#[from] AffineSurvivalError),
    #[error(transparent)]
    Bond(#[from] DatedFixedBondError),
}
impl From<CashError> for ConditionalFrpError {
    fn from(e: CashError) -> Self {
        match e {
            CashError::Input => Self::Input,
            CashError::Integration => Self::Integration,
            CashError::Numerical => Self::Numerical,
            CashError::Survival(e) => Self::Survival(e),
        }
    }
}
type Result<T> = std::result::Result<T, ConditionalFrpError>;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConditionalFrpBondValue<T: Real = f64> {
    /// As-of currency amounts conditional on the specified information.
    pub promised_pv: T,
    pub recovery_pv: T,
    pub dirty_cash: T,
    pub dirty_per_100: T,
    pub accrued_per_100: f64,
    pub clean_per_100: T,
}

fn scaled<T: Real>(x: T, s: Wide) -> T {
    sum_products(&[(s, [x])])
}
fn years(a: Date, b: Date) -> f64 {
    (i64::from(b.days()) - i64::from(a.days())) as f64 / 365.
}
/// Immediate recovery of fractional face, given life at as_of (and optionally
/// the observed raw factor). Discount is independent of credit and anchored at
/// as_of; both curves use ACT/365F. Non-flat discounting uses estimated
/// quadrature on smooth segments; exhausted work/time resolution is an error.
pub fn price_conditional_affine_frp_bond<T: Real>(
    bond: &DatedFixedBond,
    as_of: Date,
    condition: AffineCondition<T>,
    discount: &IsdaDiscount<T>,
    law: &DatedAffineSurvival<T>,
    recovery: T,
) -> Result<ConditionalFrpBondValue<T>> {
    TapeScope::rollback_on_err(|| {
        if discount.reference_date() != as_of
            || !discount.valid()
            || law.day_counter() != &DayCounter::Act365Fixed
            || as_of < law.reference_date()
            || !recovery.all_lanes_finite()
            || !(0. ..=1.).contains(&recovery.val())
        {
            return Err(ConditionalFrpError::Input);
        }
        let face = bond.outstanding_face(as_of)?;
        let accrued = bond.accrued_per_100(as_of)?;
        let anchor = years(law.reference_date(), as_of);
        // Keep contractual dates on both original clocks. Adding two rounded
        // year fractions can move a genuine maturity beyond its last credit knot.
        let mut events: Vec<_> = delivery_events(bond, as_of)
            .into_iter()
            .map(|(d, c, p)| (years(law.reference_date(), d), years(as_of, d), c, p))
            .collect();
        let end = bond
            .principal_payments()
            .last()
            .ok_or(ConditionalFrpError::Input)?
            .payment_date;
        let (end_abs, end_local) = (years(law.reference_date(), end), years(as_of, end));
        let end_log = law.log_survival_span(anchor, end_abs, end_local, condition)?;
        for (abs, local) in discount
            .knots()
            .iter()
            .map(|&v| (anchor + v, v))
            .chain(law.knot_times().iter().map(|&v| (v, v - anchor)))
        {
            if anchor < abs && abs < end_abs && 0. < local && local < end_local {
                events.push((abs, local, 0., 0.));
            }
        }
        events.sort_by(|x, y| x.0.total_cmp(&y.0));
        // Price in the larger of local currency and per-100 units, so producing
        // one display does not require the other to have survived rounding.
        let w = Wide::from_f64;
        let ratio = w(100.) / w(face);
        let normal = if face < 100. { ratio } else { w(1.) };
        let (mut promised, mut recovered) = (Vec::new(), Vec::new());
        let mut outstanding = Wide::ZERO;
        let (mut right, mut right_local) = (end_abs, end_local);
        for &(left, local, cash, repaid) in events.iter().rev() {
            let (log_df, slope) = affine_discount_segment(discount, local)?;
            if left < right && !passive_zero(recovery) && !outstanding.is_zero() {
                let v = affine_default_cash_segment(
                    law,
                    condition,
                    anchor,
                    left,
                    right,
                    AffineDefaultCash {
                        log_discount_start: log_df,
                        log_discount_increment: slope * (right_local - local),
                        payout_start: recovery,
                        payout_end: recovery,
                        scale: outstanding * normal,
                    },
                )?;
                recovered.push((w(1.), [v]));
            }
            if cash != 0. {
                let l = if left == end_abs {
                    end_log
                } else {
                    law.log_survival_span(anchor, left, local, condition)?
                };
                promised.push((
                    w(1.),
                    [weighted_cash(l, None, log_df, T::one(), w(cash) * normal)?],
                ));
            }
            outstanding = outstanding + w(repaid);
            right = left;
            right_local = local;
        }
        let cf = finite(sum_products(&promised))?;
        let rec = finite(sum_products(&recovered))?;
        promised.extend(recovered);
        let total = finite(sum_products(&promised))?;
        let dirty = finite(scaled(total, w(1.) / normal))?;
        let per = finite(scaled(total, ratio / normal))?;
        Ok(ConditionalFrpBondValue {
            promised_pv: scaled(cf, w(1.) / normal),
            recovery_pv: scaled(rec, w(1.) / normal),
            dirty_cash: dirty,
            dirty_per_100: per,
            accrued_per_100: accrued,
            clean_per_100: finite(per - accrued)?,
        })
    })
}
