//! Fixed-bond delivery conditional on the issuer surviving to settlement.
//! Promised cash stops on default; immediate recovery is a fraction of
//! remaining face, not of redemption cash, accrued interest or market value.
use crate::{IsdaDiscount, SurvivalProbabilityCurve, interval_terms_from_values};
use ql_ad::{Dual, Real};
use ql_instruments::{DatedFixedBond, DatedFixedBondError};
use ql_math::brent_solve;
use ql_time::Date;
use thiserror::Error;

#[derive(Debug, Error, PartialEq)]
pub enum FrpBondError {
    #[error("invalid delivery, curve, recovery or benchmark terms")]
    InvalidTerms,
    #[error("unrepresentable conditional or reference-date valuation")]
    Numerical,
    #[error("bond price does not identify a decreasing hazard crossing in its bracket")]
    Unidentified,
    #[error("no two-sided calibration risk at the nonnegative hazard boundary")]
    BoundaryRisk,
    #[error(transparent)]
    Bond(#[from] DatedFixedBondError),
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrpBondValue<T> {
    /// Reference-date currency PVs of the delivery basket, excluding all
    /// recoveries before delivery and all coupons detached at delivery.
    pub promised_pv: T,
    pub recovery_pv: T,
    pub pv_at_reference: T,
    pub discount_to_delivery: T,
    pub survival_to_delivery: T,
    /// Value in delivery-date currency, *conditional* on survival there.
    pub conditional_dirty_cash: T,
    pub dirty_per_100: T,
    pub accrued_per_100: f64,
    pub clean_per_100: T,
}
fn t(origin: Date, d: Date) -> f64 {
    (i64::from(d.days()) - i64::from(origin.days())) as f64 / 365.
}
fn positive<T: Real>(v: T) -> bool {
    v.all_lanes_finite() && v.val() > 0.
}

/// Original owned promised cash and extinguished face (not redemption cash).
pub(crate) fn delivery_events(bond: &DatedFixedBond, delivery: Date) -> Vec<(Date, f64, f64)> {
    let mut events = vec![(delivery, 0., 0.)];
    for cf in bond.cashflows().iter().filter(|c| {
        c.payment_date > delivery
            && c.coupon
                .is_none_or(|q| q.ex_coupon_date.is_none_or(|ex| delivery < ex))
    }) {
        events.push((cf.payment_date, cf.amount, 0.));
    }
    for p in bond
        .principal_payments()
        .iter()
        .filter(|p| p.payment_date > delivery)
    {
        events.push((p.payment_date, 0., p.face_repaid));
    }
    events
}

/// Live issuer at the common curve reference; both curves use ACT/365F.
/// Delivery is ex same-day cash, on/after issue and before final principal.
/// This is neither a claim on an already defaulted issuer nor recovery payable
/// if default occurs before a forward buyer takes delivery.
pub fn price_dated_frp_bond<T: Real>(
    bond: &DatedFixedBond,
    delivery: Date,
    discount: &IsdaDiscount<T>,
    credit: &SurvivalProbabilityCurve<T>,
    recovery: T,
) -> Result<FrpBondValue<T>, FrpBondError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        use FrpBondError::{InvalidTerms, Numerical};
        let origin = discount.reference_date();
        if !discount.valid()
            || credit.validate_nodes().is_err()
            || origin != credit.reference_date
            || delivery < origin
            || !recovery.all_lanes_finite()
            || !(0.0..=1.).contains(&recovery.val())
        {
            return Err(InvalidTerms);
        }
        let face = bond.outstanding_face(delivery)?;
        let accrued = bond.accrued_per_100(delivery)?;
        let start = t(origin, delivery);
        let end = t(
            origin,
            bond.principal_payments()
                .last()
                .ok_or(InvalidTerms)?
                .payment_date,
        );
        let mut events: Vec<_> = delivery_events(bond, delivery)
            .into_iter()
            .map(|(d, c, p)| (t(origin, d), c, p))
            .collect();
        for &k in credit
            .pillar_times
            .iter()
            .chain(discount.knots())
            .filter(|&&k| start < k && k < end)
        {
            events.push((k, 0., 0.));
        }
        events.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut cf, mut rec, mut outstanding) = (T::zero(), T::zero(), 0.);
        let mut right = end;
        let mut dr = discount.discount_factor(end);
        if !positive(dr) {
            return Err(Numerical);
        }
        for &(left, cash, repaid) in events.iter().rev() {
            if left < right {
                let dl = discount.discount_factor(left);
                if !positive(dl) {
                    return Err(Numerical);
                }
                let d = dr / dl;
                let hh = credit.hazard_rate(right) * (right - left);
                let q = (-hh).exp();
                if !positive(d) || !hh.all_lanes_finite() || !q.all_lanes_finite() {
                    return Err(Numerical);
                }
                let m =
                    interval_terms_from_values([T::one(), d, T::one(), q, hh], left, right, left).0;
                if !m.all_lanes_finite() || m.val() < 0. {
                    return Err(Numerical);
                }
                cf = cf * q * d;
                rec = (rec * q * d) + (m * recovery) * outstanding;
                dr = dl;
                right = left;
            }
            cf += T::from_f64(cash);
            outstanding += repaid;
        }
        let s = credit.survival_probability(start);
        // Roll backward conditional on life, never divide two tiny survivals.
        // An unrepresentable delivery probability is not evidence of a cashless claim.
        if !positive(s) {
            return Err(Numerical);
        }
        let dirty = cf + rec;
        let per = dirty / face * 100.;
        let p = (cf * dr) * s;
        let r = (rec * dr) * s;
        if ![cf, rec, dirty, per, per - accrued, p, r, p + r]
            .iter()
            .all(|v| v.all_lanes_finite())
        {
            return Err(Numerical);
        }
        Ok(FrpBondValue {
            promised_pv: p,
            recovery_pv: r,
            pv_at_reference: p + r,
            discount_to_delivery: dr,
            survival_to_delivery: s,
            conditional_dirty_cash: dirty,
            dirty_per_100: per,
            accrued_per_100: accrued,
            clean_per_100: per - accrued,
        })
    })
}

#[derive(Clone, Copy, Debug)]
pub struct DatedFrpBenchmark<'a, T> {
    pub bond: &'a DatedFixedBond,
    pub delivery: Date,
    /// Price per 100 remaining face. For ASWs use the actual contract's
    /// identifiable fair clean price at its market spread and original delivery.
    pub clean_per_100: T,
    /// Select a downward price crossing within a finite nonnegative interval.
    /// A distressed/high-recovery price need not identify a global unique root.
    pub hazard_bracket: (f64, f64),
}

/// Bootstrap backward-flat ACT/365F intensities against the delivery prices.
/// Pillars are increasing final principal dates. At a zero-hazard solution
/// the price can be fitted, but a two-sided sensitivity through zero is not valid.
pub fn bootstrap_dated_frp<T: Real>(
    discount: &IsdaDiscount<T>,
    recovery: T,
    quotes: &[DatedFrpBenchmark<'_, T>],
) -> Result<SurvivalProbabilityCurve<T>, FrpBondError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        use FrpBondError::{InvalidTerms, Unidentified};
        let refd = discount.reference_date();
        let mut times = Vec::new();
        for b in quotes {
            let t = t(
                refd,
                b.bond
                    .principal_payments()
                    .last()
                    .ok_or(InvalidTerms)?
                    .payment_date,
            );
            let (lo, hi) = b.hazard_bracket;
            if !lo.is_finite()
                || !hi.is_finite()
                || lo < 0.
                || hi <= lo
                || t <= 0.
                || times.last().is_some_and(|&v| t <= v)
                || !b.clean_per_100.all_lanes_finite()
            {
                return Err(InvalidTerms);
            }
            times.push(t);
        }
        let mut curve =
            SurvivalProbabilityCurve::try_new(refd, times, vec![T::zero(); quotes.len()])
                .map_err(|_| InvalidTerms)?;
        let dp = discount.map(|v| v.val());
        let dd = discount.map(|v| Dual::<1>::from_value(v.val()));
        for (i, b) in quotes.iter().enumerate() {
            let accrued = b.bond.accrued_per_100(b.delivery)?;
            let target = b.clean_per_100 + accrued;
            if !positive(target) {
                return Err(InvalidTerms);
            }
            let mut trial = curve.to_ad(
                &curve
                    .hazard_rates
                    .iter()
                    .map(|x| x.val())
                    .collect::<Vec<_>>(),
            );
            let mut residual = |h: f64| {
                trial.hazard_rates[i] = h;
                let p = price_dated_frp_bond(b.bond, b.delivery, &dp, &trial, recovery.val())?
                    .dirty_per_100;
                // Bounded scale for the bracket, not an absolute price tolerance.
                Ok::<_, FrpBondError>((p - target.val()) / p.abs().max(target.val()))
            };
            let (lo, hi) = b.hazard_bracket;
            let left = residual(lo)?;
            let right = residual(hi)?;
            // A bracket spanning only price roundoff cannot identify an intensity.
            if left < 0. || right > 0. || left - right <= 32. * f64::EPSILON {
                return Err(Unidentified);
            }
            let h = brent_solve(|v| residual(v).unwrap_or(f64::NAN), lo, hi, 0., 300)
                .map_err(|_| Unidentified)?;
            let mut slopes = curve.to_ad(
                &curve
                    .hazard_rates
                    .iter()
                    .map(|x| Dual::<1>::from_value(x.val()))
                    .collect::<Vec<_>>(),
            );
            slopes.hazard_rates[i] = Dual::variable(h, 0);
            let slope = price_dated_frp_bond(
                b.bond,
                b.delivery,
                &dd,
                &slopes,
                Dual::from_value(recovery.val()),
            )?
            .dirty_per_100
            .d[0];
            if !slope.is_finite() || slope >= 0. {
                return Err(Unidentified);
            }
            curve.hazard_rates[i] = T::from_f64(h);
            // At a converged root, x -> x - F(x)/F'_0 has zero x-derivative.
            // One centered evaluation transports the implicit gradient, a second
            // its full mixed Hessian, including previously bootstrapped nodes.
            for _ in 0..if T::needs_second_order() { 2 } else { 1 } {
                let p = price_dated_frp_bond(b.bond, b.delivery, discount, &curve, recovery)?
                    .dirty_per_100;
                let err = p - target;
                if err.val().abs() / target.val() > 2e-12 {
                    return Err(Unidentified);
                }
                let risk = (err - err.val()) / slope;
                if !risk.all_lanes_finite() {
                    return Err(Unidentified);
                }
                if h == 0. && risk.has_nonzero_derivative_lanes() {
                    return Err(FrpBondError::BoundaryRisk);
                }
                curve.hazard_rates[i] -= risk;
            }
        }
        Ok(curve)
    })
}
