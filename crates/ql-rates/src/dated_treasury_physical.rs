//! Previously agreed, physically deliverable Treasury forward. The short
//! elects the best currency invoice at one notice date for one delivery.
use crate::{PreparedTreasuryQuality, TreasuryQualityMeasure};
use ql_ad::ScaledJetCoeff as Wide;
use ql_math::gaussian_envelope::{
    GaussianEnvelopeError, GaussianEnvelopeOptions, gaussian_lower_envelope,
};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum TreasuryPhysicalError {
    #[error("a physical forward must use the delivery-bond measure")]
    WrongMeasure,
    #[error("invalid physical forward strike or accuracy")]
    Terms,
    #[error("requested cash or quote accuracy is not representable")]
    Numerical,
    #[error("physical quote work budget exhausted")]
    WorkLimit,
    #[error(transparent)]
    Envelope(#[from] GaussianEnvelopeError),
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreasuryPhysicalValue {
    pub expected_seller_cash: f64,
    pub seller_npv: f64,
    pub npv_error_bound: f64,
    pub intervals: usize,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreasuryPhysicalQuote {
    /// Fixed clean invoice quote in points per 100 (before applying each CF).
    pub quote_100: f64,
    pub error_bound: f64,
    pub evaluations: usize,
    pub intervals: usize,
}
mod rollback;
mod window;
pub use window::*;

type Result<T> = std::result::Result<T, TreasuryPhysicalError>;
fn of(x: f64) -> Wide {
    Wide::from_f64(x)
}
fn abs(w: Wide) -> Wide {
    if w.hi < 0. { -w } else { w }
}
fn finite(w: Wide) -> Result<f64> {
    let x = w.to_f64();
    x.is_finite()
        .then_some(x)
        .ok_or(TreasuryPhysicalError::Numerical)
}
fn outward(w: Wide, upper: bool) -> Result<f64> {
    let x = finite(w)?;
    let d = w - of(x);
    let v = if upper && d.hi > 0. {
        x.next_up()
    } else if !upper && d.hi < 0. {
        x.next_down()
    } else {
        x
    };
    v.is_finite()
        .then_some(v)
        .ok_or(TreasuryPhysicalError::Numerical)
}
fn validate(o: GaussianEnvelopeOptions) -> Result<()> {
    if o.abs_tolerance.is_finite() && o.abs_tolerance > 0. && o.max_intervals > 0 {
        Ok(())
    } else {
        Err(TreasuryPhysicalError::Terms)
    }
}
// A coupon term with a given loading has a positive value in every
// Gaussian state. Match no-smaller nominal cash term-by-term; do not infer
// dominance merely from prices at one or two sampled states.
fn sign_candidates(p: &PreparedTreasuryQuality, positive: bool) -> Vec<usize> {
    let rows = p.nominal_profiles();
    let cf = p.conversion_factors();
    let terms = rows
        .iter()
        .map(|r| {
            let mut v = r.terms.clone();
            v.sort_by(|a, b| a.1.total_cmp(&b.1).then(b.0.total_cmp(&a.0)));
            v
        })
        .collect::<Vec<_>>();
    (0..rows.len())
        .filter(|&i| {
            !(0..rows.len()).any(|j| {
                if j == i
                    || (positive && cf[i] > cf[j])
                    || (!positive && cf[i] < cf[j])
                    || rows[i].constant < rows[j].constant
                {
                    return false;
                }
                let (a, b) = (&terms[i], &terms[j]);
                if a.len() < b.len() {
                    return false;
                }
                let mut k = 0;
                for &(m, h) in b {
                    while k < a.len() && a[k].1 < h {
                        k += 1;
                    }
                    if k == a.len() || a[k].1 != h || a[k].0 < m {
                        return false;
                    }
                    k += 1;
                }
                // Keep the first of exactly equivalent issues if their slopes tie.
                j < i || cf[i] != cf[j] || rows[i].constant != rows[j].constant || a != b
            })
        })
        .collect()
}
impl PreparedTreasuryQuality {
    fn physical_cost(
        &self,
        k: f64,
        options: GaussianEnvelopeOptions,
        indices: &[usize],
    ) -> Result<(f64, Wide, usize)> {
        if self.measure() != TreasuryQualityMeasure::DeliveryForward {
            return Err(TreasuryPhysicalError::WrongMeasure);
        }
        validate(options)?;
        if !k.is_finite() {
            return Err(TreasuryPhysicalError::Terms);
        }
        let mut costs = Vec::with_capacity(indices.len());
        let mut loss = Wide::ZERO;
        for &i in indices {
            let mut x = self.nominal_profiles()[i].clone();
            let cf = self.conversion_factors()[i];
            // Keep the clean invoice apart from the accrued/coupon cash, even
            // when either addition to principal would round the smaller leg away.
            let strike = -of(k) * cf;
            let hi = finite(strike)?;
            let rem = strike - of(hi);
            let lo = finite(rem)?;
            x.terms.push((hi, 0.));
            if lo != 0. {
                x.terms.push((lo, 0.));
            }
            let e = abs(rem - of(lo));
            if (e - loss).hi > 0. {
                loss = e;
            }
            costs.push(x);
        }
        let budget = outward(of(options.abs_tolerance) - loss, false)?;
        if budget <= 0. {
            return Err(TreasuryPhysicalError::Numerical);
        }
        let env = gaussian_lower_envelope(
            &costs,
            GaussianEnvelopeOptions {
                abs_tolerance: budget,
                ..options
            },
        )?;
        Ok((env.value, of(env.error_bound) + loss, env.intervals))
    }

    /// The seller receives max_i{CF_i·K − clean_i(Z)}. Report the discounted
    /// value on the whole contract face; the integration tolerance is in
    /// *unadjusted delivery price points per 100*, not whole-lot currency.
    pub fn physical_forward_value(
        &self,
        strike_100: f64,
        options: GaussianEnvelopeOptions,
    ) -> Result<TreasuryPhysicalValue> {
        let (c, error, intervals) = self.physical_cost(
            strike_100,
            options,
            &sign_candidates(self, strike_100 >= 0.),
        )?;
        let lot = of(self.contract_face()) / 100.;
        let pv_per_point = lot * self.delivery_discount();
        let v = pv_per_point * (-c);
        let seller_npv = finite(v)?;
        Ok(TreasuryPhysicalValue {
            expected_seller_cash: finite(lot * (-c))?,
            seller_npv,
            npv_error_bound: outward(error * pv_per_point + abs(v - of(seller_npv)), true)?,
            intervals,
        })
    }

    /// Solve for zero PV of a previously fixed quote, not the expected
    /// min of adjusted clean prices. The tolerance is in quote points;
    /// max_intervals is a total integration budget across all root trials.
    pub fn fair_physical_forward(
        &self,
        options: GaussianEnvelopeOptions,
    ) -> Result<TreasuryPhysicalQuote> {
        if self.measure() != TreasuryQualityMeasure::DeliveryForward {
            return Err(TreasuryPhysicalError::WrongMeasure);
        }
        validate(options)?;
        let cfs = self.conversion_factors();
        let positive = sign_candidates(self, true);
        let negative = sign_candidates(self, false);
        let mut guess = f64::INFINITY;
        for (p, &cf) in self.nominal_profiles().iter().zip(cfs) {
            let mut s = of(p.constant);
            for &(m, _) in &p.terms {
                s = s + of(m);
            }
            guess = guess.min(finite(s / cf)?);
        }
        let mut lower = f64::NEG_INFINITY;
        let mut upper = f64::INFINITY;
        if self.nominal_profiles().iter().all(|p| p.constant >= 0.) {
            lower = 0.;
        }
        // With signed accrued, prove the relevant quote half-line at zero
        // before removing issues from the admissible slope bounds.
        let mut k = if lower == 0. { guess } else { 0. };
        let mut intervals = 0usize;
        let mut probe = 0usize;
        let mut refinement = 1.;
        let mut evaluations = 0;
        while intervals < options.max_intervals {
            let indices = if k >= 0. { &positive } else { &negative };
            let slopes = |lo: f64, hi: f64| {
                let mut min = f64::INFINITY;
                let mut max: f64 = 0.;
                for list in [
                    if hi > 0. || lo >= 0. {
                        positive.as_slice()
                    } else {
                        &[]
                    },
                    if lo < 0. { negative.as_slice() } else { &[] },
                ] {
                    for &i in list {
                        min = min.min(cfs[i]);
                        max = max.max(cfs[i]);
                    }
                }
                (min, max)
            };
            let (min_cf, max_cf) = slopes(lower, upper);
            let target = (of(options.abs_tolerance) * min_cf)
                .to_f64()
                .max(f64::from_bits(1));
            // An enclosure, not a fully repriced trial cash, drives the root.
            // Start loose and tighten as the *quote* bracket contracts. Asking
            // for a fraction of the final cash tolerance on every trial can
            // reject a root that two signed neighbouring cash bounds identify.
            let span = if lower.is_finite() && upper.is_finite() {
                upper - lower
            } else {
                guess.abs().max(1.)
            };
            let eps = (target.max((of(span) * min_cf / 32.).to_f64().min(f64::MAX)) * refinement)
                .max(f64::from_bits(1));
            // An initial sign probe need not resolve an O(100) clean price
            // to sub-ulp precision. Its own uncertainty is carried below.
            let eps = if evaluations == 0 && k == 0. && lower < 0. {
                eps.max((of(guess.abs()) * max_cf * 1e-12).to_f64().min(f64::MAX))
            } else {
                eps
            };
            let (v, error, work) = self.physical_cost(
                k,
                GaussianEnvelopeOptions {
                    abs_tolerance: eps,
                    max_intervals: options.max_intervals - intervals,
                },
                indices,
            )?;
            intervals = intervals
                .checked_add(work.max(1))
                .ok_or(TreasuryPhysicalError::WorkLimit)?;
            evaluations += 1;
            // All possible issues have positive CF. The decrease per unit
            // quote lies between min(CF) and max(CF), also across a switch.
            let l = of(v) - error;
            let u = of(v) + error;
            if k == 0. {
                if l.hi >= 0. {
                    lower = lower.max(0.);
                } else if u.hi <= 0. {
                    upper = upper.min(0.);
                }
            }
            let (min_cf, max_cf) = slopes(lower, upper);
            lower = lower.max(outward(
                of(k) + l / if l.hi < 0. { min_cf } else { max_cf },
                false,
            )?);
            upper = upper.min(outward(
                of(k) + u / if u.hi < 0. { max_cf } else { min_cf },
                true,
            )?);
            if upper < lower {
                return Err(TreasuryPhysicalError::Numerical);
            }
            let next = lower.midpoint(upper);
            let d1 = of(next) - of(lower);
            let d2 = of(upper) - of(next);
            let e = outward(if (d1 - d2).hi > 0. { d1 } else { d2 }, true)?;
            if e <= options.abs_tolerance {
                return Ok(TreasuryPhysicalQuote {
                    quote_100: next,
                    error_bound: e,
                    evaluations,
                    intervals,
                });
            }
            let stalled = next == k || (l.hi <= 0. && u.hi >= 0. && e < 4. * options.abs_tolerance);
            if stalled {
                // At a nearly fair trial its *sign* can be ambiguous. Probe
                // on either side instead of demanding a spurious zero of PV.
                let side = if probe % 2 == 0 { upper } else { lower };
                let offset = (side - next).abs().min(options.abs_tolerance * 0.875);
                let candidate = next + offset.copysign(side - next);
                probe += 1;
                if probe.is_multiple_of(2) {
                    refinement *= 0.5;
                }
                if candidate == k || candidate == next {
                    if lower.next_up() >= upper {
                        return Err(TreasuryPhysicalError::Numerical);
                    }
                    k = if side == lower {
                        lower.midpoint(next)
                    } else {
                        upper.midpoint(next)
                    };
                } else {
                    k = candidate;
                }
                continue;
            }
            probe = 0;
            k = if evaluations == 1 && guess > lower && guess < upper && guess != k {
                guess
            } else {
                next
            };
        }
        Err(TreasuryPhysicalError::WorkLimit)
    }
}
