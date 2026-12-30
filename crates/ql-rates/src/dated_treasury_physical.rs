//! Previously agreed, physically deliverable Treasury forward. The short
//! elects the best currency invoice at one notice date for one delivery.
use crate::{PreparedTreasuryQuality, TreasuryQualityMeasure};
use ql_ad::ScaledJetCoeff as Wide;
use ql_math::gaussian_envelope::{
    GaussianEnvelopeError, GaussianEnvelopeOptions, GaussianEnvelopeResult,
    GaussianExponentialProfile, gaussian_lower_envelope,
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
// The whole-lot amount can round even when the point value is exact.
fn lot_value(points: Wide, error: Wide, face: f64) -> Result<(f64, f64)> {
    let value = finite(points * face / 100.)?;
    let mut loss = rollback::ExactSum::default();
    loss.add_product(points, face);
    loss.add_wide(of(-value) * 100.);
    let (diff, rad) = loss.to_wide_with_rad();
    let bound = outward((error * face + abs(diff) + rad) / 100., true)?;
    Ok((value, bound))
}

fn quote_midpoint(lo: f64, hi: f64) -> Result<(f64, f64)> {
    let next = lo.midpoint(hi);
    let left = of(next) - of(lo);
    let right = of(hi) - of(next);
    let error = outward(if (left - right).hi > 0. { left } else { right }, true)?;
    Ok((next, error))
}

fn validate(o: GaussianEnvelopeOptions) -> Result<()> {
    if o.abs_tolerance.is_finite() && o.abs_tolerance > 0. && o.max_intervals > 0 {
        Ok(())
    } else {
        Err(TreasuryPhysicalError::Terms)
    }
}
// Bound the division residual in the original currency before converting
// back to points. The numerator may include an exact product of three marks.
fn cash_division(mut numerator: rollback::ExactSum, quotient: Wide, divisor: f64) -> Wide {
    numerator.add_product(-quotient, divisor);
    let (mid, rad) = numerator.to_wide_with_rad();
    (abs(mid) + rad) / divisor
}

fn discounted_points(amount: f64, face: f64, discount: f64) -> (Wide, Wide) {
    let points = of(amount) / face * 100. * discount;
    let mut cash = rollback::ExactSum::default();
    cash.add_product(of(amount) * 100., discount);
    (points, cash_division(cash, points, face))
}

fn divide_points(amount: Wide, divisor: f64) -> (Wide, Wide) {
    let points = amount / divisor;
    let mut cash = rollback::ExactSum::default();
    cash.add_wide(amount);
    (points, cash_division(cash, points, divisor))
}

pub(crate) fn forward_points(
    amount: f64,
    face: f64,
    discount: f64,
    delivery_discount: f64,
    exponent: f64,
) -> (Wide, Wide) {
    let (pv, residual) = discounted_points(amount, face, discount);
    let convexity = Wide::from_log_product(1., exponent);
    let points = pv / delivery_discount * convexity;
    let mut cash = rollback::ExactSum::default();
    let scaled = pv.scale_exp2(convexity.exp2);
    cash.add_product(scaled, convexity.hi);
    cash.add_product(scaled, convexity.lo);
    let loss = cash_division(cash, points, delivery_discount);
    (points, loss + residual * convexity / delivery_discount)
}

// Low limbs carry the same loading as the original cash. Each normalized
// exponential has expectation one, so summed absolute losses bound any
// issue choice, even across a change in the cheapest deliverable.
fn append_tail(row: &mut GaussianExponentialProfile, rem: Wide, h: f64) -> Wide {
    let low = rem.to_f64();
    if low != 0. {
        row.terms.push((low, h));
    }
    abs(rem - of(low))
}

fn bounded_envelope(
    rows: &[GaussianExponentialProfile],
    options: GaussianEnvelopeOptions,
    loss: Wide,
) -> std::result::Result<GaussianEnvelopeResult, GaussianEnvelopeError> {
    if loss.is_zero() || validate(options).is_err() {
        return gaussian_lower_envelope(rows, options);
    }
    let loss = loss * (1. + 16. * f64::EPSILON);
    let numerical = GaussianEnvelopeError::Numerical;
    let budget = outward(of(options.abs_tolerance) - loss, false).map_err(|_| numerical)?;
    if budget <= 0. {
        return Err(numerical);
    }
    let mut env = gaussian_lower_envelope(
        rows,
        GaussianEnvelopeOptions {
            abs_tolerance: budget,
            ..options
        },
    )?;
    env.error_bound = outward(of(env.error_bound) + loss, true).map_err(|_| numerical)?;
    if env.error_bound > options.abs_tolerance {
        return Err(numerical);
    }
    Ok(env)
}

// A coupon term with a given loading has a positive value in every
// Gaussian state. Match no-smaller nominal cash term-by-term; do not infer
// dominance merely from prices at one or two sampled states.
fn sign_candidates(p: &PreparedTreasuryQuality, positive: bool) -> Vec<usize> {
    let rows = p.nominal_profiles();
    let cf = p.conversion_factors();
    let terms = rows
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let mut v = p.cash[i]
                .means
                .iter()
                .copied()
                .zip(r.terms.iter().map(|t| t.1))
                .collect::<Vec<_>>();
            v.sort_by(|a, b| {
                a.1.total_cmp(&b.1)
                    .then_with(|| (b.0 - a.0).hi.total_cmp(&0.))
            });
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
                    if k == a.len()
                        || a[k].1 != h
                        || (a[k].0 - m - p.cash[i].radius - p.cash[j].radius).hi < 0.
                    {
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
    fn prepared_profile(&self, i: usize, adjusted: bool) -> (GaussianExponentialProfile, Wide) {
        let nominal = &self.nominal_profiles()[i];
        let mut row = if adjusted {
            self.profiles()[i].clone()
        } else {
            nominal.clone()
        };
        let mut loss = self.cash[i].radius;
        let cf = self.conversion_factors()[i];
        if adjusted {
            let (value, rad) = divide_points(of(nominal.constant), cf);
            let rem = value - of(row.constant);
            loss = loss / cf + rad + append_tail(&mut row, rem, 0.);
        }
        for (j, &mean) in self.cash[i].means.iter().enumerate() {
            let (value, rad) = if adjusted {
                divide_points(mean, cf)
            } else {
                (mean, Wide::ZERO)
            };
            let (mut hi, h) = row.terms[j];
            // Stochastic terms in the Gaussian envelope must be nonnegative.
            if h > 0. && (value - of(hi)).hi < 0. {
                hi = hi.next_down();
                row.terms[j].0 = hi;
            }
            loss = loss + rad + append_tail(&mut row, value - of(hi), h);
        }
        (row, loss)
    }

    pub(crate) fn adjusted_envelope(
        &self,
        options: GaussianEnvelopeOptions,
    ) -> std::result::Result<GaussianEnvelopeResult, GaussianEnvelopeError> {
        let mut rows = Vec::with_capacity(self.profiles().len());
        let mut loss = Wide::ZERO;
        for i in 0..self.profiles().len() {
            let (row, rad) = self.prepared_profile(i, true);
            rows.push(row);
            loss = loss + rad;
        }
        // The quality discount subtracts the envelope from the best fixed mean.
        bounded_envelope(&rows, options, loss * 2.)
    }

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
            let (mut row, rad) = self.prepared_profile(i, false);
            let strike = -of(k) * self.conversion_factors()[i];
            let hi = finite(strike)?;
            row.terms.push((hi, 0.));
            loss = loss + rad + append_tail(&mut row, strike - of(hi), 0.);
            costs.push(row);
        }
        let env = bounded_envelope(&costs, options, loss)?;
        Ok((env.value, of(env.error_bound), env.intervals))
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
        let df = self.delivery_discount();
        let (expected_seller_cash, cash_bound) = lot_value(of(-c), error, self.contract_face())?;
        let (seller_npv, pv_bound) = lot_value(of(-c) * df, error * df, self.contract_face())?;
        Ok(TreasuryPhysicalValue {
            expected_seller_cash,
            seller_npv,
            npv_error_bound: pv_bound.max(outward(of(cash_bound) * df, true)?),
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
        for (i, &cf) in cfs.iter().enumerate() {
            let mut s = rollback::ExactSum::default();
            s.add_wide(of(self.nominal_profiles()[i].constant));
            for &m in &self.cash[i].means {
                s.add_wide(m);
            }
            guess = guess.min(finite(s.to_wide_with_rad().0 / cf)?);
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
            // A small residual can certify the trial even when rounding
            // both bracket endpoints outwards adds an entire quote ulp.
            let trial_error = (of(v.abs()) + error) / min_cf;
            if (trial_error - of(options.abs_tolerance)).hi <= 0. {
                return Ok(TreasuryPhysicalQuote {
                    quote_100: k,
                    error_bound: outward(trial_error, true)?,
                    evaluations,
                    intervals,
                });
            }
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
            let (next, e) = quote_midpoint(lower, upper)?;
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
