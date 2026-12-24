//! Hagan's implied parallel or exponentially decaying shift of the index
//! forwarding curve. This mapping does not incorporate collateral discounting.
use ql_ad::{Real, TapeScope, try_ift_lift_1d};
use ql_curves::{CashflowDiscount, DatedCashflowError, FixedCouponPeriod, YieldTermStructure};
use ql_math::brent_solve;
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Error)]
pub enum HaganShiftError {
    #[error("invalid underlying leg, dates or mean reversion")]
    InvalidTerms,
    #[error("rate outside the range of finite curve shifts")]
    RateDomain,
    #[error("unidentifiable shift or unrepresentable mapping")]
    Numerical,
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
}
#[derive(Clone, Copy, Debug)]
struct Node<T> {
    shape: T,
    log_df: T,
    log_weight: T,
    fraction: f64,
}

#[derive(Clone, Debug)]
pub struct HaganShiftMapping<T: Real = f64> {
    nodes: Vec<Node<T>>,
    payment_shape: T,
}
struct Moments<T> {
    rate: T,
    slope: T,
    curvature: T,
    g: T,
    mean_diff: T,
    second_numerator: T,
}

impl<T: Real> HaganShiftMapping<T> {
    /// Zero mean reversion is the parallel shift. Shapes use differences of
    /// absolute index fixed-clock times; forward DFs use the curve's own clock.
    pub fn new<C: YieldTermStructure<T> + ?Sized>(
        swap_start: Date,
        coupon_payment: Date,
        fixed_leg: &[FixedCouponPeriod],
        forward: &C,
        forward_clock: &DayCounter,
        fixed_clock: &DayCounter,
        mean_reversion: T,
    ) -> Result<Self, HaganShiftError> {
        TapeScope::rollback_on_err(|| {
            Self::new_inner(
                swap_start,
                coupon_payment,
                fixed_leg,
                forward,
                forward_clock,
                fixed_clock,
                mean_reversion,
            )
        })
    }

    fn new_inner<C: YieldTermStructure<T> + ?Sized>(
        swap_start: Date,
        coupon_payment: Date,
        fixed_leg: &[FixedCouponPeriod],
        forward: &C,
        forward_clock: &DayCounter,
        fixed_clock: &DayCounter,
        mean_reversion: T,
    ) -> Result<Self, HaganShiftError> {
        use HaganShiftError::InvalidTerms;
        let origin = forward.reference_date();
        if !mean_reversion.all_lanes_finite()
            || mean_reversion.val() < 0.
            || swap_start < origin
            || coupon_payment < origin
            || fixed_leg.is_empty()
        {
            return Err(InvalidTerms);
        }
        let d = CashflowDiscount::new(forward, forward_clock, swap_start)?;
        let time = |date| fixed_clock.year_fraction(origin, date, None, None);
        let t0 = time(swap_start);
        let shape = |date| {
            let dt = time(date) - t0;
            let h = crate::g2::decay_ratio(mean_reversion * dt) * dt;
            if !h.all_lanes_finite() {
                return Err(InvalidTerms);
            }
            Ok(h)
        };
        let payment_shape = shape(coupon_payment)?;
        let mut nodes = Vec::with_capacity(fixed_leg.len());
        let mut start = swap_start;
        let mut last = swap_start;
        let mut prev_h = 0.;
        for p in fixed_leg {
            if p.accrual_start != start
                || p.accrual_end <= p.accrual_start
                || p.payment_date <= swap_start
                || p.reference_end <= p.reference_start
                || p.payment_date < p.accrual_start
                || p.payment_date < last
                || !p.fraction.is_finite()
                || p.fraction <= 0.
            {
                return Err(InvalidTerms);
            }
            let h = shape(p.payment_date)?;
            let log_df = d.at(p.payment_date)?.ln();
            if h.val() <= 0. || h.val() < prev_h || !log_df.all_lanes_finite() {
                return Err(InvalidTerms);
            }
            nodes.push(Node {
                shape: h,
                log_df,
                log_weight: log_df + p.fraction.ln(),
                fraction: p.fraction,
            });
            (start, last, prev_h) = (p.accrual_end, p.payment_date, h.val());
        }
        Ok(Self {
            nodes,
            payment_shape,
        })
    }

    /// G, dG/dR and d²G/dR² at the supplied rate. All three retain the AD
    /// dependence of the calibrated shift on the forwarding curve and rate.
    pub fn value_derivatives(&self, rate: T) -> Result<(T, T, T), HaganShiftError> {
        TapeScope::rollback_on_err(|| self.value_derivatives_inner(rate))
    }

    fn value_derivatives_inner(&self, rate: T) -> Result<(T, T, T), HaganShiftError> {
        if !rate.all_lanes_finite() {
            return Err(HaganShiftError::RateDomain);
        }
        if let [n] = self.nodes.as_slice() {
            // For one coupon use the power law exactly, including its lower bound.
            let z = rate.mul_add(T::from_f64(n.fraction), T::one());
            if z.val() <= 0. {
                return Err(HaganShiftError::RateDomain);
            }
            let p = self.payment_shape / n.shape;
            let scale = (-p * (n.log_df + z.ln())).exp();
            let g = scale * z / n.fraction;
            let d = (T::one() - p) * scale;
            let dd = -p * d / z * n.fraction;
            return checked(g, d, dd);
        }
        let x = self.solve(rate.val())?;
        let fixed = self.moments(T::from_f64(x))?;
        let m = if rate.has_nonzero_derivative_lanes() || fixed.rate.has_nonzero_derivative_lanes()
        {
            let res = if rate.val() < 0. {
                // Near the lower rate limit R and the target are almost equal
                // constants. Remove the dominant terminal term analytically.
                let n = self.nodes.last().unwrap();
                let y = n.log_df - n.shape * x;
                if y.val() > 1. {
                    let (mut tail, mut rest) = (T::zero(), T::zero());
                    for c in &self.nodes {
                        let z =
                            ((c.log_df - n.log_df) + (n.shape - c.shape) * x).exp() * c.fraction;
                        if c.shape.val() == n.shape.val() {
                            tail += z;
                        } else {
                            rest += z;
                        }
                    }
                    ((-y).exp() - rate * rest - rate.mul_add(tail, T::one())) / (tail + rest)
                } else {
                    fixed.rate - rate
                }
            } else {
                fixed.rate - rate
            };
            let shift = try_ift_lift_1d(x, |_| res, fixed.slope, fixed.curvature.val())
                .map_err(|_| HaganShiftError::Numerical)?;
            self.moments(shift)?
        } else {
            fixed
        };
        let d = (m.g / m.slope) * m.mean_diff;
        let dd = (m.g / m.slope) * (m.second_numerator / m.slope) / m.slope;
        checked(m.g, d, dd)
    }

    fn moments(&self, x: T) -> Result<Moments<T>, HaganShiftError> {
        let n = self.nodes.last().unwrap();
        // Log-sum-exp for A = sum alpha_i q_i exp(-h_i x).
        let anchor = self
            .nodes
            .iter()
            .map(|c| c.log_weight.val() - c.shape.val() * x.val())
            .fold(f64::NEG_INFINITY, f64::max);
        let mut total = T::zero();
        let mut hsum = T::zero();
        let mut tail = T::zero();
        for c in &self.nodes {
            let w = (c.log_weight - c.shape * x - anchor).exp();
            total += w;
            hsum += w * c.shape;
            tail += w * (n.shape - c.shape);
        }
        let mu = hsum / total;
        let gap = tail / total;
        let (mut variance, mut diff, mut at_start, mut at_end) =
            (T::zero(), T::zero(), T::zero(), T::zero());
        for c in &self.nodes {
            let w = (c.log_weight - c.shape * x - anchor).exp() / total;
            let delta = c.shape - mu;
            variance += w * delta * delta;
            let wr = w * (c.shape - self.payment_shape);
            diff += wr;
            at_start += wr * c.shape;
            at_end += wr * (n.shape - c.shape);
        }
        let log_a = total.ln() + anchor;
        let y = n.log_df - n.shape * x;
        let u = (-log_a).exp();
        let v = (y - log_a).exp();
        let rate = if y.val() > 0. {
            v * (-y).exp_m1()
        } else {
            -u * y.exp_m1()
        };
        // R = u-v and R' = u E[h] + v E[h_n-h]. The latter avoids
        // subtracting nearly equal derivatives near the lower par-rate bound.
        let slope = u * mu + v * gap;
        let curvature = u * (mu * mu - variance) + v * (variance - gap * gap);
        let g = (-self.payment_shape * x - log_a).exp();
        if slope.val() <= 0.
            || g.val() <= 0.
            || ![rate, slope, curvature, g, mu, variance]
                .iter()
                .all(|v| v.all_lanes_finite())
        {
            return Err(HaganShiftError::Numerical);
        }
        Ok(Moments {
            rate,
            slope,
            curvature,
            g,
            mean_diff: diff,
            // Simplified (G_xx R_x - G_x R_xx)/G: use centered moments
            // rather than subtracting nearly equal high-rate curvatures.
            second_numerator: v * (n.shape - self.payment_shape) * at_end
                - u * self.payment_shape * at_start,
        })
    }
    fn solve(&self, r: f64) -> Result<f64, HaganShiftError> {
        use HaganShiftError::{Numerical, RateDomain};
        let last = self.nodes.last().unwrap();
        let hn = last.shape.val();
        let lq = last.log_df.val();
        if r == 0. {
            return Ok(lq / hn);
        }
        let log_abs = r.abs().ln();
        // R>=0: 1=y_n+R A. For R<0 divide by y_n, moving
        // equal-terminal-shape terms to the RHS to expose the strict lower bound.
        let rhs = if r < 0. {
            let tail = self
                .nodes
                .iter()
                .filter(|c| c.shape.val() == hn)
                .map(|c| c.fraction * (c.log_df.val() - lq).exp())
                .sum::<f64>();
            let slack = r.mul_add(tail, 1.);
            if slack <= 0. || !slack.is_finite() {
                return Err(RateDomain);
            }
            slack.ln()
        } else {
            0.
        };
        let obj = |x: f64| {
            let v = if r > 0. { lq - hn * x } else { hn * x - lq };
            let terms = self
                .nodes
                .iter()
                .filter(|c| r > 0. || c.shape.val() < hn)
                .map(|c| {
                    if r > 0. {
                        log_abs + c.log_weight.val() - c.shape.val() * x
                    } else {
                        log_abs + c.log_weight.val() - lq + (hn - c.shape.val()) * x
                    }
                });
            let max = terms.clone().fold(v, f64::max);
            let total = terms.fold((v - max).exp(), |a, y| a + (y - max).exp());
            let log_sum = max + total.ln();
            if r > 0. { -log_sum } else { log_sum - rhs }
        };
        let f = obj(0.);
        if !f.is_finite() {
            return Err(Numerical);
        }
        if f == 0. {
            return Ok(0.);
        }
        let mut b = -f.signum() * f.abs().max(1.) / hn;
        while b.is_finite() {
            let y = obj(b);
            if !y.is_finite() {
                break;
            }
            if y == 0. {
                return Ok(b);
            }
            if y.signum() != f.signum() {
                return brent_solve(obj, b.min(0.), b.max(0.), f64::EPSILON / hn, 128)
                    .map_err(|_| Numerical);
            }
            b *= 2.;
        }
        Err(Numerical)
    }
}

fn checked<T: Real>(g: T, d: T, dd: T) -> Result<(T, T, T), HaganShiftError> {
    if !(g.val() > 0. && g.all_lanes_finite() && d.all_lanes_finite() && dd.all_lanes_finite()) {
        return Err(HaganShiftError::Numerical);
    }
    Ok((g, d, dd))
}
