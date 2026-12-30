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
            let u = mean_reversion * dt;
            let h = if u.val().abs() <= 0.5 {
                ql_math::ou_moments::decay_ratio(u) * dt
            } else {
                // Divide once so saturated loadings stay equal for all tenors.
                -(-u).exp_m1() / mean_reversion
            };
            if !h.all_lanes_finite() {
                return Err(InvalidTerms);
            }
            Ok(h)
        };
        let payment_shape = shape(coupon_payment)?;
        let mut nodes: Vec<Node<T>> = Vec::with_capacity(fixed_leg.len());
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
            // Coincident coupons share one shifted discount and one rate bound.
            if p.payment_date == last
                && let Some(n) = nodes.last_mut()
            {
                n.fraction += p.fraction;
                if !n.fraction.is_finite() {
                    return Err(InvalidTerms);
                }
                n.log_weight = n.log_df + n.fraction.ln();
                start = p.accrual_end;
                continue;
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
            if self.payment_shape.val() == 0. {
                return checked(z / n.fraction, T::one(), T::zero());
            }
            // Hagan (A.15) gives G = D^(-p) z^(1-p) / fraction.
            // Keep the exponent of z exactly zero at a common payment date.
            let q = (n.shape - self.payment_shape) / n.shape;
            let p = self.payment_shape / n.shape;
            let g = (q * z.ln() - p * n.log_df - n.fraction.ln()).exp();
            let d = q * g / z * n.fraction;
            let dd = -p * d / z * n.fraction;
            return checked(g, d, dd);
        }
        let x = self.solve(rate.val())?;
        let n = self.nodes.last().unwrap();
        if rate.val() < 0. && n.log_df.val() - n.shape.val() * x > 1. {
            return self.lower_rate(x, rate);
        }
        let fixed = self.moments(T::from_f64(x))?;
        let m = if rate.has_nonzero_derivative_lanes() || fixed.rate.has_nonzero_derivative_lanes()
        {
            let shift =
                try_ift_lift_1d(x, |_| fixed.rate - rate, fixed.slope, fixed.curvature.val())
                    .map_err(|_| HaganShiftError::Numerical)?;
            self.moments(shift)?
        } else {
            fixed
        };
        let d = (m.g / m.slope) * m.mean_diff;
        let dd = (m.g / m.slope) * (m.second_numerator / m.slope) / m.slope;
        checked(m.g, d, dd)
    }

    // Divide Hagan (A.15) by the terminal discount. Near the open lower
    // bound the leading remaining term is proportional to exp(gap*x).
    // Use u = exp(gap * (shift - x)) - 1 so the leading term is linear.
    fn lower_rate(&self, x: f64, rate: T) -> Result<(T, T, T), HaganShiftError> {
        let n = self.nodes.last().unwrap();
        let gap = self
            .nodes
            .iter()
            .rev()
            .find(|c| c.shape.val() < n.shape.val())
            .map_or(n.shape.val(), |c| n.shape.val() - c.shape.val());
        // Derivatives at u=0 of value * (1+u)^p. Two additional orders
        // carry both AD derivatives of the reported curvature.
        let power = |value: T, dh: T| {
            let p = dh / gap;
            let mut term = [value; 5];
            for j in 1..5 {
                term[j] = term[j - 1] * (p - (j - 1) as f64);
            }
            term
        };
        let principal = power((n.shape * x - n.log_df).exp(), n.shape);
        let pay_gap = n.shape - self.payment_shape;
        let payment = power((pay_gap * x - n.log_df).exp(), pay_gap);
        let mut ann = [T::zero(); 5];
        let (mut tail, mut rest) = (T::zero(), T::zero());
        for c in &self.nodes {
            let dh = n.shape - c.shape;
            let weight = (c.log_df - n.log_df + dh * x).exp() * c.fraction;
            if dh.val() == 0. {
                tail += weight;
            } else {
                rest += weight;
            }
            for (a, v) in ann.iter_mut().zip(power(weight, dh)) {
                *a += v;
            }
        }
        let residual = principal[0] - rate * rest - rate.mul_add(tail, T::one());
        let u = try_ift_lift_1d(
            0.,
            |_| residual,
            principal[1] - rate * ann[1],
            (principal[2] - rate * ann[2]).val(),
        )
        .map_err(|_| HaganShiftError::Numerical)?;
        let lift = |v: [T; 5]| -> [T; 3] {
            std::array::from_fn(|i| v[i] + u * (v[i + 1] + u * v[i + 2] * 0.5))
        };
        let [a, a1, a2] = lift(ann);
        let [p, p1, p2] = lift(payment);
        let [_, b1, b2] = lift(principal);
        // R = (B - 1) / A and G = P / A. Here slope = A dR/du.
        let slope = b1 - rate * a1;
        let g = p / a;
        let d = (p1 - g * a1) / slope;
        let dd = ((p2 - g * a2 - d * (b2 - rate * a2)) / slope) * (a / slope);
        checked(g, d, dd)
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
