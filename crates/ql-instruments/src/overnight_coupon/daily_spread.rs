use super::{
    OvernightAveraging, OvernightBoundedValue, OvernightCoupon, OvernightCouponError as E,
    OvernightCouponValue, OvernightLocalBounds, OvernightMarket,
};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope};
use ql_curves::YieldTermStructure;
type Result<T> = std::result::Result<T, E>;

/// Projected daily-compounded spread coupon, per unit notional and gearing.
/// Sums/products follow the original reset order, including lockout weights.
#[derive(Clone, Debug)]
pub struct DailySpreadAccrual<T: Real = f64> {
    resets: Vec<(T, f64)>,
    scale: f64, // contractual accrual / compounding fraction
    lower: f64,
    annual: bool,
}

impl OvernightCoupon {
    /// Resolve rates once under the given fixing/publication policy. No
    /// subsequent spread trial accesses a fixing history or forwarding curve.
    pub fn daily_spread_accrual<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &OvernightMarket<'_, C>,
    ) -> Result<DailySpreadAccrual<T>> {
        TapeScope::rollback_on_err(|| {
            if market.history.index() != self.index.as_ref() {
                return Err(ql_curves::RateIndexError::WrongHistory.into());
            }
            if self.convention.averaging != OvernightAveraging::Compounded
                || !self.convention.daily_spread
            {
                return Err(E::InvalidConvention);
            }
            let mut resets = Vec::with_capacity(self.resets.len());
            let mut last = T::zero();
            let mut lower = f64::NEG_INFINITY;
            self.visit_market(market, self.end, self.resets.len(), None, |input| {
                let (rate, weight) =
                    input.fixing(&self.index, &mut last, std::convert::identity)?;
                let span = if self.index.is_annual_effective() {
                    1.
                } else {
                    weight
                };
                lower = lower.max(factor_floor(rate.val(), span));
                resets.push((rate, weight));
                Ok(())
            })?;
            let scale = self.accrual / self.compounding_fraction()?;
            if !scale.is_finite() || scale <= 0. {
                return Err(E::InvalidPeriod);
            }
            Ok(DailySpreadAccrual {
                resets,
                scale,
                lower,
                annual: self.index.is_annual_effective(),
            })
        })
    }
}

// One extra product limb matters even when all daily factors round to one:
// e.g. (1+x)(1−x)−1 = −x². The shared exponent also avoids overflowing a
// cumulative product before multiplying by the coupon accrual scale.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let h = a + b;
    (
        h,
        if a.abs() >= b.abs() {
            (a - h) + b
        } else {
            (b - h) + a
        },
    )
}
fn product(a: Wide, b: Wide) -> Wide {
    a * b
}
fn add(a: Wide, b: Wide) -> Wide {
    a + b
}
fn growth(rate: f64, s: f64, w: f64) -> Wide {
    let (h, l) = two_sum(rate, s);
    if h.is_finite() {
        product(Wide::from_dd_exp2(h, l, 0), Wide::from_f64(w))
    } else {
        product(
            add(Wide::from_f64(rate), Wide::from_f64(s)),
            Wide::from_f64(w),
        )
    }
}
fn gross(rate: f64, s: f64, w: f64, growth: Wide) -> Wide {
    if growth.hi < 0. && (0..=1).contains(&growth.exp2) {
        let (h, l) = two_sum(rate, s);
        let p = h * w;
        if (-2. ..=-0.5).contains(&p) {
            // 1+p is exact here. Cancel these leading terms before adding
            // the two *product* remainders: otherwise a valid last ULP at
            // the strict factor boundary can be rejected as exactly zero.
            let body = add(Wide::from_f64(1. + p), Wide::from_f64(h.mul_add(w, -p)));
            return add(body, product(Wide::from_f64(l), Wide::from_f64(w)));
        }
    }
    add(Wide::from_f64(1.), growth)
}
fn factor(rate: f64, s: f64, w: f64) -> Wide {
    gross(rate, s, w, growth(rate, s, w))
}
pub(super) fn bumped_factor(r: f64, s: f64, bump: f64, w: f64) -> Wide {
    // A spread bump can cancel a huge rate. Combine in rate units first
    // so the gross factor's leading one is not lost before cancellation.
    let (trial, small) = two_sum(s, bump);
    if trial.is_finite() {
        add(
            factor(r, trial, w),
            product(Wide::from_f64(small), Wide::from_f64(w)),
        )
    } else {
        let (rs, lo) = two_sum(r, s);
        if rs.is_finite() {
            add(
                factor(rs, bump, w),
                product(Wide::from_f64(lo), Wide::from_f64(w)),
            )
        } else {
            add(
                factor(r, s, w),
                product(Wide::from_f64(bump), Wide::from_f64(w)),
            )
        }
    }
}

pub(super) fn checked_factor(rate: f64, s: f64, w: f64) -> Result<Wide> {
    let x = factor(rate, s, w);
    if x.hi > 0. && x.hi.is_finite() {
        Ok(x)
    } else {
        Err(E::InvalidGrowth)
    }
}
fn factor_floor(r: f64, w: f64) -> f64 {
    let mut b = -(r.mul_add(w, 1.) / w);
    if !b.is_finite() {
        b = -r - 1. / w;
    }
    if b == f64::NEG_INFINITY {
        return b;
    }
    // The true cut need not be representable. Report the last invalid float,
    // including the case where a small 1/w disappears next to a large fixing.
    while factor(r, b, w).hi > 0. {
        b = b.next_down();
        if !b.is_finite() {
            return b;
        }
    }
    while b.next_up().is_finite() && factor(r, b.next_up(), w).hi <= 0. {
        b = b.next_up();
    }
    b
}
fn finite<U: Real>(x: U) -> Result<U> {
    x.all_lanes_finite().then_some(x).ok_or(E::InvalidValue)
}
fn delta<U: Real>(r: U, s: U, w: f64) -> U {
    (r - r.val()) * w + (s - s.val()) * w
}
// A prefix product can leave the binary64 exponent range even though later
// daily factors bring the coupon and both spread partials back into range.
fn scaled<U: Real>(x: U, k: Wide) -> U {
    if (-1020..=1020).contains(&k.exp2) {
        return x * k.to_f64();
    }
    let v = product(Wide::from_f64(x.val()), k).to_f64();
    U::lift_jet2_fn(&[x], v, |_| k, |_, _| Wide::ZERO)
}
fn normalize<U: Real, const N: usize>(state: &mut [U; N], exponent: &mut i64) {
    let m = state.iter().map(|x| x.val().abs()).fold(0., f64::max);
    if m > 0. && !(2f64.powi(-128)..=2f64.powi(128)).contains(&m) {
        let e = Wide::from_f64(m).exp2;
        for x in state {
            *x = scaled(*x, Wide::from_f64(1.).scale_exp2(-e));
        }
        *exponent += e;
    }
}
fn factor_scale(f: Wide, g: Wide, w: f64) -> i64 {
    let e = f.exp2.max(g.exp2).max(Wide::from_f64(w).exp2);
    if (-256..=256).contains(&e) { 0 } else { e }
}

// Near par keep the linear fixing sum separate from product terms and
// sub-ULP spreads. In particular (1+x)(1-x) - 1 is exactly -x².
enum Compound {
    Near {
        linear: (f64, f64),
        extra: (f64, f64),
    },
    Scaled {
        gross: Wide,
        gain: Option<(Wide, Wide)>,
    },
}
impl Compound {
    fn new() -> Self {
        Self::Near {
            linear: (0., 0.),
            extra: (0., 0.),
        }
    }
    #[inline]
    fn apply(&mut self, r: f64, s: f64, w: f64) -> Result<Wide> {
        // A small spread can balance a product of opposite fixings.
        // Keep it out of the larger, exactly cancelling linear terms.
        let (quote, tail) = if s.abs() < r.abs() * 0.125 {
            (r, s)
        } else {
            two_sum(r, s)
        };
        if let Self::Near { linear, extra } = self {
            let z = quote * w;
            if z.abs() < 0.125
                && (quote == 0. || z.abs() > 1e-140)
                && (tail == 0. || (tail * w).is_normal())
                && (linear.0 + extra.0).abs() < 0.5
            {
                let add_pair = |a: (f64, f64), x: f64, e: f64| {
                    let (h, l) = two_sum(a.0, x);
                    two_sum(h, a.1 + (l + e))
                };
                let (p, rem) = add_pair(*linear, extra.0, extra.1);
                let dz = quote.mul_add(w, -z);
                let cross = p * z;
                let small = p.mul_add(z, -cross) + rem * z + p * dz;
                *linear = add_pair(*linear, z, dz);
                *extra = add_pair(*extra, cross, small);
                if tail != 0. {
                    let t = tail * w;
                    let dt = tail.mul_add(w, -t);
                    let c = p * t;
                    *extra = add_pair(*extra, t, dt);
                    *extra = add_pair(*extra, c, p.mul_add(t, -c) + rem * t + p * dt);
                }
                return Ok(Wide::from_f64(1. + (r + s) * w));
            }
        }
        let (z, t) = if quote.is_finite() {
            (Wide::from_f64(quote) * w, Wide::from_f64(tail) * w)
        } else {
            (growth(r, s, w), Wide::ZERO)
        };
        let factor = gross(r, s, w, z + t);
        self.accumulate(z, t, factor)
    }
    fn accumulate(&mut self, z: Wide, t: Wide, factor: Wide) -> Result<Wide> {
        if factor.hi <= 0. || !factor.hi.is_finite() {
            return Err(E::InvalidGrowth);
        }
        let gross = self.gross() * factor;
        let previous = match self {
            Self::Near { linear, extra } => Some((
                Wide::from_dd_exp2(linear.0, linear.1, 0),
                Wide::from_dd_exp2(extra.0, extra.1, 0),
            )),
            Self::Scaled { gain, .. } => *gain,
        };
        let gain = if (0..=1).contains(&gross.exp2) {
            Some(previous.map_or_else(
                || (gross - Wide::from_f64(1.), Wide::ZERO),
                |(l, e)| (l + z, e + (l + e) * z + t + (l + e) * t),
            ))
        } else {
            None
        };
        *self = Self::Scaled { gross, gain };
        Ok(factor)
    }
    fn gross(&self) -> Wide {
        match self {
            Self::Near { .. } => self.gain() + Wide::from_f64(1.),
            Self::Scaled { gross, .. } => *gross,
        }
    }
    fn gain(&self) -> Wide {
        match self {
            Self::Near { linear, extra } => {
                Wide::from_dd_exp2(linear.0, linear.1, 0) + Wide::from_dd_exp2(extra.0, extra.1, 0)
            }
            Self::Scaled { gross, gain } => {
                gain.map_or_else(|| *gross - Wide::from_f64(1.), |(l, e)| l + e)
            }
        }
    }
    fn cash(&self, scale: f64) -> Result<f64> {
        finite(product(self.gain(), Wide::from_f64(scale)).to_f64())
    }
}

// Simple-rate deposits use the same factors as the nonlinear spread solver.
// Track the divided difference of paid and unspread products so a small
// inside spread keeps its value and risk, even at zero.
pub(super) struct CouponGrowth<T> {
    base: Compound,
    paid: Compound,
    bounded: Compound,
    state: [T; 3],
    exponent: i64,
    clipped: [T; 1],
    clipped_exponent: i64,
}
impl<T: Real> CouponGrowth<T> {
    pub(super) fn new(daily: bool) -> Self {
        Self {
            base: Compound::new(),
            paid: Compound::new(),
            bounded: Compound::new(),
            state: [
                T::one(),
                if daily { T::one() } else { T::zero() },
                T::zero(),
            ],
            exponent: 0,
            clipped: [T::one()],
            clipped_exponent: 0,
        }
    }
    pub(super) fn project(&mut self, log: T) -> Result<()> {
        if log.val().abs() < 0.125 {
            let gain = log.exp_m1();
            self.base.apply(gain.val(), 0., 1.)?;
            self.state[0] *= gain + 1.;
            return Ok(());
        }
        let (f, gain) = super::annual::factors(Wide::from_f64(log.val()))?;
        self.base.accumulate(gain, Wide::ZERO, f)?;
        let scale = factor_scale(f, f, 1.);
        let k = f.scale_exp2(-scale);
        self.state[0] *= T::lift_jet2_fn(&[log], k.to_f64(), |_| k, |_, _| k);
        self.exponent += scale;
        normalize(&mut self.state, &mut self.exponent);
        Ok(())
    }

    pub(super) fn observe(
        &mut self,
        rate: T,
        inside: Option<T>,
        weight: f64,
        bounds: Option<OvernightLocalBounds<T>>,
    ) -> Result<()> {
        let s = inside.unwrap_or(T::zero());
        let f = self.base.apply(rate.val(), 0., weight)?;
        let paid = if inside.is_some() {
            self.paid.apply(rate.val(), s.val(), weight)?
        } else {
            f
        };
        let scaled_weight = |e: i64| {
            if e == 0 {
                weight
            } else {
                Wide::from_f64(weight).scale_exp2(-e).to_f64()
            }
        };
        let factor = |r: T, s: T, x: Wide, near: bool, e: i64| {
            if near {
                (r + s) * weight + 1.
            } else {
                delta(r, s, scaled_weight(e)) + x.scale_exp2(-e).to_f64()
            }
        };
        let near = matches!(self.base, Compound::Near { .. })
            && matches!(self.paid, Compound::Near { .. });
        let scale = if near {
            0
        } else {
            factor_scale(f, paid, weight)
        };
        let [base, applied, divided] = self.state;
        self.state[0] = base * factor(rate, T::zero(), f, near, scale);
        if inside.is_some() {
            let g = factor(rate, s, paid, near, scale);
            self.state[1] = applied * g;
            self.state[2] = divided.mul_add(g, base * scaled_weight(scale));
        }
        // A cap can keep its product near one during an unbounded
        // prefix above 2^1024. Its sensitivities need their own scale.
        if let Some(b) = bounds {
            let (r, s) = b.apply_inside(rate, s);
            let f = self.bounded.apply(r.val(), s.val(), weight)?;
            let near = matches!(self.bounded, Compound::Near { .. });
            let e = if near { 0 } else { factor_scale(f, f, weight) };
            self.clipped[0] *= factor(r, s, f, near, e);
            if !near {
                self.clipped_exponent += e;
                normalize(&mut self.clipped, &mut self.clipped_exponent);
            }
        }
        if !near {
            self.exponent += scale;
            normalize(&mut self.state, &mut self.exponent);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn result(
        self,
        gearing: T,
        spread: T,
        notional: f64,
        amount_fraction: f64,
        tau: f64,
        daily: bool,
        bounded: bool,
        all_known: bool,
    ) -> Result<OvernightBoundedValue<T>> {
        let [base, paid, divided] = self.state;
        let unit = |exp| Wide::from_f64(1.).scale_exp2(exp) / tau;
        let measure =
            |(product, active, exp): (&Compound, T, i64), gear: T, outside: T, cash: bool| {
                let amount = if cash { notional * amount_fraction } else { 1. };
                if exp == 0
                    && let Compound::Near { linear, extra } = product
                {
                    let (x, y) = two_sum(linear.0, extra.0);
                    let gain = x + (y + (linear.1 + extra.1));
                    let rate = gear.val().mul_add(gain / tau, outside.val());
                    if (outside.val() == 0. && (gear.val() == 0. || gain == 0.)
                        || rate.is_normal() && rate.abs() > 1e-8 * outside.val().abs())
                        && amount.is_normal()
                    {
                        let index = ((active - active.val()) + gain) / tau;
                        return finite(gear.mul_add(index, outside) * amount);
                    }
                }
                let units = if cash {
                    Wide::from_f64(notional) * amount_fraction
                } else {
                    Wide::from_f64(1.)
                };
                let gain = product.gain() / tau;
                let value = (gain * gear.val() + Wide::from_f64(outside.val())) * units;
                let slope = unit(exp) * units;
                finite(T::lift_jet2_fn(
                    &[active, gear, outside],
                    value.to_f64(),
                    |i| match i {
                        0 => slope * gear.val(),
                        1 => gain * units,
                        _ => units,
                    },
                    |i, j| if i + j == 1 { slope } else { Wide::ZERO },
                ))
            };
        let index = (&self.base, base, self.exponent);
        let (product, outside) = if daily {
            ((&self.paid, paid, self.exponent), T::zero())
        } else {
            (index, spread)
        };
        let plain = OvernightCouponValue {
            rate: measure(product, gearing, outside, false)?,
            amount: measure(product, gearing, outside, true)?,
            effective_index_rate: measure(index, T::one(), T::zero(), false)?,
            effective_spread: if daily {
                if self.exponent == 0 && (divided.val() / tau).is_normal() {
                    finite(spread * (divided / tau))?
                } else {
                    finite(ql_ad::sum_products(&[(
                        unit(self.exponent),
                        [divided, spread],
                    )]))?
                }
            } else {
                spread
            },
        };
        let (bounded_rate, bounded_amount) = if bounded {
            let clipped = (&self.bounded, self.clipped[0], self.clipped_exponent);
            (
                measure(clipped, gearing, outside, false)?,
                measure(clipped, gearing, outside, true)?,
            )
        } else {
            (plain.rate, plain.amount)
        };
        Ok(OvernightBoundedValue {
            plain,
            bounded_rate,
            bounded_amount,
            all_known,
        })
    }
}

impl<T: Real> DailySpreadAccrual<T> {
    // Term-index resets have the same positive simple factors and
    // inside spread as overnight deposits. Their own accrual scales the rate.
    pub(crate) fn from_simple_resets(resets: Vec<(T, f64)>) -> Self {
        let lower = resets
            .iter()
            .map(|(r, dt)| factor_floor(r.val(), *dt))
            .fold(f64::NEG_INFINITY, f64::max);
        Self {
            resets,
            scale: 1.,
            lower,
            annual: false,
        }
    }

    /// Largest inadmissible representable spread (possibly negative infinity).
    /// The spread must exceed this open lower bound on every applied factor.
    pub fn lower_bound(&self) -> f64 {
        self.lower
    }

    /// Detached unit-face, unit-gearing cash for a scalar root trial.
    pub fn value_at(&self, s: f64) -> Result<f64> {
        self.compound_at(s)?.cash(self.scale)
    }

    fn compound_at(&self, s: f64) -> Result<Compound> {
        if !s.is_finite() {
            return Err(E::InvalidValue);
        }
        if self.annual {
            let mut l = Wide::ZERO;
            for &(r, w) in &self.resets {
                l = l + super::annual::weighted_log(r.val(), s, Wide::from_f64(w) / 252.)?.1;
            }
            let (gross, gain) = super::annual::factors(l)?;
            return Ok(Compound::Scaled {
                gross,
                gain: Some((gain, Wide::ZERO)),
            });
        }
        let mut p = Compound::new();
        for &(r, w) in &self.resets {
            p.apply(r.val(), s, w)?;
        }
        Ok(p)
    }

    /// Cash and its first two partial derivatives with respect to the annual
    /// inside spread. Market/reset AD lanes remain active on all three.
    pub fn cash_jet(&self, s: T) -> Result<(T, T, T)> {
        TapeScope::rollback_on_err(|| {
            if !s.all_lanes_finite() {
                return Err(E::InvalidValue);
            }
            if self.annual {
                return super::annual::coupon_jet(&self.resets, s, self.scale);
            }
            let mut wide = Compound::new();
            let scale = Wide::from_f64(self.scale);
            let mut state = [T::from_f64(self.scale), T::zero(), T::zero()];
            let mut exponent = 0;
            for &(r, w) in &self.resets {
                let f = wide.apply(r.val(), s.val(), w)?;
                let e = factor_scale(f, f, w);
                let weight = Wide::from_f64(w).scale_exp2(-e).to_f64();
                let x = delta(r, s, weight) + f.scale_exp2(-e).to_f64();
                let [p, d, dd] = state;
                state = [
                    p * x,
                    d.mul_add(x, p * weight),
                    dd.mul_add(x, d * (2. * weight)),
                ];
                exponent += e;
                state[0] = (state[0] - state[0].val())
                    + product(wide.gross(), scale).scale_exp2(-exponent).to_f64();
                normalize(&mut state, &mut exponent);
            }
            let k = Wide::from_f64(1.).scale_exp2(exponent);
            let [p, d, dd] = state;
            let cash = scaled(p - p.val(), k) + wide.cash(self.scale)?;
            Ok((finite(cash)?, finite(scaled(d, k))?, finite(scaled(dd, k))?))
        })
    }

    /// Exact finite change C(s+bump)−C(s), even when s+bump rounds to s.
    pub fn cash_change(&self, s: T, bump: f64) -> Result<T> {
        TapeScope::rollback_on_err(|| {
            if !s.all_lanes_finite() || !bump.is_finite() {
                return Err(E::InvalidValue);
            }
            self.change(s, bump, |r| r, None)
        })
    }

    /// Detached C(to)−C(from) without subtracting nearly equal coupons or
    /// losing a small destination spread by reconstructing it from a large one.
    pub fn cash_difference_at(&self, from: f64, to: f64) -> Result<f64> {
        if !from.is_finite() || !to.is_finite() {
            return Err(E::InvalidValue);
        }
        self.change(from, to - from, |r| r.val(), Some(to))
    }

    fn change<U: Real>(
        &self,
        s: U,
        bump: f64,
        convert: impl Fn(T) -> U,
        to: Option<f64>,
    ) -> Result<U> {
        if self.annual {
            return super::annual::coupon_change(&self.resets, s, bump, to, convert, self.scale);
        }
        let mut state = [U::from_f64(self.scale), U::zero()];
        let mut exponent = 0;
        for &(rate, w) in &self.resets {
            let r = convert(rate);
            let f = checked_factor(r.val(), s.val(), w)?;
            let shifted = match to {
                Some(end) => checked_factor(r.val(), end, w)?,
                None => bumped_factor(r.val(), s.val(), bump, w),
            };
            if shifted.hi <= 0. || !shifted.hi.is_finite() {
                return Err(E::InvalidGrowth);
            }
            let e = factor_scale(f, shifted, w);
            let weight = Wide::from_f64(w).scale_exp2(-e).to_f64();
            let k = delta(r, s, weight);
            // Positive divided differences: no division by a small factor.
            let [p, divided] = state;
            state = [
                p * (k + f.scale_exp2(-e).to_f64()),
                divided.mul_add(k + shifted.scale_exp2(-e).to_f64(), p * weight),
            ];
            exponent += e;
            normalize(&mut state, &mut exponent);
        }
        let ds = to.map_or_else(
            || Wide::from_f64(bump),
            |end| add(Wide::from_f64(end), -Wide::from_f64(s.val())),
        );
        finite(scaled(state[1], ds.scale_exp2(exponent)))
    }
}

// With at most two simple resets per payment the equation is quadratic.
// Use the root with positive slope and verify it on the actual cash factors.
fn short_spread<T: Real>(
    periods: &[(T, DailySpreadAccrual<T>)],
    weights: &[Wide],
    exp: i64,
    lower: f64,
    residual: &impl Fn(f64) -> Option<Wide>,
) -> Option<(f64, Wide)> {
    let (mut a, mut b) = (0., 0.);
    for ((_, c), w) in periods.iter().zip(weights) {
        if c.annual {
            return None;
        }
        let w = w.scale_exp2(-exp).to_f64();
        match c.resets.as_slice() {
            [(_, x)] => b += w * x,
            [(r, x), (s, y)] => {
                a += w * x * y;
                b += w * (x * s.val().mul_add(*y, 1.) + y * r.val().mul_add(*x, 1.));
            }
            _ => return None,
        }
    }
    let c = residual(0.)?.to_f64();
    let slope = (-4. * a).mul_add(c, b * b).sqrt();
    if !(b > 0. && slope.is_normal() && slope > b * 0.125) {
        return None;
    }
    let root = -c / (0.5 * b + 0.5 * slope);
    if root - lower <= 1e-8 * root.abs() {
        return None;
    }
    let error = residual(root)?;
    let step = (error / slope).to_f64();
    if step.abs() > 64. * f64::EPSILON * root.abs() {
        return None;
    }
    let corrected = root - step;
    let r = if corrected == root {
        error
    } else {
        residual(corrected)?
    };
    ((r / slope).to_f64().abs() <= f64::EPSILON * corrected.abs()).then_some((corrected, r))
}

/// Solve Σ weight × coupon_cash(s) = target on the common positive-factor
/// domain. Weights include discounting (and any positive notional factors).
/// An empty or unattainable/unrepresentable root returns None. Sensitivities
/// differentiate the original discounted cash equation at the solution.
pub fn implied_daily_spread<T: Real>(
    periods: &[(T, DailySpreadAccrual<T>)],
    target: T,
) -> Result<Option<T>> {
    match TapeScope::rollback_on_err(|| -> std::result::Result<T, Option<E>> {
        if !target.all_lanes_finite()
            || periods
                .iter()
                .any(|(w, _)| !w.all_lanes_finite() || w.val() <= 0.)
        {
            return Err(Some(E::InvalidValue));
        }
        if periods.is_empty() {
            return Err(None);
        }
        let lower = periods
            .iter()
            .map(|(_, c)| c.lower_bound())
            .fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<_> = periods
            .iter()
            .map(|(w, c)| product(Wide::from_f64(w.val()), Wide::from_f64(c.scale)))
            .collect();
        let principal = weights.iter().copied().fold(Wide::ZERO, add);
        let target_w = Wide::from_f64(target.val());
        let gross_target = add(principal, target_w);
        if gross_target.hi <= 0. {
            return Err(None);
        }
        // Near the loss of all principal, compare positive *gross* factors rather
        // than two coupons whose net cash may both round to minus one.
        let gross = add(principal.scale_exp2(-1), target_w).hi < 0.;
        let exp = periods
            .iter()
            .map(|(w, _)| Wide::from_f64(w.val()).exp2)
            .max()
            .unwrap();
        let residual = |s: f64| -> Option<Wide> {
            if !s.is_finite() || s <= lower {
                return None;
            }
            let mut v = if gross { -gross_target } else { -target_w };
            for ((_, c), &w) in periods.iter().zip(&weights) {
                let p = c.compound_at(s).ok()?;
                v = add(v, product(w, if gross { p.gross() } else { p.gain() }));
            }
            Some(v.scale_exp2(-exp))
        };
        let eval = |s| {
            residual(s).and_then(|v| {
                let r = v.to_f64();
                r.is_finite().then_some(if r == 0. && !v.is_zero() {
                    f64::from_bits(1).copysign(v.hi)
                } else {
                    r
                })
            })
        };
        let (root, r) = if let Some(guess) = short_spread(periods, &weights, exp, lower, &residual)
        {
            if !target.has_nonzero_derivative_lanes()
                && periods.iter().all(|(w, c)| {
                    !w.has_nonzero_derivative_lanes()
                        && c.resets
                            .iter()
                            .all(|(f, _)| !f.has_nonzero_derivative_lanes())
                })
            {
                return Ok(T::from_f64(guess.0));
            }
            guess
        } else {
            let first = lower.next_up();
            let edge = eval(first);
            if edge.is_some_and(|x| x > 0.) {
                return Err(None);
            }
            let (anchor, initial) = match (edge, eval(0.)) {
                (Some(0.), _) => (first, 0.),
                (_, Some(zero)) => (0., zero),
                (Some(bound), None) => (first, bound),
                _ => return Err(None),
            };
            let dx = ql_math::solve_monotone_spread_brent(
                initial,
                -initial.signum(),
                190,
                None,
                |shift| Ok(eval(anchor + shift)),
            )?;
            let root = anchor + dx;
            (root, residual(root).ok_or(None)?)
        };
        let norm = Wide::from_f64(1.).scale_exp2(-exp);
        let mut f = -scaled(target, norm);
        let mut slope = T::zero();
        let mut curvature = 0.;
        for (weight, c) in periods {
            let Ok((v, a, b)) = c.cash_jet(T::from_f64(root)) else {
                return Err(None);
            };
            let w = scaled(*weight, norm);
            f = w.mul_add(v, f);
            slope = w.mul_add(a, slope);
            curvature = w.val().mul_add(b.val(), curvature);
        }
        let fx = slope.val();
        if !(fx > 0. && fx.is_finite()) {
            return Err(None);
        }
        let error = ((f - f.val()) + r.to_f64()) / fx;
        if !error.all_lanes_finite() || error.val().abs() > 1e-11 * root.abs().max(1.) {
            return Err(None);
        }
        // Lift the displacement from the solved spread. A huge absolute
        // spread is not a singularity of the normalized local slope.
        let lifted = crate::try_lift_cashflow_rate(
            0.,
            || error,
            slope / fx,
            curvature / fx,
            |shift| {
                let mut value = -scaled(target, norm);
                for (weight, coupon) in periods {
                    let cash = coupon.cash_jet(shift + root)?.0;
                    value = scaled(*weight, norm).mul_add(cash, value);
                }
                Ok(value / fx)
            },
            |_| E::InvalidValue,
        )
        .ok()
        .map(|d| d + root)
        .filter(|x| x.all_lanes_finite() && eval(x.val()).is_some());
        lifted.ok_or(None)
    }) {
        Ok(x) => Ok(Some(x)),
        Err(None) => Ok(None),
        Err(Some(e)) => Err(e),
    }
}
