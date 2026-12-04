//! Effective-annual overnight quotes. Keep the inside spread separate until
//! its daily cash (or its finite change) is formed.
use super::{
    OvernightBoundedValue, OvernightCouponError as E, OvernightCouponValue, OvernightLocalBounds,
    daily_spread::{bumped_factor, checked_factor},
};
use ql_ad::{Real, ScaledJetCoeff as W};
type Result<T> = std::result::Result<T, E>;
fn of(x: f64) -> W {
    W::from_f64(x)
}
pub(super) fn log1p(x: W, gross: W) -> W {
    if x.to_f64().abs() < 0.125 {
        ql_math::scaled_math::scaled_ln_1p(x)
    } else {
        ql_math::scaled_math::scaled_ln(gross)
    }
}
fn value<T: Real>(x: T) -> Result<T> {
    x.all_lanes_finite().then_some(x).ok_or(E::InvalidValue)
}

pub(super) fn weighted_log<T: Real>(r: T, s: T, w: W) -> Result<(T, W)> {
    let g = checked_factor(r.val(), s.val(), 1.)?;
    let l = log1p(of(r.val()) + of(s.val()), g) * w;
    let d = w / g;
    let dd = -d / g;
    Ok((
        value(T::lift_jet2_fn(&[r, s], l.to_f64(), |_| d, |_, _| dd))?,
        l,
    ))
}
/// L(r+s+b)−L(r+s). An exact destination is used only for detached
/// scalar comparisons; a supplied bump need not change the rounded spread.
pub(super) fn weighted_shift<T: Real>(r: T, s: T, b: T, w: W, to: Option<f64>) -> Result<(T, W)> {
    let g = checked_factor(r.val(), s.val(), 1.)?;
    let next = if let Some(end) = to {
        checked_factor(r.val(), end, 1.)?
    } else {
        bumped_factor(r.val(), s.val(), b.val(), 1.)
    };
    if next.hi <= 0. || !next.hi.is_finite() {
        return Err(E::InvalidGrowth);
    }
    let ds = to.map_or_else(|| of(b.val()), |end| of(end) - of(s.val()));
    let l = log1p(ds / g, next / g) * w;
    let db = w / next;
    let dr = -db * ds / g;
    let rr = -dr * (of(1.) / g + of(1.) / next);
    let rb = -db / next;
    let x = T::lift_jet2_fn(
        &[r, s, b],
        l.to_f64(),
        |i| if i == 2 { db } else { dr },
        |i, j| if i == 2 || j == 2 { rb } else { rr },
    );
    Ok((value(x)?, l))
}
pub(super) fn factors(l: W) -> Result<(W, W)> {
    let h = l.to_f64();
    if !h.is_finite() {
        return Err(E::InvalidGrowth);
    }
    Ok((
        ql_math::scaled_math::scaled_exp(l),
        ql_math::scaled_math::scaled_exp_m1(l),
    ))
}
pub(super) fn with_value<T: Real>(x: T, v: W) -> T {
    T::lift_jet2_fn(&[x], v.to_f64(), |_| of(1.), |_, _| W::ZERO)
}
/// ln[(1+x)/(1+y)], without subtracting two rounded annual log marks.
pub(super) fn relative<T: Real>(x: T, y: T, span: W) -> Result<(T, W)> {
    let gx = checked_factor(x.val(), 0., 1.)?;
    let gy = checked_factor(y.val(), 0., 1.)?;
    let l = log1p((of(x.val()) - of(y.val())) / gy, gx / gy) * span;
    let a = span / gx;
    let b = -span / gy;
    let v = T::lift_jet2_fn(
        &[x, y],
        l.to_f64(),
        |i| if i == 0 { a } else { b },
        |i, j| match (i, j) {
            (0, 0) => -a / gx,
            (1, 1) => -b / gy,
            _ => W::ZERO,
        },
    );
    Ok((value(v)?, l))
}

#[derive(Clone, Copy)]
pub(super) struct LogSum<T> {
    active: T,
    hi: W,
    low: W,
}
impl<T: Real> LogSum<T> {
    pub(super) fn zero() -> Self {
        Self {
            active: T::zero(),
            hi: W::ZERO,
            low: W::ZERO,
        }
    }
    pub(super) fn add(&mut self, (x, w): (T, W)) {
        self.active += x;
        let h = self.hi + w;
        self.low = self.low
            + if self.hi.exp2 >= w.exp2 {
                (self.hi - h) + w
            } else {
                (w - h) + self.hi
            };
        self.hi = h;
    }
    pub(super) fn wide(self) -> W {
        self.hi + self.low
    }
    pub(super) fn get(self) -> T {
        with_value(self.active, self.wide())
    }
}

// g=1+r+s, a=1+r0+s. Keep both log(g/a) and q=a/g−1 in
// difference form, including their common-spread derivatives.
fn centered<T: Real>(r: T, r0: T, s: T) -> Result<(T, (T, W))> {
    let g = checked_factor(r.val(), s.val(), 1.)?;
    let a = checked_factor(r0.val(), s.val(), 1.)?;
    let one = of(1.);
    let ar = of(r0.val()) - of(r.val());
    let q = ar / g;
    let t = a / g;
    let iv = one / g;
    let ia = one / a;
    let iv2 = iv * iv;
    let ia2 = ia * ia;
    let v = T::lift_jet2_fn(
        &[r, r0, s],
        q.to_f64(),
        |i| match i {
            0 => -t * iv,
            1 => iv,
            _ => -q * iv,
        },
        |i, j| match (i.min(j), i.max(j)) {
            (0, 0) => t * iv2 * 2.,
            (0, 2) => (one + q * 2.) * iv2,
            (1, 1) => W::ZERO,
            (2, 2) => q * iv2 * 2.,
            _ => -iv2,
        },
    );
    let log = log1p(-ar / a, g / a);
    let ds = q * ia;
    let l = T::lift_jet2_fn(
        &[r, r0, s],
        log.to_f64(),
        |i| match i {
            0 => iv,
            1 => -ia,
            _ => ds,
        },
        |i, j| match (i.min(j), i.max(j)) {
            (0, 0) | (0, 2) => -iv2,
            (1, 1) | (1, 2) => ia2,
            (2, 2) => -ds * (iv + ia),
            _ => W::ZERO,
        },
    );
    Ok((value(v)?, (value(l)?, log)))
}

// A single product g^b exp(relative), retaining its cash gain separately.
// The pure power curvature b(b−1) vanishes exactly at one business year.
#[derive(Clone, Copy)]
pub(super) struct Power<T> {
    r: T,
    s: T,
    relative: T,
    g: W,
    b: W,
    gross: W,
    gain: W,
}
impl<T: Real> Power<T> {
    fn new(r: T, s: T, relative: LogSum<T>, b: W) -> Result<Self> {
        let g = checked_factor(r.val(), s.val(), 1.)?;
        let x = of(r.val()) + of(s.val());
        let rel = relative.wide();
        let one = of(1.);
        let (gross, gain) = if rel.is_zero() && (b - one).is_zero() {
            (g, x)
        } else if rel.is_zero() && b.is_zero() {
            (one, W::ZERO)
        } else {
            factors(log1p(x, g) * b + rel)?
        };
        Ok(Self {
            r,
            s,
            relative: relative.get(),
            g,
            b,
            gross,
            gain,
        })
    }
    pub(super) fn gross(&self) -> W {
        self.gross
    }
    // k*f*(product or gain), plus a separately scaled external cash leg.
    fn cash(&self, f: T, k: W, net: bool, outside: T, units: W) -> Result<T> {
        let scale = self.gross * k;
        let v = scale * f.val();
        let d = self.b / self.g;
        let part = if net { self.gain } else { self.gross } * k;
        let comp = part * f.val() + units * outside.val();
        value(T::lift_jet2_fn(
            &[self.r, self.s, self.relative, f, outside],
            comp.to_f64(),
            |i| match i {
                0 | 1 => v * d,
                2 => v,
                3 => part,
                _ => units,
            },
            |i, j| match (i.min(j), i.max(j)) {
                (0 | 1, 0 | 1) => v * d * (self.b - of(1.)) / self.g,
                (0 | 1, 2) => v * d,
                (0 | 1, 3) => scale * d,
                (2, 2) => v,
                (2, 3) => scale,
                _ => W::ZERO,
            },
        ))
    }
    pub(super) fn measure(&self, gear: T, spread: T, units: W, tau: W) -> Result<T> {
        self.cash(gear, units / tau, true, spread, units)
    }
}
/// Actual business-day counts in each tuple. A scaled inverse-rate variance
/// avoids P''=P[(Σw/g)²−Σw/g²] cancellation on nearly equal rates.
pub(super) fn coupon_jet<T: Real>(rates: &[(T, f64)], s: T, scale: f64) -> Result<(T, T, T)> {
    let r0 = rates
        .iter()
        .min_by(|a, b| a.0.val().total_cmp(&b.0.val()))
        .ok_or(E::InvalidPeriod)?
        .0;
    let days = rates.iter().map(|(_, d)| d).sum::<f64>();
    let time = of(days) / 252.;
    let mut relative = LogSum::zero();
    let mut differences = Vec::with_capacity(rates.len());
    let mut sum = T::zero();
    for &(r, days) in rates {
        let w = of(days) / 252.;
        let (q, (l, wide)) = centered(r, r0, s)?;
        relative.add((l * w.to_f64(), wide * w));
        sum += q * days;
        differences.push((q, days));
    }
    let mean = sum / days;
    let one = T::one() + mean;
    let mut variance = T::zero();
    for (q, n) in differences {
        let d = q - mean;
        variance += d * d * (n / 252.);
    }
    let curvature = one * one * (time * (time - of(1.))).to_f64() - variance;
    let amount = |b: W, m: T, net| {
        Power::new(r0, s, relative, b)?.cash(m, of(scale), net, T::zero(), W::ZERO)
    };
    Ok((
        amount(time, T::one(), true)?,
        amount(time - of(1.), one * time.to_f64(), false)?,
        amount(time - of(2.), curvature, false)?,
    ))
}

/// Resolve a product as (1+r0+s0)^(days/252) times its relative growth.
/// The fixed exponent matters: for a full business year of identical DI
/// quotes, moving the common fixing/spread changes the annual cash linearly.
pub(super) struct AnnualProduct<T> {
    anchor: Option<(T, T)>,
    days: i64,
    relative: LogSum<T>,
}
impl<T: Real> AnnualProduct<T> {
    pub(super) fn new() -> Self {
        Self {
            anchor: None,
            days: 0,
            relative: LogSum::zero(),
        }
    }
    pub(super) fn project(&mut self, log: T) {
        self.relative.add((log, of(log.val())));
    }
    pub(super) fn add(&mut self, r: T, s: T, days: i32) -> Result<()> {
        if days <= 0 {
            return Err(E::InvalidPeriod);
        }
        let g = checked_factor(r.val(), s.val(), 1.)?;
        self.days += i64::from(days);
        let Some((r0, s0)) = self.anchor else {
            self.anchor = Some((r, s));
            return Ok(());
        };
        let a = checked_factor(r0.val(), s0.val(), 1.)?;
        let weight = of(f64::from(days)) / 252.;
        let diff = (of(r.val()) - of(r0.val())) + (of(s.val()) - of(s0.val()));
        let t = T::lift_jet2_fn(
            &[r, r0, s, s0],
            diff.to_f64(),
            |i| of(if i % 2 == 0 { 1. } else { -1. }),
            |_, _| W::ZERO,
        );
        let w = log1p(diff / a, g / a) * weight;
        let dd = weight / g;
        let da = -dd * diff / a;
        let h = -dd / g;
        let x = T::lift_jet2_fn(
            &[r0, s0, t],
            w.to_f64(),
            |i| if i == 2 { dd } else { da },
            |i, j| {
                if i == 2 || j == 2 {
                    h
                } else {
                    -da * (of(1.) / a + of(1.) / g)
                }
            },
        );
        self.relative.add((value(x)?, w));
        Ok(())
    }
    pub(super) fn finish(self) -> Result<Power<T>> {
        let (r, s) = self.anchor.unwrap_or((T::zero(), T::zero()));
        Power::new(r, s, self.relative, of(self.days as f64) / 252.)
    }
}

// Finite change of the anchored power product, including market and
// common-spread risk. At 252 equal resets it is the bump itself.
pub(super) fn coupon_change<T: Real, U: Real>(
    rates: &[(T, f64)],
    s: U,
    bump: f64,
    to: Option<f64>,
    convert: impl Fn(T) -> U,
    scale: f64,
) -> Result<U> {
    let r0 = convert(
        rates
            .iter()
            .min_by(|x, y| x.0.val().total_cmp(&y.0.val()))
            .ok_or(E::InvalidPeriod)?
            .0,
    );
    let shifted = |r: f64| -> Result<W> {
        if let Some(y) = to {
            return checked_factor(r, y, 1.);
        }
        let g = bumped_factor(r, s.val(), bump, 1.);
        if g.hi.is_finite() && g.hi > 0. {
            Ok(g)
        } else {
            Err(E::InvalidGrowth)
        }
    };
    let a = checked_factor(r0.val(), s.val(), 1.)?;
    let a1 = shifted(r0.val())?;
    let ds = to.map_or_else(|| of(bump), |y| of(y) - of(s.val()));
    let one = of(1.);
    let ia = one / a;
    let ia1 = one / a1;
    let mut rel = LogSum::zero();
    let mut change = LogSum::zero();
    let mut count = 0.;
    for &(rate, days) in rates {
        let r = convert(rate);
        let w = of(days) / 252.;
        count += days;
        let g = checked_factor(r.val(), s.val(), 1.)?;
        let g1 = shifted(r.val())?;
        let (_, (l, wl)) = centered(r, r0, s)?;
        rel.add((l * w.to_f64(), wl * w));
        // Ratio of the bumped and unbumped g/a terms. Subtract rates
        // before differencing their logarithms or reciprocal powers.
        let z = ds * (of(r0.val()) - of(r.val())) / (g * a1);
        let wc = log1p(z, (g1 * a) / (g * a1)) * w;
        let iv = one / g;
        let iv1 = one / g1;
        let p = -w * ds * iv * iv1;
        let q = w * ds * ia * ia1;
        let both = w * ds * (of(r.val()) - of(r0.val())) * (g + a1) * iv * iv1 * ia * ia1;
        let pp = -p * (iv + iv1);
        let qq = -q * (ia + ia1);
        let v = U::lift_jet2_fn(
            &[r, r0, s],
            wc.to_f64(),
            |i| match i {
                0 => p,
                1 => q,
                _ => both,
            },
            |i, j| match (i.min(j), i.max(j)) {
                (0, 0) | (0, 2) => pp,
                (1, 1) | (1, 2) => qq,
                (2, 2) => both * (of(2.) / (g + a1) - (iv + iv1 + ia + ia1)),
                _ => W::ZERO,
            },
        );
        change.add((v, wc));
    }
    let b = of(count) / 252.;
    let loga = log1p(of(r0.val()) + of(s.val()), a);
    let diff_log = log1p(ds / a, a1 / a);
    let pdiff = |u: W| -> Result<W> {
        if u.is_zero() {
            return Ok(W::ZERO);
        }
        if (u - one).is_zero() {
            return Ok(ds);
        }
        if (u + one).is_zero() {
            return Ok(-ds * ia * ia1);
        }
        Ok(factors(loga * u)?.0 * factors(diff_log * u)?.1)
    };
    let e = factors(rel.wide())?.0 * scale;
    let (te, tm) = factors(change.wide())?;
    let new = factors((loga + diff_log) * b)?.0;
    let val = e * (pdiff(b)? + new * tm);
    let d = e * b * (pdiff(b - one)? + new * ia1 * tm);
    let dd = e * b * (b - one) * (pdiff(b - of(2.))? + new * ia1 * ia1 * tm);
    let h = e * new * te;
    value(U::lift_jet2_fn(
        &[r0, s, rel.get(), change.get()],
        val.to_f64(),
        |i| match i {
            0 | 1 => d,
            2 => val,
            _ => h,
        },
        |i, j| match (i.min(j), i.max(j)) {
            (0 | 1, 0 | 1) => dd,
            (0 | 1, 2) => d,
            (0 | 1, 3) => h * b * ia1,
            (2, 2) => val,
            _ => h,
        },
    ))
}

// Only annual-effective coupons allocate these separate product states;
// simple-rate coupons retain their original scalar accumulation.
pub(super) struct CouponGrowth<T> {
    base: AnnualProduct<T>,
    paid: AnnualProduct<T>,
    bounded: AnnualProduct<T>,
    shift: LogSum<T>,
    daily: bool,
}
impl<T: Real> CouponGrowth<T> {
    pub(super) fn new(daily: bool) -> Box<Self> {
        Box::new(Self {
            base: AnnualProduct::new(),
            paid: AnnualProduct::new(),
            bounded: AnnualProduct::new(),
            shift: LogSum::zero(),
            daily,
        })
    }
    pub(super) fn project(&mut self, lg: T) {
        self.base.project(lg);
    }
    pub(super) fn observe(
        &mut self,
        r: T,
        spread: T,
        days: i32,
        bounds: Option<OvernightLocalBounds<T>>,
    ) -> Result<()> {
        self.base.add(r, T::zero(), days)?;
        let s = if self.daily { spread } else { T::zero() };
        if self.daily {
            self.paid.add(r, s, days)?;
            self.shift.add(weighted_shift(
                r,
                T::zero(),
                s,
                of(f64::from(days)) / 252.,
                None,
            )?);
        }
        if let Some(b) = bounds {
            let quote = of(r.val()) + of(s.val());
            let floor = match b {
                OvernightLocalBounds::Floor(v) | OvernightLocalBounds::Collar { floor: v, .. } => {
                    Some(v)
                }
                _ => None,
            };
            let cap = match b {
                OvernightLocalBounds::Cap(v) | OvernightLocalBounds::Collar { cap: v, .. } => {
                    Some(v)
                }
                _ => None,
            };
            let binding = floor
                .filter(|v| (quote - of(v.val())).hi < 0.)
                .or_else(|| cap.filter(|v| (quote - of(v.val())).hi > 0.));
            let (r, s) = binding.map_or((r, s), |k| (k, T::zero()));
            self.bounded.add(r, s, days)?;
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
        bounded: bool,
        all_known: bool,
    ) -> Result<OvernightBoundedValue<T>> {
        let day = of(tau);
        let base_di = self.base.finish()?;
        let paid_di = if self.daily {
            self.paid.finish()?
        } else {
            base_di
        };
        let bounded_di = if bounded {
            self.bounded.finish()?
        } else {
            paid_di
        };
        let (factor, outside) = if self.daily {
            (&paid_di, T::zero())
        } else {
            (&base_di, spread)
        };
        let cash_scale = of(notional) * amount_fraction;
        let rate = factor.measure(gearing, outside, of(1.), day)?;
        let amount = factor.measure(gearing, outside, cash_scale, day)?;
        let effective_index_rate = base_di.measure(T::one(), T::zero(), of(1.), day)?;
        let effective_spread = if self.daily {
            let b = base_di.gross();
            let difference = if self.shift.wide().to_f64().abs() < 0.5 {
                b * factors(self.shift.wide())?.1 / day
            } else {
                (paid_di.gross() - b) / day
            };
            with_value(
                paid_di.measure(T::one(), T::zero(), of(1.), day)? - effective_index_rate,
                difference,
            )
        } else {
            spread
        };
        if !effective_spread.all_lanes_finite() {
            return Err(E::InvalidValue);
        }
        let plain = OvernightCouponValue {
            rate,
            amount,
            effective_index_rate,
            effective_spread,
        };
        let (bounded_rate, bounded_amount) = if bounded {
            (
                bounded_di.measure(gearing, outside, of(1.), day)?,
                bounded_di.measure(gearing, outside, cash_scale, day)?,
            )
        } else {
            (rate, amount)
        };
        Ok(OvernightBoundedValue {
            plain,
            bounded_rate,
            bounded_amount,
            all_known,
        })
    }
}
