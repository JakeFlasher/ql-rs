//! Black value and risk when intermediate cash, density or variance
//! products fall outside binary64. Keep the common scale F φ(d1) = K φ(d2).

use crate::implied::{WidthLaw, WidthPartials};
use ql_ad::{Real, ScaledJetCoeff as W};
use ql_math::{erf, normal_mills_ratio, scaled_normal_mills_drop};

const WIDE: std::ops::RangeInclusive<f64> = 1e-75..=1e75;

#[derive(Clone, Copy)]
pub(super) enum Region {
    Direct,
    Intrinsic,
    Tail(f64, f64),
    Scaled,
}

#[inline]
pub(super) fn region([f, k, v, t, df]: [f64; 5], gap: f64) -> Region {
    use Region::*;
    let s = v * t.sqrt();
    if s > 12.
        || ![f, k, v, t, df.abs()]
            .into_iter()
            .all(|x| WIDE.contains(&x))
    {
        return Scaled;
    }
    let m = gap.abs();
    let half_var = 0.5 * s * s;
    let level = f.max(k);
    let narrow = super::small_gap(gap, k, s) && m <= 8. * s * k;
    if !narrow && gap != f - k {
        return Scaled;
    }
    if m > 112. * s * level {
        // With these bounds even two maximal seeds cannot recover the density.
        return Intrinsic;
    }
    let log_fk = || {
        if m <= 0.5 * k {
            (gap / k).ln_1p()
        } else {
            (f / k).ln()
        }
    };
    // At a zero of d1 or d2 the relative gap is 1-exp(-half_var).
    if m <= level * half_var * 1.00001
        && m * (1. + half_var) >= level * half_var * 0.99999
        && close_to_zero_d(log_fk(), s)
    {
        return Scaled;
    }
    if narrow {
        return Direct;
    }
    let tail = if s < 0.02 { 3. } else { 8. };
    if m <= tail * s * f.min(k) {
        return Direct;
    }
    let log = log_fk();
    let u = log.abs() / s;
    if u > 112. {
        Intrinsic
    } else if u < tail {
        Direct
    } else {
        Tail(log, s)
    }
}

#[inline]
pub(crate) fn needed(args: [f64; 5], gap: f64) -> bool {
    !matches!(region(args, gap), Region::Direct)
}

// For a narrow distribution the gap isolates common displacement risk.
// For a broad distribution the two deltas are well separated and a
// small strike derivative can disappear if recovered from their sum.
pub(crate) fn use_gap_for_risk(gap: f64, k: f64, total_deviation: f64) -> bool {
    gap.abs() <= 0.5 * k && total_deviation <= 1.
}

impl Region {
    // When the normalised time value stays normal we can share the
    // inverse solver's expansion of the two nearly equal cash legs.
    pub(super) fn tail_value(self, [f, k, _, _, _]: [f64; 5], gap: f64, call: bool) -> Option<f64> {
        use implied_vol::{DefaultSpecialFn, PriceBlackScholesNormalised};
        let Self::Tail(log, s) = self else {
            return None;
        };
        if (1e-7..0.25).contains(&s) && log.abs() < 36. * s && f.min(k) > 1e-8 {
            let b = PriceBlackScholesNormalised::builder()
                .log_moneyness(log)
                .total_volatility(s)
                .build_unchecked()
                .calculate::<DefaultSpecialFn>();
            let intrinsic = (if call { gap } else { -gap }).max(0.);
            Some(b * (f * k).sqrt() + intrinsic)
        } else {
            None
        }
    }
}

pub(super) fn tail_price<T: Real>(region: Region, args: [T; 5], gap: T, call: bool) -> T {
    let raw = args.map(Real::val);
    let [f, k, _, _, df] = raw;
    let active = T::needs_second_order()
        || args.iter().any(Real::has_nonzero_derivative_lanes)
        || gap.has_nonzero_derivative_lanes();
    if let Region::Tail(log, s) = region {
        // Bound the density using the nearer d and the cash range above.
        // Two extreme derivative seeds require a wider window than cash alone.
        let cutoff = if active {
            83.
        } else if f.min(k) * df.abs() <= 1e16 {
            40.
        } else {
            48.
        };
        if log.abs() / s - s * 0.5 > cutoff {
            return args[4] * (if call { gap } else { -gap }).max_val(T::zero());
        }
    }
    let value = region.tail_value(raw, gap.val(), call);
    if !active && let Some(v) = value {
        return T::from_f64(v * df);
    }
    Black::with_premium(raw, gap.val(), call, value).price(args, Some(gap), T::one())
}

fn close_to_zero_d(log: f64, width: f64) -> bool {
    let half_var = 0.5 * width * width;
    (log.abs() - half_var).abs() <= 1e-6 * half_var
}

pub(crate) struct Black {
    f: W,
    k: W,
    width: W,
    root_time: W,
    d1: W,
    d2: W,
    premium: W,
    forward_delta: W,
    strike_delta: W,
    shift_delta: W,
    vega: W,
}

#[derive(Clone, Copy)]
pub(crate) enum Sensitivity {
    Delta,
    Gamma,
    Vega,
    Theta,
    Vanna,
    Volga,
}

impl Black {
    pub(super) fn with_premium(args: [f64; 5], gap: f64, call: bool, premium: Option<f64>) -> Self {
        let mut point = Self::new(args, gap, call);
        if let Some(value) = premium {
            point.premium = W::from_f64(value);
        }
        point
    }

    pub(crate) fn new([f, k, v, t, _]: [f64; 5], gap: f64, call: bool) -> Self {
        let w = W::from_f64;
        let root_time = w(t.sqrt());
        let width = root_time * v;
        let s = width.to_f64();
        let ratio = f / k;
        let rel = gap / k;
        let log_fk = if rel.abs() < f64::MIN_POSITIVE {
            w(gap) / k
        } else if (-0.5..=1.).contains(&rel) {
            w(rel.ln_1p())
        } else if ratio.is_normal() {
            w(ratio.ln())
        } else {
            w(f.ln() - k.ln())
        };
        let (d1, d2) = if gap != 0. && close_to_zero_d(log_fk.to_f64(), s) {
            // Even a correctly rounded logarithm can erase vanna or volga.
            let log = if rel.abs() <= 0.5 {
                ql_math::scaled_math::scaled_ln_1p(w(gap) / k)
            } else {
                ql_math::scaled_math::scaled_ln(w(f) / k)
            };
            let half_var = w(v) * v * t * 0.5;
            ((log + half_var) / width, (log - half_var) / width)
        } else {
            let mid = log_fk / width;
            (mid + width * 0.5, mid - width * 0.5)
        };
        Self::from_levels([w(f), w(k), w(gap)], [d1, d2], root_time, width, call)
    }

    fn from_levels(
        [f, k, d]: [W; 3],
        [d1, d2]: [W; 2],
        root_time: W,
        width: W,
        call: bool,
    ) -> Self {
        let w = W::from_f64;
        let s = width.to_f64();
        let (x, y) = (d1.to_f64(), d2.to_f64());
        let density = |z: f64| {
            if z.abs() < 37. {
                w(z.norm_pdf())
            } else {
                W::from_log_product(std::f64::consts::TAU.sqrt().recip(), -0.5 * z * z)
            }
        };
        let vega = if x.abs() <= y.abs() {
            density(x) * f
        } else {
            density(y) * k
        };
        let cdf = |z: f64, amount: W| {
            if z < -36. {
                vega * normal_mills_ratio(-z) / amount
            } else {
                w(z.norm_cdf())
            }
        };
        let otm_call = d.hi <= 0.;
        let otm_delta = if otm_call { cdf(x, f) } else { -cdf(-x, f) };
        // The Mills difference is exact for equal-sign d's. If the
        // interval straddles zero, use its mass or the small cash leg.
        let tv = if s < f64::MIN_POSITIVE {
            // M(x) − M(x+s) tends to −s M'(x). Keep s in the scaled
            // product even when a separately supplied spread is nonzero.
            let m = ql_math::normal_mills_ratio_ad(ql_ad::Dual::<1>::variable(x.abs(), 0));
            vega * width * -m.d[0]
        } else if x <= 0. {
            vega * scaled_normal_mills_drop(-x, s)
        } else if y >= 0. {
            vega * scaled_normal_mills_drop(y, s)
        } else if x >= 1. && y <= -1. {
            // Near the upper bound recover both tails from the same
            // width vega F φ(d1) = K φ(d2), even at very different levels.
            let cap = if otm_call { f } else { k };
            cap - vega * (normal_mills_ratio(x) + normal_mills_ratio(-y))
        } else if (d / k).to_f64().abs() <= 0.5 {
            let mass = 0.5
                * (erf(x * std::f64::consts::FRAC_1_SQRT_2)
                    + erf(-y * std::f64::consts::FRAC_1_SQRT_2));
            if otm_call {
                f * mass + d * y.norm_cdf()
            } else {
                k * mass - d * (-x).norm_cdf()
            }
        } else if otm_call {
            f * x.norm_cdf() - vega * normal_mills_ratio(-y)
        } else {
            k * (-y).norm_cdf() - vega * normal_mills_ratio(x)
        };
        let premium = if call == otm_call {
            tv
        } else {
            tv + if otm_call { -d } else { d }
        };
        Self {
            f,
            k,
            width,
            root_time,
            d1,
            d2,
            premium,
            vega,
            forward_delta: if call { cdf(x, f) } else { -cdf(-x, f) },
            strike_delta: if call { -cdf(y, k) } else { cdf(-y, k) },
            // Euler's identity gives Φ(d1)-Φ(d2) as a sum of positive terms.
            shift_delta: (tv - d * otm_delta) / k,
        }
    }

    // Keep prepaid cash in scaled units if the discount or forward cannot
    // be represented. Locally rebase the two legs at spot and strike so
    // the same Black price and delta jets carry rate and dividend risk.
    pub(super) fn spot<T: Real>(
        [spot, strike, vol, t, r, q]: [T; 6],
        call: bool,
        delta: bool,
    ) -> T {
        use ql_math::scaled_math::{scaled_exp, scaled_exp_m1, scaled_ln};
        let w = W::from_f64;
        let (s, k) = (w(spot.val()), w(strike.val()));
        let (rq, rr) = (w(-q.val()) * t.val(), w(-r.val()) * t.val());
        let (dq, dr) = (scaled_exp(rq), scaled_exp(rr));
        let (a, b) = (s * dq, k * dr);
        let log = scaled_ln(s / k) + (rq - rr);
        let gap = if log.to_f64().abs() < 0.5 {
            b * scaled_exp_m1(log)
        } else {
            a - b
        };
        let relative = |rate: T| {
            let exponent = -rate * t;
            (exponent - exponent.val()).exp()
        };
        let boost = relative(q);
        if vol.val() <= 0. {
            if delta {
                let d = super::intrinsic_delta(log.hi, 0., call);
                return T::sum_products(&[(dq * d, [boost])]);
            }
            if log.hi == 0. && vol.val() == 0. {
                return super::fixed_atm(
                    Some((spot * boost, dq)),
                    vol,
                    t,
                    T::one(),
                    super::AtmRisk::Price,
                );
            }
            let sign = if call { 1. } else { -1. };
            if sign * log.hi <= 0. {
                return T::zero();
            }
            let ds = spot * boost - spot.val();
            let dk = strike * relative(r) - strike.val();
            return T::sum_products(&[
                (gap * sign, [T::one()]),
                (dq * sign, [ds]),
                (-dr * sign, [dk]),
            ]);
        }
        let root = w(t.val().sqrt());
        let width = root * vol.val();
        let half_var = w(vol.val()) * vol.val() * t.val() * 0.5;
        let z = [(log + half_var) / width, (log - half_var) / width];
        let mut point = Self::from_levels([a, b, gap], z, root, width, call);
        point.f = s;
        point.k = k;
        point.forward_delta = point.forward_delta * dq;
        point.strike_delta = point.strike_delta * dr;
        let args = [
            spot * boost,
            strike * relative(r),
            vol,
            t,
            if delta { boost } else { T::one() },
        ];
        if delta {
            if T::derivative_order() > 2 {
                return point.partials(0., false).nested_delta(args);
            }
            point.greek(args, Sensitivity::Delta)
        } else {
            point.price(args, None, T::one())
        }
    }

    // The cash probability is the signed strike derivative. Work in
    // (F−K,K) near par, where subtracting the two level sensitivities
    // would erase the response to a common displacement.
    pub(crate) fn digital<T: Real>(&self, f: T, k: T, gap: T, vol: T, cash: T, sign: f64) -> T {
        let probability = -self.strike_delta * sign;
        let amount = cash.val();
        let (x, y, s) = (self.d1, self.d2, self.width);
        let shifted = gap.val().abs() <= 0.5 * k.val();
        let level = if shifted { gap } else { f };
        if T::derivative_order() > 2 {
            return self.partials(level.val(), shifted).nested_digital(
                [level, k, vol, T::one(), cash],
                probability,
                self.vega * sign / self.k,
            );
        }
        let r = W::from_f64(level.val()) / self.k;
        // K φ(d2) = F φ(d1).
        let slope = self.vega * sign / self.k / self.f / s;
        let root = self.root_time;
        let grad = [slope, -r * slope, -slope * self.f * x * root];
        let dd = -slope * x / self.f / s;
        let ds = slope * (x * y - W::from_f64(1.)) / s * root;
        T::lift_jet2_fn(
            &[level, k, vol, cash],
            (probability * amount).to_f64(),
            |i| {
                if i == 3 {
                    probability
                } else {
                    grad[i] * amount
                }
            },
            |i, j| {
                let h = match (i.min(j), i.max(j)) {
                    (0, 0) => dd,
                    (0, 1) => -r * dd - slope / self.k,
                    (1, 1) => r * (r * dd + slope * 2. / self.k),
                    (0, 2) => ds,
                    (1, 2) => -r * ds,
                    (2, 2) => slope * self.f * (x + y - x * x * y) / s * root * root,
                    (3, 3) => return W::ZERO,
                    (a, _) => return grad[a],
                };
                h * amount
            },
        )
    }

    pub(crate) fn partials(&self, gap: f64, shifted: bool) -> WidthPartials {
        let s = self.width;
        let v = self.vega;
        // Near a shared shift use (F-K,K), so the small common slope
        // survives the subtraction of forward and strike deltas.
        let (ratio, delta_k, vanna_k) = if shifted {
            let ratio = W::from_f64(gap) / self.k;
            (
                ratio,
                self.shift_delta,
                v / self.f * (W::from_f64(1.) + ratio * self.d1 / s),
            )
        } else {
            (self.f / self.k, self.strike_delta, v * self.d1 / s / self.k)
        };
        WidthPartials {
            law: WidthLaw::Black {
                forward: self.f,
                d1: self.d1.to_f64(),
                d2: self.d2.to_f64(),
            },
            price: self.premium,
            delta: [self.forward_delta, delta_k],
            vega: v,
            gamma: v / s / self.f / self.f,
            ratio,
            vanna: [-(v * self.d2) / s / self.f, vanna_k],
            volga: v * self.d1 * self.d2 / s,
        }
    }

    pub(crate) fn price<T: Real>(
        &self,
        [f, k, vol, time, df]: [T; 5],
        gap: Option<T>,
        multiplier: T,
    ) -> T {
        let d = W::from_f64(df.val()) * multiplier.val();
        let value = (self.premium * d).to_f64();
        let s = self.width;
        let v = self.vega;
        let sqrt_t = self.root_time;
        let ds_dt = s * 0.5 / time.val();
        let shifted = gap.filter(|d| use_gap_for_risk(d.val(), k.val(), s.to_f64()));
        let p = self.partials(shifted.map_or(0., Real::val), shifted.is_some());
        if T::derivative_order() > 2 {
            return p.nested([shifted.unwrap_or(f), k, vol, time, df], multiplier, None);
        }
        let grad = [p.delta[0], p.delta[1], v * sqrt_t, v * ds_dt];
        T::lift_jet2_fn(
            &[shifted.unwrap_or(f), k, vol, time, df, multiplier],
            value,
            |i| match i {
                4 => self.premium * multiplier.val(),
                5 => self.premium * df.val(),
                _ => d * grad[i],
            },
            |i, j| {
                let h = match (i.min(j), i.max(j)) {
                    (0..=1, 0..=1) => p.cash_hessian(i, j),
                    (a @ 0..=1, 2) => p.vanna[a] * sqrt_t,
                    (a @ 0..=1, 3) => p.vanna[a] * ds_dt,
                    (2, 2) => p.volga * time.val(),
                    (2, 3) => (p.volga * s + v) * 0.5 / sqrt_t,
                    (3, 3) => (p.volga * s - v) * ds_dt * 0.5 / time.val(),
                    (4, 4) | (5, 5) => return W::ZERO,
                    (4, 5) => return self.premium,
                    (a, 4) => return grad[a] * multiplier.val(),
                    (a, _) => return grad[a] * df.val(),
                };
                d * h
            },
        )
    }

    // Apart from delta, each Greek is φ(d1) times a monomial in
    // (F,K,σ,T) and one of 1, d2, d1*d2. Differentiate in log coordinates
    // before applying the input units. No intermediate inverse powers.
    pub(crate) fn greek<T: Real>(&self, args: [T; 5], kind: Sensitivity) -> T {
        use Sensitivity::*;
        let w = W::from_f64;
        let raw = args.map(Real::val);
        let [_, _, vol, _, df] = raw;
        let (x, y) = (self.d1, self.d2);
        let phi = self.vega / self.f;
        let (factor, powers, polynomial) = match kind {
            Delta => (phi, [0.; 4], W::ZERO),
            Gamma => (phi / self.f / self.width, [-1., 0., -1., -0.5], w(1.)),
            Vega => (self.vega * self.root_time, [1., 0., 0., 0.5], w(1.)),
            Theta => (
                -self.vega * vol * 0.5 / self.root_time,
                [1., 0., 1., -0.5],
                w(1.),
            ),
            Vanna => (-phi / vol, [0., 0., -1., 0.], y),
            Volga => (self.vega * self.root_time / vol, [1., 0., -1., 0.5], x * y),
        };
        let amount = if matches!(kind, Delta) {
            self.forward_delta
        } else {
            factor * polynomial
        };
        let value = (amount * df).to_f64();
        let inv = w(1.) / self.width;
        let dx = [inv, -inv, -y, -y * 0.5];
        let dy = [inv, -inv, -x, -x * 0.5];
        let curvature = |z: W, i: usize, j: usize| match (i.min(j), i.max(j)) {
            (_, 0 | 1) => W::ZERO,
            (a @ (0 | 1), b) => -dx[a] * if b == 2 { 1. } else { 0.5 },
            _ => {
                z * if i == 2 && j == 2 {
                    1.
                } else if i == 3 && j == 3 {
                    0.25
                } else {
                    0.5
                }
            }
        };
        let dp = |i: usize| match kind {
            Vanna => dy[i],
            Volga => dx[i] * y + x * dy[i],
            _ => W::ZERO,
        };
        let log_slope = |i: usize| w(powers[i]) - x * dx[i];
        let slope = |i: usize| match kind {
            Delta => dx[i],
            _ => polynomial * log_slope(i) + dp(i),
        };
        let grad = |i: usize| factor * slope(i) / raw[i];
        T::lift_jet2_fn(
            &args,
            value,
            |i| if i == 4 { amount } else { grad(i) * df },
            |i, j| {
                if i == 4 || j == 4 {
                    return if i == j { W::ZERO } else { grad(i.min(j)) };
                }
                let xx = curvature(x, i, j);
                let second = if matches!(kind, Delta) {
                    xx - x * dx[i] * dx[j]
                } else {
                    let pp = match kind {
                        Vanna => curvature(y, i, j),
                        Volga => xx * y + dx[i] * dy[j] + dx[j] * dy[i] + x * curvature(y, i, j),
                        _ => W::ZERO,
                    };
                    polynomial * (log_slope(i) * log_slope(j) - dx[i] * dx[j] - x * xx)
                        + log_slope(i) * dp(j)
                        + log_slope(j) * dp(i)
                        + pp
                };
                let adjusted = if i == j { second - slope(i) } else { second };
                factor * df * adjusted / raw[i] / raw[j]
            },
        )
    }
}
