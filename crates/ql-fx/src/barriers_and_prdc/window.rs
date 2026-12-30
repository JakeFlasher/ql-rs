//! Conditional normal integration for window KIKO and corridor fixings.
use super::WystupFxWindowKikoBarrierSpec as Contract;
use crate::black_delta::forward_level;
use crate::fx_double_barrier::{
    Bridge, FxDoubleBarrierError as Error, cash_on_bridge, exp_neg, payment_weight,
    terminal_density, terminal_integral,
};
use crate::mtm_reset_xccy_kiko_and_vol_weight::independent;
use crate::vv_barrier::{killed, log_image};
use ql_ad::Real;
use ql_math::scaled_math::{forward_gap, forward_log_ratio, log_ratio};

type Pair<T> = Result<[T; 2], Error>;

// Split at each moving wall and strike. The integrand includes its
// own normal density so the share and cash measures can use different centers.
fn panels<T: Real>(a: T, b: T, mut cuts: Vec<T>, f: impl Fn(T) -> Pair<T>) -> Pair<T> {
    if a.val() >= b.val() {
        return Ok([T::zero(); 2]);
    }
    cuts.retain(|z| z.val() > a.val() && z.val() < b.val());
    cuts.extend([a, b]);
    cuts.sort_by(|x, y| x.val().total_cmp(&y.val()));
    cuts.dedup_by(|x, y| x.val() == y.val());
    let rule = ql_math::quadrature::gauss_legendre(16);
    let mut total = [T::zero(); 2];
    for pair in cuts.windows(2) {
        let size = pair[1] - pair[0];
        let n = (size.val() / 3.).ceil().clamp(1., 64.) as i32;
        let half = size / (2. * f64::from(n));
        for j in 0..n {
            let center = pair[0] + half * f64::from(2 * j + 1);
            let mut part = [T::zero(); 2];
            for (&z, &w) in rule.nodes().iter().zip(rule.weights()) {
                let vals = f(center + half * z)?;
                for i in 0..2 {
                    part[i] += vals[i] * w;
                }
            }
            for i in 0..2 {
                total[i] += part[i] * half;
            }
        }
    }
    Ok(total)
}

// Constant-barrier first passage from distance h, in standard deviations
// of the monitoring period. An exponential tilt gives cash at first hit.
fn touch<T: Real>(h: T, mu: T, end: T, ld: T) -> Pair<T> {
    if h.val() <= 0. {
        return Ok([T::one(); 2]);
    }
    let hit = |v: T, z: T| {
        let image = -h - v;
        let p = if image.val() < -36. {
            log_image(z, image, T::zero()).exp()
        } else {
            (h * v * 2.).exp() * image.norm_cdf()
        };
        (-z).norm_cdf() + p
    };
    let p = hit(mu, end);
    if ld.val() == 0. && !ld.has_nonzero_derivative_lanes() {
        return Ok([p, p]);
    }
    let disc = mu * mu - ld * 2.;
    if disc.val() > 1e-6 && disc.val().is_finite() {
        let nu = disc.sqrt();
        let delta = if mu.val() > 0. {
            ld * 2. / (mu + nu)
        } else {
            mu - nu
        };
        if delta.val() * h.val() < 600. {
            return Ok([p, (delta * h).exp() * hit(nu, end + delta)]);
        }
    }
    crate::fx_first_exit::flux(h, None, -mu, ld, end)
}

fn marginal<T: Real>(h: T, z_start: T, end: T, mu: T, ld: T, ratio: T) -> Pair<T> {
    if ratio.val() == 0. {
        return touch(h, mu, end, ld);
    }
    let past = (-z_start).norm_cdf();
    let mut cuts = Vec::new();
    if ratio.val() > 1. {
        let center = end / ratio;
        for x in [-10., -3., 0., 3., 10.] {
            cuts.push(center + T::from_f64(x) / ratio);
        }
    }
    let tail = (10. + end.val().max(0.) / ratio.val().hypot(1.)).min(39.);
    let live = panels(
        T::from_f64(-10.),
        z_start.min_val(T::from_f64(tail)),
        cuts,
        |z| {
            let p = touch((z_start - z) * ratio, mu, end - z * ratio, ld)?;
            Ok(p.map(|x| x * z.norm_pdf()))
        },
    )?;
    Ok([past + live[0], past + live[1]])
}

fn walls<T: Real>(x: T, r: T, y: T, q: T, mass: T) -> Pair<T> {
    if r.val() <= 0. || q.val() <= 0. {
        return Ok([T::zero(); 2]);
    }
    let ko = mass * exp_neg(r * 2., q).1;
    if x.val() <= 0. || y.val() <= 0. {
        return Ok([T::zero(), ko]);
    }
    let survival = mass * Bridge::new(x, r)?.probabilities(y, q)?[0];
    let price = if (x + r).val() > 1. && survival.val() > 0.9 * ko.val() {
        independent(x, r, y, q, ko, mass)
    } else {
        ko - survival
    };
    Ok([survival, price])
}

// Truncated exponential tilt of the opening normal. Each bridge
// reflection has an exponent linear in the opening log level.
fn tail<T: Real>(z: T, a: T) -> T {
    let u = z - a * 2.;
    if u.val() < -36. {
        if z.val().abs() > 40. {
            T::zero()
        } else {
            log_image(z, u, T::zero()).exp()
        }
    } else {
        ((a - z) * a * 2.).exp() * u.norm_cdf()
    }
}

// Integrate paired reflected images analytically in the wide corridor.
// Use numerical conditioning below if a subtraction loses a small side.
fn images<T: Real>(m: T, r: T, sd: T, y: T, q: T) -> Option<[T; 2]> {
    let w = y + q;
    let (a, b) = (m / sd, r / sd);
    let segment = |v: T, x: T, t: T| {
        let z = v * sd;
        tail(x, z) - (-v * w * 2.).exp() * tail(-t, z)
    };
    let prior = (-a).norm_cdf() - (-q * w * 2.).exp() * tail(-a, q * sd);
    let base = a.min_val(b).norm_cdf() - (-a.max_val(b)).norm_cdf();
    let down = segment(y, a, b);
    let up = segment(q, b, a);
    let initial = prior + down;
    let mut live = base - down - up;
    let mut active = initial;
    for n in 1..=16 {
        let d = w * f64::from(n);
        let x = (-d * (d - y) * 2.).exp() * segment(d, a, b);
        let r = (-d * (d - q) * 2.).exp() * segment(d, b, a);
        let l = (-d * (d + y) * 2.).exp() * segment(d + y, a, b);
        let t = (-d * (d + q) * 2.).exp() * segment(d + q, b, a);
        let v = (x + r) - (l + t);
        active -= v;
        live += v;
        if x.val() + r.val() + l.val() + t.val() <= 1e-16 * live.val().min(active.val()) {
            break;
        }
    }
    (live.val() >= 1e-5 * base.val()
        && active.val() >= 1e-5 * initial.val()
        && prior.val() >= 0.
        && down.val() >= 0.
        && up.val() >= 0.)
        .then_some([live, active])
}

// Given the end level, the opening level has lower/upper distances
// distributed as m+sd*Z and r−sd*Z. A lower hit at opening already activates.
fn conditional<T: Real>(m: T, r: T, sd: T, y: T, q: T) -> Pair<T> {
    if sd.val() == 0. {
        return walls(m, r, y, q, T::one());
    }
    if q.val() <= 0. {
        return Ok([T::zero(); 2]);
    }
    let h = q * sd * sd;
    let width = y + q;
    if y.val() <= 0. {
        let single = killed(h, h, h - r, sd).map_err(|_| Error::Numerical)?;
        return Ok([T::zero(), single]);
    }
    if width.val() > 1.2
        && let Ok(p) = ql_ad::TapeScope::rollback_on_err(|| images(m, r, sd, y, q).ok_or(()))
    {
        return Ok(p);
    }
    let lo = -m / sd;
    let (image, miss) = exp_neg(q * 2., width);
    let prior = miss * lo.norm_cdf()
        + if image.val() == 0. {
            T::zero()
        } else {
            image * killed(h, h, h + m, sd).map_err(|_| Error::Numerical)?
        };
    let hi = r / sd;
    let mut cuts = Vec::new();
    for (a, b) in [(lo, y), (hi, -q)] {
        if (b * sd).val().abs() > 2. {
            for n in [4., 16., 32.] {
                cuts.push(a + T::from_f64(n) / (b * sd));
            }
        }
    }
    let (a, b) = (lo.max_val(T::from_f64(-10.)), hi.min_val(T::from_f64(10.)));
    let [live, in_] = panels(a, b, cuts, |z| {
        let p = walls((z - lo) * sd, (hi - z) * sd, y, q, T::one())?;
        Ok(p.map(|x| x * z.norm_pdf()))
    })?;
    Ok([live, prior + in_])
}

// Use the Garman–Kohlhagen engine's rounded forward as the center.
// For a sub-ulp carry, retain the gap recovered with expm1 instead.
fn log_forward<T: Real>(spot: T, h: T, growth: T) -> T {
    if growth.val().abs() >= 1e-8 && (spot.val() * growth.val().exp()).is_normal() {
        log_ratio(forward_level(spot, growth), h)
    } else {
        forward_log_ratio(spot, h, growth)
    }
}

fn deterministic<T: Real>(p: &Contract<T>, vanilla: T) -> [T; 5] {
    let (s, l, u) = (
        p.spot_fx_s0,
        p.lower_knock_in_barrier_l,
        p.upper_knock_out_barrier_u,
    );
    let (a, b) = (p.window_start_years_t1, p.window_end_years_t2);
    let (rd, rf) = (p.domestic_rate_rd, p.foreign_rate_rf);
    let rate = rd - rf;
    let at = |t: T, h: T| forward_gap(s, h, rate * t, forward_level(s, rate * t)).val();
    let at_open = at(a, u) >= 0.;
    let ko = at_open || at(b, u) >= 0.;
    let ki = at(a, l) <= 0. || at(b, l) <= 0.;
    let rebate = if ko {
        let when = if at_open { a } else { log_ratio(u, s) / rate };
        p.upper_ko_rebate_r * (-rd * when).exp()
    } else {
        T::zero()
    };
    let premium = if ki && !ko { vanilla } else { T::zero() };
    let bit = |yes| if yes { T::one() } else { T::zero() };
    [bit(ko), bit(ki), bit(!ko && !ki), rebate, premium]
}

pub(super) fn evaluate<T: Real>(p: &Contract<T>) -> Result<[T; 7], Error> {
    let (s, k, l, u) = (
        p.spot_fx_s0,
        p.strike_fx_k,
        p.lower_knock_in_barrier_l,
        p.upper_knock_out_barrier_u,
    );
    let (a, b, t) = (
        p.window_start_years_t1,
        p.window_end_years_t2,
        p.maturity_years_t,
    );
    let (rd, rf, v) = (p.domestic_rate_rd, p.foreign_rate_rf, p.volatility_sigma);
    if ![s, k, l, u, a, b, t, rd, rf, v, p.upper_ko_rebate_r]
        .iter()
        .all(Real::all_lanes_finite)
        || !(s.val() > 0.
            && l.val() > 0.
            && k.val() > 0.
            && u.val() > l.val()
            && v.val() >= 0.
            && a.val() >= 0.
            && b.val() >= a.val()
            && t.val() >= b.val())
    {
        return Err(Error::InvalidTerms);
    }
    let vanilla = crate::garman_kohlhagen_price(s, k, v, t, rd, rf, true);
    let [ko, ki, neither, rebate, premium] = if b.val() == 0. || v.val() == 0. {
        deterministic(p, vanilla)
    } else {
        stochastic(p)?
    };
    let value = premium + rebate;
    let ratio = if vanilla.val() == 0. {
        T::zero()
    } else {
        value / vanilla
    };
    let mut result = [ko, ki, neither, rebate, value, vanilla, ratio];
    if !result.iter().all(Real::all_lanes_finite) || premium.val() < 0. {
        return Err(Error::Numerical);
    }
    for p in &mut result[..3] {
        let x = p.val();
        if !(-2e-12..=1. + 2e-12).contains(&x) {
            return Err(Error::Numerical);
        }
        // Absorb normal quadrature roundoff without detaching risk.
        if !(0. ..=1.).contains(&x) {
            *p = (*p - x) + x.clamp(0., 1.);
        }
    }
    Ok(result)
}

// The conditional call includes the normal density and the discount.
// z is the fixing shock, m the residual forward log moneyness.
struct Call<T: Real> {
    stock: T,
    cash: T,
    vol: T,
    sd: T,
    rem: T,
    after: T,
}
impl<T: Real> Call<T> {
    fn new(stock: T, cash: T, vol: T, sd: T, rem: T) -> Self {
        let after = if rem.val() > 0. {
            vol * rem.sqrt()
        } else {
            T::zero()
        };
        Self {
            stock,
            cash,
            vol,
            sd,
            rem,
            after,
        }
    }
    fn call(&self, z: T, m: T) -> T {
        let weight = terminal_density(z - self.sd, self.stock);
        if self.after.val() == 0. {
            return if m.val() > 0. {
                weight * (-(-m).exp_m1())
            } else {
                T::zero()
            };
        }
        let d = m / self.after;
        let half = self.after * 0.5;
        if self.after.val() >= 0.01 && (d - half).val() > -36. && m.val() > -700. {
            return weight * ((d + half).norm_cdf() - (-m).exp() * (d - half).norm_cdf());
        }
        if m.val() < -0.5 {
            ql_vol::black76_price_with_difference(
                m.exp(),
                T::one(),
                m.exp_m1(),
                self.vol,
                self.rem,
                terminal_density(z, self.cash),
                true,
            )
        } else {
            ql_vol::black76_price_with_difference(
                T::one(),
                (-m).exp(),
                -(-m).exp_m1(),
                self.vol,
                self.rem,
                weight,
                true,
            )
        }
    }
}

fn stochastic<T: Real>(p: &Contract<T>) -> Result<[T; 5], Error> {
    let (s, k, l, u) = (
        p.spot_fx_s0,
        p.strike_fx_k,
        p.lower_knock_in_barrier_l,
        p.upper_knock_out_barrier_u,
    );
    let (a, b, t) = (
        p.window_start_years_t1,
        p.window_end_years_t2,
        p.maturity_years_t,
    );
    let (rd, rf, v) = (p.domestic_rate_rd, p.foreign_rate_rf, p.volatility_sigma);
    let drift = rd - rf - v * v * 0.5;
    let sd = v * b.sqrt();
    let lo = log_ratio(l, s);
    let hi = log_ratio(u, s);
    let lf = -log_forward(s, l, (rd - rf) * b);
    let hf = -log_forward(s, u, (rd - rf) * b);
    let zl = lf / sd + sd * 0.5;
    let zh = hf / sd + sd * 0.5;
    let rem = t - b;
    let log = log_forward(s, k, (rd - rf) * t);
    let zk = sd * 0.5 - log / sd;
    let stock = forward_level(s, -rf * t);
    if !stock.all_lanes_finite() || !sd.all_lanes_finite() || sd.val() == 0. {
        return Err(Error::Numerical);
    }
    let payoff = Call::new(stock, forward_level(k, -rd * t), v, sd, rem);
    // When the strike nearly touches the terminal wall, center the
    // normal at the strike before finding the remaining live interval.
    let (center, xl, xh, xk) = if rem.val() == 0. && a.val() > 0. && zk.val().abs() <= 65. {
        (zk, log_ratio(l, k) / sd, log_ratio(u, k) / sd, T::zero())
    } else {
        (T::zero(), zl, zh, zk)
    };
    let call = |x: T| payoff.call(center + x, (x - xk) * sd);
    let mut cuts = vec![xk, xl];
    if rem.val() > 0. {
        let delta = (rem / b).sqrt();
        for n in [-10., -3., 3., 10.] {
            cuts.push(xk + delta * n);
        }
    }
    let tail = (2. * (746. + stock.val().ln().max(0.))).sqrt();
    let start = T::from_f64((zl.val() - 8.).max(-tail).min(-10.) - center.val());
    let end = xh.min_val(T::from_f64(
        (zk.val() + 8.).max(sd.val() + 10.).min(sd.val() + tail) - center.val(),
    ));
    let rebate = p.upper_ko_rebate_r * (-rd * a).exp();
    if a.val() == b.val() {
        let ko = (-zh).norm_cdf();
        let ki = zl.norm_cdf();
        let mass = mass(zl, zh, log_ratio(u, l) / sd);
        let pv = panels(start, xl.min_val(end), cuts, |z| Ok([call(z), T::zero()]))?[0];
        return Ok([ko, ki, mass, rebate * ko, pv]);
    }
    let dur = b - a;
    let width = v * dur.sqrt();
    let (c, ratio) = if a.val() > 0. {
        ((a / b).sqrt(), (a / dur).sqrt())
    } else {
        (T::zero(), T::zero())
    };
    let mu = drift * dur / width;
    let barrier = |h: T| {
        if a.val() > 0. {
            let sa = v * a.sqrt();
            sa * 0.5 - log_forward(s, h, (rd - rf) * a) / sa
        } else {
            T::zero()
        }
    };
    let norm = (dur / b).sqrt();
    let [ko, hit] = marginal(hi / width, barrier(u), zh / norm, mu, -rd * dur, ratio)?;
    let ki = marginal(-lo / width, -barrier(l), -zl / norm, -mu, T::zero(), ratio)?[0];
    if a.val() == 0. && rem.val() == 0. {
        // Use the same centered terminal normal as the dated KIKO.
        let (x, r) = (-lo / sd, hi / sd);
        let neither = if x.val() > 0. && r.val() > 0. {
            cash_on_bridge(&Bridge::new(x, r)?, lf, hf, sd, T::one())?[0]
        } else {
            T::zero()
        };
        let pv = if r.val() <= 0. || k.val() >= u.val() {
            T::zero()
        } else {
            let (weight, post) = payment_weight(stock);
            let z = zk - sd;
            let (cuts, kink, offset) = if z.val().abs() <= 65. {
                ((log_ratio(l, k) / sd, log_ratio(u, k) / sd), T::zero(), z)
            } else {
                ((zl - sd, zh - sd), z, T::zero())
            };
            terminal_integral(
                cuts,
                sd,
                Some((kink, true)),
                weight,
                Some((x, r)),
                Some(offset),
                |z, y, q| {
                    let active = walls(x, r, y, q, terminal_density(z, weight))?[1];
                    Ok([active, T::zero()])
                },
            )?[0]
                * post
        };
        return Ok([ko, ki, neither, rebate * hit, pv]);
    }
    let (m, r) = (-lo / width * (dur / b), hi / width * (dur / b));
    for (wall, offset) in [(xl, -lo / width), (xh, -hi / width)] {
        if ratio.val() > 1. {
            let center = wall - offset * norm * (dur / a);
            for n in [-10., -3., 0., 3., 10.] {
                cuts.push(center + T::from_f64(n) / ratio);
            }
        }
        if offset.val() != 0. {
            for n in [2., 10., 30.] {
                cuts.push(wall + norm * T::from_f64(n) / offset);
            }
        }
    }
    let [survive, pv] = panels(start, end, cuts, |z| {
        let (y, q) = ((z - xl) / norm, (xh - z) / norm);
        let [no, joint] = conditional(m + c * c * y, r + c * c * q, c, y, q)?;
        Ok([(center + z).norm_pdf() * no, call(z) * joint])
    })?;
    Ok([ko, ki, survive, rebate * hit, pv])
}
// Conditioning on a single fixing prices both corridor schedules.
// Keep the exact width for adjacent walls and the strike gap for a
// final fixing. Both matter when the digital probabilities nearly cancel.
fn mass<T: Real>(zl: T, zh: T, width: T) -> T {
    if width.val() < 0.05 {
        super::unit_average(|x| (zl + width * x).norm_pdf()) * width
    } else if zl.val() > 0. {
        (-zl).norm_cdf() - (-zh).norm_cdf()
    } else {
        zh.norm_cdf() - zl.norm_cdf()
    }
}

pub(super) fn fader<T: Real>(
    p: &super::WystupFxFaderRangeAccrualSpec<T>,
    fixings: &[f64],
) -> Result<[T; 5], Error> {
    let (s, k, l, u) = (
        p.spot_fx_s0,
        p.strike_fx_k,
        p.accrual_corridor_lower_l,
        p.accrual_corridor_upper_u,
    );
    let (rd, rf, v, t) = (
        p.domestic_rate_rd,
        p.foreign_rate_rf,
        p.volatility_sigma,
        p.maturity_years_t,
    );
    let carry = rd - rf;
    let vanilla = crate::garman_kohlhagen_price(s, k, v, t, rd, rf, true);
    let stock = forward_level(s, -rf * t);
    let cash = forward_level(k, -rd * t);
    let gap = |h: T, tm: T| forward_gap(s, h, carry * tm, forward_level(s, carry * tm));
    let log = log_forward(s, k, carry * t);
    let full = if log.val().abs() < 0.5 {
        cash * log.exp_m1()
    } else {
        stock - cash
    };
    let mut total = [T::zero(); 4];
    for &f in fixings {
        let tm = t * f;
        let [accrual, in_, out, forward] = if tm.val() <= 0. || v.val() <= 0. {
            if gap(l, tm).val() > 0. && gap(u, tm).val() < 0. {
                [T::one(), vanilla, T::zero(), full]
            } else {
                [T::zero(), T::zero(), vanilla, T::zero()]
            }
        } else {
            let rem = t - tm;
            let sd = v * tm.sqrt();
            let level = |h: T| sd * 0.5 - log_forward(s, h, carry * tm) / sd;
            let (zl, zh, zk) = (level(l), level(u), sd * 0.5 - log / sd);
            let width = log_ratio(u, l) / sd;
            let accrual = mass(zl, zh, width);
            let payoff = Call::new(stock, cash, v, sd, rem);
            let (center, lo, hi, xk) = if width.val() < 0.1 && zl.val().abs() <= 65. {
                (
                    zl,
                    T::zero(),
                    width,
                    -forward_log_ratio(l, k, carry * rem) / sd,
                )
            } else if rem.val() == 0. && zk.val().abs() <= 65. {
                (zk, log_ratio(l, k) / sd, log_ratio(u, k) / sd, T::zero())
            } else {
                (T::zero(), zl, zh, zk)
            };
            let limit = (2. * (746. + stock.val().max(cash.val()).ln().max(0.))).sqrt();
            let start = T::from_f64(-limit - center.val());
            let end = T::from_f64(sd.val() + limit - center.val());
            let value = |a: T, b: T| {
                panels(a.max_val(start), b.min_val(end), vec![xk], |x| {
                    let z = center + x;
                    let m = (x - xk) * sd;
                    let fwd = if m.val() > 0. {
                        terminal_density(z - sd, stock) * (-(-m).exp_m1())
                    } else {
                        terminal_density(z, cash) * m.exp_m1()
                    };
                    Ok([payoff.call(z, m), fwd])
                })
            };
            // Use each tail directly when the corridor spans the call
            // region. Compute the larger side by in/out parity.
            let [inside, fw] = if lo.val() <= start.val() && hi.val() >= end.val() {
                [vanilla, full]
            } else {
                value(lo, hi)?
            };
            if inside.val() > 0.9 * vanilla.val() || accrual.val() > 0.99 {
                let [cl, fl] = value(start, lo)?;
                let [ch, fh] = value(hi, end)?;
                let outside = cl + ch;
                let (ci, co) = if outside.val() < inside.val() {
                    (vanilla - outside, outside)
                } else {
                    (inside, vanilla - inside)
                };
                [
                    accrual,
                    ci,
                    co,
                    if accrual.val() > 0.99 {
                        full - (fl + fh)
                    } else {
                        fw
                    },
                ]
            } else {
                [accrual, inside, vanilla - inside, fw]
            }
        };
        for (sum, x) in total.iter_mut().zip([accrual, in_, out, forward]) {
            *sum += x / (fixings.len() as f64);
        }
    }
    let [a, i, o, f] = total;
    let result = [vanilla, a, i, o, f];
    if !result.iter().all(Real::all_lanes_finite) {
        return Err(Error::Numerical);
    }
    Ok(result)
}
