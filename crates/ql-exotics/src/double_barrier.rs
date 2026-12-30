use crate::digital_american::exp_power_times_norm_cdf_diff;
use crate::equity_decision_law::log_ratio;
use ql_ad::Real;
use ql_instruments::OptionType;
use ql_vol::black_scholes_price;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DoubleBarrierType {
    KnockOut,
    KnockIn,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DoubleBarrierOptionSpec<T: Real> {
    pub option_type: OptionType,
    pub barrier_type: DoubleBarrierType,
    pub spot: T,
    pub strike: T,
    pub barrier_lo: T,
    pub barrier_hi: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
    pub expiry: T,
    pub series_terms: i32,
}

/// Distances from spot to the two walls in terminal standard deviations.
/// Under each numeraire the normalized log process is Brownian motion
/// with drift on [0,1], killed outside (−down,up).
#[derive(Clone, Copy)]
pub(crate) struct Corridor<T> {
    pub down: T,
    pub up: T,
}

impl<T: Real> Corridor<T> {
    pub fn new(spot: T, lo: T, hi: T, width: T) -> Self {
        Self {
            down: log_ratio(spot, lo) / width,
            up: log_ratio(hi, spot) / width,
        }
    }

    // Killed density at distance z from the upper wall. For a wide
    // corridor pair images before subtraction so the zero at either
    // endpoint is retained even one ulp from a wall.
    fn density(self, z: T, drift: T, terms: usize) -> T {
        let w = self.down + self.up;
        let x = self.up - z;
        let (a, b, z) = if z.val() * 2. > w.val() {
            (self.up, self.down, w - z)
        } else {
            (self.down, self.up, z)
        };
        if w.val() <= 2. {
            let mut sum = T::zero();
            for n in 1..=terms {
                let k = T::from_f64(n as f64 * std::f64::consts::PI) / w;
                if k.val() > 56. {
                    break;
                }
                let start = if a.val() < b.val() {
                    (k * a).sin() * if n % 2 == 0 { -1. } else { 1. }
                } else {
                    (k * b).sin()
                };
                sum += start * (k * z).sin() * (-k * k * 0.5).exp();
            }
            return sum * 2. / w * (drift * (x - drift * 0.5)).exp();
        }
        let gap = |x: T| -(-x * 2.).exp_m1();
        let mut bridge = T::zero();
        if b.val() <= a.val() {
            // Pair +n and -n about the nearer paying wall.
            let direct = gap(b * z);
            bridge = direct;
            for n in 1..=terms {
                let u = w * n as f64;
                let v = u - w;
                if v.val() > 28. {
                    break;
                }
                bridge += direct * ((-u * (u + z - b) * 2.).exp() + (-u * (u - z + b) * 2.).exp())
                    - (-((v + a) * (u - z)) * 2.).exp() * gap(u * z * 2.) * gap(u * b * 2.);
            }
        } else {
            // The start and end are near opposite walls. Pair -n with
            // n+1 so that both small endpoint factors are explicit.
            for n in 0..terms {
                let u = w * n as f64;
                if u.val() > 28. {
                    break;
                }
                let f = z * (u * 2. + b);
                let g = a * (u * 2. + w - z);
                bridge += (-u * (u + b - z) * 2.).exp()
                    * (gap(f) * gap(g) - (-(f + g) * 2.).exp() * gap(a * z * 2.));
            }
        }
        bridge * (x - drift).norm_pdf()
    }

    fn integrate(self, drift: T, extent: T, terms: usize, payoff: impl Fn(T) -> T) -> T {
        let rule = ql_math::quadrature::gauss_legendre(16);
        // Keep twelve normal deviations either side of the mode.
        let mode = (self.up - drift).max_val(T::zero()).min_val(extent);
        let lo = (mode - 12.).max_val(T::zero());
        let hi = (mode + 12.).min_val(extent);
        let panels = (hi - lo).val().ceil().max(1.) as usize;
        let half = (hi - lo) / (2 * panels) as f64;
        let mut sum = T::zero();
        for j in 0..panels {
            for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
                let z = lo + half * ((2 * j + 1) as f64 + node);
                sum += self.density(z, drift, terms) * payoff(z) * weight;
            }
        }
        sum * half
    }

    /// Surviving and knocked-in terminal mass, plus the final series increment.
    /// An absent strike requests the whole corridor for a binary rebate.
    pub fn terminal(self, drift: T, strike: Option<(T, bool)>, terms: usize) -> (T, T, f64) {
        let (a, b) = (self.down, self.up);
        let width = a + b;
        let full = || match strike {
            Some((cut, true)) => (drift - cut).norm_cdf(),
            Some((cut, false)) => (cut - drift).norm_cdf(),
            None => T::one(),
        };
        // A wall more than 56 standard deviations from the deterministic
        // path contributes less than f64 can represent even after scaling.
        // Discard it before forming potentially overflowing image weights.
        let lower_far = a.val() + drift.val().min(0.) > 56.;
        let upper_far = b.val() - drift.val().max(0.) > 56.;
        if lower_far && upper_far {
            return (full(), T::zero(), 0.);
        }
        if drift.val() - b.val() > 56. || -drift.val() - a.val() > 56. {
            return (T::zero(), full(), 0.);
        }
        if lower_far || upper_far {
            let (x, sign) = if lower_far { (b, -1.) } else { (a, 1.) };
            let (cut, upper) = match strike {
                Some((level, call)) => (x + level * sign, call != lower_far),
                None => (T::zero(), true),
            };
            let (hit, survival, ki, ko) =
                ql_instruments::single_barrier_probabilities(x, drift * sign, T::one(), cut, upper);
            return if strike.is_some() {
                (ko, ki, 0.)
            } else {
                (survival, hit, 0.)
            };
        }
        // The quadrature does not return the final increment. Only use
        // it once the corresponding series has reached its tail cutoff.
        let tail = if width.val() <= 2. {
            terms as f64 * std::f64::consts::PI > 56. * width.val()
        } else {
            terms.saturating_sub(1) as f64 * width.val() > 28.
        };
        if strike.is_none() && tail && a.val().min(b.val()) < 1e-4 {
            let out = self.integrate(drift, width, terms, |_| T::one());
            return (out, T::one() - out, 0.);
        }
        let (low, high) = match strike {
            None => (-a, b),
            Some((cut, true)) => (cut.max_val(-a), b),
            Some((cut, false)) => (-a, cut.min_val(b)),
        };
        if width.val() <= 2. {
            // In a narrow corridor the sine series avoids subtracting
            // nearly identical Gaussian images. Integrate each mode.
            let mut survival = T::zero();
            let mut last = f64::INFINITY;
            for n in 1..=terms {
                let k = T::from_f64(n as f64 * std::f64::consts::PI) / width;
                if k.val() > 56. {
                    last = 0.;
                    break;
                }
                let edge = |x: T| {
                    let v = if x.val() == -a.val() {
                        -k
                    } else if x.val() == b.val() {
                        if n % 2 == 0 { -k } else { k }
                    } else {
                        let z = k * (x + a);
                        drift * z.sin() - k * z.cos()
                    };
                    (drift * (x - drift * 0.5)).exp() * v
                };
                let term = (k * a).sin() * (edge(high) - edge(low)) * (-k * k * 0.5).exp() * 2.
                    / (width * (k * k + drift * drift));
                survival += term;
                last = term.val().abs();
            }
            return (survival, full() - survival, last);
        }

        // Each image has a shifted normal law. Keep omitted terminal tails
        // explicitly so a small knock-in is not a difference of vanilla PVs.
        let image = |offset: T| {
            let d = drift + offset * 2.;
            exp_power_times_norm_cdf_diff(drift * offset * 2., d - low, d - high)
        };
        let direct = image(T::zero());
        let lost = match strike {
            None => (-a - drift).norm_cdf() + (drift - b).norm_cdf(),
            Some((cut, true)) => {
                (drift - b).norm_cdf()
                    + if cut.val() < -a.val() {
                        exp_power_times_norm_cdf_diff(T::zero(), -a - drift, cut - drift)
                    } else {
                        T::zero()
                    }
            }
            Some((cut, false)) => {
                (-a - drift).norm_cdf()
                    + if cut.val() > b.val() {
                        exp_power_times_norm_cdf_diff(T::zero(), drift - b, drift - cut)
                    } else {
                        T::zero()
                    }
            }
        };
        let mut correction = -image(-a);
        let mut last = f64::INFINITY;
        for n in 1..=terms {
            // Beyond the first pair every image has an additional
            // exp(−2(n-1)² width²) suppression, independent of the drift.
            let previous = width * ((n - 1) as f64);
            if previous.val() > 28. {
                last = 0.;
                break;
            }
            let delta = width * n as f64;
            let upper = image(-delta) - image(previous + b);
            let lower = image(delta) - image(-a - delta);
            correction += upper + lower;
            last = upper.val().abs() + lower.val().abs();
        }
        (direct + correction, lost - correction, last)
    }
}

pub fn price_double_barrier_option<T: Real>(spec: &DoubleBarrierOptionSpec<T>) -> T {
    let (s, k, lo, hi) = (spec.spot, spec.strike, spec.barrier_lo, spec.barrier_hi);
    let call = spec.option_type.is_call();
    let vanilla = black_scholes_price(s, k, spec.vol, spec.expiry, spec.rate, spec.div_yield, call);
    let knock_in = spec.barrier_type == DoubleBarrierType::KnockIn;
    let known = |hit: bool| if hit == knock_in { vanilla } else { T::zero() };
    if s.val() <= lo.val()
        || s.val() >= hi.val()
        || (call && k.val() >= hi.val())
        || (!call && k.val() <= lo.val())
    {
        return known(true);
    }
    if spec.expiry.val() <= 0. {
        return known(false);
    }
    let width = spec.vol * spec.expiry.sqrt();
    let carry = (spec.rate - spec.div_yield) * spec.expiry;
    if width.val() <= 0. {
        return known(
            carry.val() <= log_ratio(lo, s).val() || carry.val() >= log_ratio(hi, s).val(),
        );
    }
    let lower_far =
        log_ratio(s, lo).val() + (carry - width * width * 0.5).val().min(0.) > 56. * width.val();
    let upper_far =
        log_ratio(hi, s).val() - (carry + width * width * 0.5).val().max(0.) > 56. * width.val();
    if lower_far && upper_far {
        return known(false);
    }
    if (lower_far || upper_far) && k.val() > 0. {
        use crate::{BarrierOptionSpec, BarrierType, MonitoringFrequency, price_barrier_option};
        return price_barrier_option(&BarrierOptionSpec {
            option_type: spec.option_type,
            barrier_type: match (lower_far, knock_in) {
                (true, true) => BarrierType::UpIn,
                (true, false) => BarrierType::UpOut,
                (false, true) => BarrierType::DownIn,
                (false, false) => BarrierType::DownOut,
            },
            spot: s,
            strike: k,
            barrier: if lower_far { hi } else { lo },
            rebate: T::zero(),
            rate: spec.rate,
            div_yield: spec.div_yield,
            vol: spec.vol,
            expiry: spec.expiry,
            monitoring: MonitoringFrequency::Continuous,
        });
    }
    let corridor = Corridor::new(s, lo, hi, width);
    let strike = (k.val() > 0.).then(|| (log_ratio(k, s) / width, call));
    let terms = spec.series_terms.max(1) as usize;
    if k.val() > 0. {
        // Near a wall a surviving call or put is a small positive strip.
        // Integrate the payoff itself; cash and stock CDFs can agree to
        // all their stored digits even though the strip has finite risk.
        let (wall, sign, c) = if call {
            (hi, 1., corridor)
        } else {
            (
                lo,
                -1.,
                Corridor {
                    up: corridor.down,
                    down: corridor.up,
                },
            )
        };
        let end = log_ratio(wall, k) * sign / width;
        let extent = end.min_val(c.up + c.down);
        if extent.val() < 0.1 || c.up.val().min(c.down.val()) < 1e-4 || width.val() < 1e-8 {
            let drift = (carry / width - width * 0.5) * sign;
            let out = c.integrate(drift, extent, terms, |z| {
                let h = width * (end - z) * sign;
                if h.val().abs() < 0.5 {
                    k * h.exp_m1() * sign
                } else {
                    (wall * (-z * width * sign).exp() - k) * sign
                }
            }) * (-spec.rate * spec.expiry).exp();
            return if knock_in { vanilla - out } else { out };
        }
    }
    let (s_out, s_in, _) = corridor.terminal(carry / width + width * 0.5, strike, terms);
    let (k_out, k_in, _) = corridor.terminal(carry / width - width * 0.5, strike, terms);
    let dq = (-spec.div_yield * spec.expiry).exp();
    let dr = (-spec.rate * spec.expiry).exp();
    let price =
        |stock: T, cash: T| (s * (dq * stock) - k * (dr * cash)) * if call { 1. } else { -1. };
    let out = price(s_out, k_out);
    let inside = price(s_in, k_in);
    let smaller_is_in = inside.val() <= out.val();
    let small = if smaller_is_in { inside } else { out };
    let small = if small.val() < 0. {
        T::zero()
    } else if small.val() > vanilla.val() {
        vanilla
    } else {
        small
    };
    if knock_in == smaller_is_in {
        small
    } else {
        vanilla - small
    }
}
