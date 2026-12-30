//! Static replication in log strike and flat-volatility wing moments.
use super::{BakshiKapadiaMadanMomentStripSpec, DemeterfiDermanVarswapGridSpec};
use ql_ad::Real;
use ql_math::scaled_math::log_ratio;

// In y = log(K/F), Q(K) dK/K² = (Q(K)/K) dy. Quote the
// undiscounted option with unit strike and forward exp(-y).
#[derive(Clone, Copy)]
pub(crate) struct VarianceStrip<T: Real> {
    pub(crate) atm: T,
    pub(crate) skew: T,
    pub(crate) curvature: T,
    pub(crate) t: T,
    pub(crate) flat_wings: bool,
}

pub(super) fn unit_integrals<T: Real, const N: usize>(
    n: usize,
    f: impl Fn(f64) -> [T; N],
) -> [T; N] {
    let gl = ql_math::quadrature::gauss_legendre(n);
    let mut sums = [T::zero(); N];
    for (&x, &w) in gl.nodes().iter().zip(gl.weights()) {
        for (sum, v) in sums.iter_mut().zip(f((x + 1.) * 0.5)) {
            *sum += v * (w * 0.5);
        }
    }
    sums
}

pub(crate) fn unit_mean<T: Real>(n: usize, f: impl Fn(f64) -> T) -> T {
    unit_integrals(n, |x| [f(x)])[0]
}

impl<T: Real> VarianceStrip<T> {
    pub(super) fn flat(self) -> bool {
        [self.skew, self.curvature]
            .into_iter()
            .all(|x| x.val() == 0. && !x.has_nonzero_derivative_lanes())
    }
    fn smile(self, y: T) -> (T, T, T) {
        let x = if self.flat_wings {
            y.max_val(T::from_f64(0.25_f64.ln()))
                .min_val(T::from_f64(2.5_f64.ln()))
        } else {
            y
        };
        let sig = (self.atm + x * (self.skew + x * self.curvature)).max_val(T::zero());
        if x.val() != y.val() || sig.val() == 0. {
            (sig, T::zero(), T::zero())
        } else {
            (
                sig,
                self.skew + x * self.curvature * 2.,
                self.curvature * 2.,
            )
        }
    }

    fn price(y: T, std: T, call: bool) -> T {
        if y.val().abs() <= 0.5 {
            // The put/call difference is smaller than the premiums at
            // short maturities. Preserve the normalized forward gap.
            let gap = (-y).exp_m1();
            return crate::black76_with_difference(
                T::one() + gap,
                T::one(),
                gap,
                std,
                T::one(),
                call,
            );
        }
        crate::black_scholes_price(T::one(), T::one(), std, T::one(), T::zero(), y, call)
    }

    // One wing of a bounded strip, starting nearest the forward. Keep
    // the log width independent of the origin even for adjacent strikes.
    fn integrate_leg<const N: usize>(
        self,
        start: T,
        width: T,
        call: bool,
        max_power: f64,
        volatility: impl Fn(T) -> T,
        emit: impl Fn(T, T) -> [T; N],
    ) -> [T; N] {
        if self.t.val() == 0. || (self.flat() && self.atm.val() == 0.) {
            let limit = if start.val() == 0. {
                self.atm * self.atm * 0.5
            } else {
                T::zero()
            };
            return emit(T::zero(), limit);
        }
        let sqrt_t = self.t.sqrt();
        let std = self.atm * sqrt_t;
        let sign = if call { 1. } else { -1. };
        let mut area = [T::zero(); N];
        let mut last = T::zero();
        let steep = self.skew.val().abs() * sqrt_t.val() > 0.25;
        let far = self.flat() && start.val() >= 3. * std.val() && std.val() < 1.;
        let stops = if far {
            // Far from the forward the Gaussian tail decays on the shorter
            // log-strike scale std²/start. Avoid skipping the entire tail.
            if start.val() > 41. * std.val() {
                return area;
            }
            let step = (std / start) * std;
            [step * 6., step * 20., step * 48.]
        } else if self.flat()
            && std.val() > 2.
            && start.val() + width.val() < 0.5 * std.val().powi(2)
        {
            [width; 3]
        } else if steep {
            [std * 1.5 - start, std * 6. - start, width]
        } else {
            [std * 3. - start, std * 9. - start, width]
        };
        for stop in stops {
            let end = width.min_val(stop);
            let span = end - last;
            if span.val() <= 0. {
                continue;
            }
            let origin = start + last;
            let order = if max_power > 12. {
                32
            } else if !far && span.val() <= std.val() * 0.8 {
                8
            } else if steep {
                32
            } else {
                16
            };
            // Limit the change in a K^p weight within any one panel.
            let panels = ((span.val() * (max_power / 16.).max(2.)).ceil() as usize).clamp(1, 128);
            let dx = span / (panels as f64);
            for i in 0..panels {
                let panel = unit_integrals(order, |u| {
                    let y = (origin + dx * (i as f64 + u)) * sign;
                    emit(y, Self::price(y, volatility(y) * sqrt_t, call))
                });
                for (sum, v) in area.iter_mut().zip(panel) {
                    *sum += dx * v;
                }
            }
            if end.val() == width.val() {
                break;
            }
            last = end;
        }
        area.map(|x| x * 2. / self.t)
    }

    fn leg(self, start: T, width: T, call: bool) -> T {
        self.integrate_leg(
            start,
            width,
            call,
            0.,
            |y| self.smile(y).0,
            |_, price| [price],
        )[0]
    }

    fn wing(self, f: T, near: T, far: T, call: bool) -> T {
        let distance = |x, y| {
            if call {
                log_ratio(y, x)
            } else {
                log_ratio(x, y)
            }
        };
        let start = distance(f, near);
        let width = if self.flat_wings && (far.val() == 0. || far.val().is_infinite()) {
            T::from_f64(f64::INFINITY)
        } else {
            distance(near, far)
        };
        if self.flat_wings {
            // Inside the lognormal median, two put tails both contain
            // almost all the variance. Integrate their spread directly.
            if !call
                && self.flat()
                && start.val() + width.val()
                    < (self.atm.val().powi(2) * self.t.val() * 0.5).min(700.)
            {
                return self.leg(start, width, call);
            }
            let edge = f * if call { 2.5 } else { 0.25 };
            let beyond = |k: T| {
                if call {
                    k.val() > edge.val()
                } else {
                    k.val() < edge.val()
                }
            };
            if beyond(far) && (!beyond(near) || width.val() > 0.01) {
                let cut = if beyond(near) { near } else { edge };
                let kept = if beyond(near) {
                    T::zero()
                } else {
                    self.leg(start, distance(near, cut), call)
                };
                let tail = |k: T| {
                    if k.val() == 0. || k.val().is_infinite() {
                        T::zero()
                    } else {
                        self.tail(log_ratio(k, f), call)
                    }
                };
                return kept + (tail(cut) - tail(far));
            }
        }
        self.leg(start, width, call)
    }

    pub(crate) fn variance(self, f: T, lo: T, hi: T) -> T {
        if hi.val() <= lo.val() {
            return T::zero();
        }
        let mut v = T::zero();
        if lo.val() < f.val() {
            v += self.wing(f, hi.min_val(f), lo, false);
        }
        if hi.val() > f.val() {
            v += self.wing(f, lo.max_val(f), hi, true);
        }
        v
    }

    // Integrate an infinite flat-volatility wing by parts. The boundary
    // premium and truncated Gaussian first moment carry the same units.
    fn tail(self, y: T, call: bool) -> T {
        self.tail_with_vol(y, call, self.smile(y).0)
    }

    fn tail_with_vol(self, y: T, call: bool, sigma: T) -> T {
        let s = sigma * self.t.sqrt();
        if s.val() <= 0. || y.val().abs() > s.val() * (40. + s.val() * 0.5) {
            return T::zero();
        }
        let z = -y / s - s * 0.5;
        let sign = if call { 1. } else { -1. };
        let moment = s * (z * sign * (z * sign).norm_cdf() + z.norm_pdf());
        (Self::price(y, s, call) - moment) * sign * 2. / self.t
    }

    pub(crate) fn full(self) -> T {
        self.full_strip::<false>().0
    }

    pub(super) fn full_strip<const BASIS: bool>(self) -> (T, T) {
        if self.flat() || self.t.val() == 0. {
            return (self.atm * self.atm, T::zero());
        }
        let lo = T::from_f64(0.25_f64.ln());
        let hi = T::from_f64(2.5_f64.ln());
        // Entropy minus log weights differ by exp(y)−1. Integrate the
        // small difference directly, sharing the same quoted option.
        let emit = |y: T, p: T| [p, if BASIS { p * y.exp_m1() } else { T::zero() }];
        let [p, p_diff] = self.integrate_leg(T::zero(), -lo, false, 1., |y| self.smile(y).0, emit);
        let [c, c_diff] = self.integrate_leg(T::zero(), hi, true, 1., |y| self.smile(y).0, emit);
        let (left, right) = (self.tail(lo, false), self.tail(hi, true));
        let basis = if BASIS {
            // Call-put symmetry maps an entropy tail to the opposite log
            // tail at reciprocal moneyness, with the original wing vol.
            let gp = self.tail_with_vol(-lo, true, self.smile(lo).0);
            let gc = self.tail_with_vol(-hi, false, self.smile(hi).0);
            p_diff + c_diff + (gp - left) + (gc - right)
        } else {
            T::zero()
        };
        (p + c + left + right, basis)
    }

    // E[Y^p]−1 = p(p−1) ∫ K^(p−2) Q(K) dK, Y = S_T/F.
    // On a flat wing use the three truncated Gaussian moments at the
    // boundary. Scale before exponentiating for high power tilts.
    fn power_tail(self, y: T, (p, pm): (T, T), scale: T, call: bool) -> T {
        let s = self.smile(y).0 * self.t.sqrt();
        if s.val() == 0. {
            return T::zero();
        }
        let sign = if call { 1. } else { -1. };
        let d = -y / s - s * 0.5;
        let (q, base) = if p.val() < 0.5 {
            (p, d * sign)
        } else {
            (pm, (d + s) * sign)
        };
        let shift = q * s * sign;
        let z = base + shift;
        let level = p * y - scale;
        let exponent = p * pm * s * s * 0.5;
        let gap = level.exp() * Self::price(y, s, call) * sign;
        let difference = if q.val().abs() < 0.1 && exponent.val().abs() <= 0.5 {
            // At powers zero and one the hedge has zero cost. Keep p−1
            // separately so a very small gamma still moves the numerator.
            (q * y - scale).exp()
                * ((exponent - q * y).exp_m1() * z.norm_cdf()
                    + ql_math::normal_cdf_increment(base, shift))
        } else {
            let moment = if exponent.val() - scale.val() > 100. && z.val() < -4. {
                (level - d * d * 0.5).exp()
                    * (1. / std::f64::consts::TAU.sqrt())
                    * ql_math::normal_mills_ratio_ad(-z)
            } else {
                (exponent - scale).exp() * z.norm_cdf()
            };
            moment - (q * y - scale).exp() * base.norm_cdf()
        };
        (difference - q * gap) / self.t
    }

    // Log and simple variance rates, their difference, and annualized
    // E[Y^(gamma+1)] / E[Y^gamma] excess over one.
    pub(super) fn equity_rates(self, gamma: T) -> [T; 4] {
        use ql_math::ou_moments::{decay_moment2, decay_ratio};
        let t = self.t;
        let var = self.atm * self.atm;
        if self.flat() || t.val() == 0. {
            let w = var * t;
            return [
                var,
                var * decay_ratio(-w),
                -var * w * decay_moment2(-w),
                gamma * var * decay_ratio(-gamma * w),
            ];
        }
        let lo = T::from_f64(0.25_f64.ln());
        let hi = T::from_f64(2.5_f64.ln());
        let right = self.smile(hi).0 * t.sqrt();
        let powers = [(gamma, gamma - 1.), (gamma + 1., gamma)];
        let scales = powers.map(|(p, pm)| {
            let bound = (p * hi).max_val(p * pm * right * right * 0.5);
            if bound.val() > 500. { bound } else { T::zero() }
        });
        let side = |y: T, call| {
            let [log, simple, wedge, m0, m1] = self.integrate_leg(
                T::zero(),
                y.abs(),
                call,
                powers[1].0.val(),
                |z| self.smile(z).0,
                |x, price| {
                    let term = |i: usize| {
                        let (p, pm) = powers[i];
                        price * (p * x - scales[i]).exp() * p * pm * 0.5
                    };
                    [
                        price,
                        price * (x * 2.).exp(),
                        -price * (x * 2.).exp_m1(),
                        term(0),
                        term(1),
                    ]
                },
            );
            let log_tail = self.tail(y, call);
            let simple_tail = self.power_tail(y, (T::from_f64(2.), T::one()), T::zero(), call);
            [
                log + log_tail,
                simple + simple_tail,
                wedge + (log_tail - simple_tail),
                m0 + self.power_tail(y, powers[0], scales[0], call),
                m1 + self.power_tail(y, powers[1], scales[1], call),
            ]
        };
        let put = side(lo, false);
        let call = side(hi, true);
        let [log, simple, wedge, m0, m1] = std::array::from_fn(|i| put[i] + call[i]);
        let den = m0 * t + (-scales[0]).exp();
        let num = m1 * t + (-scales[1]).exp();
        let ratio = if !(den.val() > 0. && num.val() > 0.) {
            T::from_f64(f64::NAN)
        } else if scales.iter().all(|z| z.val() == 0.) {
            (m1 - m0) / den
        } else {
            let delta = if scales[0].val() > gamma.val() * hi.val() && gamma.val() > 1. {
                gamma * right * right
            } else {
                scales[1] - scales[0]
            };
            (log_ratio(num, den) + delta).exp_m1() / t
        };
        [log, simple, wedge, ratio]
    }

    // Probability at maturity from the strike derivative of the smile.
    pub(crate) fn terminal_probability(self, f: T, lo: T, hi: T) -> T {
        if hi.val() <= lo.val() {
            return T::zero();
        }
        if self.t.val() == 0. || (self.flat() && self.atm.val() == 0.) {
            return if lo.val() <= f.val() && f.val() <= hi.val() {
                T::one()
            } else {
                T::zero()
            };
        }
        let a = if lo.val() == 0. {
            T::from_f64(f64::NEG_INFINITY)
        } else {
            log_ratio(lo, f)
        };
        let b = if hi.val().is_infinite() {
            T::from_f64(f64::INFINITY)
        } else {
            log_ratio(hi, f)
        };
        let width = if a.val().is_finite() && b.val().is_finite() {
            log_ratio(hi, lo)
        } else {
            T::from_f64(f64::INFINITY)
        };
        let root = self.t.sqrt();
        let within_wing = [0.25_f64.ln(), 2.5_f64.ln()]
            .into_iter()
            .all(|y| y <= a.val() || y >= b.val());
        if within_wing && width.val() <= 0.01 * root.val() * self.smile(a).0.val() {
            return width
                * unit_mean(8, |u| {
                    let y = a + width * u;
                    let (sig, slope, curve) = self.smile(y);
                    let s = sig * root;
                    let g = volatility_density(y, sig, slope, curve, self.t);
                    g * (-y / s - s * 0.5).norm_pdf() / s
                });
        }
        let left_tail = b.val() < 0.;
        let sign = if left_tail { -1. } else { 1. };
        let digital = |y: T| {
            let (sig, slope, _) = self.smile(y);
            let s = sig * root;
            if s.val() == 0. || y.val().is_infinite() {
                return if y.val() * sign < 0. {
                    T::one()
                } else {
                    T::zero()
                };
            }
            let d2 = -y / s - s * 0.5;
            (d2 * sign).norm_cdf() - slope * root * d2.norm_pdf() * sign
        };
        ((digital(a) - digital(b)) * sign)
            .max_val(T::zero())
            .min_val(T::one())
    }
}

// Integrate a piecewise-linear OTM quote exactly against 1/K² on
// each cell. These weights are the changes in the log payoff slopes,
// with tangent extensions at the two cutoffs.
pub(super) fn linear_grid_variance<T: Real>(s: &DemeterfiDermanVarswapGridSpec<T>) -> (T, T) {
    use ql_math::ou_moments::decay_moment2;
    let atm = s.atm_volatility;
    let skew = -atm * s.linear_skew_slope;
    let t = s.maturity;
    let step = s.relative_strike_spacing;
    let one = T::one();
    let zero = T::zero();
    let strip = VarianceStrip {
        atm,
        skew,
        curvature: zero,
        t,
        flat_wings: true,
    };
    let vol = |gap: T| {
        (atm + skew * gap.max_val(T::from_f64(-0.75)).min_val(T::from_f64(1.5))).max_val(zero)
    };
    let whole = |edge: f64, call| {
        let y = T::from_f64(edge.ln());
        let [center] =
            strip.integrate_leg(zero, y.abs(), call, 0., |z| vol(z.exp_m1()), |_, p| [p]);
        center + strip.tail_with_vol(y, call, vol(T::from_f64(edge - 1.)))
    };
    let full = if strip.flat() {
        atm * atm
    } else {
        whole(0.25, false) + whole(2.5, true)
    };
    if !(s.forward_price.val() > 0.
        && step.val() > 0.
        && t.val() > 0.
        && s.lower_cutoff_moneyness.val() > 0.
        && s.lower_cutoff_moneyness.val() <= 1.
        && s.upper_cutoff_moneyness.val() >= 1.)
    {
        return (full, T::from_f64(f64::NAN));
    }
    let grid = |cutoff: T, call: bool| {
        let sign = if call { 1. } else { -1. };
        let width = (cutoff - one) * sign;
        let intervals = width.val() / step.val();
        if !intervals.is_finite() {
            return T::from_f64(f64::NAN);
        }
        let n = ((intervals * (1. - 8. * f64::EPSILON)).ceil() - 1.).max(0.);
        let quote = |k: T, gap: T| crate::black76_with_difference(one, k, -gap, vol(gap), t, call);
        let cell = |i: f64, end: T, h: T| {
            let gap = step * (sign * i);
            let start = one + gap;
            let z = if h.val() < 0.5 * start.val() {
                (h * sign / start).ln_1p()
            } else {
                log_ratio(end, start)
            };
            let p = quote(start, gap);
            let q = quote(end, gap + h * sign);
            z * (z / h) * (p * decay_moment2(-z) + q * decay_moment2(z))
        };
        let term = |i| cell(i, one + step * (sign * (i + 1.)), step);
        // Keep a flat-wing kink out of the smooth summation panels.
        let edge = ((if call { 1.5 } else { 0.75 }) / step.val())
            .floor()
            .min(n);
        let mut sum = super::sampling::uniform_sum(edge, term);
        if edge < n {
            sum += super::sampling::uniform_sum(n - edge, |i| term(i + edge));
        }
        let last = width - step * n;
        if last.val() > 0. {
            sum += cell(n, cutoff, last);
        }
        sum
    };
    (
        full,
        (grid(s.lower_cutoff_moneyness, false) + grid(s.upper_cutoff_moneyness, true)) * 2. / t,
    )
}

// Substitute w=sigma² T into (2.1). The two T*slope² terms cancel.
pub(super) fn volatility_density<T: Real>(y: T, sig: T, slope: T, curve: T, t: T) -> T {
    let u = if sig.val() == 0. && slope.val() == 0. {
        T::one()
    } else {
        T::one() - y * slope / sig
    };
    u * u + t * sig * (curve - t * sig * slope * slope * 0.25)
}

// n ∫_a^∞ x^(n−1) P(Z>x) dx = E[(Z^n−a^n) 1{Z>a}]
// for the signed, scaled log-forward return Z on a flat Black wing.
fn gaussian_moment_tail<T: Real>(side: f64, a: T, std: T, scale: f64) -> [T; 4] {
    if std.val() == 0. || a.val() / std.val() > 40. + 0.5 * std.val() {
        return [T::zero(); 4];
    }
    let d = -a / std - std * (0.5 * side);
    let prob = d.norm_cdf();
    let sigma = std / scale;
    let mu = sigma * std * (-0.5 * side);
    let boundary = sigma * d.norm_pdf();
    let mut lower = T::zero();
    let mut moment = prob;
    let mut power = T::one();
    std::array::from_fn(|i| {
        let next = mu * moment + sigma * sigma * lower * (i as f64) + boundary * power;
        lower = moment;
        moment = next;
        power *= a / scale;
        moment - prob * power
    })
}

// Integrate the BKM option kernels by parts once. The digital at y
// includes the smile slope, and the flat tails account for endpoint jumps.
pub(super) fn forward_moments<T: Real>(
    s: &BakshiKapadiaMadanMomentStripSpec<T>,
    carry: T,
) -> ([T; 4], f64) {
    let root = s.maturity_years_t.sqrt();
    let lo = T::from_f64(0.755_f64.ln()) - carry;
    let hi = T::from_f64(1.245_f64.ln()) - carry;
    let smile = |y: T| {
        let m = y + carry;
        let g = s.smile_curvature_gamma;
        let beta = s.smile_skew_slope_beta;
        let sigma = s.atm_implied_vol_sigma0 + m * (beta + g * m * 0.5);
        if sigma.val() <= 0. {
            (T::zero(), T::zero())
        } else {
            (root * sigma, root * (beta + g * m))
        }
    };
    let atm = smile(T::zero().max_val(lo).min_val(hi)).0.val();
    let left = smile(lo).0;
    let right = smile(hi).0;
    let scale = atm.max(left.val()).max(right.val());
    if scale == 0. {
        return ([T::zero(); 4], 1.);
    }
    let mut moments = [T::zero(); 4];
    for (side, start, end, near, far) in [(-1., -hi, -lo, right, left), (1., lo, hi, left, right)] {
        let order = if atm > 1.5 * far.val() || end.val() > 3. * atm {
            24
        } else {
            16
        };
        let gl = ql_math::quadrature::gauss_legendre(order);
        let zero = T::zero();
        let mut half = gaussian_moment_tail(side, end.max_val(zero), far, scale);
        if start.val() >= 0. {
            let all = gaussian_moment_tail(side, zero, near, scale);
            let tail = gaussian_moment_tail(side, start, near, scale);
            for i in 0..4 {
                half[i] += all[i] - tail[i];
            }
        }
        let mut a = start.max_val(zero);
        for b in [T::from_f64(atm * 3.), T::from_f64(atm * 9.), end] {
            let b = b.min_val(end);
            if b.val() <= a.val() {
                continue;
            }
            let dx = (b - a) * 0.5;
            for (&node, &weight) in gl.nodes().iter().zip(gl.weights()) {
                let x = a + dx * (1. + node);
                let (std, slope) = smile(x * side);
                if std.val() == 0. || x.val() / std.val() > 40. + 0.5 * std.val() {
                    continue;
                }
                let d = -x / std - std * (side * 0.5);
                let digital = d.norm_cdf() - slope * d.norm_pdf() * side;
                let mut term = (dx / scale) * digital * weight;
                for (i, h) in half.iter_mut().enumerate() {
                    *h += term * ((i + 1) as f64);
                    term *= x / scale;
                }
            }
            a = b;
            if a.val() == end.val() {
                break;
            }
        }
        for i in 0..4 {
            moments[i] += half[i] * if i % 2 == 0 { side } else { 1. };
        }
    }
    (moments, scale)
}
