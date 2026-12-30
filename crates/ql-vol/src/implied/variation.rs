//! Higher-order price and implied-volatility sensitivities at a solved width.
use super::WidthPartials;
use ql_ad::{Real, ScaledJetCoeff as Wide};

pub(crate) enum WidthLaw {
    Normal { z: f64 },
    Black { forward: Wide, d1: f64, d2: f64 },
}

// For nested AD, integrate the directional Hessian along the displacement
// from the primal. Each displacement has zero constant part. Through order n,
// the weighted integrand is a polynomial of degree at most n−1 in t.
fn integrate_hessian<T: Real>(curvature: impl Fn(f64) -> T) -> T {
    if T::derivative_order() == 3 {
        return curvature(1. / 3.) * 0.5;
    }
    let rule = ql_math::quadrature::gauss_legendre(T::derivative_order().div_ceil(2));
    let mut total = T::zero();
    for (t, w) in rule.unit_interval() {
        total += curvature(t) * ((1. - t) * w);
    }
    total
}

fn relative<T: Real>(v: T) -> T {
    T::sum_products(&[(Wide::from_f64(1.) / v.val(), [v - v.val()])])
}

fn probability<T: Real>(value: Wide, slope: Wide, z: f64, du: T, amount: T) -> T {
    if slope.is_zero() {
        return T::sum_products(&[(value, [amount])]);
    }
    let series = ql_math::scaled_math::normal_shift_weight(z, du);
    T::sum_products(&[
        (value, [amount, T::one(), T::one()]),
        (slope, [amount, du, series]),
    ])
}

// Dimensionless displacements at zero primal change. Normal cash has
// linear moneyness, represented by setting the lognormal width to zero.
struct Motion<T> {
    width: f64,
    d1: f64,
    d2: f64,
    g: T,
    b: T,
    h: T,
}

impl<T: Real> Motion<T> {
    fn at(&self, t: f64) -> (T, T, T) {
        let ratio = self.h * t + 1.;
        let u = self.g * t / (self.b * t + 1.);
        let log = if self.width < f64::MIN_POSITIVE {
            u
        } else {
            (u * self.width).ln_1p() / self.width
        };
        let mid = 0.5 * (self.d1 + self.d2);
        let du = (log - self.h * (t * mid)) / ratio;
        let half = self.h * (self.width * t * 0.5);
        let d = du + half;
        (d, du - half, (-d * (d * 0.5 + self.d1)).exp())
    }

    fn curvature(&self, t: f64) -> T {
        let ratio = self.h * t + 1.;
        let kt = self.b * t + 1.;
        let ft = kt + self.g * (self.width * t);
        let (dx, dy, density) = self.at(t);
        let cash = self.g / (ft * kt);
        let ds = self.h * self.width;
        let mid = (dx + dy + (self.d1 + self.d2)) * 0.5;
        let slope = cash - mid * self.h;
        // Complete the square in log moneyness. The final term accounts
        // for the dependence of vega on the common cash scale.
        ft * density
            * (slope * slope / ratio + ds * (cash - ratio * ds * 0.25) + self.b * 2. * self.h / kt)
    }
}

impl WidthPartials {
    fn motion<T: Real>(&self, [x, k, v, time, _]: [T; 5]) -> Motion<T> {
        let s = Wide::from_f64(v.val()) * time.val().sqrt();
        let (forward, width, d1, d2, b) = match self.law {
            WidthLaw::Normal { z } => (Wide::from_f64(1.), 0., z, z, T::zero()),
            WidthLaw::Black { forward, d1, d2 } => (forward, s.to_f64(), d1, d2, relative(k)),
        };
        let inv = Wide::from_f64(1.) / forward / s;
        // Also valid when x is an independently supplied forward minus strike.
        let g = T::sum_products(&[(inv, [x - x.val()]), (-self.ratio * inv, [k - k.val()])]);
        let h = (relative(v) + 1.) * (relative(time) + 1.).sqrt() - 1.;
        Motion {
            width,
            d1,
            d2,
            g,
            b,
            h,
        }
    }

    // When a premium is supplied, return the centered residual in volatility
    // units. Keep the density in the common scale through the final contraction.
    pub(crate) fn nested<T: Real>(
        &self,
        [x, k, v, time, df]: [T; 5],
        multiplier: T,
        premium: Option<T>,
    ) -> T {
        let one = T::one();
        let dx = x - x.val();
        let dk = k - k.val();
        let root = time.val().sqrt();
        let s = Wide::from_f64(v.val()) * root;
        let shape = if self.vega.is_zero() {
            T::zero()
        } else {
            let path = self.motion([x, k, v, time, df]);
            path.h + integrate_hessian(|t| path.curvature(t))
        };
        let norm = if premium.is_some() {
            Wide::from_f64(1.) / self.vega / df.val() / root
        } else {
            Wide::from_f64(1.)
        };
        let mut terms = [
            (norm * self.price, [df, multiplier, one]),
            (norm * self.delta[0], [df, multiplier, dx]),
            (norm * self.delta[1], [df, multiplier, dk]),
            (norm * self.vega * s, [df, multiplier, shape]),
            (Wide::ZERO, [one; 3]),
        ];
        if let Some(p) = premium {
            terms[0] = (norm * p.val() / df.val(), [df - df.val(), one, one]);
            terms[4] = (-norm, [p - p.val(), one, one]);
        }
        T::sum_products(&terms)
    }

    pub(crate) fn nested_digital<T: Real>(&self, args: [T; 5], value: Wide, slope: Wide) -> T {
        let path = self.motion(args);
        probability(value, slope, path.d2, path.at(1.).1, args[4])
    }

    pub(crate) fn normal_flux<T: Real>(&self, args: [T; 5]) -> T {
        if self.vega.is_zero() {
            return T::zero();
        }
        let path = self.motion(args);
        let width = Wide::from_f64(args[2].val()) * args[3].val().sqrt();
        T::sum_products(&[(self.vega * width, [path.h + 1., path.at(1.).2])])
    }

    pub(crate) fn nested_delta<T: Real>(&self, args: [T; 5]) -> T {
        let path = self.motion(args);
        let level = match self.law {
            WidthLaw::Normal { .. } => Wide::from_f64(1.),
            WidthLaw::Black { forward, .. } => forward,
        };
        probability(
            self.delta[0],
            self.vega / level,
            path.d1,
            path.at(1.).0,
            args[4],
        )
    }

    pub(crate) fn nested_greeks<T: Real>(&self, args: [T; 5]) -> [T; 6] {
        let [f, _, vol, time, df] = args;
        let w = Wide::from_f64;
        let (level, a) = match self.law {
            WidthLaw::Normal { .. } => (w(1.), T::one()),
            WidthLaw::Black { forward, .. } => (forward, relative(f) + 1.),
        };
        if self.vega.is_zero() {
            let mut out = [T::zero(); 6];
            out[0] = T::sum_products(&[(self.delta[0], [df])]);
            return out;
        }
        let root = w(time.val().sqrt());
        let v = vol.val();
        let phi = self.vega / level;
        let path = self.motion(args);
        let (dx, dy, density) = path.at(1.);
        let delta = probability(self.delta[0], phi, path.d1, dx, df);
        let vr = relative(vol) + 1.;
        let tr = (relative(time) + 1.).sqrt();
        let x = dx + path.d1;
        let y = dy + path.d2;
        let risk = |scale, move_| T::sum_products(&[(scale, [df, density, move_])]);
        [
            delta,
            risk(phi / level / root / v, T::one() / (a * vr * tr)),
            risk(self.vega * root, a * tr),
            risk(-self.vega * v * 0.5 / root, a * vr / tr),
            risk(-phi / v, y / vr),
            risk(self.vega * root / v, a * tr * x * y / vr),
        ]
    }
}
