use crate::black::{VolError, intrinsic_delta, quoted_time_value};
use crate::implied::{Distribution, Otm, WidthLaw, WidthPartials, fixed_atm_inverse};
use ql_ad::{Dual, Jet2Term, Real, ScaledJetCoeff as Wide, TapeScope};
const FRAC_1_SQRT_2PI: f64 = 0.3989422804014327;

#[derive(PartialEq)]
enum Region {
    Intrinsic,
    Central,
    Scaled,
}

#[inline]
fn region([f, k, v, t, df]: [f64; 5]) -> Region {
    if t <= 0. || v <= 0. {
        return Region::Intrinsic;
    }
    let gap = (f - k).abs();
    let s = v * t.sqrt();
    // Leave exponent headroom for two derivatives of the explicit Greeks.
    if gap > 1e40
        || (gap != 0. && gap < 1e-80 * s)
        || [v, t, df.abs()]
            .into_iter()
            .any(|x| !(1e-40..=1e40).contains(&x))
    {
        if [f, k, v, t, df].into_iter().all(f64::is_finite) {
            Region::Scaled
        } else {
            Region::Central
        }
    } else if gap >= 80. * s {
        // Under the bounds above even two maximum finite derivative seeds
        // cannot recover a nonzero Gaussian correction of order exp(−3200).
        Region::Intrinsic
    } else if gap >= 8. * s {
        Region::Scaled
    } else {
        Region::Central
    }
}

pub(crate) enum AtmRisk {
    Price,
    Vega,
    Rho,
}

// At zero volatility and fixed ATM, both models have a linear right limit
// D σ √T φ(0), with an extra F in Black. Its vega also has a Black-only
// exp(−σ²T/8) factor. Expand in T locally so even T^(−3/2) stays scaled.
pub(crate) fn fixed_atm<T: Real>(
    level: Option<(T, Wide)>,
    vol: T,
    expiry: T,
    discount: T,
    risk: AtmRisk,
) -> T {
    let one = T::one();
    let (f, scale) = level.unwrap_or((one, Wide::from_f64(1.)));
    let t = expiry.val();
    if T::derivative_order() > 2 {
        let root = expiry.sqrt();
        let s = vol * root;
        let width = if level.is_some() {
            (s * (0.5 * std::f64::consts::FRAC_1_SQRT_2)).erf()
        } else {
            s * FRAC_1_SQRT_2PI
        };
        let factor = match risk {
            AtmRisk::Price => width,
            AtmRisk::Vega => {
                if level.is_some() {
                    (s * 0.5).norm_pdf() * root
                } else {
                    root * FRAC_1_SQRT_2PI
                }
            }
            AtmRisk::Rho => -expiry * width,
        };
        return T::sum_products(&[(scale, [f, discount, factor])]);
    }
    let c = scale * t.sqrt() * FRAC_1_SQRT_2PI;
    let (factor, multiplier, count) = match risk {
        AtmRisk::Price => (vol, one, 2),
        AtmRisk::Vega => (one, one, if level.is_some() { 4 } else { 3 }),
        AtmRisk::Rho => (vol, -expiry, 2),
    };
    if ![f, vol, expiry, discount]
        .iter()
        .any(Real::has_nonzero_derivative_lanes)
    {
        return T::from_f64(
            (c * f.val() * discount.val() * factor.val() * multiplier.val()).to_f64(),
        );
    }
    // Keep a common coefficient across the time expansion so opposite
    // discount and time sensitivities can cancel exactly.
    let b = c / t / t;
    let base = T::from_f64(t);
    let dt = expiry - t;
    let terms = [
        (b, [f, discount, factor, multiplier, base, base]),
        (b * 0.5, [f, discount, factor, multiplier, base, dt]),
        (b * -0.125, [f, discount, one, one, dt, dt]),
        (c * -0.125 * t, [f, discount, one, one, vol, vol]),
    ];
    T::sum_products(&terms[..count])
}

pub(crate) fn intrinsic_rho<T: Real>(
    forward: T,
    strike: T,
    expiry: T,
    discount: T,
    call: bool,
    price: T,
) -> T {
    let (a, b) = if call {
        (forward, strike)
    } else {
        (strike, forward)
    };
    if a.val() > b.val()
        && (!price.val().is_normal() || !(1e-40..=1e40).contains(&expiry.val().abs()))
        && [a, b, expiry, discount].iter().all(|x| x.val().is_finite())
    {
        T::sum_products(&[
            (Wide::from_f64(-1.), [expiry, discount, a]),
            (Wide::from_f64(1.), [expiry, discount, b]),
        ])
    } else {
        -expiry * price
    }
}

// Keep the width and density scaled until after discounting and differentiation.
struct ScaledNormal<T> {
    inputs: [T; 5],
    width: Wide,
    z: Wide,
    pdf: Wide,
    delta: Wide,
    payoff: Wide,
}

impl<T: Real> ScaledNormal<T> {
    fn new(inputs: [T; 5], call: bool) -> Self {
        let [f, k, v, t, _] = inputs.map(Real::val);
        let w = Wide::from_f64;
        let width = w(v) * t.sqrt();
        let z = (w(f) - w(k)) / width;
        let x = z.to_f64().abs();
        let pdf = Wide::from_log_product(FRAC_1_SQRT_2PI, -0.5 * x * x);
        let (tail, time) = if x < 4. {
            let tail = w((-x).norm_cdf());
            (tail, pdf - tail * x)
        } else {
            // Φ(−x) = φ(x) M(x), and the unit OTM value is −φ(x) M′(x).
            let m = ql_math::normal_mills_ratio_ad(Dual::<1>::variable(x, 0));
            (pdf * m.val, pdf * -m.d[0])
        };
        let sign = if call { 1. } else { -1. };
        let (payoff, delta) = if (call && f > k) || (!call && k > f) {
            (time + z * sign, (w(1.) - tail) * sign)
        } else {
            (time, tail * sign)
        };
        Self {
            inputs,
            width,
            z,
            pdf,
            delta,
            payoff,
        }
    }

    // Each result is D · scale · f(z), with scale proportional to s^a t^q,
    // s = σ√t and z = (F−K)/s. B = a f − z f′ is the width derivative
    // in units of scale/s. For the payoff B = φ even when f and z f′ coincide.
    fn lift(&self, scale: Wide, a: f64, q: f64, [f, g, h]: [Wide; 3], b: Wide) -> T {
        let [_, _, vol, t, df] = self.inputs.map(Real::val);
        let s = self.width;
        let z = self.z;
        let undiscounted = scale * f;
        let value = (undiscounted * df).to_f64();
        if !self.inputs.iter().any(Real::has_nonzero_derivative_lanes) {
            return T::from_f64(value);
        }
        let dx = scale * g / s;
        let dv = scale * b / vol;
        let dt = scale * (b * 0.5 + f * q) / t;
        let mut term = Jet2Term::zero();
        term.grad = [dx * df, -dx * df, dv * df, dt * df, undiscounted];
        if T::needs_second_order() {
            let bp = g * (a - 1.) - z * h;
            let m = scale * df;
            let xx = m * h / s / s;
            let xv = m * bp / s / vol;
            let xt = m * (bp * 0.5 + g * q) / s / t;
            let vv = m * (b * (a - 1.) - z * bp) / vol / vol;
            let vt = m * (b * (a * 0.5 + q) - z * bp * 0.5) / vol / t;
            let tt = m * ((b * (a + 4. * q - 2.) - z * bp) * 0.25 + f * (q * (q - 1.))) / t / t;
            term.hess = [
                [xx, -xx, xv, xt, dx],
                [-xx, xx, -xv, -xt, -dx],
                [xv, -xv, vv, vt, dv],
                [xt, -xt, vt, tt, dt],
                [dx, -dx, dv, dt, Wide::ZERO],
            ];
        }
        T::lift_jet2(&self.inputs, value, &term)
    }

    fn partials(&self) -> WidthPartials {
        let gamma = self.pdf / self.width;
        let vanna = -gamma * self.z;
        WidthPartials {
            law: WidthLaw::Normal { z: self.z.to_f64() },
            price: self.payoff * self.width,
            delta: [self.delta, -self.delta],
            vega: self.pdf,
            gamma,
            ratio: Wide::from_f64(1.),
            vanna: [vanna, -vanna],
            volga: -vanna * self.z,
        }
    }

    fn price(&self) -> T {
        if T::derivative_order() > 2 {
            return self.partials().nested(self.inputs, T::one(), None);
        }
        self.lift(
            self.width,
            1.,
            0.,
            [self.payoff, self.delta, self.pdf],
            self.pdf,
        )
    }

    fn delta(&self) -> T {
        if T::derivative_order() > 2 {
            return self.partials().nested_delta(self.inputs);
        }
        let p1 = -self.z * self.pdf;
        self.lift(Wide::from_f64(1.), 0., 0., [self.delta, self.pdf, p1], p1)
    }

    fn greeks(&self) -> (T, T, T, T, T, T, T, T) {
        if T::derivative_order() > 2 {
            let point = self.partials();
            let [delta, gamma, vega, theta, vanna, volga] = point.nested_greeks(self.inputs);
            let rho = point.nested(self.inputs, -self.inputs[3], None);
            return (self.price(), delta, gamma, vega, theta, rho, vanna, volga);
        }
        let w = Wide::from_f64;
        let [_, _, vol, t, _] = self.inputs.map(Real::val);
        let (z, p) = (self.z, self.pdf);
        let one = w(1.);
        let root = w(t.sqrt());
        let z2 = z * z;
        let p1 = -z * p;
        let p2 = (z2 - one) * p;
        let lift =
            |scale, a, q, [f, g, h]: [Wide; 3]| self.lift(scale, a, q, [f, g, h], f * a - z * g);
        let delta = self.delta();
        let gamma = lift(one / self.width, -1., 0., [p, p1, p2]);
        let vega = lift(root, 0., 0.5, [p, p1, p2]);
        let theta = lift(self.width * -0.5 / t, 1., -1., [p, p1, p2]);
        let rho = self.lift(-self.width * t, 1., 1., [self.payoff, self.delta, p], p);
        let vanna = lift(one / vol, -1., 0.5, [p1, p2, p1 * (z2 - w(3.))]);
        let volga = lift(
            root / vol,
            -1.,
            1.,
            [z2 * p, p1 * (z2 - w(2.)), p * (z2 * (z2 - w(5.)) + w(2.))],
        );
        (self.price(), delta, gamma, vega, theta, rho, vanna, volga)
    }
}

// Positive-width normal option, exercise probability and first moment.
// The signed gap can retain more information than the rounded mean and strike.
pub(crate) fn normal_moments<T: Real>(
    mean: T,
    strike: T,
    gap: T,
    vol: T,
    expiry: f64,
    call: bool,
) -> [T; 3] {
    let sign = if call { 1. } else { -1. };
    let inputs = [gap, T::zero(), vol, T::from_f64(expiry), T::one()];
    if region(inputs.map(Real::val)) == Region::Central {
        let width = vol * expiry.sqrt();
        let z = gap / width * sign;
        let prob = z.norm_cdf();
        let flux = width * z.norm_pdf() * sign;
        let price = (gap * prob + flux) * sign;
        return [price, prob, mean.mul_add(prob, flux)];
    }
    let mut point = ScaledNormal::new(inputs, call);
    let price = point.price();
    let prob = point.delta() * sign;
    // Choose the identity with like-signed terms when possible. A tail
    // probability may round to zero before multiplication by the cash.
    let asset = if strike.val() * sign >= 0. {
        point.inputs[4] = strike;
        (price + point.delta()) * sign
    } else {
        let (p, z) = (point.pdf, point.z);
        let z2 = z * z;
        let flux = if T::derivative_order() > 2 {
            point.partials().normal_flux(point.inputs)
        } else {
            point.lift(
                point.width,
                1.,
                0.,
                [p, -z * p, (z2 - Wide::from_f64(1.)) * p],
                p + z2 * p,
            )
        };
        point.inputs[4] = mean;
        (point.delta() + flux) * sign
    };
    [price, prob, asset]
}

pub fn bachelier_price<T: Real>(
    forward: T,
    strike: T,
    normal_vol: T,
    expiry: T,
    discount: T,
    is_call: bool,
) -> T {
    if forward.val().is_nan()
        || strike.val().is_nan()
        || normal_vol.val().is_nan()
        || expiry.val().is_nan()
        || discount.val().is_nan()
    {
        return T::from_f64(f64::NAN);
    }
    let inputs = [forward, strike, normal_vol, expiry, discount];
    let region = region(inputs.map(Real::val));
    if region == Region::Intrinsic {
        // Fixed-ATM right volatility derivative, not a joint F/K/vol Hessian.
        if expiry.val() > 0.0 && normal_vol.val() == 0.0 && forward.val() == strike.val() {
            return fixed_atm(None, normal_vol, expiry, discount, AtmRisk::Price);
        }
        let (a, b) = if is_call {
            (forward, strike)
        } else {
            (strike, forward)
        };
        if a.val().is_finite() && b.val().is_finite() && a.val() - b.val() == f64::INFINITY {
            return T::sum_products(&[
                (Wide::from_f64(1.), [discount, a]),
                (Wide::from_f64(-1.), [discount, b]),
            ]);
        }
        return discount * (a - b).max_val(T::zero());
    }
    if region == Region::Scaled {
        return ScaledNormal::new(inputs, is_call).price();
    }
    let s = normal_vol * expiry.sqrt();
    let d = (forward - strike) / s;
    let p = if is_call {
        (forward - strike) * d.norm_cdf() + s * d.norm_pdf()
    } else {
        (strike - forward) * (-d).norm_cdf() + s * d.norm_pdf()
    };
    discount * p
}
pub(crate) fn normal_partials(f: f64, k: f64, v: f64, t: f64, call: bool) -> WidthPartials {
    let point = ScaledNormal::new([f, k, v, t, 1.], call);
    point.partials()
}

pub fn implied_normal_vol<T: Real>(
    forward: T,
    strike: T,
    expiry: T,
    undiscounted_price: T,
    is_call: bool,
) -> Result<T, VolError> {
    TapeScope::rollback_on_err(|| {
        if ![forward, strike, expiry, undiscounted_price]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(VolError::InvalidInput);
        }
        if expiry.val() < 0. || undiscounted_price.val() < 0. {
            return Err(VolError::SolverFailed);
        }
        let gap = forward - strike;
        let (premium, call) =
            quoted_time_value(forward, strike, T::one(), undiscounted_price, is_call);
        if premium.val() == 0. {
            return if expiry.val() > 0. && gap.val() == 0. {
                fixed_atm_inverse(None, expiry, premium)
            } else {
                Ok(T::zero())
            };
        }
        Otm {
            law: Distribution::Normal,
            forward,
            strike,
            expiry,
            discount: T::one(),
            premium,
            call,
        }
        .implied_vol(0)
    })
}

pub(crate) fn lift_bachelier_otm_vol<T: Real>(
    forward: T,
    strike: T,
    expiry: T,
    premium: T,
    call: bool,
    newton_polish_steps: usize,
) -> Result<T, VolError> {
    TapeScope::rollback_on_err(|| {
        Otm {
            law: Distribution::Normal,
            forward,
            strike,
            expiry,
            discount: T::one(),
            premium,
            call,
        }
        .implied_vol(newton_polish_steps)
    })
}
/// At positive-time deterministic ATM, delta/gamma are undefined; vega
/// retains the fixed-ATM right-volatility derivative.
pub fn bachelier_greeks<T: Real>(
    forward: T,
    strike: T,
    vol: T,
    expiry: T,
    discount: T,
    is_call: bool,
) -> (T, T, T, T, T, T, T, T) {
    let inputs = [forward, strike, vol, expiry, discount];
    let region = region(inputs.map(Real::val));
    if region == Region::Intrinsic {
        let price = bachelier_price(forward, strike, vol, expiry, discount, is_call);
        let atm_kink = expiry.val() > 0.0 && vol.val() == 0.0 && forward.val() == strike.val();
        let zero = T::zero();
        if atm_kink {
            let risk = |kind| fixed_atm(None, vol, expiry, discount, kind);
            let nan = T::from_f64(f64::NAN);
            return (
                price,
                nan,
                nan,
                risk(AtmRisk::Vega),
                zero,
                risk(AtmRisk::Rho),
                zero,
                zero,
            );
        }
        let delta = discount * intrinsic_delta(forward.val(), strike.val(), is_call);
        let rho = intrinsic_rho(forward, strike, expiry, discount, is_call, price);
        return (price, delta, zero, zero, zero, rho, zero, zero);
    }
    if region == Region::Scaled {
        return ScaledNormal::new(inputs, is_call).greeks();
    }
    let sqrt_t = expiry.sqrt();
    let s = vol * sqrt_t;
    let d = (forward - strike) / s;
    let pdf = d.norm_pdf();
    let (undiscounted, delta) = if is_call {
        let cdf = d.norm_cdf();
        ((forward - strike) * cdf + s * pdf, discount * cdf)
    } else {
        let cdf = (-d).norm_cdf();
        ((strike - forward) * cdf + s * pdf, -discount * cdf)
    };
    let price = discount * undiscounted;
    let gamma = discount * pdf / s;
    let vega = discount * sqrt_t * pdf;
    let theta = discount * (-T::from_f64(0.5) * vol / sqrt_t) * pdf;
    let rho = -expiry * price;
    let vanna = -discount * d * pdf / vol;
    let volga = discount * sqrt_t * pdf * d * d / vol;
    (price, delta, gamma, vega, theta, rho, vanna, volga)
}
