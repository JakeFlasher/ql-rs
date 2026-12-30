//! Gatheral–Jacquier raw SVI, equations (2.1) and (3.1).

use super::{SviSmile, VolError, durrleman_terms};
use ql_ad::{Jet2Term, Real, ScaledJetCoeff as Wide};
use ql_math::scaled_math::{hypot, log_ratio, scaled_exp, scaled_sqrt};
use volsurf::SmileSection;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AdSviSmile<T: Real> {
    pub forward: T,
    pub expiry: T,
    pub a: T,
    pub b: T,
    pub rho: T,
    pub m: T,
    pub sigma: T,
}
impl<T: Real> AdSviSmile<T> {
    pub fn try_new(
        forward: T,
        expiry: T,
        a: T,
        b: T,
        rho: T,
        m: T,
        sigma: T,
    ) -> Result<Self, VolError> {
        if !forward.all_lanes_finite()
            || !expiry.all_lanes_finite()
            || !a.all_lanes_finite()
            || !b.all_lanes_finite()
            || !rho.all_lanes_finite()
            || !m.all_lanes_finite()
            || !sigma.all_lanes_finite()
            || forward.val() <= 0.0
            || expiry.val() <= 0.0
            || b.val() < 0.0
            || sigma.val() <= 0.0
            || rho.val().abs() >= 1.0
            || (a.val() < 0. && minimum(a.val(), b.val(), rho.val(), sigma.val()).hi < 0.)
        {
            return Err(VolError::InvalidInput);
        }
        Ok(Self {
            forward,
            expiry,
            a,
            b,
            rho,
            m,
            sigma,
        })
    }
    pub fn new(forward: T, expiry: T, a: T, b: T, rho: T, m: T, sigma: T) -> Self {
        Self::try_new(forward, expiry, a, b, rho, m, sigma).expect("valid SVI parameters")
    }
    pub fn from_svi(s: &SviSmile) -> Self {
        Self::new(
            T::from_f64(s.forward()),
            T::from_f64(s.expiry()),
            T::from_f64(s.a()),
            T::from_f64(s.b()),
            T::from_f64(s.rho()),
            T::from_f64(s.m()),
            T::from_f64(s.sigma()),
        )
    }
    pub fn total_variance(&self, strike: T) -> T {
        let k = log_ratio(strike, self.forward);
        let shape = Shape::new(k, self.m, self.sigma);
        shape.evaluate::<false>(k, self.a, self.b, self.rho).0
    }
    pub fn vol(&self, strike: T) -> T {
        let w = self.total_variance(strike);
        if (w.val() / self.expiry.val()).is_normal() {
            (w / self.expiry).sqrt()
        } else {
            w.sqrt() / self.expiry.sqrt()
        }
    }
    pub fn eval(&self, strike: T) -> T {
        self.vol(strike)
    }
    pub fn variance(&self, strike: T) -> T {
        self.total_variance(strike)
    }
}

// The minimum can be the residual between two much larger terms.
fn minimum(a: f64, b: f64, rho: f64, sigma: f64) -> Wide {
    let c = Wide::from_f64;
    c(a) + c(b) * sigma * scaled_sqrt(c(1.) - c(rho) * rho)
}

#[derive(Clone, Copy, Debug)]
struct Shape<T> {
    d: T,
    sigma: T,
    q: T,
}

impl<T: Real> Shape<T> {
    fn new(k: T, m: T, sigma: T) -> Self {
        let d = k - m;
        Self {
            d,
            sigma,
            q: hypot(d, sigma),
        }
    }

    fn height(self, rho: T) -> T {
        if rho.val() * self.d.val() < -0.75 * self.q.val() {
            let a = self.d.abs();
            // q − |d| = σ² / (q + |d|).
            a * (T::one() - rho.abs()) + self.sigma * (self.sigma / (self.q + a))
        } else {
            rho * self.d + self.q
        }
    }

    fn slope(self, rho: T) -> T {
        if rho.val() * self.d.val() < -0.75 * self.q.val() {
            let gap = (self.sigma / self.q) * (self.sigma / (self.q + self.d.abs()));
            (T::one() - rho.abs() - gap) * self.d.val().signum()
        } else {
            rho + self.d / self.q
        }
    }

    fn evaluate<const ALL: bool>(self, k: T, a: T, b: T, rho: T) -> (T, T, T, Option<(T, T)>) {
        let q = self.q.val();
        let x = self.d.val() / q;
        let y = self.sigma.val() / q;
        // Outside a well-scaled slice, differentiating the radical can
        // subtract nearly equal terms or lose the entire curvature.
        if !T::has_nested_derivatives()
            && self.sigma.val() > 0.
            && self.d.val().is_finite()
            && (!(1e-35..=1e35).contains(&q)
                || y < 0.002
                || (x != 0. && x.abs() < 0.002)
                || (x * rho.val() < 0. && (rho.val() + x).abs() < 0.002)
                || (a.val() < 0.
                    && (a.val() + b.val() * q * (1. + rho.val() * x)).abs()
                        < 0.002 * a.val().abs()))
        {
            return self.analytic::<ALL>(k, a, b, rho);
        }
        let w = a + b * self.height(rho);
        if !ALL {
            return (w, T::zero(), T::zero(), None);
        }
        let r = self.sigma / self.q;
        (w, b * self.slope(rho), b * r * r / self.q, None)
    }

    // Differentiate the height, slope and curvature together. The
    // derivatives of q = hypot(d, sigma) through order four only use
    // bounded direction cosines u and v, and inverse powers of q.
    #[cold]
    fn analytic<const ALL: bool>(self, k: T, a: T, b: T, rho: T) -> (T, T, T, Option<(T, T)>) {
        let inputs = [self.d, self.sigma, b, rho, a];
        let [d, s, b, rho, a] = inputs.map(|v| Wide::from_f64(v.val()));
        let z = Wide::ZERO;
        let one = Wide::from_f64(1.);
        let q = scaled_sqrt(d * d + s * s);
        let (u, v) = (d / q, s / q);
        let (u2, v2) = (u * u, v * v);
        let h = q + rho * d;
        let slope = rho + u;
        let dd = v2 / q;
        let ds = -u * v / q;
        let ss = u2 / q;
        // Each row is a component of a + b h, with its derivatives in
        // d and sigma. The rho coefficients are d, 1, 0 respectively.
        let local =
            |f: Wide, [dx, dy]: [Wide; 2], [xx, xy, yy]: [Wide; 3], [dr, xr, da]: [Wide; 3]| {
                Jet2Term {
                    grad: [b * dx, b * dy, f, b * dr, da],
                    hess: [
                        [b * xx, b * xy, dx, b * xr, z],
                        [b * xy, b * yy, dy, z, z],
                        [dx, dy, z, dr, z],
                        [b * xr, z, dr, z, z],
                        [z; 5],
                    ],
                }
            };
        let dw = local(h, [slope, v], [dd, ds, ss], [d, one, one]);
        let w0 = a + b * h;
        let w = T::lift_jet2(&inputs, w0.to_f64(), &dw);
        if !ALL {
            return (w, T::zero(), T::zero(), None);
        }
        let ddd = dd * u * (-3.) / q;
        let dds = v * (u2 * 3. - one) / q / q;
        let dss = u * (v2 * 3. - one) / q / q;
        let dwp = local(slope, [dd, ds], [ddd, dds, dss], [one, z, z]);
        let dddd = dd * (u2 * 15. - one * 3.) / q / q;
        let ddds = ds * (u2 * 15. - one * 9.) / q / q;
        let ddss = (one * 2. - u2 * v2 * 15.) / q / q / q;
        let dwpp = local(dd, [ddd, dds], [dddd, ddds, ddss], [z; 3]);
        let wp0 = b * slope;
        let wp = T::lift_jet2(&inputs, wp0.to_f64(), &dwp);
        let wpp = T::lift_jet2(&inputs, (b * dd).to_f64(), &dwpp);
        let scaled = if w0.hi > 0. && super::needs_scaled_durrleman(k.val(), w.val(), wp.val()) {
            let outer = super::durrleman_jets([Wide::from_f64(k.val()), w0, wp0, b * dd]);
            let (uv, uj) = outer[0];
            let u = T::lift_jet2(&[k, w, wp, wpp], uv.to_f64(), &uj);
            let (gv, gj) = outer[1];
            let g = lift_density(k, inputs, gv, gj, [dw, dwp, dwpp]);
            Some((u, g))
        } else {
            None
        };
        (w, wp, wpp, scaled)
    }

    fn sensitivities(self, b: T, rho: T) -> [T; 5] {
        [
            T::one(),
            self.height(rho),
            b * self.d,
            -b * self.slope(rho),
            b * (self.sigma / self.q),
        ]
    }
}

// Differentiate g(k,w,w',w'') before rounding its intermediate
// sensitivities. In particular k multiplies the derivative of w'.
fn lift_density<T: Real>(
    k: T,
    inputs: [T; 5],
    g: Wide,
    outer: Jet2Term<4>,
    inner: [Jet2Term<5>; 3],
) -> T {
    let [d, s, b, r, a] = inputs;
    let args = [k, d, s, b, r, a];
    if !args.iter().any(Real::has_nonzero_derivative_lanes) {
        return T::from_f64(g.to_f64());
    }
    let mut term = Jet2Term::<6>::zero();
    term.grad[0] = outer.grad[0];
    term.hess[0][0] = outer.hess[0][0];
    for (i, t) in inner.iter().enumerate() {
        for j in 0..5 {
            let dx = t.grad[j];
            term.grad[j + 1] = term.grad[j + 1] + outer.grad[i + 1] * dx;
            term.hess[0][j + 1] = term.hess[0][j + 1] + outer.hess[0][i + 1] * dx;
            term.hess[j + 1][0] = term.hess[0][j + 1];
            for l in 0..=j {
                let mut value = term.hess[j + 1][l + 1] + t.hess[j][l] * outer.grad[i + 1];
                for (p, u) in inner.iter().enumerate() {
                    value = value + dx * u.grad[l] * outer.hess[i + 1][p + 1];
                }
                term.hess[j + 1][l + 1] = value;
                term.hess[l + 1][j + 1] = value;
            }
        }
    }
    T::lift_jet2(&args, g.to_f64(), &term)
}

/// Derivatives of total variance with respect to a, b, ρ, m and σ.
pub fn svi_quote_sensitivities<T: Real>(smile: &AdSviSmile<T>, strike: T) -> [T; 5] {
    Shape::new(log_ratio(strike, smile.forward), smile.m, smile.sigma)
        .sensitivities(smile.b, smile.rho)
}

/// Total variance and log-moneyness derivatives of a raw SVI slice.
#[derive(Clone, Copy, Debug)]
pub struct SviDurrlemanTerms<T> {
    /// Gatheral–Jacquier density factor.
    pub g: T,
    pub w: T,
    pub wp: T,
    pub wpp: T,
    k: T,
    shape: Shape<T>,
    u: T,
}

impl<T: Real> SviDurrlemanTerms<T> {
    pub(crate) fn density(&self, strike: T) -> T {
        let root = self.w.sqrt();
        let dm = -self.k / root - root * 0.5;
        if dm.val().abs() > 34. && strike.val() > 0. && root.val() > 0. {
            if dm.val().abs() > 128. {
                return T::zero();
            }
            // The strike and width can restore a density whose normal
            // factor alone underflows. Normalize before multiplying.
            let z = Wide::from_f64(dm.val());
            let p = scaled_exp(z * z * (-0.5)) / std::f64::consts::TAU.sqrt();
            let scale = p / root.val() / strike.val();
            let slope = ((dm - dm.val()) * (dm + dm.val()) * (-0.5)).exp();
            let units = (root / root.val()) * (strike / strike.val());
            return T::sum_products(&[(scale, [self.g, slope / units])]);
        }
        (self.g * dm.norm_pdf() / root) / strike
    }
}

fn svi_durrleman_terms<T: Real>(smile: &AdSviSmile<T>, strike: T) -> SviDurrlemanTerms<T> {
    svi_terms_at_log_moneyness(smile, log_ratio(strike, smile.forward))
}

fn svi_terms_at_log_moneyness<T: Real>(smile: &AdSviSmile<T>, k: T) -> SviDurrlemanTerms<T> {
    raw_svi_terms(k, smile.a, smile.b, smile.rho, smile.m, smile.sigma)
}

/// Evaluate at `k = ln(K/F)`. The density factor requires positive total
/// variance. The caller supplies raw SVI parameters with `sigma > 0`.
pub fn raw_svi_terms<T: Real>(k: T, a: T, b: T, rho: T, m: T, sigma: T) -> SviDurrlemanTerms<T> {
    let shape = Shape::new(k, m, sigma);
    let (w, wp, wpp, scaled) = shape.evaluate::<true>(k, a, b, rho);
    let (u, g) = if w.val() > 0.
        && k.val().abs() > 1e4
        && (w.val() - k.val() * wp.val()).abs() < 0.01 * w.val()
    {
        // In the linear wing, differentiate the intercept w - k w'
        // directly, as most of the ratio k w'/w is constant.
        let intercept = a - m * wp + b * sigma * (sigma / shape.q);
        let u = (T::one() + intercept / w) * 0.5;
        (u, u * u - wp * (wp / w + wp * 0.25) * 0.25 + wpp * 0.5)
    } else {
        scaled.unwrap_or_else(|| durrleman_terms(k, w, wp, wpp))
    };
    SviDurrlemanTerms {
        g,
        k,
        shape,
        w,
        wp,
        wpp,
        u,
    }
}

pub fn svi_durrleman_g<T: Real>(smile: &AdSviSmile<T>, strike: T) -> T {
    svi_durrleman_terms(smile, strike).g
}

pub fn svi_risk_neutral_density<T: Real>(smile: &AdSviSmile<T>, strike: T) -> T {
    svi_durrleman_terms(smile, strike).density(strike)
}

impl<T: Real> AdSviSmile<T> {
    /// Check the SVI wing limits and the Durrleman condition at supplied log-moneyness points.
    pub fn is_butterfly_arbitrage_free(&self, k_grid: &[f64]) -> bool {
        let Ok(s) = AdSviSmile::try_new(
            self.forward.val(),
            self.expiry.val(),
            self.a.val(),
            self.b.val(),
            self.rho.val(),
            self.m.val(),
            self.sigma.val(),
        ) else {
            return false;
        };
        // Gatheral–Jacquier Lemma 2.2 requires d+ → −∞ in the right wing.
        s.b * (1. + s.rho) < 2.
            && s.b * (1. - s.rho) <= 2.
            && k_grid.iter().all(|&k| {
                let g = svi_terms_at_log_moneyness(&s, k).g;
                g.is_finite() && g >= -1e-9
            })
    }
}

pub(super) fn svi_durrleman_g_and_grad<T: Real>(smile: &AdSviSmile<T>, strike: T) -> (T, [T; 5]) {
    let t = svi_durrleman_terms(smile, strike);
    let shape = t.shape;
    let dw = shape.sensitivities(smile.b, smile.rho);
    let (x, s) = (shape.d / shape.q, shape.sigma / shape.q);
    let dwp = [
        T::zero(),
        shape.slope(smile.rho),
        smile.b,
        -t.wpp,
        -smile.b * x * s / shape.q,
    ];
    let dwpp = [
        T::zero(),
        s * s / shape.q,
        T::zero(),
        t.wpp * x * 3. / shape.q,
        (smile.b * s / shape.q) * (T::from_f64(2.) - s * s * 3.) / shape.q,
    ];
    let dg_dw = ((t.u * t.k + t.wp * 0.25) / t.w) * (t.wp / t.w);
    let dg_dwp = -(t.u * t.k + t.wp * 0.5) / t.w - t.wp * 0.125;
    let dg = std::array::from_fn(|j| dg_dw * dw[j] + dg_dwp * dwp[j] + dwpp[j] * 0.5);
    (t.g, dg)
}
