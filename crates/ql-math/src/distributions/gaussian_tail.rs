//! Positive conditional-normal integrals for Gaussian lower orthants where
//! the usual signed Genz correction would cancel the independent probability.
use crate::gauss_kronrod_integrate;
use ql_ad::{Real, ScaledJetCoeff as Coeff};
use std::f64::consts::TAU;

fn log_pdf(x: f64) -> f64 {
    -0.5 * x * x - 0.5 * TAU.ln()
}

// log Φ(x) and φ(x)/Φ(x). The ratio is needed to scale an endpoint peak
// before quadrature, including when both numerator and denominator underflow.
pub(super) fn lower(x: f64) -> (f64, f64) {
    if x < -16. {
        let v = 1. / (x * x);
        let (mut series, mut term) = (1., 1.);
        for n in 1..=16 {
            term *= -f64::from(2 * n - 1) * v;
            series += term;
            if term.abs() < f64::EPSILON / 4. {
                break;
            }
        }
        (log_pdf(x) - (-x).ln() + series.ln(), -x / series)
    } else {
        let c = x.norm_cdf();
        (
            if x > 0. {
                (-(-x).norm_cdf()).ln_1p()
            } else {
                c.ln()
            },
            x.norm_pdf() / c,
        )
    }
}

/// Φ(hi)−Φ(lo), lo≤hi. In a thin interval integrate the density itself.
/// Four-point Gauss–Legendre here only sees a log-density variation < 1/8.
pub(super) fn interval(lo: f64, hi: f64) -> f64 {
    let width = hi - lo;
    if width == 0. {
        return 0.;
    }
    if width * (1. + lo.abs().max(hi.abs())) < 0.125 {
        let mid = lo + 0.5 * width;
        let mut v = 0.;
        for (x, w) in [
            (0.339_981_043_584_856_26, 0.652_145_154_862_546_1),
            (0.861_136_311_594_052_6, 0.347_854_845_137_453_85),
        ] {
            let d = 0.5 * width * x;
            v += w * (-0.5 * d * d).exp() * (mid * d).cosh();
        }
        return width * (mid.norm_pdf() * v);
    }
    if lo > 0. {
        (-lo).norm_cdf() - (-hi).norm_cdf()
    } else {
        hi.norm_cdf() - lo.norm_cdf()
    }
}

// (b−r a)/s. If the threshold and its projected value nearly coincide,
// recover 1−|r| from the complementary scale, even when |r| rounded to one.
fn contrast(a: f64, b: f64, r: f64, s: f64) -> f64 {
    let v = if r >= 0. { a } else { -a };
    let d = b - v;
    if r.abs() > 0.5 && d.abs() < 0.25 * a.abs().max(b.abs()) {
        (d / s) + v * (s / (1. + r.abs()))
    } else {
        (-r).mul_add(a, b) / s
    }
}

// Set x=a−u/scale in ∫_{−∞}^a φ(x) Φ((b−r x)/s) dx. The log-density is
// concave with endpoint slope 'scale' before the lower bound of 1. On the
// selected side of the rectangle the maximum is at, or near, the endpoint.
fn endpoint(a: f64, r: f64, s: f64, v: f64) -> f64 {
    let (lv, m) = lower(v);
    let den = (-r).mul_add(m, -a * s).max(s);
    let width = s / den;
    let lead = log_pdf(a) + lv + width.ln();
    if lead < -748. {
        return 0.;
    }
    let integrand = |u: f64| {
        let dx = u * width;
        ((a - 0.5 * dx) * dx + (lower((r / den).mul_add(u, v)).0 - lv)).exp()
    };
    let mut total = 0.;
    for (lo, hi) in [(0., 1.), (1., 8.), (8., 48.)] {
        let Ok(val) = gauss_kronrod_integrate(integrand, lo, hi, 4e-14, 4000) else {
            return f64::NAN;
        };
        total += val;
    }
    (lead + total.ln()).exp()
}

pub(super) fn value(mut a: f64, mut b: f64, r: f64, s: f64) -> f64 {
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    if a < -39. {
        return 0.;
    }
    let pa = a.norm_cdf();
    if b > 39. {
        return pa;
    }
    if r == 0. {
        return pa * b.norm_cdf();
    }
    let reflected = a > -b;
    let base = if r < 0. && reflected {
        interval(-b, a)
    } else {
        0.
    };
    value_from_margins(
        [a, b],
        r,
        s,
        [contrast(a, b, r, s), contrast(b, a, r, s)],
        pa,
        reflected,
        base,
    )
}

// Sorted thresholds. A copula supplies its original marginal/Fréchet masses
// and conditional cuts: rounding two close probits can lose their entire gap.
pub(super) fn value_from_margins(
    [a, b]: [f64; 2],
    r: f64,
    s: f64,
    [z, w]: [f64; 2],
    pa: f64,
    reflected: bool,
    base: f64,
) -> f64 {
    if r < 0. {
        return if reflected {
            base + endpoint(-b, r, s, -w)
        } else {
            endpoint(a, r, s, z)
        };
    }
    if z >= 8.4 {
        return pa;
    }
    if z >= -1. {
        // P(Y≤b|X=x) ≥ Φ(z) for x≤a: opposite-tail subtraction is safe.
        return pa
            - if reflected {
                endpoint(-b, -r, s, w)
            } else {
                endpoint(a, -r, s, -z)
            };
    }
    endpoint(a, r, s, z)
}

fn coefficient(log: f64, factor: f64) -> Coeff {
    if log < -4096. || factor == 0. {
        return Coeff::ZERO;
    }
    Coeff::from_log_product(factor, log)
}

pub(super) fn jet<T: Real>(a: T, b: T, rho: T, result: f64) -> T {
    let (x, y, r) = (a.val(), b.val(), rho.val());
    if ![a, b, rho].iter().any(Real::has_nonzero_derivative_lanes) {
        return T::from_f64(result);
    }
    let var = (1. - r) * (1. + r);
    let s = var.sqrt();
    let (u, v) = (contrast(x, y, r, s), contrast(y, x, r, s));
    let ((lu, mu), (lv, mv)) = (lower(u), lower(v));
    let logs = [
        log_pdf(x) + lu,
        log_pdf(y) + lv,
        log_pdf(x) + log_pdf(u) - s.ln(),
    ];
    // Plackett's ∂F/∂r=joint density. Compose its derivatives analytically;
    // a zero rounded probability does not in general have a zero jet.
    T::lift_jet2_fn(
        &[a, b, rho],
        result,
        |i| coefficient(logs[i], 1.),
        |i, j| {
            let (l, f) = match (i.min(j), i.max(j)) {
                (0, 0) => (logs[0], (-r / s).mul_add(mu, -x)),
                (1, 1) => (logs[1], (-r / s).mul_add(mv, -y)),
                (0, 1) => (logs[2], 1.),
                (0, 2) => (logs[2], -v / s),
                (1, 2) => (logs[2], -u / s),
                _ => (logs[2], u.mul_add(v, r) / var),
            };
            coefficient(l, f)
        },
    )
}
