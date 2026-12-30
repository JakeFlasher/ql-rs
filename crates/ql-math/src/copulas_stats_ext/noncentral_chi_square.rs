//! Both tails and their derivatives share a Poisson mixture of gamma laws.
use super::{
    gamma_density, gamma_edge_d, gamma_score, gamma_shape_partials, lift_incomplete_gamma,
    lift_partials, log_gamma1p, log_gamma1p_ratio, try_incomplete_gamma_pq_f64,
};
use crate::scaled_math::{Dd, dd_add_f64};
use crate::solvers::{MathError, try_brent_solve};
use ql_ad::{Jet2Term, Real, ScaledJetCoeff};

fn gamma_density_and_dx(a: f64, x: f64) -> (f64, f64) {
    let density = gamma_density(a, x);
    let slope = if a == 1.0 {
        -density
    } else if x < 0.5 * (a - 1.0) {
        gamma_density(a - 1.0, x) - density
    } else {
        density * ((a - 1.0 - x) / x)
    };
    (density, slope)
}

// Keep the exact Poisson mixture on the same domain as the pricing engines.
const SANKARAN_THRESHOLD: f64 = 1.0e10;

/// Non-central chi-square CDF via the Poisson–Gamma mixture.
/// Above a noncentrality of 1e10, use the Sankaran approximation.
pub fn try_noncentral_chi_square_cdf_f64(x: f64, df: f64, ncp: f64) -> Result<f64, MathError> {
    noncentral_chi_square_tail(x, df, ncp, false)
}

/// Upper probability P(X > x), retaining small tails when the CDF rounds to one.
/// Uses the same approximation threshold as [`try_noncentral_chi_square_cdf_f64`].
pub fn try_noncentral_chi_square_sf_f64(x: f64, df: f64, ncp: f64) -> Result<f64, MathError> {
    noncentral_chi_square_tail(x, df, ncp, true)
}

/// Non-central chi-square CDF with shape, argument and noncentrality sensitivities.
pub fn noncentral_chi_square_cdf<T: Real>(x: T, df: T, ncp: T) -> T {
    noncentral_chi_square_tail(x, df, ncp, false).unwrap_or_else(|_| T::from_f64(f64::NAN))
}

/// Survival probability with the same sensitivities as [`noncentral_chi_square_cdf`].
pub fn noncentral_chi_square_sf<T: Real>(x: T, df: T, ncp: T) -> T {
    noncentral_chi_square_tail(x, df, ncp, true).unwrap_or_else(|_| T::from_f64(f64::NAN))
}

// Expand the Poisson mixture at y=x/2 below 1e-100. With a=df/2,
// L=ncp/2, c=L-a and p=exp(-L)y^a/Gamma(1+a),
// F/p = 1 + c*y/(a+1) + (c²+a-2L)*y²/(2(a+1)(a+2)) + O(y³).
// Keep the x derivatives scaled: the density slope may overflow before
// a relative x shock is applied, or survive a rounded zero probability.
fn tiny_chi_square_tail<T: Real>(x: T, df: T, ncp: T, upper: bool) -> T {
    let a = df.val() * 0.5;
    let l = ncp.val() * 0.5;
    if a >= 16. || l > 4096. {
        return if upper { T::one() } else { T::zero() };
    }
    let w = ScaledJetCoeff::from_f64;
    let y = w(x.val()) * 0.5;
    let log_y = x.val().ln() - std::f64::consts::LN_2;
    // Separate integer powers. For example, at a=1 the y in p cancels
    // exactly from the leading density, even for the first subnormal x.
    let f = a.fract();
    let log = if a < 0.0625 {
        (df.val() * (log_y - log_gamma1p_ratio(a)) - ncp.val()) * 0.5
    } else {
        f * log_y - log_gamma1p(f) - l
    };
    let mut p = ScaledJetCoeff::from_log_product(1., log);
    for j in 1..=a as usize {
        p = p * y / (f + j as f64);
    }
    let value = if upper {
        if a < 1. { -log.exp_m1() } else { 1. }
    } else {
        p.to_f64()
    };
    if !x.has_nonzero_derivative_lanes()
        && !df.has_nonzero_derivative_lanes()
        && !ncp.has_nonzero_derivative_lanes()
    {
        return T::from_f64(value);
    }
    let (g, h) = gamma_score(1. + a, 1.);
    let g = g + log_y;
    let t = p * if upper { -0.5 } else { 0.5 };
    let a = w(df.val()) * 0.5;
    let c = w(ncp.val()) * 0.5 - a;
    let u = a / y;
    let slope = t * 0.5 * (u * ((a - w(1.)) / y + c) + (c * c + a - w(ncp.val())) * 0.5);
    let xd = t * 0.5 * ((a * g + w(1.)) / y + c * g - w(1.));
    let xn = t * 0.5 * (w(1.) - c - u);
    let dn = t * (-0.5 * g);
    T::lift_jet2(
        &[x, df, ncp],
        value,
        &Jet2Term {
            grad: [t * (u + c), t * g, -t],
            hess: [
                [slope, xd, xn],
                [xd, t * (0.5 * (g * g + h)), dn],
                [xn, dn, t * 0.5],
            ],
        },
    )
}

fn noncentral_chi_square_tail<T: Real>(x: T, df: T, ncp: T, upper: bool) -> Result<T, MathError> {
    if !x.all_lanes_finite() || !df.all_lanes_finite() || !ncp.all_lanes_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    if df.val() <= 0. || ncp.val() < 0. {
        return Err(MathError::NotBracketed);
    }
    if x.val() <= 0. {
        return Ok(if upper { T::one() } else { T::zero() });
    }
    if ncp.val() > SANKARAN_THRESHOLD {
        return Ok(sankaran_tail(x, df, ncp, upper));
    }
    let y = 0.5 * x.val();
    let a = 0.5 * df.val();
    let lam = 0.5 * ncp.val();
    if y < 1e-100 {
        return Ok(tiny_chi_square_tail(x, df, ncp, upper));
    }
    if lam == 0. && !ncp.has_nonzero_derivative_lanes() {
        return lift_incomplete_gamma(df * 0.5, x * 0.5, upper);
    }
    let shape = df.has_nonzero_derivative_lanes();
    let active = shape || x.has_nonzero_derivative_lanes() || ncp.has_nonzero_derivative_lanes();

    // Tilted mean k solves k(k+a) = lam*y. The Chernoff exponent
    // a*(u - ln(1+u)) + lam*u² has u = k/lam - 1. Bound its first
    // term from below without subtracting nearly equal numbers.
    let denom = a * 0.5 + (a * 0.5).hypot(lam.sqrt() * y.sqrt());
    let u = (y - a - lam) / (denom + lam);
    let far = u.abs() * (lam + (a * 0.5) / (1. + u.max(0.))) * u.abs();
    if far > if active { 4096. } else { 746. } {
        return Ok(if (u > 0.) == upper {
            T::zero()
        } else {
            T::one()
        });
    }

    // Gil, Segura & Temme (2014), (7), (18)–(19), (27). The Poisson
    // envelope is centered on the *product* of the two masses. Start
    // beyond its tail and always add D(a+k,y): forward for Q, back for P.
    let q = y >= a + lam || (a < 1. && lam < 1. && try_incomplete_gamma_pq_f64(a, y)?.1 < 0.5);
    // The upper Poisson cutoff solves a deviance bound of at least
    // 50, including the skew correction 10²/6 for small modes.
    let mode = (y / denom) * lam;
    let width = 10. * mode.sqrt();
    let lo = (mode - width).max(0.).floor() as usize;
    let hi = if lam == 0. {
        0
    } else {
        (mode + width + 17.).ceil() as usize
    };
    let mut k = if q { lo } else { hi };
    let mut weight = gamma_edge_d(k as f64, lam);
    let start = a + k as f64;
    let (p0, q0) = try_incomplete_gamma_pq_f64(start, y)?;
    let mut tail = if q { q0 } else { p0 };
    let (mut da, mut daa) = if shape {
        let (g, h) = gamma_shape_partials(start, y)?;
        if q { (-g, -h) } else { (g, h) }
    } else {
        (0., 0.)
    };
    let mut edge = gamma_edge_d(start, y);
    // Near the mean, x and ncp often move together (e.g. CEV). Use
    // z=x-ncp and t=ncp, summing the common shift derivatives before
    // rounding. F_tt would otherwise lose its first three orders.
    let centered = y >= 1. && (y - a - lam).abs() <= 0.5 * y;
    // Value, three first partials, then the upper Hessian by rows.
    let mut sum = [Dd(0., 0.); 10];
    let mut add = |i: usize, term: f64| sum[i] = dd_add_f64(sum[i], term);
    let sign = if q { -1. } else { 1. };
    loop {
        let ak = a + k as f64;
        let (g, h) = if shape {
            gamma_score(ak + 1., y)
        } else {
            (0., 0.)
        };
        if !q && k != hi {
            tail += edge;
            da += edge * g;
            daa += edge * (g * g + h);
        }
        add(0, weight * tail);
        if active && weight != 0. {
            // Differentiate the gamma integral in shape. Adjacent densities
            // give dF/dx and dF/dncp without differencing two CDFs.
            let half = sign * weight * 0.5;
            let quarter = half * 0.5;
            add(2, 0.5 * weight * da);
            add(7, 0.25 * weight * daa);
            if centered {
                let r = (ak - y) / y;
                let s = y.recip();
                let g0 = half * edge;
                let h0 = 0.5 * g0;
                add(1, g0 * (ak / y));
                add(3, g0 * r);
                add(4, h0 * (ak / y) * (r - s));
                if shape {
                    add(5, h0 * ((ak / y) * g + s));
                    add(8, h0 * (r * g + s));
                }
                add(6, h0 * (r * r - s * (1. + r)));
                add(
                    9,
                    h0 * (r * r * r - 3. * r * s - s * s * (1. + r)) / (1. + r + s),
                );
            } else {
                let (density, slope) = gamma_density_and_dx(ak, y);
                add(1, half * density);
                add(3, -half * edge);
                add(4, quarter * slope);
                if shape {
                    let dx_shape = if ak < 1. {
                        (edge / y) * (1. + ak * g)
                    } else {
                        density * gamma_score(ak, y).0
                    };
                    add(5, quarter * dx_shape);
                    add(8, -quarter * edge * g);
                }
                add(6, quarter * (edge - density));
                add(9, quarter * edge * ((ak + 1. - y) / (ak + 1.)));
            }
        }
        let reset_weight = !weight.is_normal();
        let reset_edge = !edge.is_normal();
        if q {
            if k == hi {
                break;
            }
            tail += edge;
            da += edge * g;
            daa += edge * (g * g + h);
            k += 1;
            weight *= lam / k as f64;
            edge *= y / (a + k as f64);
        } else {
            if k == lo {
                break;
            }
            weight *= k as f64 / lam;
            edge *= ak / y;
            k -= 1;
        }
        // Restore mass after a subnormal term and re-anchor at each
        // mode so a long tail recurrence cannot bias the center.
        if reset_weight || k == lam.floor() as usize {
            weight = gamma_edge_d(k as f64, lam);
        }
        if reset_edge || k == mode.floor() as usize {
            edge = gamma_edge_d(a + k as f64, y);
        }
    }

    let [v, dx, dd, dn, xx, xd, xn, dd2, dn2, nn] = sum.map(Dd::to_f64);
    let value = if q == upper { v } else { 1. - v }.clamp(0., 1.);
    if !active {
        return Ok(T::from_f64(value));
    }
    let s = if q == upper { 1. } else { -1. };
    Ok(lift_partials(
        [if centered { x - ncp } else { x }, df, ncp],
        value,
        [s * dx, s * dd, s * dn],
        [
            [s * xx, s * xd, s * xn],
            [s * xd, s * dd2, s * dn2],
            [s * xn, s * dn2, s * nn],
        ],
    ))
}

/// Sankaran (1963) 3-moment normal power approximation to the non-central chi-square CDF
/// (`QuantLib::NonCentralCumulativeChiSquareSankaranApprox`).
pub fn noncentral_chi_square_sankaran_cdf<T: Real>(x: T, df: T, ncp: T) -> T {
    sankaran_tail(x, df, ncp, false)
}

fn sankaran_tail<T: Real>(x: T, df: T, ncp: T, upper: bool) -> T {
    if !x.all_lanes_finite()
        || !df.all_lanes_finite()
        || !ncp.all_lanes_finite()
        || df.val() <= 0.0
        || ncp.val() < 0.0
    {
        return T::from_f64(f64::NAN);
    }
    if x.val() <= 0.0 {
        return if upper { T::one() } else { T::zero() };
    }
    // Scale before squaring and subtract the larger term first near the mean.
    let scale = df.val().max(ncp.val()).max(1.0);
    let (major, minor) = if df.val() >= ncp.val() {
        (df, ncp)
    } else {
        (ncp, df)
    };
    let offset = (x - major) / scale - minor / scale;
    if scale > SANKARAN_THRESHOLD && offset.val().abs() > 128.0 / scale.sqrt() {
        return if (offset.val() > 0.0) != upper {
            T::one()
        } else {
            T::zero()
        };
    }
    let sum1 = df / scale + ncp / scale;
    let sum2 = sum1 + ncp / scale;
    let sum3 = sum2 + ncp / scale;
    let h = T::one() - (sum1 * sum3 * 2.0) / (sum2 * sum2 * 3.0);
    let p = sum2 / (sum1 * sum1) / scale;
    let m = (h - T::one()) * (T::one() - h * 3.0);
    let power = if offset.val().abs() < 0.5 * sum1.val() {
        (h * (offset / sum1).ln_1p()).exp_m1()
    } else {
        (x / scale / sum1).pow(h) - T::one()
    };
    let num = power - h * p * (h - T::one() - (T::from_f64(2.0) - h) * m * p * 0.5);
    let den = h * (p * 2.0).sqrt() * (T::one() + m * p * 0.5);
    let z = num / den;
    (if upper { -z } else { z }).norm_cdf()
}

/// Inverse non-central chi-square CDF matching `QuantLib::InverseNonCentralCumulativeChiSquareDistribution`.
pub fn inv_noncentral_chi_square_cdf(
    p: f64,
    df: f64,
    ncp: f64,
    tol: f64,
    max_evals: usize,
) -> Result<f64, MathError> {
    if !p.is_finite() || !df.is_finite() || !ncp.is_finite() || !tol.is_finite() || tol <= 0.0 {
        return Err(MathError::NonFiniteEvaluation);
    }
    if !(0.0..1.0).contains(&p) || df <= 0.0 || ncp < 0.0 {
        return Err(MathError::NotBracketed);
    }
    if p == 0. {
        return Ok(0.);
    }
    let residual = |y| {
        if p > 0.5 {
            try_noncentral_chi_square_sf_f64(y, df, ncp).map(|q| (1. - p) - q)
        } else {
            try_noncentral_chi_square_cdf_f64(y, df, ncp).map(|c| c - p)
        }
    };
    // A fixed absolute tolerance can swallow a positive quantile near
    // zero. Use the leading power where its correction is negligible,
    // then a logarithmic bracket for the remaining small roots.
    if (p < 0.5 || df < 2.) && residual(1.)? >= 0. {
        let a = 0.5 * df;
        let log_y = (p.ln() + 0.5 * ncp + log_gamma1p(a)) / a;
        if log_y < -40. - (ncp / df).ln_1p() {
            return Ok((log_y + std::f64::consts::LN_2).exp());
        }
        return try_brent_solve(
            |u| residual(u.exp()),
            f64::MIN_POSITIVE.ln(),
            0.,
            tol.min(1e-14),
            max_evals.max(80),
            std::convert::identity,
        )
        .map(f64::exp);
    }
    let mut upper = (df + ncp).max(1.0);
    let mut lo = 0.0;
    let mut rem = max_evals.max(32);
    while residual(upper)? < 0.0 && rem > 0 {
        lo = upper;
        upper *= 2.0;
        rem -= 1;
    }
    try_brent_solve(
        residual,
        lo,
        upper,
        tol,
        rem.max(64),
        std::convert::identity,
    )
}
