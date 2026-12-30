use super::{MvnExpmAaaError, MvnQmcConfig, qmc::genz_sov_qmc, student_t_cdf};
use crate::distributions::student_t::fixed::{
    student_t_cdf_f64, student_t_log_norm_f64, student_t_pdf_f64,
};
use nalgebra::DMatrix;
use ql_ad::{Real, ScaledJetCoeff, TapeScope};

// Resolve borderline pivots in double-double arithmetic. LDLᵀ keeps the
// test free of rounded square roots and uses the caller's column order.
fn wide_ldlt<T: Real>(corr: &DMatrix<T>) -> Result<Vec<Vec<ScaledJetCoeff>>, MvnExpmAaaError> {
    let n = corr.nrows();
    let w = ScaledJetCoeff::from_f64;
    let mut ld = vec![vec![ScaledJetCoeff::ZERO; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = (w(corr[(i, j)].val()) + w(corr[(j, i)].val())) * 0.5;
            for k in 0..j {
                s = s - ld[i][k] * ld[j][k] * ld[k][k];
            }
            ld[i][j] = if i == j {
                if s.to_f64() <= 16. * f64::EPSILON.powi(2) * n as f64 {
                    return Err(MvnExpmAaaError::NonSpdCorrelation);
                }
                s
            } else {
                s / ld[j][j]
            };
        }
    }
    Ok(ld)
}

fn cholesky_real<T: Real>(corr: &DMatrix<T>) -> Result<Vec<Vec<T>>, MvnExpmAaaError> {
    let n = corr.nrows();
    let mut l = vec![vec![T::zero(); n]; n];
    let mut wide = None;
    for i in 0..n {
        for j in 0..=i {
            let mut s = if i == j {
                corr[(i, i)]
            } else {
                (corr[(i, j)] + corr[(j, i)]) * 0.5
            };
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            if i == j && s.val() <= 1e-13 && wide.is_none() {
                wide = Some(wide_ldlt(corr)?);
            }
            if let Some(ld) = &wide {
                let exact = if i == j {
                    ld[i][i]
                } else {
                    ld[i][j] * ld[j][j]
                };
                s = s - s.val() + exact.to_f64();
            }
            l[i][j] = if i == j { s.sqrt() } else { s / l[j][j] };
            if !l[i][j].all_lanes_finite() {
                return Err(MvnExpmAaaError::NonFiniteInput);
            }
        }
    }
    Ok(l)
}

// Integrate the conditional t and Plackett gradients from the primal.
// The centered rectangle kernel excludes the moving origin probability.
fn integrated_student_t<T: Real>(
    [h, k, rho]: [T; 3],
    nu: f64,
    val: f64,
    centered: bool,
    aligned: bool,
) -> Result<T, MvnExpmAaaError> {
    let c = T::from_f64;
    // Reflect coincident thresholds to the thin lower wedge. Work with
    // h+k as one input before multiplying any tangent by a quadrature node.
    let reflect = aligned && rho.val() > 0.;
    let (k, rho) = if reflect { (-k, -rho) } else { (k, rho) };
    let [x, y, r] = [h, k, rho].map(Real::val);
    let (dh, dk, dr) = (h - x, k - y, rho - r);
    let root = nu.sqrt();
    let scale = x.abs().max(y.abs()).max(root);
    let rule = crate::quadrature::gauss_legendre(T::derivative_order().div_ceil(2));
    let mut out = T::zero();
    for (t, weight) in rule.unit_interval() {
        let (a, b, corr) = (dh * t + x, dk * t + y, dr * t + r);
        let s = ((T::one() - corr) * (corr + 1.)).sqrt();
        let sum = if aligned {
            (dh + dk) * t + (x + y)
        } else {
            a + b
        };
        let residual = |u: T, v: T| {
            if aligned {
                sum - u * (corr + 1.)
            } else {
                (-corr).mul_add(u, v)
            }
        };
        let radius = |v| crate::scaled_math::hypot(v, c(root));
        let z = |u, v| residual(u, v) / radius(u) * (nu + 1.).sqrt() / s;
        let mut step = T::zero();
        if aligned && (dh.has_nonzero_derivative_lanes() || dk.has_nonzero_derivative_lanes()) {
            // Difference of conditional densities along (1,−1). The log
            // ratio uses a²−b²=(a−b)(a+b), even as b approaches −a.
            let (ma, mb) = (radius(a), radius(b));
            let log = ((a - b) / mb * (sum / mb)).ln_1p();
            let zb = z(b, a);
            let dz = zb * (log * -0.5).exp_m1()
                - (a - b) / ma * (nu + 1.).sqrt() * (s / (T::one() - corr));
            let jump = if dz.val().abs() * (1. + zb.val().abs()) < 0.01 {
                integrate_strip(zb, dz, Some(nu + 1.), |_| Ok(T::one()))?
            } else {
                student_t_cdf(z(a, b), nu + 1.)? - student_t_cdf(zb, nu + 1.)?
            };
            let by = crate::student_t_pdf(b, nu)? * student_t_cdf(zb, nu + 1.)?;
            step += by * ((dh + dk) + dh * (log * (-0.5 * (nu + 1.))).exp_m1())
                + dh * crate::student_t_pdf(a, nu)? * jump;
        } else {
            for (u, v, change) in [(a, b, dh), (b, a, dk)] {
                if change.has_nonzero_derivative_lanes() {
                    let pdf = crate::student_t_pdf(u, nu)?;
                    step += change * pdf * student_t_cdf(z(u, v), nu + 1.)?;
                }
            }
        }
        if dr.has_nonzero_derivative_lanes() {
            let first = a / scale;
            let second = if aligned {
                residual(a, b) / scale / s
            } else {
                (-corr).mul_add(first, b / scale) / s
            };
            let q = first * first + second * second;
            let log = if scale == root {
                q.ln_1p()
            } else {
                (q + (root / scale).powi(2)).ln() + (2. * scale.ln() - nu.ln())
            };
            let exponent = log * (-0.5 * nu);
            let radial = if centered {
                exponent.exp_m1()
            } else {
                exponent.exp()
            };
            step += dr * radial / s / std::f64::consts::TAU;
        }
        out += step * weight;
    }
    if reflect {
        let marginal = student_t_cdf(h, nu)?;
        out = (marginal - marginal.val()) - out;
    }
    out += c(val);
    out.all_lanes_finite()
        .then_some(out)
        .ok_or(MvnExpmAaaError::NonFiniteInput)
}

fn bivariate_student_t_jet<T: Real>(
    h: T,
    k: T,
    rho: T,
    nu: f64,
    val: f64,
    centered: bool,
) -> Result<T, MvnExpmAaaError> {
    if !val.is_finite() {
        return Err(MvnExpmAaaError::NonFiniteInput);
    }
    let need_d2 = T::needs_second_order();
    let h_act = h.has_nonzero_derivative_lanes();
    let k_act = k.has_nonzero_derivative_lanes();
    let r_act = rho.has_nonzero_derivative_lanes();
    if !need_d2 && !h_act && !k_act && !r_act {
        return Ok(T::from_f64(val));
    }
    let gap = k.val() - rho.val().signum() * h.val();
    let radius = h.val().abs().min(k.val().abs()).hypot(nu.sqrt());
    let aligned = rho.val().abs() > 0.98 && gap.abs() <= 0.05 * radius / (nu + 1.).sqrt();
    if T::derivative_order() > 2 || aligned {
        if nu >= 1e50 {
            let p = crate::bivariate_normal_cdf(h, k, rho);
            return p
                .all_lanes_finite()
                .then_some(p)
                .ok_or(MvnExpmAaaError::NonFiniteInput);
        }
        return integrated_student_t([h, k, rho], nu, val, centered, aligned);
    }

    let hv = h.val();
    let kv = k.val();
    let r = rho.val();
    let s2 = (1.0 - r) * (1.0 + r);
    let s = s2.sqrt();
    let dh = kv - r * hv;
    let dk = hv - r * kv;
    let sqrt_nu = nu.sqrt();
    let m_h = sqrt_nu.hypot(hv);
    let m_k = sqrt_nu.hypot(kv);

    let g_h = if need_d2 || h_act {
        let th = student_t_pdf_f64(hv, nu);
        if th == 0.0 {
            0.0
        } else {
            let scale_h = if nu >= 1e150 {
                (1.0 + 1.0 / nu).sqrt() / 1.0_f64.hypot(hv / sqrt_nu)
            } else {
                (nu + 1.0).sqrt() / m_h
            };
            th * student_t_cdf_f64((dh * scale_h) / s, nu + 1.0)?
        }
    } else {
        0.0
    };

    let g_k = if need_d2 || k_act {
        let tk = student_t_pdf_f64(kv, nu);
        if tk == 0.0 {
            0.0
        } else {
            let scale_k = if nu >= 1e150 {
                (1.0 + 1.0 / nu).sqrt() / 1.0_f64.hypot(kv / sqrt_nu)
            } else {
                (nu + 1.0).sqrt() / m_k
            };
            tk * student_t_cdf_f64((dk * scale_k) / s, nu + 1.0)?
        }
    } else {
        0.0
    };

    // Exact bivariate Student-t Plackett derivative and joint density:
    //   dT_{2,nu}/drho = (1 / (2*pi*s)) * (1 + Q/nu)^{-nu/2}
    //   f_{2,nu}(h,k;rho) = d^2 T_{2,nu}/(dh dk) = (1 / (2*pi*s)) * (1 + Q/nu)^{-(nu+2)/2}
    // where Q = (h^2 - 2*rho*h*k + k^2) / (1 - rho^2) = h^2 + (k - rho*h)^2 / s^2.
    let (g_rho, f2) = if need_d2 || r_act {
        let (a_q, b_q) = if hv.abs() >= kv.abs() {
            (hv, kv)
        } else {
            (kv, hv)
        };
        let log_inv_2pi_s = -(std::f64::consts::TAU * s).ln();
        let (power, log_q) = if a_q.abs() > 1e300 {
            let a_s = 0.25 * a_q;
            let d_s = 0.25 * b_q - r * a_s;
            let ln_q_root = (a_s * s).hypot(d_s).ln() + 2.0 * std::f64::consts::LN_2 - s.ln();
            let log1p_q = (2.0 * ln_q_root - nu.ln()).max(0.0);
            (-nu * (0.5 * log1p_q), log1p_q)
        } else {
            let d_q = if hv.abs() >= kv.abs() { dh } else { dk };
            let q_root = a_q.hypot(d_q / s);
            if nu > 1e50 && q_root.is_finite() && q_root < 1e10 {
                let half_q = 0.5 * q_root * q_root;
                (-half_q, 0.)
            } else {
                let log1p_q = log1p_q_over_nu_from_ad(a_q, d_q, s, nu, sqrt_nu);
                (-nu * (0.5 * log1p_q), log1p_q)
            }
        };
        let g = if centered {
            power.exp_m1() / (std::f64::consts::TAU * s)
        } else {
            (log_inv_2pi_s + power).exp()
        };
        (
            g,
            if need_d2 {
                (log_inv_2pi_s + power - log_q).exp()
            } else {
                0.
            },
        )
    } else {
        (0.0, 0.0)
    };

    let grad = [g_h, g_k, g_rho];
    let hess = if need_d2 {
        let sn_mh = sqrt_nu / m_h;
        let uh = hv / m_h;

        let sn_mk = sqrt_nu / m_k;
        let uk = kv / m_k;

        let h_hh = -(if g_h == 0.0 {
            0.0
        } else {
            (sn_mh * sn_mh * g_h) * hv + uh * (g_h / m_h)
        }) - (if f2 == 0.0 {
            0.0
        } else {
            (r * sn_mh * sn_mh + uh * (kv / m_h)) * f2
        });
        let h_kk = -(if g_k == 0.0 {
            0.0
        } else {
            (sn_mk * sn_mk * g_k) * kv + uk * (g_k / m_k)
        }) - (if f2 == 0.0 {
            0.0
        } else {
            (r * sn_mk * sn_mk + (hv / m_k) * uk) * f2
        });
        let h_hk = f2;
        let h_hr = if f2 == 0.0 { 0.0 } else { -(f2 * dk) / s2 };
        let h_kr = if f2 == 0.0 { 0.0 } else { -(f2 * dh) / s2 };
        let h_rr = (if g_rho == 0.0 { 0.0 } else { (r * g_rho) / s2 })
            + (if f2 == 0.0 {
                0.0
            } else {
                ((f2 * (dk / s2)) * dh) / s2
            });
        [[h_hh, h_hk, h_hr], [h_hk, h_kk, h_kr], [h_hr, h_kr, h_rr]]
    } else {
        [[0.0; 3]; 3]
    };

    if !grad.iter().all(|g| g.is_finite())
        || (need_d2 && !hess.iter().flatten().all(|h| h.is_finite()))
    {
        return Err(MvnExpmAaaError::NonFiniteInput);
    }
    let out = T::lift_jet2_fn(
        &[h, k, rho],
        val,
        |i| ScaledJetCoeff::from_f64(grad[i]),
        |i, j| ScaledJetCoeff::from_f64(hess[i][j]),
    );
    if !out.all_lanes_finite() {
        return Err(MvnExpmAaaError::NonFiniteInput);
    }
    Ok(out)
}

pub fn bivariate_student_t_cdf<T: Real + 'static>(
    h: T,
    k: T,
    rho: T,
    nu: f64,
) -> Result<T, MvnExpmAaaError> {
    TapeScope::rollback_on_err(|| bivariate_t(h, k, rho, nu, false))
}

fn bivariate_t<T: Real>(h: T, k: T, rho: T, nu: f64, centered: bool) -> Result<T, MvnExpmAaaError> {
    if !nu.is_finite()
        || nu <= 0.0
        || !h.all_lanes_finite()
        || !k.all_lanes_finite()
        || !rho.all_lanes_finite()
        || rho.val().abs() >= 1.0
    {
        return Err(MvnExpmAaaError::NonFiniteInput);
    }

    let val = if h.val() == 0. && k.val() == 0. {
        if centered {
            0.
        } else {
            (-rho.val()).acos() / std::f64::consts::TAU
        }
    } else {
        let p = bivariate_student_t_cdf_f64(h.val(), k.val(), rho.val(), nu, centered)?;
        if centered { p } else { p.clamp(0., 1.) }
    };
    bivariate_student_t_jet(h, k, rho, nu, val, centered)
}

fn bound_derivative_lanes_finite<T: Real>(b: T) -> bool {
    if !b.has_nonzero_derivative_lanes() {
        return true;
    }
    TapeScope::probe(|| {
        T::lift_jet2_fn(
            &[b],
            0.0,
            |_| ScaledJetCoeff::from_f64(1.0),
            |_, _| ScaledJetCoeff::ZERO,
        )
        .all_lanes_finite()
    })
}

fn validate_rectangle_inputs<T: Real>(
    lower: &[T],
    upper: &[T],
    corr: &DMatrix<T>,
) -> Result<(), MvnExpmAaaError> {
    let d = lower.len();
    if d == 0 || upper.len() != d || corr.nrows() != d || corr.ncols() != d {
        return Err(MvnExpmAaaError::InvalidDimension);
    }
    for &b in lower {
        let bv = b.val();
        if bv.is_nan()
            || bv == f64::INFINITY
            || (bv.is_finite() && !b.all_lanes_finite())
            || (bv == f64::NEG_INFINITY && !bound_derivative_lanes_finite(b))
        {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
    }
    for &b in upper {
        let bv = b.val();
        if bv.is_nan()
            || bv == f64::NEG_INFINITY
            || (bv.is_finite() && !b.all_lanes_finite())
            || (bv == f64::INFINITY && !bound_derivative_lanes_finite(b))
        {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
    }
    if corr.iter().any(|c| !c.all_lanes_finite()) {
        return Err(MvnExpmAaaError::NonFiniteInput);
    }
    if lower.iter().zip(upper).any(|(a, b)| a.val() >= b.val()) {
        return Err(MvnExpmAaaError::InvalidBounds);
    }
    for i in 0..d {
        if (corr[(i, i)].val() - 1.0).abs() > 1e-10 {
            return Err(MvnExpmAaaError::NonSpdCorrelation);
        }
        for j in (i + 1)..d {
            let rij = corr[(i, j)].val();
            let rji = corr[(j, i)].val();
            if (rij - rji).abs() > 1e-10 || rij.abs() >= 1.0 || rji.abs() >= 1.0 {
                return Err(MvnExpmAaaError::NonSpdCorrelation);
            }
        }
    }
    if d == 2 && (corr[(0, 0)].val() < 1. || corr[(1, 1)].val() < 1.) {
        // A tolerated diagonal rounding error can still make a pair singular.
        wide_ldlt(corr)?;
    }
    Ok(())
}

fn marginal<T: Real>(x: T, nu: Option<f64>) -> Result<T, MvnExpmAaaError> {
    match x.val() {
        f64::NEG_INFINITY => Ok(T::zero()),
        f64::INFINITY => Ok(T::one()),
        _ => match nu {
            Some(df) => student_t_cdf(x, df),
            None => Ok(x.norm_cdf()),
        },
    }
}

// The Student density varies on the local scale sqrt(ν+x²), so even
// a wide absolute interval in a power-law tail can require a strip.
fn strip_width(a: f64, b: f64, nu: Option<f64>) -> f64 {
    let far = a.abs().max(b.abs());
    if !far.is_finite() {
        return f64::INFINITY;
    }
    if let Some(df) = nu.filter(|&df| df < 1e50) {
        let near = if a <= 0. && b >= 0. {
            0.
        } else {
            a.abs().min(b.abs())
        };
        let radius = df.sqrt().hypot(near);
        (b - a) / radius * ((df + 1.).sqrt() + (df + 1.) * (far / radius).min(1.))
    } else {
        (b - a) * (1. + far)
    }
}

// For finite bounds and tiny degrees of freedom the constant half
// cancels. Set x = sqrt(ν) sinh z and integrate the remaining mass
// from zero. Keep the existing analytic endpoint derivatives.
const CENTERED_T_DF: f64 = 1e-5;
fn centered_marginal<T: Real>(x: T, df: f64) -> Result<T, MvnExpmAaaError> {
    let ratio = x.val() / df.sqrt();
    let z = if ratio.is_finite() {
        ratio.asinh()
    } else {
        x.val().signum() * (x.val().abs().ln() - 0.5 * df.ln() + std::f64::consts::LN_2)
    };
    let mass = crate::tanh_sinh_integrate(
        |t: f64| {
            let v = t.abs();
            (-df * (v + (-2. * v).exp().ln_1p() - std::f64::consts::LN_2)).exp()
        },
        0.,
        z,
        1e-14,
        10,
    )
    .map_err(|_| MvnExpmAaaError::ConvergenceFailed)?;
    let norm = (libm::lgamma(0.5 * (df + 1.))
        - libm::lgamma(1. + 0.5 * df)
        - 0.5 * std::f64::consts::PI.ln())
    .exp();
    let v = df * (0.5 * norm * mass);
    if !x.has_nonzero_derivative_lanes() {
        return Ok(T::from_f64(v));
    }
    let t = student_t_cdf(x, df)?;
    Ok(t - t.val() + v)
}

fn strip_weight<T: Real>(x: T, nu: Option<f64>, width: T) -> T {
    if let Some(df) = nu.filter(|&df| df < 1e50) {
        let log = if x.val().abs() > 1e150 * df.sqrt() {
            (x.abs().ln() - 0.5 * df.ln()) * 2.
        } else {
            let q = x / df.sqrt();
            (q * q).ln_1p()
        };
        let log_pdf = log * (-0.5 * (df + 1.)) + student_t_log_norm_f64(df);
        if log_pdf.val() < -700. && width.val() > 1. {
            (log_pdf + width.ln()).exp()
        } else {
            width * log_pdf.exp()
        }
    } else {
        width * x.norm_pdf()
    }
}

// On a narrow axis integrate the density over the original width. This
// avoids subtracting two or four nearly equal CDFs, including in the jet.
fn integrate_strip<T: Real>(
    a: T,
    width: T,
    nu: Option<f64>,
    mut factor: impl FnMut(T) -> Result<T, MvnExpmAaaError>,
) -> Result<T, MvnExpmAaaError> {
    let rule = crate::quadrature::gauss_legendre(8);
    let mut total = T::zero();
    for (node, weight) in rule.unit_interval() {
        let x = a + width * node;
        total += strip_weight(x, nu, width) * factor(x)? * weight;
    }
    Ok(total)
}

fn marginal_interval<T: Real>(
    a: T,
    b: T,
    nu: Option<f64>,
    width: impl FnOnce() -> T,
) -> Result<T, MvnExpmAaaError> {
    if strip_width(a.val(), b.val(), nu) < 0.01 {
        if nu.is_none() {
            return Ok(crate::normal_cdf_increment(a, width()));
        }
        return integrate_strip(a, width(), nu, |_| Ok(T::one()));
    }
    if let Some(df) =
        nu.filter(|&df| df < CENTERED_T_DF && a.val().is_finite() && b.val().is_finite())
    {
        return Ok(centered_marginal(b, df)? - centered_marginal(a, df)?);
    }
    if a.val() > 0. {
        Ok(marginal(-a, nu)? - marginal(-b, nu)?)
    } else {
        Ok(marginal(b, nu)? - marginal(a, nu)?)
    }
}

fn bivariate_rectangle<T: Real>(
    lower: &[T],
    upper: &[T],
    rho: T,
    nu: Option<f64>,
    widths: impl FnOnce() -> [T; 2],
) -> Result<T, MvnExpmAaaError> {
    // Orient half-lines towards their finite endpoint, including zero.
    // Otherwise an upper-tail joint event can be the tiny difference of
    // two nearly equal marginal and joint probabilities.
    let reflect = |i: usize| lower[i].val() > -upper[i].val();
    let tail = |i: usize| {
        if reflect(i) {
            (-upper[i], -lower[i])
        } else {
            (lower[i], upper[i])
        }
    };
    let (a, b) = tail(0);
    let (c, d) = tail(1);
    let r = if reflect(0) != reflect(1) { -rho } else { rho };
    // On a bounded axis both the marginal half and the bivariate
    // orthant term cancel from the corner differences.
    let centered = nu.is_some_and(|df| df < CENTERED_T_DF)
        && ((a.val().is_finite() && b.val().is_finite())
            || (c.val().is_finite() && d.val().is_finite()));
    let edge = |x| match nu {
        Some(df) if centered => centered_marginal(x, df),
        _ => marginal(x, nu),
    };
    let corner = |x: T, y: T| {
        if x.val() == f64::NEG_INFINITY || y.val() == f64::NEG_INFINITY {
            Ok(T::zero())
        } else if x.val() == f64::INFINITY {
            edge(y)
        } else if y.val() == f64::INFINITY {
            edge(x)
        } else if let Some(df) = nu {
            bivariate_t(x, y, r, df, centered)
        } else {
            Ok(crate::bivariate_normal_cdf(x, y, r))
        }
    };
    let corners = || -> Result<T, MvnExpmAaaError> {
        let value = corner(b, d)? - corner(a, d)? - corner(b, c)? + corner(a, c)?;
        if !value.all_lanes_finite() {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
        Ok(value)
    };

    let scale = ((1. - r.val()) * (1. + r.val())).sqrt();
    let first = strip_width(a.val(), b.val(), nu);
    let second = strip_width(c.val(), d.val(), nu);
    if first.min(second) >= 0.01 * scale {
        return corners();
    }
    // Preserve the checked corner-jet overflow contract without retaining
    // unused nodes on a caller's tape.
    if [a, b, c, d, r]
        .iter()
        .any(|x| x.has_nonzero_derivative_lanes())
    {
        TapeScope::probe(|| corners().map(|_| ()))?;
    }
    let s = ((T::one() - r) * (T::one() + r)).sqrt();
    let (lo, y0, y1, i) = if first <= second {
        (a, c, d, 0)
    } else {
        (c, a, b, 1)
    };
    let width = widths();
    integrate_strip(lo, width[i], nu, |x| {
        let sigma = if let Some(df) = nu {
            if x.val().abs() > 1e150 {
                s * x.abs() / (df + 1.).sqrt()
            } else {
                s * ((x * x + df) / (df + 1.)).sqrt()
            }
        } else {
            s
        };
        let z = |y: T| {
            if y.val().is_finite() {
                (y - r * x) / sigma
            } else {
                y
            }
        };
        marginal_interval(z(y0), z(y1), nu.map(|df| df + 1.), || width[1 - i] / sigma)
    })
}

fn rectangle_cdf<T: Real + 'static>(
    lower: &[T],
    upper: &[T],
    corr: &DMatrix<T>,
    nu: Option<f64>,
    cfg: &MvnQmcConfig,
) -> Result<T, MvnExpmAaaError> {
    TapeScope::rollback_on_err(|| {
        if nu.is_some_and(|df| !df.is_finite() || df <= 0.) {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
        validate_rectangle_inputs(lower, upper, corr)?;
        let mut weight = 1.;
        let mut axes = (0..lower.len()).filter(|&i| {
            let (lo, hi) = (lower[i], upper[i]);
            if !lo.val().is_finite() && !hi.val().is_finite() {
                return false;
            }
            // An independent sign is independent of the common Student
            // radius too. Keep any live threshold or loading in the integral.
            let zero = |x: T| x.val() == 0. && !x.has_nonzero_derivative_lanes();
            if lower.len() > 2
                && ((zero(lo) && !hi.val().is_finite()) || (zero(hi) && !lo.val().is_finite()))
                && (0..lower.len()).all(|j| i == j || (zero(corr[(i, j)]) && zero(corr[(j, i)])))
            {
                weight *= 0.5;
                return false;
            }
            true
        });
        let active = (axes.next(), axes.next());
        if axes.next().is_some() {
            return genz_sov_qmc(lower, upper, &cholesky_real(corr)?, nu, cfg);
        }
        // A marginal is independent of every unrestricted coordinate.
        // Validate the full correlation matrix before projecting it.
        if lower.len() > 2 {
            TapeScope::probe(|| cholesky_real(corr).map(|_| ()))?;
        }
        let value = match active {
            (None, _) => T::one(),
            (Some(i), None) => marginal_interval(lower[i], upper[i], nu, || upper[i] - lower[i])?,
            (Some(i), Some(j)) => bivariate_rectangle(
                &[lower[i], lower[j]],
                &[upper[i], upper[j]],
                (corr[(i, j)] + corr[(j, i)]) * 0.5,
                nu,
                || [upper[i] - lower[i], upper[j] - lower[j]],
            )?,
        };
        let value = if weight == 1. { value } else { value * weight };
        if !value.all_lanes_finite() {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
        Ok(value.max_val(T::zero()).min_val(T::one()))
    })
}

/// Probability that two lognormal variates lie inside finite positive bounds.
/// `mean` is the arithmetic mean, `log_sd` the standard deviation of each log,
/// and `rho` the correlation of the logs.
pub fn bivariate_lognormal_rectangle_cdf<T: Real>(
    lower: [T; 2],
    upper: [T; 2],
    mean: [T; 2],
    log_sd: [T; 2],
    rho: T,
) -> Result<T, MvnExpmAaaError> {
    use crate::scaled_math::log_ratio;
    TapeScope::rollback_on_err(|| {
        if !rho.all_lanes_finite()
            || [lower, upper, mean, log_sd]
                .iter()
                .flatten()
                .any(|x| !x.all_lanes_finite())
        {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
        if (0..2).any(|i| {
            lower[i].val() <= 0.
                || lower[i].val() >= upper[i].val()
                || mean[i].val() <= 0.
                || log_sd[i].val() <= 0.
        }) {
            return Err(MvnExpmAaaError::InvalidBounds);
        }
        if rho.val().abs() >= 1. {
            return Err(MvnExpmAaaError::NonSpdCorrelation);
        }
        let z = |k: [T; 2]| [0, 1].map(|i| log_ratio(k[i], mean[i]) / log_sd[i] + log_sd[i] * 0.5);
        // Distinct prices can coalesce in standard-normal coordinates.
        let widths = || [0, 1].map(|i| log_ratio(upper[i], lower[i]) / log_sd[i]);
        let p = bivariate_rectangle(&z(lower), &z(upper), rho, None, widths)?;
        if !p.all_lanes_finite() {
            return Err(MvnExpmAaaError::NonFiniteInput);
        }
        Ok(p.max_val(T::zero()).min_val(T::one()))
    })
}

pub fn mvn_rectangle_cdf<T: Real + 'static>(
    lower: &[T],
    upper: &[T],
    corr: &DMatrix<T>,
    cfg: &MvnQmcConfig,
) -> Result<T, MvnExpmAaaError> {
    rectangle_cdf(lower, upper, corr, None, cfg)
}

pub fn mvt_rectangle_cdf<T: Real + 'static>(
    lower: &[T],
    upper: &[T],
    corr: &DMatrix<T>,
    nu: f64,
    cfg: &MvnQmcConfig,
) -> Result<T, MvnExpmAaaError> {
    rectangle_cdf(lower, upper, corr, Some(nu), cfg)
}

#[inline]
fn log1p_q_over_nu_from_ad(a: f64, d: f64, s: f64, nu: f64, sqrt_nu: f64) -> f64 {
    if a == 0.0 && d == 0.0 {
        return 0.0;
    }
    let q_root = a.hypot(d / s);
    if q_root.is_finite() && q_root <= 1e150 * sqrt_nu {
        let rq = q_root / sqrt_nu;
        (rq * rq).ln_1p()
    } else {
        let ln_q_root = if q_root.is_finite() {
            q_root.ln()
        } else {
            (0.25 * a * s).hypot(0.25 * d).ln() + 2.0 * std::f64::consts::LN_2 - s.ln()
        };
        (2.0 * ln_q_root - nu.ln()).max(0.0)
    }
}

// Integrate Plackett's correlation derivative from −1. With ρ = −cos θ
// the Jacobian removes the singularity. The rotated quadratic form
// uses the two half angles to avoid subtracting nearly equal squares.
fn bivariate_student_t_cdf_f64(
    h: f64,
    k: f64,
    r: f64,
    nu: f64,
    centered: bool,
) -> Result<f64, MvnExpmAaaError> {
    if nu >= 1e50 {
        return Ok(crate::bivariate_normal_cdf(h, k, r));
    }
    // Use the short arc for nearly coincident thresholds as ρ → 1.
    // Avoid the marginal subtraction for two separated lower tails.
    let low = h.min(k);
    let high = h.max(k);
    let reflect = r > 0. && (r > 0.999 || low > -high || low > -0.5);
    let (h, k, r) = if reflect {
        (low, -high, -r)
    } else {
        (low, high, r)
    };
    let (a, b) = if h.abs() >= k.abs() { (h, k) } else { (k, h) };
    let base = if h > -k {
        marginal_interval(-k, h, Some(nu), || h + k)?
    } else {
        0.
    };
    let sum = h.midpoint(k);
    let diff = h.midpoint(-k);
    let sqrt_nu = nu.sqrt();
    let theta = (-r).acos();
    let radial = |angle: f64| {
        let (s, c) = (angle * 0.5).sin_cos();
        let q = (sum / s).hypot(diff / c) / sqrt_nu;
        let log = if q < 1e150 {
            (q * q).ln_1p()
        } else {
            2. * ((sum * c).hypot(diff * s).ln() - s.ln() - c.ln()) - nu.ln()
        };
        let power = -nu * (0.5 * log);
        if centered {
            power.exp_m1()
        } else {
            power.exp()
        }
    };
    let integrate = |lo, hi| {
        crate::tanh_sinh_integrate(radial, lo, hi, 2e-15, 11)
            .map_err(|_| MvnExpmAaaError::ConvergenceFailed)
    };
    // Resolve the thin transition at θ=0, or split at an interior
    // maximum so a narrow peak cannot be missed on the initial mesh.
    let transition = 2. * sum.abs() / sqrt_nu.min(1.);
    let integral = if transition > 0. && transition < theta * 1e-4 {
        integrate(0., transition)? + integrate(transition, theta)?
    } else if a.abs() > 4. && b / a < r {
        let peak = (-b / a).acos();
        integrate(0., peak)? + integrate(peak, theta)?
    } else {
        integrate(0., theta)?
    };
    let value = base + integral / std::f64::consts::TAU;
    if reflect {
        let base = if centered {
            centered_marginal(low, nu)?
        } else {
            student_t_cdf_f64(low, nu)?
        };
        Ok(base - value)
    } else {
        Ok(value)
    }
}
